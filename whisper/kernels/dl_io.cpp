// Data movement of the merged decoder-layer program on a layer core (compute side: dl_compute.cpp).
//
// Every vector goes from where it is produced straight to where it is used, as dense bytes:
//   * this core's 64 stream values (cb_os)        -> slot `idx` of the stream gather buffer of every core of a ring
//                                                    (own ring, or the next layer's after the last stage)
//   * this core's 256 hidden values (cb_ox)       -> first / second half into the two halves of the hidden gather
//                                                    buffer of every core of the ring
//   * [q | k | v] or the cross-attention query    -> the attention core of this head, the message number in the word
//                                                    behind the values (written last)
// A broadcast is 20 unicast writes (1.3 us for all 20 cores sending at once; multicast with path reservation
// serialises the senders: 40 us, bcast_probe.py). After the data a tag word goes into tags[idx] of the receiver; a
// receiver starts a stage when all 20 tags of the kind it waits for are set, and clears them. Stream, attention
// output and hidden vector have their own gather buffers and tags, so a message that arrives early waits there
// without disturbing the stage in progress.
// Source and destination of every NoC write agree modulo 16 bytes (tags are 16 bytes apart).
// DL_LNP: the tag of a stream broadcast is 12 bytes [sum x^2, sum x, 1] - the sender's two partial sums over its 64
// values (float32, from the compute kernel's cb_ps) and the tag proper, which lands last. The slots of the stream
// tags are an area of their own (off_st) that the compute kernel reads as float32 tiles; only the tags are cleared.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "internal/risc_attribs.h"
#include "noc_fan.h"

#if defined(DL_KV_ONLY) && (defined(DL_FIRST) || defined(DL_LAST))
#error "DL_KV_ONLY excludes DL_FIRST and DL_LAST"
#endif

// DL_BTAG (fused.py; bits): 1 - the final norm's round sends only the 20 slots, not the stream data (the norm reads
// the slots and each core's own values, never cb_gs; needs DL_LNP). 2 - at a layer boundary (L's "to next", L >= 0)
// the next ring and the next layer's q/k/v helpers get the stream data without a slot / tag, and a layer that does not
// start from the embedding (no DL_FIRST) does not wait for one: its input was written by the program before, which
// ended only after all its writes were acknowledged (noc_async_write_barrier / fan_barrier at its end). Only with
// DL_LNS on attention cores (nobody else reads those partial sums); the slot to the stats core is sent as before.
#if defined(DL_BTAG) && (DL_BTAG & 1)
#define DL_BTAG_FIN 1
#ifndef DL_LNP
#error "DL_BTAG & 1 needs DL_LNP"
#endif
#endif
#if defined(DL_BTAG) && (DL_BTAG & 2)
#define DL_BTAG_BND 1
#ifndef DL_LNS
#error "DL_BTAG & 2 needs DL_LNS"
#endif
#endif

#if defined(DL_W40) || defined(DL_W40Q)
// A core of the partner ring P while layer L runs ("helper"; fused.py, DL_W40 / DL_W40Q). The streams it needs land
// in this core's ga area with their partial sums + tags in its hst slots:
//   DL_W40Q: L's input stream, sent by the program before (L - 1's "to next", or L's own embedding stage for L = 0);
//            the compute kernel does LN + q/k/v tiles 3..5 of head idx; they go to bytes 192..383 of the inbox of
//            L's attention core idx, then a tag into its word t1b (the ring core sends bytes 0..191 and the message
//            number, as before).
//   DL_W40:  L's stream before fc1 (sent by L's ring after the cross-attention output); LN + fc1 + GELU of the
//            second half of L's core idx's 8 output tiles, straight into the second half of L's hidden gather
//            buffers, then a tag into tag_h2[idx] of every core of L's ring.
// The two duties never overlap: the second stream is sent only after L's self attention, which needs the first.
// Runtime args: idx (+ 0x10000 when the layer's binary is shared), L's ring coordinates, this ring's scratch area, L's,
// the attention core's coordinates, the attention cores' scratch area.
inline void helper_main() {
    constexpr uint32_t N = 20;
    constexpr uint32_t cb_rx = get_named_compile_time_arg_val("cb_rx");
    constexpr uint32_t cb_tx = get_named_compile_time_arg_val("cb_tx");
    constexpr uint32_t GH = get_named_compile_time_arg_val("off_gh");
    constexpr uint32_t OS_TAG = get_named_compile_time_arg_val("off_os_tag");
    constexpr uint32_t OX = get_named_compile_time_arg_val("off_ox");
    constexpr uint32_t HST = get_named_compile_time_arg_val("off_hst");
    constexpr uint32_t TAG_H2 = get_named_compile_time_arg_val("off_tag_h2");
    constexpr uint32_t RING = 1;                           // runtime args: NoC coordinate words of L's ring
    const uint32_t idx = get_arg_val<uint32_t>(0) & 0xFFFF;
    const uint32_t sc = get_arg_val<uint32_t>(1 + N);      // this (partner) ring's scratch area
    const uint32_t lsc = get_arg_val<uint32_t>(2 + N);     // layer L's
#ifdef DL_DEBUG
    constexpr uint32_t HDBG = get_named_compile_time_arg_val("off_hdbg");
    volatile uint32_t* const ts = reinterpret_cast<volatile uint32_t*>(sc + HDBG + 16);      // words 4..15
    volatile tt_reg_ptr uint32_t* const clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    uint32_t nts = 0;
#define DL_HTS() (ts[nts++] = clk[0])
#else
#define DL_HTS()
#endif
    fan_init();
    DL_HTS();                                                     // start
    *reinterpret_cast<volatile uint32_t*>(sc + OS_TAG) = 1;
    volatile uint32_t* const tag = reinterpret_cast<volatile uint32_t*>(sc + HST);
    DataflowBuffer rx(cb_rx);
    DataflowBuffer tx(cb_tx);
    auto wait_hst = [&]() {
#ifdef DL_DEBUG
        {   // measurement: arrival ticks of the 20 slots after the last stamp, 16 bits each, in hdbg words 40..49
            const uint32_t base = ts[nts - 1];
            uint32_t seen = 0, arr[N];
            while (seen != (1u << N) - 1) {
                for (uint32_t c = 0; c < N; c++) {
                    if (!((seen >> c) & 1) && tag[c * 4 + 2]) {
                        arr[c] = clk[0] - base;
                        seen |= 1u << c;
                    }
                }
            }
            for (uint32_t k = 0; k < N / 2; k++) {
                ts[36 + k] = (arr[2 * k] & 0xFFFF) | (arr[2 * k + 1] << 16);
            }
        }
#endif
        for (;;) {
            uint32_t ok = 0;
            for (uint32_t c = 0; c < N; c++) {
                ok += tag[c * 4 + 2];
            }
            if (ok == N) {
                break;
            }
        }
        for (uint32_t c = 0; c < N; c++) {
            tag[c * 4 + 2] = 0;
        }
    };
    auto run_stage = [&]() {
        rx.reserve_back(1);
        rx.push_back(1);
        tx.wait_front(1);
        tx.pop_front(1);
    };
#ifdef DL_W40Q
    {
        constexpr uint32_t T1B = get_named_compile_time_arg_val("aoff_t1b");
        const uint32_t ax = get_arg_val<uint32_t>(3 + N), ay = get_arg_val<uint32_t>(4 + N);
        const uint32_t asc = get_arg_val<uint32_t>(5 + N);
        *reinterpret_cast<volatile uint32_t*>(sc + OX + 384) = 1;
#if !defined(DL_BTAG_BND) || defined(DL_FIRST)
        wait_hst();
#endif
        DL_HTS();                                                 // q/k/v input here
        run_stage();
        DL_HTS();                                                 // norm + q/k/v tiles 3..5 done
#ifdef DA_M1
        // fused.py DA_M1: one write - the 192 B and four units carrying the number - to inbox bytes 256..511
        {
            volatile uint32_t* const t = reinterpret_cast<volatile uint32_t*>(sc + OX + 192);
            t[0] = 1;
            t[4] = 1;
            t[8] = 1;
            t[12] = 1;
        }
        noc_async_write(sc + OX, get_noc_addr(ax, ay, asc + 256), 256);
#else
        noc_async_write(sc + OX, get_noc_addr(ax, ay, asc + 192), 192);
#ifdef DL_SACK
        noc_async_write_barrier();
#endif
        noc_async_write(sc + OX + 384, get_noc_addr(ax, ay, asc + T1B), 16);
#endif
        DL_SRC_LEFT();                               // (OX is the fc1 duty's output again)
    }
#endif
#if defined(DL_W40) && !defined(DL_KV_ONLY)
    wait_hst();
    DL_HTS();                                                     // fc1 input here
    run_stage();
    DL_HTS();                                                     // norm + fc1 + GELU done
#ifdef DL_LATE
    if (idx == DL_LATE_IDX) {                                     // test only (fused.py DL_LATE)
        volatile tt_reg_ptr uint32_t* const wc = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
        const uint32_t t0 = wc[0];
        while (wc[0] - t0 < (uint32_t)(DL_LATE)) {
        }
    }
#endif
    fan_write(RING, N, sc + OX, lsc + GH + 5120 + idx * 256, 256);
#ifdef DL_SACK
    noc_async_write_barrier();
    fan_barrier();
#endif
    fan_write(RING, N, sc + OS_TAG, lsc + TAG_H2 + idx * 16, 4);
    DL_HTS();                                                     // writes issued
#endif
    noc_async_write_barrier();
    fan_barrier();
    DL_HTS();                                                     // everything delivered
}
#endif

#ifdef DL_LNS
// A stats core (fused.py, DL_LNS): K cores of another pair's ring S, idle while layer L runs. For every norm of L's
// program (q/k/v; cross q and fc1 unless DL_KV_ONLY) it waits for the 20 partial-sum slots in its hst area, lets the
// compute kernel turn them into [r, mean] (cb_r, as ln_stats does on the ring), and writes them (16 bytes) into word
// pair rin + 16 n of its share of L's ring cores and (q/k/v, fc1) of the helpers.
// Runtime args: j (+ 0x20000), n (cores per stats core), S's scratch area, L's, the helpers', coordinates of the n
// ring cores, of the n helpers.
inline void stats_main() {
    constexpr uint32_t N = 20;
    constexpr uint32_t cb_rx = get_named_compile_time_arg_val("cb_rx");
    constexpr uint32_t cb_r = get_named_compile_time_arg_val("cb_r");
    constexpr uint32_t HST = get_named_compile_time_arg_val("off_hst");
    constexpr uint32_t RIN = get_named_compile_time_arg_val("off_rin");
    const uint32_t n = get_arg_val<uint32_t>(1);
    const uint32_t ssc = get_arg_val<uint32_t>(2);
    const uint32_t lsc = get_arg_val<uint32_t>(3);
    const uint32_t psc = get_arg_val<uint32_t>(4);
    constexpr uint32_t RING = 5;
    const uint32_t HELP = 5 + n;
#ifdef DL_DEBUG
    constexpr uint32_t SDBG = get_named_compile_time_arg_val("off_sdbg");
    volatile uint32_t* const ts = reinterpret_cast<volatile uint32_t*>(ssc + SDBG);     // words 0..7
    volatile tt_reg_ptr uint32_t* const clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    uint32_t nts = 0;
#define DL_STS() (ts[nts++] = clk[0])
#else
#define DL_STS()
#endif
    fan_init();
    DL_STS();                                                     // start
    volatile uint32_t* const tag = reinterpret_cast<volatile uint32_t*>(ssc + HST);
    DataflowBuffer rx(cb_rx);
    DataflowBuffer rb(cb_r);
#ifdef DL_KV_ONLY
    constexpr uint32_t n_norms = 1;
#else
    constexpr uint32_t n_norms = 3;
#endif
    for (uint32_t k = 0; k < n_norms; k++) {
        for (;;) {
            uint32_t ok = 0;
            for (uint32_t c = 0; c < N; c++) {
                ok += tag[c * 4 + 2];
            }
            if (ok == N) {
                break;
            }
        }
        for (uint32_t c = 0; c < N; c++) {
            tag[c * 4 + 2] = 0;
        }
        DL_STS();                                                 // slots here
        rx.reserve_back(1);
        rx.push_back(1);
        rb.wait_front(2);
        const uint32_t src = rb.get_read_ptr();
        volatile uint32_t* const w = reinterpret_cast<volatile uint32_t*>(src);
        w[1] = w[32];                                             // [r, mean] (word 0 of the two tiles)
        fan_write(RING, n, src, lsc + RIN + k * 16, 16);
        if (k != 1) {                                             // q/k/v and fc1: the helpers too
            fan_write(HELP, n, src, psc + RIN + k * 16, 16);
        }
        DL_SRC_LEFT();
        fan_barrier();                                            // (cb_r is packed into again by the next norm)
        rb.pop_front(2);
        DL_STS();                                                 // r sent
    }
    noc_async_write_barrier();
    fan_barrier();
}
#endif

#ifdef DL_HELPER
void kernel_main() { helper_main(); }
#else
void kernel_main() {
    constexpr uint32_t N = 20;
    constexpr uint32_t cb_rx = get_named_compile_time_arg_val("cb_rx");
    constexpr uint32_t cb_tx = get_named_compile_time_arg_val("cb_tx");
    constexpr uint32_t GS = get_named_compile_time_arg_val("off_gs");
    constexpr uint32_t GH = get_named_compile_time_arg_val("off_gh");
    constexpr uint32_t OS = get_named_compile_time_arg_val("off_os");
    constexpr uint32_t OS_TAG = get_named_compile_time_arg_val("off_os_tag");
    constexpr uint32_t OX = get_named_compile_time_arg_val("off_ox");
    constexpr uint32_t TAG_S = get_named_compile_time_arg_val("off_tag_s");
    constexpr uint32_t TAG_A = get_named_compile_time_arg_val("off_tag_a");
    constexpr uint32_t TAG_H = get_named_compile_time_arg_val("off_tag_h");
    constexpr uint32_t TMP = get_named_compile_time_arg_val("off_tmp");
    constexpr uint32_t RING = 1, NEXT = 1 + N;             // runtime args: NoC coordinate words of the cores of the two rings

    uint32_t a = 0;
    const uint32_t idx = get_arg_val<uint32_t>(a++);
#if defined(DL_W40) || defined(DL_W40Q)
    if (idx & 0x10000) {                                   // a helper core running this layer's binary
        helper_main();
        return;
    }
#endif
#ifdef DL_LNS
    if (idx & 0x20000) {                                   // a stats core
        stats_main();
        return;
    }
#endif
    a += 2 * N;
    const uint32_t ax = get_arg_val<uint32_t>(a++), ay = get_arg_val<uint32_t>(a++);
    const uint32_t sc = get_arg_val<uint32_t>(a++);       // this ring's scratch area
    const uint32_t nsc = get_arg_val<uint32_t>(a++);      // the next ring's
    const uint32_t asc = get_arg_val<uint32_t>(a++);      // the attention cores' (inbox first)
#if defined(DL_W40) || defined(DL_W40Q)
    // the helpers: the partner ring of this layer (its scratch area, coordinates behind all other arguments)
    const uint32_t psc = get_arg_val<uint32_t>(a++);
    constexpr uint32_t PART = get_named_compile_time_arg_val("w40_part");
    constexpr uint32_t GA = get_named_compile_time_arg_val("off_ga");
    constexpr uint32_t HST = get_named_compile_time_arg_val("off_hst");
#endif
#ifdef DL_W40
    constexpr uint32_t TAG_H2 = get_named_compile_time_arg_val("off_tag_h2");
    volatile uint32_t* const tag_h2 = reinterpret_cast<volatile uint32_t*>(sc + TAG_H2);
#endif
#ifdef DL_W40N
    // the next layer's helpers (its partner ring) get the stream this layer leaves
    const uint32_t npsc = get_arg_val<uint32_t>(a++);
    constexpr uint32_t NPART = get_named_compile_time_arg_val("w40_npart");
#endif
#ifdef DL_LNS
    // this layer's stats cores (and the next layer's): their hst areas, then K coordinates each
    constexpr uint32_t LNS_A = get_named_compile_time_arg_val("lns_a");
    constexpr uint32_t K = DL_LNS;
#ifdef DL_LNSN
    constexpr uint32_t SCO = LNS_A + 2, NSCO = SCO + K;
#else
    constexpr uint32_t SCO = LNS_A + 1;
#endif
#endif

#ifdef DL_DEBUG
    // wall-clock ticks at the stage boundaries, behind the norm statistics in the debug words
    constexpr uint32_t DBG = get_named_compile_time_arg_val("off_dbg");
    volatile uint32_t* const ts = reinterpret_cast<volatile uint32_t*>(sc + DBG + 64);
    volatile tt_reg_ptr uint32_t* const clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    uint32_t nts = 0;
#define DL_TS() (ts[nts++] = clk[0])
#else
#define DL_TS()
#endif
    fan_init();
    DL_TS();
#ifdef DL_LNP
    constexpr uint32_t PS = get_named_compile_time_arg_val("off_ps");
    constexpr uint32_t TAG_ST = get_named_compile_time_arg_val("off_st");                     // stream tag slots
    volatile uint32_t* const ps = reinterpret_cast<volatile uint32_t*>(sc + PS);              // words 0 and 32
    volatile uint32_t* const stag = reinterpret_cast<volatile uint32_t*>(sc + OS_TAG + 16);   // what a stream tag carries
    stag[2] = 1;
#ifdef DL_S192
    // fused.py DL_S192: [os (128 B) | the four units at os_tag] is one 192-byte slot; word 2 of each unit is a tag
    // (word 0 of the first is the 4-byte tags' source, the second is the partial-sum slot)
    stag[-2] = 1;
    stag[6] = 1;
    stag[10] = 1;
    constexpr uint32_t GS3 = get_named_compile_time_arg_val("off_gs3");
#endif
#else
    constexpr uint32_t TAG_ST = TAG_S;
#endif
    volatile uint32_t* const tag_s = reinterpret_cast<volatile uint32_t*>(sc + TAG_ST);
#if defined(DA_TAGW) && DA_TAGW >= 2
    // fused.py DA_TAGW=2 / 3: 192-byte slots, a tag in word 0 of each of the units at 128, 144, 160, 176 (words 32, 36,
    // 40, 44 of the slot; the last unit of each of the receiving NIU's four write streams)
    volatile uint32_t* const tag_a = reinterpret_cast<volatile uint32_t*>(sc + get_named_compile_time_arg_val("off_gat") + 128);
#elif defined(DA_TAGW)
    // the attention results' tags travel in their data writes: word 36 of each sender's 160-byte slot (fused.py DA_TAGW)
    volatile uint32_t* const tag_a = reinterpret_cast<volatile uint32_t*>(sc + get_named_compile_time_arg_val("off_gat") + 144);
#else
    volatile uint32_t* const tag_a = reinterpret_cast<volatile uint32_t*>(sc + TAG_A);
#endif
    volatile uint32_t* const tag_h = reinterpret_cast<volatile uint32_t*>(sc + TAG_H);
    *reinterpret_cast<volatile uint32_t*>(sc + OS_TAG) = 1;
#ifdef DL_DEBUG
    // measurement (DL_DEBUG only): the arrival tick of every sender's tag in the gathers waited for with all tags (the
    // streams, h, h2), relative to the stamp before the wait, 16 bits each, two per word: gather g (in order of the
    // waits) in words 10 g .. 10 g + 9 of [tmp (32 words; DL_FIRST's DRAM reads are done) | debug words 8..15]
    uint32_t n_rec = 0;
    auto rec_wait = [&](volatile uint32_t* t, uint32_t stride) {
        const uint32_t base = ts[nts - 1];
        uint32_t seen = 0, arr[N];
        while (seen != (1u << N) - 1) {
            for (uint32_t c = 0; c < N; c++) {
                if (!((seen >> c) & 1) && t[c * stride]) {
                    arr[c] = clk[0] - base;
                    seen |= 1u << c;
                }
            }
        }
        for (uint32_t k = 0; k < N / 2 && n_rec < 4; k++) {
            const uint32_t w = n_rec * 10 + k;
            const uint32_t v = (arr[2 * k] & 0xFFFF) | (arr[2 * k + 1] << 16);
            if (w < 32) {
                reinterpret_cast<volatile uint32_t*>(sc + TMP)[w] = v;
            } else {
                reinterpret_cast<volatile uint32_t*>(sc + DBG)[8 + w - 32] = v;
            }
        }
        n_rec++;
    };
#define DL_REC(t, stride) rec_wait(t, stride)
#else
#define DL_REC(t, stride)
#endif
    DataflowBuffer rx(cb_rx);
    DataflowBuffer tx(cb_tx);

    auto wait_tags = [&](volatile uint32_t* t) {
        DL_REC(t, 4);
        for (;;) {
            uint32_t ok = 0;
            for (uint32_t c = 0; c < N; c++) {
                ok += t[c * 4];
            }
            if (ok == N) {
                break;
            }
        }
        for (uint32_t c = 0; c < N; c++) {
            t[c * 4] = 0;
        }
    };
#if defined(DA_TAGW) && DA_TAGW == 6
    // fused.py DA_TAGW=6: no wait here - the compute kernel's unpack thread checks each slot's four tags right before it
    // unpacks the slot (dl_compute.cpp rm_k)
    (void)tag_a;
#define DL_WAIT_A(kind)
#define DL_STAGE_A(kind) run_stage()
#elif defined(DA_TAGW) && DA_TAGW == 7
    // fused.py DA_TAGW=7: the compute kernel is let start at once (DL_STAGE_A); meanwhile this kernel checks the four
    // tags of slots 0, 1, .. 19 in order (each == the message number `kind`) and after slot c stores 32 kind + c + 1 into
    // the word at tag_a (unused with DA_TAGW: the tags travel in the slots), which the unpack thread reads before it
    // unpacks slot c (dl_compute.cpp rm_k: needs a value in 32 kind + c + 1 .. 32 kind + 20)
    volatile uint32_t* const vw = reinterpret_cast<volatile uint32_t*>(sc + TAG_A);
    auto verify_a = [&](uint32_t kind) {
        for (uint32_t c = 0; c < N; c++) {
            volatile uint32_t* const t = tag_a + c * 48;
            while (t[12] != kind) {
            }
            while (t[0] != kind) {
            }
            while (t[4] != kind) {
            }
            while (t[8] != kind) {
            }
            vw[0] = 32 * kind + c + 1;
        }
    };
#define DL_WAIT_A(kind)
#define DL_STAGE_A(kind)  \
    rx.reserve_back(1);   \
    rx.push_back(1);      \
    verify_a(kind);       \
    tx.wait_front(1);     \
    tx.pop_front(1)
#elif defined(DA_TAGW) && DA_TAGW == 2
    auto wait_tags_a = [&]() {          // as wait_tags: all four tags of every slot (192 bytes apart), then clear them
        for (;;) {
            uint32_t ok = 0;
            for (uint32_t c = 0; c < N; c++) {
                ok += tag_a[c * 48] & tag_a[c * 48 + 4] & tag_a[c * 48 + 8] & tag_a[c * 48 + 12];
            }
            if (ok == N) {
                break;
            }
        }
        for (uint32_t c = 0; c < N; c++) {
            tag_a[c * 48] = 0;
            tag_a[c * 48 + 4] = 0;
            tag_a[c * 48 + 8] = 0;
            tag_a[c * 48 + 12] = 0;
        }
    };
#define DL_WAIT_A(kind) wait_tags_a()
#elif defined(DA_TAGW) && DA_TAGW >= 3
    // the tags carry the message number (1 / 2), which alternates in every slot: nothing to clear. A slot is complete
    // when its four tags carry it; the pass polls only the slots not complete yet. DA_TAGW=4: the tag of the packet's
    // last unit (+176) is read first, the other three only once it is there. (Measured, gapx ja: 3 and 4 cost +2.1 us
    // per token; reading one tag per slot -0.7, two +0.1: the slots are mostly complete when the wait starts, and the
    // time is the reads themselves, each read waiting for the one before; the 80 reads issued without branches between
    // them cost the same.)
    auto wait_tags_a = [&](uint32_t kind) {
        uint32_t left = (1u << N) - 1;
        while (left) {
            for (uint32_t m = left; m; m &= m - 1) {
                const uint32_t c = __builtin_ctz(m);
                volatile uint32_t* const t = tag_a + c * 48;
#if DA_TAGW == 4
                if (t[12] == kind && t[0] == kind && t[4] == kind && t[8] == kind) {
#else
                if (t[0] == kind && t[4] == kind && t[8] == kind && t[12] == kind) {
#endif
                    left &= ~(1u << c);
                }
            }
        }
    };
#define DL_WAIT_A(kind) wait_tags_a(kind)
#elif defined(DA_TAGW)
    auto wait_tags_a = [&]() {          // as wait_tags, the tags 160 bytes apart
        for (;;) {
            uint32_t ok = 0;
            for (uint32_t c = 0; c < N; c++) {
                ok += tag_a[c * 40];
            }
            if (ok == N) {
                break;
            }
        }
        for (uint32_t c = 0; c < N; c++) {
            tag_a[c * 40] = 0;
        }
    };
#define DL_WAIT_A(kind) wait_tags_a()
#else
#define DL_WAIT_A(kind) wait_tags(tag_a)
#endif
#ifndef DL_STAGE_A
#define DL_STAGE_A(kind) run_stage()
#endif
#ifdef DL_S192
    auto wait_stream = [&](bool slots_only = false) {     // the stream of the whole ring is in the gather buffer
      if (!slots_only) {
        volatile uint32_t* const t3 = reinterpret_cast<volatile uint32_t*>(sc + GS3 + 136);     // word 2 of unit 8
        for (;;) {
            uint32_t ok = 0;
            for (uint32_t c = 0; c < N; c++) {
                ok += t3[c * 48] & t3[c * 48 + 4] & t3[c * 48 + 8] & t3[c * 48 + 12];
            }
            if (ok == N) {
                break;
            }
        }
        for (uint32_t c = 0; c < N; c++) {
            t3[c * 48] = 0;
            t3[c * 48 + 4] = 0;
            t3[c * 48 + 8] = 0;
            t3[c * 48 + 12] = 0;
        }
        return;
      }
#else
    auto wait_stream = [&]() {          // the stream of the whole ring is in the gather buffer
#endif
#ifdef DL_LNP
        DL_REC(tag_s + 2, 4);
        for (;;) {
            uint32_t ok = 0;
            for (uint32_t c = 0; c < N; c++) {
                ok += tag_s[c * 4 + 2];
            }
            if (ok == N) {
                break;
            }
        }
        for (uint32_t c = 0; c < N; c++) {
            tag_s[c * 4 + 2] = 0;
        }
#else
        wait_tags(tag_s);
#endif
    };
    auto run_stage = [&]() {            // let the compute kernel do one stage
        rx.reserve_back(1);
        rx.push_back(1);
        tx.wait_front(1);
        tx.pop_front(1);
    };
#ifdef DL_PROG
    // fused.py DL_PROG: the compute stage is already let start; the senders' tags t[stride c] (c = 0..19, the order in
    // which the stage consumes their pieces) are checked and cleared one by one, and after each the word tag_a + 16
    // gets base + c + 1 (dl_compute.cpp rm_k waits for it before it unpacks piece c)
    volatile uint32_t* const pgw = reinterpret_cast<volatile uint32_t*>(sc + TAG_A + 16);
    auto prog_tags = [&](volatile uint32_t* t, uint32_t stride, uint32_t base) {
        for (uint32_t c = 0; c < N; c++) {
            while (t[c * stride] == 0) {
            }
            t[c * stride] = 0;
            pgw[0] = base + c + 1;
        }
    };
#endif
#ifdef DL_LNS
    // this core's partial-sum slot into the hst area (base) of K stats cores (coordinates at runtime arg coord); called by
    // bcast as soon as the slot is filled (the stats cores need no stream data)
    auto to_stats = [&](uint32_t base, uint32_t coord) {
        for (uint32_t k = 0; k < K; k++) {
            const uint32_t xy = get_arg_val<uint32_t>(coord + k);
            noc_async_write(sc + OS_TAG + 16, get_noc_addr(xy & 0x3F, xy >> 6, base + idx * 16), 12);
        }
    };
    const uint32_t s_hst = get_arg_val<uint32_t>(LNS_A);
#endif
    // nbytes at src into `dst` of every core of a ring (own ring: base sc, args RING; next ring: nsc, NEXT), then
    // the tag of kind `tag` (0: none, the caller sends more data first)
    auto bcast = [&](uint32_t src, uint32_t nbytes, uint32_t base, uint32_t ring, uint32_t dst, uint32_t tag,
                     uint32_t s_base = 0, uint32_t s_coord = 0) {
#ifdef DL_LATE
        // test only (fused.py DL_LATE): this core's broadcasts this many ticks late
        if (idx == DL_LATE_IDX) {
            volatile tt_reg_ptr uint32_t* const wc = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
            const uint32_t t0 = wc[0];
            while (wc[0] - t0 < (uint32_t)(DL_LATE)) {
            }
        }
#endif
#ifdef DL_LNP
        const bool stream = tag == TAG_S;
        if (stream) {
            stag[0] = ps[0];
            stag[1] = ps[32];
        }
#ifdef DL_LNS
        if (s_base) {                   // DL_LNS: the slot to the stats cores first
            to_stats(s_base, s_coord);
        }
#endif
#else
        constexpr bool stream = false;
#endif
#ifdef DL_S192
        if (stream && ring == RING) {   // fused.py DL_S192: the own ring's stream as one 192-byte write per core
            fan_write(ring, N, sc + OS, base + GS3 + idx * 192, 192);
            return;
        }
#endif
        // the data to every core, then the tags (a core's tag follows its data on the same route)
        fan_write(ring, N, src, base + dst, nbytes);
#ifdef DL_SACK
        if (stream || tag) {            // fused.py DL_SACK: the tags only once the data are acknowledged
            noc_async_write_barrier();
            fan_barrier();
        }
#endif
        if (stream) {
            fan_write(ring, N, sc + OS_TAG + 16, base + TAG_ST + idx * 16, 12);
        } else if (tag) {
            fan_write(ring, N, sc + OS_TAG, base + tag + idx * 16, 4);
        }
    };
#if defined(DL_W40) || defined(DL_W40Q)
    // this core's stream values and its partial-sum slot to helper idx of a ring (base: its scratch area): values into
    // its ga area, slot into hst (call right after the stream's bcast, which fills the slot's source)
    auto to_helpers = [&](uint32_t base, uint32_t coord) {
        fan_write(coord, N, sc + OS, base + GA + idx * 128, 128);
#ifdef DL_SACK
        noc_async_write_barrier();
        fan_barrier();
#endif
        fan_write(coord, N, sc + OS_TAG + 16, base + HST + idx * 16, 12);
    };
#endif
#ifdef DA_Q4
    // fused.py DA_Q4: the message number in word 0 of each of the four 16-byte units behind the values, one write
    auto to_attention = [&](uint32_t kind, uint32_t nbytes) {
        volatile uint32_t* const t = reinterpret_cast<volatile uint32_t*>(sc + OX + nbytes);
        t[0] = kind;
        t[4] = kind;
        t[8] = kind;
        t[12] = kind;
        noc_async_write(sc + OX, get_noc_addr(ax, ay, asc), nbytes + 64);
    };
#else
    auto to_attention = [&](uint32_t kind, uint32_t nbytes) {
        *reinterpret_cast<volatile uint32_t*>(sc + OX + nbytes) = kind;
        noc_async_write(sc + OX, get_noc_addr(ax, ay, asc), nbytes + 16);
    };
#endif

#ifdef DL_FIRST
    {
        // stream = row `tok` of the token table + row `pos` of the position table (this core's 64 values of each)
        constexpr uint32_t cb_e = get_named_compile_time_arg_val("cb_e");
        constexpr auto tok_args = TensorAccessorArgs<0>();
        constexpr auto pos_args = TensorAccessorArgs<tok_args.next_compile_time_args_offset()>();
        constexpr auto emb_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
        constexpr auto pemb_args = TensorAccessorArgs<emb_args.next_compile_time_args_offset()>();
        const auto tok_acc = TensorAccessor(tok_args, get_arg_val<uint32_t>(a++));
        const auto pos_acc = TensorAccessor(pos_args, get_arg_val<uint32_t>(a++));
        const auto emb_acc = TensorAccessor(emb_args, get_arg_val<uint32_t>(a++));
        const auto pemb_acc = TensorAccessor(pemb_args, get_arg_val<uint32_t>(a++));
        DataflowBuffer e(cb_e);
        volatile uint32_t* const tmp = reinterpret_cast<volatile uint32_t*>(sc + TMP);     // 64-byte aligned (DRAM reads)
        noc_async_read(tok_acc.get_noc_addr(0), sc + TMP, 4);
        noc_async_read(pos_acc.get_noc_addr(0), sc + TMP + 64, 4);
        noc_async_read_barrier();
        const uint32_t tok = tmp[0], pos = tmp[16];
        e.reserve_back(4);
        const uint32_t dst = e.get_write_ptr();
        noc_async_read(emb_acc.get_noc_addr(tok, idx * 128), dst, 128);
        noc_async_read(pemb_acc.get_noc_addr(pos, idx * 128), dst + 128, 128);
        noc_async_read_barrier();
        e.push_back(4);
        tx.wait_front(1);
        tx.pop_front(1);
        bcast(sc + OS, 128, sc, RING, GS + idx * 128, TAG_S);
#ifdef DL_W40Q
        to_helpers(psc, PART);                                    // the input of this layer's q/k/v helpers
#endif
#ifdef DL_LNS
        to_stats(s_hst, SCO);
#endif
    }
#endif

    DL_TS();                                                      // 1: embedding stage done (first layer)
#if !defined(DL_BTAG_BND) || defined(DL_FIRST)
    wait_stream();
#endif
#ifndef DL_FIRST
    {
        // this core's own values of the stream the previous layer left in the gather buffers
        // (plain loads and stores in blocks of 8: a word copied through volatile pointers costs 16 cycles)
        __asm__ __volatile__("" ::: "memory");
#ifdef DL_S192
        const uint32_t* const s = reinterpret_cast<const uint32_t*>(sc + GS3 + idx * 192);
#else
        const uint32_t* const s = reinterpret_cast<const uint32_t*>(sc + GS + idx * 128);
#endif
        uint32_t* const d = reinterpret_cast<uint32_t*>(sc + OS);
        for (uint32_t w = 0; w < 32; w += 8) {
            const uint32_t a0 = s[w], a1 = s[w + 1], a2 = s[w + 2], a3 = s[w + 3];
            const uint32_t a4 = s[w + 4], a5 = s[w + 5], a6 = s[w + 6], a7 = s[w + 7];
            d[w] = a0;
            d[w + 1] = a1;
            d[w + 2] = a2;
            d[w + 3] = a3;
            d[w + 4] = a4;
            d[w + 5] = a5;
            d[w + 6] = a6;
            d[w + 7] = a7;
        }
        __asm__ __volatile__("" ::: "memory");
    }
#endif
    DL_TS();                                                      // 2: stream gathered
    run_stage();
#ifdef DL_W40Q
    // q and the first k tile (bytes 0..191 of the inbox; the helper writes 192..383 and its own tag), then the
    // message number at its usual place
#ifdef DA_M1
    // fused.py DA_M1: one write of 256 B - the 192 B and four units carrying the number - to inbox bytes 0..255
    {
        volatile uint32_t* const t = reinterpret_cast<volatile uint32_t*>(sc + OX + 192);
        t[0] = 1;
        t[4] = 1;
        t[8] = 1;
        t[12] = 1;
    }
    noc_async_write(sc + OX, get_noc_addr(ax, ay, asc), 256);
#else
    *reinterpret_cast<volatile uint32_t*>(sc + OX + 384) = 1;
    noc_async_write(sc + OX, get_noc_addr(ax, ay, asc), 192);
#ifdef DL_SACK
    noc_async_write_barrier();
#endif
    noc_async_write(sc + OX + 384, get_noc_addr(ax, ay, asc + 384), 16);
#endif
#else
    to_attention(1, 384);                                         // [q | k | v]
#endif
    DL_TS();                                                      // 3: norm + qkv done
#ifdef DL_KV_ONLY
    // only the key/value cache rows of this step are wanted: the attention cores write them and stop (they send no
    // result, so no tag is left set here); nothing else of this layer is run
    noc_async_write_barrier();
    fan_barrier();
    return;
#endif
    DL_WAIT_A(1);
    DL_TS();                                                      // 4: self attention back
    DL_STAGE_A(1);
#ifdef DL_LNS
    bcast(sc + OS, 128, sc, RING, GS + idx * 128, TAG_S, s_hst, SCO);     // slot to the stats cores first: the cross-q
                                                                          // matmul is the shortest (r 0.07 us late after)
#else
    bcast(sc + OS, 128, sc, RING, GS + idx * 128, TAG_S);
#endif
    DL_TS();                                                      // 5: out projection done, stream sent
#if defined(DL_PROG) && (DL_PROG & 2)
    DL_TS();                                                      // 6: stream gathered (DL_PROG: released)
    rx.reserve_back(1);
    rx.push_back(1);
    prog_tags(tag_s + 2, 4, 64);
    tx.wait_front(1);
    tx.pop_front(1);
#else
    wait_stream();
    DL_TS();                                                      // 6: stream gathered
    run_stage();
#endif
    to_attention(2, 128);                                         // cross-attention query
    DL_TS();                                                      // 7: norm + cross query done
    DL_WAIT_A(2);
    DL_TS();                                                      // 8: cross attention back
    DL_STAGE_A(2);
    bcast(sc + OS, 128, sc, RING, GS + idx * 128, TAG_S);
#ifdef DL_W40
    to_helpers(psc, PART);                                        // the input of the fc1 helpers
#endif
#ifdef DL_LNS
    to_stats(s_hst, SCO);                                         // the fc1 norm's statistics (r has time: 1.7 us)
#endif
    DL_TS();                                                      // 9: out projection done, stream sent
#if defined(DL_PROG) && (DL_PROG & 2)
    DL_TS();                                                      // 10: stream gathered (DL_PROG: released)
    rx.reserve_back(1);
    rx.push_back(1);
    prog_tags(tag_s + 2, 4, 128);
    tx.wait_front(1);
    tx.pop_front(1);
#else
    wait_stream();
    DL_TS();                                                      // 10: stream gathered
    run_stage();
#endif
#ifdef DL_W40
    bcast(sc + OX, 256, sc, RING, GH + idx * 256, TAG_H);         // first half of h (the helpers send the second)
#else
    bcast(sc + OX, 256, sc, RING, GH + idx * 256, 0);             // hidden vector, first / second half
    bcast(sc + OX + 256, 256, sc, RING, GH + 5120 + idx * 256, TAG_H);
#endif
    DL_TS();                                                      // 11: norm + fc1 + GELU done, hidden sent
#if defined(DL_PROG) && (DL_PROG & 1)
    DL_TS();                                                      // 12: (DL_PROG: released)
    rx.reserve_back(1);
    rx.push_back(1);
    prog_tags(tag_h, 4, 192);
#ifdef DL_W40
    prog_tags(tag_h2, 4, 192 + 20);
#endif
    tx.wait_front(1);
    tx.pop_front(1);
#else
    wait_tags(tag_h);
#ifdef DL_W40
    wait_tags(tag_h2);
#endif
    DL_TS();                                                      // 12: hidden gathered
    run_stage();
#endif
#ifdef DL_PROG
    // the word's last reader (fc2's unpacks) is done: back to 0, so that every program starts from 0 (the next one on
    // this core starts after this one has ended) - a gather's own last value would otherwise be in its own range
    pgw[0] = 0;
#endif
    DL_TS();                                                      // 13: fc2 done
#ifdef DL_LAST
    {
        // the stream goes round this ring once more for the final layer norm; its output tiles go to DRAM
        constexpr uint32_t cb_y = get_named_compile_time_arg_val("cb_y");
        constexpr uint32_t y_off = get_named_compile_time_arg_val("y_args_offset");
        constexpr auto y_args = TensorAccessorArgs<y_off>();
        const auto y_acc = TensorAccessor(y_args, get_arg_val<uint32_t>(a++));
        DataflowBuffer y(cb_y);
#ifdef DL_BTAG_FIN
        stag[0] = ps[0];                                          // the slots only (the norm reads cb_st and cb_os)
        stag[1] = ps[32];
        fan_write(RING, N, sc + OS_TAG + 16, sc + TAG_ST + idx * 16, 12);
#else
        bcast(sc + OS, 128, sc, RING, GS + idx * 128, TAG_S);
#endif
#if defined(DL_S192) && defined(DL_BTAG_FIN)
        wait_stream(true);                                        // (DL_S192: the slots in st, as without it)
#else
        wait_stream();
#endif
        rx.reserve_back(1);
        rx.push_back(1);
        y.wait_front(2);
        const uint32_t src = y.get_read_ptr();
#ifdef DL_YD
        // dense: this core's 64 values into every copy of the vector (rows of a row-major tensor, for vp_io.cpp)
        for (uint32_t r = 0; r < DL_YD; r++) {
            noc_async_write(src, y_acc.get_noc_addr(r, idx * 128), 128);
        }
#else
        noc_async_write(src, y_acc.get_noc_addr(2 * idx), 2048);
        noc_async_write(src + 2048, y_acc.get_noc_addr(2 * idx + 1), 2048);
#endif
        noc_async_write_barrier();
        y.pop_front(2);
    }
#elif defined(DL_BTAG_BND) && !defined(DL_KV_ONLY)
    // the next layer's input: data only (its program starts after this one has ended), the slot to its stats core
    // (a kv-only program has returned long before; it compiles the code below as before)
#if !defined(DL_W40N) || !defined(DL_LNSN)
#error "DL_BTAG & 2: the program before a layer sends to its helpers and stats core"
#endif
#ifdef DL_BTAG_DELAY
    // test only (fused.py DL_BTAG_DELAY): the odd cores send this many ticks late; the next program must still read
    // the new data (it must not start before every core of this one has ended)
    if (idx & 1) {
        volatile tt_reg_ptr uint32_t* const wc = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
        const uint32_t t0 = wc[0];
        while (wc[0] - t0 < (uint32_t)(DL_BTAG_DELAY)) {
        }
    }
#endif
    stag[0] = ps[0];
    stag[1] = ps[32];
    to_stats(get_arg_val<uint32_t>(LNS_A + 1), NSCO);             // the next layer's q/k/v norm statistics
#ifdef DL_S192
    fan_write(NEXT, N, sc + OS, nsc + GS3 + idx * 192, 128);
#else
    fan_write(NEXT, N, sc + OS, nsc + GS + idx * 128, 128);
#endif
    fan_write(NPART, N, sc + OS, npsc + GA + idx * 128, 128);     // the input of the next layer's q/k/v helpers
#else
    bcast(sc + OS, 128, nsc, NEXT, GS + idx * 128, TAG_S);
#ifdef DL_W40N
    to_helpers(npsc, NPART);                                      // the input of the next layer's q/k/v helpers
#endif
#ifdef DL_LNSN
    to_stats(get_arg_val<uint32_t>(LNS_A + 1), NSCO);             // the next layer's q/k/v norm statistics
#endif
#endif
    noc_async_write_barrier();
    fan_barrier();
    DL_TS();                                                      // 14: everything delivered
}
#endif
