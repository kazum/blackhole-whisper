// Data movement of the merged decoder-layer program on an attention core (compute side: da_compute.cpp).
//   message 1 from the head's layer core: [q | k | v], 64 values each -> q into the resident query buffer, k and v
//     as row `pos` of the resident self-attention caches, mask row; result written to every core of the layer's ring
//   message 2: the cross-attention query -> query buffer; result to the ring
// A message is the dense values followed by a word with its number (written last, cleared when taken).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "noc_fan.h"

void kernel_main() {
    constexpr uint32_t N = 20;
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t cb_sync = get_named_compile_time_arg_val("cb_sync");
    constexpr uint32_t cb_pos = get_named_compile_time_arg_val("cb_pos");
    constexpr uint32_t NT = get_named_compile_time_arg_val("n_tiles");
    constexpr uint32_t GA = get_named_compile_time_arg_val("off_ga");
    constexpr uint32_t TAG_A = get_named_compile_time_arg_val("off_tag_a");
    constexpr uint32_t IB = get_named_compile_time_arg_val("aoff_ib");
    constexpr uint32_t T1 = get_named_compile_time_arg_val("aoff_t1");
    constexpr uint32_t T2 = get_named_compile_time_arg_val("aoff_t2");
    constexpr uint32_t OA = get_named_compile_time_arg_val("aoff_oa");
    constexpr uint32_t OA_TAG = get_named_compile_time_arg_val("aoff_oa_tag");
    constexpr uint32_t OUT_TILE = get_named_compile_time_arg_val("out_tile");     // bytes of a packed result tile ...
    constexpr uint32_t OUT_FACE = get_named_compile_time_arg_val("out_face");     // ... and of its faces
    constexpr auto pos_args = TensorAccessorArgs<0>();
    constexpr uint32_t tile_bytes = 2048, face_bytes = 512;                    // bfloat16
    constexpr uint32_t neg = 0xC61C;                                           // about -1e4 in bfloat16

    uint32_t a = 0;
    const uint32_t idx = get_arg_val<uint32_t>(a++);
    constexpr uint32_t RING = 1;                           // runtime args: NoC coordinate words of the layer's cores
    a += N;
    const uint32_t lsc = get_arg_val<uint32_t>(a++);      // scratch area of the layer cores
    const uint32_t asc = get_arg_val<uint32_t>(a++);      // this core's scratch area
    const uint32_t qpad = get_arg_val<uint32_t>(a++);
    const uint32_t k_addr = get_arg_val<uint32_t>(a++);
    const uint32_t v_addr = get_arg_val<uint32_t>(a++);
    const uint32_t mrow_addr = get_arg_val<uint32_t>(a++);
    const auto pos_acc = TensorAccessor(pos_args, get_arg_val<uint32_t>(a++));

    DataflowBuffer pos_dfb(cb_pos);
    DataflowBuffer sync_dfb(cb_sync);
    DataflowBuffer out_dfb(cb_out);
#ifdef DA_LNS
    // DL_LNS (fused.py): stats core for ring cores / helpers idx .. idx + n - 1 (n = 0: none). For each norm of the
    // layer: wait for the 20 partial-sum slots in this layer's slot area, let the compute kernel turn them into
    // [r, mean] (cb_r), write those 16 bytes into word pair rin + 16 k of the ring cores (and, q/k/v and fc1, the
    // helpers). Runtime args behind the others: n, the slot area, the helpers' scratch area, their n coordinates.
    const uint32_t ln_n = get_arg_val<uint32_t>(a++);
    const uint32_t ln_st = get_arg_val<uint32_t>(a++);
    const uint32_t ln_psc = get_arg_val<uint32_t>(a++);
    const uint32_t ln_help = a;
#ifdef DL_DEBUG
    // debug words of this layer: 6 per layer (its slot area's index)
    const uint32_t ln_dbg = (ln_st - asc - get_named_compile_time_arg_val("aoff_lst")) / 384 * 24;
#endif
    auto stats = [&](uint32_t k) {
        constexpr uint32_t cb_r = get_named_compile_time_arg_val("cb_r");
        constexpr uint32_t cb_lx = get_named_compile_time_arg_val("cb_lx");
        constexpr uint32_t RIN = get_named_compile_time_arg_val("off_rin");
        if (ln_n == 0) {
            return;
        }
        volatile uint32_t* const tag = reinterpret_cast<volatile uint32_t*>(ln_st);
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
#ifdef DL_DEBUG
        {
            volatile uint32_t* const sts = reinterpret_cast<volatile uint32_t*>(asc + get_named_compile_time_arg_val("aoff_sdbg") + ln_dbg);
            sts[2 * k] = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);       // slots here
        }
#endif
        DataflowBuffer lx(cb_lx);
        DataflowBuffer rb(cb_r);
        lx.reserve_back(1);
        lx.push_back(1);
        rb.wait_front(2);
        const uint32_t src = rb.get_read_ptr();
        volatile uint32_t* const w = reinterpret_cast<volatile uint32_t*>(src);
        w[1] = w[32];                                     // [r, mean] (word 0 of the two tiles)
#ifdef DL_RVALID
        w[3] = 1;                                         // [r, mean, -, valid]: the receivers poll word 3 (remote_r)
#endif
        fan_write(RING + idx, ln_n, src, lsc + RIN + k * 16, 16);
        if (k != 1) {                                     // q/k/v and fc1: the helpers too
            fan_write(ln_help, ln_n, src, ln_psc + RIN + k * 16, 16);
        }
        DL_SRC_LEFT();
        fan_barrier();                                    // (cb_r is packed into again by the next norm)
        rb.pop_front(2);
#ifdef DL_DEBUG
        {
            volatile uint32_t* const sts = reinterpret_cast<volatile uint32_t*>(asc + get_named_compile_time_arg_val("aoff_sdbg") + ln_dbg);
            sts[2 * k + 1] = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);   // r sent
        }
#endif
    };
#endif
    volatile uint32_t* const t1 = reinterpret_cast<volatile uint32_t*>(asc + T1);
    volatile uint32_t* const t2 = reinterpret_cast<volatile uint32_t*>(asc + T2);
#if defined(DA_TAGW) && DA_TAGW >= 2
    // DA_TAGW=2 / 3 / 4 (fused.py): the result staged as the receivers' 192-byte slot [tile 0 | tile 1 | four 16-byte units
    // with a tag in word 0]; one write. 2: the tags are 1 (set once); 3: the message number (set before each send)
    constexpr uint32_t GAT = get_named_compile_time_arg_val("off_gat");
    constexpr uint32_t SLOT = 192, TILE_AT = 64;
    volatile uint32_t* const oa_tag = reinterpret_cast<volatile uint32_t*>(asc + OA + 128);
    auto set_oa_tags = [&](uint32_t v) {
        oa_tag[0] = v;
        oa_tag[4] = v;
        oa_tag[8] = v;
        oa_tag[12] = v;
    };
    set_oa_tags(1);
#elif defined(DA_TAGW)
    // DA_TAGW (fused.py): the result staged as the receivers' 160-byte slot [tile 0 | 16 | tile 1 | tag]; one write
    constexpr uint32_t GAT = get_named_compile_time_arg_val("off_gat");
    constexpr uint32_t SLOT = 160, TILE_AT = 80, TAG_AT = 144;
    *reinterpret_cast<volatile uint32_t*>(asc + OA + TAG_AT) = 1;
#else
    *reinterpret_cast<volatile uint32_t*>(asc + OA_TAG) = 1;
#endif
#ifdef DL_DEBUG
    constexpr uint32_t DBG = get_named_compile_time_arg_val("aoff_dbg");      // words 64..: this kernel's samples
    volatile uint32_t* const ts = reinterpret_cast<volatile uint32_t*>(asc + DBG + 256);
    volatile tt_reg_ptr uint32_t* const clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    uint32_t nts = 0;
#define DA_TS() (ts[nts++] = clk[0])
#else
#define DA_TS()
#endif

    // 16 values. Eight loads, eight stores: a word copied in a loop through volatile pointers took 16 cycles
    // (dl_test.py dl_debug=1: 1.28 us for the 112 words of message 1). The memory the NoC writes is read after
    // DA_MEM(), and DA_MEM() follows the copies before the compute kernel is told.
#define DA_MEM() __asm__ __volatile__("" ::: "memory")
    auto copy16 = [](uint32_t dst, uint32_t src) __attribute__((always_inline)) {
        uint32_t* const d = reinterpret_cast<uint32_t*>(dst);
        const uint32_t* const s = reinterpret_cast<const uint32_t*>(src);
        const uint32_t a0 = s[0], a1 = s[1], a2 = s[2], a3 = s[3], a4 = s[4], a5 = s[5], a6 = s[6], a7 = s[7];
        d[0] = a0;
        d[1] = a1;
        d[2] = a2;
        d[3] = a3;
        d[4] = a4;
        d[5] = a5;
        d[6] = a6;
        d[7] = a7;
    };
    auto send_result = [&](uint32_t kind) {               // row 0 of the two result tiles, dense, to the ring
#if defined(DA_TAGW) && DA_TAGW >= 2
        if (kind == 2) {
            // the staging area is rewritten: the writes of the first result must have read it (their acknowledgements
            // are back - long since, so this costs two counter reads; the source-side "sent" counter is incremented
            // before the reads are complete, Counters.md)
            noc_async_write_barrier();
            fan_barrier();
        }
#endif
#if defined(DA_TAGW) && DA_TAGW >= 3
        set_oa_tags(kind);
#endif
        out_dfb.wait_front(2);
        DA_MEM();
        const uint32_t res = out_dfb.get_read_ptr();
        for (uint32_t t = 0; t < 2; t++) {
            for (uint32_t f = 0; f < 2; f++) {
#ifdef DA_TAGW
                copy16(asc + OA + t * TILE_AT + f * 32, res + t * OUT_TILE + f * OUT_FACE);
#else
                copy16(asc + OA + (2 * t + f) * 32, res + t * OUT_TILE + f * OUT_FACE);
#endif
            }
        }
        DA_MEM();
        out_dfb.pop_front(2);
        DA_TS();                                          // result here, copied
#ifdef DA_LATE
        // test only (fused.py DA_LATE): one sender's result(s) this many ticks late
        if (idx == DA_LATE_IDX && (kind & DA_LATE_KINDS)) {
            volatile tt_reg_ptr uint32_t* const wc = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
            const uint32_t t0 = wc[0];
            while (wc[0] - t0 < (uint32_t)(DA_LATE)) {
            }
        }
#endif
#ifdef DA_TAGW
        fan_write(RING, N, asc + OA, lsc + GAT + idx * SLOT, SLOT);
#else
        fan_write(RING, N, asc + OA, lsc + GA + idx * 128, 128);
        fan_write(RING, N, asc + OA_TAG, lsc + TAG_A + idx * 16, 4);
#endif
        DA_TS();                                          // writes issued
    };
    auto query = [&]() {                                  // 64 dense values at the head of the inbox -> row 0 of q tiles
        DA_MEM();
        for (uint32_t t = 0; t < 2; t++) {
            for (uint32_t f = 0; f < 2; f++) {
                copy16(qpad + (1 + t) * tile_bytes + f * face_bytes, asc + IB + (2 * t + f) * 32);
            }
        }
    };

    fan_init();
    pos_dfb.reserve_back(1);
    const uint32_t pos_ptr = pos_dfb.get_write_ptr();
    noc_async_read(pos_acc.get_noc_addr(0), pos_ptr, 4);
#ifdef DA_LNS
    stats(0);                                             // the q/k/v norm (its slots came with the stream)
#endif

    // ---- message 1: self attention
#if defined(DA_Q4) && !defined(DA_W40Q)
    // fused.py DA_Q4 without DL_W40=1: one write of 448 B, the number in each of the four units at 384..447
    while (t1[0] != 1 || t1[4] != 1 || t1[8] != 1 || t1[12] != 1) {
    }
    t1[0] = 0;
    t1[4] = 0;
    t1[8] = 0;
    t1[12] = 0;
#elif defined(DA_M1)
    // fused.py DA_M1: the ring core's 256 B (number in the units at 192..255) and the helper's (448..511)
    {
        volatile uint32_t* const ta = reinterpret_cast<volatile uint32_t*>(asc + IB + 192);
        volatile uint32_t* const tb = reinterpret_cast<volatile uint32_t*>(asc + IB + 448);
#ifdef DL_DEBUG
        {   // measurement: when each of the two pieces is complete (debug words 80, 81)
            uint32_t ra = 0, rb = 0;
            while (!ra || !rb) {
                if (!ra && ta[12] == 1 && ta[0] == 1 && ta[4] == 1 && ta[8] == 1) {
                    ra = clk[0];
                }
                if (!rb && tb[12] == 1 && tb[0] == 1 && tb[4] == 1 && tb[8] == 1) {
                    rb = clk[0];
                }
            }
            ts[16] = ra;
            ts[17] = rb;
        }
#endif
        while (ta[0] != 1 || ta[4] != 1 || ta[8] != 1 || ta[12] != 1 || tb[0] != 1 || tb[4] != 1 || tb[8] != 1 ||
               tb[12] != 1) {
        }
        ta[0] = 0;
        ta[4] = 0;
        ta[8] = 0;
        ta[12] = 0;
        tb[0] = 0;
        tb[4] = 0;
        tb[8] = 0;
        tb[12] = 0;
    }
#else
    while (t1[0] != 1) {
    }
    t1[0] = 0;
#endif
#if defined(DA_W40Q) && !defined(DA_M1)
    // DL_W40Q: bytes 192..383 of the message come from the head's helper core (the partner ring), with a tag of its own
    {
        volatile uint32_t* const t1b = reinterpret_cast<volatile uint32_t*>(asc + get_named_compile_time_arg_val("aoff_t1b"));
        while (t1b[0] != 1) {
        }
        t1b[0] = 0;
    }
#endif
    DA_TS();                                              // message 1 here
    noc_async_read_barrier();
    uint32_t pos = *reinterpret_cast<volatile uint32_t*>(pos_ptr);
    if (pos >= NT * 32) {
        pos = NT * 32 - 1;
    }
    const uint32_t c = pos >> 5, r = pos & 31;
    const uint32_t row_off = (r >> 4) * 2 * face_bytes + (r & 15) * 32;        // row r of the left face of a tile
    query();
#ifdef DA_M1
    // inbox: q 0..127, k tile 0 128..191, (numbers), k tile 1 256..319, v 320..447, (numbers)
    for (uint32_t j = 0; j < 2; j++) {
        for (uint32_t f = 0; f < 2; f++) {
            copy16(k_addr + (j * NT + c) * tile_bytes + row_off + f * face_bytes, asc + IB + 128 + 128 * j + f * 32);
            copy16(v_addr + (c * 2 + j) * tile_bytes + row_off + f * face_bytes, asc + IB + 320 + (2 * j + f) * 32);
        }
    }
#else
    for (uint32_t j = 0; j < 2; j++) {
        for (uint32_t f = 0; f < 2; f++) {
            copy16(k_addr + (j * NT + c) * tile_bytes + row_off + f * face_bytes, asc + IB + 128 + (2 * j + f) * 32);
            copy16(v_addr + (c * 2 + j) * tile_bytes + row_off + f * face_bytes, asc + IB + 256 + (2 * j + f) * 32);
        }
    }
#endif
    // mask row, two columns per word: columns 0..r open
    uint32_t* const m = reinterpret_cast<uint32_t*>(mrow_addr);
    const uint32_t wr = r >> 1, at_r = (r & 1) ? 0 : (neg << 16);
    for (uint32_t w = 0; w < 16; w++) {
        m[(w >> 3) * (face_bytes / 4) + (w & 7)] = w < wr ? 0 : (w > wr ? (neg | (neg << 16)) : at_r);
    }
    DA_MEM();
    t2[0] = 0;                     // it held key values of message 1
#ifdef DA_Q4
    t2[4] = 0;                     // (DA_Q4: all four units of message 2's number)
    t2[8] = 0;
    t2[12] = 0;
#endif
    DA_TS();                                              // rows in place
#ifdef DA_KV_ONLY
    // only the cache rows were wanted: no self attention (the compute kernel does nothing), no message 2
    noc_async_write_barrier();
    fan_barrier();
    return;
#endif
    pos_dfb.push_back(1);
    send_result(1);
#ifdef DA_LNS
    stats(1);                                             // the cross-q norm (slots sent after the self-attention output)
#endif

    // ---- message 2: cross attention
#ifdef DA_Q4
    // fused.py DA_Q4: the number in each of the four units behind the values (one per write stream of the NIU)
    while (t2[0] != 2 || t2[4] != 2 || t2[8] != 2 || t2[12] != 2) {
    }
    t2[0] = 0;
    t2[4] = 0;
    t2[8] = 0;
    t2[12] = 0;
#else
    while (t2[0] != 2) {
    }
    t2[0] = 0;
#endif
    DA_TS();                                              // message 2 here
    query();
    DA_MEM();
    sync_dfb.reserve_back(1);
    sync_dfb.push_back(1);
    DA_TS();
    send_result(2);
#ifdef DA_LNS
    stats(2);                                             // the fc1 norm
#endif
    noc_async_write_barrier();
    fan_barrier();
}
