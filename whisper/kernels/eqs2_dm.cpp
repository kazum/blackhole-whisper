// Data movement of the encoder Q/K/V program for our attention with two lanes (enc_lane.h), both processors from
// this one source: PROC 0 = processor 0 / NoC 0, PROC 1 = processor 1 / NoC 1. What eqs_io.cpp + efc1_w.cpp (with
// EQS_KSEND) do on one lane each:
//   x        this core's shard to slot cx of the row's cores          owner: processor cx & 1
//   weights  this core's tenth of every group, DRAM -> column         owner: processor cy & 1
//   V, K     this core's tiles of the column's arenas -> column       owner: processor cy & 1, V before K,
//            both only when the column's last weights are through (a multicast in their way holds the last group up)
// Processor 0 alone talks to the compute kernel (tokens per weight group, a token per packed sub-block) and tells
// the lane heads when this core is past a group; it raises `vrdy` / `krdy` when the core's V / K tiles are packed
// (V with the rows beyond the sequence zeroed), which is what an owner on processor 1 waits for.
// The program ends when the V and K tiles of all 10 cores of the column have arrived here.
// Weight slots: group g lives in slot `wloc` nibble g (0 = the slot that outlives the programs, "pre"; i = slot i - 1
// of the scratch). When pre holds this layer's first group (fetched while the previous fc1 program computed: its
// word behind the slot says so), the program starts with nothing but the row's x on the NoC. The tags of that group
// then hold the generation of the fetch (the weights' id) instead of 1: enc_lane.h, Prefetch and Weights::e0.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "internal/risc_attribs.h"
#include "enc_lane.h"

#ifndef PROC
#error "PROC = 0 or 1"
#endif
// DRAM reads while the row's x is on its way: 0 = as soon as possible, 1 = only the first group's, 2 = none.
// esd_test.py, 40 calls, end of the slowest core: with 0 and 1 the x of a row is complete after 8 us in some calls
// and after 19 in others (the read data and the row multicasts share links; end 44.7 .. 58.9 us, median 47.5);
// with 2 always after 4.7 us (end 46.9 .. 48.1, median 47.4).
#ifndef LANE_RD
#define LANE_RD 2
#endif

void kernel_main() {
    constexpr uint32_t XS = get_named_compile_time_arg_val("xs");          // bytes of an x slot
    constexpr uint32_t NX = get_named_compile_time_arg_val("nx");
    constexpr uint32_t NY = get_named_compile_time_arg_val("ny");
    constexpr uint32_t NG = get_named_compile_time_arg_val("ng");
    constexpr uint32_t WLOC = get_named_compile_time_arg_val("wloc");      // slot of group g: nibble g
    constexpr uint32_t N_ACK = get_named_compile_time_arg_val("n_ack");    // groups whose end somebody waits for
    constexpr uint32_t SLOT = get_named_compile_time_arg_val("slot");
    constexpr uint32_t PIECE = get_named_compile_time_arg_val("piece");
    constexpr uint32_t T_W = get_named_compile_time_arg_val("t_w");        // offsets in the tag tensor
    constexpr uint32_t T_ONE = get_named_compile_time_arg_val("t_one");
    constexpr uint32_t T_DONE = get_named_compile_time_arg_val("t_done");
    constexpr uint32_t T_SEM = get_named_compile_time_arg_val("t_sem");
    constexpr uint32_t T_COL = get_named_compile_time_arg_val("t_col");    // 2 x NY column tags (V, K)
    constexpr uint32_t T_KRDY = get_named_compile_time_arg_val("t_krdy");
    constexpr uint32_t T_VRDY = get_named_compile_time_arg_val("t_vrdy");
    constexpr uint32_t TILE_B = get_named_compile_time_arg_val("tile_b");  // bytes of an 8-bit tile
    constexpr uint32_t KT = get_named_compile_time_arg_val("kt");          // key tile rows (47)
    constexpr uint32_t N_DIST = 2;                                         // groups that are distributed (V, K)
    constexpr auto wg_args = TensorAccessorArgs<0>();

    uint32_t a = 0;
    const uint32_t cx = get_arg_val<uint32_t>(a++);
    const uint32_t cy = get_arg_val<uint32_t>(a++);
    lane::Rect row, col;                                       // in this NoC's order
    row.xs = get_arg_val<uint32_t>(a++), row.ys = get_arg_val<uint32_t>(a++);
    row.xe = get_arg_val<uint32_t>(a++), row.ye = get_arg_val<uint32_t>(a++);
    col.xs = get_arg_val<uint32_t>(a++), col.ys = get_arg_val<uint32_t>(a++);
    col.xe = get_arg_val<uint32_t>(a++), col.ye = get_arg_val<uint32_t>(a++);
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);        // this core's shard of x
    const uint32_t base = get_arg_val<uint32_t>(a++);          // x slots, then the weight slots
    const uint32_t tg = get_arg_val<uint32_t>(a++);
    const uint32_t m_rows = get_arg_val<uint32_t>(a++);        // tile rows that exist on this core
    const uint32_t ka = get_arg_val<uint32_t>(a++);            // this core's copy of the K arena
    const uint32_t va = get_arg_val<uint32_t>(a++);            // ... of the V arena
    const uint32_t k0 = get_arg_val<uint32_t>(a++);            // this core's first key tile row
    const uint32_t page0 = get_arg_val<uint32_t>(a++);
    const auto wg = TensorAccessor(wg_args, get_arg_val<uint32_t>(a++));
    [[maybe_unused]] const uint32_t h0x = get_arg_val<uint32_t>(a++), h0y = get_arg_val<uint32_t>(a++);   // the lane heads
    [[maybe_unused]] const uint32_t h1x = get_arg_val<uint32_t>(a++), h1y = get_arg_val<uint32_t>(a++);
    const uint32_t pre = get_arg_val<uint32_t>(a++);           // the slot that outlives the programs (0: none)
    const uint32_t wid = get_arg_val<uint32_t>(a++);           // what its owner word says when it holds this layer's group 0
    volatile uint32_t* const owner = reinterpret_cast<volatile uint32_t*>(pre + SLOT);
    const bool pre_hit = pre != 0 && owner[0] == wid;          // (nobody writes that word before both processors are here)

    volatile uint32_t* const tx = reinterpret_cast<volatile uint32_t*>(tg);
    volatile uint32_t* const tw = reinterpret_cast<volatile uint32_t*>(tg + T_W);
    volatile uint32_t* const done = reinterpret_cast<volatile uint32_t*>(tg + T_DONE);
    volatile uint32_t* const sem = reinterpret_cast<volatile uint32_t*>(tg + T_SEM);
    [[maybe_unused]] volatile uint32_t* const tc = reinterpret_cast<volatile uint32_t*>(tg + T_COL);
    volatile uint32_t* const krdy = reinterpret_cast<volatile uint32_t*>(tg + T_KRDY);
    volatile uint32_t* const vrdy = reinterpret_cast<volatile uint32_t*>(tg + T_VRDY);
#ifdef EF_DEBUG
#ifndef EQ_DBG_A
#define EQ_DBG_A 6
#endif
#ifndef EQ_DBG_B
#define EQ_DBG_B 8
#endif
    constexpr uint32_t T_DBG = get_named_compile_time_arg_val("t_dbg");
    volatile uint32_t* const ts = reinterpret_cast<volatile uint32_t*>(tg + T_DBG);       // words 0..15: as eqs_io.cpp
    volatile uint32_t* const ws = ts + 16;                                                // 16..31: as efc1_w.cpp
    volatile tt_reg_ptr uint32_t* const clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
#define EF_TS(i) (ts[i] = clk[0])
#define EF_WS(i) (ws[i] = clk[0])
#else
#define EF_TS(i)
#define EF_WS(i)
#endif
    const bool x_mine = (cx & 1) == PROC, c_mine = (cy & 1) == PROC;
    if (PROC == 0) {
#ifdef EF_DEBUG
        const uint32_t now = clk[0];                           // back-to-back calls: what lies between two kernels
        ws[11] = now - ts[0];                                  // the previous call's start to this one's
        ws[12] = now - ts[9];                                  // the previous call's last statement to this start
#endif
        EF_TS(0);
    }
    if (c_mine) {
        EF_WS(0);
    }

    lane::Send xs{row, NX, cx, tg, tg + T_ONE, !x_mine};
    lane::Weights<decltype(wg)> wl;
    wl.col = col;
    wl.ny = NY, wl.ng = NG, wl.cy = cy;
    wl.off = cy * PIECE, wl.len = cy == NY - 1 ? SLOT - cy * PIECE : PIECE;
    for (uint32_t g = 0; g < NG; g++) {
        const uint32_t l = (WLOC >> (4 * g)) & 15;
        wl.loc[g] = l == 0 ? pre : base + NX * XS + (l - 1) * SLOT;
        wl.need[g] = 0;
        for (uint32_t h = 0; h < g; h++) {                     // the last group before g in the same slot
            if (((WLOC >> (4 * h)) & 15) == l) {
                wl.need[g] = h + 1;
            }
        }
    }
    wl.page0 = page0, wl.pages_g = NX * NY;
    wl.tw = tg + T_W, wl.one = tg + T_ONE;
    wl.e0 = pre_hit ? wid : 1;                                 // (pre_hit: the fetch ahead's tags, all 10 here)
    wl.done = done, wl.sem = sem;
    wl.rd = wl.rd_ok = pre_hit ? 1 : 0;
    wl.sd = c_mine ? wl.rd : NG;
#ifdef EF_DEBUG
    wl.ts = ws, wl.clk = clk;
#endif
    lane::Send vs{col, NY, cy, tg + T_COL, tg + T_ONE, !c_mine};
    lane::Send ks{col, NY, cy, tg + T_COL + NY * 16, tg + T_ONE, !c_mine};

#if PROC == 0
    constexpr uint32_t cb_rx = get_named_compile_time_arg_val("cb_rx");
    constexpr uint32_t cb_tok = get_named_compile_time_arg_val("cb_tok");
    constexpr uint32_t PAD = get_named_compile_time_arg_val("pad");        // padding rows of the last key tile
    DataflowBuffer rx(cb_rx);
    DataflowBuffer tok(cb_tok);
    const uint32_t n_tok = m_rows * NG;
    uint32_t pushed = 0, acked = 0, toks = 0, flags = 0;
    bool all_in = false;
#ifdef ENC_EARLY
    // ENC_EARLY = n (enc_fc1.early_defs): group 0 gets two tokens, the first when its weights and the x slots
    // 0 .. n - 1 are here (eqs_compute.cpp starts tile row 0 on them), the second when the whole of x is (the same
    // condition as the one token without the switch). x slot c is complete when its tag tx[c] is set (the tag
    // follows the data on the same path). Nothing else moves: the columns still wait for x_all.
    bool early = false;
#endif
#ifdef EF_DEBUG
    bool seen_a = false, seen_b = false, seen_x = false;
#endif
    lane::start_delay(cx, cy);
    // (No clearing of the tags of group 0 when the fetch ahead is not used, as in the first layer: it raced with the
    //  column's first tags of this program's own fetch. Stale tags of a fetch ahead hold its weights' id, never 1.)
#endif

    bool x_all = false;
    for ([[maybe_unused]] uint32_t it = 0;; it++) {
        // ---- this processor's lanes
        if (!xs.sent && xs.turn()) {
            EF_TS(1);                                          // this core's turn
            xs.data(x_addr, base + cx * XS, XS);
            xs.tag();
            xs.sent = true;
            EF_TS(2);                                          // own shard queued
        }
        if (!x_all) {                                          // columns only when the row's x is through
            uint32_t n = 0;
            for (uint32_t c = 0; c < NX; c++) {
                n += tx[c * 4];
            }
            x_all = n == NX;
        }
#if LANE_RD == 0
        wl.step(wg, x_all);
#elif LANE_RD == 1
        wl.step(wg, x_all, x_all || wl.rd == 0);
#else
        wl.step(wg, x_all, x_all);
#endif
        if (!vs.sent && vrdy[0] != 0 && tw[(NG * NY - 1) * 4] != 0 && tw[(NG * NY - 2) * 4] != 0 && vs.turn()) {
            const uint32_t ad = va + k0 * 5 * TILE_B;          // 5 tiles per key tile row: [v head 0 | ones | v head 1]
            vs.data(ad, ad, m_rows * 5 * TILE_B);
            vs.tag();
            vs.sent = true;
            EF_TS(13);                                         // V queued
        }
        if (!ks.sent && vs.sent && krdy[0] != 0 && ks.turn()) {
            for (uint32_t i = 0; i < 4; i++) {                 // tile (h, c, k) at (2h + c) * KT + k: 4 runs of m_rows tiles
                const uint32_t ad = ka + (i * KT + k0) * TILE_B;
                ks.data(ad, ad, m_rows * TILE_B);
            }
            ks.tag();
            ks.sent = true;
            EF_WS(10);                                         // K queued
        }
#if PROC == 0
#ifdef EF_DEBUG
        {                                                      // x slots 0 .. k - 1 here: k = EQ_DBG_A, EQ_DBG_B; all
            uint32_t k = 0;
            while (k < NX && tx[k * 4] != 0) {
                k++;
            }
            if (!seen_a && k >= EQ_DBG_A) {
                seen_a = true;
                EF_TS(6);
            }
            if (!seen_b && k >= EQ_DBG_B) {
                seen_b = true;
                EF_TS(7);
            }
            if (!seen_x && x_all) {
                seen_x = true;
                EF_TS(15);
            }
        }
#endif
        // ---- the compute kernel
#ifdef ENC_EARLY
        if (!early) {
            uint32_t ok = 0;
            for (uint32_t c = 0; c < NY; c++) {
                ok += wl.tag_in(c);
            }
            for (uint32_t c = 0; c < (uint32_t)ENC_EARLY; c++) {
                ok += tx[c * 4] != 0;
            }
            if (ok == NY + (uint32_t)ENC_EARLY) {
                rx.reserve_back(1);
                rx.push_back(1);
                early = true;
            }
        }
#endif
        if (pushed < NG) {
            uint32_t ok = 0;
            for (uint32_t c = 0; c < NY; c++) {                // the 10 pieces of group `pushed`
                ok += wl.tag_in(pushed * NY + c);
            }
            if (ok == NY) {
#ifdef ENC_EARLY
                if (x_all && early) {
#else
                if (x_all) {
#endif
                    EF_TS(3 + pushed);                         // group usable
                    rx.reserve_back(1);
                    rx.push_back(1);
                    pushed++;
                }
            }
        }
        if (acked < N_ACK && done[0] > acked) {                // the compute kernel is past group `acked`
            if (cy != 0) {
                noc_semaphore_inc(get_noc_addr(h0x, h0y, tg + T_SEM + 16 * acked), 1);
            }
            if (cy != 1) {
                noc_semaphore_inc(get_noc_addr(h1x, h1y, tg + T_SEM + 16 * acked), 1);
            }
            acked++;
        }
        if (toks < n_tok && tok.pages_available_at_front(1)) { // a sub-block is packed
            tok.pop_front(1);
            toks++;
            if (toks == n_tok) {
                EF_TS(10);                                     // the compute kernel is done
            }
        }
        if (flags == 0 && toks >= m_rows) {                    // V (group 0) is complete in this core's arena
            if (PAD != 0 && k0 + m_rows == KT) {               // 8-bit tile: 64 exponent bytes, then 4 faces of 16 x 16
                for (uint32_t j = 0; j < 5; j++) {
                    if (j == 2) {
                        continue;                              // (the ones)
                    }
                    const uint32_t t = va + ((KT - 1) * 5 + j) * TILE_B + 64;
                    for (uint32_t f = 2; f < 4; f++) {
                        volatile uint32_t* const p = reinterpret_cast<volatile uint32_t*>(t + f * 256 + (16 - PAD) * 16);
                        for (uint32_t w = 0; w < PAD * 4; w++) {
                            p[w] = 0;
                        }
                    }
                }
            }
            vrdy[0] = 1;
            flags = 1;
        }
        if (flags == 1 && toks >= 2 * m_rows) {                // K (group 1) is packed
            krdy[0] = 1;
            flags = 2;
            EF_TS(14);
        }
        if (flags == 2 && !all_in) {
            uint32_t n = 0;
            for (uint32_t c = 0; c < N_DIST * NY; c++) {
                n += tc[c * 4];
            }
            all_in = n == N_DIST * NY;
        }
        if (pushed == NG && acked == N_ACK && toks == n_tok && all_in && xs.sent && wl.finished() && ks.sent) {
            break;
        }
#else
        if (xs.sent && wl.finished() && ks.sent) {
            break;
        }
#endif
#ifdef EF_DEBUG
        if (it > 30000000) {                                   // never hang while debugging: leave a mark instead
#if PROC == 0
            ts[12] = 0xDEAD0000u | (pushed << 16) | (acked << 12) | (flags << 8) | toks;
#else
            ws[14] = 0xDEAD1000u | (wl.rd << 16) | (wl.sd << 12) | (uint32_t(xs.sent) << 8) | (uint32_t(vs.sent) << 4) | uint32_t(ks.sent);
#endif
            break;
        }
#endif
    }
#if PROC == 0
    EF_TS(8);                                                  // everything of the column has arrived
    // Everything of this call has arrived here, and both processors are past their last wait: reset.
    // (processor 1 left its loop before the last tag it sent came back, i.e. before all_in)
    for (uint32_t c = 0; c < NX; c++) {
        tx[c * 4] = 0;
    }
    for (uint32_t c = 0; c < NG * NY; c++) {
        tw[c * 4] = 0;
    }
    for (uint32_t c = 0; c < N_DIST * NY; c++) {
        tc[c * 4] = 0;
    }
    done[0] = 0;
    krdy[0] = 0;
    vrdy[0] = 0;
    if (cy < 2) {
        sem[0] = 0;
        sem[4] = 0;
    }
    if (pre != 0) {
        owner[0] = 0;                                          // the slot holds the last group that went into it
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    EF_TS(9);                                                  // everything sent
#else
    noc_async_write_barrier();
#endif
}
