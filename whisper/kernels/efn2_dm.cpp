// Data movement of the encoder's fused "add + layer norm + fc1" program with two lanes (enc_lane.h), both
// processors from this one source: PROC 0 = processor 0 / NoC 0, PROC 1 = processor 1 / NoC 1. What efn_io.cpp and
// efn_w.cpp do on one lane each:
//   1  the row's sums of squares (as ean_io.cpp): this core's partial sums go to slot cx of the row's cores as two
//      short unicast writes each, half of the row from each processor; processor 0 hears from the compute kernel
//      (cb_txe: "partial sums written", later "x is in its slot") and tells it when all 10 slots are here (cb_rxe).
//   2  x: this core's shard, packed into slot cx of its own x buffer, to the row            owner: processor cx & 1
//   3  weights: this core's tenth of every group, DRAM -> column                            owner: processor cy & 1
// One direction at a time on a NoC (enc_lane.h): the rows carry x as soon as it is packed (`xrdy`, raised by
// processor 0), the columns carry weights only when the row's x is complete. (Weights down the columns until the
// core's own x is packed, so that the first group is through before x: the cores of a row are ready up to 2 us
// apart, columns and rows met, and x was complete after 35 us in some calls: 77 - 80 us per call instead of 69.)
// Tokens to the compute kernel: cb_rx, one per weight group (the first only when the whole of x is here as well).
// Weight slots (enc_lane.h): group g lives in slot `wloc` nibble g; 0 = the slot that outlives the programs ("pre").
// When the attention program has fetched this layer's group 0 into it (kernels/epf_dm.cpp; the word behind the slot
// says so), the compute starts as soon as the row's x is complete. And when this core's compute kernel is past that
// group, the slot takes group 0 of the weights that are needed next (the next layer's Q/K/V), behind this program's
// last group: lane::Prefetch. Its tags carry the generation of the fetch (the id of those weights); this program's
// own tags of group 0 are compared with `e0` (that id if the fetch ahead is used, else 1): enc_lane.h.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "internal/risc_attribs.h"
#include "enc_lane.h"
#if defined(ENC_XG) || defined(XG_LATE_TICKS)
#include "ean_xg.h"                                            // ENC_XG: the exchange in its guaranteed form (see there)
#endif

#ifndef PROC
#error "PROC = 0 or 1"
#endif
// (efn_test.py: 63.8 - 64.1 us per call with 0, 63.1 with 1: reads from the start slow the exchange down;
//  2 = no read before the row's x is complete)
#ifndef EFN_RD0
#define EFN_RD0 1
#endif

void kernel_main() {
    constexpr uint32_t XS = get_named_compile_time_arg_val("xs");          // bytes of an x slot
    constexpr uint32_t NX = get_named_compile_time_arg_val("nx");
    constexpr uint32_t NY = get_named_compile_time_arg_val("ny");
    constexpr uint32_t NG = get_named_compile_time_arg_val("ng");
    constexpr uint32_t WLOC = get_named_compile_time_arg_val("wloc");      // slot of group g: nibble g
    constexpr uint32_t N_ACK = get_named_compile_time_arg_val("n_ack");    // groups whose end somebody waits for
    constexpr uint32_t T_W2 = get_named_compile_time_arg_val("t_w2");      // weight tags in the next program's state tensor
    constexpr uint32_t SLOT = get_named_compile_time_arg_val("slot");
    constexpr uint32_t PIECE = get_named_compile_time_arg_val("piece");
    constexpr uint32_t T_W = get_named_compile_time_arg_val("t_w");        // offsets in fc1's tag tensor
    constexpr uint32_t T_ONE = get_named_compile_time_arg_val("t_one");
    constexpr uint32_t T_DONE = get_named_compile_time_arg_val("t_done");
    constexpr uint32_t T_SEM = get_named_compile_time_arg_val("t_sem");
    constexpr uint32_t T_XRDY = get_named_compile_time_arg_val("t_xrdy");
    constexpr uint32_t E_SLOT = get_named_compile_time_arg_val("e_slot");  // the sums of squares: slot stride (data, tag, padding)
    constexpr uint32_t E_TAG = get_named_compile_time_arg_val("e_tag");    // offset of the tag in a slot
    constexpr uint32_t O_OWN = get_named_compile_time_arg_val("o_own");    // offsets in the add + norm state tensor
    constexpr uint32_t O_SL = get_named_compile_time_arg_val("o_sl");
    constexpr uint32_t O_GO = get_named_compile_time_arg_val("o_go");
    constexpr auto wg_args = TensorAccessorArgs<0>();
    constexpr auto nwg_args = TensorAccessorArgs<wg_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t cx = get_arg_val<uint32_t>(a++);
    const uint32_t cy = get_arg_val<uint32_t>(a++);
    lane::Rect row, col;                                       // in this NoC's order
    row.xs = get_arg_val<uint32_t>(a++), row.ys = get_arg_val<uint32_t>(a++);
    row.xe = get_arg_val<uint32_t>(a++), row.ye = get_arg_val<uint32_t>(a++);
    col.xs = get_arg_val<uint32_t>(a++), col.ys = get_arg_val<uint32_t>(a++);
    col.xe = get_arg_val<uint32_t>(a++), col.ye = get_arg_val<uint32_t>(a++);
    const uint32_t base = get_arg_val<uint32_t>(a++);          // x slots, then the weight slots
    const uint32_t tg = get_arg_val<uint32_t>(a++);
    const uint32_t page0 = get_arg_val<uint32_t>(a++);
    const auto wg = TensorAccessor(wg_args, get_arg_val<uint32_t>(a++));
    [[maybe_unused]] const uint32_t h0x = get_arg_val<uint32_t>(a++), h0y = get_arg_val<uint32_t>(a++);   // the lane heads
    [[maybe_unused]] const uint32_t h1x = get_arg_val<uint32_t>(a++), h1y = get_arg_val<uint32_t>(a++);
    const uint32_t st = get_arg_val<uint32_t>(a++);            // add + norm state
    const uint32_t ny = get_arg_val<uint32_t>(a++);            // NoC y of this core row
    const uint32_t pre = get_arg_val<uint32_t>(a++);           // the slot that outlives the programs (0: none)
    const uint32_t wid = get_arg_val<uint32_t>(a++);           // what its owner word says when it holds this layer's group 0
    const uint32_t nwg_addr = get_arg_val<uint32_t>(a++);      // the weights whose group 0 goes there next (0: none)
    const auto nwg = TensorAccessor(nwg_args, nwg_addr);
    const uint32_t ntg = get_arg_val<uint32_t>(a++);           // ... the state tensor of their program
    const uint32_t nid = get_arg_val<uint32_t>(a++);           // ... and their id (the generation of that fetch's tags)
    const uint32_t n_dst = get_arg_val<uint32_t>(a++);         // then the NoC x of this processor's destinations
    volatile uint32_t* const owner = reinterpret_cast<volatile uint32_t*>(pre + SLOT);
    const bool pre_hit = pre != 0 && owner[0] == wid;          // (nobody writes that word before both processors are here)
    const uint32_t dsts = a;

    volatile uint32_t* const tx = reinterpret_cast<volatile uint32_t*>(tg);
    [[maybe_unused]] volatile uint32_t* const tw = reinterpret_cast<volatile uint32_t*>(tg + T_W);
    volatile uint32_t* const done = reinterpret_cast<volatile uint32_t*>(tg + T_DONE);
    volatile uint32_t* const sem = reinterpret_cast<volatile uint32_t*>(tg + T_SEM);
    volatile uint32_t* const xrdy = reinterpret_cast<volatile uint32_t*>(tg + T_XRDY);
    volatile uint32_t* const go = reinterpret_cast<volatile uint32_t*>(st + O_GO);
#ifdef EF_DEBUG
#ifndef EQ_DBG_A
#define EQ_DBG_A 6
#endif
#ifndef EQ_DBG_B
#define EQ_DBG_B 8
#endif
    constexpr uint32_t T_DBG = get_named_compile_time_arg_val("t_dbg");
    constexpr uint32_t O_DBG = get_named_compile_time_arg_val("o_dbg");
    volatile uint32_t* const ts = reinterpret_cast<volatile uint32_t*>(tg + T_DBG);              // fc1's stamps
    volatile uint32_t* const ws = ts + 16;                                                       // the weights'
    [[maybe_unused]] volatile uint32_t* const es = reinterpret_cast<volatile uint32_t*>(st + O_DBG) + 16;   // the exchange's
    volatile tt_reg_ptr uint32_t* const clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
#define EF_TS(i) (ts[i] = clk[0])
#define EF_WS(i) (ws[i] = clk[0])
#define EAN_TS(i) (es[i] = clk[0])
#else
#define EF_TS(i)
#define EF_WS(i)
#define EAN_TS(i)
#endif
    const bool x_mine = (cx & 1) == PROC, c_mine = (cy & 1) == PROC;
    if (PROC == 0) {
#ifdef EF_DEBUG
        const uint32_t now = clk[0];                           // back-to-back calls: what lies between two kernels
        ts[13] = now - ts[0];                                  // the previous call's start to this one's
        ts[14] = now - ts[8];                                  // the previous call's last statement to this start
#endif
        EF_TS(0);
        EAN_TS(0);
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
    const uint32_t first = pre_hit ? 1 : 0;                    // the first group this program fetches itself
    wl.rd = wl.rd_ok = first;
    wl.sd = c_mine ? first : NG;
    // group 0 of the next program's weights, into pre behind this program's last group
    lane::Prefetch<decltype(nwg)> pf{col, NY, cy, pre + wl.off, wl.len, page0, ntg + T_W2, pre + SLOT + 16, nid,
                                     (nwg_addr != 0 && c_mine) ? 0u : 3u};
#ifdef EF_DEBUG
    wl.ts = ws, wl.clk = clk;
#endif
#ifdef ENC_XG
    constexpr uint32_t E_LEN1 = exg::len1<E_TAG>(), E_LEN2 = exg::len2<E_TAG>();   // four tags in each (ean_xg.h)
#else
    constexpr uint32_t E_LEN1 = E_TAG - 1024, E_LEN2 = E_SLOT - 1024;
#endif
    const auto exchange = [&]() {                              // same path for both halves: the one with the tag arrives last
#ifdef XG_LATE_TICKS
        if (cx == XG_LATE_CX && ny == XG_LATE_NY) {            // test only: second writes first, first writes late
            for (uint32_t i = 0; i < n_dst; i++) {
                const uint32_t x = get_arg_val<uint32_t>(dsts + i);
                noc_async_write(st + O_OWN + 1024, get_noc_addr(x, ny, st + O_SL + cx * E_SLOT + 1024), E_LEN2);
            }
            exg::late_wait(XG_LATE_TICKS);
            for (uint32_t i = 0; i < n_dst; i++) {
                const uint32_t x = get_arg_val<uint32_t>(dsts + i);
                noc_async_write(st + O_OWN, get_noc_addr(x, ny, st + O_SL + cx * E_SLOT), E_LEN1);
            }
            return;
        }
#endif
        for (uint32_t i = 0; i < n_dst; i++) {
            const uint32_t x = get_arg_val<uint32_t>(dsts + i);
            noc_async_write(st + O_OWN, get_noc_addr(x, ny, st + O_SL + cx * E_SLOT), E_LEN1);
            noc_async_write(st + O_OWN + 1024, get_noc_addr(x, ny, st + O_SL + cx * E_SLOT + 1024), E_LEN2);
        }
    };

#if PROC == 0
    constexpr uint32_t cb_rx = get_named_compile_time_arg_val("cb_rx");
    constexpr uint32_t cb_rxe = get_named_compile_time_arg_val("cb_rxe");
    constexpr uint32_t cb_txe = get_named_compile_time_arg_val("cb_txe");
    DataflowBuffer rx(cb_rx);
    DataflowBuffer q_all(cb_rxe);
    DataflowBuffer q_cmp(cb_txe);
#ifdef ENC_XG
    exg::Wait<E_TAG, E_SLOT, 0, NX / 2> e_wait;                // the lower half of the slots (ean_xg.h; go = 2: processor 1 has the upper half)
#else
    const auto etag = [&](uint32_t c) { return reinterpret_cast<volatile uint32_t*>(st + O_SL + c * E_SLOT + E_TAG); };
#endif
    uint32_t pushed = 0, acked = 0;
#ifdef EF_DEBUG
    bool seen = false;
    bool seen_a = false, seen_b = false, seen_x = false;
#endif
#ifdef ENC_EARLY
    // ENC_EARLY = n (enc_fc1.early_defs): group 0 gets two tokens, the first when its weights and the x slots
    // 0 .. n - 1 are here (efn_compute.cpp starts tile row 0 on them), the second when the whole of x is (the same
    // condition as the one token without the switch). Nothing else moves: the columns still wait for x_all.
    bool early = false;
#endif
    lane::start_delay(cx, cy);
    // (No clearing of this program's tags of group 0 when the fetch ahead is not used: it raced with the column's
    //  first tags of this program's own fetch. Stale tags of a fetch ahead hold its weights' id, never e0 = 1.)
    if (!pre_hit && pre != 0) {
        owner[0] = 0;
    }
    if (nwg_addr != 0) {
        // Tags of an earlier fetch into the next program's tags that nobody used (not in the encoder: there the next
        // program always runs in between, and clears them at its end; efn_test.py tail, for one). Unlike a clear of
        // this program's own tags this one cannot race with the tags it should keep: the first tag of this fetch is
        // sent by a lane head only when the 9 other cores of the column are past group 0 (sem[0], incremented by
        // their processor 0 behind this statement) and its own compute kernel is (rd_go: done[0], which needs a token
        // of this processor 0); every other tag follows a lane head's.
        for (uint32_t c = 0; c < NY; c++) {
            reinterpret_cast<volatile uint32_t*>(ntg + T_W2 + c * 16)[0] = 0;
        }
    }
#endif
#ifdef ENC_XG
#if PROC == 1
    exg::Wait<E_TAG, E_SLOT, NX / 2, NX> e_wait;
#endif
    uint32_t e_gen = 0;                                        // this program's tag value (ean_xg.h)
#endif
    uint32_t ex = 0;                                           // state of the exchange (see below)
    bool x_all = false;
    for ([[maybe_unused]] uint32_t it = 0;; it++) {
        // ---- 1: the sums of squares
#if PROC == 0
        if (ex == 0 && q_cmp.pages_available_at_front(1)) {   // cb_own is written
            q_cmp.pop_front(1);
#ifdef ENC_XG
            e_gen = exg::next_gen(go);                         // this program's tag value
            exg::set<E_TAG>(st + O_OWN, e_gen);                // the eight tag words of what is sent
#else
            reinterpret_cast<volatile uint32_t*>(st + O_OWN + E_TAG)[0] = 1;
#endif
            go[0] = 1;
            EAN_TS(1);
            exchange();
            EAN_TS(2);
            ex = 1;
        }
#ifdef ENC_XG
        if (ex == 1 && e_wait.step(st + O_SL, e_gen) && go[0] == 2) {
            EAN_TS(3);
            q_all.reserve_back(1);
            q_all.push_back(1);
            ex = 2;
        }
#else
        if (ex == 1) {
            uint32_t n = 0;
            for (uint32_t c = 0; c < NX; c++) {
                n += etag(c)[0] != 0;
            }
            if (n == NX) {
                EAN_TS(3);
                q_all.reserve_back(1);
                q_all.push_back(1);
                ex = 2;
            }
        }
#endif
        if (ex == 2 && q_cmp.pages_available_at_front(1)) {   // x of this core is in slot cx (the slots were read long ago)
            q_cmp.pop_front(1);
            EAN_TS(4);
#ifndef ENC_XG
            for (uint32_t c = 0; c < NX; c++) {
                etag(c)[0] = 0;
            }
#endif
            xrdy[0] = 1;
            ex = 3;
        }
        if (ex == 3 && go[0] == 2) {                           // processor 1 has seen it (it may have started late)
            go[0] = 0;
            ex = 4;
        }
#else
#ifdef ENC_XG
        if (ex == 0 && go[0] == 1) {
            e_gen = go[4];                                     // the tag value processor 0 has set
            exchange();
            ex = 1;
        }
        if (ex == 1 && e_wait.step(st + O_SL, e_gen)) {               // the upper half of the slots (ean_xg.h)
            go[0] = 2;                                         // processor 0 releases the compute kernel and clears go
            ex = 4;
        }
#else
        if (ex == 0 && go[0] == 1) {
            exchange();
            go[0] = 2;                                         // taken: processor 0 may clear it
            ex = 4;
        }
#endif
#endif
        // ---- 2, 3: this processor's lanes
        const bool x_rdy = xrdy[0] != 0;
        if (!xs.sent && x_rdy && xs.turn()) {
            EF_TS(1);                                          // this core's turn
            xs.data(base + cx * XS, base + cx * XS, XS);
            xs.tag();
            xs.sent = true;
            EF_TS(2);                                          // own shard queued
        }
        if (x_rdy && !x_all) {
            uint32_t n = 0;
            for (uint32_t c = 0; c < NX; c++) {
                n += tx[c * 4];
            }
            x_all = n == NX;
        }
        // The columns only behind x, as in eqs2_dm.cpp; the first group's pieces are read before it (EFN_RD0: 0 = at
        // once, 1 = when this processor's part of the exchange is on its way), the others after it.
        // (with group 0 fetched ahead there is no read at all before x is complete: no read data among the row
        //  multicasts, see eqs2_dm.cpp)
        wl.step(wg, x_all, x_all || (EFN_RD0 != 2 && !pre_hit && wl.rd == 0 && (EFN_RD0 == 0 || ex != 0)));
        // the next program's group 0: read when this core's own reads are in and its compute is past group 0, sent
        // behind the column's last group (heads: when the whole column is past group 0)
        if (!pf.sent()) {
            pf.step(nwg, owner, wl.read_all() && done[0] >= 1, wl.finished(),
                    sem[0] >= NY - 1 && wl.tag_in((NG - 1) * NY + NY - 2 + cy));
        }
#if PROC == 0
#ifdef EF_DEBUG
        if (x_rdy) {                                           // x slots 0 .. k - 1 here: k = EQ_DBG_A, EQ_DBG_B; all
            uint32_t k = 0;
            while (k < NX && tx[k * 4] != 0) {
                k++;
            }
            if (!seen_a && k >= EQ_DBG_A) {
                seen_a = true;
                EF_TS(15);
            }
            if (!seen_b && k >= EQ_DBG_B) {
                seen_b = true;
                EF_WS(13);
            }
            if (!seen_x && x_all) {
                seen_x = true;
                EF_WS(15);
            }
        }
#endif
        // ---- the compute kernel
#ifdef ENC_EARLY
        if (!early && x_rdy) {                                 // (x_rdy: this core's own slot is packed)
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
#ifdef EF_DEBUG
                if (!seen) {
                    seen = true;
                    EF_TS(3);                                  // first group here
                }
#endif
#ifdef ENC_EARLY
                if (x_all && early) {
#else
                if (x_all) {
#endif
                    EF_TS(4 + pushed);                         // group usable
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
            EF_TS(9 + (acked & 1));
            acked++;
        }
        if (pushed == NG && acked == N_ACK && ex == 4 && xs.sent && wl.finished() && pf.sent() &&
            (nwg_addr == 0 || pf.complete())) {
            break;
        }
#else
        if (ex == 4 && xs.sent && wl.finished() && pf.sent()) {
            break;
        }
#endif
#ifdef EF_DEBUG
        if (it > 30000000) {                                   // never hang while debugging: leave a mark instead
#if PROC == 0
            ts[12] = 0xDEAD0000u | (ex << 16) | (pf.st << 12) | (pushed << 8) | acked;
#else
            ws[14] = 0xDEAD1000u | (ex << 16) | (wl.rd << 12) | (wl.sd << 8) | (pf.st << 4) | uint32_t(xs.sent);
#endif
            break;
        }
#endif
    }
#if PROC == 0
    // Everything of this call has arrived here, and both processors are past their last wait: reset.
    for (uint32_t c = 0; c < NX; c++) {
        tx[c * 4] = 0;
    }
    for (uint32_t c = 0; c < NG * NY; c++) {
        tw[c * 4] = 0;
    }
    done[0] = 0;
    xrdy[0] = 0;
    if (cy < 2) {
        sem[0] = 0;
        sem[4] = 0;
    }
    if (pre != 0) {                                            // what the slot holds now: the next program's group 0, or nothing of use
#ifdef EF_DEBUG
        owner[0] = nwg_addr != 0 && pf.complete() ? nid : 0;  // (not after the loop gave up)
#else
        owner[0] = nwg_addr != 0 ? nid : 0;
#endif
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    EF_TS(8);                                                  // everything sent
#else
    noc_async_write_barrier();
#endif
}
