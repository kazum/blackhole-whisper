// Data movement, processor 0 / NoC 0, of the encoder's fused "add + layer norm + fc1" program (compute side:
// efn_compute.cpp; processor 1: efn_w.cpp), one kernel on every core of the 10 x 10 grid.
//   1  the row's sums of squares, as ean_io.cpp with EAN_MAIN (see there): this core's partial sums go to slot cx of
//      half of the row's cores as two short writes each; processor 1 sends to the other half when `go` is raised.
//   2  fc1, as efc1_io.cpp (see there), except that x is not a tensor: the compute kernel has packed this core's
//      shard into slot cx of this core's x buffer, from where it is multicast to the other 9 cores of the row.
// Tokens from the compute kernel (cb_txe): "partial sums written", then "x is in its slot". Tokens to it: cb_rxe
// "all 10 slots are here", cb_rx one per weight group (the first only when the whole of x is here as well).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "internal/risc_attribs.h"
#ifdef ENC_XG
#include "ean_xg.h"                                            // ENC_XG: the exchange in its guaranteed form (see there)
#endif

#ifndef EF_CHAIN
#define EF_CHAIN 1                 // 1: one x sender at a time per row; 2: two interleaved chains; 0: all at once
#endif

void kernel_main() {
    // ---- fc1 (names as in efc1_io.cpp)
    constexpr uint32_t cb_rx = get_named_compile_time_arg_val("cb_rx");
    constexpr uint32_t XS = get_named_compile_time_arg_val("xs");          // bytes of an x slot
    constexpr uint32_t NX = get_named_compile_time_arg_val("nx");
    constexpr uint32_t NY = get_named_compile_time_arg_val("ny");
    constexpr uint32_t NG = get_named_compile_time_arg_val("ng");
    constexpr uint32_t NS = get_named_compile_time_arg_val("ns");          // weight slots that exist
    constexpr uint32_t T_W = get_named_compile_time_arg_val("t_w");        // offsets in fc1's tag tensor
    constexpr uint32_t T_ONE = get_named_compile_time_arg_val("t_one");
    constexpr uint32_t T_DONE = get_named_compile_time_arg_val("t_done");
    constexpr uint32_t T_SEM = get_named_compile_time_arg_val("t_sem");
    constexpr uint32_t N_ACK = NG > NS ? NG - NS : 0;                      // groups whose end somebody waits for
    // ---- the sums of squares (names as in ean_io.cpp)
    constexpr uint32_t cb_rxe = get_named_compile_time_arg_val("cb_rxe");
    constexpr uint32_t cb_txe = get_named_compile_time_arg_val("cb_txe");
    constexpr uint32_t E_SLOT = get_named_compile_time_arg_val("e_slot");  // slot stride (data, tag, padding)
    constexpr uint32_t E_TAG = get_named_compile_time_arg_val("e_tag");    // offset of the tag in a slot
    constexpr uint32_t O_OWN = get_named_compile_time_arg_val("o_own");    // offsets in the add + norm state tensor
    constexpr uint32_t O_SL = get_named_compile_time_arg_val("o_sl");
    constexpr uint32_t O_GO = get_named_compile_time_arg_val("o_go");

    uint32_t a = 0;
    const uint32_t cx = get_arg_val<uint32_t>(a++);
    const uint32_t cy = get_arg_val<uint32_t>(a++);
    const uint32_t rxs = get_arg_val<uint32_t>(a++), rys = get_arg_val<uint32_t>(a++);
    const uint32_t rxe = get_arg_val<uint32_t>(a++), rye = get_arg_val<uint32_t>(a++);
    const uint32_t n_row = get_arg_val<uint32_t>(a++);
    const uint32_t base = get_arg_val<uint32_t>(a++);          // x slots, then the weight slots
    const uint32_t tg = get_arg_val<uint32_t>(a++);
    const uint32_t top_x = get_arg_val<uint32_t>(a++), top_y = get_arg_val<uint32_t>(a++);   // top core of this column
    const uint32_t st = get_arg_val<uint32_t>(a++);            // add + norm state
    const uint32_t ny = get_arg_val<uint32_t>(a++);            // NoC y of this core row
    const uint32_t n_dst = get_arg_val<uint32_t>(a++);         // then the NoC x of this processor's destinations
    const uint32_t dsts = a;

    volatile uint32_t* const tx = reinterpret_cast<volatile uint32_t*>(tg);
    volatile uint32_t* const tw = reinterpret_cast<volatile uint32_t*>(tg + T_W);
    volatile uint32_t* const done = reinterpret_cast<volatile uint32_t*>(tg + T_DONE);
    volatile uint32_t* const sem = reinterpret_cast<volatile uint32_t*>(tg + T_SEM);
    volatile uint32_t* const go = reinterpret_cast<volatile uint32_t*>(st + O_GO);
#ifndef ENC_XG
    const auto etag = [&](uint32_t c) { return reinterpret_cast<volatile uint32_t*>(st + O_SL + c * E_SLOT + E_TAG); };
#endif
#ifdef EF_DEBUG
    constexpr uint32_t T_DBG = get_named_compile_time_arg_val("t_dbg");
    constexpr uint32_t O_DBG = get_named_compile_time_arg_val("o_dbg");
    volatile uint32_t* const ts = reinterpret_cast<volatile uint32_t*>(tg + T_DBG);              // fc1's stamps
    volatile uint32_t* const es = reinterpret_cast<volatile uint32_t*>(st + O_DBG) + 16;         // the exchange's
    volatile tt_reg_ptr uint32_t* const clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
#define EF_TS(i) (ts[i] = clk[0])
#define EAN_TS(i) (es[i] = clk[0])
#else
#define EF_TS(i)
#define EAN_TS(i)
#endif
    EF_TS(0);
    EAN_TS(0);
    DataflowBuffer rx(cb_rx);
    DataflowBuffer q_all(cb_rxe);
    DataflowBuffer q_cmp(cb_txe);

    // ================= 1: the row's sums of squares
    q_cmp.wait_front(1);                                       // cb_own is written
    q_cmp.pop_front(1);
#ifdef ENC_XG
    const uint32_t e_gen = exg::next_gen(go);
    exg::set<E_TAG>(st + O_OWN, e_gen);
#else
    reinterpret_cast<volatile uint32_t*>(st + O_OWN + E_TAG)[0] = 1;
#endif
    go[0] = 1;
    EAN_TS(1);
    for (uint32_t i = 0; i < n_dst; i++) {                     // same path for both halves: the one with the tag arrives last
        const uint32_t x = get_arg_val<uint32_t>(dsts + i);
#ifdef ENC_XG
        noc_async_write(st + O_OWN, get_noc_addr(x, ny, st + O_SL + cx * E_SLOT), exg::len1<E_TAG>());
        noc_async_write(st + O_OWN + 1024, get_noc_addr(x, ny, st + O_SL + cx * E_SLOT + 1024), exg::len2<E_TAG>());
#else
        noc_async_write(st + O_OWN, get_noc_addr(x, ny, st + O_SL + cx * E_SLOT), E_TAG - 1024);
        noc_async_write(st + O_OWN + 1024, get_noc_addr(x, ny, st + O_SL + cx * E_SLOT + 1024), E_SLOT - 1024);
#endif
    }
    EAN_TS(2);
#ifdef ENC_XG
    exg::Wait<E_TAG, E_SLOT, 0, NX> e_wait;                    // the eight tags of every slot (ean_xg.h)
    for (uint32_t it = 0; !e_wait.step(st + O_SL, e_gen); it++) {
#ifdef EF_DEBUG
        if (it > 20000000) {
            es[8] = 0xDEAD0000u | e_wait.pend;
            break;
        }
#endif
    }
#else
    for (uint32_t it = 0;; it++) {
        uint32_t n = 0;
        for (uint32_t c = 0; c < NX; c++) {
            n += etag(c)[0] != 0;
        }
        if (n == NX) {
            break;
        }
#ifdef EF_DEBUG
        if (it > 20000000) {                                   // never hang while debugging: leave a mark instead
            es[8] = 0xDEAD0000u | n;
            break;
        }
#endif
    }
#endif
    EAN_TS(3);
    q_all.reserve_back(1);
    q_all.push_back(1);

    q_cmp.wait_front(1);                                       // x of this core is in slot cx (the slots were read long ago)
    q_cmp.pop_front(1);
    EAN_TS(4);
#ifndef ENC_XG
    for (uint32_t c = 0; c < NX; c++) {
        etag(c)[0] = 0;
    }
#endif
    while (go[0] != 2) {                                       // processor 1 has seen it (it may have started late)
    }
    go[0] = 0;

    // ================= 2: fc1
#if EF_CHAIN > 0
    if (cx >= EF_CHAIN) {
        for (uint32_t it = 0; tx[(cx - EF_CHAIN) * 4] == 0; it++) {
#ifdef EF_DEBUG
            if (it > 20000000) {
                ts[11] = 0xDEAD2000u | cx;
                break;
            }
#endif
        }
    }
#endif
    EF_TS(1);                                                  // this core's turn
    // The tag has to be a multicast as well: it follows the data on the same path and virtual channel, so a core that
    // holds the tag holds the data. (A unicast "your turn" to the next core travels on the unicast channel and
    // overtakes the data: tried, x was incomplete on some core about once in a few hundred calls.)
    noc_async_write_multicast(base + cx * XS, get_noc_multicast_addr(rxs, rys, rxe, rye, base + cx * XS), XS, n_row - 1);
    noc_async_write_multicast_loopback_src(tg + T_ONE, get_noc_multicast_addr(rxs, rys, rxe, rye, tg + cx * 16), 4, n_row);
    EF_TS(2);                                                  // own shard queued

    uint32_t pushed = 0, acked = 0;
    bool x_ok = false;
#ifdef EF_DEBUG
    bool seen = false;
#endif
    for (uint32_t it = 0; pushed < NG || acked < N_ACK; it++) {
        if (pushed < NG) {
            uint32_t ok = 0;
            for (uint32_t c = 0; c < NY; c++) {                // the 10 pieces of group `pushed`
                ok += tw[(pushed * NY + c) * 4];
            }
            if (ok == NY) {
#ifdef EF_DEBUG
                if (!seen) {
                    seen = true;
                    EF_TS(3);                                  // first group here
                }
#endif
                if (!x_ok) {
                    uint32_t n = 0;
                    for (uint32_t c = 0; c < NX; c++) {
                        n += tx[c * 4];
                    }
                    x_ok = n == NX;
                }
                if (x_ok) {
                    EF_TS(4 + pushed);                         // group usable
                    rx.reserve_back(1);
                    rx.push_back(1);
                    pushed++;
                }
            }
        }
        if (acked < N_ACK && done[0] > acked) {                // the compute kernel is past group `acked`
            if (cy != 0) {
                noc_semaphore_inc(get_noc_addr(top_x, top_y, tg + T_SEM), 1);
            }
            EF_TS(9 + (acked & 1));
            acked++;
        }
#ifdef EF_DEBUG
        if (it > 30000000) {
            ts[12] = 0xDEAD0000u | (pushed << 8) | acked;
            break;
        }
#endif
    }
    // Everything of this call has arrived here, and this core's weight kernel is past its last wait: reset.
    for (uint32_t c = 0; c < NX; c++) {
        tx[c * 4] = 0;
    }
    for (uint32_t c = 0; c < NG * NY; c++) {
        tw[c * 4] = 0;
    }
    done[0] = 0;
    if (cy == 0) {
        sem[0] = 0;
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    EF_TS(8);                                                  // everything sent
}
