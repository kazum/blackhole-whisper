// Data movement of the encoder fc1 program (compute side: efc1_compute.cpp), one kernel on every core of the
// 10 x 10 grid. Core (cx, cy) holds x[tile rows of cy, inner tiles 4cx..4cx+3] and computes the output columns
// 16cx..16cx+15 of its rows.
//   * x: every core multicasts its shard into slot cx of the x buffer of its core row (itself included) and then a
//     tag into tags_x[cx]; a core has the whole inner dimension when it holds 10 tags. The cores of a row send one
//     after the other (core cx when the tag of cx - EF_CHAIN is there): multicasts that compete for the path
//     reservation cost ~2 us each, one at a time they are several times faster.
//   * weights: efc1_w.cpp (other processor, other NoC) brings every group of 4 output columns in 10 pieces, one tag
//     per piece in tags_w[10 g + cy]. Group g lives in weight slot g mod NS.
//   * flow control (NS < NG): a slot may be refilled when every core of the column is past the group that was in it.
//     The compute kernel counts its finished groups in `done`; this kernel passes each on as an atomic increment of
//     `sem` on the top core of the column, which starts the refill (efc1_w.cpp).
// One token per group goes to the compute kernel (the first only when x is complete as well).
// The tags live in a small tensor that stays allocated and zeroed: a core that starts late still finds what arrived.
// Source and destination of every L1 write agree modulo 16 bytes (tags 16 bytes apart).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "internal/risc_attribs.h"

#ifndef EF_CHAIN
#define EF_CHAIN 1                 // 1: one sender at a time per row; 2: two interleaved chains; 0: all at once
#endif

void kernel_main() {
    constexpr uint32_t cb_rx = get_named_compile_time_arg_val("cb_rx");
    constexpr uint32_t XS = get_named_compile_time_arg_val("xs");          // bytes of an x slot
    constexpr uint32_t NX = get_named_compile_time_arg_val("nx");
    constexpr uint32_t NY = get_named_compile_time_arg_val("ny");
    constexpr uint32_t NG = get_named_compile_time_arg_val("ng");
    constexpr uint32_t NS = get_named_compile_time_arg_val("ns");          // weight slots that exist
    constexpr uint32_t T_W = get_named_compile_time_arg_val("t_w");        // offsets in the tag tensor
    constexpr uint32_t T_ONE = get_named_compile_time_arg_val("t_one");
    constexpr uint32_t T_DONE = get_named_compile_time_arg_val("t_done");
    constexpr uint32_t T_SEM = get_named_compile_time_arg_val("t_sem");
    constexpr uint32_t N_ACK = NG > NS ? NG - NS : 0;                      // groups whose end somebody waits for
    constexpr uint32_t XDELAY = get_named_compile_time_arg_val("xdelay");  // experiment: x exists only after so many ticks

    uint32_t a = 0;
    const uint32_t cx = get_arg_val<uint32_t>(a++);
    const uint32_t cy = get_arg_val<uint32_t>(a++);
    const uint32_t rxs = get_arg_val<uint32_t>(a++), rys = get_arg_val<uint32_t>(a++);
    const uint32_t rxe = get_arg_val<uint32_t>(a++), rye = get_arg_val<uint32_t>(a++);
    const uint32_t n_row = get_arg_val<uint32_t>(a++);
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);        // this core's shard of x
    const uint32_t base = get_arg_val<uint32_t>(a++);          // x slots, then the weight slots
    const uint32_t tg = get_arg_val<uint32_t>(a++);
    const uint32_t top_x = get_arg_val<uint32_t>(a++), top_y = get_arg_val<uint32_t>(a++);   // top core of this column

    volatile uint32_t* const tx = reinterpret_cast<volatile uint32_t*>(tg);
    volatile uint32_t* const tw = reinterpret_cast<volatile uint32_t*>(tg + T_W);
    volatile uint32_t* const done = reinterpret_cast<volatile uint32_t*>(tg + T_DONE);
    volatile uint32_t* const sem = reinterpret_cast<volatile uint32_t*>(tg + T_SEM);
#ifdef EF_DEBUG
    constexpr uint32_t T_DBG = get_named_compile_time_arg_val("t_dbg");
    volatile uint32_t* const ts = reinterpret_cast<volatile uint32_t*>(tg + T_DBG);
    volatile tt_reg_ptr uint32_t* const clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
#define EF_TS(i) (ts[i] = clk[0])
#else
#define EF_TS(i)
#endif
    EF_TS(0);
    DataflowBuffer rx(cb_rx);
    if (XDELAY != 0) {                                         // (what a norm in front of the matmul would cost)
        volatile tt_reg_ptr uint32_t* const wc = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
        const uint32_t t0 = wc[0];
        while (wc[0] - t0 < XDELAY) {
        }
    }

#if EF_CHAIN > 0
    if (cx >= EF_CHAIN) {
        for (uint32_t it = 0; tx[(cx - EF_CHAIN) * 4] == 0; it++) {
#ifdef EF_DEBUG
            if (it > 20000000) {                               // never hang while debugging: leave a mark instead
                ts[11] = 0xDEAD2000u | cx;
                break;
            }
#endif
        }
    }
#endif
    EF_TS(1);                                                  // this core's turn
    noc_async_write_multicast_loopback_src(x_addr, get_noc_multicast_addr(rxs, rys, rxe, rye, base + cx * XS), XS, n_row);
    // (the tag has to follow the data on the same path and virtual channel: a unicast "your turn" overtakes it)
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
