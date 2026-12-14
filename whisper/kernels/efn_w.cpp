// Processor 1 / NoC 1 of the encoder's fused "add + layer norm + fc1" program (efn_compute.cpp, efn_io.cpp):
// first the second half of the exchange of the sums of squares (as ean_io.cpp without EAN_MAIN: when processor 0
// raises `go`, this core's partial sums go to the half of the row that is nearer on this NoC, and `go` is answered
// with 2), then efc1_w.cpp.
// The weights wait for the exchange (3 us) on purpose: 100 cores reading 18 KB each from DRAM fill this NoC, and the
// exchange behind them took up to 5 us longer on some rows (efn_test.py debug). x is complete only 20 us after the
// start, so the weights (15 us from their start) are still there first.
//
// Weights of the encoder fc1 program: on every core, on the second data movement processor and its NoC (the x
// multicasts of efn_io.cpp use the first).
// The 10 cores of a column share the reading: of every group (4 output columns of this core column: 40 x 4 weight
// tiles + 4 bias tiles, `slot` bytes) core cy reads the cy-th tenth (its own DRAM page, laid out by efc1_pack.cpp so
// that the 100 cores reading at the same time spread over all DRAM banks) into its place in its own buffer and
// multicasts it to the same place on the other cores of the column, followed by a tag into tags_w[10 g + cy] of every
// core of the column (this one included). The pieces of a column go out one at a time, in the order (group, cy): a
// core sends when the tag of the piece before is there (two at a time are slower: they compete for the path).
// Group g uses weight slot g mod NS. With NS < NG a slot is reused: a core reads its piece of group g >= NS only when
// its own compute kernel is past group g - NS (`done`), and the top core of the column starts the round of sends only
// when all cores of the column are (`sem`, incremented by efc1_io.cpp of the other 9).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "internal/risc_attribs.h"
#ifdef ENC_WOUT
#include "noc_out.h"                                           // see enc_lane.h: ENC_WOUT
#ifndef WOUT_TRID
#define WOUT_TRID 4
#endif
#endif

#ifndef EF_WCHAIN
#define EF_WCHAIN 1
#endif
// A core reads its piece of a group from DRAM when the piece EF_RLEAD places before it in the column's order has
// been delivered (0: at once). 100 cores reading 18 KB each at the same time take 7-10 us (the DRAM's bandwidth),
// and the column's chain of sends (0.6 us per piece) waited for all of it; read in the order of sending, the first
// pieces are there after 1 us and the chain runs while the others are read.
#ifndef EF_RLEAD
#define EF_RLEAD 0
#endif

void kernel_main() {
    constexpr uint32_t SLOT = get_named_compile_time_arg_val("slot");
    constexpr uint32_t PIECE = get_named_compile_time_arg_val("piece");
    constexpr uint32_t NG = get_named_compile_time_arg_val("ng");
    constexpr uint32_t NS = get_named_compile_time_arg_val("ns");
    constexpr uint32_t NY = get_named_compile_time_arg_val("ny");
    constexpr uint32_t T_W = get_named_compile_time_arg_val("t_w");
    constexpr uint32_t T_ONE = get_named_compile_time_arg_val("t_one");
    constexpr uint32_t T_DONE = get_named_compile_time_arg_val("t_done");
    constexpr uint32_t T_SEM = get_named_compile_time_arg_val("t_sem");
    constexpr uint32_t PAGES_G = get_named_compile_time_arg_val("nx") * NY;     // pages per group: one per core
    constexpr uint32_t E_SLOT = get_named_compile_time_arg_val("e_slot");       // the sums of squares: as in efn_io.cpp
    constexpr uint32_t E_TAG = get_named_compile_time_arg_val("e_tag");
    constexpr uint32_t O_OWN = get_named_compile_time_arg_val("o_own");
    constexpr uint32_t O_SL = get_named_compile_time_arg_val("o_sl");
    constexpr uint32_t O_GO = get_named_compile_time_arg_val("o_go");
    constexpr auto wg_args = TensorAccessorArgs<0>();

    uint32_t a = 0;
    const uint32_t cy = get_arg_val<uint32_t>(a++);
    const uint32_t xs = get_arg_val<uint32_t>(a++), ys = get_arg_val<uint32_t>(a++);     // the column, in this NoC's order
    const uint32_t xe = get_arg_val<uint32_t>(a++), ye = get_arg_val<uint32_t>(a++);
    const uint32_t n_col = get_arg_val<uint32_t>(a++);
    const uint32_t slot0 = get_arg_val<uint32_t>(a++);
    const uint32_t tg = get_arg_val<uint32_t>(a++);
    const uint32_t page0 = get_arg_val<uint32_t>(a++);
    const auto wg = TensorAccessor(wg_args, get_arg_val<uint32_t>(a++));
    const uint32_t cx = get_arg_val<uint32_t>(a++);
    const uint32_t st = get_arg_val<uint32_t>(a++);            // add + norm state
    const uint32_t ny = get_arg_val<uint32_t>(a++);            // NoC y of this core row
    const uint32_t n_dst = get_arg_val<uint32_t>(a++);         // then the NoC x of this processor's destinations
    const uint32_t dsts = a;
    volatile uint32_t* const go = reinterpret_cast<volatile uint32_t*>(st + O_GO);
    volatile uint32_t* const tw = reinterpret_cast<volatile uint32_t*>(tg + T_W);
    volatile uint32_t* const done = reinterpret_cast<volatile uint32_t*>(tg + T_DONE);
    volatile uint32_t* const sem = reinterpret_cast<volatile uint32_t*>(tg + T_SEM);
#ifdef EF_DEBUG
    constexpr uint32_t T_DBG = get_named_compile_time_arg_val("t_dbg");
    volatile uint32_t* const ts = reinterpret_cast<volatile uint32_t*>(tg + T_DBG + 64);
    volatile tt_reg_ptr uint32_t* const clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    uint32_t nts = 0;
#define EF_TS() (ts[nts++] = clk[0])
#define EF_WAIT(cond, mark)                          \
    for (uint32_t it = 0; !(cond); it++) {           \
        if (it > 20000000) {                         \
            ts[14] = (mark);                         \
            break;                                   \
        }                                            \
    }
#else
#define EF_TS()
#define EF_WAIT(cond, mark) while (!(cond)) {}
#endif
    EF_TS();

    // ---- the sums of squares
    EF_WAIT(go[0] == 1, 0xDEAD7000u | cy);
    for (uint32_t i = 0; i < n_dst; i++) {                     // same path for both halves: the one with the tag arrives last
        const uint32_t x = get_arg_val<uint32_t>(dsts + i);
#ifdef ENC_XG
        noc_async_write(st + O_OWN, get_noc_addr(x, ny, st + O_SL + cx * E_SLOT), E_TAG - 1024 + 64);   // ean_xg.h
        noc_async_write(st + O_OWN + 1024, get_noc_addr(x, ny, st + O_SL + cx * E_SLOT + 1024), E_TAG + 64 - 1024);
#else
        noc_async_write(st + O_OWN, get_noc_addr(x, ny, st + O_SL + cx * E_SLOT), E_TAG - 1024);
        noc_async_write(st + O_OWN + 1024, get_noc_addr(x, ny, st + O_SL + cx * E_SLOT + 1024), E_SLOT - 1024);
#endif
    }
    go[0] = 2;                                                 // taken: processor 0 may clear it

    // ---- the weights
    const uint32_t off = cy * PIECE;
    const uint32_t len = cy == NY - 1 ? SLOT - off : PIECE;
    for (uint32_t g = 0; g < NG; g++) {
        const uint32_t dst = slot0 + (g % NS) * SLOT + off;
        if (g >= NS) {                                         // this core still computes with what is in the slot
            EF_WAIT(done[0] >= g - NS + 1, 0xDEAD4000u | (g << 8) | cy);
#ifdef ENC_WOUT
            EF_WAIT(nout::left(WOUT_TRID + g % NS), 0xDEADA000u | (g << 8) | cy);   // ... and the NIU has read its piece out
#endif
        }
        if (g == 0 || g >= NS) {                               // (the others were asked for one group ahead)
#if EF_RLEAD > 0
            if (cy >= EF_RLEAD) {
                EF_WAIT(tw[(g * NY + cy - EF_RLEAD) * 4] != 0, 0xDEAD9000u | (g << 8) | cy);
            }
#endif
            noc_async_read(wg.get_noc_addr(page0 + g * PAGES_G), dst, len);
        }
        noc_async_read_barrier();
        if (g + 1 < NS && g + 1 < NG) {
            noc_async_read(wg.get_noc_addr(page0 + (g + 1) * PAGES_G), dst + SLOT, len);
        }
        EF_TS();                                               // 1, 4, 7, 10: own piece read
        if (cy == 0 && g >= NS) {                              // ... and so do the other cores of the column
            EF_WAIT(sem[0] >= (NY - 1) * (g - NS + 1), 0xDEAD5000u | (g << 8) | (sem[0] & 0xFF));
        }
        const uint32_t idx = g * NY + cy;                      // EF_WCHAIN pieces of a column in flight at a time
        if (idx >= EF_WCHAIN) {
            EF_WAIT(tw[(idx - EF_WCHAIN) * 4] != 0, 0xDEAD3000u | (g << 8) | cy);
        }
        EF_TS();                                               // 2, 5, 8, 11: this core's turn
#ifdef ENC_WOUT
        nout::set_trid(WOUT_TRID + g % NS);
        noc_async_write_multicast(dst, get_noc_multicast_addr(xs, ys, xe, ye, dst), len, n_col - 1);
        nout::set_trid(0);
#else
        noc_async_write_multicast(dst, get_noc_multicast_addr(xs, ys, xe, ye, dst), len, n_col - 1);
#endif
        noc_async_write_multicast_loopback_src(tg + T_ONE, get_noc_multicast_addr(xs, ys, xe, ye, tg + T_W + idx * 16), 4, n_col);
        EF_TS();                                               // 3, 6, 9, 12: piece queued
    }
    noc_async_write_barrier();
}
