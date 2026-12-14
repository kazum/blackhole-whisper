// Data movement of the encoder "add + layer norm" program (compute side: ean_compute.cpp), two kernels per core:
// this source on both data movement processors, each with its own NoC (EAN_MAIN = processor 0).
// A core's partial sums (rows 0..4 of faces 0 and 1 of the float32 tile cb_own = its first 1344 bytes) go to slot cx
// of every core of its core row, itself included, as one unicast each (10 senders at once: multicasts would queue for
// the path reservation). The two NoCs run in opposite directions, and each destination is served on the one with the
// shorter way (enc_addnorm.py): a third of the traffic per link compared with one NoC.
// Of the 1360 bytes only 2 x 320 are data, and 22-flit packets of 10 senders stall each other on the row's links (the
// senders upstream wait up to 5 times as long); `halves` sends the two faces' rows as two short writes instead:
// twice the calls, no stalls (measured: ean_test.py debug). One-packet or posted writes change nothing.
// The word behind the data is the tag: nonzero = slot filled. The slots are SLOT bytes apart; the compute kernel
// reads each as a whole tile, i.e. together with the slots behind it, of which it uses nothing.
// The tags are zero when the program starts (ean_init.cpp, then the end of the previous call), so a core that
// starts late still finds what arrived. Source and destination of every write agree modulo 16 bytes.
// Processor 0 takes the compute kernel's tokens and raises `go` (1) for processor 1, which only sends and
// answers with 2; processor 0 clears the word at its end.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "internal/risc_attribs.h"
#if defined(ENC_XG) || defined(XG_LATE_TICKS)
#include "ean_xg.h"                                            // ENC_XG: the exchange in its guaranteed form (see there)
#endif

void kernel_main() {
    constexpr uint32_t cb_rx = get_named_compile_time_arg_val("cb_rx");
    constexpr uint32_t cb_tx = get_named_compile_time_arg_val("cb_tx");
    constexpr uint32_t NX = get_named_compile_time_arg_val("nx");
    constexpr uint32_t SLOT = get_named_compile_time_arg_val("slot");      // bytes sent = slot stride (data, tag, padding)
    constexpr uint32_t TAG = get_named_compile_time_arg_val("tag");        // offset of the tag in a slot
    constexpr uint32_t O_OWN = get_named_compile_time_arg_val("o_own");    // offsets in the state tensor
    constexpr uint32_t O_SL = get_named_compile_time_arg_val("o_sl");
    constexpr uint32_t O_GO = get_named_compile_time_arg_val("o_go");
    constexpr uint32_t O_DBG = get_named_compile_time_arg_val("o_dbg");
    constexpr uint32_t HALVES = get_named_compile_time_arg_val("halves");  // 1: the two faces' rows as two short writes

    uint32_t a = 0;
    const uint32_t cx = get_arg_val<uint32_t>(a++);
    const uint32_t st = get_arg_val<uint32_t>(a++);
    const uint32_t ny = get_arg_val<uint32_t>(a++);            // NoC y of this core row
    const uint32_t n_dst = get_arg_val<uint32_t>(a++);         // then the NoC x of this processor's destinations
    const uint32_t xs = a;
    volatile uint32_t* const go = reinterpret_cast<volatile uint32_t*>(st + O_GO);

#ifdef EAN_DEBUG
#ifdef EAN_MAIN
    volatile uint32_t* const ts = reinterpret_cast<volatile uint32_t*>(st + O_DBG) + 16;
#else
    volatile uint32_t* const ts = reinterpret_cast<volatile uint32_t*>(st + O_DBG) + 26;
#endif
    volatile tt_reg_ptr uint32_t* const clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
#define EAN_TS(i) (ts[i] = clk[0])
#else
#define EAN_TS(i)
#endif
    EAN_TS(0);
#ifdef EAN_MAIN
    DataflowBuffer rx(cb_rx);
    DataflowBuffer tx(cb_tx);
#ifndef ENC_XG
    const auto tag = [&](uint32_t c) { return reinterpret_cast<volatile uint32_t*>(st + O_SL + c * SLOT + TAG); };
#endif
    tx.wait_front(1);                                          // cb_own is written
    tx.pop_front(1);
#ifdef ENC_XG
    static_assert(HALVES, "ENC_XG: two writes per destination");
    const uint32_t g = exg::next_gen(go);                      // this program's tag value
    exg::set<TAG>(st + O_OWN, g);                              // the eight tag words of what is sent
#else
    reinterpret_cast<volatile uint32_t*>(st + O_OWN + TAG)[0] = 1;
#endif
    go[0] = 1;
#else
    for (uint32_t it = 0; go[0] == 0; it++) {
#ifdef EAN_DEBUG
        if (it > 20000000) {
            ts[4] = 0xDEAD1000u;
            break;
        }
#endif
    }
#ifdef ENC_XG
    const uint32_t g = go[4];                                  // the tag value processor 0 has set
#else
    go[0] = 2;                                                 // taken: processor 0 may clear it at its end
#endif
#endif
    EAN_TS(1);
    for (uint32_t i = 0; i < n_dst; i++) {
#ifdef XG_LATE_TICKS
        if (cx == XG_LATE_CX && ny == XG_LATE_NY) {
            break;                                             // (sent below, the other way round)
        }
#endif
        const uint32_t x = get_arg_val<uint32_t>(xs + i);
        const auto wr = [&](uint32_t off, uint32_t n) {
            noc_async_write(st + O_OWN + off, get_noc_addr(x, ny, st + O_SL + cx * SLOT + off), n);
        };
        if (HALVES) {                                          // same path, so the half with the tag arrives last
#ifdef ENC_XG
            wr(0, exg::len1<TAG>());                           // (each with four tags: the last unit of every stream)
            wr(1024, exg::len2<TAG>());
#else
            wr(0, TAG - 1024);
            wr(1024, SLOT - 1024);
#endif
        } else {
            wr(0, SLOT);
        }
    }
#ifdef XG_LATE_TICKS
    if (cx == XG_LATE_CX && ny == XG_LATE_NY) {                // test only: second writes first, first writes late
#ifdef ENC_XG
        constexpr uint32_t L1_ = exg::len1<TAG>(), L2_ = exg::len2<TAG>();
#else
        constexpr uint32_t L1_ = TAG - 1024, L2_ = SLOT - 1024;
#endif
        for (uint32_t i = 0; i < n_dst; i++) {
            const uint32_t x = get_arg_val<uint32_t>(xs + i);
            noc_async_write(st + O_OWN + 1024, get_noc_addr(x, ny, st + O_SL + cx * SLOT + 1024), L2_);
        }
        exg::late_wait(XG_LATE_TICKS);
        for (uint32_t i = 0; i < n_dst; i++) {
            const uint32_t x = get_arg_val<uint32_t>(xs + i);
            noc_async_write(st + O_OWN, get_noc_addr(x, ny, st + O_SL + cx * SLOT), L1_);
        }
    }
#endif
    EAN_TS(2);
#if defined(ENC_XG) && !defined(EAN_MAIN)
    {
        exg::Wait<TAG, SLOT, NX / 2, NX> w;                    // the upper half of the slots (ean_xg.h)
#ifdef XG_PROBE
        w.tw = reinterpret_cast<volatile uint32_t*>(st + O_OWN + 2048);
#endif
        for (uint32_t it = 0; !w.step(st + O_SL, g); it++) {
#ifdef EAN_DEBUG
            if (it > 20000000) {
                ts[4] = 0xDEAD2000u | w.pend;
                break;
            }
#endif
        }
        go[0] = 2;                                             // processor 0 releases the compute kernel and clears go
    }
#endif
#ifdef EAN_MAIN
#ifdef ENC_XG
    {
        exg::Wait<TAG, SLOT, 0, NX / 2> w;                     // the lower half of the slots (ean_xg.h)
#ifdef XG_PROBE
        w.tw = reinterpret_cast<volatile uint32_t*>(st + O_OWN + 2048);   // (face 2 of the sent tile: nothing reads it)
        w.tw[20] = clk[0];
#endif
        for (uint32_t it = 0; !w.step(st + O_SL, g) || go[0] != 2; it++) {   // go = 2: processor 1's half is complete
#ifdef EAN_DEBUG
            if (it > 20000000) {
                ts[8] = 0xDEAD0000u | w.pend;
                break;
            }
#endif
        }
        EAN_TS(3);
        rx.reserve_back(1);
        rx.push_back(1);
        tx.wait_front(1);                                      // the compute kernel is done
        tx.pop_front(1);
        EAN_TS(4);
    }
#else
    for (uint32_t it = 0;; it++) {
        uint32_t n = 0;
        for (uint32_t c = 0; c < NX; c++) {
            n += tag(c)[0] != 0;
        }
        if (n == NX) {
            break;
        }
#ifdef EAN_DEBUG
        if (it > 20000000) {                                   // never hang while debugging: leave a mark instead
            ts[8] = 0xDEAD0000u | n;
            break;
        }
#endif
    }
    EAN_TS(3);
    rx.reserve_back(1);
    rx.push_back(1);
    tx.wait_front(1);                                          // the compute kernel is done (it has read the slots)
    tx.pop_front(1);
    EAN_TS(4);
    for (uint32_t c = 0; c < NX; c++) {
        tag(c)[0] = 0;
    }
#endif
    while (go[0] != 2) {                                       // processor 1 has seen it (it may have started late)
    }
    go[0] = 0;
#endif
    noc_async_write_barrier();
    EAN_TS(5);
}
