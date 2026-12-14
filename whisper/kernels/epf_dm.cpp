// Group 0 of a weight tensor into the slot that outlives the programs (enc_fc1.py: Pre; enc_lane.h: Prefetch), by
// both data movement processors of a program that has no other use for the NoC (the encoder's attention program:
// fc1's first group, so that fc1's compute starts when its x is complete), or as a program of its own.
//   PROC 0 = processor 0 / NoC 0, PROC 1 = processor 1 / NoC 1; a core's piece belongs to processor cy & 1.
// The tags go into the weight tags of the program that will use the group (its state tensor: tg2), with the weights'
// id as their value (the generation, enc_lane.h: Prefetch); when the whole column's pieces are here, processor 0 writes
// that id into the word behind the slot. Nothing here clears a tag: a tag of an earlier fetch never equals this one's.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "internal/risc_attribs.h"
#include "enc_lane.h"
#ifdef E7
#include "e7_help.h"                                           // (processor 0 of a column's last core: moved jobs)
#endif

#ifndef PROC
#error "PROC = 0 or 1"
#endif

void kernel_main() {
    constexpr uint32_t NX = get_named_compile_time_arg_val("nx");
    constexpr uint32_t NY = get_named_compile_time_arg_val("ny");
    constexpr uint32_t SLOT = get_named_compile_time_arg_val("slot");
    constexpr uint32_t PIECE = get_named_compile_time_arg_val("piece");
    constexpr uint32_t T_W = get_named_compile_time_arg_val("t_w");        // in the other program's state tensor
    constexpr auto wg_args = TensorAccessorArgs<0>();

    uint32_t a = 0;
    const uint32_t cx = get_arg_val<uint32_t>(a++);
    const uint32_t cy = get_arg_val<uint32_t>(a++);
    lane::Rect col;                                            // in this NoC's order
    col.xs = get_arg_val<uint32_t>(a++), col.ys = get_arg_val<uint32_t>(a++);
    col.xe = get_arg_val<uint32_t>(a++), col.ye = get_arg_val<uint32_t>(a++);
    const uint32_t pre = get_arg_val<uint32_t>(a++);
    const uint32_t wid = get_arg_val<uint32_t>(a++);               // the weights' id: the tags' generation
    const auto wg = TensorAccessor(wg_args, get_arg_val<uint32_t>(a++));
    const uint32_t tg2 = get_arg_val<uint32_t>(a++);
    volatile uint32_t* const owner = reinterpret_cast<volatile uint32_t*>(pre + SLOT);
#if defined(E7) && PROC == 0
    e7::Role role;                                             // runtime args from index a (nq = 0: none)
    role.init(a);
    DataflowBuffer go(get_named_compile_time_arg_val("cb_go"));
    DataflowBuffer done(get_named_compile_time_arg_val("cb_done"));
#endif
#if defined(E7_STAMP) && PROC == 0
    volatile tt_reg_ptr uint32_t* const clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t t0 = clk[0];
#endif

    const uint32_t off = cy * PIECE, len = cy == NY - 1 ? SLOT - cy * PIECE : PIECE;
    lane::Prefetch<decltype(wg)> pf{col, NY, cy, pre + off, len, cy * NX + cx, tg2 + T_W, pre + SLOT + 16, wid,
                                    (cy & 1) == PROC ? 0u : 3u};
#if PROC == 0
    lane::start_delay(cx, cy);
    owner[0] = 0;
    // (no clearing of the tags here: it raced with the lane heads' first tags, which nothing ordered behind it)
#ifdef E7
    role.start();
#endif
#endif
    for ([[maybe_unused]] uint32_t it = 0;; it++) {
        if (!pf.sent()) {
            pf.step(wg, owner, true, true, true);
        }
#if PROC == 0
#ifdef E7
        role.step(go, done);
        if (pf.sent() && pf.complete() && role.finished()) {
            break;
        }
#else
        if (pf.sent() && pf.complete()) {
            break;
        }
#endif
#else
        if (pf.sent()) {
            break;
        }
#endif
#ifdef EF_DEBUG
        if (it > 30000000) {                                   // never hang while debugging
            break;
        }
#endif
    }
    noc_async_write_barrier();
#if PROC == 0
#ifdef EF_DEBUG
    owner[0] = pf.complete() ? wid : 0;                        // (not after the loop gave up)
#else
    owner[0] = wid;
#endif
#if defined(E7_STAMP) && PROC == 0
    reinterpret_cast<volatile uint32_t*>(pre + SLOT + 48)[0] = t0;   // (probe: start, all 10 pieces here)
    reinterpret_cast<volatile uint32_t*>(pre + SLOT + 52)[0] = clk[0];
#endif
#endif
}
