// Probe: what one step of the decoder's matmuls costs. x = 1280 values stored densely, read as 40 1x32 tiles (in0);
// W = 8-bit 32x32 tiles (in1), ct output tiles. One step = one weight tile through the unpacker and the multiplier.
//   var 0  matmul_block_k as dl_compute.cpp uses it: one MOP per weight tile, DEST address written before each
//   var 1  one MOP per K step over its ct weight tiles (the LLK's "row MOP"; row_stack.h, layout 0)
//   var 2 / 3  attempts to stack the output rows in DEST tile 0 (below): they do not work
// dump = 1: DEST tile 0 also goes to cb_full as a 32x32 tile.
// The K sweep is repeated `rep` times into the same DEST tiles (timing: slope over rep).
#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/dataflow_buffer.h"

#include "api/compute/experimental/pack_rows_to_addr.h"

// LAYOUT 0: the LLK's row MOP (output tile j in DEST tile j; only ADDR_MOD_4 differs from the LLK's full-tile version:
// with a 1x32 in0 the second MVMUL of a phase has to return DEST to the tile's base (cr) instead of the block's (clr)).
// LAYOUT 1 / 2: attempts to stack the ct output rows in DEST tile 0 (row j of the two upper faces / rows 2j, 2j + 1
// of face 0). They do NOT work: an MVMUL writes an aligned block of 8 DEST rows, row i of the block from row i of
// SrcB's block, and DEST steps below 8 rows are ignored - all tiles accumulate into row 0 (dstep_probe.py show=1).
namespace rowstack {
template <uint32_t LAYOUT>
ALWI void init(uint32_t in0, uint32_t in1, uint32_t ct, uint32_t kt) {
    state_configure(in1, in0, __builtin_LINE());
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0, ct, 1, kt)));
    MATH((llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE, true>(in0, in1, 0, ct, 1)));
    MATH((ckernel::addr_mod_t{
              .srca = {.incr = 16, .clr = 0, .cr = 0},
              .srcb = {.incr = 16, .clr = 0, .cr = 0},
              .dest = {.incr = 0, .clr = 0, .cr = 1},
          }
              .set(ckernel::ADDR_MOD_4)));
    if constexpr (LAYOUT == 2) {
        MATH((ckernel::addr_mod_t{
                  .srca = {.incr = 16, .clr = 0, .cr = 0},
                  .srcb = {.incr = 0, .clr = 0, .cr = 0},
                  .dest = {.incr = 1, .clr = 0, .cr = 0},
              }
                  .set(ckernel::ADDR_MOD_2)));
    }
}

template <uint32_t LAYOUT>
ALWI void steps(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t ct, uint32_t kt, uint32_t k_steps, uint32_t stride) {
    UNPACK(({
        for (uint32_t k = 0; k < k_steps; k++) {
            llk_unpack_AB_matmul(in0, in1, i0 + k, i1 + k * stride, ct, 1, kt);
        }
    }));
    if constexpr (LAYOUT == 0) {
        MATH((llk_math_matmul<MATH_FIDELITY, MM_THROTTLE, true>(0, ct, 1, k_steps)));
    } else {
        MATH(({
            ckernel::addr_mod_t{
                .srca = {.incr = 0, .clr = 1, .cr = 1},
                .srcb = {.incr = 0, .clr = 1, .cr = 1},
                .dest = {.incr = LAYOUT, .clr = 0, .cr = 1},
                .fidelity = {.incr = 0, .clr = 1},
            }
                .set(ckernel::ADDR_MOD_6);
            ckernel::math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
            for (uint32_t k = 0; k < k_steps; k++) {
                ckernel::ckernel_template::run();
            }
            ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ckernel::ADDR_MOD_6);
        }));
    }
}
}  // namespace rowstack


void kernel_main() {
    constexpr uint32_t cb_xt = get_named_compile_time_arg_val("cb_xt");
    constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
    constexpr uint32_t cb_od = get_named_compile_time_arg_val("cb_od");
    constexpr uint32_t KT = get_named_compile_time_arg_val("kt");
    constexpr uint32_t CT = get_named_compile_time_arg_val("ct");
    constexpr uint32_t REP = get_named_compile_time_arg_val("rep");
    constexpr uint32_t VAR = get_named_compile_time_arg_val("var");

    DataflowBuffer od(cb_od);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_xt, cb_w, cb_od);
    pack_init(cb_od);

    constexpr uint32_t cb_full = get_named_compile_time_arg_val("cb_full");
    constexpr uint32_t DUMP = get_named_compile_time_arg_val("dump");
    constexpr uint32_t LAYOUT = VAR == 2 ? 2 : (VAR == 3 ? 1 : 0);
    const uint32_t od_addr = get_arg_val<uint32_t>(0);
    DataflowBuffer full(cb_full);

    if constexpr (VAR == 0) {
        matmul_block_init(cb_xt, cb_w, 0, CT, 1, KT);
    } else {
        rowstack::init<LAYOUT>(cb_xt, cb_w, CT, KT);
    }
    tile_regs_acquire();
    for (uint32_t r = 0; r < REP; r++) {
        if constexpr (VAR == 0) {
            matmul_block_k(cb_xt, cb_w, 0, 0, 0, 0, CT, 1, KT, KT, CT);
        } else {
            rowstack::steps<LAYOUT>(cb_xt, cb_w, 0, 0, CT, KT, KT, CT);
        }
    }
    tile_regs_commit();
    od.reserve_back(CT);
    tile_regs_wait();
    if constexpr (VAR <= 1) {
        pack_block(0, cb_od, CT);
    } else {
        pack_rows_to_addr_init(2 * CT);
        pack_rows_to_addr(0, od_addr >> 4);
        pack_rows_to_addr_uninit();
        pack_init(cb_od);
    }
    if constexpr (DUMP) {
        pack_reconfig_data_format(cb_od, cb_full);
        pack_init(cb_full);
        pack_tile<true>(0, cb_full, 0);
    }
    tile_regs_release();
    od.push_back(CT);
    od.wait_front(CT);
    od.pop_front(CT);
}
