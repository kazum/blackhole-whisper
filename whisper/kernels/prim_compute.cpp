// Probe of the building blocks of the merged decoder-layer program. One core, x = 1280 values stored densely
// (2 bytes each, zero padded to two 32x32 tiles) in local SRAM, seen through two circular buffers:
//   cb_xt  1x32 tiles (64 B pages)  -> in0 of the matmul
//   cb_xf  32x32 tiles              -> element-wise operations on 1024 values at a time
// Tests (each repeated `rep_*` times for timing):
//   stats  sum(x^2) and sum(x) with mul_reduce_scalar / sum_reduce_scalar on the 32x32 view
//   tr     sum(x^2) as (1x32 tile) @ (1x32 tile)^T
//   mm     y = x @ W + x[own 64] (identity tile), packed as dense rows to an L1 address
#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/experimental/mul_reduce_scalar.h"
#include "api/compute/experimental/sum_reduce_scalar.h"
#include "api/compute/experimental/pack_rows_to_addr.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    constexpr uint32_t cb_xt = get_named_compile_time_arg_val("cb_xt");
    constexpr uint32_t cb_xf = get_named_compile_time_arg_val("cb_xf");
    constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
    constexpr uint32_t cb_i = get_named_compile_time_arg_val("cb_i");
    constexpr uint32_t cb_ones = get_named_compile_time_arg_val("cb_ones");
    constexpr uint32_t cb_stat = get_named_compile_time_arg_val("cb_stat");
    constexpr uint32_t cb_od = get_named_compile_time_arg_val("cb_od");
    constexpr uint32_t KT = get_named_compile_time_arg_val("kt");
    constexpr uint32_t CT = get_named_compile_time_arg_val("ct");
    constexpr uint32_t REP_STATS = get_named_compile_time_arg_val("rep_stats");
    constexpr uint32_t REP_TR = get_named_compile_time_arg_val("rep_tr");
    constexpr uint32_t REP_MM = get_named_compile_time_arg_val("rep_mm");
    constexpr uint32_t SQ_MODE = get_named_compile_time_arg_val("sq_mode");
    constexpr uint32_t OWN = get_named_compile_time_arg_val("own");      // first tile of this core's own 64 values
    const uint32_t out_addr = get_arg_val<uint32_t>(0);

    constexpr uint32_t PACK_MODE = get_named_compile_time_arg_val("pack_mode");
    DataflowBuffer stat_dfb(cb_stat);
    DataflowBuffer od_dfb(cb_od);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_xt, cb_w, cb_stat);

    constexpr bool timing = REP_STATS > 1 || REP_TR > 1 || REP_MM > 1;   // then the stat pages are not kept
    auto pack_stat = [&]() {
        tile_regs_commit();
        stat_dfb.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, cb_stat);
        tile_regs_release();
        stat_dfb.push_back(1);
        if (timing) {
            stat_dfb.wait_front(1);
            stat_dfb.pop_front(1);
        }
    };

    // ---- stats on the 32x32 view
    for (uint32_t r = 0; r < REP_STATS; r++) {
        reconfig_data_format_srca(cb_w, cb_xf);
        tile_regs_acquire();
        if constexpr (SQ_MODE == 0) {
            mul_reduce_scalar_init(cb_xf, cb_xf);
            mul_reduce_scalar_tile<PoolType::SUM, DST_ACCUM_MODE, true>(cb_xf, cb_xf, cb_stat, 2);
        } else if constexpr (SQ_MODE == 1) {
            mul_reduce_scalar_init(cb_xf, cb_xf);
            mul_reduce_scalar_tile<PoolType::SUM, DST_ACCUM_MODE, false>(cb_xf, cb_xf, cb_stat, 2);
        } else if constexpr (SQ_MODE == 2) {
            mul_reduce_scalar_init_fidelity<MathFidelity::HiFi4>(cb_xf, cb_xf);
            mul_reduce_scalar_tile_fidelity<MathFidelity::HiFi4, MathFidelity::HiFi4, false>(cb_xf, cb_xf, cb_stat, 2);
        } else {
            mul_reduce_scalar_init_fidelity<MathFidelity::LoFi>(cb_xf, cb_xf);
            mul_reduce_scalar_tile_fidelity<MathFidelity::LoFi, MathFidelity::LoFi, false>(cb_xf, cb_xf, cb_stat, 2);
        }
        pack_stat();                                         // page 0: sum of squares at [0,0]
        sum_reduce_scalar_init(cb_xf);
        tile_regs_acquire();
        sum_reduce_scalar_tile(cb_xf, cb_stat, 2);
        pack_stat();                                         // page 1: sum at [0,0]
        mul_reduce_scalar_uninit();
    }

    // ---- x @ x^T with 1x32 tiles on both sides
    for (uint32_t r = 0; r < REP_TR; r++) {
        if (r == 0) {
            reconfig_data_format_srca(cb_xf, cb_xt);
        }
        matmul_block_init(cb_xt, cb_xt, 1, 1, 1, KT);
        tile_regs_acquire();
        matmul_block_k(cb_xt, cb_xt, 0, 0, 0, 1, 1, 1, KT, KT, 1);
        reconfig_data_format_srca(cb_xt, cb_i);
        matmul_block_k(cb_xt, cb_ones, 0, 0, 1, 0, 1, 1, KT, KT, 0);     // sum in tile 1 (all of row 0)
        reconfig_data_format_srca(cb_i, cb_xt);
        pack_stat();                                         // page 2
    }

    // ---- matmul with the 1x32 view, residual through an identity tile, dense row pack
    pack_reconfig_data_format(cb_stat, cb_od);
    for (uint32_t r = 0; r < REP_MM; r++) {
        reconfig_data_format_srca(r == 0 ? cb_xt : cb_i, cb_w);
        matmul_block_init(cb_xt, cb_w, 0, CT, 1, KT);
        tile_regs_acquire();
        matmul_block_k(cb_xt, cb_w, 0, 0, 0, 0, CT, 1, KT, KT, CT);
        reconfig_data_format_srca(cb_w, cb_i);
        for (uint32_t j = 0; j < CT; j++) {
            matmul_block(cb_xt, cb_i, OWN + j, 0, j, 0, 1, 1, KT);
        }
        tile_regs_commit();
        if constexpr (PACK_MODE == 0) {
            tile_regs_wait();
            pack_rows_to_addr_init(1);
            for (uint32_t j = 0; j < CT; j++) {
                pack_rows_to_addr(j, (out_addr >> 4) + 4 * j);
            }
            pack_rows_to_addr_uninit();
            tile_regs_release();
        } else {
            od_dfb.reserve_back(CT);
            tile_regs_wait();
            if (r == 0) {
                pack_init(cb_od);
            }
            pack_block(0, cb_od, CT);
            tile_regs_release();
            od_dfb.push_back(CT);
            od_dfb.wait_front(CT);
            od_dfb.pop_front(CT);
        }
    }
}
