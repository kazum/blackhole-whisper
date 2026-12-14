// SPDX-License-Identifier: Apache-2.0
// The matmul part of this file is derived, through gmm_compute.cpp, from tt-metal (https://github.com/tenstorrent/tt-metal, commit 81a4413):
// ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation_gathered.cpp,
// SPDX-FileCopyrightText: (c) 2024 Tenstorrent USA, Inc., licensed under the Apache License 2.0. This file is a
// modified version (see the description below).
//
// Layer norm fused into the ring-gather matmul (weights resident in L1), plus resident row vectors and GELU.
//
//   y = ((x - mean(x)) * rsqrt(var(x) + eps)) @ W + sum_j extra_j      (then the optional activation)
//
// The host stores W with the mean over its rows removed from every column, so (x - mean(x)) @ W == x @ W and only
// the scale r = rsqrt(var + eps) is left to apply. Every core sees the whole of x during the gather:
//   phase A  as the shards arrive: DST0[0,0] += x_tile @ x_tile^T (sum of squares), DST1[0,:] += x_tile @ ones (sum);
//            then r in DST0[0,0] with a few SFPU operations, packed as one float32 tile to cb_r
//   phase B  the matmul as in gmm_compute.cpp (the shards are still in the buffers), result row scaled by r (read
//            back from cb_r and applied as an SFPU scalar), extras added, activation, pack.
// Derived from tt-metal's bmm_large_block_zm_fused_bias_activation_gathered.cpp (Apache-2.0).
#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/operations/matmul/device/kernels/compute/bmm_fused_activation.hpp"

#ifndef GELU_ITER
#define GELU_ITER 2   // SFPU iterations per face: 2 covers rows 0-3
#endif

void kernel_main() {
    constexpr uint32_t in0_block_w = get_compile_time_arg_val(0);          // tiles of in0 per ring shard
    constexpr uint32_t in1_block_num_tiles = get_compile_time_arg_val(5);  // in1 tiles per ring shard
    constexpr uint32_t in1_per_core_w = get_compile_time_arg_val(8);       // output tiles per core
    constexpr uint32_t num_blocks = get_compile_time_arg_val(9);           // ring size
    constexpr uint32_t out_subblock_h = get_compile_time_arg_val(10);
    constexpr uint32_t out_subblock_w = get_compile_time_arg_val(11);
    constexpr uint32_t out_tiles = get_compile_time_arg_val(14);

    constexpr uint32_t in0_id = get_named_compile_time_arg_val("cb_in0");
    constexpr uint32_t in1_id = get_named_compile_time_arg_val("cb_in1");
    constexpr uint32_t in2_id = get_named_compile_time_arg_val("cb_in2");
    constexpr uint32_t sync2_id = get_named_compile_time_arg_val("cb_sync2");
    constexpr uint32_t out_id = get_named_compile_time_arg_val("cb_mm_out_0");
    constexpr uint32_t n_extra = get_named_compile_time_arg_val("n_extra");
    constexpr uint32_t one_id = get_named_compile_time_arg_val("cb_one");
    constexpr uint32_t extra_ids[3] = {
        get_named_compile_time_arg_val("cb_x0"),
        get_named_compile_time_arg_val("cb_x1"),
        get_named_compile_time_arg_val("cb_x2")};
    constexpr uint32_t ones_id = get_named_compile_time_arg_val("cb_ones");    // a tile of ones
    constexpr uint32_t r_id = get_named_compile_time_arg_val("cb_r");          // one float32 tile
    constexpr uint32_t inv_n_bits = get_named_compile_time_arg_val("ln_inv_n");
    constexpr uint32_t eps_bits = get_named_compile_time_arg_val("ln_eps");

    const uint32_t core_type = get_arg_val<uint32_t>(0);
    if (core_type != 1) {
        return;
    }
    const uint32_t ring_idx = get_arg_val<uint32_t>(1);

    DataflowBuffer in0_dfb(in0_id);
    DataflowBuffer in2_dfb(in2_id);
    DataflowBuffer sync2_buf(sync2_id);
    DataflowBuffer r_dfb(r_id);
    DataflowBuffer out_dfb(static_cast<uint16_t>(out_id));

    compute_kernel_hw_startup<SrcOrder::Reverse>(in0_id, in1_id, out_id);
#ifdef GMM_ROW_MOP
    constexpr bool row_mop = true;
#else
    constexpr bool row_mop = false;
#endif

    sync2_buf.wait_front(1);
    sync2_buf.pop_front(1);
    in0_dfb.reserve_back(in0_block_w);      // this core's own shard is already in its tensor
    in0_dfb.push_back(in0_block_w);

    // ---- phase A: statistics of x
    reconfig_data_format_srca(in1_id, in0_id);
    matmul_block_init(in0_id, in0_id, 1, 1, 1, in0_block_w);
    tile_regs_acquire();
#ifdef GMM_LN_BATCH
    // wait for the whole gather, then two calls per buffer
    constexpr uint32_t rest = (num_blocks - 1) * in0_block_w;
    in0_dfb.wait_front(in0_block_w);
    in2_dfb.wait_front(rest);
    matmul_block_k(in0_id, in0_id, 0, 0, 0, 1, 1, 1, in0_block_w, in0_block_w, 1);
    matmul_block_k(in2_id, in2_id, 0, 0, 0, 1, 1, 1, in0_block_w, rest, 1);
    matmul_block_k(in0_id, ones_id, 0, 0, 1, 1, 1, 1, in0_block_w, in0_block_w, 0);
    matmul_block_k(in2_id, ones_id, 0, 0, 1, 1, 1, 1, in0_block_w, rest, 0);
#else
    for (uint32_t block = 0; block < num_blocks; block++) {
        const uint32_t cb = block == 0 ? in0_id : in2_id;
        const uint32_t base = block == 0 ? 0 : (block - 1) * in0_block_w;
        if (block == 0) {
            in0_dfb.wait_front(in0_block_w);
        } else {
            in2_dfb.wait_front(block * in0_block_w);   // nothing is popped until the end: phase B reads it again
        }
        matmul_block_k(cb, cb, base, base, 0, 1, 1, 1, in0_block_w, in0_block_w, 1);         // += x x^T
        matmul_block_k(cb, ones_id, base, 0, 1, 1, 1, 1, in0_block_w, in0_block_w, 0);       // += x 1
    }
#endif
#ifndef GMM_LN_NOSFPU
    binop_with_scalar_tile_init();
    mul_unary_tile(1, inv_n_bits, VectorMode::R);        // mean (whole row 0)
    mul_unary_tile(0, inv_n_bits, VectorMode::R);        // mean of squares at [0,0]
    mul_binary_tile_init();
    mul_binary_tile(1, 1, 2, VectorMode::R);             // mean^2
    sub_binary_tile_init();
    sub_binary_tile(0, 2, 0, VectorMode::R);             // variance at [0,0]
    binop_with_scalar_tile_init();
    add_unary_tile(0, eps_bits, VectorMode::R);
    rsqrt_tile_init();
    rsqrt_tile(0, VectorMode::R);                        // r at [0,0]
#endif
    tile_regs_commit();
    r_dfb.reserve_back(1);
    tile_regs_wait();
    pack_reconfig_data_format(out_id, r_id);
    pack_block(0, r_id, 1);
    pack_reconfig_data_format(r_id, out_id);
    tile_regs_release();
    r_dfb.push_back(1);
    r_dfb.wait_front(1);
    const uint32_t r_bits = read_tile_value(r_id, 0, 0);
    r_dfb.pop_front(1);

    // ---- phase B: y = r * (x @ W) + extras
    reconfig_data_format_srca(in0_id, in1_id);
    matmul_block_init<row_mop>(in0_id, in1_id, 0, out_subblock_w, out_subblock_h, in0_block_w);
    tile_regs_acquire();
    for (uint32_t block = 0; block < num_blocks; block++) {
        const uint32_t curr_ring_idx = (ring_idx + block) % num_blocks;
        const uint32_t cb = block == 0 ? in0_id : in2_id;
        const uint32_t base = block == 0 ? 0 : (block - 1) * in0_block_w;
        matmul_block_k<row_mop>(
            cb, in1_id, base, in1_block_num_tiles * curr_ring_idx, 0, 0, out_subblock_w, out_subblock_h, in0_block_w,
            in0_block_w, in1_per_core_w);
    }
    binop_with_scalar_tile_init();
    for (uint32_t i = 0; i < out_tiles; i++) {
        mul_unary_tile(i, r_bits, VectorMode::R);
    }
    if constexpr (n_extra > 0) {
        reconfig_data_format_srca(in1_id, extra_ids[0]);
        for (uint32_t j = 0; j < n_extra; ++j) {
            matmul_block<row_mop>(one_id, extra_ids[j], 0, 0, 0, 0, out_subblock_w, out_subblock_h, in0_block_w);
        }
    }
    tile_regs_commit();
    out_dfb.reserve_back(out_tiles);
#ifdef SFPU_ACTIVATION
    // exact GELU on rows 0-3 of the two top faces (the data is one row per tile); the SFPU constants are (re)loaded
    // here because the math thread's SFPU operations above use the same registers
    pack_sfpu_begin();
    PACK(SFPU_UNARY_INIT_FN(gelu, sfpu::gelu_init, (false, DST_ACCUM_MODE)));
    for (uint32_t i = 0; i < out_tiles; i++) {
        PACK(SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_gelu, (false, DST_ACCUM_MODE, GELU_ITER), i, VectorMode::R));
    }
    pack_sfpu_end();
#else
    tile_regs_wait();
#endif
    pack_block(0, out_id, out_tiles);
    tile_regs_release();
    out_dfb.push_back(out_tiles);
    out_dfb.wait_front(out_tiles);
    out_dfb.pop_front(out_tiles);
    in0_dfb.pop_front(in0_block_w);
    in2_dfb.pop_front((num_blocks - 1) * in0_block_w);
}
