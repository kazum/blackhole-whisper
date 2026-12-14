// SPDX-License-Identifier: Apache-2.0
// Parts of this file are derived from tt-metal (https://github.com/tenstorrent/tt-metal, commit 81a4413):
// ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation_gathered.cpp,
// SPDX-FileCopyrightText: (c) 2024 Tenstorrent USA, Inc., licensed under the Apache License 2.0. This file is a
// modified version (see the description below).
//
// Ring-gather matmul with weights resident in L1, plus resident row vectors added to the result in the same launch.
//
// Derived from tt-metal's bmm_large_block_zm_fused_bias_activation_gathered.cpp (Apache-2.0), reduced to the case
// used by the SRAM decoder: one batch, in1 sharded in L1, one output sub-block (no spill), tile-layout output.
//
//   out[0, :] = sum over ring shards of in0_shard @ in1_block   (as the stock kernel)
//             + sum over j < n_extra of extra_j                 (new: bias, residual stream, ...)
//   then the optional fused activation, then pack.
//
// An extra is added as one more inner-dimension step of the same matmul: in0 = a tile holding 1.0 at [0,0],
// in1 = the extra's tiles (values in row 0), so no other LLK than matmul_block is involved.
#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"

#ifdef SFPU_ACTIVATION
#include "ttnn/operations/matmul/device/kernels/compute/bmm_fused_activation.hpp"
#endif

#ifndef GELU_ITER
#define GELU_ITER 2   // SFPU iterations per face: 2 covers rows 0-3
#endif

void kernel_main() {
    constexpr uint32_t in0_block_w = get_compile_time_arg_val(0);          // tiles of in0 per ring shard
    constexpr uint32_t in0_block_num_tiles = get_compile_time_arg_val(2);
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
#ifdef SFPU_ACTIVATION
    constexpr KernelActivation activation_type =
        static_cast<KernelActivation>(get_named_compile_time_arg_val("activation_type"));
    constexpr uint32_t activation_param0 = get_named_compile_time_arg_val("activation_param0");
    constexpr uint32_t activation_param1 = get_named_compile_time_arg_val("activation_param1");
    constexpr uint32_t activation_param2 = get_named_compile_time_arg_val("activation_param2");
#endif

    const uint32_t core_type = get_arg_val<uint32_t>(0);
    if (core_type != 1) {
        return;
    }
    const uint32_t ring_idx = get_arg_val<uint32_t>(1);

    DataflowBuffer in0_dfb(in0_id);
    DataflowBuffer in2_dfb(in2_id);
    DataflowBuffer sync2_buf(sync2_id);
    DataflowBuffer out_dfb(static_cast<uint16_t>(out_id));

#ifdef SFPU_ACTIVATION
    ActivationInitHelper<activation_type, activation_param0, activation_param1>::init();
#endif
    compute_kernel_hw_startup<SrcOrder::Reverse>(in0_id, in1_id, out_id);
#ifdef GMM_ROW_MOP
    constexpr bool row_mop = true;   // Blackhole: one math MOP per output row instead of one per tile (bit-identical)
#else
    constexpr bool row_mop = false;
#endif
    matmul_block_init<row_mop>(in0_id, in1_id, 0, out_subblock_w, out_subblock_h, in0_block_w);

    sync2_buf.wait_front(1);
    sync2_buf.pop_front(1);

    tile_regs_acquire();
    for (uint32_t block = 0; block < num_blocks; block++) {
        const uint32_t curr_ring_idx = (ring_idx + block) % num_blocks;
        const uint32_t input0_id = block == 0 ? in0_id : in2_id;
        auto& input0_dfb = block == 0 ? in0_dfb : in2_dfb;
        if (block == 0) {
            input0_dfb.reserve_back(in0_block_num_tiles);
            input0_dfb.push_back(in0_block_num_tiles);
        }
        input0_dfb.wait_front(in0_block_num_tiles);
        // all inner-dimension steps of this shard in one call
        matmul_block_k<row_mop>(
            input0_id, in1_id, 0, in1_block_num_tiles * curr_ring_idx, 0, 0, out_subblock_w, out_subblock_h,
            in0_block_w, in0_block_w, in1_per_core_w);
        input0_dfb.pop_front(in0_block_num_tiles);
    }
    if constexpr (n_extra > 0) {
        // in1 side (SrcA under SrcOrder::Reverse) switches from the weights' format to the extras' format
        reconfig_data_format_srca(in1_id, extra_ids[0]);
        for (uint32_t j = 0; j < n_extra; ++j) {
            matmul_block<row_mop>(one_id, extra_ids[j], 0, 0, 0, 0, out_subblock_w, out_subblock_h, in0_block_w);
        }
    }
    tile_regs_commit();
    out_dfb.reserve_back(out_tiles);
#if defined(SFPU_ACTIVATION) && defined(GELU_ROW)
    // the data is one row per tile: run the exact GELU on rows 0-3 of the two top faces only
    pack_sfpu_begin();
    for (uint32_t i = 0; i < out_tiles; i++) {
        PACK(SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_gelu, (false, DST_ACCUM_MODE, GELU_ITER), i, VectorMode::R));
    }
    pack_sfpu_end();
#elif defined(SFPU_ACTIVATION)
    apply_activation_from_pack<activation_type, activation_param0, activation_param1, activation_param2>(out_tiles);
#else
    tile_regs_wait();
#endif
    pack_block(0, out_id, out_tiles);
    tile_regs_release();
    out_dfb.push_back(out_tiles);
    out_dfb.wait_front(out_tiles);
    out_dfb.pop_front(out_tiles);
}
