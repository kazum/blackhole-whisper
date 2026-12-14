// Cross attention for one query row per core, keys and values resident in this core's L1.
//
//   out[0, 0:64] = softmax(q @ KT) @ V          (one head per core; 1/sqrt(d) is folded into KT by the host)
//
//   cb_q     2 tiles, q in tile row 0
//   cb_kt    KT [64 x 32*NK] (2 tile rows x NK tile columns), cb_v  V [32*NK x 64] (NK tile rows x 2 tile columns)
//   cb_kbias one chunk of tiles added to the scores of the last chunk (0 for real keys, very negative for padding)
//   cb_one   a tile with 1.0 at [0,0];  cb_ones2  2 tiles, the first with ones in column 0
//
// Stage 1, per chunk of CH key tiles: scores = q @ KT, exp, pack to cb_p.
// Stage 2: [sum_n p_n v_n | sum_n p_n] = p @ [V | ones], reciprocal of the sum, pack to cb_t.
// Stage 3: out = (sum p v) * (1 / sum p)  (scalar broadcast), pack to the output tensor.
#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/dataflow_buffer.h"

#ifndef XA_EXP_ITER
#define XA_EXP_ITER 2
#endif

void kernel_main() {
    constexpr uint32_t cb_q = get_named_compile_time_arg_val("cb_q");
    constexpr uint32_t cb_kt = get_named_compile_time_arg_val("cb_kt");
    constexpr uint32_t cb_v = get_named_compile_time_arg_val("cb_v");
    constexpr uint32_t cb_kbias = get_named_compile_time_arg_val("cb_kbias");
    constexpr uint32_t cb_one = get_named_compile_time_arg_val("cb_one");
    constexpr uint32_t cb_ones2 = get_named_compile_time_arg_val("cb_ones2");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t cb_p = get_named_compile_time_arg_val("cb_p");
    constexpr uint32_t cb_t = get_named_compile_time_arg_val("cb_t");
    constexpr uint32_t n_chunks = get_named_compile_time_arg_val("n_chunks");
    constexpr uint32_t CH = get_named_compile_time_arg_val("chunk");   // key tiles per chunk (<= 8 with 32-bit accumulation)
    constexpr uint32_t NK = n_chunks * CH;                             // key tiles

    DataflowBuffer q_dfb(cb_q);
    DataflowBuffer p_dfb(cb_p);
    DataflowBuffer t_dfb(cb_t);
    DataflowBuffer out_dfb(static_cast<uint16_t>(cb_out));

#ifdef XA_ROW_MOP
    constexpr bool row_mop = true;
#else
    constexpr bool row_mop = false;
#endif
#ifdef XA_EXP_APPROX
    constexpr bool exp_approx = true;
#else
    constexpr bool exp_approx = false;
#endif
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_kt, cb_p);
    exp_tile_init<exp_approx>();

#ifdef XA_LOCAL
    q_dfb.reserve_back(2);      // the query is already in this core's tensor
    q_dfb.push_back(2);
#endif
    q_dfb.wait_front(2);        // otherwise the data movement kernel fetches it

    // ---- stage 1: p = exp(q @ KT + key bias)
    for (uint32_t c = 0; c < n_chunks; c++) {
#ifndef XA_INIT_ONCE
        matmul_block_init<row_mop>(cb_q, cb_kt, 0, CH, 1, 2);
#else
        if (c == 0) {
            matmul_block_init<row_mop>(cb_q, cb_kt, 0, CH, 1, 2);
        }
#endif
        tile_regs_acquire();
        matmul_block_k<row_mop>(cb_q, cb_kt, 0, c * CH, 0, 0, CH, 1, 2, 2, NK);
        if (c == n_chunks - 1) {
            reconfig_data_format_srca(cb_kt, cb_kbias);
            matmul_block<row_mop>(cb_one, cb_kbias, 0, 0, 0, 0, CH, 1, 2);
            reconfig_data_format_srca(cb_kbias, cb_kt);
        }
#ifndef XA_NO_EXP
        for (uint32_t i = 0; i < CH; i++) {
            exp_tile<exp_approx, false, InputClamping::ClampToNegative, XA_EXP_ITER>(i, VectorMode::R);
        }
#endif
        tile_regs_commit();
        p_dfb.reserve_back(CH);
        tile_regs_wait();
        pack_block(0, cb_p, CH);
        tile_regs_release();
        p_dfb.push_back(CH);
    }

    // ---- stage 2: DST 0,1 = sum_n p_n v_n ; DST 2 = sum_n p_n ; then 1 / sum
    p_dfb.wait_front(NK);
    reconfig_data_format(cb_v, cb_p);          // SrcA = values (in1), SrcB = p (in0)
    matmul_block_init<row_mop>(cb_p, cb_v, 0, 2, 1, NK);
    recip_tile_init();
    tile_regs_acquire();
    matmul_block_k<row_mop>(cb_p, cb_v, 0, 0, 0, 0, 2, 1, NK, NK, 2);
#ifdef XA_Z1
    matmul_block_init<row_mop>(cb_p, cb_ones2, 0, 1, 1, NK);          // the sum needs one output tile only
    matmul_block_k<row_mop>(cb_p, cb_ones2, 0, 0, 2, 0, 1, 1, NK, NK, 0);
#else
    matmul_block_k<row_mop>(cb_p, cb_ones2, 0, 0, 2, 0, 2, 1, NK, NK, 0);
#endif
    recip_tile(2, VectorMode::R);
#ifdef XA_SFPU_NORM
    // cb_ones2's first tile is all ones here, so row 0 of DST 2 holds 1 / sum in every column: scale in place and
    // pack the result directly (no third stage)
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 0, VectorMode::R);
    mul_binary_tile(1, 2, 1, VectorMode::R);
    tile_regs_commit();
    out_dfb.reserve_back(2);
    tile_regs_wait();
    pack_reconfig_data_format(cb_p, cb_out);
    pack_block(0, cb_out, 2);
    tile_regs_release();
    out_dfb.push_back(2);
    p_dfb.pop_front(NK);
    q_dfb.pop_front(2);
#ifdef XA_LOCAL
    out_dfb.wait_front(2);
    out_dfb.pop_front(2);
#endif
    return;
#endif
    tile_regs_commit();
    t_dfb.reserve_back(3);
    tile_regs_wait();
    pack_reconfig_data_format(cb_p, cb_t);
    pack_block(0, cb_t, 3);
    tile_regs_release();
    t_dfb.push_back(3);
    p_dfb.pop_front(NK);

    // ---- stage 3: out = (sum p v) * (1 / sum p)
    t_dfb.wait_front(3);
    reconfig_data_format(cb_t, cb_t);
    mul_bcast_scalar_init(cb_t, cb_t);
    tile_regs_acquire();
    mul_tiles_bcast_scalar(cb_t, cb_t, 0, 2, 0);
    mul_tiles_bcast_scalar(cb_t, cb_t, 1, 2, 1);
    tile_regs_commit();
    out_dfb.reserve_back(2);
    tile_regs_wait();
    pack_reconfig_data_format(cb_t, cb_out);
    pack_block(0, cb_out, 2);
    tile_regs_release();
    out_dfb.push_back(2);
    t_dfb.pop_front(3);
    q_dfb.pop_front(2);
#ifdef XA_LOCAL
    out_dfb.wait_front(2);
    out_dfb.pop_front(2);
#endif
}
