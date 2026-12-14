// Decoder self attention for one head per core, key/value caches resident in this core's L1.
//
//   out[0, 0:64] = softmax(q @ K[0..pos]^T) @ V[0..pos]      (1/sqrt(d) is folded into q by the host weights)
//
//   cb_in    2 tiles, q in tile row 0 (fetched by the data movement kernel, which has also stored this token's key
//            and value rows in the caches and written the mask row before it pushes cb_in)
//   cb_pos   one page, the position in word 0
//   cb_k     keys:   NT x 2 tiles, tile (c, j) at index j * NT + c, tile rows = positions 32c.., columns = dims 32j..
//            (each tile is used transposed, so a new key is one tile row)
//   cb_v     values: NT x 2 tiles, tile (c, j) at index c * 2 + j
//   cb_mrow  1 tile, row 0 = 0 for the positions <= pos of the last key tile in use, very negative after them
//   cb_one   a tile with 1.0 at [0,0];  cb_ones  a tile of ones
//
// Only the n = pos / 32 + 1 key tiles in use are touched. Stage 1: p = exp(q @ K^T + mask), packed to cb_p.
// Stage 2: [sum p v | sum p] = p @ [V | ones], then (sum p v) * (1 / sum p) with SFPU operations, packed to cb_out.
#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/dataflow_buffer.h"

#ifndef SA_EXP_ITER
#define SA_EXP_ITER 2      // SFPU iterations per face: 2 covers rows 0-3
#endif

void kernel_main() {
    constexpr uint32_t cb_in = get_named_compile_time_arg_val("cb_in");
    constexpr uint32_t cb_pos = get_named_compile_time_arg_val("cb_pos");
    constexpr uint32_t cb_k = get_named_compile_time_arg_val("cb_k");
    constexpr uint32_t cb_v = get_named_compile_time_arg_val("cb_v");
    constexpr uint32_t cb_mrow = get_named_compile_time_arg_val("cb_mrow");
    constexpr uint32_t cb_one = get_named_compile_time_arg_val("cb_one");
    constexpr uint32_t cb_ones = get_named_compile_time_arg_val("cb_ones");
    constexpr uint32_t cb_p = get_named_compile_time_arg_val("cb_p");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t NT = get_named_compile_time_arg_val("n_tiles");     // key tiles the caches hold (<= 8)

    DataflowBuffer in_dfb(cb_in);
    DataflowBuffer pos_dfb(cb_pos);
    DataflowBuffer p_dfb(cb_p);
    DataflowBuffer out_dfb(cb_out);

#ifdef SA_ROW_MOP
    constexpr bool row_mop = true;
#else
    constexpr bool row_mop = false;
#endif
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in, cb_k, cb_p);

    pos_dfb.wait_front(1);
    in_dfb.wait_front(2);
    uint32_t pos = read_tile_value(cb_pos, 0, 0);
    if (pos >= NT * 32) {
        pos = NT * 32 - 1;
    }
    const uint32_t n = (pos >> 5) + 1;

    // ---- stage 1: p = exp(q @ K^T + mask)
    matmul_block_init<row_mop>(cb_in, cb_k, 1, n, 1, 2);
    tile_regs_acquire();
    matmul_block_k<row_mop>(cb_in, cb_k, 0, 0, 0, 1, n, 1, 2, 2, NT);
    matmul_block_init(cb_one, cb_mrow, 0, 1, 1, 1);
    matmul_block(cb_one, cb_mrow, 0, 0, n - 1, 0, 1, 1, 1);
#ifndef SA_NO_EXP
    exp_tile_init<false>();
    for (uint32_t i = 0; i < n; i++) {
        exp_tile<false, false, InputClamping::ClampToNegative, SA_EXP_ITER>(i, VectorMode::R);
    }
#endif
    tile_regs_commit();
    p_dfb.reserve_back(n);
    tile_regs_wait();
    pack_block(0, cb_p, n);
    tile_regs_release();
    p_dfb.push_back(n);

    // ---- stage 2: DST 0,1 = sum_n p_n v_n ; DST 2 row 0 = sum_n p_n in every column ; out = DST 0,1 / DST 2
    p_dfb.wait_front(n);
    matmul_block_init<row_mop>(cb_p, cb_v, 0, 2, 1, n);
    tile_regs_acquire();
    matmul_block_k<row_mop>(cb_p, cb_v, 0, 0, 0, 0, 2, 1, n, n, 2);
    matmul_block_init<row_mop>(cb_p, cb_ones, 0, 1, 1, n);
    matmul_block_k<row_mop>(cb_p, cb_ones, 0, 0, 2, 0, 1, 1, n, n, 0);
    recip_tile_init();
    recip_tile(2, VectorMode::R);
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 0, VectorMode::R);
    mul_binary_tile(1, 2, 1, VectorMode::R);
    tile_regs_commit();
    out_dfb.reserve_back(2);
    tile_regs_wait();
    pack_block(0, cb_out, 2);
    tile_regs_release();
    out_dfb.push_back(2);
    p_dfb.pop_front(n);
    in_dfb.pop_front(2);
    pos_dfb.pop_front(1);
}
