// Cross attention for one query row per core, keys and values resident in this core's L1 — four score rows per tile.
//
//   out[0, 0:64] = softmax(q @ KT) @ V          (one head per core; 1/sqrt(d) is folded into KT by the host)
//
// The SFPU works on four tile rows at a time, so a tile that holds one row of scores wastes three quarters of every
// exp. Here score tile g holds the scores of key tiles g, NG+g, 2NG+g, 3NG+g in its rows 0..3 (NG = key tiles / 4):
//   * cb_q+i (i = 0..3) are four views of one buffer [zero tile | q tile 0 | q tile 1], view i starting 32*i bytes
//     before the q tiles. A tile read 32*i bytes early shows the query in tile row i and zeros elsewhere, so
//     "view i @ key tile" lands in row i of the accumulator.
//   * cb_p+i (i = 0..3) are four views of the packed score tiles, view i starting 32*i bytes into them: row i of
//     every tile appears as row 0 (the rows below it are harmless), so "view i @ value tiles" is the usual
//     one-row matmul and the result is in row 0.
// The exp and the packing touch NG tiles instead of 4*NG.
//
//   cb_kt   KT [64 x 32*NF] (2 tile rows x NF tile columns);  cb_v  V [32*NF x 64] (NF tile rows x 2 tile columns)
//   cb_kb   2 tiles added to the last two score tiles (very negative in row 3 at the padding keys)
//   cb_e33  a tile with 1.0 at [3,3];  cb_ones2  first tile all ones
#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/dataflow_buffer.h"

#ifndef XA_EXP_ITER
#define XA_EXP_ITER 2      // SFPU iterations per face: 2 covers rows 0-3
#endif

void kernel_main() {
    constexpr uint32_t cb_q = get_named_compile_time_arg_val("cb_q");          // first of 4 consecutive ids
    constexpr uint32_t cb_p = get_named_compile_time_arg_val("cb_p");          // first of 4 consecutive ids
    constexpr uint32_t cb_kt = get_named_compile_time_arg_val("cb_kt");
    constexpr uint32_t cb_v = get_named_compile_time_arg_val("cb_v");
    constexpr uint32_t cb_kb = get_named_compile_time_arg_val("cb_kb");
    constexpr uint32_t cb_e33 = get_named_compile_time_arg_val("cb_e33");
    constexpr uint32_t cb_ones2 = get_named_compile_time_arg_val("cb_ones2");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t cb_sync = get_named_compile_time_arg_val("cb_sync");
    constexpr uint32_t NF = get_named_compile_time_arg_val("n_key_tiles");     // 48
    constexpr uint32_t G = get_named_compile_time_arg_val("chunk");            // score tiles per accumulator load (<= 8)
    constexpr uint32_t NG = NF / 4;                                            // score tiles
    constexpr uint32_t n_chunks = NG / G;

    DataflowBuffer sync_dfb(cb_sync);
    DataflowBuffer p_dfb(cb_p);
    DataflowBuffer out_dfb(cb_out);

#ifdef XA_ROW_MOP
    constexpr bool row_mop = true;
#else
    constexpr bool row_mop = false;
#endif
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_kt, cb_p);
    exp_tile_init<false>();
    sync_dfb.wait_front(1);        // the data movement kernel has put the query in place

    // ---- stage 1: p = exp(q @ KT + key bias), four key tiles per score tile
    matmul_block_init<row_mop>(cb_q, cb_kt, 0, G, 1, 2);
    for (uint32_t c = 0; c < n_chunks; c++) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; i++) {
            matmul_block_k<row_mop>(cb_q + i, cb_kt, 0, i * NG + c * G, 0, 0, G, 1, 2, 2, NF);
        }
        if (c == n_chunks - 1) {
            reconfig_data_format_srca(cb_kt, cb_kb);
            matmul_block_init<row_mop>(cb_e33, cb_kb, 0, 2, 1, 1);
            matmul_block<row_mop>(cb_e33, cb_kb, 0, 0, G - 2, 0, 2, 1, 1);
        }
#ifndef XA_NO_EXP
        for (uint32_t g = 0; g < G; g++) {
            exp_tile<false, false, InputClamping::ClampToNegative, XA_EXP_ITER>(g, VectorMode::R);
        }
#endif
        tile_regs_commit();
        p_dfb.reserve_back(G);
        tile_regs_wait();
        pack_block(0, cb_p, G);
        tile_regs_release();
        p_dfb.push_back(G);
    }

    // ---- stage 2: DST 0,1 = sum p v ; DST 2 row 0 = sum p in every column ; out = DST 0,1 / DST 2
    p_dfb.wait_front(NG);
    reconfig_data_format(cb_v, cb_p);          // SrcA = values (in1), SrcB = p (in0)
    matmul_block_init<row_mop>(cb_p, cb_v, 0, 2, 1, NG);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 4; i++) {
        matmul_block_k<row_mop>(cb_p + i, cb_v, 0, i * NG * 2, 0, 0, 2, 1, NG, NG, 2);
    }
    matmul_block_init<row_mop>(cb_p, cb_ones2, 0, 1, 1, NG);
    for (uint32_t i = 0; i < 4; i++) {
        matmul_block_k<row_mop>(cb_p + i, cb_ones2, 0, 0, 2, 0, 1, 1, NG, NG, 0);
    }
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
    p_dfb.pop_front(NG);
    sync_dfb.pop_front(1);
}
