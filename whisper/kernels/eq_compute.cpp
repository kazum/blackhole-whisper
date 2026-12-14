// Encoder Q/K/V linear on one core of the 10 x 10 grid: out[M x 12 tiles] = x[M x 40] @ W[40 x 12] + b, as
// efc1_compute.cpp without the swap and without an activation (see there for the operands), LoFi like tt-metal's
// (the multiplier reads 7 bits of x and 5 of a weight in its one pass), accumulated in 32 bits without spilling.
// Core column cx computes, for the heads 2cx and 2cx + 1, group 0 = q, 1 = k, 2 = v (4 tile columns each).
//   cb_one  ones in columns 0..2; a bias tile holds the bias in rows 0..2 as three terms of 5 significant bits (the
//           first is the bias cut to 5 bits, and so on): one @ bias is then exact in a single pass
//   cb_out  this core's 60 output tiles, tile (g, m, i) at (g * M_MAX + m) * CT + i; eq_io.cpp sends a sub-block
//           when its token (cb_tok) arrives
#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/operations/matmul/device/kernels/compute/bmm_fused_activation.hpp"

namespace {
constexpr uint32_t cb_xg = get_named_compile_time_arg_val("cb_xg");
constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
constexpr uint32_t cb_b0 = get_named_compile_time_arg_val("cb_b0");
constexpr uint32_t cb_one = get_named_compile_time_arg_val("cb_one");
constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
constexpr uint32_t cb_rx = get_named_compile_time_arg_val("cb_rx");
constexpr uint32_t cb_tok = get_named_compile_time_arg_val("cb_tok");
constexpr uint32_t M_MAX = get_named_compile_time_arg_val("m_max");        // tile rows of a shard (5)
constexpr uint32_t XW = get_named_compile_time_arg_val("xw");              // inner tiles per x slot (4)
constexpr uint32_t NX = get_named_compile_time_arg_val("nx");              // x slots (10)
constexpr uint32_t CT = get_named_compile_time_arg_val("ct");              // output columns per group (4)
constexpr uint32_t NG = get_named_compile_time_arg_val("ng");              // groups (3: q, k, v)
constexpr uint32_t NS = get_named_compile_time_arg_val("ns");              // weight slots
constexpr uint32_t SLOT_TILES = get_named_compile_time_arg_val("slot_tiles");   // 8-bit tiles per weight slot (168)
}  // namespace

void kernel_main() {
    const uint32_t m_rows = get_arg_val<uint32_t>(0);           // tile rows that exist on this core (last row: fewer)
    [[maybe_unused]] volatile uint32_t* const done = reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(1));
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_xg, cb_w, cb_out);
    matmul_block_init(cb_xg, cb_w, 0, CT, 1, XW);
    DataflowBuffer rx(cb_rx);
    DataflowBuffer tok(cb_tok);

    for (uint32_t g = 0; g < NG; g++) {
        rx.wait_front(1);
        for (uint32_t m = 0; m < m_rows; m++) {
            tile_regs_acquire();
            for (uint32_t s = 0; s < NX; s++) {
                // x slot s holds inner tiles 4s..4s+3 of every row; the weights of inner tile k are CT tiles apart
                matmul_block_k(cb_xg, cb_w, (s * M_MAX + m) * XW, (g % NS) * SLOT_TILES + s * XW * CT, 0, 0, CT, 1, XW, XW, CT);
            }
            reconfig_data_format_srca(cb_w, cb_b0);
            matmul_block(cb_one, cb_b0 + g % NS, 0, 0, 0, 0, CT, 1, 1);
            reconfig_data_format_srca(cb_b0, cb_w);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < CT; i++) {
                pack_tile<true>(i, cb_out, (g * M_MAX + m) * CT + i);
            }
            tile_regs_release();
            tok.reserve_back(1);                                // eq_io.cpp: this sub-block is in L1
            tok.push_back(1);
        }
        if (g + NS < NG) {
            PACK((done[0] = g + 1));
        }
        rx.pop_front(1);
    }
}
