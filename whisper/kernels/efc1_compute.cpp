// Encoder fc1 on one core of the 10 x 10 grid: out[M x 16 tiles] = GELU(x[M x 40] @ W[40 x 16] + b), with the GELU
// on the pack thread while the math thread is already in the next sub-block (fc1_probe.py: 88 us instead of 171).
//
// Operands (filled by efc1_io.cpp):
//   cb_xg   this core row's x, all 40 inner tiles: 10 slots (one per core of the row) of M_MAX x 4 tiles
//   cb_w    NS weight slots; group g (4 output columns) is in slot g mod NS: 40 x 4 weight tiles (8-bit), then the
//           group's 4 bias tiles
//   cb_b0.. the bias tiles of the slots (bfloat16; the bias is row 0 of its tile)
//   cb_one  a tile with ones in column 0: one @ bias adds the bias to every row
//   cb_rx   one token per group when its weights (and, for the first, the whole of x) have arrived
// With NS < NG the slot of group g is refilled with group g + NS: `done` (read by the data movement kernels) counts
// the groups this core is past. It is written by the pack thread once the last row of the group is committed, i.e.
// after the last read of the slot.
// A sub-block is 1 x 4 output tiles accumulated in DEST over all 40 inner tiles (32-bit, nothing spills to L1).
//
// EF_SWAP: the operands change sides, out^T = W^T @ x^T. The multiplier takes 7 bits of in0 and 5 of in1 per pass, and
// HiFi2 = both passes over in1 with the top 7 bits of in0: with x as in0 the last bit of every activation is dropped,
// with the 8-bit weights (7 bits) as in0 nothing is. cb_w: a slot is 4 rows (output tile columns) of 41 tiles, the
// row's 40 weight tiles of W^T and its bias tile (the bias in columns 0 and 16, top 7 bits + rest); cb_xg is in1,
// transposed by the unpacker; cb_one: ones in columns 0 and 16. The 4 x 1 block in DEST is out^T, so every tile is
// transposed in DEST before the commit (fc1_probe.py: + 10 us).
#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/gelu.h"
#ifdef EF_SWAP
#include "api/compute/transpose_dest.h"
#endif
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/operations/matmul/device/kernels/compute/bmm_fused_activation.hpp"
// the GELU on the pack thread, one SFPU call per committed sub-block (4 tiles) for our own routines
#if defined(EF_GELU_P8)
#include "gelu_p8.h"         // relu - a q(a)^8: max error 1.6e-6
#define EF_GELU_INIT() GELU_P8_INIT()
#define EF_GELU_BLOCK() GELU_P8_BLOCK()
#elif defined(EF_GELU_R7)
#include "gelu_r7i.h"        // relu + a degree-7 polynomial bump: max error 1.7e-4
#define EF_GELU_INIT() GELU_R7_INIT()
#define EF_GELU_BLOCK() GELU_R7_BLOCK()
#endif

namespace {
constexpr uint32_t cb_xg = get_named_compile_time_arg_val("cb_xg");
constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
constexpr uint32_t cb_b0 = get_named_compile_time_arg_val("cb_b0");
constexpr uint32_t cb_one = get_named_compile_time_arg_val("cb_one");
constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
constexpr uint32_t cb_rx = get_named_compile_time_arg_val("cb_rx");
constexpr uint32_t M_MAX = get_named_compile_time_arg_val("m_max");        // tile rows of a shard (5)
constexpr uint32_t XW = get_named_compile_time_arg_val("xw");              // inner tiles per x slot (4)
constexpr uint32_t NX = get_named_compile_time_arg_val("nx");              // x slots (10)
constexpr uint32_t CT = get_named_compile_time_arg_val("ct");              // output columns per group (4)
constexpr uint32_t NG = get_named_compile_time_arg_val("ng");              // groups (4)
constexpr uint32_t NS = get_named_compile_time_arg_val("ns");              // weight slots
constexpr uint32_t SLOT_TILES = get_named_compile_time_arg_val("slot_tiles");   // 8-bit tiles per weight slot (168)
constexpr bool FAST = get_named_compile_time_arg_val("fast") != 0;
constexpr uint32_t KT = XW * NX;
constexpr uint32_t NT = CT * NG;
}  // namespace

void kernel_main() {
    const uint32_t m_rows = get_arg_val<uint32_t>(0);           // tile rows that exist on this core (last row: fewer)
    [[maybe_unused]] volatile uint32_t* const done = reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(1));
#ifndef EF_NO_GELU
#ifdef EF_GELU_INIT
    EF_GELU_INIT();
#else
    gelu_tanh_tile_init_pack<FAST>();
#endif
#endif
#ifdef EF_SWAP
    constexpr uint32_t KW = KT + 1;                             // tiles per weight row
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_w, cb_xg, cb_out);
    matmul_block_init(cb_w, cb_xg, 1, 1, CT, KW);
#else
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_xg, cb_w, cb_out);
    matmul_block_init(cb_xg, cb_w, 0, CT, 1, XW);
#endif
    DataflowBuffer rx(cb_rx);

    for (uint32_t g = 0; g < NG; g++) {
        rx.wait_front(1);
        for (uint32_t m = 0; m < m_rows; m++) {
            tile_regs_acquire();
#ifdef EF_SWAP
            const uint32_t wb = (g % NS) * SLOT_TILES;
            for (uint32_t s = 0; s < NX; s++) {
#ifdef EF_SWAP_LOOP
                for (uint32_t k = 0; k < XW; k++) {
                    matmul_block(cb_w, cb_xg, wb + s * XW + k, (s * M_MAX + m) * XW + k, 0, 1, 1, CT, KW);
                }
#else
                matmul_block_k(cb_w, cb_xg, wb + s * XW, (s * M_MAX + m) * XW, 0, 1, 1, CT, KW, XW, 1);
#endif
            }
            matmul_block(cb_w, cb_one, wb + KT, 0, 0, 1, 1, CT, KW);
            transpose_dest_init<DST_ACCUM_MODE, true>();
            for (uint32_t i = 0; i < CT; i++) {
                transpose_dest<DST_ACCUM_MODE, true>(i);
            }
            MATH((llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE>(cb_w, cb_xg, 1, 1, CT)));
#else
            for (uint32_t s = 0; s < NX; s++) {
                // x slot s holds inner tiles 4s..4s+3 of every row; the weights of inner tile k are CT tiles apart
                matmul_block_k(cb_xg, cb_w, (s * M_MAX + m) * XW, (g % NS) * SLOT_TILES + s * XW * CT, 0, 0, CT, 1, XW, XW, CT);
            }
            reconfig_data_format_srca(cb_w, cb_b0);
            matmul_block(cb_one, cb_b0 + g % NS, 0, 0, 0, 0, CT, 1, 1);
            reconfig_data_format_srca(cb_b0, cb_w);
#endif
            tile_regs_commit();
#ifndef EF_NO_GELU
            pack_sfpu_begin();
#ifdef EF_GELU_BLOCK
            EF_GELU_BLOCK();
#else
            for (uint32_t i = 0; i < CT; i++) {
                gelu_tanh_tile_pack<DST_ACCUM_MODE, FAST>(i);
            }
#endif
            pack_sfpu_end();
#else
            tile_regs_wait();
#endif
            for (uint32_t i = 0; i < CT; i++) {
                pack_tile<true>(i, cb_out, m * NT + g * CT + i);
            }
            tile_regs_release();
        }
        if (g + NS < NG) {
            PACK((done[0] = g + 1));
        }
        rx.pop_front(1);
    }
}
