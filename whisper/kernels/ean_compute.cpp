// Encoder "add + layer norm" on one core of the 10 x 10 grid (enc_addnorm.py; data movement: ean_io.cpp):
//   h1 = h + o                          this core's shard: M tile rows x 4 tiles (bfloat16)
//   x  = h1 * rsqrt(mean(h1^2) + eps)   per frame (tile row = 32 frames), the mean over all 1280 values of the frame,
//                                       i.e. over the 10 cores of this core row
// The frame's mean is not subtracted and gamma / beta are not applied here: the residual stream is kept free of its
// mean over the model dimension (enc_variants knob dc), and gamma, beta and a centering are folded into the weights
// of the matmul that reads x.
//
//   1  h1 = h + o, packed (EAN_NO_ADD: h is used as it is)
//   2  per tile row m: G = sum_k X_k @ X_k^T (32-bit DEST; the diagonal holds the frames' sums of squares over this
//      core's 128 columns), then G * identity (the DEST tile is one operand), packed as float32
//   3  selector_m @ (G_m * I): row m of ONE DEST tile = the diagonal of tile row m; packed into cb_own. ean_io.cpp
//      sends its first 1360 bytes (rows 0..4 of faces 0 and 1, plus a tag) to slot cx of all 10 cores of the row
//   4  T = sum of the 10 slots (5 element-wise adds accumulating in DEST), r = rsqrt(T / 1280 + eps) on the SFPU,
//      packed as float32: row m of T = r of the 32 frames of tile row m
//   5  identity @ view_m(T)^T: column 0 of DEST tile m = row m of T (view_m = the same memory starting m face rows
//      later, so that row m is row 0); packed as float32
//   6  x = h1 * r, column 0 of the tile of step 5 broadcast over the row
// Every "packed" result is read back by the unpacker: sync() lets the pack thread finish first.
#include <cstdint>

#define BCAST_LLKOP EltwiseBinaryType::ELWMUL
#define BCAST_DIM BroadcastType::COL

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/dataflow/dataflow_buffer.h"

#ifndef EAN_GFID
#define EAN_GFID HiFi4                 // fidelity of the products of step 2 (HiFi4: exact for bfloat16 operands)
#endif

namespace {
constexpr uint32_t cb_h = get_named_compile_time_arg_val("cb_h");          // stream in (bfloat16 shard)
constexpr uint32_t cb_o = get_named_compile_time_arg_val("cb_o");          // update (bfloat16 shard)
constexpr uint32_t cb_h1 = get_named_compile_time_arg_val("cb_h1");        // out: h + o (EAN_NO_ADD: = cb_h)
constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");          // out: normalized
constexpr uint32_t cb_i = get_named_compile_time_arg_val("cb_i");          // identity tile (bfloat16)
constexpr uint32_t cb_sel = get_named_compile_time_arg_val("cb_sel");      // M_MAX tiles, tile m: ones in row m
constexpr uint32_t cb_gm = get_named_compile_time_arg_val("cb_gm");        // M_MAX float32 tiles: G * I
constexpr uint32_t cb_own = get_named_compile_time_arg_val("cb_own");      // float32 tile: this core's partial sums
constexpr uint32_t cb_sl = get_named_compile_time_arg_val("cb_sl");        // the row's 10 slots as float32 tiles
constexpr uint32_t cb_t = get_named_compile_time_arg_val("cb_t");          // float32 tile: r, row m = tile row m
constexpr uint32_t cb_tv = get_named_compile_time_arg_val("cb_tv");        // the same memory, tile m = from face row m on
constexpr uint32_t cb_rc = get_named_compile_time_arg_val("cb_rc");        // M_MAX float32 tiles: r in column 0
constexpr uint32_t cb_hs = get_named_compile_time_arg_val("cb_hs");        // pack -> unpack handshake
constexpr uint32_t cb_rx = get_named_compile_time_arg_val("cb_rx");        // token: all 10 slots are here
constexpr uint32_t cb_tx = get_named_compile_time_arg_val("cb_tx");        // token: cb_own is written / the kernel is done
constexpr uint32_t XW = get_named_compile_time_arg_val("xw");              // tiles per tile row of a shard (4)
constexpr uint32_t NX = get_named_compile_time_arg_val("nx");              // cores per row (10)
constexpr uint32_t inv_n_bits = get_named_compile_time_arg_val("inv_n");   // 1 / 1280 as float32 bits
constexpr uint32_t eps_bits = get_named_compile_time_arg_val("eps");
constexpr uint32_t DB = 4;                                                 // DEST tiles per section (32-bit)
constexpr int SFPU_IT = 4;                                                 // SFPU iterations per face: 4 rows x 8 even / odd columns each, rows 0..7

template <MathFidelity F>
inline void mm_init(uint32_t in0, uint32_t in1, uint32_t transpose) {
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, transpose, 1, 1, 1)));
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, transpose, 1, 1)));
}

template <MathFidelity F>
inline void mm_step(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t idst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1, 1, 1, 1)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(idst, 1, 1)));
}

// what the pack thread has written so far is in L1 before the unpacker goes on
inline void sync() {
    DataflowBuffer hs(cb_hs);
    hs.reserve_back(1);
    hs.push_back(1);
    hs.wait_front(1);
    hs.pop_front(1);
}

#ifdef EAN_DEBUG
volatile uint32_t* dbg;
#define EAN_TS(thread, i) thread((dbg[i] = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L)[0]))
#else
#define EAN_TS(thread, i)
#endif
}  // namespace

void kernel_main() {
    const uint32_t m_rows = get_arg_val<uint32_t>(0);           // tile rows that exist on this core
#ifdef EAN_DEBUG
    dbg = reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(1));
#endif
    DataflowBuffer rx(cb_rx);
    DataflowBuffer tx(cb_tx);
    EAN_TS(MATH, 0);

    // ---- 1: h1 = h + o
#ifndef EAN_NO_ADD
    compute_kernel_hw_startup(cb_h, cb_o, cb_h1);
    add_init(cb_h, cb_o);
    for (uint32_t m = 0; m < m_rows; m++) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < XW; k++) {
            add_tiles(cb_h, cb_o, m * XW + k, m * XW + k, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < XW; k++) {
            pack_tile<true>(k, cb_h1, m * XW + k);
        }
        tile_regs_release();
    }
    sync();
#else
    compute_kernel_hw_startup(cb_h, cb_h, cb_x);
#endif
    EAN_TS(UNPACK, 1);

    // ---- 2: the diagonal of X X^T per tile row, everything else zeroed
    pack_reconfig_data_format(cb_x, cb_gm);
    for (uint32_t m0 = 0; m0 < m_rows; m0 += DB) {
        const uint32_t n = m_rows - m0 < DB ? m_rows - m0 : DB;
        mm_init<MathFidelity::EAN_GFID>(cb_h1, cb_h1, 1);
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; j++) {
            for (uint32_t k = 0; k < XW; k++) {
                mm_step<MathFidelity::EAN_GFID>(cb_h1, cb_h1, (m0 + j) * XW + k, (m0 + j) * XW + k, j);
            }
        }
        // DEST -> SrcB (the operand the multiplier reads 7 bits per pass of), identity -> SrcA
        mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_i);
        for (uint32_t j = 0; j < n; j++) {
            mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_i, 0, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; j++) {
            pack_tile<true>(j, cb_gm, m0 + j);
        }
        tile_regs_release();
    }
    sync();
    EAN_TS(UNPACK, 2);

    // ---- 3: row m of one tile = the diagonal of tile row m
    reconfig_data_format_srca(cb_h1, cb_gm);
    mm_init<MathFidelity::HiFi4>(cb_sel, cb_gm, 0);
    tile_regs_acquire();
    for (uint32_t m = 0; m < m_rows; m++) {
        mm_step<MathFidelity::HiFi4>(cb_sel, cb_gm, m, m, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(0, cb_own, 0);
    tile_regs_release();
    tx.reserve_back(1);                                         // ean_io.cpp: send it
    tx.push_back(1);
    EAN_TS(PACK, 3);

    // ---- 4: sum over the row's cores, r = rsqrt(mean + eps)
    rx.wait_front(1);
    EAN_TS(UNPACK, 4);
    reconfig_data_format_srcb(cb_sel, cb_sl);
    add_init(cb_sl, cb_sl, true);
    tile_regs_acquire();
    for (uint32_t p = 0; p < NX / 2; p++) {
        add_tiles(cb_sl, cb_sl, 2 * p, 2 * p + 1, 0);
    }
    binop_with_scalar_tile_init();
    mul_unary_tile<DST_ACCUM_MODE, SFPU_IT>(0, inv_n_bits, VectorMode::R);
    add_unary_tile<DST_ACCUM_MODE, SFPU_IT>(0, eps_bits, VectorMode::R);
    rsqrt_tile_init();
    rsqrt_tile<RsqrtMode::Default, DST_ACCUM_MODE, SFPU_IT>(0, VectorMode::R);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(0, cb_t, 0);
    tile_regs_release();
    rx.pop_front(1);
    sync();
    EAN_TS(UNPACK, 5);

    // ---- 5: r of tile row m as column 0 of tile m
    reconfig_data_format_srcb(cb_sl, cb_i);
    for (uint32_t m0 = 0; m0 < m_rows; m0 += DB) {
        const uint32_t n = m_rows - m0 < DB ? m_rows - m0 : DB;
        if (m0 == 0) {
            mm_init<MathFidelity::HiFi4>(cb_i, cb_tv, 1);
        }
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; j++) {
            mm_step<MathFidelity::HiFi4>(cb_i, cb_tv, 0, m0 + j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; j++) {
            pack_tile<true>(j, cb_rc, m0 + j);
        }
        tile_regs_release();
    }
    sync();
    EAN_TS(UNPACK, 6);

    // ---- 6: x = h1 * r
    reconfig_data_format(cb_h1, cb_rc);
    pack_reconfig_data_format(cb_gm, cb_x);
    mul_bcast_cols_init(cb_h1, cb_rc);
    for (uint32_t m = 0; m < m_rows; m++) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < XW; k++) {
            mul_tiles_bcast_cols(cb_h1, cb_rc, m * XW + k, m, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < XW; k++) {
            pack_tile<true>(k, cb_x, m * XW + k);
        }
        tile_regs_release();
    }
    EAN_TS(PACK, 7);
    tx.reserve_back(1);                                         // ean_io.cpp: this core is done
    tx.push_back(1);
}
