// Encoder self-attention AND the projection behind it (out_proj) in one launch, one core of the 10 x 10 grid
// (enc_sdpa.SdpaO; data movement: eso_io.cpp, weights: efc1_w.cpp). The attention is esd_compute.cpp's (see there:
// scores, exp(S - C), [sum p v | sum p] = P @ [V | 1] in one pass, normalised on the SFPU), with the query tile rows
// in the outer loop. What changes:
//   * the two heads' result of query tile row m (4 tiles, bfloat16) is packed into this core's slot of a row buffer
//     (cb_ag: NX slots of M_MAX x 4 tiles, as the x slots of the Q/K/V program); eso_io.cpp multicasts the 4 tiles
//     to the same place on the other cores of the row, so every core has the complete row m of the attention's
//     output [1 x 40 tiles] a little after the row's cores have computed it;
//   * out_proj of row m - 1 (10 x 4 inner steps of 4 output tiles, one pass, weights rounded to 5 bits from the
//     column's chain, the bias as three more terms) runs between the scores and the values of (head 1, row m):
//     there the FPU waits for the pack thread (exp + pack of the scores) anyway, so the projection costs the launch
//     little; the last row's follows the loop. Its 4 tiles are packed as bfloat16 into the output shard.
// The attention's output never becomes a tensor, and no second program has to be started, wait for its operands
// and for its weights.
//
//   cb_q, cb_k, cb_v, cb_p   as esd_compute.cpp
//   cb_ag  row buffer: tile (slot s, m, j) = (s M_MAX + m) 4 + j; this core packs slot cx
//   cb_w   out_proj weights of this core's 4 output columns: inner tile k at 4k .. 4k + 3;  cb_b0: the bias tiles
//   cb_one a tile with ones in columns 0 .. 2 (the bias terms' sum)
//   cb_rx  eso_io.cpp -> here: "row m is complete here and the weights are in";  cb_tok: here -> eso_io.cpp: "row m is packed"
//   cb_out the output shard [M_MAX x 4 tiles]: out_proj's result
#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/operations/matmul/device/kernels/compute/bmm_fused_activation.hpp"

#if defined(TRISC_MATH) || defined(TRISC_PACK)
namespace ckernel::sfpu::sq {
// DEST tiles V, V + 1: rows of sum p v; tile S: the row's sum of p in every column (head 0: V = 0, S = 2; head 1:
// S = 0, V = 1). One slot = 4 rows x 8 columns; P = the slot inside the tile's left half (faces 0 and 2).
template <int P, int S, int V>
inline void norm_slot() {
    sfpi::vFloat s = sfpi::dst_reg[32 * S + P];
    sfpi::vFloat y = sfpi::approx_recip(s);
    sfpi::vFloat two = 2.0f;
    sfpi::vFloat t = s * y - two;
    y = y * -t - 0.0f;
    t = s * y - two;
    y = y * -t - 0.0f;
    sfpi::dst_reg[32 * V + P] = sfpi::dst_reg[32 * V + P] * y;
    sfpi::dst_reg[32 * V + P + 8] = sfpi::dst_reg[32 * V + P + 8] * y;
    sfpi::dst_reg[32 * V + 32 + P] = sfpi::dst_reg[32 * V + 32 + P] * y;
    sfpi::dst_reg[32 * V + 40 + P] = sfpi::dst_reg[32 * V + 40 + P] * y;
}

// tt-metal's approximate exp on NT consecutive DEST tiles in one SFPU call (its load macro leaves the DEST pointer
// at the next tile)
template <int NT>
inline void exp_tiles() {
#pragma GCC unroll 8
    for (int t = 0; t < NT; t++) {
        calculate_exponential<true, DST_ACCUM_MODE, false, 32, false>(p_sfpu::kCONST_1_FP16B);
    }
}

template <int S, int V>
inline void norm2() {
    norm_slot<0, S, V>(); norm_slot<1, S, V>(); norm_slot<2, S, V>(); norm_slot<3, S, V>();
    norm_slot<4, S, V>(); norm_slot<5, S, V>(); norm_slot<6, S, V>(); norm_slot<7, S, V>();
    norm_slot<16, S, V>(); norm_slot<17, S, V>(); norm_slot<18, S, V>(); norm_slot<19, S, V>();
    norm_slot<20, S, V>(); norm_slot<21, S, V>(); norm_slot<22, S, V>(); norm_slot<23, S, V>();
}
}  // namespace ckernel::sfpu::sq
#endif

namespace {
constexpr uint32_t cb_q = get_named_compile_time_arg_val("cb_q");
constexpr uint32_t cb_k = get_named_compile_time_arg_val("cb_k");
constexpr uint32_t cb_v = get_named_compile_time_arg_val("cb_v");
constexpr uint32_t cb_p = get_named_compile_time_arg_val("cb_p");
constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
constexpr uint32_t cb_ag = get_named_compile_time_arg_val("cb_ag");
constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
constexpr uint32_t cb_b0 = get_named_compile_time_arg_val("cb_b0");
constexpr uint32_t cb_one = get_named_compile_time_arg_val("cb_one");
constexpr uint32_t cb_rx = get_named_compile_time_arg_val("cb_rx");
constexpr uint32_t cb_tok = get_named_compile_time_arg_val("cb_tok");
constexpr uint32_t NX = get_named_compile_time_arg_val("nx");              // slots of the row buffer (10)
constexpr uint32_t XW = get_named_compile_time_arg_val("xw");              // inner tiles per slot (4)
constexpr uint32_t CT = get_named_compile_time_arg_val("ct");              // output tile columns of this core (4)
constexpr uint32_t M_MAX = get_named_compile_time_arg_val("m_max");
constexpr uint32_t KT = get_named_compile_time_arg_val("kt");
constexpr uint32_t NH = 2;
constexpr uint32_t K1 = get_named_compile_time_arg_val("k1");          // value steps started before the last P tiles
constexpr uint32_t EXP_BC = get_named_compile_time_arg_val("exp_bc");  // bits of the approximate exp's constant
constexpr uint32_t SB = 4;                                             // score tiles per DEST half
constexpr uint32_t NSB = (KT + SB - 1) / SB;
// multiplier passes of the two matmuls (the kernel's own fidelity setting is not used)
constexpr MathFidelity FQ = static_cast<MathFidelity>(get_named_compile_time_arg_val("fid_qk"));
constexpr MathFidelity FV = static_cast<MathFidelity>(get_named_compile_time_arg_val("fid_pv"));
constexpr MathFidelity FO = MathFidelity::LoFi;                           // out_proj: one pass

template <MathFidelity FID>
ALWI void mm_init(uint32_t in0, uint32_t in1, uint32_t transpose, uint32_t ct, uint32_t rt, uint32_t kt) {
    state_configure(in1, in0, __builtin_LINE());
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, transpose, ct, rt, kt)));
    MATH((llk_math_matmul_init<FID, MM_THROTTLE>(in0, in1, transpose, ct, rt)));
}

// k_steps inner steps into the same DEST block: step k = in0 tile i0 + k times the ct in1 tiles at i1 + k * stride
template <MathFidelity FID>
ALWI void mm_k(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t idst, uint32_t ct, uint32_t rt, uint32_t kt,
               uint32_t k_steps, uint32_t stride) {
    UNPACK(({
        for (uint32_t k = 0; k < k_steps; k++) {
            llk_unpack_AB_matmul(in0, in1, i0 + k, i1 + k * stride, ct, rt, kt);
        }
    }));
    MATH((llk_math_matmul<FID, MM_THROTTLE>(idst, ct, rt, k_steps)));
}
}  // namespace

void kernel_main() {
    const uint32_t m_rows = get_arg_val<uint32_t>(0);           // query tile rows that exist on this core
    const uint32_t cx = get_arg_val<uint32_t>(1);               // this core's slot of the row buffer

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k, cb_p);
    exp_packthread_tile_init<true, 0x3F800000, InputClamping::None>();
    // exp(x - C): the constant of i = A x + (B - C') moved by -A C
    PACK((TTI_SFPLOADI(0, 0xA, EXP_BC & 0xffff)));
    PACK((TTI_SFPLOADI(0, 0x8, EXP_BC >> 16)));
    PACK((TTI_SFPCONFIG(0, 13, 0)));
    mm_init<FQ>(cb_q, cb_k, 1, SB, 1, 2);
    DataflowBuffer rx(cb_rx);
    DataflowBuffer tok(cb_tok);

    // out_proj of query tile row mm; called with the unpacker set up for the scores (in0 cb_q, in1 cb_k), leaves it
    // with a bfloat16 in0
    auto out_proj = [&](uint32_t mm) __attribute__((always_inline)) {
        rx.wait_front(1);                                       // the row's 40 tiles and the weights are here
        reconfig_data_format_srcb(cb_q, cb_ag);
        mm_init<FO>(cb_ag, cb_w, 0, CT, 1, XW);
        tile_regs_acquire();
        for (uint32_t s = 0; s < NX; s++) {
            // slot s holds the inner tiles 4s .. 4s + 3 of every row; the weights of inner tile k are CT tiles apart
            mm_k<FO>(cb_ag, cb_w, (s * M_MAX + mm) * XW, s * XW * CT, 0, CT, 1, XW, XW, CT);
        }
        reconfig_data_format_srca(cb_w, cb_b0);
        mm_k<FO>(cb_one, cb_b0, 0, 0, 0, CT, 1, 1, 1, 0);
        reconfig_data_format_srca(cb_b0, cb_w);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_p, cb_out);
        pack_relu_config(ReluConfig::none());
        for (uint32_t i = 0; i < CT; i++) {
            pack_tile<true>(i, cb_out, mm * CT + i);
        }
        pack_reconfig_data_format(cb_out, cb_p);
        tile_regs_release();
        rx.pop_front(1);
    };

    for (uint32_t m = 0; m < m_rows; m++) {
        for (uint32_t h = 0; h < NH; h++) {
            // ---- scores, exp
            pack_relu_config(ReluConfig::zero());
            for (uint32_t sb = 0; sb < NSB; sb++) {
                const uint32_t c0 = (sb * SB + SB <= KT) ? sb * SB : KT - SB;      // the last one overlaps
                const uint32_t skip = sb * SB - c0;
                tile_regs_acquire();
                mm_k<FQ>(cb_q, cb_k, (h * M_MAX + m) * 2, h * 2 * KT + c0, 0, SB, 1, 2, 2, KT);
                tile_regs_commit();
                cb_reserve_back(cb_p, SB - skip);
                pack_sfpu_begin();
                PACK(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, sq::exp_tiles, (SB), 0, VectorMode::None));
                pack_sfpu_end();
                pack_block(skip, cb_p, SB - skip);
                tile_regs_release();
                cb_push_back(cb_p, SB - skip);
            }
            // ---- the projection of the row before (its 40 tiles arrived while head 0 of this row was computed)
            if (h == NH - 1 && m >= 1) {
                out_proj(m - 1);
            } else {
                reconfig_data_format_srcb(cb_q, cb_p);
            }
            // ---- values, normalised
            mm_init<FV>(cb_p, cb_v, 0, 3, 1, KT);
            cb_wait_front(cb_p, K1);
            tile_regs_acquire();
            mm_k<FV>(cb_p, cb_v, 0, 2 * h, 0, 3, 1, KT, K1, 5);
            cb_wait_front(cb_p, KT);
            mm_k<FV>(cb_p, cb_v, K1, K1 * 5 + 2 * h, 0, 3, 1, KT, KT - K1, 5);
            tile_regs_commit();
            cb_pop_front(cb_p, KT);
            pack_sfpu_begin();
            if (h == 0) {
                PACK(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, sq::norm2, (2, 0), 0, VectorMode::None));
            } else {
                PACK(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, sq::norm2, (0, 1), 0, VectorMode::None));
            }
            pack_sfpu_end();
            pack_reconfig_data_format(cb_p, cb_ag);
            pack_relu_config(ReluConfig::none());
            pack_tile<true>(h, cb_ag, (cx * M_MAX + m) * XW + 2 * h);
            pack_tile<true>(h + 1, cb_ag, (cx * M_MAX + m) * XW + 2 * h + 1);
            pack_reconfig_data_format(cb_ag, cb_p);
            tile_regs_release();
            reconfig_data_format_srcb(cb_p, cb_q);
            mm_init<FQ>(cb_q, cb_k, 1, SB, 1, 2);
        }
        tok.reserve_back(1);                                    // eso_io.cpp: row m of this core is in L1
        tok.push_back(1);
    }
    out_proj(m_rows - 1);
}
