// Probe: one core's share of the encoder self-attention with everything resident in L1 (sdpa_probe.py).
//
//   out[q, :] = softmax_k(Q[q] . K[k]) @ V          two heads, M query tile rows each, KT key tile rows (1500 keys)
//
// Per (head, query tile row):
//   scores  S = Q row (1 x 2 tiles, in0) @ K^T (2 x KT, in1; the K tiles are transposed by the unpacker), 4 tiles of
//           S per DEST half; on the pack thread exp(S - C) by tt-metal's approximate exp (2 cycles per 32 values; C
//           is folded into its additive constant, so that its output range (0, 2) covers the scores), packed to cb_p.
//   values  [sum p v | sum p] = P row (1 x KT, in0) @ [V | 1] (KT x 3, in1): 3 tiles accumulated in DEST over the KT
//           steps; on the pack thread the two value tiles are divided by the sum (SFPU) and packed to cb_out.
// The scores never leave the core and are never re-read for a maximum: with C fixed, exp needs no row maximum.
//
//   cb_q   Q   [2 heads x M tile rows x 2]            tile (h, m, i)   = (h M + m) 2 + i
//   cb_k   K   [2 heads x 2 x KT], tile (h, i, k) = tile (k, i) of the head's K (keys x dims), not transposed
//   cb_v   V1  [2 heads x KT x 3], tile (h, k, c): c = 0, 1 the head's V, c = 2 ones (zero rows at the padding keys)
//   cb_p   KT tiles (a circular buffer: packed by the pack thread, read by the unpacker)
//   cb_out [M x 4]: tile (m, 2 h + i)
#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/exp.h"
#include "ttnn/operations/matmul/device/kernels/compute/bmm_fused_activation.hpp"

#if defined(TRISC_MATH) || defined(TRISC_PACK)
namespace ckernel::sfpu::sq {
// DEST tiles 0, 1 (slots 0..63): rows of sum p v; tile 2 (slots 64..): the row's sum of p in every column.
// One slot = 4 rows x 8 columns; P = the slot inside the tile's left half (faces 0 and 2).
template <int P>
inline void norm_slot() {
    sfpi::vFloat s = sfpi::dst_reg[64 + P];
    sfpi::vFloat y = sfpi::approx_recip(s);
    sfpi::vFloat two = 2.0f;
    sfpi::vFloat t = s * y - two;
    y = y * -t - 0.0f;
    t = s * y - two;
    y = y * -t - 0.0f;
    sfpi::dst_reg[P] = sfpi::dst_reg[P] * y;
    sfpi::dst_reg[P + 8] = sfpi::dst_reg[P + 8] * y;
    sfpi::dst_reg[32 + P] = sfpi::dst_reg[32 + P] * y;
    sfpi::dst_reg[40 + P] = sfpi::dst_reg[40 + P] * y;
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

template <int DUMMY = 0>
inline void norm2() {
    norm_slot<0>(); norm_slot<1>(); norm_slot<2>(); norm_slot<3>();
    norm_slot<4>(); norm_slot<5>(); norm_slot<6>(); norm_slot<7>();
    norm_slot<16>(); norm_slot<17>(); norm_slot<18>(); norm_slot<19>();
    norm_slot<20>(); norm_slot<21>(); norm_slot<22>(); norm_slot<23>();
}
}  // namespace ckernel::sfpu::sq
#endif

namespace {
constexpr uint32_t cb_q = get_named_compile_time_arg_val("cb_q");
constexpr uint32_t cb_k = get_named_compile_time_arg_val("cb_k");
constexpr uint32_t cb_v = get_named_compile_time_arg_val("cb_v");
constexpr uint32_t cb_p = get_named_compile_time_arg_val("cb_p");
constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
constexpr uint32_t M = get_named_compile_time_arg_val("m");
constexpr uint32_t KT = get_named_compile_time_arg_val("kt");
constexpr uint32_t NH = get_named_compile_time_arg_val("nh");
constexpr uint32_t K1 = get_named_compile_time_arg_val("k1");          // value steps started before the last P tiles
constexpr uint32_t EXP_BC = get_named_compile_time_arg_val("exp_bc");  // bits of the approximate exp's constant
constexpr uint32_t SB = 4;                                             // score tiles per DEST half
constexpr uint32_t NSB = (KT + SB - 1) / SB;
// multiplier passes of the two matmuls (the kernel's own fidelity setting is not used)
constexpr MathFidelity FQ = static_cast<MathFidelity>(get_named_compile_time_arg_val("fid_qk"));
constexpr MathFidelity FV = static_cast<MathFidelity>(get_named_compile_time_arg_val("fid_pv"));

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
    const uint32_t reps = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k, cb_p);
    exp_packthread_tile_init<true, 0x3F800000, InputClamping::None>();
    // exp(x - C): the constant of i = A x + (B - C') moved by -A C
    PACK((TTI_SFPLOADI(0, 0xA, EXP_BC & 0xffff)));
    PACK((TTI_SFPLOADI(0, 0x8, EXP_BC >> 16)));
    PACK((TTI_SFPCONFIG(0, 13, 0)));
    mm_init<FQ>(cb_q, cb_k, 1, SB, 1, 2);

    for (uint32_t rep = 0; rep < reps; rep++) {
        for (uint32_t h = 0; h < NH; h++) {
            for (uint32_t m = 0; m < M; m++) {
                // ---- scores, exp
#ifdef SP_RELU
                // the approximate exp returns NEGATIVE values below its range (score - C < -88): the packer zeroes them
                pack_relu_config(ReluConfig::zero());
#endif
                for (uint32_t sb = 0; sb < NSB; sb++) {
                    const uint32_t c0 = (sb * SB + SB <= KT) ? sb * SB : KT - SB;      // the last one overlaps
                    const uint32_t skip = sb * SB - c0;
                    tile_regs_acquire();
                    mm_k<FQ>(cb_q, cb_k, (h * M + m) * 2, h * 2 * KT + c0, 0, SB, 1, 2, 2, KT);
                    tile_regs_commit();
                    cb_reserve_back(cb_p, SB - skip);
#ifndef SP_NO_EXP
                    pack_sfpu_begin();
#ifdef SP_EXP1
                    for (uint32_t i = 0; i < SB; i++) {
                        exp_packthread_tile<true, false, InputClamping::None, 32>(i, VectorMode::None);
                    }
#else
                    PACK(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, sq::exp_tiles, (SB), 0, VectorMode::None));
#endif
                    pack_sfpu_end();
#else
                    tile_regs_wait();
#endif
#ifdef SP_PACK1
                    for (uint32_t i = skip; i < SB; i++) {
                        pack_tile<true>(i, cb_p, i - skip);
                    }
#else
                    pack_block(skip, cb_p, SB - skip);
#endif
                    tile_regs_release();
                    cb_push_back(cb_p, SB - skip);
                }
                // ---- values, normalised
#ifndef SP_NO_PV
                reconfig_data_format_srcb(cb_q, cb_p);
                mm_init<FV>(cb_p, cb_v, 0, 3, 1, KT);
                cb_wait_front(cb_p, K1);
                tile_regs_acquire();
                mm_k<FV>(cb_p, cb_v, 0, h * KT * 3, 0, 3, 1, KT, K1, 3);
                cb_wait_front(cb_p, KT);
                mm_k<FV>(cb_p, cb_v, K1, (h * KT + K1) * 3, 0, 3, 1, KT, KT - K1, 3);
                tile_regs_commit();
                cb_pop_front(cb_p, KT);
#ifndef SP_NO_NORM
                pack_sfpu_begin();
                PACK(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, sq::norm2, (0), 0, VectorMode::None));
                pack_sfpu_end();
#else
                tile_regs_wait();
#endif
                pack_reconfig_data_format(cb_p, cb_out);
#ifdef SP_RELU
                pack_relu_config(ReluConfig::none());
#endif
                pack_tile<true>(0, cb_out, m * 2 * NH + 2 * h);
                pack_tile<true>(1, cb_out, m * 2 * NH + 2 * h + 1);
                pack_reconfig_data_format(cb_out, cb_p);
                tile_regs_release();
                reconfig_data_format_srcb(cb_p, cb_q);
                mm_init<FQ>(cb_q, cb_k, 1, SB, 1, 2);
#else
                cb_wait_front(cb_p, KT);
                cb_pop_front(cb_p, KT);
#endif
            }
        }
    }
}
