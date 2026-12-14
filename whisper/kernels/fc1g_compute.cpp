// SPDX-License-Identifier: Apache-2.0
// tanh_lean_init / gelu_tanh_lean in this file are adapted from tt-metal (https://github.com/tenstorrent/tt-metal, commit 81a4413):
// tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_gelu.h (calculate_gelu_tanh_fast),
// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc., licensed under the Apache License 2.0. Modified.
//
// GELU routine probe (copy of fc1p_compute.cpp, cut down): the encoder's fc1 on one core with everything resident.
// out[M x N tiles] = act(in0[M x KT] @ in1[KT x N]); the last inner step is the bias (in0 tile KT-1: ones in column 0,
// in1 tile row KT-1: the bias in row 0). A sub-block of RT x CT output tiles is accumulated in DEST over all KT steps,
// then committed; FP_GELU selects the activation:
//   0  none
//   1  pack thread, after the commit (the math thread goes on with the next sub-block in the other half of DEST);
//      FG_FN selects the SFPU routine:
//        1  tt-metal calculate_gelu_tanh_fast          2  tt-metal calculate_gelu_appx (6-segment LUT)
//        3  fg::gelu_r6     relu(x) + a*h5(a), a = min(|x|, 3.5)   (degree-6 bump polynomial, c0 = 0)
//        4  fg::gelu_r7     relu(x) + a*h6(a), a = min(|x|, 3.75)  (degree 7)
//        5  fg::gelu_tanh_lean  calculate_gelu_tanh_fast with one Newton step and a degree-3 2^f polynomial
//        6  fg::copy        load + store only (loop / issue overhead floor)
//        7  nothing between pack_sfpu_begin / pack_sfpu_end
//        8  fg::copy_mt     copy, all RT*CT tiles of the sub-block in ONE SFPU call (one calculation_start / STALLWAIT)
//        9  fg::copy2       load + store twice per row, one call per tile (DEST accesses x2, calls x1)
//       10  fg::gelu_r6_mt  gelu_r6, all tiles of the sub-block in one call (4 independent rows per step)
//       11  fg::gelu_r7_mt  gelu_r7, likewise
//       12  fg::gelu_r6i_mt R6 (d6 bf16, refitted) hand-scheduled in raw TTI: two rows interleaved, all tiles in one call
//       13  fg::gelu_r7i_mt R7 (T 3.75, d7 d6 bf16, refitted) likewise; x is reloaded from DEST for the relu
//       14  fg::gelu_p8_mt  (gelu_p8.h) relu(x) - a q(a)^8, q of degree 5, a = min(|x|, 5): max error 1.6e-6
//   FG_REP (timing only): the routine is applied FG_REP times per tile, to expose its own SFPU time.
#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/eltwise_unary/gelu.h"
#include "ttnn/operations/matmul/device/kernels/compute/bmm_fused_activation.hpp"

#ifndef FG_FN
#define FG_FN 1
#endif

#if defined(TRISC_MATH) || defined(TRISC_PACK)
namespace ckernel::sfpu::fg {
using sfpi::vFloat;

// ---------------------------------------------------------------------------------------------------------------
// R family: GELU(x) = relu(x) - r(|x|), r(a) = a * (1 - Phi(a)) a bump (max 0.17 near a = 0.75, < 2e-3 beyond 3.25).
// r is replaced by a polynomial in the clamped a = min(|x|, T) without constant term, fitted minimax on [-8, 8] with
// zero mean error over N(0, 1) (gelu_ref.py). With d_k = -c_k:  GELU ~ relu(x) + a * (d1 + a * (d2 + ...)).
// Per row: load, abs, (load T), min-swap, relu-swap, n MADs, store.
// ---------------------------------------------------------------------------------------------------------------
constexpr float R6_T = 3.5f;
constexpr float R6_D1 = -5.099051242e-01f, R6_D2 = 4.452927752e-01f, R6_D3 = -5.906518182e-02f;
constexpr float R6_D4 = -5.324326357e-02f, R6_D5 = 2.039270985e-02f, R6_D6 = -2.099450631e-03f;

inline void r6_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstFloatPrgm0 = R6_D1;
    sfpi::vConstFloatPrgm1 = R6_D2;
    sfpi::vConstFloatPrgm2 = R6_D3;
}

template <int ITERATIONS = 8>
inline void gelu_r6() {
    vFloat d4 = R6_D4, d5 = R6_D5, d6 = R6_D6;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        vFloat x = sfpi::dst_reg[0];
        vFloat a = sfpi::min(sfpi::abs(x), vFloat(R6_T));
        vFloat h = d6 * a + d5;
        h = h * a + d4;
        h = h * a + sfpi::vConstFloatPrgm2;
        h = h * a + sfpi::vConstFloatPrgm1;
        h = h * a + sfpi::vConstFloatPrgm0;
        sfpi::dst_reg[0] = h * a + sfpi::max(x, 0.0f);
        sfpi::dst_reg++;
    }
}

constexpr float R7_T = 3.75f;
constexpr float R7_D1 = -4.960248595e-01f, R7_D2 = 3.687594770e-01f, R7_D3 = 7.956969197e-02f;
constexpr float R7_D4 = -1.683805484e-01f, R7_D5 = 6.874766268e-02f, R7_D6 = -1.209940264e-02f;
constexpr float R7_D7 = 8.094994001e-04f;

inline void r7_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstFloatPrgm0 = R7_D1;
    sfpi::vConstFloatPrgm1 = R7_D2;
    sfpi::vConstFloatPrgm2 = R7_D3;
}

template <int ITERATIONS = 8>
inline void gelu_r7() {
    vFloat d4 = R7_D4, d5 = R7_D5, d6 = R7_D6, d7 = R7_D7;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        vFloat x = sfpi::dst_reg[0];
        vFloat a = sfpi::min(sfpi::abs(x), vFloat(R7_T));
        vFloat h = d7 * a + d6;
        h = h * a + d5;
        h = h * a + d4;
        h = h * a + sfpi::vConstFloatPrgm2;
        h = h * a + sfpi::vConstFloatPrgm1;
        h = h * a + sfpi::vConstFloatPrgm0;
        sfpi::dst_reg[0] = h * a + sfpi::max(x, 0.0f);
        sfpi::dst_reg++;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// tt-metal's calculate_gelu_tanh_fast made leaner: 2^f with a degree-3 polynomial (max rel. error 1.6e-4, c2 and c3
// bf16-exact, c1 in Prgm2, p < 2 for every mantissa) and a single Newton step on the reciprocal.
// ---------------------------------------------------------------------------------------------------------------
constexpr float LEAN_EXP2_C1 = 8.2829387793e-08f;
constexpr float LEAN_EXP2_C2 = 3.2335245592e-15f;
constexpr float LEAN_EXP2_C3 = 1.3152171740e-22f;

inline void tanh_lean_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstFloatPrgm0 = GELU_TANH_FAST_A;
    sfpi::vConstFloatPrgm1 = GELU_TANH_FAST_B;
    sfpi::vConstFloatPrgm2 = LEAN_EXP2_C1;
}

template <int ITERATIONS = 8>
inline void gelu_tanh_lean() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        vFloat x = sfpi::dst_reg[0];
        vFloat x2 = x * x;
        vFloat t = x2 * sfpi::vConstFloatPrgm1 + sfpi::vConstFloatPrgm0;
        vFloat xlog2 = x * t + 127.0f;
        xlog2 = sfpi::clamp(xlog2, 0.0f, 254.0f);
        vFloat z = sfpi::as<vFloat>(_float_to_int32_for_exp_21f_(xlog2));
        sfpi::vInt exponential_part = sfpi::exexp(z, sfpi::ExponentMode::Biased);
        sfpi::vMag fractional_part = sfpi::exman(z);
        vFloat frac = sfpi::convert<vFloat>(fractional_part, sfpi::RoundMode::Nearest);
        frac = PolynomialEvaluator::eval(frac, 1.0f, sfpi::vConstFloatPrgm2, LEAN_EXP2_C2, LEAN_EXP2_C3);
        vFloat e = sfpi::setexp(frac, exponential_part);
        vFloat den = e + 1.0f;
        vFloat r = sfpi::approx_recip(den);
        r = r * (2.0f - den * r);
        sfpi::dst_reg[0] = x * r;
        sfpi::dst_reg++;
    }
}

inline void copy_init() { math::reset_counters(p_setrwc::SET_ABD_F); }

template <int ITERATIONS = 8>
inline void copy() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        vFloat x = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = x;
        sfpi::dst_reg++;
    }
}

template <int ITERATIONS = 8>
inline void copy2() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        vFloat x = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = x;
        vFloat y = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = y;
        sfpi::dst_reg++;
    }
}

// Multi-tile forms: called once per sub-block (idst 0); each face step handles the same face of NT consecutive DEST
// tiles (sfpi dst_reg index unit = one 32-lane row group, 32 per tile).
template <int ITERATIONS = 8, int NT = 4>
inline void copy_mt() {
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
#pragma GCC unroll 4
        for (int k = 0; k < NT; k++) {
            vFloat x = sfpi::dst_reg[32 * k];
            sfpi::dst_reg[32 * k] = x;
        }
        sfpi::dst_reg++;
    }
}

template <int ITERATIONS = 8, int NT = 4>
inline void gelu_r6_mt() {
    vFloat d4 = R6_D4, d5 = R6_D5, d6 = R6_D6;
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
#pragma GCC unroll 4
        for (int k = 0; k < NT; k++) {
            vFloat x = sfpi::dst_reg[32 * k];
            vFloat a = sfpi::min(sfpi::abs(x), vFloat(R6_T));
            vFloat h = d6 * a + d5;
            h = h * a + d4;
            h = h * a + sfpi::vConstFloatPrgm2;
            h = h * a + sfpi::vConstFloatPrgm1;
            h = h * a + sfpi::vConstFloatPrgm0;
            sfpi::dst_reg[32 * k] = h * a + sfpi::max(x, 0.0f);
        }
        sfpi::dst_reg++;
    }
}

template <int ITERATIONS = 8, int NT = 4>
inline void gelu_r7_mt() {
    vFloat d4 = R7_D4, d5 = R7_D5, d6 = R7_D6, d7 = R7_D7;
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
#pragma GCC unroll 4
        for (int k = 0; k < NT; k++) {
            vFloat x = sfpi::dst_reg[32 * k];
            vFloat a = sfpi::min(sfpi::abs(x), vFloat(R7_T));
            vFloat h = d7 * a + d6;
            h = h * a + d5;
            h = h * a + d4;
            h = h * a + sfpi::vConstFloatPrgm2;
            h = h * a + sfpi::vConstFloatPrgm1;
            h = h * a + sfpi::vConstFloatPrgm0;
            sfpi::dst_reg[32 * k] = h * a + sfpi::max(x, 0.0f);
        }
        sfpi::dst_reg++;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// R6 hand-scheduled (raw TTI): two independent rows interleaved so that no MAD waits on its predecessor.
// Registers: row A x/relu L0, a L1, h L2; row B L3, L4, L5; d5 L6, d4 L7 (loaded per call), d3 d2 d1 in Prgm2/1/0
// (L14/L13/L12, set by r6i_init); T and d6 (bf16-exact) are loaded into h with one SFPLOADI each per row.
// SFPSWAP mod 1 (VEC_MIN_MAX): lreg_dest <- min, lreg_c <- max; with lreg_dest = L9 (LCONST_0) the min is dropped,
// which gives relu in lreg_c. 13 SFPU instructions per row.
// ---------------------------------------------------------------------------------------------------------------
constexpr float R6I_D1 = -5.097823206e-01f, R6I_D2 = 4.448504502e-01f, R6I_D3 = -5.853880010e-02f;
constexpr float R6I_D4 = -5.352208933e-02f, R6I_D5 = 2.046081443e-02f;
constexpr uint32_t R6I_D6_BF16 = 0xbb0a;        // -2.105712891e-03
constexpr uint32_t R6I_T_BF16 = 0x4060;         // 3.5

constexpr uint32_t f32bits(float f) { return __builtin_bit_cast(uint32_t, f); }

inline void r6i_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstFloatPrgm0 = R6I_D1;
    sfpi::vConstFloatPrgm1 = R6I_D2;
    sfpi::vConstFloatPrgm2 = R6I_D3;
}

template <uint32_t OA, uint32_t OB>
inline void r6i_pair() {
    TTI_SFPLOAD(p_sfpu::LREG0, 0, ADDR_MOD_7, OA);
    TTI_SFPLOAD(p_sfpu::LREG3, 0, ADDR_MOD_7, OB);
    TTI_SFPABS(0, p_sfpu::LREG0, p_sfpu::LREG1, 1);
    TTI_SFPABS(0, p_sfpu::LREG3, p_sfpu::LREG4, 1);
    TTI_SFPLOADI(p_sfpu::LREG2, 0, R6I_T_BF16);
    TTI_SFPLOADI(p_sfpu::LREG5, 0, R6I_T_BF16);
    TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG1, 1);      // a = min(|x|, T)
    TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG4, 1);
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LCONST_0, 1);   // x = relu(x)
    TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LCONST_0, 1);
    TTI_SFPLOADI(p_sfpu::LREG2, 0, R6I_D6_BF16);
    TTI_SFPLOADI(p_sfpu::LREG5, 0, R6I_D6_BF16);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LREG2, 0);   // h = d6 a + d5
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG4, p_sfpu::LREG6, p_sfpu::LREG5, 0);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LREG2, 0);   // h = h a + d4
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG4, p_sfpu::LREG7, p_sfpu::LREG5, 0);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG14, p_sfpu::LREG2, 0);  // h = h a + d3
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG4, p_sfpu::LREG14, p_sfpu::LREG5, 0);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG13, p_sfpu::LREG2, 0);  // h = h a + d2
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG4, p_sfpu::LREG13, p_sfpu::LREG5, 0);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG12, p_sfpu::LREG2, 0);  // h = h a + d1
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG4, p_sfpu::LREG12, p_sfpu::LREG5, 0);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG0, p_sfpu::LREG2, 0);   // y = h a + relu(x)
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG4, p_sfpu::LREG3, p_sfpu::LREG5, 0);
    TTI_SFPSTORE(p_sfpu::LREG2, 0, ADDR_MOD_7, OA);
    TTI_SFPSTORE(p_sfpu::LREG5, 0, ADDR_MOD_7, OB);
}

// NT = 4 tiles (DEST tile stride 64 address units); one call per sub-block.
template <int ITERATIONS = 8, int NT = 4>
inline void gelu_r6i_mt() {
    static_assert(NT == 4, "written for 4-tile sub-blocks");
    TTI_SFPLOADI(p_sfpu::LREG6, 10, f32bits(R6I_D5) & 0xffff);
    TTI_SFPLOADI(p_sfpu::LREG6, 8, f32bits(R6I_D5) >> 16);
    TTI_SFPLOADI(p_sfpu::LREG7, 10, f32bits(R6I_D4) & 0xffff);
    TTI_SFPLOADI(p_sfpu::LREG7, 8, f32bits(R6I_D4) >> 16);
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        r6i_pair<0, 64>();
        r6i_pair<128, 192>();
        TTI_INCRWC(0, 2, 0, 0);
    }
}

// R7 hand-scheduled: as R6i, but the eighth constant does not fit, so the x register holds d6 during the chain and x
// is loaded from DEST a second time for the relu. 16 SFPU instructions per row.
constexpr float R7I_D1 = -4.963073372e-01f, R7I_D2 = 3.697790869e-01f, R7I_D3 = 7.843405715e-02f;
constexpr float R7I_D4 = -1.678369741e-01f, R7I_D5 = 6.862242212e-02f;
constexpr uint32_t R7I_D6_BF16 = 0xbc46;        // -1.208496094e-02
constexpr uint32_t R7I_D7_BF16 = 0x3a54;        //  8.087158203e-04
constexpr uint32_t R7I_T_BF16 = 0x4070;         // 3.75

inline void r7i_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstFloatPrgm0 = R7I_D1;
    sfpi::vConstFloatPrgm1 = R7I_D2;
    sfpi::vConstFloatPrgm2 = R7I_D3;
}

template <uint32_t OA, uint32_t OB>
inline void r7i_pair() {
    TTI_SFPLOAD(p_sfpu::LREG0, 0, ADDR_MOD_7, OA);
    TTI_SFPLOAD(p_sfpu::LREG3, 0, ADDR_MOD_7, OB);
    TTI_SFPABS(0, p_sfpu::LREG0, p_sfpu::LREG1, 1);
    TTI_SFPABS(0, p_sfpu::LREG3, p_sfpu::LREG4, 1);
    TTI_SFPLOADI(p_sfpu::LREG2, 0, R7I_T_BF16);
    TTI_SFPLOADI(p_sfpu::LREG5, 0, R7I_T_BF16);
    TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG1, 1);      // a = min(|x|, T)
    TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG4, 1);
    TTI_SFPLOADI(p_sfpu::LREG2, 0, R7I_D7_BF16);
    TTI_SFPLOADI(p_sfpu::LREG5, 0, R7I_D7_BF16);
    TTI_SFPLOADI(p_sfpu::LREG0, 0, R7I_D6_BF16);
    TTI_SFPLOADI(p_sfpu::LREG3, 0, R7I_D6_BF16);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG0, p_sfpu::LREG2, 0);   // h = d7 a + d6
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG4, p_sfpu::LREG3, p_sfpu::LREG5, 0);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LREG2, 0);   // h = h a + d5
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG4, p_sfpu::LREG6, p_sfpu::LREG5, 0);
    TTI_SFPLOAD(p_sfpu::LREG0, 0, ADDR_MOD_7, OA);                               // x again
    TTI_SFPLOAD(p_sfpu::LREG3, 0, ADDR_MOD_7, OB);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LREG2, 0);   // h = h a + d4
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG4, p_sfpu::LREG7, p_sfpu::LREG5, 0);
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LCONST_0, 1);   // x = relu(x)
    TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LCONST_0, 1);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG14, p_sfpu::LREG2, 0);  // h = h a + d3
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG4, p_sfpu::LREG14, p_sfpu::LREG5, 0);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG13, p_sfpu::LREG2, 0);  // h = h a + d2
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG4, p_sfpu::LREG13, p_sfpu::LREG5, 0);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG12, p_sfpu::LREG2, 0);  // h = h a + d1
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG4, p_sfpu::LREG12, p_sfpu::LREG5, 0);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG0, p_sfpu::LREG2, 0);   // y = h a + relu(x)
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG4, p_sfpu::LREG3, p_sfpu::LREG5, 0);
    TTI_SFPSTORE(p_sfpu::LREG2, 0, ADDR_MOD_7, OA);
    TTI_SFPSTORE(p_sfpu::LREG5, 0, ADDR_MOD_7, OB);
}

template <int ITERATIONS = 8, int NT = 4>
inline void gelu_r7i_mt() {
    static_assert(NT == 4, "written for 4-tile sub-blocks");
    TTI_SFPLOADI(p_sfpu::LREG6, 10, f32bits(R7I_D5) & 0xffff);
    TTI_SFPLOADI(p_sfpu::LREG6, 8, f32bits(R7I_D5) >> 16);
    TTI_SFPLOADI(p_sfpu::LREG7, 10, f32bits(R7I_D4) & 0xffff);
    TTI_SFPLOADI(p_sfpu::LREG7, 8, f32bits(R7I_D4) >> 16);
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        r7i_pair<0, 64>();
        r7i_pair<128, 192>();
        TTI_INCRWC(0, 2, 0, 0);
    }
}
}  // namespace ckernel::sfpu::fg
#endif

#include "gelu_p8.h"

#define FG_INIT(FN) PACK((llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(ckernel::sfpu::fg::FN)))
#define FG_CALL(FN, I) PACK(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, fg::FN, (8), I, VectorMode::RC))

namespace {
constexpr uint32_t cb_in0 = get_named_compile_time_arg_val("cb_in0");
constexpr uint32_t cb_in1 = get_named_compile_time_arg_val("cb_in1");
constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
constexpr uint32_t M = get_named_compile_time_arg_val("m");
constexpr uint32_t N = get_named_compile_time_arg_val("n");
constexpr uint32_t KT = get_named_compile_time_arg_val("kt");
constexpr uint32_t RT = get_named_compile_time_arg_val("rt");
constexpr uint32_t CT = get_named_compile_time_arg_val("ct");
#ifdef FP_ROW_MOP
constexpr bool ROW_MOP = true;
#else
constexpr bool ROW_MOP = false;
#endif

ALWI void act_init() {
#if FG_FN == 1
    gelu_tanh_tile_init_pack<true>();
#elif FG_FN == 2
    gelu_tile_init_pack<true>();
#elif FG_FN == 3
    FG_INIT(r6_init);
#elif FG_FN == 4
    FG_INIT(r7_init);
#elif FG_FN == 5
    FG_INIT(tanh_lean_init);
#elif FG_FN == 6 || FG_FN == 8 || FG_FN == 9
    FG_INIT(copy_init);
#elif FG_FN == 10
    FG_INIT(r6_init);
#elif FG_FN == 11
    FG_INIT(r7_init);
#elif FG_FN == 12
    FG_INIT(r6i_init);
#elif FG_FN == 13
    FG_INIT(r7i_init);
#elif FG_FN == 14
    FG_INIT(p8_init);
#endif
}

#ifndef FG_REP
#define FG_REP 1
#endif

ALWI void act_tile1(uint32_t i) {
#if FG_FN == 1
    gelu_tanh_tile_pack<DST_ACCUM_MODE, true>(i);
#elif FG_FN == 2
    gelu_tile_pack<true>(i);
#elif FG_FN == 3
    FG_CALL(gelu_r6, i);
#elif FG_FN == 4
    FG_CALL(gelu_r7, i);
#elif FG_FN == 5
    FG_CALL(gelu_tanh_lean, i);
#elif FG_FN == 6
    FG_CALL(copy, i);
#elif FG_FN == 9
    FG_CALL(copy2, i);
#endif
}

#define FG_CALL_MT(FN) PACK(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, fg::FN, (8, RT * CT), 0, VectorMode::RC))

// the activation on the RT*CT tiles of a committed sub-block
ALWI void act_block() {
    for (uint32_t k = 0; k < FG_REP; k++) {
#if FG_FN == 8
        FG_CALL_MT(copy_mt);
#elif FG_FN == 10
        FG_CALL_MT(gelu_r6_mt);
#elif FG_FN == 11
        FG_CALL_MT(gelu_r7_mt);
#elif FG_FN == 12
        FG_CALL_MT(gelu_r6i_mt);
#elif FG_FN == 13
        FG_CALL_MT(gelu_r7i_mt);
#elif FG_FN == 14
        FG_CALL_MT(gelu_p8_mt);
#else
        for (uint32_t i = 0; i < RT * CT; i++) {
            act_tile1(i);
        }
#endif
    }
}
}  // namespace

void kernel_main() {
    const uint32_t reps = get_arg_val<uint32_t>(0);
#if FP_GELU == 1
    act_init();
#endif
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_out);
    matmul_block_init<ROW_MOP>(cb_in0, cb_in1, 0, CT, RT, KT);

    for (uint32_t rep = 0; rep < reps; rep++) {
        for (uint32_t n0 = 0; n0 < N; n0 += CT) {
            for (uint32_t m0 = 0; m0 < M; m0 += RT) {
                tile_regs_acquire();
                matmul_block_k<ROW_MOP>(cb_in0, cb_in1, m0 * KT, n0, 0, 0, CT, RT, KT, KT, N);
                tile_regs_commit();
#if FP_GELU == 1
                pack_sfpu_begin();
                act_block();
                pack_sfpu_end();
#else
                tile_regs_wait();
#endif
                for (uint32_t r = 0; r < RT; r++) {
                    for (uint32_t c = 0; c < CT; c++) {
                        pack_tile<true>(r * CT + c, cb_out, (m0 + r) * N + n0 + c);
                    }
                }
                tile_regs_release();
            }
        }
    }
}
