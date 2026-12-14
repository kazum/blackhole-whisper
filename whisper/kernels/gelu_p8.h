// GELU for the 4 tiles of a committed fc1 sub-block, on the pack thread, in ONE SFPU call: as exact as float32 allows
// the encoder to notice, in the 16 instructions per row of gelu_r7i.h.
//
//   GELU(x) = relu(x) - a (1 - Phi(a)),  a = |x|.  1 - Phi is Gaussian-like and hard for a polynomial on [0, 5]; its
//   8th root (~ exp(-a^2 / 16)) is not:  1 - Phi(a) ~ q(a)^8 with q of degree 5 (three squarings), fitted minimax in the
//   error of the GELU itself (gelu_fit5.py, gelu_fit6.py), a clamped to T = 5. Max |error| 1.6e-6 against the exact
//   GELU (the degree-7 polynomial of gelu_r7i.h: 1.7e-4; tt-metal's fast tanh form: 4.7e-4).
//   Why it matters: the encoder's fc1 pre-activations sit at -2.2 on average, where the GELU is tiny and every hidden
//   unit's error has the same sign in all frames; in the float model the tanh form alone moves the encoder's output by
//   7.5%, the degree-7 fit by 4.9%, this one by 0.05% (gelu_model_test.py).
//
// The polynomial is evaluated in a' = max(-|x|, -T) (odd coefficients negated), so the last multiply-add
// a' q^8 + relu(x) needs no negation. Q5 is a bfloat16 immediate (the fit knows), Q4 and Q3 are loaded into LReg7 / 6
// once per call, Q0..Q2 are the programmable constants.
//
// Overwrites LReg0-7 and the programmable constants (Prgm0-2): GELU_P8_INIT() again after any other SFPU init.
//   GELU_P8_INIT();                                        // once (pack thread)
//   pack_sfpu_begin(); GELU_P8_BLOCK(); pack_sfpu_end();   // DEST tiles 0..3 of the committed sub-block
#pragma once
#include <cstdint>

#include "api/compute/eltwise_unary/gelu.h"

#if defined(TRISC_MATH) || defined(TRISC_PACK)
namespace ckernel::sfpu::fg {
constexpr uint32_t p8_bits(float f) { return __builtin_bit_cast(uint32_t, f); }

constexpr float P8_Q0 = 9.170029163e-01f, P8_Q1 = 9.148792922e-02f, P8_Q2 = -3.172738478e-02f;
constexpr float P8_Q3 = 1.103540184e-03f, P8_Q4 = 1.938008238e-03f;
constexpr uint32_t P8_Q5_BF16 = 0x3948;        // 1.907348633e-04
constexpr uint32_t P8_NT_BF16 = 0xc0a0;        // -5.0

inline void p8_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstFloatPrgm0 = P8_Q0;            // LReg12
    sfpi::vConstFloatPrgm1 = P8_Q1;            // LReg13
    sfpi::vConstFloatPrgm2 = P8_Q2;            // LReg14
}

// two rows (DEST offsets OA, OB) interleaved: no multiply-add waits for the one before
template <uint32_t OA, uint32_t OB>
inline void p8_pair() {
    TTI_SFPLOAD(p_sfpu::LREG0, 0, ADDR_MOD_7, OA);
    TTI_SFPLOAD(p_sfpu::LREG3, 0, ADDR_MOD_7, OB);
    TTI_SFPSETSGN(1, p_sfpu::LREG0, p_sfpu::LREG1, 1);                           // -|x|
    TTI_SFPSETSGN(1, p_sfpu::LREG3, p_sfpu::LREG4, 1);
    TTI_SFPLOADI(p_sfpu::LREG2, 0, P8_NT_BF16);
    TTI_SFPLOADI(p_sfpu::LREG5, 0, P8_NT_BF16);
    TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG2, 1);                             // a' = max(-|x|, -T)
    TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG5, 1);
    TTI_SFPLOADI(p_sfpu::LREG2, 0, P8_Q5_BF16);
    TTI_SFPLOADI(p_sfpu::LREG5, 0, P8_Q5_BF16);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LREG2, 0);   // h = Q5 a' + Q4
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG4, p_sfpu::LREG7, p_sfpu::LREG5, 0);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LREG2, 0);   // h = h a' + Q3
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG4, p_sfpu::LREG6, p_sfpu::LREG5, 0);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG14, p_sfpu::LREG2, 0);  // h = h a' + Q2
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG4, p_sfpu::LREG14, p_sfpu::LREG5, 0);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG13, p_sfpu::LREG2, 0);  // h = h a' + Q1
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG4, p_sfpu::LREG13, p_sfpu::LREG5, 0);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG12, p_sfpu::LREG2, 0);  // q = h a' + Q0
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG4, p_sfpu::LREG12, p_sfpu::LREG5, 0);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);   // q^2
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG5, p_sfpu::LCONST_0, p_sfpu::LREG5, 0);
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LCONST_0, 1);                          // x = relu(x)
    TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LCONST_0, 1);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);   // q^4
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG5, p_sfpu::LCONST_0, p_sfpu::LREG5, 0);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);   // q^8 ~ 1 - Phi(a)
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG5, p_sfpu::LCONST_0, p_sfpu::LREG5, 0);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG0, p_sfpu::LREG2, 0);   // y = q^8 a' + relu(x)
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG4, p_sfpu::LREG3, p_sfpu::LREG5, 0);
    TTI_SFPSTORE(p_sfpu::LREG2, 0, ADDR_MOD_7, OA);
    TTI_SFPSTORE(p_sfpu::LREG5, 0, ADDR_MOD_7, OB);
}

template <int ITERATIONS = 8, int NT = 4>
inline void gelu_p8_mt() {
    static_assert(NT == 4, "written for 4-tile sub-blocks");
    TTI_SFPLOADI(p_sfpu::LREG6, 10, p8_bits(P8_Q3) & 0xffff);
    TTI_SFPLOADI(p_sfpu::LREG6, 8, p8_bits(P8_Q3) >> 16);
    TTI_SFPLOADI(p_sfpu::LREG7, 10, p8_bits(P8_Q4) & 0xffff);
    TTI_SFPLOADI(p_sfpu::LREG7, 8, p8_bits(P8_Q4) >> 16);
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        p8_pair<0, 64>();
        p8_pair<128, 192>();
        TTI_INCRWC(0, 2, 0, 0);
    }
}

// the same for 8 tiles of which only rows 0-3 hold data (the decoder's fc1: ITERATIONS 2 under VectorMode::R)
template <int ITERATIONS = 2>
inline void gelu_p8_mt8() {
    TTI_SFPLOADI(p_sfpu::LREG6, 10, p8_bits(P8_Q3) & 0xffff);
    TTI_SFPLOADI(p_sfpu::LREG6, 8, p8_bits(P8_Q3) >> 16);
    TTI_SFPLOADI(p_sfpu::LREG7, 10, p8_bits(P8_Q4) & 0xffff);
    TTI_SFPLOADI(p_sfpu::LREG7, 8, p8_bits(P8_Q4) >> 16);
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        p8_pair<0, 64>();
        p8_pair<128, 192>();
        p8_pair<256, 320>();
        p8_pair<384, 448>();
        TTI_INCRWC(0, 2, 0, 0);
    }
}
}  // namespace ckernel::sfpu::fg
#endif

#define GELU_P8_INIT() PACK((llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(ckernel::sfpu::fg::p8_init)))
#define GELU_P8_BLOCK() PACK(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, fg::gelu_p8_mt, (8, 4), 0, VectorMode::RC))
#define GELU_P8_ROWS4(iter) PACK(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, fg::gelu_p8_mt, (iter, 4), 0, VectorMode::R))
#define GELU_P8_ROWS8(iter) PACK(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, fg::gelu_p8_mt8, (iter), 0, VectorMode::R))
