// GELU for the 4 tiles of a committed fc1 sub-block, on the pack thread, in ONE SFPU call (gelu_probe.py,
// kernels/fc1g_compute.cpp: measurements and the other candidates).
//
//   GELU(x) = relu(x) - r(|x|),  r(a) = a (1 - Phi(a)): a bump (0.17 at a = 0.75, < 2e-3 beyond 3.25), replaced by a
//   degree-7 polynomial in a = min(|x|, 3.75) without constant term, fitted minimax on [-8, 8] with zero mean error
//   over N(0, 1) (gelu_ref.py): max |error| 1.7e-4 against the exact GELU (tt-metal's fast tanh form: 4.7e-4).
//
// 16 SFPU instructions per row, two rows interleaved so that no multiply-add waits for the one before; one call (one
// stall for the math thread's hand-over) per sub-block instead of one per tile. 0.43 us of the SFPU per tile, against
// 1.03 us for tt-metal's calculate_gelu_tanh_fast.
//
// Overwrites LReg0-7 and the programmable constants (Prgm0-2): GELU_R7_INIT() again after any other SFPU init.
//   GELU_R7_INIT();                                  // once (pack thread)
//   pack_sfpu_begin(); GELU_R7_BLOCK(); pack_sfpu_end();   // DEST tiles 0..3 of the committed sub-block
#pragma once
#include <cstdint>

#include "api/compute/eltwise_unary/gelu.h"

#if defined(TRISC_MATH) || defined(TRISC_PACK)
namespace ckernel::sfpu::fg {
constexpr uint32_t f32bits(float f) { return __builtin_bit_cast(uint32_t, f); }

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

#define GELU_R7_INIT() PACK((llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(ckernel::sfpu::fg::r7i_init)))
#define GELU_R7_BLOCK() PACK(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, fg::gelu_r7i_mt, (8, 4), 0, VectorMode::RC))
