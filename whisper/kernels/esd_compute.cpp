// Encoder self-attention, one core of the 10 x 10 grid (enc_sdpa.py; operands from kernels/eqs_compute.cpp /
// eqs_io.cpp, all resident in L1): the heads 2cx, 2cx + 1 (h = 0, 1) for this core's m_rows query tile rows against
// all KT key tile rows.
//
//   out[q, :] = sum_k p[q, k] v[k, :] / sum_k p[q, k],      p = exp(q . k - C)
//
// Per (head, query tile row):
//   scores  S = Q row (1 x 2 tiles, in0) @ K^T (2 x KT, in1; the unpacker transposes the K tiles), 4 tiles of S per
//           DEST half; on the pack thread exp(S - C) by tt-metal's approximate exp (2 cycles per 32 values; C is
//           folded into its additive constant: scores up to C + 0.7 are in range, above it saturates at 2; below
//           C - 88 it returns negative values, which the packer's ReLU zeroes), packed to cb_p as bfloat16.
//   values  [sum p v | sum p] = P row (1 x KT, in0) @ [V | 1] (KT x 3, in1; head 1: [1 | V]): 3 tiles accumulated in DEST over the KT
//           steps, in ONE multiplier pass (it reads 7 bits of p: the cut is the same in both sums; and 5 of v: the
//           producer rounded v to 5); on the pack thread the two value tiles are divided by the sum (SFPU) and
//           packed into the output tensor's shard.
// The scores never leave the core and are never re-read for a maximum: with C fixed, exp needs no row maximum.
//
//   cb_q   Q   tile (h, m, c)  = (h M_MAX + m) 2 + c
//   cb_k   K   tile (h, c, k)  = (2h + c) KT + k      (tile (k, c) of the head's K, not transposed)
//   cb_v   V1  5 tiles per key tile row k: [v head 0 (2) | ones | v head 1 (2)]; head h reads 5k + 2h .. 5k + 2h + 2
//              (the ones have zero rows at the padding keys)
//   cb_p   KT tiles (a circular buffer: packed by the pack thread, read by the unpacker)
//   cb_out the output shard [M_MAX x 4 tiles]: tile (m, 2h + c)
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
// one (head, query tile row) job: Q tiles qi, qi + 1; result into cb_out tiles oi, oi + 1
ALWI void job(uint32_t h, uint32_t qi, uint32_t oi) {
    // ---- scores, exp
    pack_relu_config(ReluConfig::zero());
    for (uint32_t sb = 0; sb < NSB; sb++) {
        const uint32_t c0 = (sb * SB + SB <= KT) ? sb * SB : KT - SB;      // the last one overlaps
        const uint32_t skip = sb * SB - c0;
        tile_regs_acquire();
        mm_k<FQ>(cb_q, cb_k, qi, h * 2 * KT + c0, 0, SB, 1, 2, 2, KT);
        tile_regs_commit();
        cb_reserve_back(cb_p, SB - skip);
        pack_sfpu_begin();
        PACK(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, sq::exp_tiles, (SB), 0, VectorMode::None));
        pack_sfpu_end();
        pack_block(skip, cb_p, SB - skip);
        tile_regs_release();
        cb_push_back(cb_p, SB - skip);
    }
    // ---- values, normalised
    reconfig_data_format_srcb(cb_q, cb_p);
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
    pack_reconfig_data_format(cb_p, cb_out);
    pack_relu_config(ReluConfig::none());
    pack_tile<true>(h, cb_out, oi);
    pack_tile<true>(h + 1, cb_out, oi + 1);
    pack_reconfig_data_format(cb_out, cb_p);
    tile_regs_release();
    reconfig_data_format_srcb(cb_p, cb_q);
    mm_init<FQ>(cb_q, cb_k, 1, SB, 1, 2);
}
}  // namespace

void kernel_main() {
    const uint32_t m_rows = get_arg_val<uint32_t>(0);           // query tile rows that exist on this core

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k, cb_p);
    exp_packthread_tile_init<true, 0x3F800000, InputClamping::None>();
    // exp(x - C): the constant of i = A x + (B - C') moved by -A C
    PACK((TTI_SFPLOADI(0, 0xA, EXP_BC & 0xffff)));
    PACK((TTI_SFPLOADI(0, 0x8, EXP_BC >> 16)));
    PACK((TTI_SFPCONFIG(0, 13, 0)));
    mm_init<FQ>(cb_q, cb_k, 1, SB, 1, 2);

#ifdef ESD_JOBS
    // ENC_E7 (enc_sdpa.py): a list of jobs, word = h | qi << 8 | oi << 16; jobs n_own.. are other cores' (their Q
    // arrives by NoC: wait for cb_go once; each result is announced on cb_done, kernels/e7_help.h)
    constexpr uint32_t cb_go = get_named_compile_time_arg_val("cb_go");
    constexpr uint32_t cb_done = get_named_compile_time_arg_val("cb_done");
    const uint32_t nj = get_arg_val<uint32_t>(1), n_own = get_arg_val<uint32_t>(2);
    (void)m_rows;
    for (uint32_t j = 0; j < nj; j++) {
        const uint32_t w = get_arg_val<uint32_t>(3 + j);
        if (j == n_own) {
            cb_wait_front(cb_go, 1);
        }
        job(w & 0xff, (w >> 8) & 0xff, w >> 16);
        if (j >= n_own) {
            cb_reserve_back(cb_done, 1);
            cb_push_back(cb_done, 1);
        }
    }
#else
    for (uint32_t h = 0; h < NH; h++) {
        for (uint32_t m = 0; m < m_rows; m++) {
            job(h, (h * M_MAX + m) * 2, m * 2 * NH + 2 * h);
        }
    }
#endif
}
