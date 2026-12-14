// Probe: the encoder's fc1 on one core with everything resident, to see how much of the GELU can hide behind the
// matmul. out[M x N tiles] = act(in0[M x KT] @ in1[KT x N]); the last inner step is the bias (in0 tile KT-1: ones in
// column 0, in1 tile row KT-1: the bias in row 0). A sub-block of RT x CT output tiles is accumulated in DEST over
// all KT steps (nothing spills to L1), then committed; FP_GELU selects where the activation runs:
//   0  none
//   1  pack thread, after the commit: the math thread goes on with the next sub-block in the other half of DEST
//   2  math thread, before the commit (serial)
// tt-metal's fc1 (bias fused) runs the whole matmul first and the bias + GELU of all tiles afterwards.
#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/eltwise_unary/gelu.h"
#ifdef FP_TDEST
#include "api/compute/transpose_dest.h"
#endif
#include "ttnn/operations/matmul/device/kernels/compute/bmm_fused_activation.hpp"

namespace {
constexpr uint32_t cb_in0 = get_named_compile_time_arg_val("cb_in0");
constexpr uint32_t cb_in1 = get_named_compile_time_arg_val("cb_in1");
constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
constexpr uint32_t M = get_named_compile_time_arg_val("m");
constexpr uint32_t N = get_named_compile_time_arg_val("n");
constexpr uint32_t KT = get_named_compile_time_arg_val("kt");
constexpr uint32_t RT = get_named_compile_time_arg_val("rt");
constexpr uint32_t CT = get_named_compile_time_arg_val("ct");
constexpr bool FAST = get_named_compile_time_arg_val("fast") != 0;
#ifdef FP_TR
constexpr uint32_t TR = 1;       // in1 tiles are stored transposed (the unpacker turns them back)
#else
constexpr uint32_t TR = 0;
#endif
#ifdef FP_ROW_MOP
constexpr bool ROW_MOP = true;
#else
constexpr bool ROW_MOP = false;
#endif
}  // namespace

void kernel_main() {
    const uint32_t reps = get_arg_val<uint32_t>(0);
#if FP_GELU == 1
    gelu_tanh_tile_init_pack<FAST>();
#endif
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_out);
    matmul_block_init<ROW_MOP>(cb_in0, cb_in1, TR, CT, RT, KT);
#if FP_GELU == 2
    gelu_tanh_tile_init<FAST>();
#endif

    for (uint32_t rep = 0; rep < reps; rep++) {
        for (uint32_t n0 = 0; n0 < N; n0 += CT) {
            for (uint32_t m0 = 0; m0 < M; m0 += RT) {
                tile_regs_acquire();
#ifdef FP_LOOP
                for (uint32_t k = 0; k < KT; k++) {
                    matmul_block<ROW_MOP>(cb_in0, cb_in1, m0 * KT + k, n0 + k * N, 0, TR, CT, RT, KT);
                }
#else
                matmul_block_k<ROW_MOP>(cb_in0, cb_in1, m0 * KT, n0, 0, TR, CT, RT, KT, KT, N);
#endif
#ifdef FP_TDEST
                // FP_TDEST: every output tile is transposed in DEST before it is packed (1: the whole matmul init
                // afterwards, 2: only its math half)
                transpose_dest_init<DST_ACCUM_MODE, true>();
                for (uint32_t i = 0; i < RT * CT; i++) {
                    transpose_dest<DST_ACCUM_MODE, true>(i);
                }
#if FP_TDEST == 1
                matmul_block_init<ROW_MOP>(cb_in0, cb_in1, TR, CT, RT, KT);
#else
                MATH((llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE, ROW_MOP>(cb_in0, cb_in1, TR, CT, RT)));
#endif
#endif
#if FP_GELU == 2
                for (uint32_t i = 0; i < RT * CT; i++) {
                    gelu_tanh_tile<DST_ACCUM_MODE, FAST>(i);
                }
#endif
                tile_regs_commit();
#if FP_GELU == 1
                pack_sfpu_begin();
                for (uint32_t i = 0; i < RT * CT; i++) {
                    gelu_tanh_tile_pack<DST_ACCUM_MODE, FAST>(i);
                }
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
