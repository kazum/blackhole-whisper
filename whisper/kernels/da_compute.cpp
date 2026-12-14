// Attention core of the merged decoder-layer program (one head per core): self attention on the resident key/value
// caches, then cross attention on the resident encoder keys/values with four score rows per tile. The two stages
// are sattn_compute.cpp and xattn4_compute.cpp one after the other (see those files for the arithmetic); the query
// of both sits in the resident buffer [zero tile | q tile 0 | q tile 1], written by da_io.cpp.
#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/dataflow_buffer.h"
#ifdef DA_LNS
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#endif

#ifndef DA_ROW_IT
#define DA_ROW_IT 2        // SFPU iterations per face where only row 0 holds data (8: the API's default, same bits)
#endif
#ifndef DA_EXP_ITER
#define DA_EXP_ITER 2      // SFPU iterations per face: 2 covers rows 0-3
#endif

// DL_DEBUG: wall-clock samples (math thread: words 0.., pack thread: 32.. of the debug area), each after the thread's
// part of the Tensix pipeline has drained
#ifdef DL_DEBUG
#define DA_TS_(base)                                                                                          \
    {                                                                                                         \
        static uint32_t n = 0;                                                                                \
        ckernel::tensix_sync();                                                                               \
        if (n < 32) {                                                                                         \
            reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(0))[(base) + n++] =                    \
                *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);                          \
        }                                                                                                     \
    }
inline void ma_ts() { MATH(DA_TS_(0)); }
inline void pk_ts() { PACK(DA_TS_(32)); }
#else
inline void ma_ts() {}
inline void pk_ts() {}
#endif

// With a partial-face in0 (the 4x32 tiles this kernel packs) the second MVMUL of a fidelity phase of the LLK's row
// MOP has to return DEST to the tile's base (cr) instead of the block's (clr): as rm_init of dl_compute.cpp.
// After every matmul_block_init<row_mop> whose in0 is such a tile.
ALWI void p4_fix() {
#ifdef DA_P4
    MATH((ckernel::addr_mod_t{
              .srca = {.incr = 16, .clr = 0, .cr = 0},
              .srcb = {.incr = 16, .clr = 0, .cr = 0},
              .dest = {.incr = 0, .clr = 0, .cr = 1},
          }
              .set(ckernel::ADDR_MOD_4)));
#endif
}

#ifdef DA_LNS
// DL_LNS (fused.py; data movement: da_io.cpp): the statistics of a layer norm of the layer program from the 20
// partial-sum slots, exactly as ln_stats of dl_compute.cpp computes them (same operations, formats, fidelity, SFPU
// extent: the same bits), into cb_r; then the unpacker / packer state the attention code expects back (SrcA = cb_k,
// SrcB = cb_in, packer = cb_sp as compute_kernel_hw_startup left them).
namespace lns {
constexpr uint32_t cb_st = get_named_compile_time_arg_val("cb_st");
constexpr uint32_t cb_sa = get_named_compile_time_arg_val("cb_sa");
constexpr uint32_t cb_sb = get_named_compile_time_arg_val("cb_sb");
constexpr uint32_t cb_r = get_named_compile_time_arg_val("cb_r");
constexpr uint32_t cb_lx = get_named_compile_time_arg_val("cb_lx");
constexpr uint32_t inv_n_bits = get_named_compile_time_arg_val("ln_inv_n");
constexpr uint32_t eps_bits = get_named_compile_time_arg_val("ln_eps");

template <MathFidelity F>
inline void fid_init(uint32_t in0, uint32_t in1, uint32_t transpose) {
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, transpose, 1, 1, 1)));
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, transpose, 1, 1)));
}

template <MathFidelity F>
inline void fid_step(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t idst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1, 1, 1, 1)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(idst, 1, 1)));
}

__attribute__((noinline)) void stats(uint32_t cb_k, uint32_t cb_in, uint32_t cb_sp) {
    DataflowBuffer lx(cb_lx);
    DataflowBuffer r_dfb(cb_r);
    lx.wait_front(1);
    reconfig_data_format_srcb(cb_st);
    reconfig_data_format_srca(cb_sa);
    reconfig_tile_shape_srcb(cb_st);                                 // (1x32 tiles; the attention's are 32x32)
    reconfig_tile_shape_srca(cb_sa);
    fid_init<MathFidelity::HiFi4>(cb_st, cb_sa, 1);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 3; t++) {
        fid_step<MathFidelity::HiFi4>(cb_st, cb_sa, t, 0, 0);        // DST0[0,0] = sum x^2
    }
    for (uint32_t t = 0; t < 3; t++) {
        fid_step<MathFidelity::HiFi4>(cb_st, cb_sb, t, 0, 1);        // DST1[0,0] = sum x
    }
    reconfig_data_format_srcb(cb_in);                                // (bfloat16 as in ln_stats; the attention's own)
    reconfig_data_format_srca(cb_k);
    reconfig_tile_shape_srcb(cb_in);
    reconfig_tile_shape_srca(cb_k);
    binop_with_scalar_tile_init();
    mul_unary_tile<DST_ACCUM_MODE, 1>(1, inv_n_bits, VectorMode::None);                                     // mean
    mul_unary_tile<DST_ACCUM_MODE, 1>(0, inv_n_bits, VectorMode::None);                                     // mean of squares
    mul_binary_tile_init();
    mul_binary_tile<DST_ACCUM_MODE, 1>(1, 1, 2, VectorMode::None);                                          // mean^2
    sub_binary_tile_init();
    sub_binary_tile<ckernel::DstRoundingMode::Default, DST_ACCUM_MODE, 1>(0, 2, 0, VectorMode::None);       // variance
    binop_with_scalar_tile_init();
    add_unary_tile<DST_ACCUM_MODE, 1>(0, eps_bits, VectorMode::None);
    rsqrt_tile_init();
    rsqrt_tile<RsqrtMode::Default, DST_ACCUM_MODE, 1>(0, VectorMode::None);
    tile_regs_commit();
    r_dfb.reserve_back(2);
    tile_regs_wait();
    pack_reconfig_data_format(cb_r);
    pack_init(cb_r);
    pack_block(0, cb_r, 2);
    pack_reconfig_data_format(cb_sp);
    pack_init(cb_sp);
    tile_regs_release();
    r_dfb.push_back(2);
    lx.pop_front(1);
}
}  // namespace lns
#endif

void kernel_main() {
#ifdef DA_LNS
    const bool ln_stats_core = get_arg_val<uint32_t>(1) != 0;
#endif
#ifdef DA_KV_ONLY
#ifdef DA_LNS
    if (ln_stats_core) {
        constexpr uint32_t cb_k0 = get_named_compile_time_arg_val("cb_k");
        constexpr uint32_t cb_in0 = get_named_compile_time_arg_val("cb_in");
        constexpr uint32_t cb_sp0 = get_named_compile_time_arg_val("cb_sp");
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_k0, cb_sp0);
        lns::stats(cb_k0, cb_in0, cb_sp0);
    }
#endif
    return;                        // da_io.cpp only writes the key/value cache rows: no attention
#endif
    // self attention
    constexpr uint32_t cb_in = get_named_compile_time_arg_val("cb_in");        // q tiles of the resident query buffer
    constexpr uint32_t cb_pos = get_named_compile_time_arg_val("cb_pos");
    constexpr uint32_t cb_k = get_named_compile_time_arg_val("cb_k");
    constexpr uint32_t cb_vc = get_named_compile_time_arg_val("cb_vc");
    constexpr uint32_t cb_mrow = get_named_compile_time_arg_val("cb_mrow");
    constexpr uint32_t cb_one = get_named_compile_time_arg_val("cb_one");
    constexpr uint32_t cb_ones = get_named_compile_time_arg_val("cb_ones");
    constexpr uint32_t cb_sp = get_named_compile_time_arg_val("cb_sp");
    constexpr uint32_t NT = get_named_compile_time_arg_val("n_tiles");         // key tiles the self caches hold (<= 8)
    // cross attention
    constexpr uint32_t cb_q = get_named_compile_time_arg_val("cb_q");          // first of 4 consecutive ids
    constexpr uint32_t cb_p = get_named_compile_time_arg_val("cb_p");          // first of 4 consecutive ids
    constexpr uint32_t cb_kt = get_named_compile_time_arg_val("cb_kt");
    constexpr uint32_t cb_v = get_named_compile_time_arg_val("cb_v");
    constexpr uint32_t cb_kb = get_named_compile_time_arg_val("cb_kb");
    constexpr uint32_t cb_e33 = get_named_compile_time_arg_val("cb_e33");
    constexpr uint32_t cb_ones2 = get_named_compile_time_arg_val("cb_ones2");
    constexpr uint32_t cb_sync = get_named_compile_time_arg_val("cb_sync");
    constexpr uint32_t NF = get_named_compile_time_arg_val("n_key_tiles");     // 48
    constexpr uint32_t G = get_named_compile_time_arg_val("chunk");            // score tiles per accumulator load
    constexpr uint32_t NG = NF / 4;
    constexpr uint32_t n_chunks = NG / G;
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr bool row_mop = true;
    // DA_Q16 / DA_P16 (fused.py DA_IN16): the q views / p views are declared as 16x32 tiles (rows 0-15; page 2,048 B
    // as the 32x32 layout). Those matmuls run the LLK's normal MOP (the row MOP is 32x32 only), 8 MVMULs per product
    // per fidelity phase; they write output rows 0-15 (DEST faces 0-1) only. Faces 2-3 keep the zeros of the last
    // release's ZEROACC, which is what the 32x32 product of the zero rows 16-31 gave.
#ifdef DA_IN16_RM
    constexpr bool in16_rm = true;     // probe: the row MOP built for the 16x32 in0 (outside the LLK's supported set)
#else
    constexpr bool in16_rm = false;
#endif
#ifdef DA_Q16
    constexpr bool q_row_mop = in16_rm;
#else
    constexpr bool q_row_mop = true;
#endif
#ifdef DA_P16
    constexpr bool p_row_mop = in16_rm;
#else
    constexpr bool p_row_mop = true;
#endif

    DataflowBuffer pos_dfb(cb_pos);
    DataflowBuffer sp_dfb(cb_sp);
    DataflowBuffer sync_dfb(cb_sync);
#ifdef DA_P4
    constexpr uint32_t cb_pk = 23;             // the probabilities as the packer writes them: 4x32 tiles
#else
    constexpr uint32_t cb_pk = cb_p;
#endif
    DataflowBuffer p_dfb(cb_pk);
    DataflowBuffer out_dfb(cb_out);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in, cb_k, cb_sp);
#ifdef DA_LNS
    if (ln_stats_core) {
        lns::stats(cb_k, cb_in, cb_sp);                 // the q/k/v norm
    }
#endif

    // ================= self attention =================
    pos_dfb.wait_front(1);         // query, key and value rows and the mask row are in place
    uint32_t pos = read_tile_value(cb_pos, 0, 0);
    if (pos >= NT * 32) {
        pos = NT * 32 - 1;
    }
    const uint32_t n = (pos >> 5) + 1;

    matmul_block_init<row_mop>(cb_in, cb_k, 1, n, 1, 2);
    tile_regs_acquire();
    matmul_block_k<row_mop>(cb_in, cb_k, 0, 0, 0, 1, n, 1, 2, 2, NT);
    matmul_block_init(cb_one, cb_mrow, 0, 1, 1, 1);
    matmul_block(cb_one, cb_mrow, 0, 0, n - 1, 0, 1, 1, 1);
    ma_ts();
    exp_tile_init<false>();
    for (uint32_t i = 0; i < n; i++) {
        exp_tile<false, false, InputClamping::ClampToNegative, DA_EXP_ITER>(i, VectorMode::R);
    }
    ma_ts();
    tile_regs_commit();
    sp_dfb.reserve_back(n);
    tile_regs_wait();
    pack_block(0, cb_sp, n);
    pk_ts();
    tile_regs_release();
    sp_dfb.push_back(n);

    sp_dfb.wait_front(n);
    matmul_block_init<row_mop>(cb_sp, cb_vc, 0, 2, 1, n);
    tile_regs_acquire();
    matmul_block_k<row_mop>(cb_sp, cb_vc, 0, 0, 0, 0, 2, 1, n, n, 2);
    matmul_block_init<row_mop>(cb_sp, cb_ones, 0, 1, 1, n);
    matmul_block_k<row_mop>(cb_sp, cb_ones, 0, 0, 2, 0, 1, 1, n, n, 0);
    ma_ts();
    // (row 0 of the tiles: two SFPU iterations per upper face instead of the API's eight)
    recip_tile_init();
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_reciprocal, (APPROX, DST_ACCUM_MODE, DA_ROW_IT), 2, VectorMode::R));
    mul_binary_tile_init();
    mul_binary_tile<DST_ACCUM_MODE, DA_ROW_IT>(0, 2, 0, VectorMode::R);
    mul_binary_tile<DST_ACCUM_MODE, DA_ROW_IT>(1, 2, 1, VectorMode::R);
    ma_ts();
    tile_regs_commit();
    out_dfb.reserve_back(2);
    tile_regs_wait();
    pack_block(0, cb_out, 2);
    pk_ts();
    tile_regs_release();
    out_dfb.push_back(2);
    sp_dfb.pop_front(n);
    pos_dfb.pop_front(1);
#ifdef DA_LNS
    if (ln_stats_core) {
        lns::stats(cb_k, cb_in, cb_sp);                 // the cross-q norm
    }
#endif

    // ================= cross attention =================
    sync_dfb.wait_front(1);        // the cross-attention query is in place
    reconfig_data_format_srca(cb_k, cb_kt);
#ifdef DA_Q16
    reconfig_tile_shape_srcb(cb_q);            // SrcB unpacker: 2 faces per tile
#endif
    exp_tile_init<false>();
    matmul_block_init<q_row_mop>(cb_q, cb_kt, 0, G, 1, 2);
#ifdef DA_P4
    PACK((pack_init(cb_pk)));
#endif
    for (uint32_t c = 0; c < n_chunks; c++) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; i++) {
            matmul_block_k<q_row_mop>(cb_q + i, cb_kt, 0, i * NG + c * G, 0, 0, G, 1, 2, 2, NF);
        }
        if (c == n_chunks - 1) {
            reconfig_data_format_srca(cb_kt, cb_kb);
#ifdef DA_Q16
            reconfig_tile_shape_srcb(cb_e33);  // back to 4 faces
#endif
            matmul_block_init<row_mop>(cb_e33, cb_kb, 0, 2, 1, 1);
            matmul_block<row_mop>(cb_e33, cb_kb, 0, 0, G - 2, 0, 2, 1, 1);
        }
        ma_ts();
        for (uint32_t g = 0; g < G; g++) {
            exp_tile<false, false, InputClamping::ClampToNegative, DA_EXP_ITER>(g, VectorMode::R);
        }
        ma_ts();
        tile_regs_commit();
        p_dfb.reserve_back(G);
        tile_regs_wait();
        pack_block(0, cb_pk, G);
        pk_ts();
        tile_regs_release();
        p_dfb.push_back(G);
    }

    p_dfb.wait_front(NG);
    constexpr uint32_t cb_pv = cb_p;
    reconfig_data_format(cb_v, cb_pv);         // SrcA = values (in1), SrcB = p (in0)
#ifdef DA_P16
    reconfig_tile_shape_srcb(cb_pv);           // SrcB unpacker: 2 faces per tile
#endif
    matmul_block_init<p_row_mop>(cb_pv, cb_v, 0, 2, 1, NG);
    p4_fix();
    tile_regs_acquire();
    for (uint32_t i = 0; i < 4; i++) {
        matmul_block_k<p_row_mop>(cb_pv + i, cb_v, 0, i * NG * 2, 0, 0, 2, 1, NG, NG, 2);
    }
    ma_ts();
    matmul_block_init<p_row_mop>(cb_pv, cb_ones2, 0, 1, 1, NG);
    p4_fix();
    for (uint32_t i = 0; i < 4; i++) {
        matmul_block_k<p_row_mop>(cb_pv + i, cb_ones2, 0, 0, 2, 0, 1, 1, NG, NG, 0);
    }
    ma_ts();
    // (row 0 of the tiles: two SFPU iterations per upper face instead of the API's eight)
    recip_tile_init();
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_reciprocal, (APPROX, DST_ACCUM_MODE, DA_ROW_IT), 2, VectorMode::R));
    mul_binary_tile_init();
    mul_binary_tile<DST_ACCUM_MODE, DA_ROW_IT>(0, 2, 0, VectorMode::R);
    mul_binary_tile<DST_ACCUM_MODE, DA_ROW_IT>(1, 2, 1, VectorMode::R);
    ma_ts();
    tile_regs_commit();
    out_dfb.reserve_back(2);
    tile_regs_wait();
#ifdef DA_P4
    PACK((pack_init(cb_out)));
#endif
    pack_block(0, cb_out, 2);
    pk_ts();
    tile_regs_release();
    out_dfb.push_back(2);
    p_dfb.pop_front(NG);
    sync_dfb.pop_front(1);
#ifdef DA_LNS
    if (ln_stats_core) {
        lns::stats(cb_k, cb_in, cb_sp);                 // the fc1 norm (nothing after it)
    }
#endif
}
