// Encoder: h1 = h + o, x = norm(h1), y = GELU(x @ W + b) as ONE launch, on one core of the 10 x 10 grid
// (enc_fc1.Fc1K.fused; data movement: efn_io.cpp on processor 0, efn_w.cpp on processor 1).
//   part 1 = the six steps of ean_compute.cpp (see there for what they do and why). x is not a tensor here: step 6
//            packs it into this core's slot of the row's x buffer (cb_xg), from where efn_io.cpp multicasts it to the
//            other 9 cores of the row.
//   part 2 = efc1_compute.cpp with EF_SWAP (see there); with EF_NOSWAP: without it, x @ W (for ONE multiplier pass:
//            the kernel's fidelity is then LoFi, the weights are rounded to the 5 bits the pass reads, and the bias
//            comes as three 5-bit terms against the ones in columns 0..2 of cb_one).
// The first weights are on their way from DRAM while part 1 runs (efn_w.cpp), so of the 5.9 us of part 1 only the
// delay of x counts.
// MATH_FIDELITY of the kernel is fc1's (HiFi2). Every product of part 1 names its fidelity itself (HiFi4), which is
// why its element-wise products are spelled out as LLK calls (mul_reuse_dest_* and mul_*_bcast_cols take
// MATH_FIDELITY). Between the parts only the data formats change: the hardware is configured once.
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
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/transpose_dest.h"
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
// ---- part 1 (names as in ean_compute.cpp)
constexpr uint32_t cb_h = get_named_compile_time_arg_val("cb_h");          // stream in (bfloat16 shard)
constexpr uint32_t cb_o = get_named_compile_time_arg_val("cb_o");          // update (bfloat16 shard)
constexpr uint32_t cb_h1 = get_named_compile_time_arg_val("cb_h1");        // out: h + o
constexpr uint32_t cb_i = get_named_compile_time_arg_val("cb_i");          // identity tile (bfloat16)
constexpr uint32_t cb_sel = get_named_compile_time_arg_val("cb_sel");      // M_MAX tiles, tile m: ones in row m
constexpr uint32_t cb_gm = get_named_compile_time_arg_val("cb_gm");        // M_MAX float32 tiles: G * I
constexpr uint32_t cb_own = get_named_compile_time_arg_val("cb_own");      // float32 tile: this core's partial sums
constexpr uint32_t cb_sl = get_named_compile_time_arg_val("cb_sl");        // the row's 10 slots as float32 tiles
constexpr uint32_t cb_t = get_named_compile_time_arg_val("cb_t");          // float32 tile: r, row m = tile row m
constexpr uint32_t cb_tv = get_named_compile_time_arg_val("cb_tv");        // the same memory, tile m = from face row m on
constexpr uint32_t cb_rc = get_named_compile_time_arg_val("cb_rc");        // M_MAX float32 tiles: r in column 0
constexpr uint32_t cb_hs = get_named_compile_time_arg_val("cb_hs");        // pack -> unpack handshake
constexpr uint32_t cb_rxe = get_named_compile_time_arg_val("cb_rxe");      // token: all 10 slots are here
constexpr uint32_t cb_txe = get_named_compile_time_arg_val("cb_txe");      // token: cb_own is written / x is in its slot
constexpr uint32_t inv_n_bits = get_named_compile_time_arg_val("inv_n");   // (1 / 1280) * gain as float32 bits
constexpr uint32_t eps_bits = get_named_compile_time_arg_val("eps");
constexpr uint32_t DB = 4;                                                 // DEST tiles per section (32-bit)
constexpr int SFPU_IT = 4;                                                 // SFPU iterations per face: rows 0..7
// ---- part 2 (names as in efc1_compute.cpp)
constexpr uint32_t cb_xg = get_named_compile_time_arg_val("cb_xg");
constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
constexpr uint32_t cb_one = get_named_compile_time_arg_val("cb_one");
constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
constexpr uint32_t cb_rx = get_named_compile_time_arg_val("cb_rx");
[[maybe_unused]] constexpr uint32_t cb_b0 = get_named_compile_time_arg_val("cb_b0");    // EF_NOSWAP: bias tiles of slot 0, 1, ..
constexpr uint32_t M_MAX = get_named_compile_time_arg_val("m_max");        // tile rows of a shard (5)
constexpr uint32_t XW = get_named_compile_time_arg_val("xw");              // inner tiles per x slot (4)
constexpr uint32_t NX = get_named_compile_time_arg_val("nx");              // x slots = cores per row (10)
constexpr uint32_t CT = get_named_compile_time_arg_val("ct");              // output columns per group (4)
constexpr uint32_t NG = get_named_compile_time_arg_val("ng");              // groups (4)
// the slot of weight group g: nibble g of wloc; 0 = cb_wp (the slot that outlives the programs, enc_lane.h),
// i = slot i - 1 of cb_w; its bias tiles: cb_b0 + that nibble
constexpr uint32_t WLOC = get_named_compile_time_arg_val("wloc");
constexpr uint32_t cb_wp = get_named_compile_time_arg_val("cb_wp");
constexpr uint32_t N_ACK = get_named_compile_time_arg_val("n_ack");        // groups whose end the data movement waits for
constexpr uint32_t SLOT_TILES = get_named_compile_time_arg_val("slot_tiles");   // 8-bit tiles per weight slot (168)
constexpr bool FAST = get_named_compile_time_arg_val("fast") != 0;
constexpr uint32_t KT = XW * NX;
constexpr uint32_t NT = CT * NG;
constexpr uint32_t KW = KT + 1;                                            // tiles per weight row

constexpr auto TO_SRCB = EltwiseBinaryReuseDestType::DEST_TO_SRCB;
constexpr auto F4 = MathFidelity::HiFi4;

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

// DEST tile (-> SrcB, the operand the multiplier reads 7 bits per pass of) * tile of icb, HiFi4
inline void mul4_dest_init(uint32_t icb) {
    UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, TO_SRCB>(false, false, icb)));
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, F4, TO_SRCB>(icb, icb, false)));
}

inline void mul4_dest(uint32_t icb, uint32_t itile, uint32_t idst) {
    UNPACK((llk_unpack_A<BroadcastType::NONE, true, TO_SRCB>(icb, itile)));
    MATH((llk_math_eltwise_binary<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, F4, TO_SRCB>(
        icb, icb, idst, true)));
}

// a * column 0 of b, HiFi4
inline void mul4_cols_init(uint32_t a, uint32_t b) {
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL, F4>(a, b, false)));
    UNPACK((llk_unpack_AB_init<BroadcastType::COL>(a, b)));
}

inline void mul4_cols(uint32_t a, uint32_t b, uint32_t ia, uint32_t ib, uint32_t idst) {
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL, BroadcastType::COL, DST_ACCUM_MODE, F4, EltwiseBinaryReuseDestType::NONE>(
        a, b, idst, true)));
    UNPACK((llk_unpack_AB<BroadcastType::COL>(a, b, ia, ib)));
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
    const uint32_t m_rows = get_arg_val<uint32_t>(0);           // tile rows that exist on this core (last row: fewer)
    [[maybe_unused]] volatile uint32_t* const done = reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(1));
    const uint32_t x0 = get_arg_val<uint32_t>(2) * M_MAX * XW;  // first tile of this core's slot in cb_xg
#ifdef EAN_DEBUG
    dbg = reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(3));
#endif
    DataflowBuffer rxe(cb_rxe);
    DataflowBuffer txe(cb_txe);
    DataflowBuffer rx(cb_rx);
    EAN_TS(MATH, 0);

    // ================= part 1: add + norm
    // ---- 1: h1 = h + o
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
    EAN_TS(UNPACK, 1);

    // ---- 2: the diagonal of X X^T per tile row, everything else zeroed
    pack_reconfig_data_format(cb_h1, cb_gm);
    for (uint32_t m0 = 0; m0 < m_rows; m0 += DB) {
        const uint32_t n = m_rows - m0 < DB ? m_rows - m0 : DB;
        mm_init<F4>(cb_h1, cb_h1, 1);
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; j++) {
            for (uint32_t k = 0; k < XW; k++) {
                mm_step<F4>(cb_h1, cb_h1, (m0 + j) * XW + k, (m0 + j) * XW + k, j);
            }
        }
        mul4_dest_init(cb_i);
        for (uint32_t j = 0; j < n; j++) {
            mul4_dest(cb_i, 0, j);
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
    mm_init<F4>(cb_sel, cb_gm, 0);
    tile_regs_acquire();
    for (uint32_t m = 0; m < m_rows; m++) {
        mm_step<F4>(cb_sel, cb_gm, m, m, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(0, cb_own, 0);
    tile_regs_release();
    txe.reserve_back(1);                                        // efn_io.cpp: send it
    txe.push_back(1);
    EAN_TS(PACK, 3);

    // ---- 4: sum over the row's cores, r = rsqrt(mean + eps)
    rxe.wait_front(1);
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
    rxe.pop_front(1);
    sync();
    EAN_TS(UNPACK, 5);

    // ---- 5: r of tile row m as column 0 of tile m
    reconfig_data_format_srcb(cb_sl, cb_i);
    for (uint32_t m0 = 0; m0 < m_rows; m0 += DB) {
        const uint32_t n = m_rows - m0 < DB ? m_rows - m0 : DB;
        if (m0 == 0) {
            mm_init<F4>(cb_i, cb_tv, 1);
        }
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; j++) {
            mm_step<F4>(cb_i, cb_tv, 0, m0 + j, j);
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

    // ---- 6: x = h1 * r, into this core's slot of the row's x buffer
    reconfig_data_format(cb_h1, cb_rc);
    pack_reconfig_data_format(cb_gm, cb_xg);
    mul4_cols_init(cb_h1, cb_rc);
    for (uint32_t m = 0; m < m_rows; m++) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < XW; k++) {
            mul4_cols(cb_h1, cb_rc, m * XW + k, m, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < XW; k++) {
            pack_tile<true>(k, cb_xg, x0 + m * XW + k);
        }
        tile_regs_release();
    }
    EAN_TS(PACK, 7);
    txe.reserve_back(1);                                        // efn_io.cpp: x is in its slot, pass it on
    txe.push_back(1);

#ifdef EF_NOSWAP
    // ================= part 2: fc1, out = x @ W (in0 = x -> SrcB, in1 = weights -> SrcA)
#ifdef EF_GELU_INIT
    EF_GELU_INIT();
#else
    gelu_tanh_tile_init_pack<FAST>();
#endif
    reconfig_data_format(cb_w, cb_xg);
    pack_reconfig_data_format(cb_xg, cb_out);
    matmul_block_init(cb_xg, cb_w, 0, CT, 1, XW);
    for (uint32_t g = 0; g < NG; g++) {
        rx.wait_front(1);
        EAN_TS(UNPACK, 8 + g);
        const uint32_t wl = (WLOC >> (4 * g)) & 15;
        const uint32_t wcb = wl == 0 ? cb_wp : cb_w, wb = wl == 0 ? 0 : (wl - 1) * SLOT_TILES;
        for (uint32_t m = 0; m < m_rows; m++) {
            tile_regs_acquire();
            for (uint32_t s = 0; s < NX; s++) {
#ifdef ENC_EARLY
                // group 0 came with two tokens (efn2_dm.cpp): the first for x slots 0 .. ENC_EARLY - 1, the second
                // for all of x. Only the start of the products on the later slots of tile row 0 waits for it; what
                // is computed, and in which order, is the same.
                if (g == 0 && m == 0 && s == (uint32_t)ENC_EARLY) {
                    rx.wait_front(2);
                    rx.pop_front(1);
                    EAN_TS(UNPACK, 15);
                }
#endif
                matmul_block_k(cb_xg, wcb, (s * M_MAX + m) * XW, wb + s * XW * CT, 0, 0, CT, 1, XW, XW, CT);
            }
            reconfig_data_format_srca(cb_w, cb_b0 + wl);
            matmul_block(cb_one, cb_b0 + wl, 0, 0, 0, 0, CT, 1, 1);
            reconfig_data_format_srca(cb_b0 + wl, cb_w);
            tile_regs_commit();
            pack_sfpu_begin();
#ifdef EF_GELU_BLOCK
            EF_GELU_BLOCK();
#else
            for (uint32_t i = 0; i < CT; i++) {
                gelu_tanh_tile_pack<DST_ACCUM_MODE, FAST>(i);
            }
#endif
            pack_sfpu_end();
            for (uint32_t i = 0; i < CT; i++) {
                pack_tile<true>(i, cb_out, m * NT + g * CT + i);
            }
            tile_regs_release();
        }
        if (g < N_ACK) {
            PACK((done[0] = g + 1));
        }
        rx.pop_front(1);
    }
#else
    // ================= part 2: fc1, out^T = W^T @ x^T (in0 = weights -> SrcB, in1 = x -> SrcA)
#ifdef EF_GELU_INIT
    EF_GELU_INIT();
#else
    gelu_tanh_tile_init_pack<FAST>();
#endif
    reconfig_data_format(cb_xg, cb_w);
    pack_reconfig_data_format(cb_xg, cb_out);
    matmul_block_init(cb_w, cb_xg, 1, 1, CT, KW);
    for (uint32_t g = 0; g < NG; g++) {
        rx.wait_front(1);
        EAN_TS(UNPACK, 8 + g);
        for (uint32_t m = 0; m < m_rows; m++) {
            tile_regs_acquire();
            const uint32_t wl = (WLOC >> (4 * g)) & 15;
            const uint32_t wcb = wl == 0 ? cb_wp : cb_w, wb = wl == 0 ? 0 : (wl - 1) * SLOT_TILES;
            for (uint32_t s = 0; s < NX; s++) {
#ifdef ENC_EARLY
                // group 0 came with two tokens (efn2_dm.cpp): the first for x slots 0 .. ENC_EARLY - 1, the second
                // for all of x. Only the start of the products on the later slots of tile row 0 waits for it; what
                // is computed, and in which order, is the same.
                if (g == 0 && m == 0 && s == (uint32_t)ENC_EARLY) {
                    rx.wait_front(2);
                    rx.pop_front(1);
                    EAN_TS(UNPACK, 15);
                }
#endif
                matmul_block_k(wcb, cb_xg, wb + s * XW, (s * M_MAX + m) * XW, 0, 1, 1, CT, KW, XW, 1);
            }
            matmul_block(wcb, cb_one, wb + KT, 0, 0, 1, 1, CT, KW);
            transpose_dest_init<DST_ACCUM_MODE, true>();
            for (uint32_t i = 0; i < CT; i++) {
                transpose_dest<DST_ACCUM_MODE, true>(i);
            }
            MATH((llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE>(cb_w, cb_xg, 1, 1, CT)));
            tile_regs_commit();
            pack_sfpu_begin();
#ifdef EF_GELU_BLOCK
            EF_GELU_BLOCK();
#else
            for (uint32_t i = 0; i < CT; i++) {
                gelu_tanh_tile_pack<DST_ACCUM_MODE, FAST>(i);
            }
#endif
            pack_sfpu_end();
            for (uint32_t i = 0; i < CT; i++) {
                pack_tile<true>(i, cb_out, m * NT + g * CT + i);
            }
            tile_regs_release();
        }
        if (g < N_ACK) {
            PACK((done[0] = g + 1));
        }
        rx.pop_front(1);
    }
#endif
    EAN_TS(UNPACK, 12);                                         // each thread's last statement
    EAN_TS(MATH, 13);
    EAN_TS(PACK, 14);
}
