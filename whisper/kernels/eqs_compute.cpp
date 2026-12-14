// Encoder Q/K/V linear for our attention program (enc_sdpa.py, kernels/esd_compute.cpp): eq_compute.cpp with the
// groups in the order V, K, Q, and every tile packed where the attention kernel reads it. Core (cx, cy) computes the
// heads 2cx, 2cx + 1 (h = 0, 1) for its tile rows k0 .. k0 + m_rows - 1.
//   K -> cb_ka, this core's copy of the column's key arena: tile (h, c, k) at (2h + c) * KT + k   (c: 2 tile columns)
//   V -> cb_va, the value arena: 5 tiles per key tile row k: [v head 0 (2) | ones | v head 1 (2)], tile (h, k, c) at
//        5k + 3h + c, every value rounded to 5 significant bits (what one multiplier pass reads of in1: the
//        attention's P @ V is then exact in one pass). The ones (sum of the weights; the attention reads the tiles
//        5k + 2h .. 5k + 2h + 2 of head h) are packed here once per call before the first group: the pack thread
//        has nothing to do until x and the first weights have arrived
//   Q -> cb_q: tile (h, m, c) at (h * M_MAX + m) * 2 + c
// eqs_io.cpp sends this core's K and V tiles to the other cores of the column when a group is complete (a token per
// sub-block in cb_tok).
#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/operations/matmul/device/kernels/compute/bmm_fused_activation.hpp"

#if defined(TRISC_MATH) || defined(TRISC_PACK)
namespace ckernel::sfpu::eq {
// NT consecutive DEST tiles: every value rounded to 5 significant bits (to nearest, halves away from zero).
// One slot = 4 rows x 8 columns, 32 slots per tile.
template <int NT>
inline void r5_tiles() {
    sfpi::vInt rnd = 0x40000;
    sfpi::vInt msk = static_cast<int>(0xFFF80000u);
    for (int s = 0; s < 32 * NT; s++) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::vInt b = v.get();                                 // the float's bits
        b = (b + rnd) & msk;
        sfpi::vFloat o = b.get();
        sfpi::dst_reg[0] = o;
        sfpi::dst_reg++;
    }
}

// DEST tile 0 = ones; tile 1 = ones in the rows 0 .. 31 - PAD, zero below (PAD = 0, 4, 8, 12 padding rows of the
// last key tile). Slots 6, 7 of a face are its rows 12-15; faces 2 and 3 (slots 16.., 24..) are the tile's rows 16-31.
template <int PAD>
inline void ones2() {
    sfpi::vFloat one = 1.0f;
    sfpi::vFloat zero = 0.0f;
#pragma GCC unroll 32
    for (int s = 0; s < 32; s++) {
        sfpi::dst_reg[s] = one;
    }
#pragma GCC unroll 32
    for (int s = 0; s < 32; s++) {
        if ((s >= 16) && ((s & 7) >= 8 - PAD / 2)) {
            sfpi::dst_reg[32 + s] = zero;
        } else {
            sfpi::dst_reg[32 + s] = one;
        }
    }
}

inline void init() { math::reset_counters(p_setrwc::SET_ABD_F); }
}  // namespace ckernel::sfpu::eq
#endif

namespace {
constexpr uint32_t cb_xg = get_named_compile_time_arg_val("cb_xg");
constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
constexpr uint32_t cb_b0 = get_named_compile_time_arg_val("cb_b0");
constexpr uint32_t cb_one = get_named_compile_time_arg_val("cb_one");
constexpr uint32_t cb_q = get_named_compile_time_arg_val("cb_q");
constexpr uint32_t cb_ka = get_named_compile_time_arg_val("cb_ka");
constexpr uint32_t cb_va = get_named_compile_time_arg_val("cb_va");
constexpr uint32_t cb_rx = get_named_compile_time_arg_val("cb_rx");
constexpr uint32_t cb_tok = get_named_compile_time_arg_val("cb_tok");
constexpr uint32_t M_MAX = get_named_compile_time_arg_val("m_max");        // tile rows of a shard (5)
constexpr uint32_t XW = get_named_compile_time_arg_val("xw");              // inner tiles per x slot (4)
constexpr uint32_t NX = get_named_compile_time_arg_val("nx");              // x slots (10)
constexpr uint32_t CT = get_named_compile_time_arg_val("ct");              // output columns per group (4)
constexpr uint32_t NG = get_named_compile_time_arg_val("ng");              // groups (3: v, k, q)
// the slot of weight group g: nibble g of wloc; 0 = cb_wp (the slot that outlives the programs, enc_lane.h),
// i = slot i - 1 of cb_w; its bias tiles: cb_b0 + that nibble
constexpr uint32_t WLOC = get_named_compile_time_arg_val("wloc");
constexpr uint32_t cb_wp = get_named_compile_time_arg_val("cb_wp");
constexpr uint32_t N_ACK = get_named_compile_time_arg_val("n_ack");        // groups whose end the data movement waits for
constexpr uint32_t SLOT_TILES = get_named_compile_time_arg_val("slot_tiles");   // 8-bit tiles per weight slot (168)
constexpr uint32_t KT = get_named_compile_time_arg_val("kt");              // key tile rows (47)
constexpr uint32_t PAD = get_named_compile_time_arg_val("pad");            // padding rows of the last key tile
}  // namespace

#ifdef EQ_DEBUG
// debug only: wall-clock stamps of the unpack thread into words of the data movement's stamp area (enc_qkv.py ticks)
volatile uint32_t* eq_dbg;
#define EQ_TS(i) UNPACK((eq_dbg[i] = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L)[0]))
#else
#define EQ_TS(i)
#endif

void kernel_main() {
    const uint32_t m_rows = get_arg_val<uint32_t>(0);           // tile rows that exist on this core (last row: fewer)
    [[maybe_unused]] volatile uint32_t* const done = reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(1));
    const uint32_t k0 = get_arg_val<uint32_t>(2);               // this core's first key tile row
#ifdef EQ_DEBUG
    eq_dbg = done + EQ_DEBUG;                                   // (EQ_DEBUG = (T_DBG - T_DONE) / 4)
#endif
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_xg, cb_w, cb_q);
    matmul_block_init(cb_xg, cb_w, 0, CT, 1, XW);
    DataflowBuffer rx(cb_rx);
    DataflowBuffer tok(cb_tok);

    PACK((llk_math_eltwise_unary_sfpu_init<SfpuType::gelu_tanh>(ckernel::sfpu::eq::init)));

    // ---- the ones of the value arena (written and packed by the pack thread)
    tile_regs_acquire();
    tile_regs_commit();
    pack_sfpu_begin();
    PACK(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, eq::ones2, (PAD), 0, VectorMode::None));
    pack_sfpu_end();
    for (uint32_t k = 0; k < KT; k++) {
        pack_tile<true>(k == KT - 1 ? 1 : 0, cb_va, k * 5 + 2);
    }
    tile_regs_release();

    for (uint32_t g = 0; g < NG; g++) {
        rx.wait_front(1);
#ifdef EQ_DEBUG
        if (g < 2) {
            EQ_TS(g == 0 ? 29 : 31);                            // the unpacker starts group 0 / group 1
        }
#endif
        const uint32_t wl = (WLOC >> (4 * g)) & 15;
        const uint32_t wcb = wl == 0 ? cb_wp : cb_w, wb = wl == 0 ? 0 : (wl - 1) * SLOT_TILES;
        for (uint32_t m = 0; m < m_rows; m++) {
            tile_regs_acquire();
            for (uint32_t s = 0; s < NX; s++) {
#ifdef ENC_EARLY
                // group 0 came with two tokens (eqs2_dm.cpp): the first for x slots 0 .. ENC_EARLY - 1, the second
                // for all of x. Only the start of the products on the later slots of tile row 0 waits for it; what
                // is computed, and in which order, is the same.
                if (g == 0 && m == 0 && s == (uint32_t)ENC_EARLY) {
                    rx.wait_front(2);
                    rx.pop_front(1);
                }
#endif
                // x slot s holds inner tiles 4s..4s+3 of every row; the weights of inner tile k are CT tiles apart
                matmul_block_k(cb_xg, wcb, (s * M_MAX + m) * XW, wb + s * XW * CT, 0, 0, CT, 1, XW, XW, CT);
            }
            reconfig_data_format_srca(cb_w, cb_b0 + wl);
            matmul_block(cb_one, cb_b0 + wl, 0, 0, 0, 0, CT, 1, 1);
            reconfig_data_format_srca(cb_b0 + wl, cb_w);
            tile_regs_commit();
            if (g == 0) {
                pack_sfpu_begin();
                PACK(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, eq::r5_tiles, (CT), 0, VectorMode::None));
                pack_sfpu_end();
            } else {
                tile_regs_wait();
            }
            const uint32_t k = k0 + m;
            for (uint32_t i = 0; i < CT; i++) {                 // i = 2h + c
                const uint32_t h = i >> 1, c = i & 1;
                if (g == 0) {
                    pack_tile<true>(i, cb_va, k * 5 + 3 * h + c);
                } else if (g == 1) {
                    pack_tile<true>(i, cb_ka, i * KT + k);
                } else {
                    pack_tile<true>(i, cb_q, (h * M_MAX + m) * 2 + c);
                }
            }
            tile_regs_release();
            tok.reserve_back(1);                                // eqs_io.cpp: this sub-block is in L1
            tok.push_back(1);
        }
        if (g < N_ACK) {
            PACK((done[0] = g + 1));
        }
        rx.pop_front(1);
    }
}
