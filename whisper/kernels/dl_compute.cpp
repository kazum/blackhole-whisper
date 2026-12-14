// One token through a whole decoder layer on one core of the layer's ring (20 cores, weights resident in SRAM).
// One launch replaces the nine launches (qkv, self attention, out, cross q, cross attention, out, fc1, fc2 x2).
//
// Vectors are dense (2 bytes per value) and are read as 1x32 tiles: in0 of every matmul is a gather buffer that the
// data movement kernels of the ring fill by multicast (dl_io.cpp):
//   cb_gs  the stream (1280 values) of the whole ring           cb_ga  attention output of all heads (1280)
//   cb_gh  the hidden vector of the feed forward (5120: first halves of every core's 256, then the second halves)
//   cb_os  this core's own 64 values of the stream (residual)   cb_ox  this core's output of a "norm + matmul" stage
// Stages (each waits for a token on cb_rx = its gather buffer is complete, and ends with a token on cb_tx):
//   [E]  os = token embedding + position embedding (first layer)
//   S0   ox = LN(gs) @ Wqkv + b      -> to the head's attention core
//   S1   os += ga @ Wo + b           -> broadcast
//   S2   ox = LN(gs) @ Wcq + b       -> to the attention core
//   S3   os += ga @ Wco + b          -> broadcast
//   S4   ox = GELU(LN(gs) @ Wfc1 + b) -> broadcast
//   S5   os += gh @ Wfc2 + b         -> broadcast (to the next layer's ring)
//   [F]  y = LN(os) * gamma + beta   (last layer; 32x32 tiles for the vocabulary matmul)
// LN: the weights are stored with the row mean removed, so only r = rsqrt(var + eps) is applied; var comes from
// sum(x^2) = x @ x^T (1x32 tiles on both sides, the second transposed) and sum(x) = x @ ones.
// DL_LNP: every core computes the two sums over its own 64 new stream values when it produces them (4 inner steps,
// cb_ps); they travel with the tag of the broadcast: sender k's 16-byte slot is [sum x^2, sum x, tag, 0], and the 20
// slots are read as three float32 1x32 tiles (cb_st). A norm multiplies them with two selector tiles (ones at
// elements 4k / 4k + 1, 6 inner steps) instead of running 80 steps over the gathered stream on every core.
#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/operations/matmul/device/kernels/compute/bmm_fused_activation.hpp"
#include "gelu_p8.h"

// SFPU extent. A vector of the step is row 0 of its tiles: 2 iterations per upper face (rows 0-3) instead of the
// 8 of the API's default; the scalars of the layer norm are at [0, 0]: one iteration on face 0. DL_SFPU_FULL=1: the
// extents before 2026-12-12 (same bits).
#ifdef DL_SFPU_FULL
#define ROW_IT 8
#define ONE_IT 8
#define ONE_VM VectorMode::R
#else
#define ROW_IT 2
#define ONE_IT 1
#define ONE_VM VectorMode::None
#endif

#ifndef GELU_ITER
#define GELU_ITER 2   // SFPU iterations per face: 2 covers rows 0-3
#endif

namespace {
constexpr uint32_t cb_gs = get_named_compile_time_arg_val("cb_gs");
constexpr uint32_t cb_ga = get_named_compile_time_arg_val("cb_ga");
constexpr uint32_t cb_gh = get_named_compile_time_arg_val("cb_gh");
constexpr uint32_t cb_os = get_named_compile_time_arg_val("cb_os");
constexpr uint32_t cb_ox = get_named_compile_time_arg_val("cb_ox");
constexpr uint32_t cb_one = get_named_compile_time_arg_val("cb_one");      // 1.0 at [0,0]
constexpr uint32_t cb_ones = get_named_compile_time_arg_val("cb_ones");    // a tile of ones (bfloat16)
constexpr uint32_t cb_i = get_named_compile_time_arg_val("cb_i");          // identity tile (8-bit)
constexpr uint32_t cb_r = get_named_compile_time_arg_val("cb_r");          // 2 float32 1x32 tiles
constexpr uint32_t cb_rx = get_named_compile_time_arg_val("cb_rx");
constexpr uint32_t cb_tx = get_named_compile_time_arg_val("cb_tx");
constexpr uint32_t cb_wqkv = get_named_compile_time_arg_val("cb_wqkv");
constexpr uint32_t cb_wo = get_named_compile_time_arg_val("cb_wo");
constexpr uint32_t cb_wcq = get_named_compile_time_arg_val("cb_wcq");
constexpr uint32_t cb_wco = get_named_compile_time_arg_val("cb_wco");
constexpr uint32_t cb_wfc1 = get_named_compile_time_arg_val("cb_wfc1");
constexpr uint32_t cb_wfc2a = get_named_compile_time_arg_val("cb_wfc2a");
constexpr uint32_t cb_wfc2b = get_named_compile_time_arg_val("cb_wfc2b");
constexpr uint32_t cb_bqkv = get_named_compile_time_arg_val("cb_bqkv");
constexpr uint32_t cb_bo = get_named_compile_time_arg_val("cb_bo");
constexpr uint32_t cb_bcq = get_named_compile_time_arg_val("cb_bcq");
constexpr uint32_t cb_bco = get_named_compile_time_arg_val("cb_bco");
constexpr uint32_t cb_bfc1 = get_named_compile_time_arg_val("cb_bfc1");
constexpr uint32_t cb_bfc2 = get_named_compile_time_arg_val("cb_bfc2");
constexpr uint32_t cb_y = get_named_compile_time_arg_val("cb_y");
constexpr uint32_t cb_gamma = get_named_compile_time_arg_val("cb_gamma");
constexpr uint32_t cb_beta = get_named_compile_time_arg_val("cb_beta");
constexpr uint32_t cb_e = get_named_compile_time_arg_val("cb_e");
#ifdef DL_LNP
constexpr uint32_t cb_ps = get_named_compile_time_arg_val("cb_ps");        // out: 2 float32 1x32 tiles, [0] of each = own partial sum
constexpr uint32_t cb_st = get_named_compile_time_arg_val("cb_st");        // in0: 3 float32 1x32 tiles, the ring's 20 tag slots
constexpr uint32_t cb_sa = get_named_compile_time_arg_val("cb_sa");        // in1: bfloat16 1x32, ones at elements 4k
constexpr uint32_t cb_sb = get_named_compile_time_arg_val("cb_sb");        // in1: bfloat16 1x32, ones at elements 4k + 1
#ifndef DL_LNP_PFID
#define DL_LNP_PFID HiFi4                                                  // fidelity of the partial sums' products
#endif
#endif
constexpr uint32_t inv_n_bits = get_named_compile_time_arg_val("ln_inv_n");
constexpr uint32_t eps_bits = get_named_compile_time_arg_val("ln_eps");
constexpr uint32_t KS = 40;     // tiles of the stream / of the attention output
constexpr uint32_t KH = 80;     // tiles of one half of the hidden vector
constexpr uint32_t N_PG_H = 20;  // (DL_PROG: pieces of the first half of h)

// SrcA (in1) is 8-bit for the weights and the identity, bfloat16 for everything else
inline void srca_bf16() { reconfig_data_format_srca(cb_wqkv, cb_ones); }
inline void srca_bfp8() { reconfig_data_format_srca(cb_ones, cb_wqkv); }

// DST tiles 0..n-1 -> tiles 0..n-1 of a resident output buffer (nothing is pushed: its write pointer stays)
inline void pack_at(uint32_t cb, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        pack_tile<true>(i, cb, i);
    }
}

// DST[idst] += tile i0 of in0, exactly: in0 @ identity with all four fidelity phases. At HiFi2 the multiplier sees
// only the upper bits of in0's significand - fine for x @ W, but it would shorten the stream at every residual
// addition. Whatever is added after exact_init in the same section uses the same four-phase setting.
inline void exact_init(uint32_t in0) {
    UNPACK((llk_unpack_AB_matmul_init(in0, cb_i, 0, 1, 1, 1)));
    MATH((llk_math_matmul_init<MathFidelity::HiFi4, MM_THROTTLE>(in0, cb_i, 0, 1, 1)));
}

inline void exact_add(uint32_t in0, uint32_t i0, uint32_t idst) {
    UNPACK((llk_unpack_AB_matmul(in0, cb_i, i0, 0, 1, 1, 1)));
    MATH((llk_math_matmul<MathFidelity::HiFi4, MM_THROTTLE>(idst, 1, 1)));
}

// x @ W with one math MOP per K step (over its ct weight tiles) instead of one per weight tile: same bits,
// 20.1 instead of 22.3 cycles per weight tile at HiFi2 (dstep_probe.py). The LLK builds this "row MOP" for full
// tiles only; with a 1x32 in0 the second MVMUL of a phase has to return DEST to the tile's base (cr) instead of
// the block's (clr), which is all that ADDR_MOD_4 is changed for. Everything between rm_init and the next
// *_init must go through rm_k with the same ct.
#ifndef DL_ROW_MOP
#define DL_ROW_MOP 1
#endif
// DL_MM_LOFI: weight matmuls with ONE multiplier pass. The pass reads 5 significant bits of in1, so the host stores
// those weights rounded to 5 bits, and the bias that is added through the same MOP (ln_mm) as two terms of at most
// 5 bits in rows 0 and 1 of its tiles (cb_one then has ones in columns 0 and 1; the sum of the terms is the bfloat16
// bias of the two-pass program). Everything else in this kernel names its fidelity itself or follows an exact_init.
//   1: the stages with 6 and 8 output tiles (q/k/v and fc1): 20.7 -> 17.2 cycles per weight tile. The stages with 2
//      output tiles are bound by the unpacker (one 1x32 in0 tile per two weight tiles, 21.5 cycles per weight tile
//      with one pass or two) and keep their two passes and their 8-bit weights.
//   2: all six matmuls.
#ifndef DL_MM_LOFI
#define DL_MM_LOFI 0
#endif
#if DL_MM_LOFI && !DL_ROW_MOP
#error "DL_MM_LOFI needs DL_ROW_MOP"
#endif
#ifdef DL_S192
bool dl_gs3 = false;          // fused.py DL_S192: this core's cb_gs holds 192-byte slots (ring cores, not helpers)
#endif
#if ((defined(DA_TAGW) && DA_TAGW >= 2) || defined(DL_S192)) && !DL_ROW_MOP
#error "DA_TAGW >= 2 needs DL_ROW_MOP (cb_ga's tile index map is in rm_k)"
#endif
#if defined(DA_TAGW) && DA_TAGW == 7
// fused.py DA_TAGW=7: the data movement kernel checks the slots' four tags and publishes 32 kind + (slots checked) in
// one word (dl_io.cpp verify_a); the unpack thread waits for slot c to be counted before it unpacks the slot. Values
// of the receive before (or 0 / the previous program's last value) are outside 32 kind + 1 .. 32 kind + 20.
constexpr uint32_t ga_vw_rel = get_named_compile_time_arg_val("ga_vw_rel");       // tag_a - runtime arg 0 (dbg), mod 2^32
uint32_t dl_ga_kind = 0;
#endif
#if defined(DA_TAGW) && DA_TAGW == 6
// fused.py DA_TAGW=6: the unpack thread is the only reader of cb_ga's slots and checks them itself. Slot c's four tags
// (word 0 of the units at 128, 144, 160, 176: the last unit of each of the receiving NIU's four write streams) must all
// hold the message number of this receive before the unpack of slot c's first tile is issued; a tag that holds it keeps
// it until the next result for that slot, which is sent only after this stage has ended. dl_ga_kind: the number this
// receive waits for (acc_mm), 0 = no check (other in0).
constexpr uint32_t gat_tag_rel = get_named_compile_time_arg_val("gat_tag_rel");   // gat + 128 - runtime arg 0 (dbg)
uint32_t dl_ga_kind = 0;
#endif
#ifdef DL_PROG
// fused.py DL_PROG: the data movement kernel counts the pieces of the gather in use whose tags it has seen, as 64 id +
// count in one word (dl_io.cpp prog_tags); the unpack thread unpacks piece c only after it has read a value in
// 64 id + c + 1 .. 64 id + 40 there. dl_pg_cb: the gathered in0 of the current stage (0xFFFF: none), dl_pg_base = 64 id.
#if !(defined(DA_TAGW) && DA_TAGW >= 2) || defined(DL_S192)
#error "DL_PROG needs DA_TAGW >= 2 and not DL_S192"
#endif
constexpr uint32_t pg_vw_rel = get_named_compile_time_arg_val("pg_vw_rel");       // tag_a + 16 - runtime arg 0, mod 2^32
uint32_t dl_pg_cb = 0xFFFF, dl_pg_base = 0;
// K tile j of the gathered in0 -> its piece (sender order of the checks)
inline uint32_t pg_piece(uint32_t in0, uint32_t j) {
    if (in0 == cb_gs) {
        return j >> 1;                                               // 2 tiles (128 B) per sender
    }
#ifdef DL_W40
    return j < KH ? j >> 2 : N_PG_H + ((j - KH) >> 2);               // h: 4 tiles per sender; then the helpers' h2
#else
    return j < KH ? j >> 2 : (j - KH) >> 2;                          // h: both halves of sender j under one tag
#endif
}
#define PG_SET(cb, base) UNPACK((dl_pg_cb = (cb), dl_pg_base = (base)))
#else
#define PG_SET(cb, base)
#endif
constexpr bool LOFI_WIDE = DL_MM_LOFI >= 1;
constexpr bool LOFI_NARROW = DL_MM_LOFI >= 2;
template <bool ONE_PASS>
inline void rm_init(uint32_t in0, uint32_t in1, uint32_t ct, uint32_t kt) {
#if DL_ROW_MOP
    state_configure(in1, in0, __builtin_LINE());
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0, ct, 1, kt)));
    MATH((llk_math_matmul_init<ONE_PASS ? MathFidelity::LoFi : MATH_FIDELITY, MM_THROTTLE, true>(in0, in1, 0, ct, 1)));
    MATH((ckernel::addr_mod_t{
              .srca = {.incr = 16, .clr = 0, .cr = 0},
              .srcb = {.incr = 16, .clr = 0, .cr = 0},
              .dest = {.incr = 0, .clr = 0, .cr = 1},
          }
              .set(ckernel::ADDR_MOD_4)));
#else
    matmul_block_init(in0, in1, 0, ct, 1, kt);
#endif
}

// k_steps inner steps into DEST tiles 0..ct-1: step k = in0 tile i0 + k times the ct in1 tiles at i1 + k * stride
template <bool ONE_PASS>
inline void rm_k(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t ct, uint32_t kt, uint32_t k_steps, uint32_t stride) {
#if DL_ROW_MOP
#if (defined(DA_TAGW) && DA_TAGW >= 2) || defined(DL_S192)
    // fused.py DA_TAGW=2 / 3: cb_ga holds 192-byte slots [tile 0 | tile 1 | tags]: K tile j is page j + j / 2
    // (DL_S192: cb_gs too, on the ring cores)
    UNPACK(({
#if defined(DA_TAGW) && DA_TAGW >= 2
        bool ga = in0 == cb_ga;
#else
        bool ga = false;
#endif
#if defined(DA_TAGW) && DA_TAGW == 6
        const uint32_t kind = ga ? dl_ga_kind : 0;
        volatile uint32_t* const tags = reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(0) + gat_tag_rel);
#endif
#ifdef DL_PROG
        const bool pg = in0 == dl_pg_cb;
        const uint32_t pgb = dl_pg_base;
        volatile uint32_t* const pgw = reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(0) + pg_vw_rel);
        uint32_t pok = 0;                                            // pieces counted
#endif
#if defined(DA_TAGW) && DA_TAGW == 7
        const uint32_t kind = ga ? dl_ga_kind : 0;
        volatile uint32_t* const vw = reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(0) + ga_vw_rel);
        uint32_t ok = 0;                                             // slots counted (checked by the data movement kernel)
#endif
#ifdef DL_S192
        ga = ga || (in0 == cb_gs && dl_gs3);
#endif
        for (uint32_t k = 0; k < k_steps; k++) {
            const uint32_t j = i0 + k;
#ifdef DL_PROG
            if (pg) {
                const uint32_t c = pg_piece(in0, j);
                while (pok <= c) {
                    pok = pgw[0] - pgb;                              // (unsigned: a smaller value wraps above 40)
                    if (pok > 40) {
                        pok = 0;
                    }
                }
            }
#endif
#if defined(DA_TAGW) && DA_TAGW == 7
            if (kind) {
                const uint32_t c = j >> 1;
                while (ok <= c) {
                    ok = vw[0] - 32 * kind;                          // (unsigned: a smaller value wraps above 20)
                    if (ok > 20) {
                        ok = 0;
                    }
                }
            }
#endif
#if defined(DA_TAGW) && DA_TAGW == 6
            if (kind && !(j & 1)) {
                volatile uint32_t* const t = tags + (j >> 1) * 48;
                while (t[12] != kind) {
                }
                while (t[0] != kind) {
                }
                while (t[4] != kind) {
                }
                while (t[8] != kind) {
                }
            }
#endif
            llk_unpack_AB_matmul(in0, in1, ga ? j + (j >> 1) : j, i1 + k * stride, ct, 1, kt);
        }
    }));
#else
    UNPACK(({
        for (uint32_t k = 0; k < k_steps; k++) {
            llk_unpack_AB_matmul(in0, in1, i0 + k, i1 + k * stride, ct, 1, kt);
        }
    }));
#endif
    MATH((llk_math_matmul<ONE_PASS ? MathFidelity::LoFi : MATH_FIDELITY, MM_THROTTLE, true>(0, ct, 1, k_steps)));
#else
    matmul_block_k(in0, in1, i0, i1, 0, 0, ct, 1, kt, k_steps, stride);
#endif
}

// DL_BSEL (fused.py DL_BIAS5): the biases are rows of a packed strip (each CB starts at a tile, the part in row
// sel_*); the in0 of each bias product is a 1x32 selector tile with 1.0 at element sel_* (cb_sel: selector k at
// byte 64 k) instead of the 1.0 tile, so its row 0 is that row of the bias tiles. Otherwise as before.
#ifdef DL_BSEL
constexpr uint32_t cb_sel = get_named_compile_time_arg_val("cb_sel");
constexpr uint32_t sel_qkv = get_named_compile_time_arg_val("sel_qkv");
constexpr uint32_t sel_qkv_h = get_named_compile_time_arg_val("sel_qkv_h");
constexpr uint32_t sel_fc1 = get_named_compile_time_arg_val("sel_fc1");
constexpr uint32_t sel_fc1_h = get_named_compile_time_arg_val("sel_fc1_h");
constexpr uint32_t sel_o = get_named_compile_time_arg_val("sel_o");
constexpr uint32_t sel_cq = get_named_compile_time_arg_val("sel_cq");
constexpr uint32_t sel_co = get_named_compile_time_arg_val("sel_co");
constexpr uint32_t sel_fc2 = get_named_compile_time_arg_val("sel_fc2");
constexpr uint32_t sel_gamma = get_named_compile_time_arg_val("sel_gamma");
constexpr uint32_t sel_beta = get_named_compile_time_arg_val("sel_beta");
#define BSEL_ARG , uint32_t sel
#define BSEL(k) , (k)
#define B_IN0 cb_sel
#define B_I0 sel
#define G_I0 sel_gamma
#define BE_I0 sel_beta
#else
#define BSEL_ARG
#define BSEL(k)
#define B_IN0 cb_one
#define B_I0 0
#define G_I0 0
#define BE_I0 0
#endif

// DL_DEBUG: wall-clock samples of the three threads, each after its part of the Tensix pipeline has drained
// (words 32.. of the debug area: pack thread, 64..: math thread, 96..: unpack thread; 32 each)
#ifdef DL_DEBUG
// helper cores (DL_W40 / DL_W40Q, kernels/dl_io.cpp): a compact layout in 320 bytes (fused.DL["hdbg"]): words 0-3 the
// norm statistics, 4..15 the data movement kernel's ticks, 16.. / 24.. / 32..: pack / math / unpack thread, 8 each
// stats cores (DL_LNS, role 2; fused.DL["sdbg"]): 0..7 data movement, 8.. / 12.. / 16..: pack / math / unpack, 4 each
uint32_t dl_helper_role = 0;
#define DL_TS_(base, hbase, sbase)                                                                            \
    {                                                                                                         \
        static uint32_t n = 0;                                                                                \
        ckernel::tensix_sync();                                                                               \
        if (n < (dl_helper_role == 2 ? 4u : dl_helper_role ? 8u : 32u)) {                                     \
            reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(0))[(dl_helper_role == 2 ? (sbase) : dl_helper_role ? (hbase) : (base)) + n++] = \
                *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);                          \
        }                                                                                                     \
    }
inline void pk_ts() { PACK(DL_TS_(32, 16, 8)); }
inline void ma_ts() { MATH(DL_TS_(64, 24, 12)); }
inline void un_ts() { UNPACK(DL_TS_(96, 32, 16)); }
#else
inline void pk_ts() {}
inline void ma_ts() {}
inline void un_ts() {}
#endif

inline void stage_begin() {
    DataflowBuffer rx(cb_rx);
    rx.wait_front(1);
    un_ts();
}

inline void stage_end() {
    DataflowBuffer rx(cb_rx);
    DataflowBuffer tx(cb_tx);
    tx.reserve_back(1);
    tx.push_back(1);
    rx.pop_front(1);
}

#ifdef DL_LNP
// one inner step with a fidelity of its own (as exact_add, for any in1)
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

// cb_ps <- sum(x^2), sum(x) over the two tiles just packed into cb_os (the values the ring will read)
__attribute__((noinline)) void emit_partials() {
    DataflowBuffer r_dfb(cb_r);
    r_dfb.reserve_back(2);                                           // pack thread: cb_os is written ...
    r_dfb.push_back(2);
    r_dfb.wait_front(2);                                             // ... before the unpacker reads it
    r_dfb.pop_front(2);
    reconfig_data_format_srca(cb_wqkv, cb_os);                       // x^T: bfloat16, 1x32
    fid_init<MathFidelity::DL_LNP_PFID>(cb_os, cb_os, 1);
    tile_regs_acquire();
    fid_step<MathFidelity::DL_LNP_PFID>(cb_os, cb_os, 0, 0, 0);
    fid_step<MathFidelity::DL_LNP_PFID>(cb_os, cb_os, 1, 1, 0);      // DST0[0,0] = sum x^2
    reconfig_data_format_srca(cb_os, cb_ones);
    fid_step<MathFidelity::DL_LNP_PFID>(cb_os, cb_ones, 0, 0, 1);
    fid_step<MathFidelity::DL_LNP_PFID>(cb_os, cb_ones, 1, 0, 1);    // DST1[0,0] = sum x
    ma_ts();
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_ox, cb_ps);
    pack_tile<true>(0, cb_ps, 0);
    pack_tile<true>(1, cb_ps, 1);
    pk_ts();
    pack_reconfig_data_format(cb_ps, cb_ox);
    tile_regs_release();
    srca_bfp8();
}
#endif

// r = rsqrt(var(gs) + eps) in word 0 of cb_r's first tile, mean(gs) in word 0 of its second (pushed)
__attribute__((noinline)) void stats_pack() {
    DataflowBuffer r_dfb(cb_r);
#ifdef DL_LNP
    // the ring's tag slots (float32; the tags themselves are back at zero) @ selector^T, all four fidelity phases:
    // in0 is used in full
    reconfig_data_format_srcb(cb_gs, cb_st);
    reconfig_data_format_srca(cb_wqkv, cb_sa);
    fid_init<MathFidelity::HiFi4>(cb_st, cb_sa, 1);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 3; t++) {
        fid_step<MathFidelity::HiFi4>(cb_st, cb_sa, t, 0, 0);        // DST0[0,0] = sum x^2
    }
    for (uint32_t t = 0; t < 3; t++) {
        fid_step<MathFidelity::HiFi4>(cb_st, cb_sb, t, 0, 1);        // DST1[0,0] = sum x
    }
    reconfig_data_format_srcb(cb_st, cb_gs);
    reconfig_data_format_srca(cb_sa, cb_ones);
#else
    // SrcA is configured for the tile shape of the operand named here: 1x32 for x^T (with the 32x32 setting only
    // half of the squares are summed), 32x32 for the tile of ones
    reconfig_data_format_srca(cb_wqkv, cb_gs);
    matmul_block_init(cb_gs, cb_gs, 1, 1, 1, KS);
    tile_regs_acquire();
    matmul_block_k(cb_gs, cb_gs, 0, 0, 0, 1, 1, 1, KS, KS, 1);       // DST0[0,0] = sum x^2
    reconfig_data_format_srca(cb_gs, cb_ones);
    matmul_block_k(cb_gs, cb_ones, 0, 0, 1, 1, 1, 1, KS, KS, 0);     // DST1[0,0] = sum x
#endif
    // (the values are at [0, 0]: one SFPU iteration each)
    binop_with_scalar_tile_init();
    mul_unary_tile<DST_ACCUM_MODE, ONE_IT>(1, inv_n_bits, ONE_VM);                                        // mean
    mul_unary_tile<DST_ACCUM_MODE, ONE_IT>(0, inv_n_bits, ONE_VM);                                        // mean of squares
    mul_binary_tile_init();
    mul_binary_tile<DST_ACCUM_MODE, ONE_IT>(1, 1, 2, ONE_VM);                                             // mean^2
    sub_binary_tile_init();
    sub_binary_tile<ckernel::DstRoundingMode::Default, DST_ACCUM_MODE, ONE_IT>(0, 2, 0, ONE_VM);          // variance
    binop_with_scalar_tile_init();
    add_unary_tile<DST_ACCUM_MODE, ONE_IT>(0, eps_bits, ONE_VM);
    rsqrt_tile_init();
    rsqrt_tile<RsqrtMode::Default, DST_ACCUM_MODE, ONE_IT>(0, ONE_VM);
    ma_ts();
    tile_regs_commit();
    r_dfb.reserve_back(2);
    tile_regs_wait();
    pack_reconfig_data_format(cb_ox, cb_r);
    pack_block(0, cb_r, 2);
    pk_ts();
    pack_reconfig_data_format(cb_r, cb_ox);
    tile_regs_release();
    r_dfb.push_back(2);
}

#ifdef DL_DEBUG
uint32_t dl_n_stats = 0;     // the norms of this launch, in order
#endif

// the same, read back. Returns r.
__attribute__((noinline)) uint32_t ln_stats(uint32_t* mean_bits) {
    stats_pack();
    DataflowBuffer r_dfb(cb_r);
    r_dfb.wait_front(2);
    const uint32_t r_bits = read_tile_value(cb_r, 0, 0);
    *mean_bits = read_tile_value(cb_r, 1, 0);
    r_dfb.pop_front(2);
    un_ts();
    srca_bfp8();
#ifdef DL_DEBUG
    // the statistics of the norms of this launch, in order, behind the scratch words of the data movement kernel
    UNPACK((reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(0))[2 * dl_n_stats] = r_bits));
    UNPACK((reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(0))[2 * dl_n_stats + 1] = *mean_bits));
    dl_n_stats++;
#endif
    return r_bits;
}

#ifdef DL_LNS
// DL_LNS (fused.py): r of the k-th norm of this launch from a stats core, [r, mean] in word pair k of the r inbox
// (runtime arg 2; k = 0 q/k/v, 1 cross q, 2 fc1). Math thread, after the matmul is issued: waits for r (never 0) and clears it.
// DL_RVALID (fused.py): the word pair is [r, mean, -, valid], one 16-byte write; wait for word 3 (set by the stats
// core), then read r, and clear word 3 (r = +0, e.g. after an overflowed variance, is then taken as the local path would).
inline uint32_t remote_r(uint32_t k) {
    uint32_t r_bits = 0;
    MATH(({
        volatile uint32_t* const w = reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(2) + 16 * k);
#ifdef DL_RVALID
        while (w[3] == 0) {
        }
        r_bits = w[0];
#else
        do {
            r_bits = w[0];
        } while (r_bits == 0);
#endif
#ifdef DL_DEBUG
        reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(0))[2 * dl_n_stats] = r_bits;
        reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(0))[2 * dl_n_stats + 1] = w[1];
#endif
#ifdef DL_RVALID
        w[3] = 0;
#else
        w[0] = 0;
#endif
    }));
#ifdef DL_DEBUG
    dl_n_stats++;
#endif
    return r_bits;
}
#endif

// ox = LN(gs) @ W + b (+ GELU): ct output tiles, from weight / bias tiles w0.. of every K row of `stride` tiles
// (DL_W40: fc1 as 4 of the 8 tiles per row, w0 = 0 on the layer's ring, 4 on the helpers)
__attribute__((noinline)) void ln_mm(uint32_t cb_w, uint32_t cb_b, uint32_t ct, bool gelu, bool one_pass, uint32_t w0,
                                     uint32_t stride, uint32_t knorm BSEL_ARG) {
    stage_begin();
#ifndef DL_LNS
    uint32_t mean_bits;
    const uint32_t r_bits = ln_stats(&mean_bits);
#endif
    if (one_pass) {
        rm_init<true>(cb_gs, cb_w, ct, KS);
    } else {
        rm_init<false>(cb_gs, cb_w, ct, KS);
    }
    tile_regs_acquire();
    if (one_pass) {
        rm_k<true>(cb_gs, cb_w, 0, w0, ct, KS, KS, stride);
    } else {
        rm_k<false>(cb_gs, cb_w, 0, w0, ct, KS, KS, stride);
    }
#ifdef DL_LNS
    ma_ts();                                                         // (DL_DEBUG: matmul done, then: r here)
    const uint32_t r_bits = remote_r(knorm);
#endif
    ma_ts();
    binop_with_scalar_tile_init();
    for (uint32_t i = 0; i < ct; i++) {
        mul_unary_tile<DST_ACCUM_MODE, ROW_IT>(i, r_bits, VectorMode::R);
    }
    srca_bf16();
    if (one_pass) {
        rm_k<true>(B_IN0, cb_b, B_I0, w0, ct, KS, 1, ct);            // + bias (rows 0 and 1 of its tiles)
    } else {
        rm_k<false>(B_IN0, cb_b, B_I0, w0, ct, KS, 1, ct);           // + bias (row 0 of its tiles)
    }
    srca_bfp8();
    ma_ts();
    tile_regs_commit();
    if (gelu) {
        // exact GELU on rows 0-3; on the pack thread, whose SFPU constants are (re)loaded here
        pack_sfpu_begin();
#ifdef DL_GELU_P8
        // kernels/gelu_p8.h: all 8 tiles in one call, 16 instructions per row (max error 1.6e-6)
        GELU_P8_INIT();
        if (ct == 4) {
            GELU_P8_ROWS4(GELU_ITER);                                // (DL_W40: the same 16 instructions per row)
        } else {
            GELU_P8_ROWS8(GELU_ITER);
        }
#else
        PACK(SFPU_UNARY_INIT_FN(gelu, sfpu::gelu_init, (false, DST_ACCUM_MODE)));
        for (uint32_t i = 0; i < ct; i++) {
            PACK(SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, calculate_gelu, (false, DST_ACCUM_MODE, GELU_ITER), i, VectorMode::R));
        }
#endif
        pack_sfpu_end();
    } else {
        tile_regs_wait();
    }
    pk_ts();
    pack_at(cb_ox, ct);
    pk_ts();
    tile_regs_release();
    stage_end();
}

// os += src @ W (+ second half of src @ W2) + b
__attribute__((noinline)) void acc_mm(uint32_t cb_src, uint32_t cb_w, uint32_t cb_w2, uint32_t cb_b, uint32_t kt BSEL_ARG
#if defined(DA_TAGW) && DA_TAGW >= 6
                                     , uint32_t kind
#endif
) {
    stage_begin();
#if defined(DA_TAGW) && DA_TAGW >= 6
    UNPACK((dl_ga_kind = kind));                                     // (DA_TAGW=6: the number rm_k checks cb_ga's tags for)
#endif
    rm_init<LOFI_NARROW>(cb_src, cb_w, 2, kt);
    tile_regs_acquire();
    rm_k<LOFI_NARROW>(cb_src, cb_w, 0, 0, 2, kt, kt, 2);
    if (cb_w2 != cb_w) {
        rm_k<LOFI_NARROW>(cb_src, cb_w2, kt, 0, 2, kt, kt, 2);
    }
    ma_ts();
    exact_init(cb_os);                                               // + own stream values
    exact_add(cb_os, 0, 0);
    exact_add(cb_os, 1, 1);
    srca_bf16();
    matmul_block(B_IN0, cb_b, B_I0, 0, 0, 0, 1, 1, 1);               // + bias
    matmul_block(B_IN0, cb_b, B_I0, 1, 1, 0, 1, 1, 1);
    srca_bfp8();
    ma_ts();
    tile_regs_commit();
    tile_regs_wait();
    pack_at(cb_os, 2);
    pk_ts();
    tile_regs_release();
#ifdef DL_LNP
    emit_partials();
#endif
    stage_end();
}
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_gs, cb_wqkv, cb_ox);
    pack_init(cb_ox);

#if defined(DL_W40) || defined(DL_W40Q)
    // a core of the partner ring (helper): the second halves of this layer's q/k/v (DL_W40Q: tiles 3..5 of its
    // 6, as the head's ring core does 0..2) and fc1 output (DL_W40: tiles 4..7 of 8), from the streams the
    // layer's ring (or the previous layer) sent into this core's ga area (cb_gs) with their partial sums in hst (cb_st).
    // DL_HELPER: a binary of its own; otherwise the layer's binary with runtime argument 1 = 1.
#ifdef DL_HELPER
    constexpr bool helper = true;
#else
    const bool helper = get_arg_val<uint32_t>(1) != 0;
#endif
#ifdef DL_LNS
    if (get_arg_val<uint32_t>(1) == 2) {
        // a stats core (fused.py DL_LNS, dl_io.cpp stats_main): [r, mean] of every norm of the layer into cb_r
#ifdef DL_DEBUG
        dl_helper_role = 2;
#endif
#ifdef DL_KV_ONLY
        constexpr uint32_t n_norms = 1;
#else
        constexpr uint32_t n_norms = 3;
#endif
        for (uint32_t k = 0; k < n_norms; k++) {
            DataflowBuffer rx(cb_rx);
            stage_begin();
            stats_pack();
            rx.pop_front(1);
        }
        return;
    }
#endif
    if (helper) {
#ifdef DL_DEBUG
        dl_helper_role = 1;
#endif
#ifdef DL_W40Q
        ln_mm(cb_wqkv, cb_bqkv, 3, false, LOFI_WIDE, 3, 6, 0 BSEL(sel_qkv_h));
#endif
#if defined(DL_W40) && !defined(DL_KV_ONLY)
        ln_mm(cb_wfc1, cb_bfc1, 4, true, LOFI_WIDE, 4, 8, 2 BSEL(sel_fc1_h));
#endif
        return;
    }
#endif

#ifdef DL_S192
    dl_gs3 = true;
#endif
#ifdef DL_FIRST
    {
        // tiles 0,1 of cb_e: this core's 64 values of the token embedding, tiles 2,3: of the position embedding
        DataflowBuffer e(cb_e);
        DataflowBuffer tx(cb_tx);
        e.wait_front(4);
        exact_init(cb_e);
        tile_regs_acquire();
        for (uint32_t j = 0; j < 2; j++) {
            exact_add(cb_e, j, j);
            exact_add(cb_e, 2 + j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_at(cb_os, 2);
        tile_regs_release();
#ifdef DL_LNP
        emit_partials();
#endif
        tx.reserve_back(1);
        tx.push_back(1);
        e.pop_front(4);
    }
#endif

#ifdef DL_W40Q
    ln_mm(cb_wqkv, cb_bqkv, 3, false, LOFI_WIDE, 0, 6, 0 BSEL(sel_qkv));   // q and the first k tile; the helper does the rest
#else
    ln_mm(cb_wqkv, cb_bqkv, 6, false, LOFI_WIDE, 0, 6, 0 BSEL(sel_qkv));
#endif
#ifdef DL_KV_ONLY
    return;                        // only q/k/v of this layer (the key/value cache rows), see dl_io.cpp
#endif
#if defined(DA_TAGW) && DA_TAGW >= 6
#define GA_KIND(k) , (k)
#else
#define GA_KIND(k)
#endif
    acc_mm(cb_ga, cb_wo, cb_wo, cb_bo, KS BSEL(sel_o) GA_KIND(1));
#if defined(DL_PROG) && (DL_PROG & 2)
    PG_SET(cb_gs, 64);
#endif
    ln_mm(cb_wcq, cb_bcq, 2, false, LOFI_NARROW, 0, 2, 1 BSEL(sel_cq));
    PG_SET(0xFFFF, 0);
    acc_mm(cb_ga, cb_wco, cb_wco, cb_bco, KS BSEL(sel_co) GA_KIND(2));
#if defined(DL_PROG) && (DL_PROG & 2)
    PG_SET(cb_gs, 128);
#endif
#ifdef DL_W40
    ln_mm(cb_wfc1, cb_bfc1, 4, true, LOFI_WIDE, 0, 8, 2 BSEL(sel_fc1));    // first half of h; the helpers do the second
#else
    ln_mm(cb_wfc1, cb_bfc1, 8, true, LOFI_WIDE, 0, 8, 2 BSEL(sel_fc1));
#endif
#if defined(DL_PROG) && (DL_PROG & 1)
    PG_SET(cb_gh, 192);
#else
    PG_SET(0xFFFF, 0);
#endif
    acc_mm(cb_gh, cb_wfc2a, cb_wfc2b, cb_bfc2, KH BSEL(sel_fc2) GA_KIND(0));
    PG_SET(0xFFFF, 0);

#ifdef DL_LAST
    {
        DataflowBuffer y(cb_y);
        DataflowBuffer rx(cb_rx);
        stage_begin();
        uint32_t mean_bits;
        const uint32_t r_bits = ln_stats(&mean_bits);
        exact_init(cb_os);
        tile_regs_acquire();
        exact_add(cb_os, 0, 0);
        exact_add(cb_os, 1, 1);
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < 2; j++) {
            add_unary_tile<DST_ACCUM_MODE, ROW_IT>(j, mean_bits ^ 0x80000000u, VectorMode::R);   // - mean
            mul_unary_tile<DST_ACCUM_MODE, ROW_IT>(j, r_bits, VectorMode::R);
        }
        srca_bf16();
        matmul_block_init(B_IN0, cb_gamma, 0, 2, 1, 1);
        matmul_block(B_IN0, cb_gamma, G_I0, 0, 2, 0, 2, 1, 1);           // gamma in DST 2,3 (row 0)
        mul_binary_tile_init();
        mul_binary_tile<DST_ACCUM_MODE, ROW_IT>(0, 2, 0, VectorMode::R);
        mul_binary_tile<DST_ACCUM_MODE, ROW_IT>(1, 3, 1, VectorMode::R);
        matmul_block(B_IN0, cb_beta, BE_I0, 0, 0, 0, 2, 1, 1);           // + beta
        srca_bfp8();
        tile_regs_commit();
        y.reserve_back(2);
        tile_regs_wait();
        pack_reconfig_data_format(cb_y);        // 32x32 tiles again (same data format, other tile shape)
        pack_init(cb_y);
        pack_block(0, cb_y, 2);
        tile_regs_release();
        y.push_back(2);
        rx.pop_front(1);
    }
#endif
}
