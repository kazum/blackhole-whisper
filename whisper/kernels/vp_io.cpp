// Vocabulary step: control on every core (vocab_prog.py; compute side vp_compute.cpp).
//   1. the final vector (dense, 2,560 B; `y_rep` copies in DRAM so that the cores spread over the banks) -> cb_y
//   2. after every block of vp_compute.cpp: scan its float32 logits for the largest (first one wins a tie; table
//      columns from `n_valid` on are padding and never win)
//   3. (value key, table column) -> record `idx` of the collector core, then one atomic increment of its counter
//   collector (VP_COLLECT, one core): when all records are there, the best column goes to the token tensor in DRAM
//   (the next step's input) and the position tensor is incremented.
//   VP_LOGITS (the host-driven paths: sampling, rewind): the logits also go to a row-major float32 tensor in DRAM.
//   VP_HIST (two token steps per trace, sram_whisper.py TRACE_STEPS=2): the collector also writes the token to page
//   (position & 1) of a two-page tensor in DRAM (64-byte pages), so the host reads both tokens of a trace at once.
//   VP_TOKRD (sram_whisper.py TOK_RD=poll): the collector also reads a generation word (uint32 in DRAM, set by the
//   host) and writes one 16-byte record [table column, position, generation, tag = generation << 10 | position] with
//   one aligned 16-byte NoC write to slot (position & 15) of a ring at state + 2048 in its own L1, which the host
//   polls (one aligned 16-byte unit: written atomically). VP_TOKTS (debug, with VP_TOKRD): a second ring at
//   state + 2304 holds [wall clock, position, generation, tag] of the same step.
// Records are 16 B apart (source and destination of an L1-to-L1 write agree modulo 16).
// Runtime args: idx, collector x, y, collector state address, first table column of the resident part, nres,
// first table column of the streamed part, nstr, addresses of y, token, position [, logits] [, history]
// [, debug words].
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "internal/risc_attribs.h"

#ifndef VP_REC
#define VP_REC 0
#endif

namespace {
// IEEE bits -> an integer that orders like the float (-0 = +0)
inline int32_t key_of(uint32_t bits) { return (bits & 0x80000000u) ? -static_cast<int32_t>(bits & 0x7FFFFFFFu) : static_cast<int32_t>(bits); }
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_y = get_named_compile_time_arg_val("cb_y");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t cb_tx = get_named_compile_time_arg_val("cb_tx");
    constexpr uint32_t cb_res = get_named_compile_time_arg_val("cb_res");
    constexpr uint32_t NC = get_named_compile_time_arg_val("n_cores");
    constexpr uint32_t REP = get_named_compile_time_arg_val("y_rep");
    constexpr uint32_t NPOS = get_named_compile_time_arg_val("n_pos");
    constexpr uint32_t NVALID = get_named_compile_time_arg_val("n_valid");
    constexpr uint32_t KT = 40;
    constexpr uint32_t BLK = 8;
    constexpr auto y_args = TensorAccessorArgs<0>();
    constexpr auto tok_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<tok_args.next_compile_time_args_offset()>();
#ifdef VP_LOGITS
    constexpr auto lg_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
#endif
#ifdef VP_HIST
#ifdef VP_LOGITS
    constexpr auto hist_args = TensorAccessorArgs<lg_args.next_compile_time_args_offset()>();
#else
    constexpr auto hist_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
#endif
#endif
#ifdef VP_TOKRD
#if defined(VP_HIST)
    constexpr auto gen_args = TensorAccessorArgs<hist_args.next_compile_time_args_offset()>();
#elif defined(VP_LOGITS)
    constexpr auto gen_args = TensorAccessorArgs<lg_args.next_compile_time_args_offset()>();
#else
    constexpr auto gen_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
#endif
#endif

    uint32_t a = 0;
    const uint32_t idx = get_arg_val<uint32_t>(a++);
    const uint32_t cx = get_arg_val<uint32_t>(a++), cy = get_arg_val<uint32_t>(a++);
    const uint32_t st = get_arg_val<uint32_t>(a++);
    const uint32_t base_res = get_arg_val<uint32_t>(a++), nres = get_arg_val<uint32_t>(a++);
    const uint32_t base_str = get_arg_val<uint32_t>(a++), nstr = get_arg_val<uint32_t>(a++);
    const auto y_acc = TensorAccessor(y_args, get_arg_val<uint32_t>(a++));
    [[maybe_unused]] const auto tok_acc = TensorAccessor(tok_args, get_arg_val<uint32_t>(a++));
    [[maybe_unused]] const auto pos_acc = TensorAccessor(pos_args, get_arg_val<uint32_t>(a++));
#ifdef VP_LOGITS
    const auto lg_acc = TensorAccessor(lg_args, get_arg_val<uint32_t>(a++));
#endif
#ifdef VP_HIST
    [[maybe_unused]] const auto hist_acc = TensorAccessor(hist_args, get_arg_val<uint32_t>(a++));
#endif
#ifdef VP_TOKRD
    [[maybe_unused]] const auto gen_acc = TensorAccessor(gen_args, get_arg_val<uint32_t>(a++));
#endif
#ifdef VP_DEBUG
    volatile uint32_t* const ts = reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(a++));
    volatile tt_reg_ptr uint32_t* const clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    uint32_t nts = 0;
#define VP_TS() (ts[nts++] = clk[0])
#else
#define VP_TS()
#endif
    VP_TS();                                                       // 0: start
    DataflowBuffer y(cb_y);
    DataflowBuffer tx(cb_tx);
    DataflowBuffer res(cb_res);
    DataflowBuffer out(cb_out);
    const uint32_t scr = res.get_write_ptr();                      // 256 B: record | position words | token word
    volatile uint32_t* const rec = reinterpret_cast<volatile uint32_t*>(scr);

    y.reserve_back(KT);
    noc_async_read(y_acc.get_noc_addr(idx % REP), y.get_write_ptr(), KT * 64);
#ifdef VP_COLLECT
    noc_async_read(pos_acc.get_noc_addr(0), scr + 64, NPOS * 4);
#ifdef VP_TOKRD
    noc_async_read(gen_acc.get_noc_addr(0), scr, 4);              // (scr + 0 .. 15: the record of the other cores)
#endif
#endif
    noc_async_read_barrier();
    y.push_back(KT);
    VP_TS();                                                       // 1: y here

    int32_t best = INT32_MIN;
    uint32_t best_i = 0;
    const uint32_t* const o = reinterpret_cast<const uint32_t*>(out.get_write_ptr());
    auto scan = [&](uint32_t t0, uint32_t nt, uint32_t col0) {
        tx.wait_front(1);
        const uint32_t* p = o + t0 * 32;
        const uint32_t n = col0 >= NVALID ? 0 : (col0 + nt * 32 > NVALID ? NVALID - col0 : nt * 32);
        for (uint32_t i = 0; i < n; i++) {
            const int32_t k = key_of(p[i]);
            if (k > best) {
                best = k;
                best_i = col0 + i;
            }
        }
        tx.pop_front(1);
    };
    for (uint32_t c0 = 0; c0 < nres; c0 += BLK) {
        scan(c0, nres - c0 < BLK ? nres - c0 : BLK, base_res + c0 * 32);
    }
    if (nstr) {
        scan(nres, nstr, base_str);
    }
    VP_TS();                                                       // 2: scanned
#ifdef VP_LOGITS
    if (nres) {
        noc_async_write(reinterpret_cast<uint32_t>(o), lg_acc.get_noc_addr(0, base_res * 4), nres * 128);
    }
    if (nstr) {
        noc_async_write(reinterpret_cast<uint32_t>(o) + nres * 128, lg_acc.get_noc_addr(0, base_str * 4), nstr * 128);
    }
#endif
#ifdef VP_DEBUG
    for (uint32_t i = 0; i < (nres + nstr) * 32; i++) {            // the logits, for the test
        ts[16 + i] = o[i];
    }
#endif

#ifdef VP_COLLECT
    volatile uint32_t* const sem = reinterpret_cast<volatile uint32_t*>(st);
    volatile uint32_t* const tab = reinterpret_cast<volatile uint32_t*>(st + 64);
#if VP_REC == 2
    // vocab_prog.py VP_REC=2: every record is [key, column, 1] in one 16-byte unit (written atomically): wait for each
    // record's word 2, take it, clear the word
    for (uint32_t c = 0; c < NC; c++) {
        if (c == idx) {
            continue;
        }
        while (tab[c * 4 + 2] == 0) {
        }
        const int32_t k = static_cast<int32_t>(tab[c * 4]);
        const uint32_t i = tab[c * 4 + 1];
        tab[c * 4 + 2] = 0;
        if (k > best || (k == best && i < best_i)) {
            best = k;
            best_i = i;
        }
    }
    VP_TS();                                                       // 3: all records here
#else
    while (sem[0] != NC - 1) {
    }
    VP_TS();                                                       // 3: all records here
    for (uint32_t c = 0; c < NC; c++) {
        if (c == idx) {
            continue;
        }
        const int32_t k = static_cast<int32_t>(tab[c * 4]);
        const uint32_t i = tab[c * 4 + 1];
        if (k > best || (k == best && i < best_i)) {
            best = k;
            best_i = i;
        }
    }
    sem[0] = 0;
#endif
    volatile uint32_t* const pos = reinterpret_cast<volatile uint32_t*>(scr + 64);
#ifdef VP_HIST
    const uint32_t slot = pos[0] & 1;
#endif
#ifdef VP_TOKRD
    const uint32_t p0 = pos[0];                                    // this step's position
#endif
    for (uint32_t i = 0; i < NPOS; i++) {
        pos[i] = pos[i] + 1;
    }
    volatile uint32_t* const tok = reinterpret_cast<volatile uint32_t*>(scr + 192);
    tok[0] = best_i;
    tok[1] = static_cast<uint32_t>(best);
    noc_async_write(scr + 192, tok_acc.get_noc_addr(0), 4);
#ifdef VP_HIST
    noc_async_write(scr + 192, hist_acc.get_noc_addr(slot), 4);
#endif
    noc_async_write(scr + 64, pos_acc.get_noc_addr(0), NPOS * 4);
#ifdef VP_TOKRD
    {
        const uint32_t g = rec[0];
        volatile uint32_t* const r = reinterpret_cast<volatile uint32_t*>(scr + 16);
        r[0] = best_i;
        r[1] = p0;
        r[2] = g;
        r[3] = (g << 10) | (p0 & 1023);
#ifdef VP_TOKTS
        volatile uint32_t* const q = reinterpret_cast<volatile uint32_t*>(scr + 32);
        q[0] = *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
        q[1] = p0;
        q[2] = g;
        q[3] = (g << 10) | (p0 & 1023);
        noc_async_write(scr + 32, get_noc_addr(cx, cy, st + 2304 + (p0 & 15) * 16), 16);
#endif
        noc_async_write(scr + 16, get_noc_addr(cx, cy, st + 2048 + (p0 & 15) * 16), 16);
    }
#endif
    noc_async_write_barrier();
#else
    rec[0] = static_cast<uint32_t>(best);
    rec[1] = best_i;
#if VP_REC == 2
    rec[2] = 1;                                                    // the record's own tag (same 16-byte unit)
    noc_async_write(scr, get_noc_addr(cx, cy, st + 64 + idx * 16), 12);
    noc_async_write_barrier();
#else
    noc_async_write(scr, get_noc_addr(cx, cy, st + 64 + idx * 16), 8);
#if VP_REC == 1
    // vocab_prog.py VP_REC=1: the increment only once the record is acknowledged (Ordering.md: a write followed by an
    // atomic can race; the acknowledgement is sent once every byte of the write is in L1)
    noc_async_write_barrier();
#endif
    noc_semaphore_inc(get_noc_addr(cx, cy, st), 1);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
#endif
#endif
    VP_TS();                                                       // 3 / 4: done
}
