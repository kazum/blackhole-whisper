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
// VP_TSR (timestamp mode, sram_whisper.py TS_RULES=card; bit-true model ts_rules.py, design docs/TIMESTAMP_RULES.md): Whisper's
//   timestamp rules on the card. Every core also reads the 8-word rule state (DRAM, one page, address after the
//   generation word's) to scr + 256; scans its allowed non-timestamp columns (text if allowed, specials if allowed, never
//   <|notimestamps|>) and its allowed timestamp columns [lo, hi] separately, sums exp(l - M) over the latter in fixed
//   point (integers only: no FPU on these cores) and sends ONE 16-byte record [non-timestamp key, timestamp key,
//   non-timestamp column | (timestamp column - ts0) << 16 | range << 30 (| tag << 31 with VP_REC=2), sum]. The
//   collector applies rule (4), writes the chosen column (token, ring record with flags in bits 16.. of word 0) and the
//   next state. Close to the threshold it flags the token "undecided" (the host then decides it, sram_whisper.py).
//   Nothing of the default program changes: everything is inside #ifdef VP_TSR (the define VP_TS() is the debug ticks).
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
#ifdef VP_TSR
// ---- timestamp rules: integer arithmetic only (the constants and the table are checked against ts_rules.py by
// ts_offline.py consts)
constexpr uint32_t TS_FQ = 20;                       // fix(): Q.20
constexpr uint32_t TS_ELIM = 137;                    // fix() ok for biased exponents < 137: |x| < 1024
constexpr uint32_t TS_DLIM = 22u << 20;              // exp terms with d >= 22 dropped (u = d log2 e < 32)
constexpr uint32_t TS_DCUT = 8u << 20;               // delta = X - T >= 8: no fire (S <= 1501 < e^8)
constexpr uint32_t TS_LOG2E = 3098164009u;           // round(log2(e) 2^31)
constexpr uint32_t TS_TABB = 7;                      // 2^-f table: 128 intervals
constexpr uint32_t TS_SUMSH = 10;                    // per-core sum Q.31 -> Q.21
constexpr uint32_t TS_BAND = 10;                     // undecided: |lhs - rhs| <= rhs >> TS_BAND
constexpr uint32_t TS_NONE = 0x7FFFFFFFu;                 // "no timestamp yet" (ts_rules.NONE)
// TS_EXP2T[j] = round(2^31 2^(-j / 128)), j = 0 .. 128
constexpr uint32_t TS_EXP2T[129] = {
    2147483648u, 2135885998u, 2124350982u, 2112878262u, 2101467502u, 2090118366u, 2078830522u, 2067603638u, 2056437387u,
    2045331439u, 2034285470u, 2023299156u, 2012372174u, 2001504204u, 1990694927u, 1979944027u, 1969251188u, 1958616096u,
    1948038440u, 1937517909u, 1927054196u, 1916646992u, 1906295993u, 1896000896u, 1885761398u, 1875577199u, 1865448001u,
    1855373507u, 1845353420u, 1835387448u, 1825475297u, 1815616678u, 1805811301u, 1796058879u, 1786359126u, 1776711757u,
    1767116489u, 1757573041u, 1748081133u, 1738640488u, 1729250827u, 1719911875u, 1710623359u, 1701385007u, 1692196547u,
    1683057710u, 1673968228u, 1664927835u, 1655936265u, 1646993254u, 1638098541u, 1629251865u, 1620452965u, 1611701585u,
    1602997467u, 1594340357u, 1585730000u, 1577166143u, 1568648537u, 1560176931u, 1551751076u, 1543370725u, 1535035634u,
    1526745556u, 1518500250u, 1510299473u, 1502142985u, 1494030547u, 1485961921u, 1477936870u, 1469955159u, 1462016553u,
    1454120821u, 1446267730u, 1438457051u, 1430688553u, 1422962010u, 1415277195u, 1407633882u, 1400031848u, 1392470869u,
    1384950723u, 1377471191u, 1370032052u, 1362633090u, 1355274085u, 1347954824u, 1340675091u, 1333434672u, 1326233356u,
    1319070932u, 1311947188u, 1304861917u, 1297814910u, 1290805962u, 1283834865u, 1276901417u, 1270005413u, 1263146652u,
    1256324931u, 1249540052u, 1242791816u, 1236080024u, 1229404479u, 1222764986u, 1216161350u, 1209593378u, 1203060876u,
    1196563654u, 1190101520u, 1183674286u, 1177281762u, 1170923762u, 1164600099u, 1158310587u, 1152055042u, 1145833280u,
    1139645120u, 1133490379u, 1127368878u, 1121280436u, 1115224875u, 1109202018u, 1103211687u, 1097253708u, 1091327906u,
    1085434106u, 1079572136u, 1073741824u};
// float32 bits -> Q.20, truncated toward zero; false if |x| >= 1024 (or not finite)
inline bool ts_fix(uint32_t w, int32_t& x) {
    const uint32_t e = (w >> 23) & 0xFF;
    const uint32_t m7 = ((w << 9) >> 2) | 0x40000000u;   // (1.mantissa) << 30
    const uint32_t sh = TS_ELIM - e;
    const uint32_t v = m7 >> (sh < 31 ? sh : 31);
    x = (w >> 31) ? -static_cast<int32_t>(v) : static_cast<int32_t>(v);
    return e < TS_ELIM;
}
inline uint32_t ts_mulhu(uint32_t a, uint32_t b) { return static_cast<uint32_t>((static_cast<uint64_t>(a) * b) >> 32); }
// exp(-d) in Q.31 for d (Q.20) in [0, TS_DLIM)
inline uint32_t ts_exp(uint32_t d) {
    const uint32_t u = ts_mulhu(d << 7, TS_LOG2E);           // d log2(e), Q.26
    const uint32_t f = u & ((1u << 26) - 1);
    const uint32_t j = f >> (26 - TS_TABB);
    const uint32_t r = f & ((1u << (26 - TS_TABB)) - 1);
    const uint32_t a = TS_EXP2T[j], b = TS_EXP2T[j + 1];
    return (a - ts_mulhu(a - b, r << (32 - (26 - TS_TABB)))) >> (u >> 26);
}
inline uint32_t ts_bits(int32_t k) { return k >= 0 ? static_cast<uint32_t>(k) : (0x80000000u | static_cast<uint32_t>(-k)); }
#endif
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
#ifdef VP_TSR
    // the rule state (uint32, one page): its accessor's compile-time args follow the last of the optional ones above
#if defined(VP_TOKRD)
    constexpr auto tsr_args = TensorAccessorArgs<gen_args.next_compile_time_args_offset()>();
#elif defined(VP_HIST)
    constexpr auto tsr_args = TensorAccessorArgs<hist_args.next_compile_time_args_offset()>();
#elif defined(VP_LOGITS)
    constexpr auto tsr_args = TensorAccessorArgs<lg_args.next_compile_time_args_offset()>();
#else
    constexpr auto tsr_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
#endif
    constexpr uint32_t T_EOS = get_named_compile_time_arg_val("ts_eos");     // table index of <|endoftext|>
    constexpr uint32_t T_NOTS = get_named_compile_time_arg_val("ts_nots");   // <|notimestamps|> (= T_TS0 - 1)
    constexpr uint32_t T_TS0 = get_named_compile_time_arg_val("ts_ts0");     // <|0.00|>
    constexpr uint32_t T_TSE = get_named_compile_time_arg_val("ts_tse");     // T_TS0 + 1501 <= n_valid
    [[maybe_unused]] constexpr uint32_t T_C0 = get_named_compile_time_arg_val("ts_c0");       // cores [T_C0, T_C1) can hold timestamps
    [[maybe_unused]] constexpr uint32_t T_C1 = get_named_compile_time_arg_val("ts_c1");
    static_assert(T_EOS < T_NOTS && T_NOTS + 1 == T_TS0 && T_TS0 < T_TSE && T_TSE <= NVALID && T_TSE < 65536 &&
                  T_TSE - T_TS0 <= 2048 && T_C1 <= NC);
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
#ifdef VP_TSR
    [[maybe_unused]] const auto tsr_acc = TensorAccessor(tsr_args, get_arg_val<uint32_t>(a++));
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
#ifdef VP_TSR
    noc_async_read(tsr_acc.get_noc_addr(0), scr + 256, 32);       // the rule state (cb_res is 512 B in this mode)
#endif
    noc_async_read_barrier();
    y.push_back(KT);
    VP_TS();                                                       // 1: y here

#ifndef VP_TSR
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
#else
    // ---- timestamp mode: the state's allowed sets, two maxima, then the sum over this core's allowed timestamps
    const uint32_t* const o = reinterpret_cast<const uint32_t*>(out.get_write_ptr());
    volatile uint32_t* const tsv = reinterpret_cast<volatile uint32_t*>(scr + 256);   // [lo, hi, flags, n, last, pen, L, 0]
    const uint32_t t_lo = tsv[0], t_hi = tsv[1], t_fl = tsv[2];
    uint32_t tlo = 0, thi = 0;                                     // allowed timestamp columns [tlo, thi)
    if (t_lo <= t_hi) {
        tlo = t_lo > T_TS0 ? t_lo : T_TS0;
        thi = t_hi + 1 < T_TSE ? t_hi + 1 : T_TSE;
        if (thi < tlo) {
            thi = tlo;
        }
    }
    const uint32_t text_end = (t_fl & 1) ? T_EOS : 0;              // allowed text columns [0, text_end)
    const bool spec = (t_fl & 2) != 0;                             // [T_EOS, T_NOTS) and [T_NOTS + 1, T_TS0)
    int32_t nb = INT32_MIN, tb = INT32_MIN;                        // best allowed non-timestamp / timestamp key
    uint32_t nbi = 0, tbi = 0;
    // columns [a, b) of the block whose column col0 is at p[0] and that holds n valid columns (first one wins a tie:
    // the ranges of one maximum are visited in ascending column order)
    auto part = [&](const uint32_t* p, uint32_t col0, uint32_t n, uint32_t lo, uint32_t hi, int32_t& bk, uint32_t& bi) {
        const uint32_t s = lo > col0 ? lo - col0 : 0;
        const uint32_t e = hi >= col0 + n ? n : (hi > col0 ? hi - col0 : 0);
        for (uint32_t i = s; i < e; i++) {
            const int32_t k = key_of(p[i]);
            if (k > bk) {
                bk = k;
                bi = col0 + i;
            }
        }
    };
    auto scan = [&](uint32_t t0, uint32_t nt, uint32_t col0) {
        tx.wait_front(1);
        const uint32_t* p = o + t0 * 32;
        const uint32_t n = col0 >= NVALID ? 0 : (col0 + nt * 32 > NVALID ? NVALID - col0 : nt * 32);
        part(p, col0, n, 0, text_end, nb, nbi);
        if (spec) {
            part(p, col0, n, T_EOS, T_NOTS, nb, nbi);
            part(p, col0, n, T_NOTS + 1, T_TS0, nb, nbi);
        }
        part(p, col0, n, tlo, thi, tb, tbi);
        tx.pop_front(1);
    };
    for (uint32_t c0 = 0; c0 < nres; c0 += BLK) {
        scan(c0, nres - c0 < BLK ? nres - c0 : BLK, base_res + c0 * 32);
    }
    if (nstr) {
        scan(nres, nstr, base_str);
    }
    // sum of exp(l - M) over the allowed timestamps of this core, M = their maximum (the logits stay in cb_out)
    uint64_t acc = 0;
    uint32_t rfl = 0;                                              // an allowed timestamp out of fix()'s range
    if (tb != INT32_MIN) {
        int32_t mx;
        if (!ts_fix(ts_bits(tb), mx)) {
            rfl = 1;
        } else {
            auto sum = [&](const uint32_t* p, uint32_t col0, uint32_t n) {
                const uint32_t s = tlo > col0 ? tlo - col0 : 0;
                const uint32_t e = thi >= col0 + n ? n : (thi > col0 ? thi - col0 : 0);
                for (uint32_t i = s; i < e; i++) {
                    int32_t x;
                    if (!ts_fix(p[i], x)) {
                        rfl = 1;
                        continue;
                    }
                    const uint32_t d = static_cast<uint32_t>(mx) - static_cast<uint32_t>(x);   // >= 0: fix is monotonic
                    if (d < TS_DLIM) {
                        acc += ts_exp(d);
                    }
                }
            };
            sum(o, base_res, nres * 32);
            if (nstr) {
                sum(o + nres * 32, base_str, nstr * 32);
            }
        }
    }
    const uint32_t sc = static_cast<uint32_t>(acc >> TS_SUMSH);   // Q.21 (acc <= 1024 * 2^31)
    const uint32_t w2 = (nbi & 0xFFFF) | (tb != INT32_MIN ? ((tbi - T_TS0) & 0x7FF) << 16 : 0) | (rfl << 30);
#endif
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

#ifdef VP_TSR
#ifdef VP_COLLECT
    // ---- timestamp mode, collector: combine the records, rule (4), choice, next state (ts_rules.collector)
    [[maybe_unused]] volatile uint32_t* const sem = reinterpret_cast<volatile uint32_t*>(st);
    volatile uint32_t* const tab = reinterpret_cast<volatile uint32_t*>(st + 64);
    tab[idx * 4] = static_cast<uint32_t>(nb);                      // own record into its own slot (never waited for)
    tab[idx * 4 + 1] = static_cast<uint32_t>(tb);
    tab[idx * 4 + 3] = sc;
#if VP_REC != 2
    while (sem[0] != NC - 1) {
    }
#endif
    int32_t gn = INT32_MIN, gt = INT32_MIN;                        // global best allowed non-timestamp / timestamp
    uint32_t gni = 0, gti = 0, rf = 0;
    for (uint32_t c = 0; c < NC; c++) {
        uint32_t w;
        if (c == idx) {
            w = w2;
        } else {
#if VP_REC == 2
            while ((w = tab[c * 4 + 2]) == 0) {                    // the tag (bit 31) in the same 16-byte unit
            }
            tab[c * 4 + 2] = 0;
#else
            w = tab[c * 4 + 2];
#endif
        }
        const int32_t k = static_cast<int32_t>(tab[c * 4]);
        const int32_t kt = static_cast<int32_t>(tab[c * 4 + 1]);
        const uint32_t i = w & 0xFFFF, it = T_TS0 + ((w >> 16) & 0x7FF);
        if (k > gn || (k == gn && i < gni)) {
            gn = k;
            gni = i;
        }
        if (kt > gt || (kt == gt && it < gti)) {
            gt = kt;
            gti = it;
        }
        rf |= (w >> 30) & 1;
    }
#if VP_REC != 2
    sem[0] = 0;
#endif
    VP_TS();                                                       // 3: all records here
    // S = sum over the cores of S_c exp(T_c - T), Q.21 (< 1501 * 2^21 < 2^32)
    uint32_t S = 0;
    int32_t tf = 0;
    if (gt != INT32_MIN) {
        if (!ts_fix(ts_bits(gt), tf)) {
            rf = 1;
        } else {
            for (uint32_t c = T_C0; c < T_C1; c++) {
                const int32_t kt = static_cast<int32_t>(tab[c * 4 + 1]);
                if (kt == INT32_MIN) {
                    continue;
                }
                int32_t xc;
                if (!ts_fix(ts_bits(kt), xc)) {
                    rf = 1;
                    continue;
                }
                const uint32_t d = static_cast<uint32_t>(tf) - static_cast<uint32_t>(xc);
                if (d < TS_DLIM) {
                    S += static_cast<uint32_t>((static_cast<uint64_t>(tab[c * 4 + 3]) * ts_exp(d)) >> 31);
                }
            }
        }
    }
    // rule (4): fire iff S exp(T - X) > 1; flags: 1 undecided, 2 fired, 4 range, 8 nothing allowed
    uint32_t flags = rf ? 5u : 0u, ch = 0;
    if (gt == INT32_MIN && gn == INT32_MIN) {
        flags |= 9u;
    } else {
        uint32_t fire = 0;
        if (gt != INT32_MIN && gn == INT32_MIN) {
            fire = 1;
        } else if (gt != INT32_MIN) {
            int32_t xf;
            if (!ts_fix(ts_bits(gn), xf)) {
                flags |= 5u;
            }
            const int32_t delta = static_cast<int32_t>(static_cast<uint32_t>(xf) - static_cast<uint32_t>(tf));   // X - T
            uint32_t lhs = 0, rhs = 0;
            bool cmp = true;
            if (delta <= 0) {
                const uint32_t nd = 0u - static_cast<uint32_t>(delta);
                lhs = S;
                rhs = nd < TS_DLIM ? ts_exp(nd) >> TS_SUMSH : 0;
            } else if (static_cast<uint32_t>(delta) < TS_DCUT) {
                lhs = static_cast<uint32_t>((static_cast<uint64_t>(S) * ts_exp(static_cast<uint32_t>(delta))) >> 31);
                rhs = 1u << 21;
            } else {
                cmp = false;                                       // S <= 1501 < e^8: no fire
            }
            if (cmp) {
                const uint32_t b = rhs >> TS_BAND;
                if (lhs > rhs + b) {
                    fire = 1;
                } else if (lhs + b < rhs) {
                    fire = 0;
                } else {
                    flags |= 1u;                                   // undecided: the host decides (best guess goes on)
                    fire = lhs > rhs ? 1 : 0;
                }
            }
        }
        ch = fire ? gti : gni;
        if (fire) {
            flags |= 2u;
        }
    }
    // next state (ts_rules.transition)
    {
        const uint32_t n0 = tsv[3], last0 = tsv[4], L0 = tsv[6];
        const uint32_t is_ts = (ch >= T_TS0 && ch < T_TSE) ? 1u : 0u;
        const uint32_t n1 = n0 < 0xFFFF ? n0 + 1 : n0;
        const uint32_t L1 = is_ts ? ch : L0;
        const bool pen = n1 < 2 || last0 != 0;
        const bool open = is_ts && !pen;                           // a segment's opening timestamp: text masked
        uint32_t lo = 1, hi = 0;                                   // (empty)
        if (!(is_ts && pen)) {
            lo = L1 == TS_NONE ? T_TS0 : (open ? L1 : L1 + 1);
            hi = T_TSE - 1;
        }
        tsv[0] = lo;
        tsv[1] = hi;
        tsv[2] = (open ? 0u : 1u) | 2u;
        tsv[3] = n1;
        tsv[4] = is_ts;
        tsv[5] = last0;
        tsv[6] = L1;
        tsv[7] = 0;
    }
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
    tok[0] = ch;
    tok[1] = flags;
    noc_async_write(scr + 192, tok_acc.get_noc_addr(0), 4);
#ifdef VP_HIST
    noc_async_write(scr + 192, hist_acc.get_noc_addr(slot), 4);
#endif
    noc_async_write(scr + 64, pos_acc.get_noc_addr(0), NPOS * 4);
    noc_async_write(scr + 256, tsr_acc.get_noc_addr(0), 32);
#ifdef VP_TOKRD
    {
        const uint32_t g = rec[0];
        volatile uint32_t* const r = reinterpret_cast<volatile uint32_t*>(scr + 16);
        r[0] = ch | (flags << 16);                                 // (table columns < 65536)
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
    // ---- timestamp mode, other cores: one 16-byte record (written at once)
    rec[0] = static_cast<uint32_t>(nb);
    rec[1] = static_cast<uint32_t>(tb);
    rec[3] = sc;
#if VP_REC == 2
    rec[2] = w2 | 0x80000000u;                                     // the record's own tag
    noc_async_write(scr, get_noc_addr(cx, cy, st + 64 + idx * 16), 16);
    noc_async_write_barrier();
#else
    rec[2] = w2;
    noc_async_write(scr, get_noc_addr(cx, cy, st + 64 + idx * 16), 16);
#if VP_REC == 1
    noc_async_write_barrier();
#endif
    noc_semaphore_inc(get_noc_addr(cx, cy, st), 1);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
#endif
#endif
#else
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
#endif
    VP_TS();                                                       // 3 / 4: done
}
