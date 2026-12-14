// Data movement, processor 0 / NoC 0, of the encoder Q/K/V program for our attention (compute side:
// eqs_compute.cpp; weights: efc1_w.cpp on processor 1). As eq_io.cpp (x multicast along the row, tags, weight tokens,
// slot reuse), but nothing is written to pages: the compute kernel packs V and K into this core's copies of the
// column's arenas (groups 0 = V and 1 = K; a token per sub-block in cb_tok), and when a group is complete here the
// core's tiles are multicast to the same addresses on all cores of the column: V by this kernel on NoC 0, K by the
// weight kernel on NoC 1 once its weights are in (efc1_w.cpp, EQS_KSEND; this kernel tells it when K is packed). One
// NoC carries 19 KB/us down a column: both groups on one take 27 us and hold the program up, on two they are there
// before Q is computed. The 10 cores of a column send one after the other (top to bottom; the tag of the core above,
// a multicast behind its data, is the "your turn"). The program ends when the V and K tiles of all 10 cores have
// arrived: the attention program starts with complete arenas.
//   K arena: tile (h, c, k) at (2h + c) * KT + k         -> 4 runs of m_rows tiles
//   V arena: 5 tiles per key tile row [v head 0 | ones | v head 1] -> one run of 5 m_rows tiles (the ones go along)
// The rows of the last key tile beyond the sequence are zeroed in V before it is sent (their weights then count for
// nothing; their ones are zero already).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "internal/risc_attribs.h"

void kernel_main() {
    constexpr uint32_t cb_rx = get_named_compile_time_arg_val("cb_rx");
    constexpr uint32_t cb_tok = get_named_compile_time_arg_val("cb_tok");
    constexpr uint32_t XS = get_named_compile_time_arg_val("xs");          // bytes of an x slot
    constexpr uint32_t NX = get_named_compile_time_arg_val("nx");
    constexpr uint32_t NY = get_named_compile_time_arg_val("ny");
    constexpr uint32_t NG = get_named_compile_time_arg_val("ng");
    constexpr uint32_t NS = get_named_compile_time_arg_val("ns");          // weight slots that exist
    constexpr uint32_t T_W = get_named_compile_time_arg_val("t_w");        // offsets in the tag tensor
    constexpr uint32_t T_ONE = get_named_compile_time_arg_val("t_one");
    constexpr uint32_t T_DONE = get_named_compile_time_arg_val("t_done");
    constexpr uint32_t T_SEM = get_named_compile_time_arg_val("t_sem");
    constexpr uint32_t T_COL = get_named_compile_time_arg_val("t_col");    // 2 x NY column tags (V, K)
    constexpr uint32_t TILE_B = get_named_compile_time_arg_val("tile_b");  // bytes of an 8-bit tile
    constexpr uint32_t KT = get_named_compile_time_arg_val("kt");          // key tile rows (47)
    constexpr uint32_t PAD = get_named_compile_time_arg_val("pad");        // padding rows of the last key tile
    constexpr uint32_t N_ACK = NG > NS ? NG - NS : 0;                      // groups whose end somebody waits for
    constexpr uint32_t T_KRDY = get_named_compile_time_arg_val("t_krdy");  // "K is packed" for efc1_w.cpp
    constexpr uint32_t N_DIST = 2;                                         // groups that are distributed (V, K)

    uint32_t a = 0;
    const uint32_t cx = get_arg_val<uint32_t>(a++);
    const uint32_t cy = get_arg_val<uint32_t>(a++);
    const uint32_t rxs = get_arg_val<uint32_t>(a++), rys = get_arg_val<uint32_t>(a++);
    const uint32_t rxe = get_arg_val<uint32_t>(a++), rye = get_arg_val<uint32_t>(a++);
    const uint32_t n_row = get_arg_val<uint32_t>(a++);
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);        // this core's shard of x
    const uint32_t base = get_arg_val<uint32_t>(a++);          // x slots, then the weight slots
    const uint32_t tg = get_arg_val<uint32_t>(a++);
    const uint32_t top_x = get_arg_val<uint32_t>(a++), top_y = get_arg_val<uint32_t>(a++);   // top core of this column
    const uint32_t m_rows = get_arg_val<uint32_t>(a++);        // tile rows that exist on this core
    const uint32_t cxs = get_arg_val<uint32_t>(a++), cys = get_arg_val<uint32_t>(a++);       // this column
    const uint32_t cxe = get_arg_val<uint32_t>(a++), cye = get_arg_val<uint32_t>(a++);
    const uint32_t n_col = get_arg_val<uint32_t>(a++);
    const uint32_t ka = get_arg_val<uint32_t>(a++);            // this core's copy of the K arena
    const uint32_t va = get_arg_val<uint32_t>(a++);            // ... of the V arena
    const uint32_t k0 = get_arg_val<uint32_t>(a++);            // this core's first key tile row

    volatile uint32_t* const tx = reinterpret_cast<volatile uint32_t*>(tg);
    volatile uint32_t* const tw = reinterpret_cast<volatile uint32_t*>(tg + T_W);
    volatile uint32_t* const done = reinterpret_cast<volatile uint32_t*>(tg + T_DONE);
    volatile uint32_t* const sem = reinterpret_cast<volatile uint32_t*>(tg + T_SEM);
    volatile uint32_t* const tc = reinterpret_cast<volatile uint32_t*>(tg + T_COL);
    volatile uint32_t* const krdy = reinterpret_cast<volatile uint32_t*>(tg + T_KRDY);
#ifdef EF_DEBUG
    constexpr uint32_t T_DBG = get_named_compile_time_arg_val("t_dbg");
    volatile uint32_t* const ts = reinterpret_cast<volatile uint32_t*>(tg + T_DBG);
    volatile tt_reg_ptr uint32_t* const clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
#define EF_TS(i) (ts[i] = clk[0])
#else
#define EF_TS(i)
#endif
    EF_TS(0);
    DataflowBuffer rx(cb_rx);
    DataflowBuffer tok(cb_tok);

    if (cx >= 1) {                                             // one sender at a time per row
        for (uint32_t it = 0; tx[(cx - 1) * 4] == 0; it++) {
#ifdef EF_DEBUG
            if (it > 20000000) {                               // never hang while debugging: leave a mark instead
                ts[11] = 0xDEAD2000u | cx;
                break;
            }
#endif
        }
    }
    EF_TS(1);                                                  // this core's turn
    noc_async_write_multicast_loopback_src(x_addr, get_noc_multicast_addr(rxs, rys, rxe, rye, base + cx * XS), XS, n_row);
    // (the tag has to follow the data on the same path and virtual channel: a unicast "your turn" overtakes it)
    noc_async_write_multicast_loopback_src(tg + T_ONE, get_noc_multicast_addr(rxs, rys, rxe, rye, tg + cx * 16), 4, n_row);
    EF_TS(2);                                                  // own shard queued

    const uint32_t n_tok = m_rows * NG;
    uint32_t pushed = 0, acked = 0, toks = 0, dist = 0;
    bool x_ok = false, all_in = false;
    for (uint32_t it = 0; pushed < NG || acked < N_ACK || toks < n_tok || dist < N_DIST || !all_in; it++) {
        if (pushed < NG) {
            uint32_t ok = 0;
            for (uint32_t c = 0; c < NY; c++) {                // the 10 pieces of group `pushed`
                ok += tw[(pushed * NY + c) * 4];
            }
            if (ok == NY) {
                if (!x_ok) {
                    uint32_t n = 0;
                    for (uint32_t c = 0; c < NX; c++) {
                        n += tx[c * 4];
                    }
                    x_ok = n == NX;
                }
                if (x_ok) {
                    EF_TS(3 + pushed);                         // group usable
                    rx.reserve_back(1);
                    rx.push_back(1);
                    pushed++;
                }
            }
        }
        if (acked < N_ACK && done[0] > acked) {                // the compute kernel is past group `acked`
            if (cy != 0) {
                noc_semaphore_inc(get_noc_addr(top_x, top_y, tg + T_SEM), 1);
            }
            acked++;
        }
        if (toks < n_tok && tok.pages_available_at_front(1)) { // a sub-block is packed
            tok.pop_front(1);
            toks++;
            if (toks == n_tok) {
                EF_TS(10);                                     // the compute kernel is done
            }
        }
        // V (group 0) is complete in this core's arena, and the core above has sent its share
        if (dist == 0 && toks >= m_rows && (cy == 0 || tc[(cy - 1) * 4] != 0)) {
            if (PAD != 0 && k0 + m_rows == KT) {               // 8-bit tile: 64 exponent bytes, then 4 faces of 16 x 16
                for (uint32_t j = 0; j < 5; j++) {
                    if (j == 2) {
                        continue;                              // (the ones)
                    }
                    const uint32_t t = va + ((KT - 1) * 5 + j) * TILE_B + 64;
                    for (uint32_t f = 2; f < 4; f++) {
                        volatile uint32_t* const p = reinterpret_cast<volatile uint32_t*>(t + f * 256 + (16 - PAD) * 16);
                        for (uint32_t w = 0; w < PAD * 4; w++) {
                            p[w] = 0;
                        }
                    }
                }
            }
            {
                const uint32_t ad = va + k0 * 5 * TILE_B;
                noc_async_write_multicast_loopback_src(ad, get_noc_multicast_addr(cxs, cys, cxe, cye, ad), m_rows * 5 * TILE_B, n_col);
            }
            noc_async_write_multicast_loopback_src(tg + T_ONE, get_noc_multicast_addr(cxs, cys, cxe, cye, tg + T_COL + cy * 16), 4, n_col);
            dist = 1;
            EF_TS(13);                                         // V queued
        }
        if (dist == 1 && toks >= 2 * m_rows) {                 // K (group 1) is packed: efc1_w.cpp sends it
            krdy[0] = 1;
            dist = 2;
            EF_TS(14);
        }
        if (dist == N_DIST && !all_in) {
            uint32_t n = 0;
            for (uint32_t c = 0; c < N_DIST * NY; c++) {
                n += tc[c * 4];
            }
            all_in = n == N_DIST * NY;
        }
#ifdef EF_DEBUG
        if (it > 30000000) {
            ts[12] = 0xDEAD0000u | (pushed << 16) | (acked << 12) | (dist << 8) | toks;
            break;
        }
#endif
    }
    EF_TS(8);                                                  // everything of the column has arrived
    // Everything of this call has arrived here, and this core's weight kernel is past its last wait: reset.
    for (uint32_t c = 0; c < NX; c++) {
        tx[c * 4] = 0;
    }
    for (uint32_t c = 0; c < NG * NY; c++) {
        tw[c * 4] = 0;
    }
    for (uint32_t c = 0; c < N_DIST * NY; c++) {
        tc[c * 4] = 0;
    }
    done[0] = 0;
    krdy[0] = 0;
    if (cy == 0) {
        sem[0] = 0;
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    EF_TS(9);                                                  // everything sent
}
