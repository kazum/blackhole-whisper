// Data movement, processor 0 / NoC 0, of the encoder attention + out_proj program (compute: eso_compute.cpp; the
// out_proj weights come down the column on NoC 1: efc1_w.cpp with one group).
// When the compute kernel has packed the attention's result of query tile row m (4 tiles in this core's slot of the
// row buffer; a token in cb_tok), this core multicasts them to the same place on the other cores of its row, and
// behind them a tag to every core of the row (this one included): tags_row[m * NX + cx]. The cores of a row send one
// after the other (the tag of the core before is the "your turn": concurrent multicasts on one ring wait for each
// other). When the NX tags of row m and the NY weight tags are here, the compute kernel gets a token in cb_rx: it
// may project row m.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "internal/risc_attribs.h"

void kernel_main() {
    constexpr uint32_t cb_rx = get_named_compile_time_arg_val("cb_rx");
    constexpr uint32_t cb_tok = get_named_compile_time_arg_val("cb_tok");
    constexpr uint32_t XS = get_named_compile_time_arg_val("xs");          // bytes of a slot of the row buffer
    constexpr uint32_t ROW_B = get_named_compile_time_arg_val("row_b");    // bytes of one tile row of a slot (4 tiles)
    constexpr uint32_t NX = get_named_compile_time_arg_val("nx");
    constexpr uint32_t NY = get_named_compile_time_arg_val("ny");
    constexpr uint32_t T_W = get_named_compile_time_arg_val("t_w");        // offsets in the tag tensor
    constexpr uint32_t T_ONE = get_named_compile_time_arg_val("t_one");
    constexpr uint32_t T_ROW = get_named_compile_time_arg_val("t_row");

    uint32_t a = 0;
    const uint32_t cx = get_arg_val<uint32_t>(a++);
    const uint32_t rxs = get_arg_val<uint32_t>(a++), rys = get_arg_val<uint32_t>(a++);
    const uint32_t rxe = get_arg_val<uint32_t>(a++), rye = get_arg_val<uint32_t>(a++);
    const uint32_t n_row = get_arg_val<uint32_t>(a++);
    const uint32_t base = get_arg_val<uint32_t>(a++);          // the row buffer
    const uint32_t tg = get_arg_val<uint32_t>(a++);
    const uint32_t m_rows = get_arg_val<uint32_t>(a++);        // tile rows that exist on this core

    volatile uint32_t* const tw = reinterpret_cast<volatile uint32_t*>(tg + T_W);
    volatile uint32_t* const tr = reinterpret_cast<volatile uint32_t*>(tg + T_ROW);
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

    uint32_t toks = 0, sent = 0, pushed = 0;
    bool w_ok = false;
    for (uint32_t it = 0; sent < m_rows || pushed < m_rows; it++) {
        if (toks < m_rows && tok.pages_available_at_front(1)) { // a row is packed
            tok.pop_front(1);
            EF_TS(1 + toks);                                   // 1..5
            toks++;
        }
        if (sent < toks && (cx == 0 || tr[(sent * NX + cx - 1) * 4] != 0)) {
            const uint32_t ad = base + cx * XS + sent * ROW_B;
            noc_async_write_multicast(ad, get_noc_multicast_addr(rxs, rys, rxe, rye, ad), ROW_B, n_row - 1);
            // (the tag has to follow the data on the same path and virtual channel)
            noc_async_write_multicast_loopback_src(tg + T_ONE, get_noc_multicast_addr(rxs, rys, rxe, rye, tg + T_ROW + (sent * NX + cx) * 16),
                                                   4, n_row);
            sent++;
        }
        if (pushed < m_rows) {
            if (!w_ok) {
                uint32_t n = 0;
                for (uint32_t c = 0; c < NY; c++) {
                    n += tw[c * 4];
                }
                w_ok = n == NY;
#ifdef EF_DEBUG
                if (w_ok) {
                    EF_TS(13);                                 // weights in
                }
#endif
            }
            if (w_ok) {
                uint32_t n = 0;
                for (uint32_t c = 0; c < NX; c++) {
                    n += tr[(pushed * NX + c) * 4];
                }
                if (n == NX) {
                    EF_TS(6 + pushed);                         // 6..10: row complete here
                    rx.reserve_back(1);
                    rx.push_back(1);
                    pushed++;
                }
            }
        }
#ifdef EF_DEBUG
        if (it > 40000000) {                                   // never hang while debugging: leave a mark instead
            ts[11] = 0xDEAD0000u | (toks << 8) | (sent << 4) | pushed;
            break;
        }
#endif
    }
    // Everything of this call has arrived here, and this core's weight kernel is past its last wait: reset.
    for (uint32_t c = 0; c < m_rows * NX; c++) {
        tr[c * 4] = 0;
    }
    for (uint32_t c = 0; c < NY; c++) {
        tw[c * 4] = 0;
    }
    noc_async_write_barrier();
    EF_TS(12);
}
