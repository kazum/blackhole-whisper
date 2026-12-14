// Data movement, processor 0 / NoC 0, of the encoder Q/K/V program (compute side: eq_compute.cpp; weights:
// efc1_w.cpp on processor 1), one kernel on every core of the 10 x 10 grid. As efc1_io.cpp (see there: x multicast
// along the row, tags, weight tokens, slot reuse), plus the output: core (cx, cy) computes q, k and v (group 0, 1, 2)
// of the heads 2cx and 2cx + 1 for its tile rows, and every finished sub-block (4 tiles: 2 heads x 2 tile columns,
// token in cb_tok) goes straight to its pages of the three tensors [1, heads, rows, 64] the attention reads: page
// (head * tile rows + row) * 2 + column, what nlp_create_qkv_heads writes.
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
    constexpr uint32_t M_MAX = get_named_compile_time_arg_val("m_max");
    constexpr uint32_t CT = get_named_compile_time_arg_val("ct");
    constexpr uint32_t TILE_B = get_named_compile_time_arg_val("tile_b");  // bytes of an output tile
    constexpr uint32_t MT = get_named_compile_time_arg_val("mt");          // tile rows of the sequence (47)
    constexpr uint32_t N_ACK = NG > NS ? NG - NS : 0;                      // groups whose end somebody waits for
    constexpr auto q_args = TensorAccessorArgs<0>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();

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
    const uint32_t out_base = get_arg_val<uint32_t>(a++);      // this core's 60 output tiles
    const auto tq = TensorAccessor(q_args, get_arg_val<uint32_t>(a++));
    const auto tk = TensorAccessor(k_args, get_arg_val<uint32_t>(a++));
    const auto tv = TensorAccessor(v_args, get_arg_val<uint32_t>(a++));

    volatile uint32_t* const tx = reinterpret_cast<volatile uint32_t*>(tg);
    volatile uint32_t* const tw = reinterpret_cast<volatile uint32_t*>(tg + T_W);
    volatile uint32_t* const done = reinterpret_cast<volatile uint32_t*>(tg + T_DONE);
    volatile uint32_t* const sem = reinterpret_cast<volatile uint32_t*>(tg + T_SEM);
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

    const uint32_t n_sub = m_rows * NG;
    uint32_t pushed = 0, acked = 0, sent = 0;
    bool x_ok = false;
    for (uint32_t it = 0; pushed < NG || acked < N_ACK || sent < n_sub; it++) {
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
        if (sent < n_sub && tok.pages_available_at_front(1)) { // a sub-block is packed: its 4 tiles to their pages
            tok.pop_front(1);
            const uint32_t g = sent / m_rows, m = sent % m_rows;
            const uint32_t src = out_base + (g * M_MAX + m) * CT * TILE_B;
            for (uint32_t i = 0; i < CT; i++) {
                const uint32_t page = ((2 * cx + i / 2) * MT + cy * M_MAX + m) * 2 + (i & 1);
                const uint64_t dst = g == 0 ? tq.get_noc_addr(page) : g == 1 ? tk.get_noc_addr(page) : tv.get_noc_addr(page);
                noc_async_write(src + i * TILE_B, dst, TILE_B);
            }
            sent++;
            if (sent == 1) {
                EF_TS(7);                                      // first sub-block out
            }
        }
#ifdef EF_DEBUG
        if (it > 30000000) {
            ts[12] = 0xDEAD0000u | (pushed << 16) | (acked << 8) | sent;
            break;
        }
#endif
    }
    EF_TS(8);                                                  // last sub-block queued
    // Everything of this call has arrived here, and this core's weight kernel is past its last wait: reset.
    for (uint32_t c = 0; c < NX; c++) {
        tx[c * 4] = 0;
    }
    for (uint32_t c = 0; c < NG * NY; c++) {
        tw[c * 4] = 0;
    }
    done[0] = 0;
    if (cy == 0) {
        sem[0] = 0;
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    EF_TS(9);                                                  // everything sent
}
