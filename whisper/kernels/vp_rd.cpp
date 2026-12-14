// Vocabulary step: streams this core's columns of the DRAM part of the table into cb_ws (vocab_prog.py).
// The table was laid out by vp_pack.cpp: one DRAM page per piece (kp inner tiles x nstr tile columns, 8-bit tiles);
// piece p of this core is page `page0 + p * stride` (piece major, so that the cores reading their p-th piece at the
// same time spread over the DRAM banks). Two requests are in flight at a time; the buffer holds four pieces, so the
// next pair is read while vp_compute.cpp multiplies the pair before.
// Runtime args: first page, page stride, pieces (even), tiles per piece, address of the page tensor.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    constexpr uint32_t cb_ws = get_named_compile_time_arg_val("cb_ws");
    constexpr uint32_t TILE = 1088;
    constexpr auto t_args = TensorAccessorArgs<0>();
    uint32_t a = 0;
    const uint32_t page0 = get_arg_val<uint32_t>(a++);
    const uint32_t stride = get_arg_val<uint32_t>(a++);
    const uint32_t np = get_arg_val<uint32_t>(a++);
    const uint32_t tiles = get_arg_val<uint32_t>(a++);
    const auto t = TensorAccessor(t_args, get_arg_val<uint32_t>(a++));
#ifdef VP_DEBUG
    volatile uint32_t* const ts = reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(a++));
    volatile tt_reg_ptr uint32_t* const clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    ts[8] = clk[0];
#endif
    DataflowBuffer ws(cb_ws);
    for (uint32_t p = 0; p < np; p += 2) {
        ws.reserve_back(2 * tiles);
        const uint32_t dst = ws.get_write_ptr();
        noc_async_read(t.get_noc_addr(page0 + p * stride), dst, tiles * TILE);
        noc_async_read(t.get_noc_addr(page0 + (p + 1) * stride), dst + tiles * TILE, tiles * TILE);
        noc_async_read_barrier();
        ws.push_back(2 * tiles);
#ifdef VP_DEBUG
        if (p == 0) {
            ts[9] = clk[0];
        }
#endif
    }
#ifdef VP_DEBUG
    ts[10] = clk[0];
#endif
}
