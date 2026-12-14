// DRAM read-rate probe (dram_probe.py): this core reads `n` pages of `page` bytes of a DRAM tensor, `q` requests in
// flight, into q slots of a scratch buffer, and leaves the wall-clock ticks of start and end in the scratch tensor
// (words 0,1 for the first data movement processor, 2,3 for the second).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "internal/risc_attribs.h"

void kernel_main() {
    constexpr uint32_t PAGE = get_named_compile_time_arg_val("page");
    constexpr uint32_t Q = get_named_compile_time_arg_val("q");
    constexpr uint32_t WHO = get_named_compile_time_arg_val("who");
    constexpr auto t_args = TensorAccessorArgs<0>();
    uint32_t a = 0;
    const uint32_t page0 = get_arg_val<uint32_t>(a++);
    const uint32_t n = get_arg_val<uint32_t>(a++);
    const uint32_t scr = get_arg_val<uint32_t>(a++);
    const auto t = TensorAccessor(t_args, get_arg_val<uint32_t>(a++));
    volatile uint32_t* const ts = reinterpret_cast<volatile uint32_t*>(scr);
    volatile tt_reg_ptr uint32_t* const clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t buf = scr + 64 + WHO * Q * PAGE;
    const uint32_t t0 = clk[0];
    for (uint32_t i = 0; i < n; i += Q) {
        for (uint32_t j = 0; j < Q && i + j < n; j++) {
            noc_async_read(t.get_noc_addr(page0 + i + j), buf + j * PAGE, PAGE);
        }
        noc_async_read_barrier();
    }
    ts[2 * WHO] = t0;
    ts[2 * WHO + 1] = clk[0];
}
