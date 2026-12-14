// Probe kernel (tagw_probe.py, condition "hammer"): L1 traffic on a receiver core while it takes the probe's slot
// writes. Runs on the second data movement processor with the NoC the probe's kernel does not use: `chunk`-byte
// writes from this core's L1 into its own L1 (through its own NIU, so they take L1 write bandwidth of the same banks)
// and reads back, until `dur` ticks have passed.   args: src, dst, chunk, dur, status address (word 0 C0DE0005, 1 writes, 2 end)
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "internal/risc_attribs.h"

void kernel_main() {
    const uint32_t src = get_arg_val<uint32_t>(0), dst = get_arg_val<uint32_t>(1), chunk = get_arg_val<uint32_t>(2);
    const uint32_t dur = get_arg_val<uint32_t>(3);
    volatile uint32_t* const st = reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(4));
    volatile tt_reg_ptr uint32_t* const clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint64_t to_dst = get_noc_addr(my_x[noc_index], my_y[noc_index], dst, noc_index);
    const uint64_t from_dst = get_noc_addr(my_x[noc_index], my_y[noc_index], dst, noc_index);
    const uint32_t t0 = clk[0];
    uint32_t k = 0;
    while (clk[0] - t0 < dur) {
        noc_async_write(src, to_dst, chunk, noc_index);
        noc_async_read(from_dst, src, chunk, noc_index);
        if ((++k & 3) == 0) {
            noc_async_writes_flushed(noc_index);
            noc_async_read_barrier(noc_index);
        }
    }
    noc_async_write_barrier(noc_index);
    noc_async_read_barrier(noc_index);
    st[1] = k;
    st[2] = clk[0];
    st[0] = 0xC0DE0005u;
}
