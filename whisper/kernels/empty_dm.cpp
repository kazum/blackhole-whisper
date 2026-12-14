// launch_probe.py: a data movement kernel that does nothing, or (SPIN) nothing for SPIN wall-clock ticks
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
#ifdef SPIN
    volatile tt_reg_ptr uint32_t* const clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t t0 = clk[0];
    while (clk[0] - t0 < SPIN) {
    }
#endif
}
