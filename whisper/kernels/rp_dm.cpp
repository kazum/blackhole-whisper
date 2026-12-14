// replay_probe.py: a data movement kernel that spins SPIN wall-clock ticks (if defined) and carries BLOAT unused
// 4-byte instructions in its text (jumped over), to give the binary a chosen size. STAMP: common runtime argument 0 is
// the address of this core's shard of an L1 log (uint32 words: [0] = count, then (start, end) pairs, at most 1000):
// the kernel appends the wall clock at its first line and after the spin.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#define RP_STR2(x) #x
#define RP_STR(x) RP_STR2(x)
void kernel_main() {
#ifdef STAMP
    volatile tt_reg_ptr uint32_t* const clk0 = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t ts = clk0[0];
#endif
#ifdef BLOAT
    asm volatile("j 1f\n .rept " RP_STR(BLOAT) "\n nop\n .endr\n 1:");
#endif
#ifdef SPIN
    volatile tt_reg_ptr uint32_t* const clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t t0 = clk[0];
    while (clk[0] - t0 < SPIN) {
    }
#endif
#ifdef STAMP
    const uint32_t te = clk0[0];
    volatile tt_l1_ptr uint32_t* lg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(0));
    uint32_t i = lg[0];
    if (i < 1000) {
        lg[2 + 2 * i] = ts;
        lg[3 + 2 * i] = te;
        lg[0] = i + 1;
    }
#endif
}
