// replay_probe.py: a compute kernel that does nothing and carries BLOAT unused 4-byte instructions per TRISC binary
#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#define RP_STR2(x) #x
#define RP_STR(x) RP_STR2(x)
void kernel_main() {
#ifdef BLOAT
    asm volatile("j 1f\n .rept " RP_STR(BLOAT) "\n nop\n .endr\n 1:");
#endif
}
