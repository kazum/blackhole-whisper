// Data movement of a core that computes moved attention jobs (kernels/e7_help.h): the helper of a column in the spare
// core column, or (without the weight prefetch, which otherwise carries it: epf_dm.cpp) the column's last core.
// Runtime args: the role's (e7_help.h) from index 0; E7_STAMP (probe): then the NoC x, y and address of 16 B that get
// [start, reads in, end, 0] (wall clock), and a local 16-B scratch address.
// E7_XFER (probe): only the reads, no compute kernel to tell or to wait for.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "internal/risc_attribs.h"
#include "e7_help.h"

void kernel_main() {
    constexpr uint32_t cb_go = get_named_compile_time_arg_val("cb_go");
    constexpr uint32_t cb_done = get_named_compile_time_arg_val("cb_done");
    e7::Role role;
    role.init(0);
#ifdef E7_STAMP
    volatile tt_reg_ptr uint32_t* const clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t t0 = clk[0];
    uint32_t t1 = 0;
#endif
    role.start();
#ifdef E7_XFER
    noc_async_read_barrier();
#ifdef E7_STAMP
    t1 = clk[0];
#endif
#else
    DataflowBuffer go(cb_go);
    DataflowBuffer done(cb_done);
    while (!role.finished()) {
#ifdef E7_STAMP
        const uint32_t s = role.st;
#endif
        role.step(go, done);
#ifdef E7_STAMP
        if (s == 1 && role.st == 2) {
            t1 = clk[0];
        }
#endif
    }
#endif
    noc_async_write_barrier();
#ifdef E7_STAMP
    uint32_t a = role.jobs + 6 * role.nq;
    const uint32_t sx = get_arg_val<uint32_t>(a), sy = get_arg_val<uint32_t>(a + 1), sa = get_arg_val<uint32_t>(a + 2);
    const uint32_t loc = get_arg_val<uint32_t>(a + 3);
    volatile uint32_t* const w = reinterpret_cast<volatile uint32_t*>(loc);
    w[0] = t0, w[1] = t1, w[2] = clk[0], w[3] = 0;
    noc_async_write(loc, get_noc_addr(sx, sy, sa), 16);
    noc_async_write_barrier();
#endif
}
