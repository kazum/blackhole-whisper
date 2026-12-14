// Probe: out[0, 0:64] = x @ W on one core, x = 1280 values (40 inner tiles) held locally, W resident (40 x 2 tiles).
// The tile shape of cb_x comes from its descriptor: 32x32 tiles with the data in row 0, or 1x32 tiles.
#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
    constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t KT = get_named_compile_time_arg_val("kt");
    constexpr uint32_t CT = get_named_compile_time_arg_val("ct");
    constexpr uint32_t REP = get_named_compile_time_arg_val("rep");      // repeat the matmul (timing: slope over rep)
#ifdef TM_ROW_MOP
    constexpr bool row_mop = true;
#else
    constexpr bool row_mop = false;
#endif
    DataflowBuffer out_dfb(cb_out);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_out);
    matmul_block_init<row_mop>(cb_x, cb_w, 0, CT, 1, KT);
    for (uint32_t r = 0; r < REP; r++) {
        tile_regs_acquire();
        matmul_block_k<row_mop>(cb_x, cb_w, 0, 0, 0, 0, CT, 1, KT, KT, CT);
        tile_regs_commit();
        out_dfb.reserve_back(CT);
        tile_regs_wait();
        pack_block(0, cb_out, CT);
        tile_regs_release();
        out_dfb.push_back(CT);
        out_dfb.wait_front(CT);
        out_dfb.pop_front(CT);
    }
}
