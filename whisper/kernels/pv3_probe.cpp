// pv3_probe.py: p @ V of the cross attention, today's form (ct = 2 from the layer's contiguous V, then the sum as a
// separate p @ ones2) against one matmul with three output columns [V-left, ones, V-right] read from a nine-plane
// buffer with an in1 column stride (matmul_set_in1_column_stride). In0 = the 16x32 p views as in da_compute.cpp.
// Runs: for layer d = 1..4, A then B (with REPS repetitions each); the first repetition packs its three DEST tiles
// (float32) to cb_out. Math-thread wall-clock samples before / after each run go to the stamp tile (arg 0).
#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/experimental/matmul_custom.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/dataflow_buffer.h"

inline void ts(uint32_t i) {
    MATH(({
        ckernel::tensix_sync();
        reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(0))[i] =
            *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    }));
}

void kernel_main() {
    constexpr uint32_t cb_p = 0;     // 4 views, 16x32
    constexpr uint32_t cb_v = 4;     // 4 layers' V, [48 x 2] tiles, bfloat8_b
    constexpr uint32_t cb_pl = 8;    // nine planes of 48 tiles, bfloat8_b
    constexpr uint32_t cb_ones2 = 9;
    constexpr uint32_t cb_out = 10;
    constexpr uint32_t NG = 12;
    constexpr uint32_t PLANE = 48;
    constexpr uint32_t REPS = get_compile_time_arg_val(0);
    constexpr uint32_t MODE = get_compile_time_arg_val(1);   // 0: A/B as described; 1: B without the restore (check)

    DataflowBuffer out_dfb(cb_out);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_p, cb_v, cb_out);
    reconfig_data_format(cb_v, cb_p);
    reconfig_tile_shape_srcb(cb_p);
    uint32_t s = 0;
    if constexpr (MODE == 2) {        // runtime args 1..: n, then (start, stride) pairs; ct = 3, one view only
        const uint32_t nr = get_arg_val<uint32_t>(1);
        for (uint32_t r = 0; r < nr; r++) {
            const uint32_t st = get_arg_val<uint32_t>(2 + 2 * r), sd = get_arg_val<uint32_t>(3 + 2 * r);
            tile_regs_acquire();
            matmul_block_init(cb_p, cb_pl, 0, 3, 1, NG);
            matmul_set_in1_column_stride(cb_pl, sd);
            matmul_block_k(cb_p, cb_pl, 0, st, 0, 0, 3, 1, NG, NG, 1);
            matmul_set_in1_column_stride(cb_pl, 1);
            tile_regs_commit();
            tile_regs_wait();
            out_dfb.reserve_back(3);
            pack_block(0, cb_out, 3);
            out_dfb.push_back(3);
            tile_regs_release();
        }
        return;
    }
    for (uint32_t d = 1; d <= 4; d++) {
        for (uint32_t var = 0; var < 2; var++) {
            for (uint32_t rep = 0; rep < REPS; rep++) {
                ts(s++);
                tile_regs_acquire();
                if (var == 0) {
                    const uint32_t cv = cb_v + d - 1;
                    matmul_block_init(cb_p, cv, 0, 2, 1, NG);
                    for (uint32_t i = 0; i < 4; i++) {
                        matmul_block_k(cb_p + i, cv, 0, i * NG * 2, 0, 0, 2, 1, NG, NG, 2);
                    }
                    matmul_block_init(cb_p, cb_ones2, 0, 1, 1, NG);
                    for (uint32_t i = 0; i < 4; i++) {
                        matmul_block_k(cb_p + i, cb_ones2, 0, 0, 2, 0, 1, 1, NG, NG, 0);
                    }
                } else {
                    matmul_block_init(cb_p, cb_pl, 0, 3, 1, NG);
                    matmul_set_in1_column_stride(cb_pl, PLANE * d);
                    for (uint32_t i = 0; i < 4; i++) {
                        matmul_block_k(cb_p + i, cb_pl, 0, (4 - d) * PLANE + i * NG, 0, 0, 3, 1, NG, NG, 1);
                    }
                    if (MODE == 0) {
                        matmul_set_in1_column_stride(cb_pl, 1);
                    }
                }
                ts(s++);
                tile_regs_commit();
                tile_regs_wait();
                if (rep == 0) {
                    out_dfb.reserve_back(3);
                    pack_block(0, cb_out, 3);
                    out_dfb.push_back(3);
                }
                tile_regs_release();
            }
        }
    }
}
