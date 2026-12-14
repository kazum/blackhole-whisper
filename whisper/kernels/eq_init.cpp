// Once per encoder run, before the first Q/K/V program: its state tensor on every core (as efc1_init.cpp).
//   bytes 0 .. tg_bytes-1: tags, counters (zero) and the word the tags are copied from (1)
//   then one bfloat16 tile with ones in columns 0 .. ncol-1 (cb_one of eq_compute.cpp)
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t TG_BYTES = get_named_compile_time_arg_val("tg_bytes");
    constexpr uint32_t T_ONE = get_named_compile_time_arg_val("t_one");
    constexpr uint32_t NCOL = get_named_compile_time_arg_val("ncol");
    const uint32_t st = get_arg_val<uint32_t>(0);
    volatile uint32_t* const w = reinterpret_cast<volatile uint32_t*>(st);
    for (uint32_t i = 0; i < (TG_BYTES + 2048) / 4; i++) {
        w[i] = 0;
    }
    w[T_ONE / 4] = 1;
    // a tile is 4 faces of 16 x 16 values; columns 0..15 of the tile are faces 0 (rows 0-15) and 2 (rows 16-31)
    volatile uint16_t* const t = reinterpret_cast<volatile uint16_t*>(st + TG_BYTES);
    for (uint32_t r = 0; r < 16; r++) {
        for (uint32_t c = 0; c < NCOL; c++) {
            t[r * 16 + c] = 0x3F80;
            t[512 + r * 16 + c] = 0x3F80;
        }
    }
}
