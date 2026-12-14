// Once per encoder run, before the first fc1: the state tensor of the fc1 program on every core.
//   bytes 0 .. tg_bytes-1: tags, counters (zero) and the word the tags are copied from (1)
//   then one bfloat16 tile with ones in column 0 (cb_one of efc1_compute.cpp); swap: in columns 0 and 16
// A separate program, so that no fc1 kernel can start before the tags of its core are zero.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t TG_BYTES = get_named_compile_time_arg_val("tg_bytes");
    constexpr uint32_t T_ONE = get_named_compile_time_arg_val("t_one");
    constexpr bool SWAP = get_named_compile_time_arg_val("swap") != 0;
    const uint32_t st = get_arg_val<uint32_t>(0);
    volatile uint32_t* const w = reinterpret_cast<volatile uint32_t*>(st);
    for (uint32_t i = 0; i < (TG_BYTES + 2048) / 4; i++) {
        w[i] = 0;
    }
    w[T_ONE / 4] = 1;
    // a tile is 4 faces of 16 x 16 values; column 0 of the tile is column 0 of faces 0 (rows 0-15) and 2 (rows 16-31)
    volatile uint16_t* const t = reinterpret_cast<volatile uint16_t*>(st + TG_BYTES);
    for (uint32_t r = 0; r < 16; r++) {
        t[r * 16] = 0x3F80;
        t[512 + r * 16] = 0x3F80;
        if (SWAP) {                       // column 16 = column 0 of faces 1 and 3
            t[256 + r * 16] = 0x3F80;
            t[768 + r * 16] = 0x3F80;
        }
    }
}
