// Once per encoder run, before the first "add + layer norm" program: the state tensor of every core.
//   zeros (debug words, the tags of the slots), the identity tile, M_MAX selector tiles (tile m: ones in row m)
// A separate program, so that no kernel of the program can start before the tags of its core are zero.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t O_I = get_named_compile_time_arg_val("o_i");
    constexpr uint32_t O_SEL = get_named_compile_time_arg_val("o_sel");
    constexpr uint32_t O_ZERO_END = get_named_compile_time_arg_val("o_zero_end");   // zero everything below this offset
    constexpr uint32_t M_MAX = get_named_compile_time_arg_val("m_max");
    constexpr uint32_t NX = get_named_compile_time_arg_val("nx");
    constexpr uint32_t SLOT = get_named_compile_time_arg_val("slot");
    constexpr uint32_t TAG = get_named_compile_time_arg_val("tag");
    constexpr uint32_t O_OWN = get_named_compile_time_arg_val("o_own");
    constexpr uint32_t O_SL = get_named_compile_time_arg_val("o_sl");
    const uint32_t st = get_arg_val<uint32_t>(0);
    volatile uint32_t* const w = reinterpret_cast<volatile uint32_t*>(st);
    for (uint32_t i = 0; i < O_ZERO_END / 4; i++) {
        w[i] = 0;
    }
    w[(O_OWN + TAG) / 4] = 0;
    for (uint32_t c = 0; c < NX; c++) {
#ifdef ENC_XG
        for (uint32_t k = 0; k < 4; k++) {                     // the eight tag words of the slot (ean_xg.h)
            w[(O_SL + c * SLOT + TAG - 1024) / 4 + 4 * k] = 0;
            w[(O_SL + c * SLOT + TAG) / 4 + 4 * k] = 0;
        }
#else
        w[(O_SL + c * SLOT + TAG) / 4] = 0;
#endif
    }
    // a bfloat16 tile is 4 faces of 16 x 16 values: rows 0-15 x columns 0-15, rows 0-15 x columns 16-31, then rows 16-31
    volatile uint16_t* const id = reinterpret_cast<volatile uint16_t*>(st + O_I);
    for (uint32_t r = 0; r < 16; r++) {
        id[r * 17] = 0x3F80;
        id[768 + r * 17] = 0x3F80;
    }
    for (uint32_t m = 0; m < M_MAX; m++) {
        volatile uint16_t* const s = reinterpret_cast<volatile uint16_t*>(st + O_SEL + m * 2048);
        for (uint32_t c = 0; c < 16; c++) {
            s[m * 16 + c] = 0x3F80;
            s[256 + m * 16 + c] = 0x3F80;
        }
    }
}
