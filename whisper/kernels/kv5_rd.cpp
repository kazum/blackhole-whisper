// Cross-attention K/V layout program (enc_kv5.py, ENC_KV=v5), data movement processor 0: reads this core's tiles of
// the fused K/V linear output f [1, 1, 1536, 2560] (bfloat16 tiles, L1 interleaved, 48 x 80 tiles, tile (r, c) = page
// 80 r + c) into cb_in, the K tiles (c < 40) first, then the V tiles. Core i takes the pages i, i + N, i + 2N, ...
// (in that order within each pass); the compute kernel and the writer walk the same list.
// V's rows >= S_ENC (the padded frames, which hold the bias) are cleared here: the tile row that contains S_ENC gets
// its rows S_ENC - 32 r .. 31 zeroed after the read, tile rows wholly past S_ENC are not read but written as zeros.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

constexpr uint32_t TILE = 2048, FACE = 512, FROW = 32;   // bytes: tile, face, one face row (16 bfloat16)

inline void zero_rows(uint32_t tile, uint32_t r0) {      // rows r0 .. 31 of a bfloat16 tile
    for (uint32_t r = r0; r < 32; r++) {
        for (uint32_t h = 0; h < 2; h++) {
            volatile tt_l1_ptr uint32_t* d =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile + (r < 16 ? h : 2 + h) * FACE + (r & 15) * FROW);
            for (uint32_t k = 0; k < FROW / 4; k++) {
                d[k] = 0;
            }
        }
    }
}

void kernel_main() {
    constexpr uint32_t cb_in = get_named_compile_time_arg_val("cb_in");
    constexpr uint32_t N = get_named_compile_time_arg_val("n");          // cores
    constexpr uint32_t NT = get_named_compile_time_arg_val("nt");        // tiles of f (3840)
    constexpr uint32_t CW = get_named_compile_time_arg_val("cw");        // tile columns of f (80)
    constexpr uint32_t S_ENC = get_named_compile_time_arg_val("s_enc");  // frames (1500)
    constexpr uint32_t B = get_named_compile_time_arg_val("blk");        // tiles per batch
    constexpr auto f_args = TensorAccessorArgs<0>();
    const uint32_t i = get_arg_val<uint32_t>(0);
    const auto f = TensorAccessor(f_args, get_arg_val<uint32_t>(1));
    DataflowBuffer in(cb_in);
    uint32_t nb = 0, wp = 0;
    uint32_t fix_r0[B], fix_n = 0;          // tiles of the batch whose rows from r0 on are cleared after the read
    uint32_t fix_at[B];
    for (uint32_t pass = 0; pass < 2; pass++) {
        for (uint32_t p = i; p < NT; p += N) {
            const uint32_t r = p / CW, c = p - r * CW;
            if ((c < CW / 2) != (pass == 0)) {
                continue;
            }
            if (nb == 0) {
                in.reserve_back(B);
                wp = in.get_write_ptr();
            }
            const uint32_t at = wp + nb * TILE;
            if (pass == 1 && 32 * r >= S_ENC) {
                zero_rows(at, 0);
            } else {
                noc_async_read(f.get_noc_addr(p), at, TILE);
                if (pass == 1 && 32 * (r + 1) > S_ENC) {
                    fix_at[fix_n] = at;
                    fix_r0[fix_n++] = S_ENC - 32 * r;
                }
            }
            if (++nb == B) {
                noc_async_read_barrier();
                for (uint32_t k = 0; k < fix_n; k++) {
                    zero_rows(fix_at[k], fix_r0[k]);
                }
                fix_n = 0;
                in.push_back(B);
                nb = 0;
            }
        }
    }
    if (nb) {
        noc_async_read_barrier();
        for (uint32_t k = 0; k < fix_n; k++) {
            zero_rows(fix_at[k], fix_r0[k]);
        }
        in.push_back(nb);
    }
}
