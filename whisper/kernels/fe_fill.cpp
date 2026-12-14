// Shortened conv front end (enc_pipe.EncPipe, FE_SHORT=1): rebuilds the 1500-position embedding F from the output S
// of the two convolutions run on the first m input frames only (m = 2 R, R a multiple of 32; the input frames from
// m - 8 on are one constant column). F = S rows 0 .. R-2, then row R-2 (the constant column) repeated up to
// position 1498, then position 1499 = S row R-1 (the last position sees the same constant input and the zero padding
// on its right in both runs). Rows 1500..1503 (tile padding) are written as zeros (the stock full-length front end
// leaves varying garbage there; nothing downstream reads it: K/V views bit-identical, fe_check.py).
// Both tensors: bfloat16 tiles (32x32, four 16x16 faces), DRAM interleaved, one tile per page, 40 tile columns.
// Each core does one tile column, output tile rows tr0 .. tr1 - 1; with NP = 2 both data movement processors run this
// kernel (each on its own NoC and its own scratch), processor WHO taking the rows tr0 + WHO, tr0 + WHO + 2, ...
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

constexpr uint32_t TILE = 2048, FACE = 512, FROW = 32;   // bytes: tile, face, one face row (16 bfloat16)

// row r (0..31) of a tile: the two half rows (faces 0/1 for r < 16, faces 2/3 after)
inline uint32_t half(uint32_t r, uint32_t h) { return (r < 16 ? h : 2 + h) * FACE + (r & 15) * FROW; }

inline void row_copy(uint32_t dst_tile, uint32_t dr, uint32_t src_tile, uint32_t sr) {
    for (uint32_t h = 0; h < 2; h++) {
        volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile + half(dr, h));
        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_tile + half(sr, h));
        for (uint32_t k = 0; k < FROW / 4; k++) {
            d[k] = s[k];
        }
    }
}

inline void row_zero(uint32_t dst_tile, uint32_t dr) {
    for (uint32_t h = 0; h < 2; h++) {
        volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile + half(dr, h));
        for (uint32_t k = 0; k < FROW / 4; k++) {
            d[k] = 0;
        }
    }
}

void kernel_main() {
    constexpr uint32_t cb_buf = get_named_compile_time_arg_val("cb_buf");
    constexpr uint32_t W = get_named_compile_time_arg_val("wt");      // tile columns (40)
    constexpr uint32_t TS = get_named_compile_time_arg_val("ts");     // tile rows of S (R / 32)
    constexpr uint32_t TF = get_named_compile_time_arg_val("tf");     // tile rows of F (47)
    constexpr uint32_t LAST = get_named_compile_time_arg_val("last"); // row of the last position in F's last tile row (27)
    constexpr uint32_t WHO = get_named_compile_time_arg_val("who");
    constexpr uint32_t NP = get_named_compile_time_arg_val("np");     // processors sharing the rows (1 or 2)
    constexpr uint32_t SLOTS = get_named_compile_time_arg_val("slots"); // scratch tiles per processor
    constexpr auto s_args = TensorAccessorArgs<0>();
    constexpr auto f_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    uint32_t a = 0;
    const uint32_t tc = get_arg_val<uint32_t>(a++);
    const uint32_t tr0 = get_arg_val<uint32_t>(a++);
    const uint32_t tr1 = get_arg_val<uint32_t>(a++);
    const auto s = TensorAccessor(s_args, get_arg_val<uint32_t>(a++));
    const auto f = TensorAccessor(f_args, get_arg_val<uint32_t>(a++));
    DataflowBuffer b(cb_buf);
    const uint32_t T = b.get_write_ptr() + WHO * SLOTS * TILE;     // slot 0: S's last tile row (fixed in place: row 31 := row 30)
    const uint32_t C = T + TILE;              // slot 1: the constant tile
    const uint32_t E = C + TILE;              // slot 2: F's last tile row
    const uint32_t X = E + TILE;              // slots 3..: copied tiles
    const uint32_t cend = tr1 < TS - 1 ? tr1 : TS - 1;      // rows tr0 .. cend - 1 are copies
    const bool need_t = tr1 > TS - 1;         // this core writes a tile row >= TS - 1
    if (need_t) {
        noc_async_read(s.get_noc_addr((TS - 1) * W + tc), T, TILE);
    }
    for (uint32_t tr = tr0 + WHO, i = 0; tr < cend; tr += NP, i++) {
        noc_async_read(s.get_noc_addr(tr * W + tc), X + i * TILE, TILE);
    }
    noc_async_read_barrier();
    if (need_t) {
        for (uint32_t r = 0; r < 32; r++) {
            row_copy(C, r, T, 30);
        }
        if (tr1 == TF) {
            for (uint32_t r = 0; r < 32; r++) {
                if (r < LAST) {
                    row_copy(E, r, T, 30);
                } else if (r == LAST) {
                    row_copy(E, r, T, 31);
                } else {
                    row_zero(E, r);
                }
            }
        }
        row_copy(T, 31, T, 30);
    }
    for (uint32_t tr = tr0 + WHO; tr < tr1; tr += NP) {
        const uint32_t src = tr < TS - 1 ? X + ((tr - tr0) / NP) * TILE : tr == TS - 1 ? T : tr < TF - 1 ? C : E;
        noc_async_write(src, f.get_noc_addr(tr * W + tc), TILE);
    }
    noc_async_write_barrier();
}
