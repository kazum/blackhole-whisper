// Lays out the DRAM part of the vocabulary table for vp_rd.cpp (once per table; runs on every streaming core for its
// own columns): the kp x nstr tiles of a piece, inner tile major, become one DRAM page.
// src: [1,1,1280,32 ns] 8-bit tiles (one tile per page), dst: pages that hold a piece.
// Piece p of a core is page `page0 + p * stride`.
// Runtime args: first tile column in src, nstr, kp, first page, page stride, tile columns of src, src address, dst address.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    constexpr uint32_t cb_buf = get_named_compile_time_arg_val("cb_buf");
    constexpr uint32_t TILE = 1088;
    constexpr uint32_t KT = 40;
    constexpr auto s_args = TensorAccessorArgs<0>();
    constexpr auto d_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    uint32_t a = 0;
    const uint32_t col0 = get_arg_val<uint32_t>(a++);
    const uint32_t nstr = get_arg_val<uint32_t>(a++);
    const uint32_t kp = get_arg_val<uint32_t>(a++);
    const uint32_t page0 = get_arg_val<uint32_t>(a++);
    const uint32_t stride = get_arg_val<uint32_t>(a++);
    const uint32_t ns = get_arg_val<uint32_t>(a++);
    const auto src = TensorAccessor(s_args, get_arg_val<uint32_t>(a++));
    const auto dst = TensorAccessor(d_args, get_arg_val<uint32_t>(a++));
    DataflowBuffer b(cb_buf);
    const uint32_t buf = b.get_write_ptr();
    for (uint32_t k = 0, p = 0; k < KT && nstr; k += kp, p++) {
        for (uint32_t kk = 0; kk < kp; kk++) {
            for (uint32_t j = 0; j < nstr; j++) {
                noc_async_read(src.get_noc_addr((k + kk) * ns + col0 + j), buf + (kk * nstr + j) * TILE, TILE);
            }
        }
        noc_async_read_barrier();
        noc_async_write(buf, dst.get_noc_addr(page0 + p * stride), kp * nstr * TILE);
        noc_async_write_barrier();
    }
}
