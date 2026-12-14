// One-off: lay the fc1 weights out for efc1_w.cpp. A slot (core column cx, group g) holds the output columns
// 16 cx + 4 g .. + 3: 40 x 4 weight tiles in inner-tile order (8-bit, copied byte for byte from the weight tensor),
// then the 4 bias tiles (bfloat16), padded to `slot` bytes. It is stored as NY pieces of `piece` bytes, the piece of
// core row cy in page 100 g + 10 cy + cx: the 100 cores that read at the same time (same g) then use 100 consecutive
// pages, i.e. all DRAM banks evenly. Runs on one core.
// EF_SWAP: the weight tensor is W^T (output tile rows x 40 inner tiles, 8-bit) and the bias tensor one 8-bit tile per
// output tile row; a slot is then 4 rows of 41 tiles: the row's 40 weight tiles in inner-tile order, then its bias tile.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    constexpr uint32_t cb_buf = get_named_compile_time_arg_val("cb_buf");
    constexpr uint32_t SLOT = get_named_compile_time_arg_val("slot");
    constexpr uint32_t KT = get_named_compile_time_arg_val("kt");          // inner tiles (40)
    constexpr uint32_t NT = get_named_compile_time_arg_val("nt");          // output tile columns (160)
    constexpr uint32_t CT = get_named_compile_time_arg_val("ct");          // output columns per page (4)
    constexpr uint32_t WT = get_named_compile_time_arg_val("w_tile");      // bytes of a weight tile (1088)
    constexpr uint32_t BT = get_named_compile_time_arg_val("b_tile");      // bytes of a bias tile (2048)
    constexpr uint32_t PIECE = get_named_compile_time_arg_val("piece");
    constexpr uint32_t NY = get_named_compile_time_arg_val("ny");
    constexpr uint32_t NG = get_named_compile_time_arg_val("ng");
    constexpr uint32_t NXC = NT / CT / NG;                                 // core columns
    constexpr auto w_args = TensorAccessorArgs<0>();
    constexpr auto b_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(0));
    const auto b = TensorAccessor(b_args, get_arg_val<uint32_t>(1));
    const auto g = TensorAccessor(g_args, get_arg_val<uint32_t>(2));

    DataflowBuffer buf(cb_buf);
    buf.reserve_back(1);
    const uint32_t base = buf.get_write_ptr();
    for (uint32_t p = 0; p < NT / CT; p++) {
        const uint32_t n0 = p * CT;
#ifdef EF_SWAP
        for (uint32_t c = 0; c < CT; c++) {
            for (uint32_t k = 0; k < KT; k++) {
                noc_async_read(w.get_noc_addr((n0 + c) * KT + k), base + (c * (KT + 1) + k) * WT, WT);
            }
            noc_async_read(b.get_noc_addr(n0 + c), base + (c * (KT + 1) + KT) * WT, BT);
            noc_async_read_barrier();
        }
#else
        for (uint32_t k = 0; k < KT; k++) {
            for (uint32_t c = 0; c < CT; c++) {
                noc_async_read(w.get_noc_addr(k * NT + n0 + c), base + (k * CT + c) * WT, WT);
            }
            noc_async_read_barrier();
        }
        for (uint32_t c = 0; c < CT; c++) {
            noc_async_read(b.get_noc_addr(n0 + c), base + KT * CT * WT + c * BT, BT);
        }
        noc_async_read_barrier();
#endif
        const uint32_t cx = p / NG, grp = p % NG;
        for (uint32_t cy = 0; cy < NY; cy++) {
            const uint32_t off = cy * PIECE;
            noc_async_write(base + off, g.get_noc_addr(grp * NXC * NY + cy * NXC + cx), cy == NY - 1 ? SLOT - off : PIECE);
        }
        noc_async_write_barrier();
    }
}
