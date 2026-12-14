// Cross-attention K/V layout program (enc_kv5.py, ENC_KV=v5), data movement processor 1: writes the packed 8-bit
// tiles of cb_out to their pages of the two DRAM results, in the reader's order (this core's K tiles, then its V
// tiles). Input tile (r, c) of f:
//   K, c < 40:  head h = c / 2, tile column j = c % 2 -> keys transposed [1, 20, 64, 1536]: tile (h, j, r) = page 48 c + r
//   V, c >= 40: c' = c - 40, h = c' / 2, j = c' % 2  -> values [1, 20, 1536, 64]: tile (h, r, j) = page 96 h + 2 r + j
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
// KV_WOUT (enc_kv5.py; default): a batch of cb_out is handed back to the compute kernel only when the NIU has finished
// reading its tiles out of L1 (noc_out.h: the outgoing counter of the writes' transaction id is 0). Without it:
// noc_async_writes_flushed(), whose counter the NoC documentation increments before the data reads are complete.
#ifdef KV_WOUT
#include "noc_out.h"
constexpr uint32_t KV_TRID = 1;
#define KV_LEFT() nout::wait_left(KV_TRID)
#else
#define KV_LEFT() noc_async_writes_flushed()
#endif

void kernel_main() {
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t N = get_named_compile_time_arg_val("n");
    constexpr uint32_t NT = get_named_compile_time_arg_val("nt");
    constexpr uint32_t CW = get_named_compile_time_arg_val("cw");
    constexpr uint32_t RT = get_named_compile_time_arg_val("rt");        // tile rows (48)
    constexpr uint32_t B = get_named_compile_time_arg_val("blk");        // tiles per batch (divides the ring)
    constexpr uint32_t PAGE = get_named_compile_time_arg_val("page");    // bytes of an 8-bit tile (1088)
    constexpr auto k_args = TensorAccessorArgs<0>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    const uint32_t i = get_arg_val<uint32_t>(0);
    const auto k = TensorAccessor(k_args, get_arg_val<uint32_t>(1));
    const auto v = TensorAccessor(v_args, get_arg_val<uint32_t>(2));
    DataflowBuffer out(cb_out);
    uint32_t nb = 0;
#ifdef KV_WOUT
    nout::set_trid(KV_TRID);
#endif
    for (uint32_t pass = 0; pass < 2; pass++) {
        for (uint32_t p = i; p < NT; p += N) {
            const uint32_t r = p / CW, c = p - r * CW;
            if ((c < CW / 2) != (pass == 0)) {
                continue;
            }
            out.wait_front(nb + 1);
            const uint32_t src = out.get_read_ptr() + nb * PAGE;
            if (pass == 0) {
                noc_async_write(src, k.get_noc_addr(c * RT + r), PAGE);
            } else {
                const uint32_t cv = c - CW / 2;
                noc_async_write(src, v.get_noc_addr((cv >> 1) * 2 * RT + 2 * r + (cv & 1)), PAGE);
            }
            if (++nb == B) {
                KV_LEFT();
                out.pop_front(B);
                nb = 0;
            }
        }
    }
    if (nb) {
        KV_LEFT();
        out.pop_front(nb);
    }
    noc_async_write_barrier();
#ifdef KV_WOUT
    nout::set_trid(0);
#endif
}
