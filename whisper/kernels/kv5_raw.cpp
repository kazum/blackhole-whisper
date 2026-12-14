// Check helper (kv5_dump.py): copies the pages of a tensor (e.g. bfloat8_b tiles, DRAM interleaved) byte for byte into
// a row-major uint32 tensor whose rows are pages of the same size, so that the host can read the stored bytes.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    constexpr uint32_t cb = get_named_compile_time_arg_val("cb");
    constexpr uint32_t PAGE = get_named_compile_time_arg_val("page");
    constexpr auto s_args = TensorAccessorArgs<0>();
    constexpr auto d_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    const uint32_t n = get_arg_val<uint32_t>(0);
    const auto s = TensorAccessor(s_args, get_arg_val<uint32_t>(1));
    const auto d = TensorAccessor(d_args, get_arg_val<uint32_t>(2));
    DataflowBuffer b(cb);
    const uint32_t buf = b.get_write_ptr();
    for (uint32_t i = 0; i < n; i++) {
        noc_async_read(s.get_noc_addr(i), buf, PAGE);
        noc_async_read_barrier();
        noc_async_write(buf, d.get_noc_addr(i), PAGE);
        noc_async_write_barrier();
    }
}
