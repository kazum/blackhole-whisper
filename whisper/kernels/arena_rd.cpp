// Arena restore (sram_decoder.Arena.restore, ARENA_RD=1): this core reads its slice of the arena's DRAM image, page by
// page, straight to the slice's L1 addresses. Both data movement processors run this kernel, each on its own NoC:
// of every 8 pages (in reading order) processor 0 takes the first `sh0`. The reading order is rotated per core so
// that the cores do not walk the DRAM banks in step.
//
// Tensors that are rewritten after every restore (the cross-attention keys / values of the utterance, views inside
// the slice) come from their own DRAM tensors in the same program instead of the image: the image's pages that lie
// inside such a view are not read at all, the pages that share bytes with one are read by processor 0 before it
// reads the views' tiles (so nothing of the image lands on them afterwards); processor 1 touches neither.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t PAGE = get_named_compile_time_arg_val("page");
    constexpr uint32_t TPAGE = get_named_compile_time_arg_val("tpage");  // bytes of a tile of the views
    constexpr uint32_t Q = get_named_compile_time_arg_val("q");          // requests between two barriers
    constexpr uint32_t WHO = get_named_compile_time_arg_val("who");
    constexpr uint32_t NR = get_named_compile_time_arg_val("nr");        // ranges of pages inside views (per core)
    constexpr uint32_t NV = get_named_compile_time_arg_val("nv");        // views (per core)
    constexpr auto t_args = TensorAccessorArgs<0>();
    constexpr auto k_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    uint32_t a = 0;
    const uint32_t page0 = get_arg_val<uint32_t>(a++);                   // first page of this core's slice
    const uint32_t n = get_arg_val<uint32_t>(a++);                       // pages of the slice
    const uint32_t dst = get_arg_val<uint32_t>(a++);                     // L1 address of the slice
    const uint32_t rot = get_arg_val<uint32_t>(a++);
    const uint32_t sh0 = get_arg_val<uint32_t>(a++);
    const auto t = TensorAccessor(t_args, get_arg_val<uint32_t>(a++));
    uint32_t lo[NR + 1], hi[NR + 1];                                     // pages lo .. hi - 1 lie inside views
    for (uint32_t r = 0; r < NR; r++) {
        lo[r] = get_arg_val<uint32_t>(a++);
        hi[r] = get_arg_val<uint32_t>(a++);
    }
    uint32_t q = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t j = i + rot;
        if (j >= n) {
            j -= n;
        }
        bool inside = false, edge = false;
        for (uint32_t r = 0; r < NR; r++) {
            inside |= j >= lo[r] && j < hi[r];
            edge |= j + 1 == lo[r] || j == hi[r];
        }
        if (inside || (edge ? WHO != 0 : ((i & 7) < sh0) != (WHO == 0))) {
            continue;
        }
        noc_async_read(t.get_noc_addr(page0 + j), dst + j * PAGE, PAGE);
        if (++q == Q) {
            noc_async_read_barrier();
            q = 0;
        }
    }
    noc_async_read_barrier();
    if (WHO == 0) {
        // the views' tiles, all by processor 0, whose image pages have arrived by now (the tiles split between the
        // two processors where no page is shared: measured slower, 0.45 against 0.415 ms)
        for (uint32_t v = 0; v < NV; v++) {
            const uint32_t kind = get_arg_val<uint32_t>(a++);            // 0: laid out as the first view, 1: as the second
            const uint32_t addr = get_arg_val<uint32_t>(a++);
            const uint32_t tile0 = get_arg_val<uint32_t>(a++);
            const uint32_t cnt = get_arg_val<uint32_t>(a++);
            const uint32_t to = get_arg_val<uint32_t>(a++);
            const auto sk = TensorAccessor(k_args, addr);
            const auto sv = TensorAccessor(v_args, addr);
            for (uint32_t i = 0; i < cnt; i++) {
                noc_async_read(kind == 0 ? sk.get_noc_addr(tile0 + i) : sv.get_noc_addr(tile0 + i), to + i * TPAGE, TPAGE);
                if (++q == Q) {
                    noc_async_read_barrier();
                    q = 0;
                }
            }
        }
        noc_async_read_barrier();
    }
}
