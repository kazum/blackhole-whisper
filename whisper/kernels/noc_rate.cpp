// Probe: what a core's NIUs and the NoC links carry (noc_rate_probe.py). One kernel on every core of the grid, on the
// first data movement processor; it may use the NIU of either NoC (the other processor runs nothing).
// A sender issues n writes of `size` bytes from `src` to `dst + k * step` of one core (kind 0) or of the other cores
// of a rectangle (kind 1), on NoC `sel` (0 / 1; 2: transfer k of the core at chain position pos goes to NoC
// (k * len + pos) & 1). With len > 0 the senders form a chain as the encoder's weight kernels do: piece
// idx = k * len + pos is sent when the tag of piece idx - lead has arrived, and is followed by its own tag (a
// multicast with loopback to the same rectangle, on the same NoC).
// status words: 0 start, 1 first write issued, 2 last write issued, 3 all writes acknowledged, 4 ticks spent waiting
// for tags, 15 marker.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "internal/risc_attribs.h"

void kernel_main() {
    uint32_t a = 0;
    const uint32_t role = get_arg_val<uint32_t>(a++);
    const uint32_t n = get_arg_val<uint32_t>(a++);
    const uint32_t size = get_arg_val<uint32_t>(a++);
    const uint32_t kind = get_arg_val<uint32_t>(a++);
    const uint32_t sel = get_arg_val<uint32_t>(a++);
    const uint32_t src = get_arg_val<uint32_t>(a++);
    const uint32_t dst = get_arg_val<uint32_t>(a++);
    const uint32_t st_addr = get_arg_val<uint32_t>(a++);
    const uint32_t pos = get_arg_val<uint32_t>(a++);
    const uint32_t len = get_arg_val<uint32_t>(a++);
    const uint32_t lead = get_arg_val<uint32_t>(a++);
    const uint32_t tags = get_arg_val<uint32_t>(a++);
    const uint32_t one = get_arg_val<uint32_t>(a++);
    const uint32_t ndst = get_arg_val<uint32_t>(a++);
    const uint32_t step = get_arg_val<uint32_t>(a++);
    const uint32_t delay = get_arg_val<uint32_t>(a++);
    const uint32_t link = get_arg_val<uint32_t>(a++);       // 1: a piece and its tag (free mode: all n writes) as linked transactions
    uint32_t rc[2][4];
    for (uint32_t j = 0; j < 2; j++) {
        for (uint32_t i = 0; i < 4; i++) {
            rc[j][i] = get_arg_val<uint32_t>(a++);
        }
    }
    volatile tt_reg_ptr uint32_t* const clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    volatile uint32_t* const st = reinterpret_cast<volatile uint32_t*>(st_addr);
    volatile uint32_t* const tg = reinterpret_cast<volatile uint32_t*>(tags);
    *reinterpret_cast<volatile uint32_t*>(one) = 1;
    st[0] = clk[0];
    if (role == 0) {
        st[15] = 0xC0DE0000u;
        return;
    }
    const uint32_t o = 1 - noc_index;
    noc_nonposted_writes_num_issued[o] = NOC_STATUS_READ_REG(o, NIU_MST_NONPOSTED_WR_REQ_SENT);
    noc_nonposted_writes_acked[o] = NOC_STATUS_READ_REG(o, NIU_MST_WR_ACK_RECEIVED);
    if (delay) {
        const uint32_t t0 = clk[0];
        while (clk[0] - t0 < delay) {
        }
    }
    uint32_t waited = 0;
    for (uint32_t k = 0; k < n; k++) {
        const uint32_t idx = len ? k * len + pos : k;
        const uint32_t nn = sel == 2 ? (idx & 1) : sel;
        if (len && idx >= lead) {
            const uint32_t t0 = clk[0];
            while (tg[(idx - lead) * 4] == 0) {
            }
            waited += clk[0] - t0;
        }
        if (k == 0) {
            st[1] = clk[0];
        }
        if (kind == 0) {
            noc_async_write(src, get_noc_addr(rc[nn][0], rc[nn][1], dst + k * step, nn), size, nn);
        } else {
            noc_async_write_multicast(
                src, get_noc_multicast_addr(rc[nn][0], rc[nn][1], rc[nn][2], rc[nn][3], dst + k * step, nn), size, ndst,
                link && (len || k + (sel == 2 ? 2 : 1) < n), nn);    // (the last write on a NoC closes its link)
        }
        if (len) {
            noc_async_write_multicast_loopback_src(
                one, get_noc_multicast_addr(rc[nn][0], rc[nn][1], rc[nn][2], rc[nn][3], tags + idx * 16, nn), 4, ndst + 1, false, nn);
        }
    }
    st[2] = clk[0];
    noc_async_write_barrier(noc_index);
    while (!ncrisc_noc_nonposted_writes_flushed(o)) {
    }
    st[3] = clk[0];
    st[4] = waited;
    st[15] = 0xC0DE0001u;
}
