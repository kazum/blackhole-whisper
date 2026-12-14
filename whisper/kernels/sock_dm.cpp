// sock_probe.py: a data movement kernel standing in for one token step. Every core spins SPIN wall-clock ticks; then
// logical core (0,0) bumps a step counter and writes a 64-byte page [counter, value, device tick, 0...] into its state
// shard (common arg 1) and, by MODE:
//   0: nothing more (the host reads the page with from_device + record_event, or polls it over PCIe);
//   1: sends the page to the host through a D2H socket (common arg 0 = socket config address).
// State shard words: [0] counter, [16..31] the page.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/socket_api.h"
void kernel_main() {
    volatile tt_reg_ptr uint32_t* const clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
#ifdef SPIN
    const uint32_t t0 = clk[0];
    while (clk[0] - t0 < SPIN) {
    }
#endif
    if (get_absolute_logical_x() != 0 || get_absolute_logical_y() != 0) {
        return;
    }
    const uint32_t st_addr = get_common_arg_val<uint32_t>(1);
    volatile tt_l1_ptr uint32_t* st = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(st_addr);
    invalidate_l1_cache();
    const uint32_t c = st[0] + 1;
    st[17] = c * 7 + 1;
    st[18] = clk[0];
    st[16] = c;  // counter last within the page (the host poller checks it)
    st[0] = c;
#if MODE == 1
    SocketSenderInterface s = create_sender_socket_interface(get_common_arg_val<uint32_t>(0));
    set_sender_socket_page_size(s, 64);
    socket_reserve_pages(s, 1);
    noc_write_init_state<write_cmd_buf>(noc_index, NOC_UNICAST_WRITE_VC);
    const uint64_t dst = ((static_cast<uint64_t>(s.d2h.data_addr_hi) << 32) | s.downstream_fifo_addr) + s.write_ptr;
    noc_wwrite_with_state<noc_mode, write_cmd_buf, CQ_NOC_SNDL, CQ_NOC_SEND, CQ_NOC_WAIT, true, false>(
        noc_index, st_addr + 64, s.d2h.pcie_xy_enc, dst, 64, 1);
    noc_async_write_barrier();
    socket_push_pages(s, 1);
    socket_notify_receiver(s);
    noc_async_write_barrier();
    update_socket_config(s);
#endif
}
