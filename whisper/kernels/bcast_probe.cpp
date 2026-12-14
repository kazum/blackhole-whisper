// Probe: broadcast inside a rectangle of cores with NoC multicast, synchronised by tag words. Never hangs: every wait
// is bounded and what was seen is left in the status words behind this core's own slot.
// Every round: the senders (all cores, or only core `sender`) fill their slot with a pattern and write it into slot
// `idx` of the gather buffer of every core of the rectangle, then write a tag word into tags[idx]; every core then
// waits until the tags of all senders carry this round's number. Tags are 16 bytes apart: source and destination
// of a NoC write to L1 must have the same address modulo 16.
//   MODE 0 multicast with loopback (one write reaches all, the sender included)
//   MODE 1 unicast writes to every peer (coordinates in the runtime args)
//   MODE 2 multicast without loopback + a local copy
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t ROUNDS = get_named_compile_time_arg_val("rounds");
    constexpr uint32_t SLOT = get_named_compile_time_arg_val("slot");        // bytes per core
    constexpr uint32_t MODE = get_named_compile_time_arg_val("mode");
    constexpr uint32_t LIMIT = get_named_compile_time_arg_val("limit");      // polling iterations before giving up
    constexpr uint32_t ALL = 0xFFFF;
    const uint32_t idx = get_arg_val<uint32_t>(0);
    const uint32_t n = get_arg_val<uint32_t>(1);
    const uint32_t sender = get_arg_val<uint32_t>(2);
    const uint32_t xs = get_arg_val<uint32_t>(3), ys = get_arg_val<uint32_t>(4);
    const uint32_t xe = get_arg_val<uint32_t>(5), ye = get_arg_val<uint32_t>(6);
    const uint32_t gb = get_arg_val<uint32_t>(7);
    const uint32_t tags = get_arg_val<uint32_t>(8);
    const uint32_t own = get_arg_val<uint32_t>(9);
    volatile uint32_t* t = reinterpret_cast<volatile uint32_t*>(tags);
    volatile uint32_t* o = reinterpret_cast<volatile uint32_t*>(own);
    volatile uint32_t* g = reinterpret_cast<volatile uint32_t*>(gb + idx * SLOT);
    const uint64_t d_addr = get_noc_multicast_addr(xs, ys, xe, ye, gb + idx * SLOT);
    const uint64_t t_addr = get_noc_multicast_addr(xs, ys, xe, ye, tags + idx * 16);
    const bool sends = sender == ALL || sender == idx;

    uint32_t done = 0, missing = 0;
    for (uint32_t r = 1; r <= ROUNDS && missing == 0; r++) {
        if (sends) {
            for (uint32_t w = 0; w < SLOT / 4; w++) {
                o[w] = (r << 24) | (idx << 16) | w;
            }
            o[SLOT / 4] = r;
            if constexpr (MODE == 0) {
                noc_async_write_multicast_loopback_src(own, d_addr, SLOT, n);
                noc_async_write_multicast_loopback_src(own + SLOT, t_addr, 4, n);
            } else if constexpr (MODE == 2) {
                noc_async_write_multicast(own, d_addr, SLOT, n - 1);
                noc_async_write_multicast(own + SLOT, t_addr, 4, n - 1);
                for (uint32_t w = 0; w < SLOT / 4; w++) {
                    g[w] = o[w];
                }
                t[idx * 4] = r;
            } else {
                for (uint32_t c = 0; c < n; c++) {
                    const uint32_t px = get_arg_val<uint32_t>(10 + 2 * c), py = get_arg_val<uint32_t>(11 + 2 * c);
                    noc_async_write(own, get_noc_addr(px, py, gb + idx * SLOT), SLOT);
                    noc_async_write(own + SLOT, get_noc_addr(px, py, tags + idx * 16), 4);
                }
            }
        }
        for (uint32_t it = 0;; it++) {
            uint32_t mask = 0;
            for (uint32_t c = 0; c < n; c++) {
                if ((sender != ALL && c != sender) || t[c * 4] >= r) {
                    mask |= 1u << c;
                }
            }
            if (mask == (1u << n) - 1) {
                done = r;
                break;
            }
            if (it >= LIMIT) {
                missing = ~mask & ((1u << n) - 1);
                break;
            }
        }
    }
    uint32_t flushed = 0;
    for (uint32_t it = 0; it < LIMIT * 8; it++) {
        if (ncrisc_noc_nonposted_writes_flushed(noc_index)) {
            flushed = 1;
            break;
        }
    }
    volatile uint32_t* st = o + SLOT / 4 + 1;
    st[0] = done;
    st[1] = missing;
    st[2] = flushed;
    st[3] = NOC_STATUS_READ_REG(noc_index, NIU_MST_WR_ACK_RECEIVED);
    st[4] = noc_nonposted_writes_acked[noc_index];
    st[5] = 0xC0DE0000 | idx;
}
