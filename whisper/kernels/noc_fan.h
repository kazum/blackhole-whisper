// The same bytes to the same local address of n cores: one unicast write per core, as noc_async_write issues them,
// but with the registers that do not change from core to core (control word, source, local destination, length)
// written once. Per core that leaves the destination coordinate, the request and the wait for the command buffer:
// about 10 cycles instead of the 41 of a noc_async_write call (dl_test.py dl_debug=1: a 40-write broadcast of the
// decoder layer took 1.12-1.22 us).
//   coord: runtime-argument index of n words NOC_XY_COORD(x, y) (the host passes (y << 6) | x)
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static_assert(NOC_ADDR_NODE_ID_BITS == 6, "the host encodes the coordinates as (y << 6) | x");
static_assert(NOC_MODE == DM_DEDICATED_NOC, "the counters below are those of the dedicated mode");

// FAN_NOCS=2: the cores with an odd index are written through the NIU of the other NoC (in the dedicated mode it
// belongs to the other data movement processor, which runs no kernel in these programs), so two transactions are
// under way at a time. fan_init() once before the first write, fan_barrier() before the kernel ends.
#ifndef FAN_NOCS
#define FAN_NOCS 1
#endif

// DL_WOUT (fused.py; default 1): a buffer that this processor wrote from on its own NoC is reused (packed into again,
// or handed back to the compute kernel) only when the NIU has finished reading those writes out of L1: the outgoing
// counter of transaction id 0 is 0 (noc_out.h; WormholeB0/NoC/Counters.md: NIU_MST_WRITE_REQS_OUTGOING_ID is
// decremented "after the data reads from L1 or register space are complete", while NIU_MST_NONPOSTED_WR_REQ_SENT, the
// counter of noc_async_writes_flushed(), is incremented "before" they are). No decoder kernel sets a transaction id:
// their writes go on id 0, which firmware clears at start and every kernel that sets another puts back.
// The wait covers every write of this NIU on id 0, i.e. at most more than the writes from the buffer: only longer.
// The other NoC's half of a fan_write is covered by fan_barrier() (its acknowledgements). 0 / undefined: the old wait.
// DL_WOUT=2 (measurement only): tt-metal's noc_async_write_flushed_with_trid(0) instead of nout::wait_left(0).
#if defined(DL_WOUT) && DL_WOUT == 1
#include "noc_out.h"
#define DL_SRC_LEFT() nout::wait_left(0)
#elif defined(DL_WOUT) && DL_WOUT == 2
#define DL_SRC_LEFT() noc_async_write_flushed_with_trid(0)
#else
#define DL_SRC_LEFT() noc_async_writes_flushed()
#endif

inline __attribute__((always_inline)) void fan_init() {
#if FAN_NOCS == 2
    const uint32_t o = 1 - noc_index;
    const uint32_t sent = NOC_STATUS_READ_REG(o, NIU_MST_NONPOSTED_WR_REQ_SENT);
    const uint32_t acked = NOC_STATUS_READ_REG(o, NIU_MST_WR_ACK_RECEIVED);
    noc_nonposted_writes_num_issued[o] = sent;
    noc_nonposted_writes_acked[o] = acked;
#endif
}

inline __attribute__((always_inline)) void fan_barrier() {
#if FAN_NOCS == 2
    while (!ncrisc_noc_nonposted_writes_flushed(1 - noc_index)) {
    }
#endif
}

inline __attribute__((always_inline)) void fan_setup_(uint32_t noc, uint32_t src, uint32_t dst, uint32_t nbytes) {
    constexpr uint32_t buf = write_cmd_buf;
    while (!noc_cmd_buf_ready(noc, buf)) {
    }
    NOC_CMD_BUF_WRITE_REG(
        noc,
        buf,
        NOC_CTRL,
        NOC_CMD_CPY | NOC_CMD_WR | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(NOC_UNICAST_WRITE_VC) | NOC_CMD_RESP_MARKED);
    NOC_CMD_BUF_WRITE_REG(noc, buf, NOC_TARG_ADDR_LO, src);
    NOC_CMD_BUF_WRITE_REG(noc, buf, NOC_RET_ADDR_LO, dst);
    NOC_CMD_BUF_WRITE_REG(noc, buf, NOC_AT_LEN_BE, nbytes);
}

inline __attribute__((always_inline)) void fan_send_(uint32_t noc, uint32_t coord_word) {
    constexpr uint32_t buf = write_cmd_buf;
    while (!noc_cmd_buf_ready(noc, buf)) {
    }
    NOC_CMD_BUF_WRITE_REG(noc, buf, NOC_RET_ADDR_COORDINATE, coord_word);
    NOC_CMD_BUF_WRITE_REG(noc, buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
}

// n even
inline __attribute__((always_inline)) void fan_write(uint32_t coord, uint32_t n, uint32_t src, uint32_t dst, uint32_t nbytes) {
    const uint32_t noc = noc_index;
    fan_setup_(noc, src, dst, nbytes);
#if FAN_NOCS == 2
    const uint32_t o = 1 - noc;
    fan_setup_(o, src, dst, nbytes);
    for (uint32_t c = 0; c < n; c += 2) {
        fan_send_(noc, get_arg_val<uint32_t>(coord + c));
        fan_send_(o, get_arg_val<uint32_t>(coord + c + 1));
    }
    noc_nonposted_writes_num_issued[noc] += n / 2;
    noc_nonposted_writes_acked[noc] += n / 2;
    noc_nonposted_writes_num_issued[o] += n / 2;
    noc_nonposted_writes_acked[o] += n / 2;
#else
    for (uint32_t c = 0; c < n; c++) {
        fan_send_(noc, get_arg_val<uint32_t>(coord + c));
    }
    noc_nonposted_writes_num_issued[noc] += n;
    noc_nonposted_writes_acked[noc] += n;
#endif
}
