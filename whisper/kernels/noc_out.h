// "The NIU has finished reading this write's data from L1": the condition before a write's source is overwritten.
// (ENC_WOUT: the encoder's weight slots, enc_lane.h / efc1_w.cpp / efn_w.cpp; KV_WOUT: kv5_wr.cpp.)
//
// tt-metal's noc_async_writes_flushed() compares NIU_MST_NONPOSTED_WR_REQ_SENT with the writes issued. The NoC
// documentation (WormholeB0/NoC/Counters.md, shared with Blackhole, "Write requests with NOC_CMD_WR_INLINE=false")
// increments that counter "At the initiating NIU, before the data reads from L1 or register space are complete", so
// it does not say that the source may be overwritten. The same section: "At the initiating NIU, as software writes to
// NOC_CMD_CTRL: ... Increment NIU_MST_WRITE_REQS_OUTGOING_ID(NOC_PACKET_TRANSACTION_ID)" and "At the initiating NIU,
// after the data reads from L1 or register space are complete: Decrement NIU_MST_WRITE_REQS_OUTGOING_ID(
// NOC_PACKET_TRANSACTION_ID) by one" (once per packet, as is the increment; a broadcast "counts at the initiating NIU
// as a write request does", once per request packet). So OUTGOING_ID(t) == 0 says: every write this NIU initiated on
// transaction id t has been read out of L1.
// The counter read must come after the NIU has counted the last write: "it suffices to read back from NOC_CMD_CTRL
// (on Blackhole, and use the value read) before performing the first counter read" (Counters.md, warning) - the
// counter is read only behind a branch on that value. Request FIFOs (NIU_CFG_0 bit 16) are off: nothing in tt-metal's
// firmware sets that bit (with them on, a queued request would not be counted yet).
// The transaction id is the sticky NOC_PACKET_TAG field of the write command buffer: set before the writes, back to 0
// behind them (firmware's convention: kernels leave the tags at 0; writes of other kinds go on 0).
#pragma once
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

namespace nout {

// the transaction id of the writes that follow on this processor's write command buffer (waits until the buffer is
// free: no field of a request may change before the NIU has taken it)
inline __attribute__((always_inline)) void set_trid(uint32_t t) { ncrisc_noc_set_transaction_id(noc_index, write_cmd_buf, t); }

// non-blocking: true when every write initiated on transaction id t has been read out of L1
inline __attribute__((always_inline)) bool left(uint32_t t) {
    if (!noc_cmd_buf_ready(noc_index, write_cmd_buf)) {        // (the read-back, used: the counter load follows the branch)
        return false;
    }
    return NOC_STATUS_READ_REG(noc_index, NIU_MST_WRITE_REQS_OUTGOING_ID(t)) == 0;
}

// blocking form
inline __attribute__((always_inline)) void wait_left(uint32_t t) {
    while (!left(t)) {
    }
}

}  // namespace nout
