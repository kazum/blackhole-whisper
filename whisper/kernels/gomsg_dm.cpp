// Probe: copy this core's go-message slots (they carry the dispatch core's NOC coordinates, the target of the
// worker's "done") and its own NOC coordinates to an L1 buffer (common runtime argument 0).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "hostdev/dev_msgs.h"
void kernel_main() {
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(0));
    const uint32_t idx = *GET_MAILBOX_ADDRESS_DEV(go_message_index);
    for (uint32_t k = 0; k < 8; k++) {
        out[k] = GET_MAILBOX_ADDRESS_DEV(go_messages[idx])->slot[k].all;
    }
    out[8] = my_x[0];
    out[9] = my_y[0];
    out[10] = idx;
    out[11] = *GET_MAILBOX_ADDRESS_DEV(launch_msg_rd_ptr);
}
