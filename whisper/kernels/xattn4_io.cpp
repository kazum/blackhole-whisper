// Data movement for xattn4_compute.cpp: tile row 0 of the two query tiles goes from the layer core straight into the
// resident buffer [zero tile | q tile 0 | q tile 1] (its other rows are zero and never written), and tile row 0 of
// the result goes back into the query tiles on the layer core.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"

void kernel_main() {
    const uint32_t peer_x = get_arg_val<uint32_t>(0);
    const uint32_t peer_y = get_arg_val<uint32_t>(1);
    const uint32_t q_addr = get_arg_val<uint32_t>(2);
    const uint32_t qpad_addr = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_sync = get_named_compile_time_arg_val("cb_sync");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t tile_bytes = 2048, face_bytes = 512, row_bytes = 32;     // bfloat16

    const Noc noc(0);
    DataflowBuffer sync_dfb(cb_sync);
    DataflowBuffer out_dfb(cb_out);
    const UnicastEndpoint peer;

    for (uint32_t t = 0; t < 2; t++) {
        for (uint32_t f = 0; f < 2; f++) {
            const uint32_t off = t * tile_bytes + f * face_bytes;
            noc.async_read(peer, CoreLocalMem<uint32_t>(qpad_addr + tile_bytes + off), row_bytes,
                           {.noc_x = peer_x, .noc_y = peer_y, .addr = q_addr + off}, {});
        }
    }
    noc.async_read_barrier();
    sync_dfb.reserve_back(1);
    sync_dfb.push_back(1);

    out_dfb.wait_front(2);
    const uint32_t src = out_dfb.get_read_ptr();
    for (uint32_t t = 0; t < 2; t++) {
        for (uint32_t f = 0; f < 2; f++) {
            const uint32_t off = t * tile_bytes + f * face_bytes;
            noc.async_write(CoreLocalMem<uint32_t>(src + off), peer, row_bytes, {},
                            {.noc_x = peer_x, .noc_y = peer_y, .addr = q_addr + off});
        }
    }
    noc.async_write_barrier();
    out_dfb.pop_front(2);
}
