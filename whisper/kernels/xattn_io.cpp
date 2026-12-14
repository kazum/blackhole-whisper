// Data movement for the cross-attention program: fetch the query tiles from the layer core that holds them, and
// write tile row 0 of the result into that core's (zero-initialised) result tensor.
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
    const uint32_t a_addr = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_q = get_named_compile_time_arg_val("cb_q");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t n_tiles = 2;
    constexpr uint32_t tile_bytes = 2048;      // bfloat16
    constexpr uint32_t face_bytes = 512, row_bytes = 32;

    const Noc noc(0);
    DataflowBuffer q_dfb(cb_q);
    DataflowBuffer out_dfb(cb_out);
    const UnicastEndpoint peer;

    q_dfb.reserve_back(n_tiles);
    noc.async_read(peer, CoreLocalMem<uint32_t>(q_dfb.get_write_ptr()), n_tiles * tile_bytes,
                   {.noc_x = peer_x, .noc_y = peer_y, .addr = q_addr}, {});
    noc.async_read_barrier();
    q_dfb.push_back(n_tiles);

    out_dfb.wait_front(n_tiles);
    const uint32_t src = out_dfb.get_read_ptr();
    for (uint32_t t = 0; t < n_tiles; t++) {
        for (uint32_t f = 0; f < 2; f++) {      // row 0 of the two top faces
            const uint32_t off = t * tile_bytes + f * face_bytes;
            noc.async_write(CoreLocalMem<uint32_t>(src + off), peer, row_bytes, {},
                            {.noc_x = peer_x, .noc_y = peer_y, .addr = a_addr + off});
        }
    }
    noc.async_write_barrier();
    out_dfb.pop_front(n_tiles);
}
