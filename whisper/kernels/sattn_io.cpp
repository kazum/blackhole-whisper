// Data movement for the self-attention program (sattn_compute.cpp), one head per core.
//   1. read the position from its tensor in DRAM
//   2. from the layer core that holds this head's [q | k | v] tiles: q into cb_in, and tile row 0 of k and v straight
//      into row `pos` of the resident caches
//   3. write the mask row for the last key tile in use
//   4. after the compute kernel: tile row 0 of the result goes back into the q tiles on the layer core
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"

void kernel_main() {
    const uint32_t peer_x = get_arg_val<uint32_t>(0);
    const uint32_t peer_y = get_arg_val<uint32_t>(1);
    const uint32_t qkv_addr = get_arg_val<uint32_t>(2);
    const uint32_t k_addr = get_arg_val<uint32_t>(3);
    const uint32_t v_addr = get_arg_val<uint32_t>(4);
    const uint32_t mrow_addr = get_arg_val<uint32_t>(5);
    const uint32_t pos_addr = get_arg_val<uint32_t>(6);
    constexpr auto pos_args = TensorAccessorArgs<0>();
    constexpr uint32_t cb_in = get_named_compile_time_arg_val("cb_in");
    constexpr uint32_t cb_pos = get_named_compile_time_arg_val("cb_pos");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t NT = get_named_compile_time_arg_val("n_tiles");
    constexpr uint32_t tile_bytes = 2048, face_bytes = 512, row_bytes = 32;     // bfloat16
    constexpr uint32_t neg = 0xC61C;                                            // about -1e4 in bfloat16

    Noc noc;
    DataflowBuffer in_dfb(cb_in);
    DataflowBuffer pos_dfb(cb_pos);
    DataflowBuffer out_dfb(cb_out);
    const UnicastEndpoint peer;

    // the query does not depend on the position: fetch it while the position is read
    in_dfb.reserve_back(2);
    noc.async_read(peer, CoreLocalMem<uint32_t>(in_dfb.get_write_ptr()), 2 * tile_bytes,
                   {.noc_x = peer_x, .noc_y = peer_y, .addr = qkv_addr}, {});
    pos_dfb.reserve_back(1);
    const uint32_t pos_ptr = pos_dfb.get_write_ptr();
    const auto pos_acc = TensorAccessor(pos_args, pos_addr);
    noc.async_read(pos_acc, CoreLocalMem<uint32_t>(pos_ptr), 16, {.page_id = 0}, {});
    noc.async_read_barrier();
    uint32_t pos = *reinterpret_cast<volatile uint32_t*>(pos_ptr);
    if (pos >= NT * 32) {
        pos = NT * 32 - 1;
    }
    const uint32_t c = pos >> 5, r = pos & 31;
    const uint32_t row_off = (r >> 4) * 2 * face_bytes + (r & 15) * row_bytes;  // row r of the left face of a tile

    for (uint32_t j = 0; j < 2; j++) {
        for (uint32_t f = 0; f < 2; f++) {
            const uint32_t src = qkv_addr + f * face_bytes;                     // row 0 of face f of a source tile
            noc.async_read(peer, CoreLocalMem<uint32_t>(k_addr + (j * NT + c) * tile_bytes + row_off + f * face_bytes),
                           row_bytes, {.noc_x = peer_x, .noc_y = peer_y, .addr = src + (2 + j) * tile_bytes}, {});
            noc.async_read(peer, CoreLocalMem<uint32_t>(v_addr + (c * 2 + j) * tile_bytes + row_off + f * face_bytes),
                           row_bytes, {.noc_x = peer_x, .noc_y = peer_y, .addr = src + (4 + j) * tile_bytes}, {});
        }
    }
    volatile uint32_t* m = reinterpret_cast<volatile uint32_t*>(mrow_addr);
    for (uint32_t w = 0; w < 16; w++) {                                         // two columns per word
        const uint32_t lo = 2 * w <= r ? 0 : neg, hi = 2 * w + 1 <= r ? 0 : neg;
        m[(w >> 3) * (face_bytes / 4) + (w & 7)] = lo | (hi << 16);
    }
    noc.async_read_barrier();
    pos_dfb.push_back(1);
    in_dfb.push_back(2);

    out_dfb.wait_front(2);
    const uint32_t res = out_dfb.get_read_ptr();
    for (uint32_t t = 0; t < 2; t++) {
        for (uint32_t f = 0; f < 2; f++) {
            const uint32_t off = t * tile_bytes + f * face_bytes;
            noc.async_write(CoreLocalMem<uint32_t>(res + off), peer, row_bytes, {},
                            {.noc_x = peer_x, .noc_y = peer_y, .addr = qkv_addr + off});
        }
    }
    noc.async_write_barrier();
    out_dfb.pop_front(2);
}
