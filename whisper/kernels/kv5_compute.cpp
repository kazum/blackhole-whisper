// Cross-attention K/V layout program (enc_kv5.py, ENC_KV=v5), compute: the nk K tiles of this core are transposed
// (the unpacker's tile transpose, as tt-metal's nlp_create_qkv_heads transpose_k_heads kernel), then the nv V tiles
// copied, every tile packed to cb_out, whose format is bfloat8_b: the packer's conversion, as in ttnn.typecast
// bfloat16 -> bfloat8_b (an unpack, a data copy into DEST and a pack; no SFPU work). 16-bit DEST.
// Runtime args: nk, nv.
#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/transpose.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/dataflow/dataflow_buffer.h"

namespace {
constexpr uint32_t cb_in = get_named_compile_time_arg_val("cb_in");
constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
constexpr uint32_t D = get_named_compile_time_arg_val("dblk");      // tiles per DEST acquisition (at most)
constexpr uint32_t CAP = get_named_compile_time_arg_val("cap");     // tiles of cb_in and of cb_out (the same)

// a block of tiles never wraps around the end of the rings: pos = ring position of the front (both rings move together)
template <bool TR>
inline void run(uint32_t n, uint32_t& pos) {
    DataflowBuffer in(cb_in);
    DataflowBuffer out(cb_out);
    for (uint32_t t = 0, b = 0; t < n; t += b) {
        b = n - t < D ? n - t : D;
        b = CAP - pos < b ? CAP - pos : b;
        pos = pos + b == CAP ? 0 : pos + b;
        in.wait_front(b);
        out.reserve_back(b);
        tile_regs_acquire();
        for (uint32_t k = 0; k < b; k++) {
            if constexpr (TR) {
                transpose_tile(cb_in, k, k);
            } else {
                copy_tile(cb_in, k, k);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < b; k++) {
            pack_tile<true>(k, cb_out, k);
        }
        tile_regs_release();
        out.push_back(b);
        in.pop_front(b);
    }
}
}  // namespace

void kernel_main() {
    const uint32_t nk = get_arg_val<uint32_t>(0);
    const uint32_t nv = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(cb_in, cb_out);
    uint32_t pos = 0;
    transpose_init(cb_in);
    run<true>(nk, pos);
    copy_init(cb_in);
    run<false>(nv, pos);
}
