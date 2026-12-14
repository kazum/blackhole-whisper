// Vocabulary step of the token loop on one core: logits = y @ W for this core's columns of the table (vocab_prog.py).
//   cb_y   the final vector, dense: 1280 bfloat16 values = 40 1x32 tiles, put there by vp_io.cpp
//   VP_RES     cb_wr: `nres` tile columns of the table resident in SRAM, [40 x nres] 8-bit tiles, in blocks of <= 8
//   VP_STREAM  cb_ws: `nstr` (<= 8) tile columns that vp_rd.cpp streams from DRAM in pieces of `kp` inner tiles
//              (a piece = kp x nstr tiles, inner tile major)
// A block is accumulated in DEST (float32) over the 40 inner tiles and packed as 1x32 float32 tiles (dense, 128 B per
// tile column) into cb_out, which is resident: tile column i of the core at byte 128 i (resident columns first).
// After every block a token on cb_tx tells vp_io.cpp that it can be scanned.
// Runtime args: nres, nstr, kp.
#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/dataflow/dataflow_buffer.h"

namespace {
constexpr uint32_t cb_y = get_named_compile_time_arg_val("cb_y");
constexpr uint32_t cb_wr = get_named_compile_time_arg_val("cb_wr");
constexpr uint32_t cb_ws = get_named_compile_time_arg_val("cb_ws");
constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
constexpr uint32_t cb_tx = get_named_compile_time_arg_val("cb_tx");
constexpr uint32_t KT = 40;
constexpr uint32_t BLK = 8;
#ifdef VP_RES
constexpr uint32_t cb_w0 = cb_wr;
#else
constexpr uint32_t cb_w0 = cb_ws;
#endif

inline void block_done(uint32_t o, uint32_t ct) {
    DataflowBuffer tx(cb_tx);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < ct; i++) {
        pack_tile<true>(i, cb_out, o + i);
    }
    tile_regs_release();
    tx.reserve_back(1);
    tx.push_back(1);
}
}  // namespace

void kernel_main() {
    const uint32_t nres = get_arg_val<uint32_t>(0);
    const uint32_t nstr = get_arg_val<uint32_t>(1);
    const uint32_t kp = get_arg_val<uint32_t>(2);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_y, cb_w0, cb_out);
    pack_init(cb_out);
    DataflowBuffer y(cb_y);
    y.wait_front(KT);
#ifdef VP_RES
    for (uint32_t c0 = 0, prev = 0; c0 < nres; c0 += BLK) {
        const uint32_t ct = nres - c0 < BLK ? nres - c0 : BLK;
        if (ct != prev) {
            matmul_block_init(cb_y, cb_wr, 0, ct, 1, KT);
            prev = ct;
        }
        tile_regs_acquire();
        matmul_block_k(cb_y, cb_wr, 0, c0, 0, 0, ct, 1, KT, KT, nres);
        block_done(c0, ct);
    }
#endif
#ifdef VP_STREAM
    if (nstr) {
        DataflowBuffer ws(cb_ws);
        matmul_block_init(cb_y, cb_ws, 0, nstr, 1, KT);
        tile_regs_acquire();
        for (uint32_t k = 0; k < KT; k += kp) {
            ws.wait_front(kp * nstr);
            matmul_block_k(cb_y, cb_ws, k, 0, 0, 0, nstr, 1, KT, kp, nstr);
            ws.pop_front(kp * nstr);
        }
        block_done(nres, nstr);
    }
#endif
    y.pop_front(KT);
}
