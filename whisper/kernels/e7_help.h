// The attention's moved jobs (enc_sdpa.py, ENC_E7): a core that computes (head, query tile row) jobs of other cores
// of its column - the column's last core, or the column's helper in the spare core column - gets their Q pieces (and,
// on a helper, the column's K and V of the head) by NoC reads, tells its compute kernel (cb_go), and writes each
// result back into the owner's output shard when the compute kernel says it is packed (cb_done).
// No new remote flags: everything read was written by the previous program (Q/K/V), and nobody in this program reads
// what is written back (out_proj, the next program, does), so program order is all the synchronisation there is.
// The tokens are local circular buffers of this core, set up afresh with every launch.
//
// Runtime args at index a: nq, kv; if kv: kx, ky, k_addr, k_len, v_addr, v_n, v_len, v_stride (from core (kx, ky) to
// the same addresses here); then per job: x, y (the owner, NoC coordinates), q_src, q_dst (2 tiles of Q), o_src,
// o_dst (2 tiles of the result).
#pragma once
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

namespace e7 {

constexpr uint32_t Q_BYTES = 2 * 1088;          // two 8-bit tiles of Q
constexpr uint32_t O_BYTES = 2 * 2048;          // two bfloat16 tiles of the result

struct Role {
    uint32_t nq = 0, kv = 0, jobs = 0;          // jobs: arg index of the first job
    uint32_t st = 0;                            // 0 nothing issued, 1 reads issued, 2 compute told
    uint32_t written = 0;

    inline void init(uint32_t a) {
        nq = get_arg_val<uint32_t>(a);
        kv = get_arg_val<uint32_t>(a + 1);
        jobs = a + 2 + (kv ? 8 : 0);
        if (nq == 0) {
            st = 2;
        }
    }
    inline bool active() const { return nq != 0; }
    inline bool finished() const { return st == 2 && written == nq; }
    inline uint32_t arg(uint32_t j, uint32_t i) const { return get_arg_val<uint32_t>(jobs + 6 * j + i); }

    // all reads at once (the NIU queues them)
    inline void start() {
        if (nq == 0) {
            return;
        }
        for (uint32_t j = 0; j < nq; j++) {
            noc_async_read(get_noc_addr(arg(j, 0), arg(j, 1), arg(j, 2)), arg(j, 3), Q_BYTES);
        }
        if (kv) {
            const uint32_t a = jobs - 8;
            const uint32_t kx = get_arg_val<uint32_t>(a), ky = get_arg_val<uint32_t>(a + 1);
            const uint32_t k_addr = get_arg_val<uint32_t>(a + 2), k_len = get_arg_val<uint32_t>(a + 3);
            const uint32_t v_addr = get_arg_val<uint32_t>(a + 4), v_n = get_arg_val<uint32_t>(a + 5);
            const uint32_t v_len = get_arg_val<uint32_t>(a + 6), v_stride = get_arg_val<uint32_t>(a + 7);
            for (uint32_t o = 0; o < k_len; o += 16384) {
                const uint32_t n = k_len - o < 16384 ? k_len - o : 16384;
                noc_async_read(get_noc_addr(kx, ky, k_addr + o), k_addr + o, n);
            }
            for (uint32_t i = 0; i < v_n; i++) {
                noc_async_read(get_noc_addr(kx, ky, v_addr + i * v_stride), v_addr + i * v_stride, v_len);
            }
        }
        st = 1;
    }
    // non-blocking
    inline void step(DataflowBuffer& go, DataflowBuffer& done) {
        if (st == 1 && ncrisc_noc_reads_flushed(noc_index)) {
            go.reserve_back(1);
            go.push_back(1);
            st = 2;
        }
        if (st == 2 && written < nq && done.pages_available_at_front(1)) {
            done.pop_front(1);
            const uint32_t j = written;
            noc_async_write(arg(j, 4), get_noc_addr(arg(j, 0), arg(j, 1), arg(j, 5)), O_BYTES);
            written++;
        }
    }
};

}  // namespace e7
