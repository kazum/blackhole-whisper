// outg_probe.py: is a write's source still being read when noc_async_writes_flushed() returns?
// Sender, per round: fill the source with this round's pattern, write it to the destination (transaction id TRID),
// then wait as `mode` says and overwrite the whole source with poison at once (last word first), wait for the write's
// acknowledgement, read the destination back and count words that are not the round's pattern.
//   mode 0  noc_async_writes_flushed()                 (NIU_MST_NONPOSTED_WR_REQ_SENT: the old form)
//   mode 1  nout::wait_left(TRID)                      (NIU_MST_WRITE_REQS_OUTGOING_ID(TRID) == 0: the new form)
//   mode 2  no wait                                    (positive control of the checker)
//   mode 3  flushed, then the outgoing counter: ticks from one to the other, no poison (the gap alone)
// Also per round: the outgoing counter right behind the wait (after the command buffer read-back), nonzero = the NIU
// was still reading the source when the wait returned.
// Streamer: writes 8 KB blocks to a target core until its time is up (congestion at the receivers' NIUs).
// Status words at st: 0 code, 1 rounds, 2 rounds with the outgoing counter nonzero after the wait, 3 rounds with
// wrong words at the destination, 4 wrong words, 5 max wait ticks, 6 sum of wait ticks (low 32 bits), 7 max gap ticks
// (mode 3), 8 sum of gap ticks, 9 first bad round + 1, 10 first bad word index, 11 its value.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "noc_out.h"

constexpr uint32_t TRID = 2;

void kernel_main() {
    uint32_t a = 0;
    const uint32_t role = get_arg_val<uint32_t>(a++);
    volatile uint32_t* const st = reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(a++));
    volatile tt_reg_ptr uint32_t* const clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    for (uint32_t i = 0; i < 13; i++) {
        st[i] = 0;
    }
    if (role == 0) {
        st[0] = 0xC0DE0000u;
        return;
    }
    if (role == 3) {                                           // streamer
        const uint32_t tx = get_arg_val<uint32_t>(a++), ty = get_arg_val<uint32_t>(a++);
        const uint32_t src = get_arg_val<uint32_t>(a++), dst = get_arg_val<uint32_t>(a++);
        const uint32_t dur = get_arg_val<uint32_t>(a++);
        const uint32_t t0 = clk[0];
        uint32_t n = 0;
        while (clk[0] - t0 < dur) {
            noc_async_write(src, get_noc_addr(tx, ty, dst), 8192);
            n++;
            if ((n & 7) == 0) {
                noc_async_write_barrier();
            }
        }
        noc_async_write_barrier();
        st[1] = n;
        st[0] = 0xC0DE0003u;
        return;
    }
    const uint32_t rounds = get_arg_val<uint32_t>(a++);
    const uint32_t mode = get_arg_val<uint32_t>(a++);
    const uint32_t nb = get_arg_val<uint32_t>(a++);
    const uint32_t src = get_arg_val<uint32_t>(a++);
    const uint32_t chk = get_arg_val<uint32_t>(a++);
    const uint32_t dx = get_arg_val<uint32_t>(a++), dy = get_arg_val<uint32_t>(a++);
    const uint32_t dst = get_arg_val<uint32_t>(a++);
    const uint32_t salt = get_arg_val<uint32_t>(a++);
    const uint64_t dn = get_noc_addr(dx, dy, dst);
    const uint32_t nw = nb / 4;
    volatile uint32_t* const s = reinterpret_cast<volatile uint32_t*>(src);
    volatile uint32_t* const c = reinterpret_cast<volatile uint32_t*>(chk);
    uint32_t og = 0, badr = 0, badw = 0, wmax = 0, wsum = 0, gmax = 0, gsum = 0;
    nout::set_trid(TRID);
    for (uint32_t r = 0; r < rounds; r++) {
        const uint32_t pat = (r << 16) ^ salt;
        for (uint32_t i = 0; i < nw; i++) {
            s[i] = pat + i;
        }
        if (s[nw - 1] != pat + nw - 1) {                       // (the stores are in L1 before the write is issued)
            st[12] = st[12] + 1;
        }
        noc_async_write(src, dn, nb);
        const uint32_t t0 = clk[0];
        if (mode == 0 || mode == 3) {
            noc_async_writes_flushed();
        } else if (mode == 1) {
            nout::wait_left(TRID);
        }
        const uint32_t t1 = clk[0];
        while (!noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
        }
        og += NOC_STATUS_READ_REG(noc_index, NIU_MST_WRITE_REQS_OUTGOING_ID(TRID)) != 0;
        if (mode != 3) {
            for (uint32_t i = nw; i-- > 0;) {                  // poison, the last word first
                s[i] = 0xBAD00000u | (r & 0xFFFFF);
            }
        }
        if (mode == 3) {
            nout::wait_left(TRID);
            const uint32_t g = clk[0] - t1;
            gsum += g;
            gmax = g > gmax ? g : gmax;
        }
        const uint32_t w = t1 - t0;
        wsum += w;
        wmax = w > wmax ? w : wmax;
        noc_async_write_barrier();
        noc_async_read(dn, chk, nb);
        noc_async_read_barrier();
        uint32_t b = 0;
        for (uint32_t i = 0; i < nw; i++) {
            if (c[i] != pat + i) {
                if (b == 0 && badr == 0) {
                    st[9] = r + 1;
                    st[10] = i;
                    st[11] = c[i];
                }
                b++;
            }
        }
        badr += b != 0;
        badw += b;
    }
    nout::set_trid(0);
    st[1] = rounds;
    st[2] = og;
    st[3] = badr;
    st[4] = badw;
    st[5] = wmax;
    st[6] = wsum;
    st[7] = gmax;
    st[8] = gsum;
    st[0] = 0xC0DE0001u;
}
