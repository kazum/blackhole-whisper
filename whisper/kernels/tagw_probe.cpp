// Probe kernel (tagw_probe.py): is every byte of one NoC write visible in the receiver's L1 once the write's tag word
// (its last word) is? One kernel on the first data movement processor of every core of the grid; role per core:
//   0 idle
//   1 sender    round g = 1..R: stage a slot whose data words carry g (word i = pat(idx, g, i), the upper half the
//               complement of the lower half) and whose tag word carries g (sfence 1: read the last staged word back
//               first, so the stores are in L1 before the NIU reads them; 0: as da_io.cpp), send it to its n receivers through
//               noc_fan.h's fan_write (the production send path): mode 0 one write of nbytes, mode 1 (control) the
//               bytes before the tag as one write and the tag word as a second write (same NoC, same static VC);
//               modes 2 / 3: positive controls that are expected to fail (see below).
//               Then wait until every receiver has acknowledged round g.
//   2 receiver  S slots (slot s from the sender with index s at slot_base + s * stride). Busy-poll the tag words; the
//               moment slot s's tag reads g, check the burst words loaded right behind it (below), read all its words before the tag at once (order 0: word 0 first =
//               farthest from the tag; order 1: the word just before the tag first), then check them, then the words
//               behind the tag. A wrong word is a violation: counted, the first REC_N recorded, and re-read until it is
//               correct (lateness = cycles from the tag read to the first correct read; 0xFFFFFFFF never within
//               LATE_TO). order 2 instead: production timing (all S tags first, clear, then read; see below).
//               Once all S tags of round g were seen: clear them (as dl_io.cpp's wait_tags_a) and write g
//               into each sender's acknowledgement word.
//               order 3 (modes 4 / 5, the vocabulary collector's pattern): no tags; wait for a counter that every sender
//               increments atomically after its data write (runtime arg 36), then read all slots at once.
//   3 streamer  background traffic: writes of `chunk` bytes to one core on NoC `sel`, until `dur` ticks have passed.
// Tags: word index `tagw` (runtime arg 7, low byte); arg 7 >> 8 = ntag: 4 = tag words at tagw, +4, +8, +12 (one per
// 16-byte unit, the 192-byte variant), all loaded before the burst words and all required to carry g.
// Every wait is bounded (`to` ticks): on a timeout the core records an error code and ends, so nothing waits forever.
// status words (st): 0 code (C0DE0001 done, C0DE0000 idle, C0DE0003 streamer done, E0000001 sender: no ack,
// E0000002 receiver: no tag), 1 rounds done, 2 slots checked, 3 violations before the tag, 4 violations behind it,
// 5 tag values other than 0 / g, 6 max lateness, 7 records kept, 8 start, 9 end, 10 error detail (g << 8 | slot),
// 11 max cycles from the tag read to the last data read of a slot, 12 never-correct words, 13 streamer writes,
// 14 sum of those read spans (low 32 bits), 15 burst violations (a burst word stale in the same poll that saw the tag).
// records (rec, REC_N x 8 words): g, slot, word, value seen, value expected, lateness, read span (B000000k: burst
// word k), re-reads (tight loop iterations) until the word was correct (4096: not within the tight loop).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "internal/risc_attribs.h"
#include "noc_fan.h"

#define REC_N 16
#define LATE_TO 2000000u

static inline __attribute__((always_inline)) uint32_t pat(uint32_t idx, uint32_t g, uint32_t i, uint32_t tagw) {
    const uint32_t half = tagw >> 1;
    if (i > tagw) {
        return (idx << 27) | (1u << 26) | (g << 7) | i;     // behind the tag (g < 2^19, i < 128)
    }
    if (half == 0 || i < half) {
        return (idx << 27) | (g << 7) | i;
    }
    return ~((idx << 27) | (g << 7) | (i - half));
}

static inline __attribute__((always_inline)) uint32_t xs(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0);
    const uint32_t R = get_arg_val<uint32_t>(1);
    volatile uint32_t* const st = reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(2));
    volatile uint32_t* const rec = reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(3));
    const uint32_t to = get_arg_val<uint32_t>(4);
    uint32_t seed = get_arg_val<uint32_t>(5) | 1;
    volatile tt_reg_ptr uint32_t* const clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    st[8] = clk[0];
    if (role == 0) {
        st[0] = 0xC0DE0000u;
        return;
    }
    if (role == 3) {                                        // streamer
        const uint32_t xy = get_arg_val<uint32_t>(6);
        const uint32_t dst = get_arg_val<uint32_t>(7), src = get_arg_val<uint32_t>(8), chunk = get_arg_val<uint32_t>(9);
        const uint32_t dur = get_arg_val<uint32_t>(10), sel = get_arg_val<uint32_t>(11);
        const uint32_t o = 1 - noc_index;
        noc_nonposted_writes_num_issued[o] = NOC_STATUS_READ_REG(o, NIU_MST_NONPOSTED_WR_REQ_SENT);
        noc_nonposted_writes_acked[o] = NOC_STATUS_READ_REG(o, NIU_MST_WR_ACK_RECEIVED);
        const uint32_t nn = sel ? o : noc_index;
        const uint64_t a = get_noc_addr(xy & 0x3F, xy >> 6, dst, nn);
        const uint32_t t0 = clk[0];
        uint32_t k = 0;
        while (clk[0] - t0 < dur) {
            noc_async_write(src, a, chunk, nn);
            if ((++k & 3) == 0) {
                noc_async_writes_flushed(nn);
            }
        }
        noc_async_write_barrier(nn);
        st[13] = k;
        st[9] = clk[0];
        st[0] = 0xC0DE0003u;
        return;
    }
    const uint32_t nbytes = get_arg_val<uint32_t>(6);
    const uint32_t tagw = get_arg_val<uint32_t>(7) & 0xFF;  // word index of the (first) tag
    const uint32_t ntag = get_arg_val<uint32_t>(7) >> 8;    // 1, or 4: tag words at tagw, +4, +8, +12 (one per 16-B unit)
    const uint32_t nw = (nbytes + 3) >> 2;
    auto istag = [&](uint32_t i) __attribute__((always_inline)) {
        return i >= tagw && ((i - tagw) & 3) == 0 && ((i - tagw) >> 2) < ntag;
    };
    constexpr uint32_t COORD = 16;
    if (role == 1) {                                        // sender
        const uint32_t mode = get_arg_val<uint32_t>(8), n = get_arg_val<uint32_t>(9);
        const uint32_t src = get_arg_val<uint32_t>(10), dst = get_arg_val<uint32_t>(11);
        volatile uint32_t* const ack = reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(12));
        const uint32_t idx = get_arg_val<uint32_t>(13), sdelay = get_arg_val<uint32_t>(14);
        const uint32_t sfence = get_arg_val<uint32_t>(15);   // 1: the staged words are in L1 before the write is issued
        volatile uint32_t* const s = reinterpret_cast<volatile uint32_t*>(src);
        fan_init();
        const uint32_t o = 1 - noc_index;
        if (mode == 2) {
            noc_nonposted_writes_num_issued[o] = NOC_STATUS_READ_REG(o, NIU_MST_NONPOSTED_WR_REQ_SENT);
            noc_nonposted_writes_acked[o] = NOC_STATUS_READ_REG(o, NIU_MST_WR_ACK_RECEIVED);
        }
        uint32_t g = 1;
        for (; g <= R; g++) {
            for (uint32_t i = 0; i < nw; i++) {
                s[i] = istag(i) ? g : pat(idx, g, i, tagw);
            }
            if (sdelay) {
                const uint32_t d = xs(seed) % sdelay, t0 = clk[0];
                while (clk[0] - t0 < d) {
                }
            }
            __asm__ __volatile__("" ::: "memory");
            if (sfence) {
                while (s[nw - 1] != (istag(nw - 1) ? g : pat(idx, g, nw - 1, tagw))) {
                }
            }
            if (mode == 0) {
                fan_write(COORD, n, src, dst, nbytes);
            } else if (mode == 1) {
                fan_write(COORD, n, src, dst, tagw * 4);
                fan_write(COORD, n, src + tagw * 4, dst + tagw * 4, 4);
            } else if (mode == 4 || mode == 5) {
                // the vocabulary collector's pattern (vp_io.cpp): the data (the words before the tag), then an atomic
                // increment of the receiver's counter; mode 5 waits for the data's acknowledgement first (VP_REC=1)
                const uint32_t cnt = get_arg_val<uint32_t>(16 + 20);
                for (uint32_t j = 0; j < n; j++) {
                    const uint32_t xy = get_arg_val<uint32_t>(COORD + j);
                    noc_async_write(src, get_noc_addr(xy & 0x3F, xy >> 6, dst, noc_index), tagw * 4, noc_index);
                }
                if (mode == 5) {
                    noc_async_write_barrier(noc_index);
                }
                for (uint32_t j = 0; j < n; j++) {
                    const uint32_t xy = get_arg_val<uint32_t>(COORD + j);
                    noc_semaphore_inc(get_noc_addr(xy & 0x3F, xy >> 6, cnt, noc_index), 1, noc_index);
                }
            } else {
                // positive controls (FAN_NOCS=1): 2 = data on the other NoC, then the tag on this one (no order
                // between them); 3 = the tag first, then the data (same NoC and VC: the tag must win)
                for (uint32_t j = 0; j < n; j++) {
                    const uint32_t xy = get_arg_val<uint32_t>(COORD + j);
                    const uint32_t x = xy & 0x3F, y = xy >> 6;
                    if (mode == 2) {
                        noc_async_write(src, get_noc_addr(x, y, dst, o), tagw * 4, o);
                        noc_async_write(src + tagw * 4, get_noc_addr(x, y, dst + tagw * 4, noc_index), 4, noc_index);
                    } else {
                        noc_async_write(src + tagw * 4, get_noc_addr(x, y, dst + tagw * 4, noc_index), 4, noc_index);
                        noc_async_write(src, get_noc_addr(x, y, dst, noc_index), tagw * 4, noc_index);
                    }
                }
            }
            const uint32_t t0 = clk[0];
            bool late = false;
            for (uint32_t j = 0; j < n && !late; j++) {
                while (ack[j * 4] != g) {
                    if (clk[0] - t0 > to) {
                        late = true;
                        st[10] = (g << 8) | j;
                        break;
                    }
                }
            }
            if (late) {
                break;
            }
        }
        st[1] = g - 1;
        noc_async_write_barrier(noc_index);
        if (mode == 4 || mode == 5) {
            noc_async_atomic_barrier(noc_index);
        }
        fan_barrier();
        if (mode == 2) {
            noc_async_write_barrier(o);
        }
        st[9] = clk[0];
        st[0] = g > R ? 0xC0DE0001u : 0xE0000001u;
        return;
    }
    // receiver
    const uint32_t S = get_arg_val<uint32_t>(8), slot_base = get_arg_val<uint32_t>(9), stride = get_arg_val<uint32_t>(10);
    const uint32_t ack_at = get_arg_val<uint32_t>(11);      // this receiver's acknowledgement word at its senders
    volatile uint32_t* const ackw = reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(12));
    const uint32_t rdelay = get_arg_val<uint32_t>(13), order = get_arg_val<uint32_t>(14);
    const uint32_t nchk = get_arg_val<uint32_t>(15) ? nw : tagw;    // words behind the tag are sent (mode 0) or not
    uint32_t g = 1;
    uint32_t nviol = 0, npost = 0, nanom = 0, maxlate = 0, nrec = 0, maxspan = 0, nnever = 0, checked = 0, sumspan = 0;
    uint32_t nburst = 0;
    uint32_t v[96];
    // burst words, loaded right behind the tag word in every poll (one load each, in program order, through the
    // RISC's single L1 port: they reach L1 a cycle or two after the tag's load): the last word of each of the four
    // 16-byte units before the tag's unit (the last unit of each 16-byte stream of a Blackhole NIU) and the words of
    // the tag's own unit before it
    uint32_t q[6];
    uint32_t nq = 0;
    const uint32_t tu = tagw >> 2;
    for (uint32_t k = 1; k <= 4; k++) {
        if (tu >= k) {
            q[nq++] = 4 * (tu - k) + 3;
        }
    }
    for (uint32_t i = 4 * tu; i < tagw; i++) {
        q[nq++] = i;
    }
    for (uint32_t k = nq; k < 6; k++) {
        q[k] = q[0];
    }
    auto bad = [&](uint32_t c, volatile uint32_t* sl, uint32_t i, uint32_t seen, uint32_t e, uint32_t ts, uint32_t mark) {
        // first a tight re-read loop (one load per iteration, no clock read: its count is the fine measure), then
        // the clock-checked loop up to LATE_TO
        uint32_t it = 0, late = 0xFFFFFFFFu;
        while (it < 4096 && sl[i] != e) {
            it++;
        }
        if (it < 4096) {
            late = clk[0] - ts;
        } else {
            while (clk[0] - ts < LATE_TO) {
                if (sl[i] == e) {
                    late = clk[0] - ts;
                    break;
                }
            }
        }
        if (late == 0xFFFFFFFFu) {
            nnever++;
        } else if (late > maxlate) {
            maxlate = late;
        }
        if (nrec < REC_N) {
            volatile uint32_t* const r = rec + nrec * 8;
            r[0] = g;
            r[1] = c;
            r[2] = i;
            r[3] = seen;
            r[4] = e;
            r[5] = late;
            r[6] = mark;
            r[7] = it;
            nrec++;
        }
    };
    bool fail = false;
    for (; g <= R && !fail; g++) {
        if (rdelay) {
            const uint32_t d = xs(seed) % rdelay, t0 = clk[0];
            while (clk[0] - t0 < d) {
            }
        }
        uint32_t done = 0, left = S;
        const uint32_t t0 = clk[0];
        if (order == 3) {
            // the vocabulary collector's receiver (modes 4 / 5): wait until the counter has the S increments of round g,
            // then read every slot's data words at once
            volatile uint32_t* const cnt = reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(16 + 20));
            while (*cnt != g * S) {
                if (clk[0] - t0 > to) {
                    st[10] = g << 8;
                    fail = true;
                    break;
                }
            }
            if (fail) {
                break;
            }
            const uint32_t ts = clk[0];
            for (uint32_t c = 0; c < S; c++) {
                volatile uint32_t* const sl = reinterpret_cast<volatile uint32_t*>(slot_base + c * stride);
                for (uint32_t i = 0; i < tagw; i++) {
                    v[i] = sl[i];
                }
                for (uint32_t i = 0; i < tagw; i++) {
                    const uint32_t e = pat(c, g, i, tagw);
                    if (v[i] != e) {
                        nviol++;
                        bad(c, sl, i, v[i], e, ts, 0xC0000000u);
                    }
                }
                checked++;
            }
            left = 0;
        } else if (order == 2) {
            // production timing (dl_io.cpp wait_tags_a): poll the S tags until all carry g, clear them, then read the
            // slots in order (the unpacker reads them later still: after the CB hand-off and the matmul init)
            for (;;) {
                uint32_t ok = 0;
                for (uint32_t c = 0; c < S; c++) {
                    volatile uint32_t* const sl = reinterpret_cast<volatile uint32_t*>(slot_base + c * stride);
                    ok += sl[tagw] == g && (ntag == 1 || (sl[tagw + 4] == g && sl[tagw + 8] == g && sl[tagw + 12] == g));
                }
                if (ok == S) {
                    break;
                }
                if (clk[0] - t0 > to) {
                    st[10] = g << 8;
                    fail = true;
                    break;
                }
            }
            if (fail) {
                break;
            }
            for (uint32_t c = 0; c < S; c++) {
                for (uint32_t k = 0; k < ntag; k++) {
                    reinterpret_cast<volatile uint32_t*>(slot_base + c * stride)[tagw + 4 * k] = 0;
                }
            }
            const uint32_t ts = clk[0];
            for (uint32_t c = 0; c < S; c++) {
                volatile uint32_t* const sl = reinterpret_cast<volatile uint32_t*>(slot_base + c * stride);
                for (uint32_t i = 0; i < nchk; i++) {
                    if (istag(i)) {
                        continue;
                    }
                    const uint32_t x = sl[i], e = pat(c, g, i, tagw);
                    if (x != e) {
                        if (i < tagw) {
                            nviol++;
                        } else {
                            npost++;
                        }
                        bad(c, sl, i, x, e, ts, 0xA0000000u);
                    }
                }
                checked++;
            }
            left = 0;
        }
        while (left) {
            for (uint32_t c = 0; c < S; c++) {
                if (done & (1u << c)) {
                    continue;
                }
                volatile uint32_t* const sl = reinterpret_cast<volatile uint32_t*>(slot_base + c * stride);
                const uint32_t tag = sl[tagw];
                uint32_t t123 = 0;                          // ntag 4: the other three tags, loaded before the burst
                if (ntag == 4) {
                    t123 = (sl[tagw + 4] ^ g) | (sl[tagw + 8] ^ g) | (sl[tagw + 12] ^ g);
                }
                const uint32_t b0 = sl[q[0]], b1 = sl[q[1]], b2 = sl[q[2]], b3 = sl[q[3]], b4 = sl[q[4]], b5 = sl[q[5]];
                if (tag == g && t123 != 0) {                // all four tags (each stream's last unit) must carry g
                    continue;
                }
                if (tag != g) {
                    if (tag != 0) {
                        nanom++;
                    }
                    continue;
                }
                const uint32_t ts = clk[0];
                {
                    const uint32_t b[6] = {b0, b1, b2, b3, b4, b5};
                    for (uint32_t k = 0; k < nq; k++) {
                        const uint32_t e = pat(c, g, q[k], tagw);
                        if (b[k] != e) {
                            nburst++;
                            bad(c, sl, q[k], b[k], e, ts, 0xB0000000u | k);
                        }
                    }
                }
                // eight loads in flight before their stores (a load-store pair per word waits ~14 cycles a word)
                if (order == 0) {
                    uint32_t i = 0;
                    for (; i + 8 <= tagw; i += 8) {
                        const uint32_t a0 = sl[i], a1 = sl[i + 1], a2 = sl[i + 2], a3 = sl[i + 3];
                        const uint32_t a4 = sl[i + 4], a5 = sl[i + 5], a6 = sl[i + 6], a7 = sl[i + 7];
                        v[i] = a0, v[i + 1] = a1, v[i + 2] = a2, v[i + 3] = a3;
                        v[i + 4] = a4, v[i + 5] = a5, v[i + 6] = a6, v[i + 7] = a7;
                    }
                    for (; i < tagw; i++) {
                        v[i] = sl[i];
                    }
                } else {
                    uint32_t i = tagw;
                    for (; i >= 8; i -= 8) {
                        const uint32_t a7 = sl[i - 1], a6 = sl[i - 2], a5 = sl[i - 3], a4 = sl[i - 4];
                        const uint32_t a3 = sl[i - 5], a2 = sl[i - 6], a1 = sl[i - 7], a0 = sl[i - 8];
                        v[i - 1] = a7, v[i - 2] = a6, v[i - 3] = a5, v[i - 4] = a4;
                        v[i - 5] = a3, v[i - 6] = a2, v[i - 7] = a1, v[i - 8] = a0;
                    }
                    for (; i-- > 0;) {
                        v[i] = sl[i];
                    }
                }
                const uint32_t span = clk[0] - ts;
                for (uint32_t i = tagw + 1; i < nchk; i++) {
                    v[i] = sl[i];
                }
                maxspan = span > maxspan ? span : maxspan;
                sumspan += span;
                for (uint32_t i = 0; i < nchk; i++) {
                    if (istag(i)) {
                        continue;
                    }
                    const uint32_t e = pat(c, g, i, tagw);
                    if (v[i] == e) {
                        continue;
                    }
                    if (i < tagw) {
                        nviol++;
                    } else {
                        npost++;
                    }
                    bad(c, sl, i, v[i], e, ts, span);
                }
                checked++;
                done |= 1u << c;
                left--;
            }
            if (left && clk[0] - t0 > to) {
                st[10] = (g << 8) | __builtin_ctz(~done);
                fail = true;
                break;
            }
        }
        if (fail) {
            break;
        }
        for (uint32_t c = 0; c < S && order != 3; c++) {
            for (uint32_t k = 0; k < ntag; k++) {
                reinterpret_cast<volatile uint32_t*>(slot_base + c * stride)[tagw + 4 * k] = 0;
            }
        }
        noc_async_writes_flushed(noc_index);                // the previous acknowledgements have left ackw
        *ackw = g;
        while (*ackw != g) {                                // (load after store to the same address: the clears
        }                                                   //  and this word are in L1 before the NIU reads it)
        for (uint32_t c = 0; c < S; c++) {
            const uint32_t xy = get_arg_val<uint32_t>(COORD + c);
            noc_async_write(reinterpret_cast<uint32_t>(ackw), get_noc_addr(xy & 0x3F, xy >> 6, ack_at, noc_index), 4, noc_index);
        }
    }
    noc_async_write_barrier(noc_index);
    st[1] = fail ? g - 1 : R;
    st[2] = checked;
    st[3] = nviol;
    st[4] = npost;
    st[5] = nanom;
    st[6] = maxlate;
    st[7] = nrec;
    st[11] = maxspan;
    st[12] = nnever;
    st[14] = sumspan;
    st[15] = nburst;
    st[9] = clk[0];
    st[0] = fail ? 0xE0000002u : 0xC0DE0001u;
}
