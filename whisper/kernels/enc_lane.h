// Two lanes for the transfers of the encoder's matmul programs (x along a core row, weights and arenas down a core
// column). noc_rate_probe.py: a chain of multicasts "one sender at a time, the tag behind the data is the next one's
// turn" carries 23-25 KB/us on a NoC, whatever the NoC; two such chains, one on each NoC, carry 46 KB/us, and the
// 10 shards of x are in every core of a row after 7.1 instead of 13.8 us. Two senders at a time on ONE NoC gain
// nothing (they wait for each other's path).
// So the senders are split by parity: the core at position p of its row / column sends on NoC p & 1, behind the tag
// of position p - 2. A data movement processor only ever uses its own NIU (the two share nothing but L1), so on a
// core the job belongs to processor p & 1: both processors run these steps in their loops, each for the cores where
// it is the owner. DRAM reads follow the same split (core rows alternate between the NoCs).
// Every step is non-blocking apart from the NIU's command buffer (a multicast of 16 KB holds it for 0.3 us).
// Linked transactions (noc_rate_probe.py tests=linkc): a multicast costs 0.12 us before its data move (the path is
// reserved hop by hop) and a burst is at most 16 KB; with the bursts of a piece linked and the tag closing the link,
// a chain carries 33 instead of 23 KB/us on one NoC and 68 on two; the x of a row is complete after 4.5 us.
// One direction at a time: a row multicast and a column multicast on the same NoC meet in one core and wait for
// each other there (esd_test.py with both under way: x complete after up to 40 us instead of 7). So a core sends
// down its column only when the x of its own row is complete (all rows start together and take the same time).
#pragma once
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "internal/risc_attribs.h"
#ifdef ENC_WOUT
#include "noc_out.h"
#endif

#ifndef LANE_LINK
#define LANE_LINK true
#endif

namespace lane {

struct Rect {                      // a core row or column, start and end in the order of this processor's NoC
    uint32_t xs, ys, xe, ye;
    inline uint64_t at(uint32_t addr) const { return get_noc_multicast_addr(xs, ys, xe, ye, addr); }
};

inline __attribute__((always_inline)) bool reads_in() { return ncrisc_noc_reads_flushed(noc_index); }

// ENC_WOUT (enc_fc1.wout_defs; default): a weight slot that this processor multicast a piece from is read into again
// only when the NIU has finished reading that piece out of L1 (noc_out.h: the transaction id's outgoing counter is 0).
// Without it the read waited for the compute kernel's progress alone, which says nothing about the NIU. Each slot has
// its own id, WOUT_TRID + the first group that lives in it (pre = group 0's slot), so a wait never includes the pieces
// of other slots still on their way.
#ifndef WOUT_TRID
#define WOUT_TRID 4
#endif

// Test only (enc_fc1.delay_defs): processor 0 of core (LANE_DELAY_X, LANE_DELAY_Y) waits LANE_DELAY_TICKS wall-clock
// ticks at its start, so that the column's first tags arrive before it has run a single statement of its own.
inline void start_delay([[maybe_unused]] uint32_t cx, [[maybe_unused]] uint32_t cy) {
#ifdef LANE_DELAY_TICKS
    if (cx == LANE_DELAY_X && cy == LANE_DELAY_Y) {
        volatile tt_reg_ptr uint32_t* const clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
        const uint32_t t0 = clk[0];
        while (clk[0] - t0 < (uint32_t)LANE_DELAY_TICKS) {
        }
    }
#endif
}

// ---- a block of this core to the same address of the other cores of a rectangle, with its tag
// tags: n words 16 B apart (one per position); `one`: address of a word that holds 1, same address modulo 16
struct Send {
    Rect r;
    uint32_t n;                    // cores of the rectangle
    uint32_t pos;                  // this core's position
    uint32_t tags;                 // address of the tag of position 0
    uint32_t one;
    bool sent;

    inline bool turn() const {
        return pos < 2 || reinterpret_cast<volatile uint32_t*>(tags + (pos - 2) * 16)[0] != 0;
    }
    // The data are linked transactions (the path stays reserved from burst to burst, 0.12 us less for each); the
    // tag is not, and so has to follow: it closes the link.
    inline void tag() { noc_async_write_multicast_loopback_src(one, r.at(tags + pos * 16), 4, n, false); }
    // src != dst: the sender gets its copy by loopback; src == dst: it has it
    inline void data(uint32_t src, uint32_t dst, uint32_t bytes) {
        if (src != dst) {
            noc_async_write_multicast_loopback_src(src, r.at(dst), bytes, n, LANE_LINK);
        } else {
            noc_async_write_multicast(src, r.at(dst), bytes, n - 1, LANE_LINK);
        }
    }
};

// ---- this core's tenth of every weight group: DRAM -> its place in the group's slot -> the column
// (the protocol of efc1_w.cpp). Group g lives at loc[g]; need[g] = how many groups the compute kernels of the whole
// column must be past before that slot may be written (0: free from the start). `sem` exists on the two lane heads
// (cy 0 and 1): word 4 n counts the other 9 cores whose compute kernel is past group n.
template <typename WG>
struct Weights {
    static constexpr uint32_t MAXG = 4;
    Rect col;
    uint32_t ny, ng, cy;
    uint32_t off, len;             // this core's piece in a slot
    uint32_t loc[MAXG], need[MAXG];
    uint32_t page0, pages_g;
    uint32_t tw;                   // address of the weight tags (g * ny + cy), 16 B apart
    uint32_t one;
    uint32_t e0;                   // what a tag of group 0 says when its piece is here (see Prefetch): the weights' id
                                   // when group 0 was fetched ahead (all 10 tags then hold it already), else 1 (`one`)
    volatile uint32_t* done;       // groups this core's compute kernel is past
    volatile uint32_t* sem;
    uint32_t rd, rd_ok, sd;
#ifdef EF_DEBUG
    volatile uint32_t* ts;
    volatile tt_reg_ptr uint32_t* clk;
#endif

    inline bool finished() const { return sd == ng; }
#ifdef ENC_WOUT
    inline uint32_t tid(uint32_t g) const {                    // the slot's transaction id: its first group's
        while (need[g] != 0) {
            g = need[g] - 1;
        }
        return WOUT_TRID + g;
    }
#endif
    inline bool read_all() const { return rd_ok == ng; }
    // (a tag of group 0 is compared with e0: a stale tag of a fetch ahead that was not used never passes for one of
    //  this program's own pieces; the tags of the other groups are only ever 0 or 1)
    inline bool tag_in(uint32_t idx) const {
        return reinterpret_cast<volatile uint32_t*>(tw + idx * 16)[0] == (idx < ny ? e0 : 1u);
    }

    // go: this core may send down its column (no row multicast under way on this NoC, see above)
    // rd_go: this core may ask the DRAM for its next piece
    inline void step(const WG& wg, bool go, bool rd_go = true) {
        if (sd == ng) {
            return;
        }
        // one read in flight; a slot this core still computes with is not read into
#ifdef ENC_WOUT
        if (rd_go && rd == rd_ok && rd < ng && done[0] >= need[rd] && (need[rd] == 0 || nout::left(tid(rd)))) {
#else
        if (rd_go && rd == rd_ok && rd < ng && done[0] >= need[rd]) {
#endif
            noc_async_read(wg.get_noc_addr(page0 + rd * pages_g), loc[rd] + off, len);
            rd++;
        }
        if (rd_ok < rd && reads_in()) {
#ifdef EF_DEBUG
            ts[1 + 3 * rd_ok] = clk[0];
#endif
            rd_ok = rd;
        }
        if (go && sd < rd_ok) {
            const uint32_t g = sd;
            if (cy < 2) {                                      // head of its lane
                if (need[g] != 0 && sem[4 * (need[g] - 1)] < ny - 1) {
                    return;                                    // the column still computes with what is in the slot
                }
                if (g >= 1 && !tag_in((g - 1) * ny + ny - 2 + cy)) {
                    return;
                }
            } else if (!tag_in(g * ny + cy - 2)) {
                return;
            }
            const uint32_t dst = loc[g] + off;
#ifdef EF_DEBUG
            ts[2 + 3 * g] = clk[0];
#endif
#ifdef ENC_WOUT
            nout::set_trid(tid(g));
            noc_async_write_multicast(dst, col.at(dst), len, ny - 1, LANE_LINK);
            nout::set_trid(0);
#else
            noc_async_write_multicast(dst, col.at(dst), len, ny - 1, LANE_LINK);
#endif
            noc_async_write_multicast_loopback_src(one, col.at(tw + (g * ny + cy) * 16), 4, ny, false);
#ifdef EF_DEBUG
            ts[3 + 3 * g] = clk[0];
#endif
            sd++;
        }
    }
};

// ---- the first weight group of the program that needs weights next, into the slot that outlives the programs
// ("pre", enc_fc1.py: Pre), while this program has the NoC to spare: the same chain, with the tags written into the
// other program's tag words of group 0. The word behind the slot says what the slot holds: 0 while it is written
// or used for something else, the id of a weight tensor when that tensor's group 0 is complete in the whole column
// (a program finds its id there: its group 0 is in, tags and all; anything else: it fetches the group itself).
//
// The tags carry a generation: `gen` = the id of the weights being fetched (Pre.wid: DRAM address + 1, never 0 or 1),
// and every wait compares for equality with it. No clear of these tags races with the fetch, so no interleaving of
// start-up, sends and waits can lose one (a tag is only ever written by the one fetch it belongs to, and erased by the
// end of the program that uses it, enc_fc1.py: Fc1K / enc_qkv.py: QkvS, behind its last wait; the one clear at a
// start that is left, efn2_dm.cpp's, is ordered before the fetch's first tag: see there). A tag a wait
// could mistake for one of this fetch would have to hold `gen` before this fetch wrote it, i.e. come from an earlier
// fetch of the same weights into the same tags without the using program (which clears all its tags at its end, used
// or not) in between, or from a fetch still under way: neither happens, programs run one after the other and a fetch
// is complete on every core (all 10 tags here) before its program ends. In the encoder every fetch is followed by
// its user before the next fetch into the same tags (enc_variants.py: layer), and the state tensors are made afresh
// for every run. (A tag of 1, from the using program's own fetch of group 0, never passes for a fetch ahead either.)
template <typename WG>
struct Prefetch {
    Rect col;
    uint32_t ny, cy;
    uint32_t dst, len;             // this core's piece of the slot
    uint32_t page;                 // ... and its page in the other program's weights
    uint32_t tw;                   // the other program's tags of group 0
    uint32_t src;                  // a word of this core that the tags are copied from, same address modulo 16 as tw
    uint32_t gen;                  // ... what it holds: the id of the weights (also what `owner` says when complete)
    uint32_t st;                   // 0 nothing, 1 read under way, 2 read, 3 sent (or not this processor's)

    inline bool tag_in(uint32_t c) const { return reinterpret_cast<volatile uint32_t*>(tw + c * 16)[0] == gen; }
    inline bool sent() const { return st == 3; }
    inline bool complete() const {
        uint32_t n = 0;
        for (uint32_t c = 0; c < ny; c++) {
            n += tag_in(c);
        }
        return n == ny;
    }
    // rd_go: the slot is free on this core and this processor has no other read in flight
    // go: this core may send down its column; head_go: (lane heads) the slot is free in the whole column and the
    //     column's last transfer of this program is through
    inline void step(const WG& wg, volatile uint32_t* owner, bool rd_go, bool go, bool head_go) {
#ifdef ENC_WOUT
        if (st == 0 && rd_go && nout::left(WOUT_TRID)) {     // (pre is group 0's slot: a piece of it sent by this program)
#else
        if (st == 0 && rd_go) {
#endif
            owner[0] = 0;
            reinterpret_cast<volatile uint32_t*>(src)[0] = gen;
            noc_async_read(wg.get_noc_addr(page), dst, len);
            st = 1;
        } else if (st == 1 && reads_in()) {
            st = 2;
        }
        if (st == 2 && go && (cy < 2 ? head_go : tag_in(cy - 2))) {
#ifdef ENC_WOUT
            nout::set_trid(WOUT_TRID);
            noc_async_write_multicast(dst, col.at(dst), len, ny - 1, LANE_LINK);
            nout::set_trid(0);
#else
            noc_async_write_multicast(dst, col.at(dst), len, ny - 1, LANE_LINK);
#endif
            noc_async_write_multicast_loopback_src(src, col.at(tw + cy * 16), 4, ny, false);
            st = 3;
        }
    }
};

}  // namespace lane
