// ENC_XG: the sums-of-squares exchange of the encoder's add + layer norm (ean_io.cpp, efn2_dm.cpp, efn_io.cpp) in a
// form the NoC documentation guarantees (enc_addnorm.py).
// A message to slot c is still two unicast writes on the same path, but each is one 64-byte row longer:
//   write 1: bytes 0 .. T1 + 63          (rows 0..4 of face 0 = the data, row 5 = four tag words)
//   write 2: bytes 1024 .. TAG + 63      (rows 0..4 of face 1 = the data, row 5 = four tag words)
// with T1 = TAG - 1024. The four 16-byte units of a row are consecutive, so they are the LAST unit of each of the
// four write streams of their packet ((address / 16) mod 4 on Blackhole): within a stream a packet's writes land in
// ascending address order, so a stream's tag proves that stream's earlier units, and the four tags of both packets
// prove all bytes of the message. (One tag in the last unit proves only its own stream; nothing orders two packets.)
// The tag rows are row 5 of the slot's faces 0 and 1: rows the compute kernel reads with the slot but never uses
// (only rows 0..4 of its result matter), so the tags change no computed bit.
// The tag value is a generation: word 4 of `go` (zeroed by ean_init.cpp with the rest of the state tensor's head) is
// raised by one by processor 0 of every core in every exchange program, before `go` is raised; every core runs every
// program, so all cores of a row use the same value, and a tag left in a slot by an earlier program (or by
// ean_init.cpp: 0) holds an older one and never matches. Nothing is cleared (clearing 80 words after the release
// slowed the compute kernel's reads of the slots by about 130 ticks, efn_test.py debug).
// The receiver waits for the eight tags of every slot (Wait; processor 0 the lower half, processor 1 the upper half,
// `go` = 2 when processor 1's half is complete), then releases the compute kernel.
#pragma once
#include <stdint.h>

namespace exg {
#ifndef XG_EXP
#define XG_EXP 0               // measurement only: 1 = look at word TAG of a slot alone (NOT guaranteed; enc_addnorm XG_EXP)
#endif
// The receiver: slots C0 .. C1 - 1 (processor 0 takes the lower half of the row's slots, processor 1 the upper half
// and reports through `go`). Each pass loads the eight tags of every incomplete slot back to back and compares them
// with the generation g without a branch in between: the loads do not wait for each other (a chain of loads decided
// one by one cost about 20 cycles per load, 160 per slot: ean_test.py debug with XG_PROBE). `pend` holds the incomplete slots; step() is true when there are none.
template <uint32_t TAG, uint32_t SLOT, uint32_t C0, uint32_t C1>
struct Wait {
    uint32_t pend = ((1u << C1) - 1) & ~((1u << C0) - 1);
#ifdef XG_PROBE
    volatile uint32_t* tw = nullptr;                           // debug: tick when slot c was complete
#endif
    bool step(uint32_t sl, uint32_t g) {
        for (uint32_t c = C0; c < C1; c++) {
            if (!(pend >> c & 1)) {
                continue;
            }
            volatile uint32_t* const a = reinterpret_cast<volatile uint32_t*>(sl + c * SLOT + TAG - 1024);
            volatile uint32_t* const b = a + 256;
            uint32_t v;
            if (XG_EXP & 1) {
                v = b[0] ^ g;                                  // (word TAG of the slot only)
            } else {
                const uint32_t a0 = a[0], a1 = a[4], a2 = a[8], a3 = a[12], b0 = b[0], b1 = b[4], b2 = b[8], b3 = b[12];
                v = (a0 ^ g) | (a1 ^ g) | (a2 ^ g) | (a3 ^ g) | (b0 ^ g) | (b1 ^ g) | (b2 ^ g) | (b3 ^ g);
            }
            if (v == 0) {
                pend &= ~(1u << c);
#ifdef XG_PROBE
                if (tw != nullptr) {
                    tw[c] = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L)[0];
                }
#endif
            }
        }
        return pend == 0;
    }
};

template <uint32_t TAG>
inline void set(uint32_t s, uint32_t v) {
    volatile uint32_t* const a = reinterpret_cast<volatile uint32_t*>(s + TAG - 1024);
    volatile uint32_t* const b = reinterpret_cast<volatile uint32_t*>(s + TAG);
    a[0] = v, a[4] = v, a[8] = v, a[12] = v;
    b[0] = v, b[4] = v, b[8] = v, b[12] = v;
}

// the generation of this program's exchange (processor 0: raise it before `go`, processor 1: read it after `go`)
inline uint32_t next_gen(volatile uint32_t* go) {
    const uint32_t g = go[4] + 1;
    go[4] = g;
    return g;
}

// bytes of the two writes
template <uint32_t TAG>
constexpr uint32_t len1() { return TAG - 1024 + 64; }
template <uint32_t TAG>
constexpr uint32_t len2() { return TAG + 64 - 1024; }

// test only (ENC_XG_LATE): the core XG_LATE_CX of the row at NoC y XG_LATE_NY sends its second writes first and its
// first writes XG_LATE_TICKS later (the old single-tag test then passes on stale data; the guaranteed one waits)
inline void late_wait(uint32_t ticks) {
    volatile uint32_t* const clk = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t t0 = clk[0];
    while (clk[0] - t0 < ticks) {
    }
}
}  // namespace exg
