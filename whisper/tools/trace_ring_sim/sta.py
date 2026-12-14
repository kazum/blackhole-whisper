# SPDX-License-Identifier: Apache-2.0
# A Python port of the trace allocator of tt-metal (https://github.com/tenstorrent/tt-metal, commit 81a4413):
# tt_metal/impl/dispatch/simple_trace_allocator.cpp, SPDX-FileCopyrightText: (c) 2025 Tenstorrent AI ULC, licensed
# under the Apache License 2.0. Translated and modified (see the docstring).
# Port of tt-metal SimpleTraceAllocator (81a4413) for the TENSIX ring only. progs: list of (name, pid, nonbinary, binary)
import math
LAUNCH = 8
class RA:
    def __init__(s, size, extra):
        s.size, s.extra, s.regions, s.map = size, extra, {}, [{}, {}]
    def alloc(s, size, idx, dtype, pid, top_down):
        best_addr, best_cost, best_sync = None, math.inf, None
        if size == 0: return None, 0
        marked = set()
        def evaluate(addr):
            nonlocal best_addr, best_cost, best_sync
            cost, rsync = 0.0, None
            for a in sorted(s.regions):
                r = s.regions[a]
                if a >= addr + size: break
                if addr < a + r['size'] and a < addr + size:
                    if r['idx'] == idx: return False
                    nu = s.extra[r['idx']]['next'][r['dtype']]
                    if nu is not None:
                        cost += 1e9 if nu == idx else r['size'] / (nu - idx)
                    elif idx - r['idx'] > LAUNCH:
                        marked.add(a)
                    rsync = r['idx'] if rsync is None else max(rsync, r['idx'])
            if rsync is not None:
                d = idx - rsync
                if d < 7: cost += 1e8 * (1 << (7 - d))
            if cost < best_cost:
                best_cost, best_addr, best_sync = cost, addr, rsync
            return cost == 0
        if top_down:
            top = s.size - size
            if not evaluate(top):
                for a in sorted(s.regions, reverse=True):
                    if a < size: break
                    c = a - size
                    if c == top: continue
                    if evaluate(c): break
        else:
            addr = 0
            keys = sorted(s.regions); k = 0
            while addr + size <= s.size:
                if evaluate(addr): break
                if k == len(keys): break
                addr = keys[k] + s.regions[keys[k]]['size']; k += 1
        for a in marked:
            r = s.regions.pop(a); s.map[r['dtype']].pop(r['pid'], None)
        if best_addr is None: return None, None
        for a in [a for a in s.regions if best_addr < a + s.regions[a]['size'] and a < best_addr + size]:
            r = s.regions.pop(a); s.map[r['dtype']].pop(r['pid'], None)
        s.regions[best_addr] = dict(idx=idx, dtype=dtype, size=size, pid=pid)
        return best_sync, best_addr

def simulate(progs, ring):
    extra = [dict(next=[None, None]) for _ in progs]
    last = {}
    for i in range(len(progs) - 1, -1, -1):
        pid = progs[i][1]
        if pid in last: extra[i]['next'][1] = last[pid]
        last[pid] = i
    ra = RA(ring, extra)
    out, last_stall, window = [], None, []
    for i, (name, pid, nb, b) in enumerate(progs):
        nbs, rta_addr = ra.alloc(nb, i, 0, pid, True)
        bs = None
        if pid in ra.map[1]:
            baddr = ra.map[1][pid]
            if baddr in ra.regions: ra.regions[baddr]['idx'] = i
            send = False
        else:
            send = True
            td = extra[i]['next'][1] is None
            s_, baddr = ra.alloc(b, i, 1, pid, td)
            if baddr is None:
                ra.regions.clear(); ra.map = [{}, {}]
                nbs, rta_addr = ra.alloc(nb, i, 0, pid, True)
                s_, baddr = ra.alloc(b, i, 1, pid, td)
                bs = window[-1]; nbs = window[-1] if nbs is None else max(nbs, window[-1])
            else:
                bs = s_
            ra.map[1][pid] = baddr
        if len(window) >= LAUNCH - 1:
            bs = window[0] if bs is None else max(bs, window[0])
        stall = None
        if i == 0:
            stall = ('first', 'trace start')
        nn = nbs is not None and (last_stall is None or nbs > last_stall)
        bb = bs is not None and (last_stall is None or bs > last_stall)
        if nn or bb:
            c = max(x for x in (nbs, bs) if x is not None)
            stall = ('stall_first' if nn else 'before_prog', f"waits for {progs[c][0]} (idx {c}, diff {i - c})")
            last_stall = c
        window.append(i)
        if len(window) > LAUNCH - 1: window.pop(0)
        out.append((name, rta_addr, baddr, send, stall))
    return out
