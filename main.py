"""Shortest paths from dispatch hubs across up to 32 weighted road maps.

Each map gets one multi-source Dijkstra run seeded with all of its hubs at
distance 0; the answer line is the number of reachable nodes and the sum of
their shortest distances.  The choices that matter for speed, each picked by
benchmarking variants on the public examples and synthetic maps shaped like
the brief's categories (largest map, dense parallel roads, chains with
shortcuts, grids, sparse maps, zero-length roads):

* every integer is parsed in one C pass, ``map(int, data.split())``;
* adjacency is a list of ``(to, weight)`` tuples built by zipping the three
  strided slices of the integer list, which beats index arithmetic;
* heap entries are packed into one integer, ``distance * 8192 + node``
  (nodes are below 5000), and come from the C ``_heapq`` module directly,
  so no Python-level ``heapq`` module is compiled on each run;
* the cyclic garbage collector is disabled: the program builds millions of
  short-lived tuples and lists but no reference cycles, so refcounting alone
  reclaims everything and the collector's scans are pure overhead;
* when a map's road lengths are all small (a 200-road sample first, then the
  exact maximum), Dial's circular-bucket Dijkstra replaces the heap: with
  integer weights bounded by C, every tentative distance lies within C of
  the distance being settled, so C+1 buckets in a ring hold them all and
  push/pop become plain list append/pop.  This is the fast path for the
  zero-length and small-weight maps;
* settling stops as soon as every node is settled, skipping stale heap
  entries, and maps with no roads or with every node a hub are answered
  without building anything.

Reads /input/<id>.in, writes /output/<id>.out (MAKEFUN_INPUT_DIR /
MAKEFUN_OUTPUT_DIR override the directories for local grading).
"""

import os
from gc import disable
from _heapq import heappush, heappop

disable()

INF = 1 << 62


def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = ""
    for entry in os.listdir(inp):
        if entry.endswith(".in"):
            name = entry
            break
    with open(inp + "/" + name, "rb") as fh:
        a = list(map(int, fh.read().split()))

    push = heappush
    pop = heappop
    lines = []
    p = 1
    for _ in range(a[0]):
        n = a[p]
        m = a[p + 1]
        s = a[p + 2]
        p += 3
        hubs = a[p:p + s]
        p += s
        end = p + 3 * m
        if m == 0:
            # No roads: only the hubs themselves are reachable, at 0.
            p = end
            lines.append(f"{len(set(hubs))} 0")
            continue
        if s == n and len(set(hubs)) == n:
            # Every node is a hub: all reachable at distance 0.
            p = end
            lines.append(f"{n} 0")
            continue

        adj = [[] for _ in range(n)]
        for u, v, w in zip(a[p:end:3], a[p + 1:end:3], a[p + 2:end:3]):
            adj[u].append((v, w))

        # Dial's algorithm pays off only when every weight is small; a
        # sample keeps the check near-free on ordinary maps.
        dial_max = -1
        if m > 200 and max(a[p + 2:p + 602:3]) <= 15:
            w_max = max(a[p + 2:end:3])
            if w_max <= 15:
                dial_max = w_max
        p = end

        dist = [INF] * n
        count = 0
        total = 0
        if dial_max >= 0:
            size = dial_max + 1
            buckets = [[] for _ in range(size)]
            first = buckets[0]
            for h in hubs:
                if dist[h]:
                    dist[h] = 0
                    first.append(h)
            queued = len(first)
            d = 0
            idx = 0
            while queued:
                bucket = buckets[idx]
                while bucket:
                    u = bucket.pop()
                    queued -= 1
                    if dist[u] != d:
                        continue
                    count += 1
                    total += d
                    if count == n:
                        bucket.clear()
                        queued = 0
                        break
                    for v, w in adj[u]:
                        nd = d + w
                        if nd < dist[v]:
                            dist[v] = nd
                            j = idx + w
                            if j >= size:
                                j -= size
                            buckets[j].append(v)
                            queued += 1
                if not queued:
                    break
                # Jump to the next non-empty bucket; tentative distances
                # span at most dial_max, so one ring scan finds it.
                for delta in range(1, size):
                    j = idx + delta
                    if j >= size:
                        j -= size
                    if buckets[j]:
                        d += delta
                        idx = j
                        break
        else:
            heap = []
            for h in hubs:
                if dist[h]:
                    dist[h] = 0
                    heap.append(h)
            heap.sort()
            while heap:
                e = pop(heap)
                u = e & 8191
                d = e >> 13
                if d != dist[u]:
                    continue
                count += 1
                total += d
                if count == n:
                    break
                for v, w in adj[u]:
                    nd = d + w
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd << 13) | v)
        lines.append(f"{count} {total}")

    stem = name[:-3]
    with open(out + "/" + stem + ".out", "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
