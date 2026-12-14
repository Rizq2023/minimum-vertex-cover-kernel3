#!/usr/bin/env python3
"""Exact minimum vertex cover for batches of small undirected graphs.

Reads /input/<id>.in and writes /output/<id>.out, one integer per
graph; with no input files it reads stdin and writes stdout instead
(the public sample path).

A minimum vertex cover is the complement of a maximum independent
set, and an independent set in a graph is a clique in its complement.
So each connected component is solved as a maximum-clique problem on
the complement graph with a bitset branch-and-bound: candidates are
greedily coloured, the colour numbers bound how much any branch can
still add, and branches that cannot beat the incumbent are cut.
Duplicate edges collapse in the adjacency masks; isolated vertices
never belong to a cover and are dropped before components are split.
"""
import os
import sys
from glob import glob


def colour_order(adj, cand):
    """Greedy colouring of the candidate set.

    Returns vertices grouped by colour class with their colour
    numbers; a clique can take at most one vertex per colour, so
    size + colour is an upper bound for any completion.
    """
    order = []
    colours = []
    colour = 0
    rest = cand
    while rest:
        colour += 1
        avail = rest
        while avail:
            low = avail & -avail
            v = low.bit_length() - 1
            order.append(v)
            colours.append(colour)
            rest &= ~low
            avail &= ~low
            avail &= ~adj[v]  # same colour class: pairwise non-adjacent
    return order, colours


def max_clique(adj, n):
    """Exact maximum clique size of a graph given by adjacency masks."""
    best = 0
    # Seed the incumbent with a greedy clique so pruning starts strong.
    cand = (1 << n) - 1
    greedy = 0
    while cand:
        # Take a highest-degree candidate, keep only its neighbours.
        pick, pick_deg = -1, -1
        m = cand
        while m:
            low = m & -m
            v = low.bit_length() - 1
            m ^= low
            deg = (adj[v] & cand).bit_count()
            if deg > pick_deg:
                pick, pick_deg = v, deg
        greedy += 1
        cand &= adj[pick]
    best = greedy

    def expand(size, cand):
        nonlocal best
        order, colours = colour_order(adj, cand)
        for i in range(len(order) - 1, -1, -1):
            if size + colours[i] <= best:
                return
            v = order[i]
            deeper = cand & adj[v]
            if deeper:
                expand(size + 1, deeper)
            elif size + 1 > best:
                best = size + 1
            cand &= ~(1 << v)

    expand(0, (1 << n) - 1)
    return best


def component_cover(adj, comp_vertices):
    """Minimum cover of one component, via complement maximum clique."""
    index = {v: i for i, v in enumerate(comp_vertices)}
    size = len(comp_vertices)
    full = (1 << size) - 1
    complement = []
    for v in comp_vertices:
        neighbours = 0
        m = adj[v]
        while m:
            low = m & -m
            u = low.bit_length() - 1
            m ^= low
            if u in index:
                neighbours |= 1 << index[u]
        complement.append(full & ~neighbours & ~(1 << index[v]))
    return size - max_clique(complement, size)


def solve_graph(n, adj):
    active = 0
    for v in range(n):
        if adj[v]:
            active |= 1 << v
    total = 0
    while active:
        seed = (active & -active).bit_length() - 1
        comp = []
        stack = [seed]
        seen = 1 << seed
        while stack:
            v = stack.pop()
            comp.append(v)
            new = adj[v] & active & ~seen
            while new:
                low = new & -new
                u = low.bit_length() - 1
                new ^= low
                seen |= low
                stack.append(u)
        total += component_cover(adj, comp)
        for v in comp:
            active &= ~(1 << v)
    return total


def solve_text(text):
    nums = list(map(int, text.split()))
    if not nums:
        return ""
    pos = 1
    out = []
    for _ in range(nums[0]):
        n, m = nums[pos], nums[pos + 1]
        pos += 2
        adj = [0] * n
        for _ in range(m):
            u, v = nums[pos], nums[pos + 1]
            pos += 2
            if u != v:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        out.append(str(solve_graph(n, adj)))
    return "\n".join(out) + ("\n" if out else "")


def main():
    inputs = sorted(glob("/input/*.in"))
    if inputs:
        os.makedirs("/output", exist_ok=True)
        for path in inputs:
            with open(path) as fh:
                result = solve_text(fh.read())
            name = os.path.basename(path)[:-3] + ".out"
            with open(os.path.join("/output", name), "w") as fh:
                fh.write(result)
    else:
        sys.stdout.write(solve_text(sys.stdin.read()))


if __name__ == "__main__":
    main()
