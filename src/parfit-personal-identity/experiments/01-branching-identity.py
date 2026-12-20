#!/usr/bin/env python3
"""P1: Exhaustive check of persistence criteria and Lewis-Parfit duality on all 64 4-stage DAGs."""

from itertools import product


def all_dags(n: int):
    """Yield all topologically ordered DAGs on Fin n as adjacency dicts."""
    pairs = [(u, v) for u in range(n) for v in range(u + 1, n)]
    for bits in product((0, 1), repeat=len(pairs)):
        adj = {u: set() for u in range(n)}
        for (u, v), b in zip(pairs, bits):
            if b:
                adj[u].add(v)
        yield adj


def reach_matrix(n: int, adj: dict[int, set[int]]) -> list[list[bool]]:
    r = [[u == v for v in range(n)] for u in range(n)]
    for u in range(n):
        for v in adj[u]:
            r[u][v] = True
    for k in range(n):
        for i in range(n):
            if r[i][k]:
                for j in range(n):
                    if r[k][j]:
                        r[i][j] = True
    return r


def maximal_worms(n: int, adj: dict[int, set[int]]) -> list[tuple[int, ...]]:
    indeg = {v: 0 for v in range(n)}
    for u in range(n):
        for v in adj[u]:
            indeg[v] += 1
    sources = [u for u in range(n) if indeg[u] == 0]
    worms = []

    def dfs(path: list[int]):
        u = path[-1]
        if not adj[u]:
            worms.append(tuple(path))
        else:
            for v in sorted(adj[u]):
                dfs(path + [v])

    for s in sources:
        dfs([s])
    return worms


def count_in_out_paths(n: int, adj: dict[int, set[int]]):
    rev = {v: set() for v in range(n)}
    for u in range(n):
        for v in adj[u]:
            rev[v].add(u)
    in_paths = [0] * n
    for u in range(n):
        in_paths[u] = 1 if not rev[u] else sum(in_paths[p] for p in rev[u])
    out_paths = [0] * n
    for u in reversed(range(n)):
        out_paths[u] = 1 if not adj[u] else sum(out_paths[c] for c in adj[u])
    return in_paths, out_paths


def main():
    n = 4
    total_dags = 0
    duality_matches = 0
    count_formula_matches = 0
    equiv_iff_matches = 0
    equiv_count = 0
    shortcut_equiv_count = 0

    for adj in all_dags(n):
        total_dags += 1
        r = reach_matrix(n, adj)
        comp = [[r[u][v] or r[v][u] for v in range(n)] for u in range(n)]
        worms = maximal_worms(n, adj)
        in_same_worm = [
            [any(u in w and v in w for w in worms) for v in range(n)]
            for u in range(n)
        ]

        # 1. Lewis-Parfit duality: InSameWorm == Comparable
        assert in_same_worm == comp
        duality_matches += 1

        # 2. Exact worm counting: #{w : u in w} == in_paths[u] * out_paths[u]
        in_p, out_p = count_in_out_paths(n, adj)
        for u in range(n):
            actual = sum(1 for w in worms if u in w)
            assert actual == in_p[u] * out_p[u]
        count_formula_matches += 1

        # 3. Transitivity of InSameWorm <-> no genuine fission & no genuine fusion
        is_trans = all(
            (not (comp[a][b] and comp[b][c])) or comp[a][c]
            for a in range(n)
            for b in range(n)
            for c in range(n)
        )
        no_fission = all(
            comp[v1][v2]
            for u in range(n)
            for v1 in range(n)
            for v2 in range(n)
            if r[u][v1] and r[u][v2]
        )
        no_fusion = all(
            comp[u1][u2]
            for u1 in range(n)
            for u2 in range(n)
            for v in range(n)
            if r[u1][v] and r[u2][v]
        )
        assert is_trans == (no_fission and no_fusion)
        equiv_iff_matches += 1

        if is_trans:
            equiv_count += 1
            max_out = max(len(adj[u]) for u in range(n))
            indeg = [sum(1 for u in range(n) if v in adj[u]) for v in range(n)]
            if max_out > 1 or max(indeg) > 1:
                shortcut_equiv_count += 1

    print(f"Checked all {total_dags} topologically ordered {n}-stage DAGs:")
    print(f"  Lewis-Parfit duality (InSameWorm == Comparable): {duality_matches}/{total_dags}")
    print(f"  Exact worm count formula:                        {count_formula_matches}/{total_dags}")
    print(f"  Equivalence iff no genuine fission/fusion:       {equiv_iff_matches}/{total_dags}")
    print(f"  DAGs where InSameWorm is an equivalence:         {equiv_count}/{total_dags}")
    print(f"  Of those, DAGs with shortcut edges (deg > 1):    {shortcut_equiv_count}/{equiv_count}")


if __name__ == "__main__":
    main()
