#!/usr/bin/env python3
"""P3: Exact fractional tiling characterization of dynamically consistent branch-splitting kernels."""

from fractions import Fraction
from itertools import product


def all_dags(n: int):
    pairs = [(u, v) for u in range(n) for v in range(u + 1, n)]
    for bits in product((0, 1), repeat=len(pairs)):
        adj = {u: set() for u in range(n)}
        for (u, v), b in zip(pairs, bits):
            if b:
                adj[u].add(v)
        yield adj


def leaf_sets(n: int, adj: dict[int, set[int]]) -> list[set[int]]:
    L = [set() for _ in range(n)]
    for u in reversed(range(n)):
        if not adj[u]:
            L[u] = {u}
        else:
            for v in adj[u]:
                L[u] |= L[v]
    return L


def has_positive_exact_tiling(sets: list[set[int]], universe: set[int]) -> bool:
    """Exact rational check for existence of c > 0 with sum_{j : l in sets[j]} c_j = 1 for all l in universe."""
    m = len(sets)
    U = sorted(universe)
    rows = [[Fraction(1 if l in sets[j] else 0) for j in range(m)] + [Fraction(1)] for l in U]
    r = 0
    pivots = []
    for col in range(m):
        piv = next((i for i in range(r, len(rows)) if rows[i][col] != 0), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        scale = rows[r][col]
        rows[r] = [x / scale for x in rows[r]]
        for i in range(len(rows)):
            if i != r and rows[i][col] != 0:
                f = rows[i][col]
                rows[i] = [rows[i][k] - f * rows[r][k] for k in range(m + 1)]
        pivots.append(col)
        r += 1
    for i in range(r, len(rows)):
        if rows[i][m] != 0:
            return False
    free = [j for j in range(m) if j not in pivots]
    ineqs = []
    for idx in range(len(free)):
        vec = [Fraction(0)] * len(free)
        vec[idx] = Fraction(1)
        ineqs.append((vec, Fraction(0)))
    for i in range(len(pivots)):
        vec = [-rows[i][f] for f in free]
        ineqs.append((vec, rows[i][m]))
    cur = ineqs
    for k in range(len(free) - 1, -1, -1):
        pos, neg, zero = [], [], []
        for vec, b in cur:
            a = vec[k]
            rest = vec[:k]
            if a > 0:
                pos.append(([x / a for x in rest], b / a))
            elif a < 0:
                neg.append(([x / (-a) for x in rest], b / (-a)))
            else:
                zero.append((rest, b))
        nxt = list(zero)
        for vp, bp in pos:
            for vn, bn in neg:
                nxt.append(([vp[j] + vn[j] for j in range(k)], bp + bn))
        cur = nxt
    return all(b > 0 for _, b in cur)


def uniform_dc(n: int, adj: dict[int, set[int]]) -> bool:
    sinks = [u for u in range(n) if not adj[u]]
    w = [{l: Fraction(0) for l in sinks} for _ in range(n)]
    for u in reversed(range(n)):
        if not adj[u]:
            w[u][u] = Fraction(1)
        else:
            d = Fraction(1, len(adj[u]))
            for v in adj[u]:
                for l in sinks:
                    w[u][l] += d * w[v][l]
    for u in range(n):
        for v in adj[u]:
            supp = [l for l, val in w[v].items() if val > 0]
            if any(w[u][l1] * w[v][l2] != w[u][l2] * w[v][l1] for l1 in supp for l2 in supp):
                return False
    return True


def has_asymmetric_reconvergence(n: int, adj: dict[int, set[int]], L: list[set[int]]) -> bool:
    for u in range(n):
        for v in adj[u]:
            bypass = set()
            for v2 in adj[u]:
                if v2 != v:
                    bypass |= (L[v] & L[v2])
            if 0 < len(bypass) < len(L[v]):
                return True
    return False


def main():
    for n in (4, 5):
        counts = {
            "uniform_dc": 0,
            "rescued_by_nonuniform": 0,
            "sym_bypass_impossible": 0,
            "asym_impossible": 0,
        }
        for adj in all_dags(n):
            L = leaf_sets(n, adj)
            tileable = all(
                has_positive_exact_tiling([L[v] for v in sorted(adj[u])], L[u])
                for u in range(n)
                if adj[u]
            )
            udc = uniform_dc(n, adj)
            asym = has_asymmetric_reconvergence(n, adj, L)
            if udc:
                assert tileable
                counts["uniform_dc"] += 1
            elif tileable:
                assert not asym
                counts["rescued_by_nonuniform"] += 1
            elif asym:
                assert not tileable
                counts["asym_impossible"] += 1
            else:
                counts["sym_bypass_impossible"] += 1
        total = sum(counts.values())
        print(f"n = {n} ({total} DAGs): {counts}")


if __name__ == "__main__":
    main()
