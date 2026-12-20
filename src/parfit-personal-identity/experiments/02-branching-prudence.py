#!/usr/bin/env python3
"""P2: Exhaustive check of dynamic consistency for branch-splitting vs. leaf-counting care on DAGs."""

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


def sinks(n: int, adj: dict[int, set[int]]) -> list[int]:
    return [u for u in range(n) if not adj[u]]


def uniform_branch_weights(n: int, adj: dict[int, set[int]]) -> list[dict[int, Fraction]]:
    """Compute w(u, l) for every node u and sink l under uniform branch splitting."""
    leaves = sinks(n, adj)
    w = [{l: Fraction(0) for l in leaves} for _ in range(n)]
    for u in reversed(range(n)):
        if not adj[u]:
            w[u][u] = Fraction(1)
        else:
            d = Fraction(1, len(adj[u]))
            for v in adj[u]:
                for l in leaves:
                    w[u][l] += d * w[v][l]
    return w


def is_proportional_on_support(wu: dict[int, Fraction], wv: dict[int, Fraction]) -> bool:
    supp = [l for l, val in wv.items() if val > 0]
    for l1 in supp:
        for l2 in supp:
            if wu[l1] * wv[l2] != wu[l2] * wv[l1]:
                return False
    return True


def has_asymmetric_reconvergence(n: int, adj: dict[int, set[int]], w: list[dict[int, Fraction]]) -> bool:
    """Check if any edge u -> v has a leaf of v bypass-reachable from u and another not."""
    for u in range(n):
        for v in adj[u]:
            supp_v = [l for l, val in w[v].items() if val > 0]
            bypass = {
                l for l in supp_v
                if any(w[v2][l] > 0 for v2 in adj[u] if v2 != v)
            }
            if 0 < len(bypass) < len(supp_v):
                return True
    return False


def main():
    for n in (4, 5):
        total = 0
        dc_uniform = 0
        asym_count = 0
        sym_reconv_fail = 0
        for adj in all_dags(n):
            total += 1
            w = uniform_branch_weights(n, adj)
            dc = all(
                is_proportional_on_support(w[u], w[v])
                for u in range(n)
                for v in adj[u]
            )
            asym = has_asymmetric_reconvergence(n, adj, w)
            if asym:
                assert not dc, "Asymmetric reconvergence must break dynamic consistency!"
                asym_count += 1
            if dc:
                dc_uniform += 1
            elif not asym:
                sym_reconv_fail += 1
        print(f"n = {n} ({total} DAGs):")
        print(f"  Uniform branch-splitting dynamically consistent: {dc_uniform}/{total}")
        print(f"  DAGs with asymmetric reconvergence (always fail): {asym_count}/{total}")
        print(f"  DAGs failing DC despite symmetric bypass support: {sym_reconv_fail}/{total}")

    # Verify the 5-stage diamond witness: 0 -> {1, 2}, 1 -> {3, 4}, 2 -> {3}
    diamond = {0: {1, 2}, 1: {3, 4}, 2: {3}, 3: set(), 4: set()}
    w = uniform_branch_weights(5, diamond)
    delta = {3: Fraction(2), 4: Fraction(-3)}
    val0 = sum(w[0][l] * delta[l] for l in (3, 4))
    val1 = sum(w[1][l] * delta[l] for l in (3, 4))
    print(f"\n5-stage diamond witness (0->{{1,2}}, 1->{{3,4}}, 2->{{3}}):")
    print(f"  w(0) = { {l: str(w[0][l]) for l in (3, 4)} }, w(1) = { {l: str(w[1][l]) for l in (3, 4)} }")
    print(f"  Trade Delta=(+2 at 3, -3 at 4): eval(0) = {val0}, eval(1) = {val1}")
    assert val0 > 0 and val1 < 0


if __name__ == "__main__":
    main()
