#!/usr/bin/env python3
"""QP1: Automorphism groups, fixing numbers, and pointwise vs. setwise anchors on 4-element structures."""

from itertools import permutations, combinations


def aut_group(n: int, rel) -> list[tuple[int, ...]]:
    return [
        p for p in permutations(range(n))
        if all(rel(p[x], p[y]) == rel(x, y) for x in range(n) for y in range(n))
    ]


def stab_pointwise(G: list[tuple[int, ...]], A: set[int]) -> list[tuple[int, ...]]:
    return [p for p in G if all(p[a] == a for a in A)]


def stab_setwise(G: list[tuple[int, ...]], S: set[int]) -> list[tuple[int, ...]]:
    return [p for p in G if all((p[x] in S) == (x in S) for x in range(len(p)))]


def min_fixing_number(n: int, G: list[tuple[int, ...]]) -> tuple[int, set[int]]:
    for k in range(n + 1):
        for comb in combinations(range(n), k):
            if len(stab_pointwise(G, set(comb))) == 1:
                return k, set(comb)
    raise AssertionError("unreachable")


def main():
    n = 4
    structures = {
        "empty4": lambda x, y: False,
        "undirCycle4": lambda x, y: (x - y) % 4 in (1, 3),
        "dirCycle4": lambda x, y: (x + 1) % 4 == y,
        "path4": lambda x, y: x + 1 == y,
    }
    for name, rel in structures.items():
        G = aut_group(n, rel)
        k, witness = min_fixing_number(n, G)
        print(f"{name:12s}: |Aut| = {len(G):2d}, fix = {k}, minimal anchor witness = {sorted(witness)}")

    # Compare pointwise vs. setwise anchoring on dirCycle4
    G_dir = aut_group(n, structures["dirCycle4"])
    pt0 = stab_pointwise(G_dir, {0})
    sw02 = stab_setwise(G_dir, {0, 2})
    print(f"\ndirCycle4: |Stab_pt({{0}})| = {len(pt0)}, |Stab_set({{0, 2}})| = {len(sw02)}")
    assert len(pt0) == 1 and len(sw02) == 2

    # Compare single vs. pair anchor on undirCycle4
    G_undir = aut_group(n, structures["undirCycle4"])
    pt0_u = stab_pointwise(G_undir, {0})
    pt01_u = stab_pointwise(G_undir, {0, 1})
    orb1 = {p[1] for p in pt0_u}
    print(f"undirCycle4: |Stab_pt({{0}})| = {len(pt0_u)} (orbit of 1 = {sorted(orb1)}), |Stab_pt({{0, 1}})| = {len(pt01_u)}")
    assert len(pt0_u) == 2 and orb1 == {1, 3} and len(pt01_u) == 1


if __name__ == "__main__":
    main()
