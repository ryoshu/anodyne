#!/usr/bin/env python3
"""HS2: Empirical simulation of state drift & loop holonomy on a cyclic 6-room TTRPG context graph.

Compares three transition regimes across 200 random closed/open trajectories of lengths L in {10, 20, 50, 100}:
  1. Unenforced noisy local proposer (true coboundary delta + discrete noise in {-1, 0, +1} with prob p=0.2)
  2. Local-plausibility filter (rejects transitions with |delta| > 2, checking only local plausibility)
  3. Deterministic external state enforcer (enforces delta = Phi(v) - Phi(u) from ground-truth store)
"""

import numpy as np


def make_six_room_graph():
    """6-room dungeon with 2 independent cycles: 0-1-2-3-0 and 2-4-5-3."""
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (2, 4), (4, 5), (5, 3),
    ]
    adj = {u: [] for u in range(6)}
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    # True global potential (e.g., elevation / canonical room-indexed state potential)
    phi = np.array([0, 1, 2, 1, 3, 2], dtype=int)
    return adj, phi


def simulate(adj, phi, length: int, n_trials: int = 200, noise_prob: float = 0.20, seed: int = 42):
    rng = np.random.default_rng(seed + length)
    drift_unenforced = []
    drift_local_filter = []
    drift_external = []
    loop_holonomy_unenforced = []
    loop_holonomy_local = []
    loop_holonomy_external = []

    for _ in range(n_trials):
        u = 0
        s_un = int(phi[u])
        s_lf = int(phi[u])
        s_ex = int(phi[u])
        for _ in range(length):
            v = int(rng.choice(adj[u]))
            true_delta = int(phi[v] - phi[u])  # always in {-1, +1}
            noise = int(rng.choice([-1, 1])) if rng.random() < noise_prob else 0
            proposed = true_delta + noise      # always in {-2, -1, 0, +1, +2}

            # 1. Unenforced
            s_un += proposed
            # 2. Local plausibility filter: accepts any transition with |delta| <= 2
            if abs(proposed) <= 2:
                s_lf += proposed
            # 3. Deterministic external state store
            s_ex += int(phi[v] - phi[u])
            u = v

            if u == 0:
                loop_holonomy_unenforced.append(abs(s_un - int(phi[0])))
                loop_holonomy_local.append(abs(s_lf - int(phi[0])))
                loop_holonomy_external.append(abs(s_ex - int(phi[0])))

        drift_unenforced.append(abs(s_un - int(phi[u])))
        drift_local_filter.append(abs(s_lf - int(phi[u])))
        drift_external.append(abs(s_ex - int(phi[u])))

    return {
        "L": length,
        "un_mean_drift": float(np.mean(drift_unenforced)),
        "un_viol_rate": float(np.mean([d > 0 for d in drift_unenforced])),
        "lf_mean_drift": float(np.mean(drift_local_filter)),
        "lf_viol_rate": float(np.mean([d > 0 for d in drift_local_filter])),
        "ex_mean_drift": float(np.mean(drift_external)),
        "ex_viol_rate": float(np.mean([d > 0 for d in drift_external])),
        "un_loop_hol": float(np.mean(loop_holonomy_unenforced)) if loop_holonomy_unenforced else 0.0,
        "ex_loop_hol": float(np.mean(loop_holonomy_external)) if loop_holonomy_external else 0.0,
    }


def main():
    adj, phi = make_six_room_graph()
    print("HS2: 6-room cyclic state graph (200 trials per horizon, noise_prob=0.20):")
    print(f"{'L':>4s} | {'Unenforced drift (viol%)':>25s} | {'Local filter |Δ|≤2 (viol%)':>27s} | {'External store (viol%)':>23s} | {'Loop |H| (un/ex)':>16s}")
    for L in (10, 20, 50, 100):
        r = simulate(adj, phi, L)
        print(
            f"{L:4d} | {r['un_mean_drift']:8.3f} ({100*r['un_viol_rate']:5.1f}%)       | "
            f"{r['lf_mean_drift']:8.3f} ({100*r['lf_viol_rate']:5.1f}%)         | "
            f"{r['ex_mean_drift']:8.3f} ({100*r['ex_viol_rate']:5.1f}%)     | "
            f"{r['un_loop_hol']:5.2f} / {r['ex_loop_hol']:4.2f}"
        )
        assert r["ex_mean_drift"] == 0.0 and r["ex_viol_rate"] == 0.0 and r["ex_loop_hol"] == 0.0


if __name__ == "__main__":
    main()
