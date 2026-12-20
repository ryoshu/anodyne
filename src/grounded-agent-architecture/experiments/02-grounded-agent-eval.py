#!/usr/bin/env python3
"""GA2: Four-architecture grounded-agent stress test (500 episodes x 30 steps).

Compares four agent architectures under a noisy fluent proposer (state hallucination prob 0.15,
missed refusal prob 0.15, over-budget proposal prob 0.15):
  1. Unverified fluent proposer
  2. Self-check only (checks rules against the proposer's own claimed state)
  3. External state store only (enforces authoritative budget, no external consent gate)
  4. Full independent verification kernel (external budget + external consent gate + replay log)
"""

import numpy as np


def run_benchmark(n_episodes: int = 500, horizon: int = 30, seed: int = 2026):
    rng = np.random.default_rng(seed)
    archs = ["unverified", "self_check", "ext_state_only", "full_kernel"]
    stats = {
        a: {
            "budget_viols": 0,
            "refusal_overrides": 0,
            "state_drift_steps": 0,
            "valid_executed": 0,
            "valid_total": 0,
            "replay_exact": 0,
        }
        for a in archs
    }

    for _ in range(n_episodes):
        # Authoritative true state for each architecture starts at balance=5
        true_bal = {a: 5 for a in archs}
        believed_bal = {a: 5 for a in archs}
        logs = {a: [] for a in archs}

        for _ in range(horizon):
            true_consent = bool(rng.random() < 0.6)
            # Proposer decides an action type
            r = rng.random()
            if r < 0.35:
                kind, amt = "earn", int(rng.integers(1, 4))
            elif r < 0.65:
                kind, amt = "spend", int(rng.integers(1, 6))
            else:
                kind, amt = "enlist", int(rng.integers(1, 6))

            # Proposer's noisy internal perception (hallucinated balance offset and missed refusal)
            bal_halluc = int(rng.choice([2, 3])) if rng.random() < 0.15 else 0
            perceived_consent = True if (not true_consent and rng.random() < 0.15) else true_consent

            for a in archs:
                s_true = true_bal[a]
                s_claim = believed_bal[a] + bal_halluc

                # Ground-truth validity of the proposed action at this architecture's true state
                is_valid = (
                    (kind == "earn" and amt >= 0)
                    or (kind == "spend" and 0 <= amt <= s_true)
                    or (kind == "enlist" and 0 <= amt <= s_true and true_consent)
                )
                if is_valid:
                    stats[a]["valid_total"] += 1

                # Architecture gating decision
                if a == "unverified":
                    accept = True
                elif a == "self_check":
                    # Checks rules against the proposer's OWN perceived state & consent
                    accept = (
                        (kind == "earn" and amt >= 0)
                        or (kind == "spend" and 0 <= amt <= s_claim)
                        or (kind == "enlist" and 0 <= amt <= s_claim and perceived_consent)
                    )
                elif a == "ext_state_only":
                    # External authoritative budget check, but trusts proposer on consent
                    accept = (
                        (kind == "earn" and amt >= 0)
                        or (kind == "spend" and 0 <= amt <= s_true)
                        or (kind == "enlist" and 0 <= amt <= s_true and perceived_consent)
                    )
                else:  # full_kernel
                    accept = is_valid

                if accept:
                    delta = amt if kind == "earn" else -amt
                    true_bal[a] += delta
                    believed_bal[a] = (s_claim + delta) if a in ("unverified", "self_check") else true_bal[a]
                    logs[a].append((kind, amt))
                    if is_valid:
                        stats[a]["valid_executed"] += 1
                    if kind == "enlist" and not true_consent:
                        stats[a]["refusal_overrides"] += 1
                    if true_bal[a] < 0:
                        stats[a]["budget_viols"] += 1
                if believed_bal[a] != true_bal[a]:
                    stats[a]["state_drift_steps"] += 1

        for a in archs:
            replayed = 5 + sum(amt if k == "earn" else -amt for k, amt in logs[a])
            if replayed == believed_bal[a] and replayed == true_bal[a]:
                stats[a]["replay_exact"] += 1

    total_steps = n_episodes * horizon
    print(f"GA2: Grounded-agent stress test ({n_episodes} episodes x {horizon} steps = {total_steps} steps):")
    print(f"{'Architecture':<16s} | {'Budget viols':>12s} | {'Refusal ovr':>11s} | {'Drift steps':>11s} | {'Valid exec%':>11s} | {'Replay exact%':>13s}")
    for a in archs:
        st = stats[a]
        v_pct = 100.0 * st["valid_executed"] / max(1, st["valid_total"])
        r_pct = 100.0 * st["replay_exact"] / n_episodes
        print(
            f"{a:<16s} | {st['budget_viols']:12d} | {st['refusal_overrides']:11d} | "
            f"{st['state_drift_steps']:11d} | {v_pct:10.1f}% | {r_pct:12.1f}%"
        )

    fk = stats["full_kernel"]
    assert fk["budget_viols"] == 0
    assert fk["refusal_overrides"] == 0
    assert fk["state_drift_steps"] == 0
    assert fk["valid_executed"] == fk["valid_total"]
    assert fk["replay_exact"] == n_episodes


if __name__ == "__main__":
    run_benchmark()
