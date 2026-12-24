"""NW-4 · Weight-Space Holonomy & Parfitian Agent Fission–Fusion.

Empirical neural realization of Anodyne's formal Parfit (P1-P3), Holonomy (HS1-HS2), and
Nietzsche (N1) theorems on frozen 4-bit Qwen3-30B-A3B-core-4bit (8.4 GB, d=2048, L=[12..16]):

  - Part A (Closed-Loop Holonomy & Order Non-Commutativity, 3 seeds):
      1. Closed semantic loop: B0 -> Wake(A) -> Wake(B) -> Evict(A) -> Evict(B) at alpha in {0.75, 1.0}.
         Measures residual ||ΔW_loop||_F, KL(B0 || T_loop) on WT2, and guard skips.
      2. Order non-commutativity: Wake(A) -> Wake(B) vs. Wake(B) -> Wake(A) on disjoint vs.
         25%-overlapping entity streams.
  - Part B (Parfitian Fission-Fusion, Branch A || Branch B):
      Forks B0 into Branch A (70 unique + 30 conflict rev=1) and Branch B (70 unique + 30 conflict rev=2).
      Compares 3 fusion operators:
        (1) naive_sum: ΔW_A + ΔW_B
        (2) svd_avg_merge: rank-128 SVD(0.5*(ΔW_A + ΔW_B))
        (3) gia_routed_fusion: gia-core evicts superseded rev=1 keys from Branch A before freezing
            separate routed Tier_A and Tier_B, verified for Fuse(A,B) vs Fuse(B,A) flatness.
  - Part C (Neural Nietzschean Cyclic Drift, N1):
      4 cycles of A -> B -> C -> A updates (30 facts/hop) comparing Markovian overwrite vs.
      gia-core coordinated eviction before each revision.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm
import numpy as np
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
sys.path.insert(0, str(ROOT))

from mlx_ds import (  # noqa: E402
    Float64CovarianceState,
    Rank1TraceStore,
    SpectralGauge,
    compute_or_load_key_covariance,
    install_memory_blocks,
    train_wake_step,
)
from mlx_ds.adapters import set_memory_mode  # noqa: E402
from mlx_ds.eval_mlx import (  # noqa: E402
    collect_base_logprobs,
    eval_arc,
    eval_fact_recall,
    eval_kl_vs_base,
    eval_ppl,
)
from mlx_ds.neurogenesis import FrozenLoRATier, batched_lru_evict, freeze_active_to_tier  # noqa: E402


def reset_blocks(blocks, cov_states, router, covs, ridge_lambda=0.05):
    for l, blk in blocks.items():
        blk.active_delta = mx.zeros((blk.d_model, blk.d_model), dtype=mx.float16)
        mx.eval(blk.active_delta)
        cov_states[l] = Float64CovarianceState(covs[l], ridge_lambda=ridge_lambda)
    router.tiers = []
    router.pinned_tier_id = None
    set_memory_mode(router, active_enabled=True, tiers_enabled=False)


def get_deltas(blocks) -> dict[int, np.ndarray]:
    return {l: np.array(blk.active_delta.astype(mx.float32)) for l, blk in blocks.items()}


def set_deltas(blocks, deltas: dict[int, np.ndarray]):
    for l, dw in deltas.items():
        blocks[l].active_delta = mx.array(dw.astype(np.float16))
        mx.eval(blocks[l].active_delta)


def delta_frob(deltas: dict[int, np.ndarray], ref: dict[int, np.ndarray] | None = None) -> float:
    sq = 0.0
    for l, dw in deltas.items():
        diff = dw if ref is None else (dw - ref[l])
        sq += float(np.sum(diff.astype(np.float64) ** 2))
    return float(np.sqrt(sq))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(REPO / "src/platos-weight-space/cache/qwen3-30b-a3b-core-4bit"))
    parser.add_argument("--output", type=Path, default=ROOT / "results/nw4_holonomy_fission_fusion.json")
    parser.add_argument("--part-b-only", action="store_true", help="Re-run Part B only and merge into existing output JSON")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"=== NW-4: Loading {args.model} ===", flush=True)
    model, tok = mlx_lm.load(args.model)
    layers = [12, 13, 14, 15, 16]
    blocks, router = install_memory_blocks(model, layers=layers, d_model=2048, tier_threshold=0.85)
    cov_dir = ROOT / "cache/cov_qwen3_core_wt2_chat"

    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt2_train = [r["text"] for r in ds_tr if r["text"].strip()]
    ds_va = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt2_val_ids = tok.encode("\n\n".join(r["text"] for r in ds_va if r["text"].strip()), add_special_tokens=False)
    wt2_val_chunks = [wt2_val_ids[i : i + 256] for i in range(0, 16 * 256, 256)]

    covs = compute_or_load_key_covariance(model, tok, blocks, wt2_train, cov_dir, n_tokens=6000, seq_len=256)
    mean_path = cov_dir / f"mean_layer_{layers[0]}.npy"
    if mean_path.exists():
        router.key_mean = np.load(mean_path)
    gauges = {l: SpectralGauge(covs[l]) for l in layers}
    cov_states = {l: Float64CovarianceState(covs[l], ridge_lambda=0.05) for l in layers}

    moe_data = json.loads((REPO / "src/platos-weight-space/cache/moe_eval_data.json").read_text())
    arc_test = moe_data["arc_test"][:100]

    # Load CounterFact pool with distinct alternate targets for conflict/cycle tests
    ds_cf = load_dataset("azhx/counterfact", split="train")
    pool = []
    seen_subj = set()
    for row in ds_cf:
        rr = row["requested_rewrite"]
        subj = rr["subject"]
        prompt = rr["prompt"].format(subj)
        t_new = rr["target_new"]["str"]
        t_true = rr["target_true"]["str"]
        if subj and t_new and t_true and t_new != t_true and subj in prompt and subj not in seen_subj:
            seen_subj.add(subj)
            pool.append({"prompt": prompt, "subject": subj, "target_a": t_new, "target_b": t_true})
        if len(pool) >= 400:
            break

    # Assign a distinct third target_c (rotated from another item's target_a) for 3-step cycles
    for i, item in enumerate(pool):
        c_cand = pool[(i + 73) % len(pool)]["target_a"]
        if c_cand in (item["target_a"], item["target_b"]):
            c_cand = pool[(i + 137) % len(pool)]["target_a"]
        item["target_c"] = c_cand

    base_ppl = round(eval_ppl(model, wt2_val_chunks, router), 3)
    base_lps = collect_base_logprobs(model, wt2_val_chunks, router)
    base_arc = round(eval_arc(model, tok, arc_test, router), 4)
    print(f"Base 8.4 GB Core | WT2={base_ppl} | ARC={base_arc*100:.1f}%", flush=True)

    if args.part_b_only and args.output.exists():
        results = json.loads(args.output.read_text())
    else:
        results = {
            "protocol": "NW-4",
            "model": args.model,
            "base": {"wt2_ppl": base_ppl, "arc_easy": base_arc},
            "part_a_holonomy": {},
            "part_b_fission_fusion": {},
            "part_c_nietzsche_cycles": {},
        }

    # =========================================================================
    # PART A: Closed-Loop Holonomy & Order Non-Commutativity (3 seeds)
    # =========================================================================
    if not args.part_b_only:
        print("\n=== Part A: Closed-Loop Holonomy & Order Non-Commutativity (3 seeds) ===", flush=True)
        part_a_seeds = {}
        for seed in (42, 43, 44):
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(pool))
            set_a = [pool[i] for i in perm[:40]]
            set_b_disj = [pool[i] for i in perm[40:80]]
            # 25% overlapping B: 30 disjoint + 10 same-subject conflicting edits from set_a
            set_b_ov = [pool[i] for i in perm[40:70]] + [
                {"prompt": x["prompt"], "subject": x["subject"], "target_a": x["target_b"]}
                for x in set_a[:10]
            ]

            # A1: Closed loop B0 -> Wake(A) -> Wake(B_disj) -> Evict(A) -> Evict(B_disj)
            loop_res = {}
            for alpha in (0.75, 1.0):
                reset_blocks(blocks, cov_states, router, covs)
                ts = Rank1TraceStore()
                for idx, f in enumerate(set_a, start=1):
                    train_wake_step(model, tok, blocks, f["prompt"], f["subject"], f["target_a"], cov_states, gauges, edit_id=idx, steps=6, lr=1.5e-3, max_norm=0.15, trace_store=ts)
                for idx, f in enumerate(set_b_disj, start=101):
                    train_wake_step(model, tok, blocks, f["prompt"], f["subject"], f["target_a"], cov_states, gauges, edit_id=idx, steps=6, lr=1.5e-3, max_norm=0.15, trace_store=ts)
                st_a = batched_lru_evict(blocks, cov_states, ts, list(range(1, 41)), alpha=alpha)
                st_b = batched_lru_evict(blocks, cov_states, ts, list(range(101, 141)), alpha=alpha)
                dw_loop = get_deltas(blocks)
                kl_loop = round(eval_kl_vs_base(model, wt2_val_chunks, base_lps, router), 5)
                ppl_loop = round(eval_ppl(model, wt2_val_chunks, router), 3)
                rec_a = round(eval_fact_recall(model, tok, [(f["prompt"], f["target_a"]) for f in set_a], router), 4)
                rec_b = round(eval_fact_recall(model, tok, [(f["prompt"], f["target_a"]) for f in set_b_disj], router), 4)
                loop_res[f"alpha_{alpha}"] = {
                    "frob_residual": round(delta_frob(dw_loop), 4),
                    "kl_vs_b0": kl_loop,
                    "wt2_ppl": ppl_loop,
                    "stale_a_recall": rec_a,
                    "stale_b_recall": rec_b,
                    "guard_skips": st_a.n_guard_skips + st_b.n_guard_skips,
                }

            # A2: Order non-commutativity Wake(A)->Wake(B_ov) vs Wake(B_ov)->Wake(A)
            reset_blocks(blocks, cov_states, router, covs)
            for idx, f in enumerate(set_a + set_b_ov, start=1):
                train_wake_step(model, tok, blocks, f["prompt"], f["subject"], f["target_a"], cov_states, gauges, edit_id=idx, steps=6, lr=1.5e-3, max_norm=0.15)
            dw_ab = get_deltas(blocks)
            lps_ab = collect_base_logprobs(model, wt2_val_chunks, router)
            ab_conflict_b = round(eval_fact_recall(model, tok, [(f["prompt"], f["target_b"]) for f in set_a[:10]], router), 4)
            ab_conflict_a = round(eval_fact_recall(model, tok, [(f["prompt"], f["target_a"]) for f in set_a[:10]], router), 4)

            reset_blocks(blocks, cov_states, router, covs)
            for idx, f in enumerate(set_b_ov + set_a, start=1):
                train_wake_step(model, tok, blocks, f["prompt"], f["subject"], f["target_a"], cov_states, gauges, edit_id=idx, steps=6, lr=1.5e-3, max_norm=0.15)
            dw_ba = get_deltas(blocks)
            kl_ab_ba = round(eval_kl_vs_base(model, wt2_val_chunks, lps_ab, router), 5)
            ba_conflict_b = round(eval_fact_recall(model, tok, [(f["prompt"], f["target_b"]) for f in set_a[:10]], router), 4)
            ba_conflict_a = round(eval_fact_recall(model, tok, [(f["prompt"], f["target_a"]) for f in set_a[:10]], router), 4)

            part_a_seeds[f"seed_{seed}"] = {
                "closed_loop": loop_res,
                "order_noncommutativity": {
                    "delta_frob_ab_vs_ba": round(delta_frob(dw_ab, dw_ba), 4),
                    "kl_ab_vs_ba": kl_ab_ba,
                    "ab_conflict_b_win": ab_conflict_b,
                    "ab_conflict_a_stale": ab_conflict_a,
                    "ba_conflict_a_win": ba_conflict_a,
                    "ba_conflict_b_stale": ba_conflict_b,
                },
            }
            print(
                f"  [Seed {seed}] Loop(a=0.75) frob={loop_res['alpha_0.75']['frob_residual']:.3f} KL={loop_res['alpha_0.75']['kl_vs_b0']:.5f} skips={loop_res['alpha_0.75']['guard_skips']} | "
                f"Order AB vs BA: dFrob={delta_frob(dw_ab, dw_ba):.3f} KL={kl_ab_ba:.5f}",
                flush=True,
            )
        results["part_a_holonomy"] = part_a_seeds

    # =========================================================================
    # PART B: Parfitian Fission-Fusion (Branch A || Branch B)
    # =========================================================================
    print("\n=== Part B: Parfitian Fission-Fusion (Branch A || Branch B) ===", flush=True)
    uniq_a = pool[100:170]     # 70 unique facts in Branch A
    uniq_b = pool[170:240]     # 70 unique facts in Branch B
    conflicts = pool[240:270]  # 30 conflict facts: Branch A has target_a (rev=1), Branch B has target_b (rev=2)

    # Train Branch A independently from B0
    reset_blocks(blocks, cov_states, router, covs)
    ts_a = Rank1TraceStore()
    keys_a_uniq, keys_a_conf = [], []
    for idx, f in enumerate(uniq_a, start=1):
        w = train_wake_step(model, tok, blocks, f["prompt"], f["subject"], f["target_a"], cov_states, gauges, edit_id=idx, steps=6, lr=1.5e-3, max_norm=0.15, trace_store=ts_a)
        keys_a_uniq.append(w.entry_key)
    for idx, f in enumerate(conflicts, start=101):
        w = train_wake_step(model, tok, blocks, f["prompt"], f["subject"], f["target_a"], cov_states, gauges, edit_id=idx, steps=6, lr=1.5e-3, max_norm=0.15, trace_store=ts_a)
        keys_a_conf.append(w.entry_key)
    dw_branch_a = get_deltas(blocks)
    cov_a_snapshot = {l: Float64CovarianceState(covs[l], ridge_lambda=0.05) for l in layers}
    # For gia_routed_fusion, evict the 30 superseded conflict IDs (101..130) from Branch A BEFORE freezing Tier_A
    st_evict_a = batched_lru_evict(blocks, cov_states, ts_a, list(range(101, 131)), alpha=0.75)
    tier_a_clean = freeze_active_to_tier(blocks, cov_states, router, keys_a_uniq, rank=128)
    tier_a_clean.tier_id = 0

    # Train Branch B independently from B0
    reset_blocks(blocks, cov_states, router, covs)
    keys_b = []
    for idx, f in enumerate(uniq_b, start=201):
        w = train_wake_step(model, tok, blocks, f["prompt"], f["subject"], f["target_a"], cov_states, gauges, edit_id=idx, steps=6, lr=1.5e-3, max_norm=0.15)
        keys_b.append(w.entry_key)
    for idx, f in enumerate(conflicts, start=301):
        w = train_wake_step(model, tok, blocks, f["prompt"], f["subject"], f["target_b"], cov_states, gauges, edit_id=idx, steps=6, lr=1.5e-3, max_norm=0.15)
        keys_b.append(w.entry_key)
    dw_branch_b = get_deltas(blocks)
    tier_b = freeze_active_to_tier(blocks, cov_states, router, keys_b, rank=128)
    tier_b.tier_id = 1

    pairs_ua = [(f["prompt"], f["target_a"]) for f in uniq_a]
    pairs_ub = [(f["prompt"], f["target_a"]) for f in uniq_b]
    pairs_win = [(f["prompt"], f["target_b"]) for f in conflicts]
    pairs_lose = [(f["prompt"], f["target_a"]) for f in conflicts]

    def eval_fusion(tag: str) -> dict:
        r_ua = round(eval_fact_recall(model, tok, pairs_ua, router), 4)
        r_ub = round(eval_fact_recall(model, tok, pairs_ub, router), 4)
        r_win = round(eval_fact_recall(model, tok, pairs_win, router), 4)
        r_lose = round(eval_fact_recall(model, tok, pairs_lose, router), 4)
        ppl = round(eval_ppl(model, wt2_val_chunks, router), 3)
        kl = round(eval_kl_vs_base(model, wt2_val_chunks, base_lps, router), 4)
        arc = round(eval_arc(model, tok, arc_test, router), 4)
        print(
            f"  [Fusion {tag:20s}] UniqA={r_ua*100:5.1f}% | UniqB={r_ub*100:5.1f}% | "
            f"Winner(rev2)={r_win*100:5.1f}% | StaleLoser(rev1)={r_lose*100:5.1f}% | WT2={ppl} | KL={kl} | ARC={arc*100:.1f}%",
            flush=True,
        )
        return {
            "unique_a_recall": r_ua,
            "unique_b_recall": r_ub,
            "conflict_winner_rev2": r_win,
            "conflict_stale_loser_rev1": r_lose,
            "wt2_ppl": ppl,
            "kl_vs_b0": kl,
            "arc_easy": arc,
        }

    # Fusion 1: naive_sum (ΔW_A + ΔW_B)
    reset_blocks(blocks, cov_states, router, covs)
    set_deltas(blocks, {l: dw_branch_a[l] + dw_branch_b[l] for l in layers})
    m_sum = eval_fusion("naive_sum")

    # Fusion 2: svd_avg_merge (0.5*(ΔW_A + ΔW_B))
    reset_blocks(blocks, cov_states, router, covs)
    set_deltas(blocks, {l: 0.5 * (dw_branch_a[l] + dw_branch_b[l]) for l in layers})
    m_avg = eval_fusion("svd_avg_0.5")

    # Fusion 3: gia_routed_fusion ([Tier_A_clean, Tier_B]) + order invariance check ([Tier_B, Tier_A_clean])
    reset_blocks(blocks, cov_states, router, covs)
    set_memory_mode(router, active_enabled=False, tiers_enabled=True)
    router.tiers = [tier_a_clean, tier_b]
    m_gia_ab = eval_fusion("gia_routed_AB")
    lps_gia_ab = collect_base_logprobs(model, wt2_val_chunks, router)

    router.tiers = [tier_b, tier_a_clean]
    m_gia_ba = eval_fusion("gia_routed_BA")
    kl_gia_order = round(eval_kl_vs_base(model, wt2_val_chunks, lps_gia_ab, router), 6)
    print(f"  [Parfit Flatness Check] KL(gia_routed_AB || gia_routed_BA) = {kl_gia_order:.6f}", flush=True)

    results["part_b_fission_fusion"] = {
        "evict_a_guard_skips": st_evict_a.n_guard_skips,
        "naive_sum": m_sum,
        "svd_avg_0.5": m_avg,
        "gia_routed_AB": m_gia_ab,
        "gia_routed_BA": m_gia_ba,
        "kl_gia_order_asymmetry": kl_gia_order,
    }

    # =========================================================================
    # PART C: Neural Nietzschean Cyclic Drift (N1: 4 cycles of A -> B -> C -> A)
    # =========================================================================
    if not args.part_b_only:
        print("\n=== Part C: Neural Nietzschean Cyclic Drift (4 cycles of A->B->C->A, 30 facts) ===", flush=True)
        cyc_items = pool[270:300]
        for mode in ("markov_overwrite", "gia_evict_before_revise"):
            reset_blocks(blocks, cov_states, router, covs)
            ts_c = Rank1TraceStore()
            cycle_log = []
            active_ids: list[int] = []
            next_id = 1
            for cyc in range(1, 5):
                for stage, tkey in (("A", "target_a"), ("B", "target_b"), ("C", "target_c"), ("A_ret", "target_a")):
                    if mode == "gia_evict_before_revise" and active_ids:
                        batched_lru_evict(blocks, cov_states, ts_c, active_ids, alpha=0.75)
                        active_ids = []
                    new_ids = []
                    for f in cyc_items:
                        eid = next_id
                        next_id += 1
                        train_wake_step(
                            model, tok, blocks, f["prompt"], f["subject"], f[tkey], cov_states, gauges,
                            edit_id=eid, steps=6, lr=1.5e-3, max_norm=0.15, trace_store=ts_c,
                        )
                        new_ids.append(eid)
                    active_ids = new_ids
                rec_a = round(eval_fact_recall(model, tok, [(f["prompt"], f["target_a"]) for f in cyc_items], router), 4)
                stale_c = round(eval_fact_recall(model, tok, [(f["prompt"], f["target_c"]) for f in cyc_items], router), 4)
                ppl_c = round(eval_ppl(model, wt2_val_chunks, router), 3)
                kl_c = round(eval_kl_vs_base(model, wt2_val_chunks, base_lps, router), 4)
                frob_c = round(delta_frob(get_deltas(blocks)), 3)
                cycle_log.append({"cycle": cyc, "a_recall": rec_a, "stale_c": stale_c, "wt2_ppl": ppl_c, "kl_vs_b0": kl_c, "delta_frob": frob_c})
                print(f"  [{mode:23s} cyc={cyc}] A_rec={rec_a*100:5.1f}% | stale_C={stale_c*100:5.1f}% | WT2={ppl_c} | KL={kl_c} | ||dW||={frob_c}", flush=True)
            results["part_c_nietzsche_cycles"][mode] = cycle_log

    results["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3), 2)
    results["elapsed_s"] = round(time.perf_counter() - t0, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    print(f"\nSaved NW-4 results to {args.output} | elapsed={results['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
