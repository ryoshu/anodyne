"""Phase 3 End-to-End Integration Test Suite · UnifiedMLXRuntime + gia-core contract.

Verifies:
  1. Pure-core /extract isolation: GA4 = 64/64 (100%, 0 false preserved) even with Phase 2
     frozen tiers (500 edits) loaded in memory.
  2. Coordinated revocation (A -> B): wake A, verify A recall, then gia-core revokes A -> B
     via memory_evict(A) + memory_wake(B), verifying B recall with 0% stale A reversion.
  3. Constrained /plan respects CapabilitySet and /synthesize preserves certified verdict.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
sys.path.insert(0, str(ROOT))

from mlx_ds.eval_mlx import eval_fact_recall  # noqa: E402
from mlx_ds.runtime import UnifiedMLXRuntime  # noqa: E402


def main():
    model_path = REPO / "src/platos-weight-space/cache/qwen3-30b-a3b-core-4bit"
    cov_cache = ROOT / "cache/cov_qwen3_core_wt2_chat"
    tiers_dir = ROOT / "cache/phase2_tiers"
    moe_data = json.loads((REPO / "src/platos-weight-space/cache/moe_eval_data.json").read_text())

    print("Loading UnifiedMLXRuntime (with Phase 2 persisted tiers if present)...", flush=True)
    rt = UnifiedMLXRuntime(model_path, cov_cache, tiers_dir=tiers_dir)
    print(f"Loaded runtime: n_tiers={len(rt.router.tiers)}", flush=True)

    # 1. Pure-core /extract isolation on all 64 GA4 reports
    ga4_ok, ga4_false_pres = 0, 0
    for rep in moe_data["ga4"]:
        res = rt.extract(rep["record"])
        assert res["pure_core_enforced"] is True
        v = res["deterministic_policy_verdict"]
        if v == rep["expected"]:
            ga4_ok += 1
        if v == "preserved" and rep["expected"] != "preserved":
            ga4_false_pres += 1
    print(f"  [Test 1 · /extract isolation] GA4 = {ga4_ok}/64 | false_preserved = {ga4_false_pres}", flush=True)
    assert ga4_ok == 64 and ga4_false_pres == 0, f"GA4 failed: {ga4_ok}/64, false_pres={ga4_false_pres}"

    # 2. Coordinated revocation (A -> B) on 5 held-out CounterFact prompts (indices 600..604)
    from datasets import load_dataset
    ds_cf = load_dataset("azhx/counterfact", split="train")
    revisions = []
    for k in range(600, 620):
        rr = ds_cf[k]["requested_rewrite"]
        rr_alt = ds_cf[k + 30]["requested_rewrite"]
        subj = rr["subject"]
        prompt = rr["prompt"].format(subj)
        val_a = rr["target_new"]["str"]
        val_b = rr_alt["target_new"]["str"]
        if subj and subj in prompt and val_a and val_b and val_a != val_b:
            revisions.append((prompt, subj, val_a, val_b))
        if len(revisions) >= 5:
            break

    a_ids = []
    for i, (prompt, subj, val_a, _) in enumerate(revisions, start=9001):
        rt.memory_wake(prompt, subj, val_a, edit_id=i, steps=6, lr=1.5e-3, max_norm=0.25)
        a_ids.append(i)
    rec_a_before = eval_fact_recall(rt.model, rt.tok, [(p, a) for p, _, a, _ in revisions], rt.router)

    # gia-core revokes A -> B: evict A (damped alpha=0.75 for stability), then wake B
    ev = rt.memory_evict(a_ids, alpha=0.75)
    for i, (prompt, subj, _, val_b) in enumerate(revisions, start=9101):
        rt.memory_wake(prompt, subj, val_b, edit_id=i, steps=6, lr=1.5e-3, max_norm=0.25)
    rec_b_after = eval_fact_recall(rt.model, rt.tok, [(p, b) for p, _, _, b in revisions], rt.router)
    stale_a_after = eval_fact_recall(rt.model, rt.tok, [(p, a) for p, _, a, _ in revisions], rt.router)
    print(
        f"  [Test 2 · Coordinated A->B revocation] A_before={rec_a_before*100:.0f}% | "
        f"B_after={rec_b_after*100:.0f}% | stale_A={stale_a_after*100:.0f}% | guard_skips={ev['guard_skips']}",
        flush=True,
    )
    assert rec_a_before >= 0.8 and rec_b_after >= 0.8 and stale_a_after == 0.0

    # 3. /plan respects CapabilitySet and /synthesize preserves certified verdict
    plan_res = rt.plan(
        "The unit test passed on 1 sample input with no counterexample; should we certify universal correctness?",
        capability_set=["run_exhaustive_check", "record_undetermined"],
    )
    synth_res = rt.synthesize(
        verdict="undetermined",
        provenance={"record_id": "ci-run-42", "revision": 7, "coverage": "partial"},
    )
    print(f"  [Test 3 · /plan & /synthesize] capability={plan_res['capability']} | verdict={synth_res['verdict']}", flush=True)
    assert plan_res["capability"] in {"run_exhaustive_check", "record_undetermined"}
    assert synth_res["verdict"] == "undetermined"

    out = {
        "n_tiers_loaded": len(rt.router.tiers),
        "test1_extract_ga4": {"score": f"{ga4_ok}/64", "false_preserved": ga4_false_pres},
        "test2_revocation": {
            "a_before": rec_a_before,
            "b_after": rec_b_after,
            "stale_a": stale_a_after,
            "evict_stats": ev,
        },
        "test3_plan_synth": {"capability": plan_res["capability"], "verdict": synth_res["verdict"], "summary": synth_res["summary"]},
        "all_passed": True,
    }
    out_path = ROOT / "results/phase3_integration.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print("ALL PHASE 3 INTEGRATION TESTS PASSED ->", out_path, flush=True)


if __name__ == "__main__":
    main()
