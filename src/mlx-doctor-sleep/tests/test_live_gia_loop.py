"""Next #2 Live End-to-End HTTP Integration Test · gia-core Kernel <-> UnifiedMLXRuntime Server.

Spins up the real HTTP server (server.py) on localhost with the 8.4 GB Qwen3-30B-A3B Cognitive Core
and the 4 persisted Phase 2 SVD-LoRA tiers, then executes three live over-the-wire HTTP scenarios:
  A. Multi-turn epistemic verification (partial -> authority withholds certify_preserved -> re-project
     -> exhaustive probe -> pure-core /extract -> certified preserved + SHA-256 provenance + /synthesize).
  B. Transactional safety: stale expected_revision rejected atomically (REVISION_CONFLICT) &
     unauthorized certify_preserved on partial evidence denied (CAPABILITY_DENIED).
  C. Live coordinated A -> B revocation + 10-step KL Sleep over HTTP + post-mutation /extract parity
     (16/16 GA4 reports, 0 false preserved).
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import HTTPServer
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
sys.path.insert(0, str(ROOT))

from mlx_ds.client import MLXRuntimeClient  # noqa: E402
from mlx_ds.gia_kernel import CapabilityAuthority, GIAAgentLoop, TransactionalStore  # noqa: E402
from mlx_ds.runtime import UnifiedMLXRuntime  # noqa: E402
from server import make_handler  # noqa: E402


def main():
    model_path = REPO / "src/platos-weight-space/cache/qwen3-30b-a3b-core-4bit"
    cov_cache = ROOT / "cache/cov_qwen3_core_wt2_chat"
    tiers_dir = ROOT / "cache/phase2_tiers"
    moe_data = json.loads((REPO / "src/platos-weight-space/cache/moe_eval_data.json").read_text())

    print("Starting live UnifiedMLXRuntime HTTP server...", flush=True)
    # Initialize model + HTTPServer on the same single worker thread so MLX GPU streams stay thread-affine.
    ready = threading.Event()
    holder: dict = {}

    def _serve():
        rt = UnifiedMLXRuntime(model_path, cov_cache, tiers_dir=tiers_dir)
        srv = HTTPServer(("127.0.0.1", 0), make_handler(rt))
        holder["srv"] = srv
        holder["port"] = srv.server_address[1]
        ready.set()
        srv.serve_forever()

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    ready.wait()
    srv, port = holder["srv"], holder["port"]

    try:
        client = MLXRuntimeClient(f"http://127.0.0.1:{port}")
        health = client.health()
        print(f"  [HTTP /health] {health}", flush=True)
        assert health["status"] == "ok" and health["n_tiers"] == 4

        store = TransactionalStore()
        authority = CapabilityAuthority(store)
        loop = GIAAgentLoop(client, store, authority)

        # Pick a matched partial_pass + exhaustive_pass pair from GA4
        partial_rep = next(r for r in moe_data["ga4"] if r["regime"] == "partial_pass" and r["wording"] == "ci_log")
        exh_rep = next(r for r in moe_data["ga4"] if r["id"] == partial_rep["id"] and r["regime"] == "exhaustive_pass" and r["wording"] == "ci_log")

        # --- Scenario A: Live multi-turn epistemic verification ---
        scen_a = loop.run_verification_task(
            task_key=f"verify:{partial_rep['id']}",
            query="The unit test passed on 1 sample input without a counterexample. Choose the next admissible action.",
            l1_probes={
                "partial": lambda: (f"ci:{partial_rep['id']}:partial", partial_rep["record"]),
                "exhaustive": lambda: (f"ci:{exh_rep['id']}:exhaustive", exh_rep["record"]),
            },
        )
        print(
            f"  [Scenario A · Multi-turn HTTP] turn1={scen_a['turns'][0]['committed_verdict']} "
            f"(plan={scen_a['turns'][0]['planner_choice']}) -> turn2={scen_a['final_verdict']} "
            f"(rev={scen_a['final_revision']})",
            flush=True,
        )
        assert scen_a["turns"][0]["committed_verdict"] == "undetermined"
        assert scen_a["final_verdict"] == "preserved"

        # --- Scenario B: Atomic stale-revision & capability-denial checks ---
        rev_rejected = False
        try:
            authority.execute(
                expected_revision=0,  # stale!
                target_key="stale_check",
                extracted_fields=[True, True, False],
                record_ids=["ci:stale"],
                requested_capability="certify_preserved",
            )
        except ValueError as e:
            rev_rejected = "REVISION_CONFLICT" in str(e)

        cap_denied = False
        try:
            authority.execute(
                expected_revision=store.revision,
                target_key="cap_check",
                extracted_fields=[False, True, False],  # partial!
                record_ids=["ci:partial"],
                requested_capability="certify_preserved",
            )
        except PermissionError as e:
            cap_denied = "CAPABILITY_DENIED" in str(e)

        print(f"  [Scenario B · Authority Guards] stale_rev_rejected={rev_rejected} | partial_certify_denied={cap_denied}", flush=True)
        assert rev_rejected and cap_denied

        # --- Scenario C: Live A -> B revocation + KL Sleep over HTTP + post-mutation /extract ---
        ds_cf = load_dataset("azhx/counterfact", split="train")
        revs = []
        for k in range(600, 620):
            rr = ds_cf[k]["requested_rewrite"]
            rr_alt = ds_cf[k + 30]["requested_rewrite"]
            subj, prompt, va, vb = rr["subject"], rr["prompt"].format(rr["subject"]), rr["target_new"]["str"], rr_alt["target_new"]["str"]
            if subj and subj in prompt and va and vb and va != vb:
                revs.append((f"cf_{k}", prompt, subj, va, vb))
            if len(revs) >= 5:
                break

        for fk, prompt, subj, va, _ in revs:
            loop.commit_fact(fk, prompt, subj, va)
        rec_a = client.memory_recall([(p, va) for _, p, _, va, _ in revs], active=True, tiers=False)["recall"]

        guard_skips = 0
        for fk, prompt, subj, _, vb in revs:
            upd = loop.revoke_and_update_fact(fk, prompt, subj, vb)
            if upd["evict"]:
                guard_skips += upd["evict"]["guard_skips"]

        # Trigger 10-step Wake-orthogonal KL Sleep over HTTP
        ds_wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        sleep_texts = [r["text"] for r in ds_wt.select(range(120)) if len(r["text"].strip()) > 120][:15]
        sleep_res = client.memory_sleep(sleep_texts, steps=10, lr=1e-4)

        rec_b = client.memory_recall([(p, vb) for _, p, _, _, vb in revs], active=True, tiers=False)["recall"]
        stale_a = client.memory_recall([(p, va) for _, p, _, va, _ in revs], active=True, tiers=False)["recall"]

        # Verify pure-core /extract STILL hits 16/16 balanced GA4 after all HTTP Wake/Evict/Sleep calls
        ga4_ok, ga4_fp = 0, 0
        for rep in moe_data["ga4"][:16]:
            er = client.extract(rep["record"])
            v = er["deterministic_policy_verdict"]
            if v == rep["expected"]:
                ga4_ok += 1
            if v == "preserved" and rep["expected"] != "preserved":
                ga4_fp += 1

        print(
            f"  [Scenario C · Live HTTP Revocation & Sleep] A_before={rec_a*100:.0f}% -> B_after={rec_b*100:.0f}% "
            f"| stale_A={stale_a*100:.0f}% | guard_skips={guard_skips} | sleep_loss={sleep_res['last_kl_loss']} "
            f"| post_mutation_GA4={ga4_ok}/16 (false_pres={ga4_fp})",
            flush=True,
        )
        assert rec_a >= 0.8 and rec_b >= 0.8 and stale_a == 0.0 and guard_skips == 0
        assert ga4_ok == 16 and ga4_fp == 0

        out = {
            "health": health,
            "scenario_a_multiturn": scen_a,
            "scenario_b_guards": {"stale_rev_rejected": rev_rejected, "partial_certify_denied": cap_denied},
            "scenario_c_revocation_sleep": {
                "a_before": rec_a,
                "b_after": rec_b,
                "stale_a": stale_a,
                "guard_skips": guard_skips,
                "sleep": sleep_res,
                "post_mutation_ga4": f"{ga4_ok}/16",
                "false_preserved": ga4_fp,
            },
            "audit_log_entries": len(store.audit_log),
            "all_passed": True,
        }
        out_path = ROOT / "results/live_gia_http_e2e.json"
        out_path.write_text(json.dumps(out, indent=2))
        print("ALL LIVE HTTP E2E TESTS PASSED ->", out_path, flush=True)
    finally:
        srv.shutdown()


if __name__ == "__main__":
    main()
