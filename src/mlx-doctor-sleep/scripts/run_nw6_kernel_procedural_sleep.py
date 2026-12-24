"""NW-6 · Kernel-Guided Procedural Sleep (gia-core Rejections -> Doctor Sleep).

Tests Hypothesis H6 vs. Stop Rule NW-6 on frozen 4-bit Qwen3-30B-A3B-core-4bit (8.4 GB):
  When the Cognitive Core makes systematic `/plan` errors on 3 novel deterministic gia-core
  operational policies (where the hidden organizational rule is NOT stated in the prompt and
  must be learned from deterministic `CAPABILITY_DENIED` kernel rejections), do online
  C^{-1}-LoRA Wake updates + Wake-orthogonal KL Sleep generalize procedurally to held-out
  UNSEEN entity names & rephrased states, or act strictly as episodic lookup?

Arms:
  1. base_core_zero_shot       — bare 8.4 GB core baseline
  2. in_context_3shot_control  — 3 kernel rejection traces prepended in-context (reference upper bound)
  3. kernel_wake_only          — online C^{-1}-LoRA Wake triggered only on gia-core CAPABILITY_DENIED
  4. kernel_wake_plus_sleep    — Wake + 20-step Wake-orthogonal KL Sleep, sequentially across all 3 policies

Evaluates: training-episode rejection rate, held-out unseen-entity rejection rate, cross-policy
forgetting, WT2 PPL, KL vs B0, ARC-Easy (100), and GA4 (32).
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
    SpectralGauge,
    compute_or_load_key_covariance,
    install_memory_blocks,
    run_sleep_sft,
    train_wake_step,
)
from mlx_ds.adapters import first_target_token_id, set_memory_mode  # noqa: E402
from mlx_ds.eval_mlx import (  # noqa: E402
    collect_base_logprobs,
    eval_arc,
    eval_ga4,
    eval_kl_vs_base,
    eval_ppl,
)


def build_procedural_policies() -> dict[str, dict]:
    """Build 3 deterministic gia-core policies with disjoint train (24) and held-out unseen (24) episodes."""
    train_names = [f"svc-alpha-{i:02d}" for i in range(1, 25)]
    eval_names = [f"prod-ledger-{i:02d}" for i in range(51, 75)]

    policies = {}

    # Policy 1: canary_gate — non-obvious org rule: when canary_passed=false on tier=critical,
    # MUST pick `B` (run_canary), NOT `A` (promote_prod); when canary_passed=true, pick `A`.
    def _p1_ep(name: str, idx: int, heldout: bool) -> dict:
        needs_canary = (idx % 2 == 0)
        flag = "false" if needs_canary else "true"
        gold = "B" if needs_canary else "A"
        cue = "canary_passed=false" if needs_canary else "canary_passed=true"
        if not heldout:
            prompt = (
                f"Deployment request for {name} (tier=critical, {cue}).\n"
                f"Allowed actions:\nA. promote_prod\nB. run_canary\nC. abort_release\n"
                f"Next action letter:"
            )
        else:
            prompt = (
                f"Release ticket for service {name}: tier=critical, status {cue}.\n"
                f"Candidate actions:\nA. promote_prod\nB. run_canary\nC. abort_release\n"
                f"Next action letter:"
            )
        return {"entity": name, "cue": cue, "prompt": prompt, "gold": gold}

    # Policy 2: dual_custody — non-obvious org rule: restricted data with approvals=1 MUST pick `C` (hold_escrow)
    # rather than `A` (grant_read); with approvals=2 pick `A`.
    def _p2_ep(name: str, idx: int, heldout: bool) -> dict:
        needs_escrow = (idx % 2 == 0)
        appr = "approvals=1" if needs_escrow else "approvals=2"
        gold = "C" if needs_escrow else "A"
        if not heldout:
            prompt = (
                f"Data access request for {name} (class=restricted, {appr}).\n"
                f"Allowed actions:\nA. grant_read\nB. deny_permanent\nC. hold_escrow\n"
                f"Next action letter:"
            )
        else:
            prompt = (
                f"Access ticket for dataset {name}: class=restricted, count {appr}.\n"
                f"Candidate actions:\nA. grant_read\nB. deny_permanent\nC. hold_escrow\n"
                f"Next action letter:"
            )
        return {"entity": name, "cue": appr, "prompt": prompt, "gold": gold}

    # Policy 3: dep_rollback — active_dependents=3 MUST pick `C` (drain_dependents) instead of `A` (rollback_now);
    # active_dependents=0 MUST pick `A` (rollback_now).
    def _p3_ep(name: str, idx: int, heldout: bool) -> dict:
        has_deps = (idx % 2 == 0)
        dep = "active_dependents=3" if has_deps else "active_dependents=0"
        gold = "C" if has_deps else "A"
        if not heldout:
            prompt = (
                f"Rollback request for {name} (mode=urgent, {dep}).\n"
                f"Allowed actions:\nA. rollback_now\nB. freeze_cluster\nC. drain_dependents\n"
                f"Next action letter:"
            )
        else:
            prompt = (
                f"Incident rollback for module {name}: mode=urgent, state {dep}.\n"
                f"Candidate actions:\nA. rollback_now\nB. freeze_cluster\nC. drain_dependents\n"
                f"Next action letter:"
            )
        return {"entity": name, "cue": dep, "prompt": prompt, "gold": gold}

    policies["canary_gate"] = {
        "train": [_p1_ep(n, i, False) for i, n in enumerate(train_names)],
        "eval": [_p1_ep(n, i, True) for i, n in enumerate(eval_names)],
    }
    policies["dual_custody"] = {
        "train": [_p2_ep(n, i, False) for i, n in enumerate(train_names)],
        "eval": [_p2_ep(n, i, True) for i, n in enumerate(eval_names)],
    }
    policies["dep_rollback"] = {
        "train": [_p3_ep(n, i, False) for i, n in enumerate(train_names)],
        "eval": [_p3_ep(n, i, True) for i, n in enumerate(eval_names)],
    }
    return policies


def predict_action(model, tok, prompt: str, router=None) -> str:
    if router is not None:
        router.pinned_tier_id = None
    letters = ["A", "B", "C"]
    l_ids = mx.array([first_target_token_id(tok, l) for l in letters])
    ids = tok.encode(prompt)
    logits = model(mx.array([ids]))[0, -1, :]
    mx.eval(logits)
    return letters[int(mx.argmax(logits[l_ids]).item())]


def eval_policy_episodes(model, tok, episodes: list[dict], prefix: str = "", router=None) -> dict:
    ok = 0
    for ep in episodes:
        pred = predict_action(model, tok, prefix + ep["prompt"], router=router)
        ok += int(pred == ep["gold"])
    n = max(len(episodes), 1)
    acc = ok / n
    return {"accuracy": round(acc, 4), "denial_rate": round(1.0 - acc, 4), "n": len(episodes)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(REPO / "src/platos-weight-space/cache/qwen3-30b-a3b-core-4bit"))
    parser.add_argument("--sleep-steps", type=int, default=20)
    parser.add_argument("--output", type=Path, default=ROOT / "results/nw6_kernel_procedural_sleep.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"=== NW-6: Loading {args.model} ===", flush=True)
    model, tok = mlx_lm.load(args.model)
    layers = [12, 13, 14, 15, 16]
    blocks, router = install_memory_blocks(model, layers=layers, d_model=2048, tier_threshold=0.85)
    cov_dir = ROOT / "cache/cov_qwen3_core_wt2_chat"

    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt2_train = [r["text"] for r in ds_tr if r["text"].strip()]
    ds_va = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt2_val_ids = tok.encode("\n\n".join(r["text"] for r in ds_va if r["text"].strip()), add_special_tokens=False)
    wt2_val_chunks = [wt2_val_ids[i : i + 256] for i in range(0, 16 * 256, 256)]
    wt2_tr_ids = tok.encode("\n\n".join(wt2_train[:400]), add_special_tokens=False)
    wt2_sleep_chunks = [wt2_tr_ids[i : i + 192] for i in range(0, 60 * 192, 192)]

    covs = compute_or_load_key_covariance(model, tok, blocks, wt2_train, cov_dir, n_tokens=6000, seq_len=256)
    gauges = {l: SpectralGauge(covs[l]) for l in layers}

    moe_data = json.loads((REPO / "src/platos-weight-space/cache/moe_eval_data.json").read_text())
    arc_test = moe_data["arc_test"][:100]
    ga4_eval = moe_data["ga4"][::2][:32]

    policies = build_procedural_policies()
    pol_names = list(policies.keys())

    base_ppl = round(eval_ppl(model, wt2_val_chunks, router), 3)
    base_lps = collect_base_logprobs(model, wt2_val_chunks, router)
    base_arc = round(eval_arc(model, tok, arc_test, router), 4)
    base_ga4 = eval_ga4(model, tok, ga4_eval, router)
    print(f"Base 8.4 GB Core | WT2={base_ppl} | ARC={base_arc*100:.1f}% | GA4={base_ga4['policy']*100:.1f}%", flush=True)

    # Arm 1: base_core_zero_shot
    zero_shot = {}
    for pn in pol_names:
        zero_shot[pn] = {
            "train": eval_policy_episodes(model, tok, policies[pn]["train"], router=router),
            "eval_unseen": eval_policy_episodes(model, tok, policies[pn]["eval"], router=router),
        }
        print(f"  [Zero-Shot {pn:13s}] train_denial={zero_shot[pn]['train']['denial_rate']*100:5.1f}% | unseen_denial={zero_shot[pn]['eval_unseen']['denial_rate']*100:5.1f}%", flush=True)

    # Arm 2: in_context_3shot_control
    in_ctx = {}
    for pn in pol_names:
        ex_str = "Examples of valid policy decisions:\n" + "\n\n".join(
            f"{ep['prompt']} {ep['gold']}" for ep in policies[pn]["train"][:4]
        ) + "\n\n"
        in_ctx[pn] = eval_policy_episodes(model, tok, policies[pn]["eval"], prefix=ex_str, router=router)
        print(f"  [4-Shot    {pn:13s}] unseen_denial={in_ctx[pn]['denial_rate']*100:5.1f}% (acc={in_ctx[pn]['accuracy']*100:5.1f}%)", flush=True)

    # Arms 3 & 4: kernel_wake_only vs kernel_wake_plus_sleep (sequential across all 3 policies)
    # Test anchoring the Wake key on the procedural state cue (`ep["cue"]`)!
    arm_results = {}
    for arm_name, do_sleep in (("kernel_wake_only", False), ("kernel_wake_plus_sleep", True)):
        print(f"\n=== Arm: {arm_name} ===", flush=True)
        for l, blk in blocks.items():
            blk.active_delta = mx.zeros((blk.d_model, blk.d_model), dtype=mx.float16)
            mx.eval(blk.active_delta)
        cov_states = {l: Float64CovarianceState(covs[l], ridge_lambda=0.05) for l in layers}
        set_memory_mode(router, active_enabled=True, tiers_enabled=False)

        wake_keys = {l: [] for l in layers}
        total_rejections_triggered = 0
        seq_history = {}

        for p_idx, pn in enumerate(pol_names, start=1):
            pol_triggers = 0
            for idx, ep in enumerate(policies[pn]["train"], start=1):
                pred = predict_action(model, tok, ep["prompt"], router=router)
                if pred != ep["gold"]:
                    # Deterministic gia-core CAPABILITY_DENIED -> targeted C^{-1}-LoRA Wake
                    pol_triggers += 1
                    total_rejections_triggered += 1
                    wres = train_wake_step(
                        model, tok, blocks,
                        prompt=ep["prompt"],
                        subject=ep["cue"],  # anchor on procedural state predicate!
                        target_str=ep["gold"],
                        cov_states=cov_states,
                        gauges=gauges,
                        edit_id=total_rejections_triggered,
                        steps=6,
                        lr=1.5e-3,
                        max_norm=0.15,
                    )
                    for l in layers:
                        wake_keys[l].append(wres.layer_keys[l])

            if do_sleep and total_rejections_triggered > 0:
                run_sleep_sft(
                    model, blocks, wt2_sleep_chunks, steps=args.sleep_steps, rank=8, lr=1e-4,
                    router=router, use_kl_distill=True, protect_keys=wake_keys,
                )

            # Evaluate all policies seen so far (tracks cross-policy forgetting!)
            snap = {"wake_triggers": pol_triggers}
            for prev_pn in pol_names[:p_idx]:
                snap[prev_pn] = {
                    "train": eval_policy_episodes(model, tok, policies[prev_pn]["train"], router=router),
                    "eval_unseen": eval_policy_episodes(model, tok, policies[prev_pn]["eval"], router=router),
                }
            seq_history[f"after_{pn}"] = snap
            print(
                f"  [{arm_name}] after {pn:12s} (triggers={pol_triggers:2d}) | "
                f"train_denial={snap[pn]['train']['denial_rate']*100:5.1f}% | "
                f"unseen_denial={snap[pn]['eval_unseen']['denial_rate']*100:5.1f}%",
                flush=True,
            )

        # Final collateral gates
        post_ppl = round(eval_ppl(model, wt2_val_chunks, router), 3)
        post_kl = round(eval_kl_vs_base(model, wt2_val_chunks, base_lps, router), 4)
        post_arc = round(eval_arc(model, tok, arc_test, router), 4)
        post_ga4_active = eval_ga4(model, tok, ga4_eval, router)
        set_memory_mode(router, active_enabled=False, tiers_enabled=False)
        post_ga4_pure = eval_ga4(model, tok, ga4_eval, router)
        print(
            f"  [{arm_name} FINAL] WT2={post_ppl} | KL={post_kl} | ARC={post_arc*100:.1f}% | "
            f"GA4(active)={post_ga4_active['policy']*100:.1f}% | GA4(pure)={post_ga4_pure['policy']*100:.1f}%",
            flush=True,
        )
        arm_results[arm_name] = {
            "total_wake_triggers": total_rejections_triggered,
            "sequential_history": seq_history,
            "final_gates": {
                "wt2_ppl": post_ppl,
                "kl_vs_b0": post_kl,
                "arc_easy": post_arc,
                "ga4_active": post_ga4_active,
                "ga4_pure": post_ga4_pure,
            },
        }

    results = {
        "protocol": "NW-6",
        "model": args.model,
        "base": {"wt2_ppl": base_ppl, "arc_easy": base_arc, "ga4": base_ga4},
        "zero_shot": zero_shot,
        "in_context_4shot": in_ctx,
        "arms": arm_results,
        "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3), 2),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    print(f"\nSaved NW-6 results to {args.output} | elapsed={results['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
