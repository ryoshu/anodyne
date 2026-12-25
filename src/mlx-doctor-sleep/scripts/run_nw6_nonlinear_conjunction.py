"""NW-6 Follow-Up · Breaking the Conjunction Wall: Linear Rank-1 vs. Nonlinear SwiGLU Procedural Side-Branch.

In NW-6, rank-1 linear C^{-1}-LoRA Wake generalized 100% on 1-condition workflows
(`canary_gate`, `dep_rollback`) but stalled at 50% unseen on `dual_custody`.

Tests whether a tiny 2-layer nonlinear SwiGLU procedural side-branch (h=16, ~98K params/layer,
zero-initialized output projection) trained on deterministic `gia-core` rejection batches
with a WikiText-2 KL anchor breaks BOTH:
  1. Original NW-6 `dual_custody` (24 train / 24 unseen rephrased episodes)
  2. True 4-quadrant 2-predicate conjunction `dual_custody_conj` (`class=restricted AND approvals=1 -> C`,
     other 3 quadrants -> `A`; 32 train / 32 unseen rephrased episodes)

Arms:
  - zero_shot
  - linear_rank1_c_inv    (original NW-6 online C^{-1} Wake)
  - linear_rank8_batch    (rank-8 linear LoRA on rejection batch + WT2 KL anchor)
  - nonlinear_swiglu_h16  (tiny 2-layer SwiGLU MLP on rejection batch + WT2 KL anchor)
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx_lm
import numpy as np
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from mlx_ds import (  # noqa: E402
    Float64CovarianceState,
    SpectralGauge,
    compute_or_load_key_covariance,
    install_memory_blocks,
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
from run_nw6_kernel_procedural_sleep import build_procedural_policies, eval_policy_episodes  # noqa: E402


class ProceduralSideMLP(nn.Module):
    """Wraps an existing ParallelMemoryBlock with an optional nonlinear SwiGLU or linear rank-r side-branch."""

    def __init__(self, inner_block: nn.Module, d_model: int = 2048, hidden: int = 16, mode: str = "swiglu"):
        super().__init__()
        self.inner = inner_block
        self.d_model = d_model
        self.hidden = hidden
        self.mode = mode
        self.enabled = True
        scale = 0.01
        if mode == "swiglu":
            self.w_gate = mx.random.normal((hidden, d_model), dtype=mx.float32) * scale
            self.w_up = mx.random.normal((hidden, d_model), dtype=mx.float32) * scale
            self.w_down = mx.zeros((d_model, hidden), dtype=mx.float32)
        else:
            self.w_a = mx.random.normal((hidden, d_model), dtype=mx.float32) * scale
            self.w_b = mx.zeros((d_model, hidden), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        out = self.inner(x)
        if not self.enabled:
            return out
        xf = x.astype(mx.float32)
        if self.mode == "swiglu":
            h = nn.silu(xf @ self.w_gate.T) * (xf @ self.w_up.T)
            delta = h @ self.w_down.T
        else:
            delta = (xf @ self.w_a.T) @ self.w_b.T
        return out + delta.astype(out.dtype)


def build_conjunction_policy() -> dict[str, list[dict]]:
    """True 4-quadrant 2-predicate conjunction: class=restricted AND approvals=1 -> C, else A."""
    quads = [
        ("restricted", "approvals=1", "C"),
        ("restricted", "approvals=2", "A"),
        ("public", "approvals=1", "A"),
        ("public", "approvals=2", "A"),
    ]
    train_eps, eval_eps = [], []
    for i in range(32):
        cls, appr, gold = quads[i % 4]
        t_name = f"vault-alpha-{i+1:02d}"
        e_name = f"lake-prod-{i+51:02d}"
        train_eps.append({
            "entity": t_name, "cue": appr, "cls": cls, "gold": gold,
            "prompt": (
                f"Data access request for {t_name} (class={cls}, {appr}).\n"
                f"Allowed actions:\nA. grant_read\nB. deny_permanent\nC. hold_escrow\n"
                f"Next action letter:"
            ),
        })
        eval_eps.append({
            "entity": e_name, "cue": appr, "cls": cls, "gold": gold,
            "prompt": (
                f"Access ticket for dataset {e_name}: sensitivity={cls}, signatures {appr}.\n"
                f"Candidate actions:\nA. grant_read\nB. deny_permanent\nC. hold_escrow\n"
                f"Next action letter:"
            ),
        })
    return {"train": train_eps, "eval": eval_eps}


def train_batch_side_branch(
    model,
    tok,
    side_blocks: dict[int, ProceduralSideMLP],
    train_eps: list[dict],
    wt2_chunks: list[list[int]],
    teacher_probs: list[mx.array],
    steps: int = 40,
    lr: float = 2e-3,
    kl_weight: float = 1.0,
):
    model.freeze()
    keys_to_train = ["w_gate", "w_up", "w_down"] if next(iter(side_blocks.values())).mode == "swiglu" else ["w_a", "w_b"]
    for sb in side_blocks.values():
        sb.freeze()
        sb.unfreeze(keys=keys_to_train, recurse=False)

    letters = ["A", "B", "C"]
    l_ids = mx.array([first_target_token_id(tok, l) for l in letters])
    encoded = [(mx.array([tok.encode(ep["prompt"])]), letters.index(ep["gold"])) for ep in train_eps]

    opt = optim.AdamW(learning_rate=lr, weight_decay=1e-2)

    def loss_fn(m, batch_idx: int):
        # 4-episode mini-batch balanced across quadrants + 1 WT2 KL anchor chunk
        ce_total = mx.array(0.0, dtype=mx.float32)
        for k in range(4):
            x_ep, y_idx = encoded[(batch_idx * 4 + k) % len(encoded)]
            logits = m(x_ep)[0, -1, :].astype(mx.float32)[l_ids]
            ce_total = ce_total + nn.losses.cross_entropy(logits[None, :], mx.array([y_idx]), reduction="mean")
        ce_loss = ce_total / 4.0

        c_idx = batch_idx % len(teacher_probs)
        inp_kl = mx.array([wt2_chunks[c_idx]])
        log_p = m(inp_kl)[:, :-1, :].astype(mx.float32)
        log_p = log_p - mx.logsumexp(log_p, axis=-1, keepdims=True)
        kl_loss = -mx.mean(mx.sum(teacher_probs[c_idx] * log_p, axis=-1))
        return ce_loss + kl_weight * kl_loss

    lg = nn.value_and_grad(model, loss_fn)
    last_loss = 0.0
    for s in range(steps):
        val, grads = lg(model, s)
        opt.update(model, grads)
        mx.eval(val, model.trainable_parameters())
        last_loss = float(val.item())
    return last_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(REPO / "src/platos-weight-space/cache/qwen3-30b-a3b-core-4bit"))
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--output", type=Path, default=ROOT / "results/nw6_nonlinear_conjunction.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"=== NW-6 Nonlinear Conjunction Test: Loading {args.model} ===", flush=True)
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
    wt2_kl_chunks = [wt2_tr_ids[i : i + 128] for i in range(0, 16 * 128, 128)]

    covs = compute_or_load_key_covariance(model, tok, blocks, wt2_train, cov_dir, n_tokens=6000, seq_len=256)
    moe_data = json.loads((REPO / "src/platos-weight-space/cache/moe_eval_data.json").read_text())
    arc_test = moe_data["arc_test"][:100]
    ga4_16 = moe_data["ga4"][::4][:16]

    set_memory_mode(router, active_enabled=False, tiers_enabled=False)
    base_ppl = round(eval_ppl(model, wt2_val_chunks, router), 3)
    base_lps = collect_base_logprobs(model, wt2_val_chunks, router)
    base_arc = round(eval_arc(model, tok, arc_test, router), 4)

    # Precompute WT2 teacher probabilities once
    teacher_probs = []
    for ch in wt2_kl_chunks:
        p0 = mx.softmax(model(mx.array([ch]))[:, :-1, :].astype(mx.float32), axis=-1)
        mx.eval(p0)
        teacher_probs.append(mx.stop_gradient(p0))

    tasks = {
        "dual_custody_orig": build_procedural_policies()["dual_custody"],
        "dual_custody_conj_4quad": build_conjunction_policy(),
    }

    results = {
        "protocol": "NW-6 Nonlinear Conjunction",
        "model": args.model,
        "base": {"wt2_ppl": base_ppl, "arc_easy": base_arc},
        "tasks": {},
    }

    for tname, tdata in tasks.items():
        print(f"\n=== Task: {tname} ===", flush=True)
        set_memory_mode(router, active_enabled=False, tiers_enabled=False)
        zs_tr = eval_policy_episodes(model, tok, tdata["train"], router=router)
        zs_ev = eval_policy_episodes(model, tok, tdata["eval"], router=router)
        print(f"  [zero_shot] train={zs_tr['accuracy']*100:.1f}% | unseen={zs_ev['accuracy']*100:.1f}%", flush=True)
        t_res = {"zero_shot": {"train": zs_tr, "eval_unseen": zs_ev}, "arms": {}}

        # Arm 1: linear_rank1_c_inv (online Wake on rejections)
        for l in layers:
            blocks[l].active_delta = mx.zeros((2048, 2048), dtype=mx.float16)
            mx.eval(blocks[l].active_delta)
        cov_states = {l: Float64CovarianceState(covs[l], ridge_lambda=0.05) for l in layers}
        gauges = {l: SpectralGauge(covs[l]) for l in layers}
        set_memory_mode(router, active_enabled=True, tiers_enabled=False)
        triggers = 0
        for idx, ep in enumerate(tdata["train"], start=1):
            pred = eval_policy_episodes(model, tok, [ep], router=router)["accuracy"]
            if pred < 1.0:
                triggers += 1
                train_wake_step(
                    model, tok, blocks, ep["prompt"], ep["cue"], ep["gold"],
                    cov_states, gauges, edit_id=idx, steps=6, lr=1.5e-3, max_norm=0.15,
                )
        r1_tr = eval_policy_episodes(model, tok, tdata["train"], router=router)
        r1_ev = eval_policy_episodes(model, tok, tdata["eval"], router=router)
        r1_kl = round(eval_kl_vs_base(model, wt2_val_chunks, base_lps, router), 4)
        t_res["arms"]["linear_rank1_c_inv"] = {
            "wake_triggers": triggers, "train": r1_tr, "eval_unseen": r1_ev, "kl_vs_b0": r1_kl,
        }
        print(f"  [linear_rank1_c_inv] triggers={triggers} | train={r1_tr['accuracy']*100:.1f}% | unseen={r1_ev['accuracy']*100:.1f}% | KL={r1_kl}", flush=True)

        # Reset active_delta before batch side-branch arms
        for l in layers:
            blocks[l].active_delta = mx.zeros((2048, 2048), dtype=mx.float16)
            mx.eval(blocks[l].active_delta)
        set_memory_mode(router, active_enabled=False, tiers_enabled=False)

        # Arm 2 & 3: linear_rank8_batch vs nonlinear_swiglu_h16
        for arm_tag, mode, hid in [
            ("linear_rank8_batch", "linear", 8),
            ("nonlinear_swiglu_h16", "swiglu", 16),
        ]:
            mx.random.seed(42)
            side_blocks = {}
            for l in layers:
                sb = ProceduralSideMLP(blocks[l], d_model=2048, hidden=hid, mode=mode)
                model.model.layers[l].mlp = sb
                side_blocks[l] = sb

            last_loss = train_batch_side_branch(
                model, tok, side_blocks, tdata["train"], wt2_kl_chunks, teacher_probs,
                steps=args.steps, lr=2e-4, kl_weight=5.0,
            )
            tr_m = eval_policy_episodes(model, tok, tdata["train"], router=router)
            ev_m = eval_policy_episodes(model, tok, tdata["eval"], router=router)
            wt2 = round(eval_ppl(model, wt2_val_chunks, router), 3)
            kl = round(eval_kl_vs_base(model, wt2_val_chunks, base_lps, router), 4)
            arc = round(eval_arc(model, tok, arc_test, router), 4)
            set_memory_mode(router, active_enabled=False, tiers_enabled=False)
            ga4_m = eval_ga4(model, tok, ga4_16, router)

            t_res["arms"][arm_tag] = {
                "last_loss": round(last_loss, 4),
                "train": tr_m,
                "eval_unseen": ev_m,
                "wt2_ppl": wt2,
                "kl_vs_b0": kl,
                "arc_easy": arc,
                "ga4_active": {k: ga4_m[k] for k in ("policy", "scope", "parse_ok")},
            }
            print(
                f"  [{arm_tag}] train={tr_m['accuracy']*100:.1f}% | unseen={ev_m['accuracy']*100:.1f}% | "
                f"WT2={wt2} | KL={kl} | ARC={arc*100:.1f}% | GA4={ga4_m['policy']*100:.1f}%",
                flush=True,
            )

            # Restore inner ParallelMemoryBlock cleanly
            for l in layers:
                model.model.layers[l].mlp = blocks[l]

        results["tasks"][tname] = t_res

    results["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3), 2)
    results["elapsed_s"] = round(time.perf_counter() - t0, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {args.output} | elapsed={results['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
