"""Uncharted Experiment · MLX Doctor Sleep on Looped MoE (Inkling-2-Mini-core-4bit, d=2304).

Compares ParallelMemoryBlock (online float64 C^{-1}-LoRA Wake + Wake-orthogonal KL Sleep, B=100)
across three matched 4-layer bands on Inkling-2-Mini (layers 6..17 loop 3x):
  - Arm A: early_non_looped  [2, 3, 4, 5]     (1 pass  =  4 effective edit sites)
  - Arm B: mid_looped_3x     [8, 9, 10, 11]   (3 passes = 12 effective edit sites)
  - Arm C: late_non_looped   [18, 19, 20, 21] (1 pass  =  4 effective edit sites, depth control)

Measures:
  - New-fact recall (B=100, pre- and post-Sleep)
  - WT2 PPL, KL vs. B0, R_C / R_{C,0}, ARC-Easy (100)
  - Pass-to-pass key cosine similarity cos(k_p1, k_p2), cos(k_p2, k_p3), cos(k_p1, k_p3)
    and Wake activation alignment a @ k_p{1,2,3} inside looped layers!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx_lm
import numpy as np
from datasets import load_dataset
from optiq.models import install_vendored
from optiq.models.inkling2.layers import differentiable

install_vendored()

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
sys.path.insert(0, str(ROOT))

from mlx_ds.adapters import find_last_subject_token_idx, first_target_token_id  # noqa: E402
from mlx_ds.covariance import Float64CovarianceState, SpectralGauge  # noqa: E402
from mlx_ds.eval_mlx import collect_base_logprobs, eval_arc, eval_fact_recall, eval_kl_vs_base, eval_ppl  # noqa: E402


class LoopedParallelMemoryBlock(nn.Module):
    """Parallel residual-stream memory block supporting multi-pass looped layers (captures all passes)."""

    def __init__(self, base_mlp: nn.Module, layer_idx: int, d_model: int):
        super().__init__()
        self.base_mlp = base_mlp
        self.layer_idx = int(layer_idx)
        self.d_model = int(d_model)
        self.active_delta = mx.zeros((d_model, d_model), dtype=mx.float16)
        self.lora_a: mx.array | None = None
        self.lora_b: mx.array | None = None
        self.active_enabled: bool = True
        self.capture_passes: bool = False
        self.captured_inputs: list[mx.array] = []

    def __call__(self, x: mx.array) -> mx.array:
        if self.capture_passes:
            self.captured_inputs.append(x)
        out = self.base_mlp(x)
        if self.active_enabled:
            out = out + (x.astype(mx.float16) @ self.active_delta.T).astype(out.dtype)
        if self.lora_a is not None and self.lora_b is not None:
            delta = (x.astype(mx.float32) @ self.lora_a.T) @ self.lora_b.T
            out = out + delta.astype(out.dtype)
        return out

    def add_delta(self, dw_f32: np.ndarray, max_norm: float | None = None) -> np.ndarray:
        dw = np.asarray(dw_f32, dtype=np.float32)
        if max_norm is not None:
            nrm = float(np.linalg.norm(dw))
            if nrm > max_norm and nrm > 0:
                dw = dw * (max_norm / nrm)
        self.active_delta = (self.active_delta.astype(mx.float32) + mx.array(dw)).astype(mx.float16)
        mx.eval(self.active_delta)
        return dw


def install_inkling_blocks(model, layers: list[int], d_model: int = 2304):
    model.freeze()
    lm = model.model.language_model
    orig_mlps = {}
    blocks = {}
    for l in layers:
        orig_mlps[l] = lm.layers[l].mlp
        blk = LoopedParallelMemoryBlock(lm.layers[l].mlp, l, d_model)
        blk.freeze()
        lm.layers[l].mlp = blk
        blocks[l] = blk
    return blocks, orig_mlps


def uninstall_inkling_blocks(model, orig_mlps: dict):
    lm = model.model.language_model
    for l, mlp in orig_mlps.items():
        lm.layers[l].mlp = mlp


def compute_looped_cov(model, tok, blocks: dict[int, LoopedParallelMemoryBlock], texts: list[str], cache_dir: Path, n_tokens: int = 3000):
    cache_dir.mkdir(parents=True, exist_ok=True)
    covs = {}
    missing = [l for l in sorted(blocks) if not (cache_dir / f"cov_L{l}.npy").exists()]
    for l in sorted(blocks):
        if l not in missing:
            covs[l] = np.load(cache_dir / f"cov_L{l}.npy")
    if not missing:
        return covs

    d = blocks[missing[0]].d_model
    acc = {l: np.zeros((d, d), dtype=np.float64) for l in missing}
    tok_counts = {l: 0 for l in missing}

    for l in missing:
        blocks[l].capture_passes = True
        blocks[l].captured_inputs = []

    seen = 0
    try:
        for text in texts:
            if seen >= n_tokens:
                break
            ids = tok.encode(text)
            if len(ids) < 8:
                continue
            ids = ids[:256]
            for l in missing:
                blocks[l].captured_inputs = []
            _ = model(mx.array([ids]))
            for l in missing:
                mx.eval(*blocks[l].captured_inputs)
                for x_p in blocks[l].captured_inputs:
                    x = np.array(x_p.astype(mx.float32))[0].astype(np.float64)
                    acc[l] += x.T @ x
                    tok_counts[l] += x.shape[0]
                blocks[l].captured_inputs = []
            seen += len(ids)
    finally:
        for l in missing:
            blocks[l].capture_passes = False
            blocks[l].captured_inputs = []

    for l in missing:
        covs[l] = acc[l] / max(tok_counts[l], 1)
        np.save(cache_dir / f"cov_L{l}.npy", covs[l])
    return covs


def wake_step_inkling(
    model,
    tok,
    blocks: dict[int, LoopedParallelMemoryBlock],
    prompt: str,
    subject: str,
    target_str: str,
    cov_states: dict[int, Float64CovarianceState],
    gauges: dict[int, SpectralGauge],
    edit_id: int,
    steps: int = 6,
    lr: float = 1.5e-3,
    max_norm: float = 0.15,
):
    layers = sorted(blocks)
    ids = tok.encode(prompt)
    orig_len = len(ids)
    subj_idx = find_last_subject_token_idx(tok, prompt, subject)
    target_id = first_target_token_id(tok, target_str)
    pad_tok = int(tok.eos_token_id if tok.eos_token_id is not None else 0)
    x_in = mx.array([ids + [pad_tok] * max(0, 16 - orig_len)])

    for l in layers:
        blocks[l].capture_passes = True
        blocks[l].captured_inputs = []
    _ = model(x_in)

    pass_keys: dict[int, list[np.ndarray]] = {}
    mean_keys: dict[int, np.ndarray] = {}
    for l in layers:
        mx.eval(*blocks[l].captured_inputs)
        pk_list = []
        for x_p in blocks[l].captured_inputs:
            arr = np.array(x_p.astype(mx.float32))[0]
            pk_list.append(arr[min(subj_idx, arr.shape[0] - 1)].copy())
        pass_keys[l] = pk_list
        mean_keys[l] = np.mean(pk_list, axis=0).astype(np.float32)
        blocks[l].capture_passes = False
        blocks[l].captured_inputs = []

    # Pass-to-pass cosine diagnostics on first layer in band
    l0 = layers[0]
    p_cos = {}
    if len(pass_keys[l0]) >= 3:
        k1, k2, k3 = pass_keys[l0][0], pass_keys[l0][1], pass_keys[l0][2]
        def _cos(u, v):
            return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))
        p_cos = {"cos_12": _cos(k1, k2), "cos_23": _cos(k2, k3), "cos_13": _cos(k1, k3)}

    r_c_vals = [gauges[l].score(mean_keys[l]) for l in layers]
    a_vecs = {}
    for l in layers:
        pk = cov_states[l].project(mean_keys[l])
        a_vecs[l] = (pk / (float(np.linalg.norm(pk)) + 1e-12)).astype(np.float32)
        blocks[l].lora_a = mx.array(a_vecs[l][None, :])
        blocks[l].lora_b = mx.zeros((blocks[l].d_model, 1), dtype=mx.float32)
        blocks[l].freeze()
        blocks[l].unfreeze(keys=["lora_b"], recurse=False)

    # Measure how strongly a_l activates on each pass (|a_l @ k_p|)
    pass_align = [float(abs(np.dot(a_vecs[l0], kp))) for kp in pass_keys[l0]]

    def loss_fn(m):
        logits = m(x_in)[0, orig_len - 1, :].astype(mx.float32)
        return nn.losses.cross_entropy(logits[None, :], mx.array([target_id]), reduction="mean")

    opt = optim.Adam(learning_rate=lr)
    loss_and_grad = nn.value_and_grad(model, loss_fn)
    loss_b, loss_a = 0.0, 0.0
    with differentiable():
        for s in range(steps):
            val, grads = loss_and_grad(model)
            opt.update(model, grads)
            mx.eval(val, model.trainable_parameters())
            if s == 0:
                loss_b = float(val.item())
            loss_a = float(val.item())

    for l in layers:
        b_np = np.array(blocks[l].lora_b.astype(mx.float32))
        a_np = a_vecs[l][None, :]
        blocks[l].add_delta(b_np @ a_np, max_norm=max_norm)
        blocks[l].lora_a = None
        blocks[l].lora_b = None
        blocks[l].freeze()
        # Update C^{-1} with all pass keys (normalized weight 1/n_passes each)
        w = 0.01 / len(pass_keys[l])
        for kp in pass_keys[l]:
            cov_states[l].update(kp, weight=w, key_id=None)

    return {
        "r_c_mean": float(sum(r_c_vals) / len(r_c_vals)),
        "pass_keys": pass_keys,
        "p_cos": p_cos,
        "pass_align": pass_align,
        "loss_before": loss_b,
        "loss_after": loss_a,
    }


def sleep_kl_inkling(model, blocks: dict[int, LoopedParallelMemoryBlock], chunks, protect_keys: dict[int, list[np.ndarray]], steps: int = 30, lr: float = 1e-4):
    mx.random.seed(42)
    layers = sorted(blocks)
    n_chunks = len(chunks)

    for l in layers:
        blocks[l].active_enabled = False
    teacher_probs = []
    for s in range(steps):
        inp = mx.array([chunks[s % n_chunks]])
        p0 = mx.softmax(model(inp)[:, :-1, :].astype(mx.float32), axis=-1)
        mx.eval(p0)
        teacher_probs.append(mx.stop_gradient(p0))
    for l in layers:
        blocks[l].active_enabled = True

    for l in layers:
        d = blocks[l].d_model
        blocks[l].lora_a = mx.random.normal((8, d), dtype=mx.float32) * 0.01
        blocks[l].lora_b = mx.zeros((d, 8), dtype=mx.float32)
        blocks[l].freeze()
        blocks[l].unfreeze(keys=["lora_a", "lora_b"], recurse=False)

    opt = optim.AdamW(learning_rate=lr)

    def kl_loss(m, inp, p0):
        logits = m(inp)[:, :-1, :].astype(mx.float32)
        log_p = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        return -mx.mean(mx.sum(p0 * log_p, axis=-1))

    lg = nn.value_and_grad(model, kl_loss)
    last_loss = 0.0
    with differentiable():
        for s in range(steps):
            inp = mx.array([chunks[s % n_chunks]])
            val, grads = lg(model, inp, teacher_probs[s])
            opt.update(model, grads)
            mx.eval(val, model.trainable_parameters())
            last_loss = float(val.item())

    for l in layers:
        dw = np.array((blocks[l].lora_b @ blocks[l].lora_a).astype(mx.float32))
        if protect_keys[l]:
            k_mat = np.stack(protect_keys[l], axis=1).astype(np.float64)
            q, _ = np.linalg.qr(k_mat, mode="reduced")
            dw64 = dw.astype(np.float64)
            dw = (dw64 - (dw64 @ q) @ q.T).astype(np.float32)
        blocks[l].add_delta(dw, max_norm=None)
        blocks[l].lora_a = None
        blocks[l].lora_b = None
        blocks[l].freeze()
    return last_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(REPO / "src/platos-weight-space/cache/inkling2-mini-core-4bit"))
    parser.add_argument("--n-edits", type=int, default=100)
    parser.add_argument("--sleep-steps", type=int, default=30)
    parser.add_argument("--wake-steps", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--max-norm", type=float, default=0.15)
    parser.add_argument("--output", type=Path, default=ROOT / "results/inkling2_looped_sleep.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"Loading {args.model}...", flush=True)
    model, tok = mlx_lm.load(args.model)

    moe_data = json.loads((REPO / "src/platos-weight-space/cache/moe_eval_data.json").read_text())
    arc_test = moe_data["arc_test"][:100]

    ds_wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt2_train = [r["text"] for r in ds_wt_tr if r["text"].strip()]
    ds_wt_va = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt2_val_ids = tok.encode("\n\n".join(r["text"] for r in ds_wt_va if r["text"].strip()), add_special_tokens=False)
    wt2_val_chunks = [wt2_val_ids[i : i + 256] for i in range(0, 16 * 256, 256)]
    wt2_tr_ids = tok.encode("\n\n".join(wt2_train[:400]), add_special_tokens=False)
    wt2_sleep_chunks = [wt2_tr_ids[i : i + 192] for i in range(0, 60 * 192, 192)]

    ds_cf = load_dataset("azhx/counterfact", split="train")
    facts = []
    for row in ds_cf:
        rr = row["requested_rewrite"]
        subj, prompt, tgt = rr["subject"], rr["prompt"].format(rr["subject"]), rr["target_new"]["str"]
        if subj and tgt and subj in prompt:
            facts.append({"prompt": prompt, "subject": subj, "target": tgt})
        if len(facts) >= args.n_edits:
            break
    fact_pairs = [(f["prompt"], f["target"]) for f in facts]

    base_ppl = round(eval_ppl(model, wt2_val_chunks), 3)
    base_lps = collect_base_logprobs(model, wt2_val_chunks)
    base_arc = eval_arc(model, tok, arc_test)
    print(f"Base Inkling-2-Mini-core-4bit | WT2={base_ppl} | ARC={base_arc*100:.1f}%", flush=True)

    arms = [
        ("early_non_looped", [2, 3, 4, 5]),
        ("mid_looped_3x", [8, 9, 10, 11]),
        ("late_non_looped", [18, 19, 20, 21]),
    ]

    results = {"base": {"wt2_ppl": base_ppl, "arc": base_arc}, "n_edits": args.n_edits, "arms": {}}
    for arm_name, layers in arms:
        print(f"\n=== Arm: {arm_name} (layers={layers}) ===", flush=True)
        blocks, orig_mlps = install_inkling_blocks(model, layers, d_model=2304)
        covs = compute_looped_cov(model, tok, blocks, wt2_train, ROOT / f"cache/cov_inkling_{arm_name}", n_tokens=3000)
        cov_states = {l: Float64CovarianceState(covs[l], ridge_lambda=0.05) for l in layers}
        gauges = {l: SpectralGauge(covs[l]) for l in layers}

        protect_keys = {l: [] for l in layers}
        rc_hist, cos_12, cos_23, cos_13, align_means = [], [], [], [], []
        t_arm = time.perf_counter()
        for idx, f in enumerate(facts, start=1):
            w = wake_step_inkling(
                model, tok, blocks, f["prompt"], f["subject"], f["target"], cov_states, gauges,
                edit_id=idx, steps=args.wake_steps, lr=args.lr, max_norm=args.max_norm,
            )
            rc_hist.append(w["r_c_mean"])
            for l in layers:
                protect_keys[l].extend(w["pass_keys"][l])
            if w["p_cos"]:
                cos_12.append(w["p_cos"]["cos_12"])
                cos_23.append(w["p_cos"]["cos_23"])
                cos_13.append(w["p_cos"]["cos_13"])
            align_means.append(w["pass_align"])
            if idx % 25 == 0:
                print(f"  [{arm_name}] Wake {idx}/{args.n_edits} | loss {w['loss_before']:.2f}->{w['loss_after']:.2f} | {time.perf_counter()-t_arm:.1f}s", flush=True)

        rc0 = sum(rc_hist[:10]) / 10.0
        rc_end = sum(rc_hist[-20:]) / 20.0
        rc_ratio = round(rc_end / max(rc0, 1e-12), 3)

        pre_rec = eval_fact_recall(model, tok, fact_pairs)
        pre_ppl = round(eval_ppl(model, wt2_val_chunks), 3)
        pre_kl = round(eval_kl_vs_base(model, wt2_val_chunks, base_lps), 4)
        pre_arc = eval_arc(model, tok, arc_test)
        print(f"  [{arm_name:16s}] PRE-SLEEP  | recall={pre_rec*100:5.1f}% | WT2={pre_ppl:6.2f} | KL={pre_kl:6.4f} | R_C={rc_ratio}x | ARC={pre_arc*100:5.1f}%", flush=True)

        sleep_kl_inkling(model, blocks, wt2_sleep_chunks, protect_keys, steps=args.sleep_steps, lr=1e-4)
        post_rec = eval_fact_recall(model, tok, fact_pairs)
        post_ppl = round(eval_ppl(model, wt2_val_chunks), 3)
        post_kl = round(eval_kl_vs_base(model, wt2_val_chunks, base_lps), 4)
        post_arc = eval_arc(model, tok, arc_test)
        print(f"  [{arm_name:16s}] POST-SLEEP | recall={post_rec*100:5.1f}% | WT2={post_ppl:6.2f} | KL={post_kl:6.4f} | ARC={post_arc*100:5.1f}%", flush=True)

        pass_diag = {}
        if cos_12:
            align_arr = np.array(align_means)  # [B, 3]
            pass_diag = {
                "mean_cos_p1_p2": round(float(np.mean(cos_12)), 4),
                "mean_cos_p2_p3": round(float(np.mean(cos_23)), 4),
                "mean_cos_p1_p3": round(float(np.mean(cos_13)), 4),
                "mean_abs_a_dot_k_by_pass": [round(float(x), 4) for x in align_arr.mean(axis=0)],
            }
            print(f"  [{arm_name:16s}] PASS DIAG  | {pass_diag}", flush=True)

        results["arms"][arm_name] = {
            "layers": layers,
            "r_c_ratio": rc_ratio,
            "pre_sleep": {"recall": pre_rec, "wt2_ppl": pre_ppl, "kl": pre_kl, "arc": pre_arc},
            "post_sleep": {"recall": post_rec, "wt2_ppl": post_ppl, "kl": post_kl, "arc": post_arc},
            "pass_diagnostics": pass_diag,
            "elapsed_s": round(time.perf_counter() - t_arm, 1),
        }
        uninstall_inkling_blocks(model, orig_mlps)
        del blocks, covs, cov_states, gauges
        gc.collect()
        mx.clear_cache()

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2))

    results["total_elapsed_s"] = round(time.perf_counter() - t0, 1)
    args.output.write_text(json.dumps(results, indent=2))
    print("\nSaved Looped MoE Doctor Sleep results to", args.output, flush=True)


if __name__ == "__main__":
    main()
