"""NW-2 Stages 1 & 2 · Pass-Gated Doctor Sleep & Pass-Asymmetric Router Profiling on Inkling-2-Mini.

Stage 1 (Hypothesis H2b):
  Compares 4 pass-gating arms on Inkling-2-Mini-core-4bit `mid_looped_3x [8, 9, 10, 11]`
  (B=100 CounterFact Wake + 30-step Wake-orthogonal KL Sleep, lr=6e-3, max_norm=0.60):
    1. all_3_passes  ({1, 2, 3}) — baseline reproduction
    2. pass_1_only   ({1})       — pass-1-specific C_1^{-1}
    3. pass_2_only   ({2})       — pass-2-specific C_2^{-1}
    4. pass_3_only   ({3})       — pass-3-specific C_3^{-1}
  Measures: Pre/Post-Sleep Recall (100), WT2 PPL, KL vs B0, ARC-Easy (100), GA4 (16), and A3 orig_think (16).

Stage 2 (Hypothesis H2c):
  Profiles cross-pass MoE expert routing distributions p_{l,t}(e) across passes t in {1, 2, 3}
  on A3+schema, ARC-train, and CounterFact prompts, computing cross-pass JSD and top-32 Jaccard overlap
  to test whether experts specialize by loop pass (Stop Rule 2c: Jaccard < 0.70).
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import resource
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx_lm
from mlx_lm.sample_utils import make_sampler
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


def _load_exp14_module():
    p = REPO / "src/kant-transcendental/experiments/14-rl-thinking-a3-verdicts.py"
    spec = importlib.util.spec_from_file_location("exp14_a3", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class PassGatedMemoryBlock(nn.Module):
    """Parallel residual-stream memory block gated by loop pass index t in {1..num_passes}."""

    def __init__(self, base_mlp: nn.Module, layer_idx: int, d_model: int, active_passes: set[int], num_passes: int = 3):
        super().__init__()
        self.base_mlp = base_mlp
        self.layer_idx = int(layer_idx)
        self.d_model = int(d_model)
        self.active_passes = set(active_passes)
        self.num_passes = int(num_passes)
        self.active_delta = mx.zeros((d_model, d_model), dtype=mx.float16)
        self.lora_a: mx.array | None = None
        self.lora_b: mx.array | None = None
        self.active_enabled: bool = True
        self.capture_passes: bool = False
        self.captured_inputs: list[mx.array] = []
        self._call_idx: int = 0

    def reset_pass_counter(self):
        self._call_idx = 0

    def __call__(self, x: mx.array) -> mx.array:
        self._call_idx += 1
        cur_pass = ((self._call_idx - 1) % self.num_passes) + 1
        if self.capture_passes:
            self.captured_inputs.append(x)
        out = self.base_mlp(x)
        if cur_pass in self.active_passes:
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


def install_pass_blocks(model, layers: list[int], active_passes: set[int], d_model: int = 2304):
    model.freeze()
    lm = model.model.language_model
    orig_mlps, blocks = {}, {}
    for l in layers:
        orig_mlps[l] = lm.layers[l].mlp
        blk = PassGatedMemoryBlock(lm.layers[l].mlp, l, d_model, active_passes=active_passes, num_passes=3)
        blk.freeze()
        lm.layers[l].mlp = blk
        blocks[l] = blk
    return blocks, orig_mlps


def uninstall_pass_blocks(model, orig_mlps: dict):
    lm = model.model.language_model
    for l, mlp in orig_mlps.items():
        lm.layers[l].mlp = mlp


def compute_pass_specific_covs(model, tok, blocks: dict[int, PassGatedMemoryBlock], texts: list[str], cache_dir: Path, n_tokens: int = 3000):
    cache_dir.mkdir(parents=True, exist_ok=True)
    layers = sorted(blocks)
    covs: dict[tuple[int, int], np.ndarray] = {}
    need = False
    for l in layers:
        for p in (1, 2, 3):
            fp = cache_dir / f"cov_L{l}_p{p}.npy"
            if fp.exists():
                covs[(l, p)] = np.load(fp)
            else:
                need = True
    if not need:
        return covs

    d = blocks[layers[0]].d_model
    acc = {(l, p): np.zeros((d, d), dtype=np.float64) for l in layers for p in (1, 2, 3)}
    cnt = {(l, p): 0 for l in layers for p in (1, 2, 3)}
    for l in layers:
        blocks[l].capture_passes = True
        blocks[l].captured_inputs = []
        blocks[l].reset_pass_counter()

    seen = 0
    try:
        for text in texts:
            if seen >= n_tokens:
                break
            ids = tok.encode(text)
            if len(ids) < 8:
                continue
            ids = ids[:256]
            for l in layers:
                blocks[l].captured_inputs = []
                blocks[l].reset_pass_counter()
            _ = model(mx.array([ids]))
            for l in layers:
                mx.eval(*blocks[l].captured_inputs)
                for p_idx, x_p in enumerate(blocks[l].captured_inputs[:3], start=1):
                    x = np.array(x_p.astype(mx.float32))[0].astype(np.float64)
                    acc[(l, p_idx)] += x.T @ x
                    cnt[(l, p_idx)] += x.shape[0]
                blocks[l].captured_inputs = []
            seen += len(ids)
    finally:
        for l in layers:
            blocks[l].capture_passes = False
            blocks[l].captured_inputs = []
            blocks[l].reset_pass_counter()

    for l in layers:
        for p in (1, 2, 3):
            c = acc[(l, p)] / max(cnt[(l, p)], 1)
            covs[(l, p)] = c
            np.save(cache_dir / f"cov_L{l}_p{p}.npy", c)
    return covs


def wake_step_pass_gated(
    model, tok, blocks: dict[int, PassGatedMemoryBlock], prompt: str, subject: str, target_str: str,
    cov_states: dict[int, Float64CovarianceState], gauges: dict[int, SpectralGauge],
    active_passes: set[int], steps: int = 6, lr: float = 6e-3, max_norm: float = 0.60,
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
        blocks[l].reset_pass_counter()
    _ = model(x_in)

    sel_keys: dict[int, list[np.ndarray]] = {}
    mean_keys: dict[int, np.ndarray] = {}
    for l in layers:
        mx.eval(*blocks[l].captured_inputs)
        klist = []
        for p_idx, x_p in enumerate(blocks[l].captured_inputs[:3], start=1):
            if p_idx in active_passes:
                arr = np.array(x_p.astype(mx.float32))[0]
                klist.append(arr[min(subj_idx, arr.shape[0] - 1)].copy())
        sel_keys[l] = klist
        mean_keys[l] = np.mean(klist, axis=0).astype(np.float32)
        blocks[l].capture_passes = False
        blocks[l].captured_inputs = []

    r_c_vals = [gauges[l].score(mean_keys[l]) for l in layers]
    a_vecs = {}
    for l in layers:
        pk = cov_states[l].project(mean_keys[l])
        a_vecs[l] = (pk / (float(np.linalg.norm(pk)) + 1e-12)).astype(np.float32)
        blocks[l].lora_a = mx.array(a_vecs[l][None, :])
        blocks[l].lora_b = mx.zeros((blocks[l].d_model, 1), dtype=mx.float32)
        blocks[l].freeze()
        blocks[l].unfreeze(keys=["lora_b"], recurse=False)

    def loss_fn(m):
        for l in layers:
            blocks[l].reset_pass_counter()
        logits = m(x_in)[0, orig_len - 1, :].astype(mx.float32)
        return nn.losses.cross_entropy(logits[None, :], mx.array([target_id]), reduction="mean")

    opt = optim.Adam(learning_rate=lr)
    lg = nn.value_and_grad(model, loss_fn)
    with differentiable():
        for _ in range(steps):
            val, grads = lg(model)
            opt.update(model, grads)
            mx.eval(val, model.trainable_parameters())

    for l in layers:
        b_np = np.array(blocks[l].lora_b.astype(mx.float32))
        blocks[l].add_delta(b_np @ a_vecs[l][None, :], max_norm=max_norm)
        blocks[l].lora_a = None
        blocks[l].lora_b = None
        blocks[l].freeze()
        blocks[l].reset_pass_counter()
        w = 0.01 / len(sel_keys[l])
        for kp in sel_keys[l]:
            cov_states[l].update(kp, weight=w, key_id=None)

    return {"r_c_mean": float(sum(r_c_vals) / len(r_c_vals)), "sel_keys": sel_keys}


def sleep_kl_pass_gated(model, blocks: dict[int, PassGatedMemoryBlock], chunks, protect_keys, steps: int = 30, lr: float = 1e-4):
    mx.random.seed(42)
    layers = sorted(blocks)
    n_chunks = len(chunks)

    for l in layers:
        blocks[l].active_enabled = False
    teacher_probs = []
    for s in range(steps):
        for l in layers:
            blocks[l].reset_pass_counter()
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
        for l in layers:
            blocks[l].reset_pass_counter()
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
        blocks[l].reset_pass_counter()
    return last_loss


def profile_cross_pass_routing(model, tok, prompt_groups: dict[str, list[str]], probe_layers=(6, 9, 12, 15)) -> dict:
    """Measure per-pass MoE router expert mass distributions p_{l,t}(e) on passes 1, 2, 3."""
    lm = model.model.language_model
    n_experts = 64  # Inkling-2-Mini-core-4bit has 64 kept experts/layer
    results = {}

    for gname, prompts in prompt_groups.items():
        # Hook mlp.gate (router) inputs at probe_layers by wrapping mlp.__call__
        mass = {(l, p): np.zeros(n_experts, dtype=np.float64) for l in probe_layers for p in (1, 2, 3)}
        orig_mlps = {}

        class RouterTap(nn.Module):
            def __init__(self, inner, layer_idx):
                super().__init__()
                self.inner = inner
                self.layer_idx = layer_idx
                self.call_idx = 0

            def __call__(self, x):
                self.call_idx += 1
                p_idx = ((self.call_idx - 1) % 3) + 1
                # Compute router scores directly via inner.gate
                gate_out = self.inner.gate(x)
                # optiq TopKRouter returns (inds, scores) or logits depending on implementation
                if isinstance(gate_out, tuple) and len(gate_out) >= 2:
                    inds, scores = gate_out[0], gate_out[1]
                    mx.eval(inds, scores)
                    ind_np = np.array(inds).reshape(-1)
                    sc_np = np.array(scores.astype(mx.float32)).reshape(-1)
                    np.add.at(mass[(self.layer_idx, p_idx)], ind_np, np.abs(sc_np))
                return self.inner(x)

        taps = {}
        for l in probe_layers:
            orig_mlps[l] = lm.layers[l].mlp
            t = RouterTap(lm.layers[l].mlp, l)
            lm.layers[l].mlp = t
            taps[l] = t

        try:
            for pr in prompts:
                for t in taps.values():
                    t.call_idx = 0
                ids = tok.encode(pr)[:192]
                _ = model(mx.array([ids]))
        finally:
            for l, m in orig_mlps.items():
                lm.layers[l].mlp = m

        # Compute cross-pass JSD & top-32 Jaccard
        layer_stats = {}
        jacc_13_all, jsd_13_all = [], []
        for l in probe_layers:
            p1 = mass[(l, 1)] / max(mass[(l, 1)].sum(), 1e-12)
            p2 = mass[(l, 2)] / max(mass[(l, 2)].sum(), 1e-12)
            p3 = mass[(l, 3)] / max(mass[(l, 3)].sum(), 1e-12)

            def _jsd(a, b):
                m = 0.5 * (a + b)
                eps = 1e-12
                return float(0.5 * np.sum(a * np.log((a + eps) / (m + eps))) + 0.5 * np.sum(b * np.log((b + eps) / (m + eps))))

            def _jacc32(a, b):
                sa = set(np.argsort(a)[-32:].tolist())
                sb = set(np.argsort(b)[-32:].tolist())
                return float(len(sa & sb) / max(len(sa | sb), 1))

            j12, j23, j13 = _jacc32(p1, p2), _jacc32(p2, p3), _jacc32(p1, p3)
            jsd12, jsd23, jsd13 = _jsd(p1, p2), _jsd(p2, p3), _jsd(p1, p3)
            jacc_13_all.append(j13)
            jsd_13_all.append(jsd13)
            layer_stats[f"L{l}"] = {
                "jacc32_12": round(j12, 4), "jacc32_23": round(j23, 4), "jacc32_13": round(j13, 4),
                "jsd_12": round(jsd12, 4), "jsd_23": round(jsd23, 4), "jsd_13": round(jsd13, 4),
            }
        results[gname] = {
            "mean_jacc32_13": round(float(np.mean(jacc_13_all)), 4),
            "mean_jsd_13": round(float(np.mean(jsd_13_all)), 4),
            "layers": layer_stats,
        }
        print(f"  [Router Stage 2] {gname:14s} | mean_jacc32(p1,p3)={results[gname]['mean_jacc32_13']:.4f} | mean_jsd(p1,p3)={results[gname]['mean_jsd_13']:.4f}", flush=True)

    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(REPO / "src/platos-weight-space/cache/inkling2-mini-core-4bit"))
    parser.add_argument("--n-edits", type=int, default=100)
    parser.add_argument("--sleep-steps", type=int, default=30)
    parser.add_argument("--lr", type=float, default=6e-3)
    parser.add_argument("--max-norm", type=float, default=0.60)
    parser.add_argument("--output", type=Path, default=ROOT / "results/nw2_pass_gated_sleep.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"Loading {args.model}...", flush=True)
    model, tok = mlx_lm.load(args.model)
    model.model.language_model.args.loop_config["num_passes"] = 3

    exp14 = _load_exp14_module()
    ref09 = json.loads((REPO / "src/kant-transcendental/experiments/09-scope-verdict.json").read_text())
    moe_data = json.loads((REPO / "src/platos-weight-space/cache/moe_eval_data.json").read_text())
    arc_test = moe_data["arc_test"][:100]
    ga4_sub = moe_data["ga4"][::4][:16]
    # Balanced 12-item A3 orig subset (log + narrative, partial + exhaustive + cm)
    a3_orig_24 = exp14.build_a3_subset(ref09["witnesses"], exp14.OPTIONS_ORIG, n_conf=1, n_cm=1)[::2]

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

    # Stage 2 first (on clean unmodified model): Cross-pass routing profile
    print("\n=== NW-2 Stage 2: Cross-Pass MoE Expert Routing Profile ===", flush=True)
    router_profile = profile_cross_pass_routing(
        model, tok,
        {
            "a3_schema": [exp14.GA4_SCHEMA_PROMPT.format(record=r["record"]) for r in ga4_sub],
            "arc_train": [f"Question: {q['question']}" for q in arc_test[:20]],
            "counterfact": [f["prompt"] for f in facts[:20]],
        },
    )

    # Base B0 metrics
    base_ppl = round(eval_ppl(model, wt2_val_chunks), 3)
    base_lps = collect_base_logprobs(model, wt2_val_chunks)
    base_arc = round(eval_arc(model, tok, arc_test), 4)
    print(f"\nBase Inkling-2-Mini-core-4bit | WT2={base_ppl} | ARC={base_arc*100:.1f}%", flush=True)

    layers = [8, 9, 10, 11]
    # Precompute pass-specific covariances once
    tmp_blocks, tmp_orig = install_pass_blocks(model, layers, active_passes={1, 2, 3})
    pass_covs = compute_pass_specific_covs(model, tok, tmp_blocks, wt2_train, ROOT / "cache/cov_inkling_pass_specific", n_tokens=3000)
    uninstall_pass_blocks(model, tmp_orig)
    del tmp_blocks
    gc.collect()

    arms = [
        ("all_3_passes", {1, 2, 3}),
        ("pass_1_only", {1}),
        ("pass_2_only", {2}),
        ("pass_3_only", {3}),
    ]

    sampler = make_sampler(temp=0.0)
    results = {
        "protocol": "NW-2 Stages 1 & 2",
        "model": args.model,
        "layers": layers,
        "n_edits": args.n_edits,
        "sleep_steps": args.sleep_steps,
        "lr": args.lr,
        "max_norm": args.max_norm,
        "base": {"wt2_ppl": base_ppl, "arc_easy": base_arc},
        "stage2_router_profile": router_profile,
        "stage1_arms": {},
    }

    for arm_name, active_passes in arms:
        t_a = time.perf_counter()
        print(f"\n=== Stage 1 Arm: {arm_name} (active_passes={sorted(active_passes)}) ===", flush=True)
        blocks, orig_mlps = install_pass_blocks(model, layers, active_passes=active_passes)

        # Build covariance per layer (average of active passes)
        cov_states, gauges = {}, {}
        for l in layers:
            c_mat = sum(pass_covs[(l, p)] for p in active_passes) / len(active_passes)
            cov_states[l] = Float64CovarianceState(c_mat, ridge_lambda=0.05)
            gauges[l] = SpectralGauge(c_mat)

        protect_keys = {l: [] for l in layers}
        rc_list = []
        for idx, f in enumerate(facts, start=1):
            wres = wake_step_pass_gated(
                model, tok, blocks, f["prompt"], f["subject"], f["target"],
                cov_states, gauges, active_passes=active_passes,
                steps=6, lr=args.lr, max_norm=args.max_norm,
            )
            for l in layers:
                protect_keys[l].extend(wres["sel_keys"][l])
            rc_list.append(wres["r_c_mean"])
            if idx % 25 == 0:
                print(f"  [{arm_name}] Wake {idx}/{args.n_edits} | R_C={wres['r_c_mean']:.3f}", flush=True)

        for b in blocks.values():
            b.reset_pass_counter()
        pre_rec = round(eval_fact_recall(model, tok, fact_pairs), 4)
        pre_ppl = round(eval_ppl(model, wt2_val_chunks), 3)
        pre_kl = round(eval_kl_vs_base(model, wt2_val_chunks, base_lps), 4)

        sleep_loss = sleep_kl_pass_gated(model, blocks, wt2_sleep_chunks, protect_keys, steps=args.sleep_steps, lr=1e-4)

        for b in blocks.values():
            b.reset_pass_counter()
        post_rec = round(eval_fact_recall(model, tok, fact_pairs), 4)
        post_ppl = round(eval_ppl(model, wt2_val_chunks), 3)
        post_kl = round(eval_kl_vs_base(model, wt2_val_chunks, base_lps), 4)
        post_arc = round(eval_arc(model, tok, arc_test), 4)
        ga4_res = exp14.eval_ga4_gen_think(model, tok, ga4_sub, max_tokens=512, sampler=sampler)
        a3_rows = exp14.run_a3_gen(model, tok, a3_orig_24, enable_thinking=None, max_tokens=1024, sampler=sampler)
        a3_sum = exp14.summarize_a3(a3_rows, f"{arm_name}_a3_24")

        print(
            f"  [{arm_name}] Post-Sleep | Recall={post_rec*100:.1f}% (pre {pre_rec*100:.1f}%) | "
            f"WT2={post_ppl} | KL={post_kl} | ARC={post_arc*100:.1f}% | GA4={ga4_res['policy']*100:.1f}%",
            flush=True,
        )

        results["stage1_arms"][arm_name] = {
            "active_passes": sorted(active_passes),
            "pre_sleep": {"recall": pre_rec, "wt2_ppl": pre_ppl, "kl_vs_b0": pre_kl},
            "post_sleep": {
                "recall": post_rec,
                "wt2_ppl": post_ppl,
                "kl_vs_b0": post_kl,
                "arc_easy": post_arc,
                "ga4": {k: v for k, v in ga4_res.items() if k != "rows"},
                "a3_orig_24": a3_sum,
                "sleep_last_loss": round(float(sleep_loss), 4),
                "r_c_ratio": round(float(rc_list[-1] / max(rc_list[0], 1e-8)), 3),
            },
            "elapsed_s": round(time.perf_counter() - t_a, 1),
        }

        uninstall_pass_blocks(model, orig_mlps)
        del blocks, cov_states, gauges
        gc.collect()
        mx.clear_cache()

    results["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3), 2)
    results["elapsed_s"] = round(time.perf_counter() - t0, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    print(f"\nSaved NW-2 Stages 1 & 2 results to {args.output} | elapsed={results['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
