"""NW-5 · Resolving the Entity-Key Paradox & Mapping Boolean MoE Expert Algebra.

Runs on Qwen3-30B-A3B-4bit (48 layers, 128 experts/layer) in two stages:

Stage 1 (Hypothesis H5a — Entity-Key Paradox):
  Compares 3 exact-50% (3,072 total experts = ~8.4 GB) carving schedules:
    - Arm A (uniform_50):     K=64 (L0-15), K=64 (L16-31), K=64 (L32-47)
    - Arm B (early_heavy_50): K=96 (L0-15), K=56 (L16-31), K=40 (L32-47)
    - Arm C (late_heavy_50):  K=40 (L0-15), K=56 (L16-31), K=96 (L32-47)  [negative control]
  Measures: CF, GA4 (32), ARC-Easy (100), Layer-12 entity-key effective rank & cosine separation
  on 80 unseen CounterFact subjects, AND B=80 continual C^{-1}-LoRA Wake recall on layers [12..16].

Stage 2 (Hypothesis H5b — 6-Domain Expert Atlas & Boolean Algebra):
  Profiles router activation mass across 6 orthogonal domains:
    Logic (A3), Schema (A3-JSON), Science (ARC-train), Code, Math, Encyclopedia (CounterFact).
  Computes the 6x6 pairwise Jaccard matrix at K=32 and K=64, the 5-way reasoning intersection
  nucleus M_nuc, and evaluates zero-shot Boolean compositions (M_nuc, M_nuc U Schema,
  M_nuc U Code U Schema, and (M_nuc U Code U Schema) \\ TopTrivia) on GA4, ARC, Code, and CF.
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
from mlx_lm.sample_utils import make_sampler
import numpy as np
from datasets import load_dataset

PWS_DIR = Path(__file__).resolve().parents[1]
REPO = PWS_DIR.parents[1]
MLX_DS_ROOT = REPO / "src/mlx-doctor-sleep"
sys.path.insert(0, str(PWS_DIR / "scripts"))
sys.path.insert(0, str(MLX_DS_ROOT))

from mlx_lm.models.qwen3_moe import Qwen3MoeSparseMoeBlock  # noqa: E402
from run_moe_expert_stripping import (  # noqa: E402
    A3_SCHEMA_PROMPT,
    collect_router_mass,
    eval_arc,
    eval_cf_recall,
    eval_ga4,
    format_chat,
    set_expert_masks,
)


def install_diff_moe_wrappers(model):
    """Wrap Qwen3MoeSparseMoeBlock with mx.stop_gradient(inds) so MLX autograd works with expert masks."""
    moe_layers = []
    for l_idx, layer in enumerate(model.layers):
        if isinstance(layer.mlp, Qwen3MoeSparseMoeBlock):
            moe_layers.append((l_idx, layer.mlp))
            layer.mlp._record_buffer = None
            layer.mlp._keep_mask = None

    def wrapped_call(self, x: mx.array) -> mx.array:
        gates = self.gate(x)
        if getattr(self, "_keep_mask", None) is not None:
            gates = mx.where(self._keep_mask, gates, mx.array(-1e9, dtype=gates.dtype))
        gates = mx.softmax(gates, axis=-1, precise=True)
        k = self.top_k
        inds = mx.stop_gradient(mx.argpartition(gates, kth=-k, axis=-1)[..., -k:])
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / mx.sum(scores, axis=-1, keepdims=True)
        if getattr(self, "_record_buffer", None) is not None:
            n_exp = gates.shape[-1]
            flat_inds = inds.reshape(-1)
            flat_s = scores.reshape(-1).astype(mx.float32)
            one_hot = (flat_inds[:, None] == mx.arange(n_exp)[None, :]).astype(mx.float32)
            self._record_buffer = self._record_buffer + (one_hot * flat_s[:, None]).sum(axis=0)
        y = self.switch_mlp(x, inds)
        y = (y * scores[..., None]).sum(axis=-2)
        return y

    Qwen3MoeSparseMoeBlock.__call__ = wrapped_call
    return moe_layers
from mlx_ds import Float64CovarianceState, SpectralGauge, install_memory_blocks, train_wake_step  # noqa: E402
from mlx_ds.eval_mlx import eval_fact_recall  # noqa: E402


CODE_CAL_PROMPTS = [
    "Write a Python function `def is_palindrome(s: str) -> bool:` that returns True if s is a palindrome ignoring case.",
    "Write a Python function `def fib(n: int) -> int:` returning the n-th Fibonacci number iteratively.",
    "Write a Python function `def flatten(nested: list) -> list:` that recursively flattens a list of lists.",
    "Write a Python function `def binary_search(arr: list[int], target: int) -> int:` returning the index or -1.",
    "Write a Python function `def gcd(a: int, b: int) -> int:` using Euclid's algorithm.",
    "Write a Python function `def merge_sorted(a: list[int], b: list[int]) -> list[int]:` merging two sorted lists.",
    "Write a Python function `def count_vowels(s: str) -> int:` counting vowels in a string.",
    "Write a Python function `def reverse_words(s: str) -> str:` reversing the order of words.",
    "Write a Python function `def unique_preserve(xs: list) -> list:` removing duplicates while keeping order.",
    "Write a Python function `def transpose(m: list[list[int]]) -> list[list[int]]:` transposing a 2D matrix.",
    "Write a Python function `def is_prime(n: int) -> bool:` checking primality in O(sqrt(n)).",
    "Write a Python function `def two_sum(nums: list[int], target: int) -> tuple[int, int]:` using a dict.",
    "Write a Python function `def rle_encode(s: str) -> list[tuple[str, int]]:` performing run-length encoding.",
    "Write a Python function `def balanced_parens(s: str) -> bool:` checking balanced (), [], {} brackets.",
    "Write a Python function `def max_subarray(nums: list[int]) -> int:` using Kadane's algorithm.",
    "Write a Python function `def invert_dict(d: dict) -> dict:` mapping values to lists of keys.",
]

MATH_CAL_PROMPTS = [
    "Solve step by step: A train travels 180 miles in 3 hours. What is its average speed in miles per hour?",
    "Solve step by step: If 3x + 7 = 28, what is the value of x?",
    "Solve step by step: A rectangle has length 14 and width 9. What are its area and perimeter?",
    "Solve step by step: A store discounts a $80 jacket by 25%. What is the sale price?",
    "Solve step by step: What is the sum of the first 10 positive integers?",
    "Solve step by step: If 5 machines make 5 widgets in 5 minutes, how long do 10 machines take to make 20 widgets?",
    "Solve step by step: Compute 17 * 24 - 13 * 12.",
    "Solve step by step: A bag has 4 red and 6 blue marbles. What is the probability of drawing a red marble?",
    "Solve step by step: Find the greatest common divisor of 84 and 126.",
    "Solve step by step: If a^2 + b^2 = 25 and a = 3 (b > 0), what is b?",
    "Solve step by step: Convert 3/8 to a decimal and a percentage.",
    "Solve step by step: A tank fills at 12 liters/min and drains at 4 liters/min. How long to fill 160 liters?",
    "Solve step by step: What is the interior angle sum of a regular hexagon?",
    "Solve step by step: If f(x) = 2x^2 - 3x + 1, find f(4).",
    "Solve step by step: Divide 144 in the ratio 5:7. What are the two parts?",
    "Solve step by step: A sequence starts 2, 6, 18, 54. What is the 6th term?",
]

# Held-out code eval (12 clean deterministic Python one-line return checks)
CODE_EVAL = [
    ("Return ONLY the Python expression (no explanation) that evaluates to the sum of squares of `xs`:", "sum(", lambda s: "sum(" in s and ("**2" in s or "* x" in s or "*x" in s)),
    ("Complete this Python function in 1-2 lines: `def is_even(n):`", "return", lambda s: "% 2 == 0" in s or "& 1 == 0" in s),
    ("Complete this Python function in 1-2 lines: `def reverse_str(s):`", "return", lambda s: "[::-1]" in s or "reversed(" in s),
    ("Complete this Python function in 1-2 lines: `def factorial(n):`", "return", lambda s: "factorial" in s or "range(" in s or "factorial(n - 1)" in s or "factorial(n-1)" in s),
    ("Complete this Python function in 1-2 lines: `def max_of_two(a, b):`", "return", lambda s: "a if a > b" in s or "a if a >= b" in s or "max(a, b)" in s),
    ("Complete this Python function in 1-2 lines: `def count_char(s, ch):`", "return", lambda s: ".count(" in s or "sum(" in s),
    ("Complete this Python function in 1-2 lines: `def clamp(x, lo, hi):`", "return", lambda s: "min(" in s and "max(" in s),
    ("Complete this Python function in 1-2 lines: `def last_elem(xs):`", "return", lambda s: "xs[-1]" in s),
]


def eval_code_mini(model, tok) -> float:
    sampler = make_sampler(temp=0.0)
    ok = 0
    for prompt, _, check_fn in CODE_EVAL:
        chat = format_chat(tok, prompt)
        txt = mlx_lm.generate(model, tok, prompt=chat, max_tokens=64, sampler=sampler, verbose=False)
        ok += int(bool(check_fn(txt)))
    return round(ok / len(CODE_EVAL), 4)


def make_schedule_masks(scores: dict[int, list[float]], k_early: int, k_mid: int, k_late: int, n_exp: int = 128) -> dict[int, mx.array]:
    masks = {}
    for l_idx, sc in sorted(scores.items()):
        k = k_early if l_idx < 16 else (k_mid if l_idx < 32 else k_late)
        top = set(sorted(range(len(sc)), key=lambda i: sc[i], reverse=True)[:k])
        masks[l_idx] = mx.array([i in top for i in range(n_exp)], dtype=mx.bool_)
    return masks


def measure_entity_key_geometry(model, tok, prompts: list[str], probe_layer: int = 12) -> dict:
    """Measure effective rank (exp entropy of singular values) and mean pairwise cosine at layer 12."""
    layer = model.model.layers[probe_layer]
    orig_mlp = layer.mlp
    captured = []

    class Tap:
        def __call__(self, x):
            captured.append(x)
            return orig_mlp(x)

    layer.mlp = Tap()
    vecs = []
    try:
        for pr in prompts:
            captured.clear()
            ids = tok.encode(pr)
            _ = model(mx.array([ids]))
            mx.eval(captured[0])
            arr = np.array(captured[0].astype(mx.float32))[0, -1, :]
            vecs.append(arr)
    finally:
        layer.mlp = orig_mlp

    mat = np.stack(vecs, axis=0).astype(np.float64)
    # Effective rank of centered key matrix
    centered = mat - mat.mean(axis=0, keepdims=True)
    svals = np.linalg.svd(centered, compute_uv=False)
    p = (svals ** 2) / (np.sum(svals ** 2) + 1e-12)
    eff_rank = float(np.exp(-np.sum(p * np.log(p + 1e-12))))
    # Mean off-diagonal pairwise cosine (lower = sharper entity separation!)
    normed = centered / (np.linalg.norm(centered, axis=1, keepdims=True) + 1e-12)
    gram = normed @ normed.T
    n = gram.shape[0]
    off_diag = (np.sum(gram) - n) / max(n * (n - 1), 1)
    abs_off = (np.sum(np.abs(gram)) - n) / max(n * (n - 1), 1)
    return {
        "effective_rank": round(eff_rank, 2),
        "mean_pairwise_cos": round(float(off_diag), 4),
        "mean_abs_pairwise_cos": round(float(abs_off), 4),
    }


def eval_continual_wake_under_mask(model, tok, facts: list[dict], covs: dict[int, np.ndarray], layers=(12, 13, 14, 15, 16)) -> float:
    """Temporarily attach ParallelMemoryBlock on layers [12..16], run B=len(facts) Wake edits, return recall, then restore."""
    orig_mlps = {l: model.model.layers[l].mlp for l in layers}
    blocks, router = install_memory_blocks(model, layers=list(layers), d_model=2048, tier_threshold=0.85)
    cov_states = {l: Float64CovarianceState(covs[l], ridge_lambda=0.05) for l in layers}
    gauges = {l: SpectralGauge(covs[l]) for l in layers}
    try:
        for idx, f in enumerate(facts, start=1):
            train_wake_step(
                model, tok, blocks, f["prompt"], f["subject"], f["target"], cov_states, gauges,
                edit_id=idx, steps=6, lr=1.5e-3, max_norm=0.15,
            )
        rec = eval_fact_recall(model, tok, [(f["prompt"], f["target"]) for f in facts], router)
    finally:
        for l, orig in orig_mlps.items():
            model.model.layers[l].mlp = orig
    return round(float(rec), 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mlx-community/Qwen3-30B-A3B-4bit")
    parser.add_argument("--n-wake", type=int, default=80)
    parser.add_argument("--output", type=Path, default=PWS_DIR / "results/nw5_asymmetric_core_and_algebra.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"=== NW-5: Loading {args.model} ===", flush=True)
    model, tok = mlx_lm.load(args.model)
    moe_wrappers = install_diff_moe_wrappers(model)
    n_layers = len(moe_wrappers)
    print(f"Installed MoE wrappers on {n_layers} layers.", flush=True)

    moe_data = json.loads((PWS_DIR / "cache/moe_eval_data.json").read_text())
    cf_eval = []
    for item in moe_data["cf"]:
        if eval_cf_recall(model, tok, [item])[0]:
            cf_eval.append(item)
            if len(cf_eval) >= 60:
                break
    ga4_eval = moe_data["ga4"][::2][:32]
    arc_test = moe_data["arc_test"][:100]
    a3_texts = [r["record"] for r in moe_data["a3"]]
    arc_cal_texts = [f"Question: {ex['question']}\nAnswer:" for ex in moe_data["arc_train"][:60]]

    # Load CounterFact stream for Wake + entity-key geometry + Encyclopedia calibration
    ds_cf = load_dataset("azhx/counterfact", split="train")
    cf_facts = []
    for row in ds_cf:
        rr = row["requested_rewrite"]
        subj, prompt, tgt = rr["subject"], rr["prompt"].format(rr["subject"]), rr["target_new"]["str"]
        if subj and tgt and subj in prompt:
            cf_facts.append({"prompt": prompt, "subject": subj, "target": tgt})
        if len(cf_facts) >= max(args.n_wake, 80) + 60:
            break
    wake_facts = cf_facts[: args.n_wake]
    cf_cal_texts = [f["prompt"] for f in cf_facts[args.n_wake : args.n_wake + 60]]

    # Load cached unpruned covariance for Wake tests
    cov_dir = MLX_DS_ROOT / "cache/cov_qwen3_unpruned_wt2_chat"
    covs = {l: np.load(cov_dir / f"cov_layer_{l}.npy") for l in (12, 13, 14, 15, 16)}

    # =========================================================================
    # Collect 6-Domain Router Activation Mass (reused by both Stage 1 & Stage 2)
    # =========================================================================
    print("\n=== Profiling 6-Domain Router Activation Mass ===", flush=True)
    set_expert_masks(moe_wrappers, None)
    schema_texts = [format_chat(tok, A3_SCHEMA_PROMPT.format(record=t)) for t in a3_texts[:26]]
    domain_prompts = {
        "logic_a3": a3_texts,
        "schema_json": schema_texts,
        "science_arc": arc_cal_texts,
        "code": [format_chat(tok, p) for p in CODE_CAL_PROMPTS],
        "math": [format_chat(tok, p) for p in MATH_CAL_PROMPTS],
        "trivia_cf": cf_cal_texts,
    }
    domain_mass = {}
    for dname, texts in domain_prompts.items():
        domain_mass[dname] = collect_router_mass(model, tok, moe_wrappers, texts)
        print(f"  Profiled domain `{dname}` ({len(texts)} prompts)", flush=True)

    # Combined multiskill score for Stage 1 (matching Campaign 4b: 50% A3 + 50% ARC)
    multiskill = {}
    for l_idx in sorted(domain_mass["logic_a3"]):
        a = domain_mass["logic_a3"][l_idx]
        r = domain_mass["science_arc"][l_idx]
        sa, sr = sum(a) + 1e-8, sum(r) + 1e-8
        multiskill[l_idx] = [0.5 * (x / sa) + 0.5 * (y / sr) for x, y in zip(a, r, strict=True)]

    # =========================================================================
    # STAGE 1: Entity-Key Paradox (Exact-50% Uniform vs Early-Heavy vs Late-Heavy)
    # =========================================================================
    print("\n=== Stage 1: Entity-Key Paradox (Exact 50% = 3,072 Experts) ===", flush=True)
    stage1_schedules = [
        ("unpruned_100pct", None),
        ("uniform_50pct", (64, 64, 64)),
        ("early_heavy_50pct", (96, 56, 40)),
        ("late_heavy_50pct_ctrl", (40, 56, 96)),
    ]
    stage1_res = {}
    entity_prompts = [f["prompt"] for f in wake_facts[:80]]

    for name, sched in stage1_schedules:
        if sched is None:
            set_expert_masks(moe_wrappers, None)
        else:
            set_expert_masks(moe_wrappers, make_schedule_masks(multiskill, *sched))
        cf_acc = sum(eval_cf_recall(model, tok, cf_eval)) / max(len(cf_eval), 1)
        ga4_m = eval_ga4(model, tok, ga4_eval)
        arc_acc = eval_arc(model, tok, arc_test)
        geom = measure_entity_key_geometry(model, tok, entity_prompts, probe_layer=12)
        wake_rec = eval_continual_wake_under_mask(model, tok, wake_facts, covs)
        stage1_res[name] = {
            "schedule_early_mid_late": list(sched) if sched else [128, 128, 128],
            "cf_trivia": round(cf_acc, 4),
            "ga4_policy": ga4_m["ga4_policy"],
            "arc_easy": round(arc_acc, 4),
            "key_geometry_L12": geom,
            "wake_B80_recall": wake_rec,
        }
        print(
            f"  [{name:22s}] CF={cf_acc*100:5.1f}% | GA4={ga4_m['ga4_policy']*100:5.1f}% | ARC={arc_acc*100:5.1f}% | "
            f"L12 eff_rank={geom['effective_rank']:5.1f} | Wake(B={args.n_wake})={wake_rec*100:5.1f}%",
            flush=True,
        )

    # =========================================================================
    # STAGE 2: 6-Domain Expert Atlas & Boolean Core Algebra
    # =========================================================================
    print("\n=== Stage 2: 6-Domain Expert Atlas & Boolean Algebra ===", flush=True)
    domains = list(domain_prompts.keys())
    reasoning_domains = ["logic_a3", "schema_json", "science_arc", "code", "math"]

    def top_k_sets(k: int) -> dict[str, dict[int, set[int]]]:
        out = {}
        for d in domains:
            out[d] = {
                l: set(sorted(range(len(sc)), key=lambda i: sc[i], reverse=True)[:k])
                for l, sc in domain_mass[d].items()
            }
        return out

    atlas = {}
    for k in (32, 64):
        tk = top_k_sets(k)
        jacc_mat = {}
        for d1 in domains:
            jacc_mat[d1] = {}
            for d2 in domains:
                vals = [len(tk[d1][l] & tk[d2][l]) / max(len(tk[d1][l] | tk[d2][l]), 1) for l in range(n_layers)]
                jacc_mat[d1][d2] = round(float(np.mean(vals)), 4)
        # 5-way reasoning intersection size per layer
        nuc_sizes = [len(set.intersection(*(tk[d][l] for d in reasoning_domains))) for l in range(n_layers)]
        atlas[f"K{k}"] = {
            "pairwise_jaccard": jacc_mat,
            "reasoning_5way_nucleus_mean_k": round(float(np.mean(nuc_sizes)), 2),
            "reasoning_5way_nucleus_min_k": int(min(nuc_sizes)),
            "reasoning_5way_nucleus_max_k": int(max(nuc_sizes)),
        }
        print(
            f"  [Atlas K={k}] 5-way reasoning nucleus = {atlas[f'K{k}']['reasoning_5way_nucleus_mean_k']:.1f}/128 experts/layer "
            f"| Jacc(logic,code)={jacc_mat['logic_a3']['code']:.3f} | Jacc(logic,trivia)={jacc_mat['logic_a3']['trivia_cf']:.3f}",
            flush=True,
        )

    # Boolean Composition Eval using K=32 building blocks
    tk32 = top_k_sets(32)
    tk48 = top_k_sets(48)
    m_nuc = {l: set.intersection(*(tk48[d][l] for d in reasoning_domains)) for l in range(n_layers)}
    # Trivia-exclusive experts: in top-32 trivia but NOT in reasoning nucleus
    trivia_excl = {l: tk32["trivia_cf"][l] - m_nuc[l] for l in range(n_layers)}

    bool_specs = [
        ("unpruned_base", None),
        ("M_nuc_only", m_nuc),
        ("M_nuc_U_Schema", {l: m_nuc[l] | tk32["schema_json"][l] for l in range(n_layers)}),
        ("M_nuc_U_Code_U_Schema", {l: m_nuc[l] | tk32["code"][l] | tk32["schema_json"][l] for l in range(n_layers)}),
        ("M_nuc_U_Code_U_Schema_minus_Trivia", {l: (m_nuc[l] | tk32["code"][l] | tk32["schema_json"][l]) - trivia_excl[l] for l in range(n_layers)}),
    ]
    bool_res = {}
    for bname, keep_sets in bool_specs:
        if keep_sets is None:
            set_expert_masks(moe_wrappers, None)
            avg_k = 128.0
        else:
            masks = {l: mx.array([i in keep_sets[l] for i in range(128)], dtype=mx.bool_) for l in range(n_layers)}
            set_expert_masks(moe_wrappers, masks)
            avg_k = round(float(np.mean([len(keep_sets[l]) for l in range(n_layers)])), 1)
        cf_acc = sum(eval_cf_recall(model, tok, cf_eval)) / max(len(cf_eval), 1)
        ga4_m = eval_ga4(model, tok, ga4_eval)
        arc_acc = eval_arc(model, tok, arc_test)
        code_acc = eval_code_mini(model, tok)
        bool_res[bname] = {
            "avg_k": avg_k,
            "cf_trivia": round(cf_acc, 4),
            "ga4_policy": ga4_m["ga4_policy"],
            "arc_easy": round(arc_acc, 4),
            "code_mini": code_acc,
        }
        print(
            f"  [Boolean {bname:35s}] avg_K={avg_k:5.1f} | CF={cf_acc*100:5.1f}% | "
            f"GA4={ga4_m['ga4_policy']*100:5.1f}% | ARC={arc_acc*100:5.1f}% | Code={code_acc*100:5.1f}%",
            flush=True,
        )

    results = {
        "protocol": "NW-5",
        "model": args.model,
        "stage1_entity_key_paradox": stage1_res,
        "stage2_expert_atlas": atlas,
        "stage2_boolean_algebra": bool_res,
        "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3), 2),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    print(f"\nSaved NW-5 results to {args.output} | elapsed={results['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
