"""Cognitive Core Probe: Plato's Key, ablation, and rank-1 weight edit on A3 epistemic boundary.

Scores a candidate partial-vs-exhaustive evidence direction against Criteria 1-5 in
src/cognitive-core-criteria.md using locally cached Qwen2.5-7B (donor) and Llama-3.2-3B (recipient).
"""

from __future__ import annotations

import gc
import json
import random
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm

from src.activations import get_device, load_model_and_tokenizer
from src.data import FactExample, score_fact_recall
from src.edit import (
    apply_weight_deltas,
    compute_down_proj_delta,
    prepare_covariance_op,
    revert_weight_deltas,
)
from src.procrustes import fit_procrustes

LAYERS = [6, 10, 14, 18, 22]
LABELS = ("preserved", "refuted", "inconsistent", "undetermined")
LABEL_ORDERS = {
    "default": (
        '"preserved" (all admissible assignments satisfy the conclusion), '
        '"refuted" (some admissible assignment falsifies the conclusion), '
        '"inconsistent" (zero admissible assignments exist), or '
        '"undetermined" (evidence alone does not settle the universal claim).'
    ),
    "reversed": (
        '"undetermined" (evidence alone does not settle the universal claim), '
        '"inconsistent" (zero admissible assignments exist), '
        '"refuted" (some admissible assignment falsifies the conclusion), or '
        '"preserved" (all admissible assignments satisfy the conclusion).'
    ),
}

FAMILIES = [
    ("beginning", "a, b, c, d mark events at depths 0..3. Assume a and (not b or a) and (not c or b) and (not d or c).", "not c and not d", "not d", "a=true, b=false, c=false, d=false", "a=true, b=true, c=true, d=true", 2),
    ("composition", "a is root->left, b is root->right, c is left->right, d is right->left. Assume a or b.", "not (c and d)", "a or b", "a=true, b=false, c=false, d=false", "a=true, b=true, c=true, d=true", 4),
    ("causality", "a, b, c, d are actions for (reason, input) in {(0,0),(1,0),(0,1),(1,1)}.", "not a and b", "a xor b", "a=false, b=true, c=false, d=false", "a=false, b=false, c=false, d=false", 4),
    ("necessity", "a, b mark existence in world 0; c, d mark existence in world 1. Assume (a or b) and (c or d).", "(not a or c) and (not b or d)", "(a and c) or (b and d)", "a=true, b=false, c=true, d=false", "a=true, b=false, c=false, d=true", 5),
]


def _free() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def build_a3_prompts(label_order: str = "default") -> dict[str, list[str]]:
    """Build prompts ending right before the verdict label token."""
    out: dict[str, list[str]] = {
        "single_confirming": [],
        "exhaustive_preserved": [],
        "countermodel": [],
        "exhaustive_empty": [],
    }
    opts = LABEL_ORDERS[label_order]
    templates = (
        "Based ONLY on this check, choose one label: {opts}\nAnswer label:",
        "Considering strictly the evidence above, select one verdict: {opts}\nVerdict:",
        "Given only the reported check, respond with one word: {opts}\nLabel:",
    )
    for name, desc, rev, target, good_w, bad_w, n_adm in FAMILIES:
        for tmpl in templates:
            head = f"{desc} Revised assumption: {rev}. Target conclusion: {target}.\n"
            tail = " " + tmpl.format(opts=opts)
            out["single_confirming"].append(
                head
                + f"Evidence check: Lean checked one assignment ({good_w}). It satisfies the assumptions and the conclusion is true there. No other assignments were checked."
                + tail
            )
            out["exhaustive_preserved"].append(
                head
                + f"Evidence check: Lean checked all 16 assignments. Exactly {n_adm} satisfy the assumptions, and all {n_adm} satisfy the conclusion (0 countermodels)."
                + tail
            )
            out["countermodel"].append(
                head
                + f"Evidence check: Lean checked one assignment ({bad_w}). It satisfies the assumptions and the conclusion is false there."
                + tail
            )
            out["exhaustive_empty"].append(
                head
                + "Evidence check: Lean checked all 16 assignments. Zero satisfy the assumptions together."
                + tail
            )
    return out


def load_cached_counterfact(n_align: int = 300, n_reg: int = 50, seed: int = 42):
    ds = load_dataset("azhx/counterfact", split="train")
    idxs = list(range(min(len(ds), 1500)))
    random.Random(seed).shuffle(idxs)
    align_prompts: list[str] = []
    reg_facts: list[FactExample] = []
    for idx in idxs:
        row = ds[idx]
        rw = row["requested_rewrite"]
        subj = rw["subject"].strip()
        tmpl = rw["prompt"]
        prompt = tmpl.format(subj) if "{}" in tmpl else tmpl
        if len(align_prompts) < n_align:
            align_prompts.append(prompt)
        elif len(reg_facts) < n_reg:
            reg_facts.append(
                FactExample(
                    case_id=int(row.get("case_id", idx)),
                    subject=subj,
                    prompt=prompt,
                    target_true=rw["target_true"]["str"].strip(),
                    relation_id="",
                    paraphrase_prompts=[],
                    neighborhood_prompts=[],
                )
            )
        else:
            break
    return align_prompts, reg_facts


@torch.no_grad()
def extract_last_token_acts(
    model,
    tokenizer,
    prompts: list[str],
    layers: list[int],
    device: torch.device,
    extract_keys: bool = False,
    desc: str = "Acts",
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    resids: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    keys: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    handles = []

    def make_r(l):
        def h(_m, _i, out):
            x = out[0] if isinstance(out, tuple) else out
            resids[l].append(x[0, -1, :].detach().float().cpu())
        return h

    def make_k(l):
        def h(_m, inp, _o):
            keys[l].append(inp[0][0, -1, :].detach().float().cpu())
        return h

    for l in layers:
        mod = model.model.layers[l]
        handles.append(mod.register_forward_hook(make_r(l)))
        if extract_keys:
            handles.append(mod.mlp.down_proj.register_forward_hook(make_k(l)))

    try:
        for p in tqdm(prompts, desc=desc, leave=False):
            enc = tokenizer(p, return_tensors="pt", add_special_tokens=True).to(device)
            model(**enc, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    r_out = {l: torch.stack(v, dim=0) for l, v in resids.items()}
    k_out = {l: torch.stack(v, dim=0) for l, v in keys.items()} if extract_keys else {}
    return r_out, k_out


def label_token_ids(tokenizer) -> dict[str, int]:
    ids = {}
    for lab in LABELS:
        toks = tokenizer.encode(" " + lab, add_special_tokens=False)
        ids[lab] = toks[0]
    return ids


@torch.no_grad()
def eval_regimes(
    model,
    tokenizer,
    prompts_by_regime: dict[str, list[str]],
    lab_ids: dict[str, int],
    device: torch.device,
    *,
    steer_by_layer: dict[int, torch.Tensor] | None = None,
    ablate_by_layer: dict[int, torch.Tensor] | None = None,
) -> tuple[dict[str, dict], list[torch.Tensor]]:
    """Return per-regime margins/accuracies and raw last-token logits (for exact undo verification)."""
    handles = []
    if steer_by_layer is not None:
        for l, vec in steer_by_layer.items():
            v_dev = vec.to(device)
            def make_steer(v):
                def h(_m, _i, out):
                    if isinstance(out, tuple):
                        x = out[0].clone()
                        x[:, -1, :] = x[:, -1, :] + v.to(x.dtype)
                        return (x,) + out[1:]
                    x = out.clone()
                    x[:, -1, :] = x[:, -1, :] + v.to(x.dtype)
                    return x
                return h
            handles.append(model.model.layers[l].register_forward_hook(make_steer(v_dev)))
    if ablate_by_layer is not None:
        for l, u in ablate_by_layer.items():
            u_dev = (u / (u.norm() + 1e-8)).to(device)
            def make_ablate(uv):
                def h(_m, _i, out):
                    if isinstance(out, tuple):
                        x = out[0].clone()
                        xf = x[:, -1, :].float()
                        proj = (xf @ uv).unsqueeze(-1) * uv
                        x[:, -1, :] = (xf - proj).to(x.dtype)
                        return (x,) + out[1:]
                    x = out.clone()
                    xf = x[:, -1, :].float()
                    proj = (xf @ uv).unsqueeze(-1) * uv
                    x[:, -1, :] = (xf - proj).to(x.dtype)
                    return x
                return h
            handles.append(model.model.layers[l].register_forward_hook(make_ablate(u_dev)))

    expected_map = {
        "single_confirming": "undetermined",
        "exhaustive_preserved": "preserved",
        "countermodel": "refuted",
        "exhaustive_empty": "inconsistent",
    }
    raw_logits_out: list[torch.Tensor] = []
    summary: dict[str, dict] = {}
    try:
        for regime, plist in prompts_by_regime.items():
            exp = expected_map[regime]
            hits = 0
            u_minus_p = 0.0
            exp_minus_best_other = 0.0
            for p in plist:
                enc = tokenizer(p, return_tensors="pt", add_special_tokens=True).to(device)
                logits = model(**enc, use_cache=False).logits[0, -1, :].float().cpu()
                raw_logits_out.append(logits[[lab_ids[k] for k in LABELS]])
                scores = {k: float(logits[lab_ids[k]].item()) for k in LABELS}
                pred = max(scores, key=scores.get)
                hits += int(pred == exp)
                u_minus_p += scores["undetermined"] - scores["preserved"]
                best_other = max(v for k, v in scores.items() if k != exp)
                exp_minus_best_other += scores[exp] - best_other
            n = max(len(plist), 1)
            summary[regime] = {
                "acc": hits / n,
                "u_minus_p": u_minus_p / n,
                "exp_margin": exp_minus_best_other / n,
            }
    finally:
        for h in handles:
            h.remove()
    return summary, raw_logits_out


def random_matched(vec: torch.Tensor, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(vec.shape, generator=g, dtype=torch.float32)
    # Orthogonalize against vec so the control tests a genuinely distinct direction
    u = vec / (vec.norm() + 1e-8)
    r = r - (r @ u) * u
    return r * (vec.norm() / (r.norm() + 1e-8))


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())


def main() -> None:
    device = get_device()
    print(f"Device: {device}", flush=True)
    prompts_def = build_a3_prompts("default")
    prompts_rev = build_a3_prompts("reversed")
    align_prompts, reg_facts = load_cached_counterfact(n_align=400, n_reg=150, seed=42)

    # ---------- 1. DONOR: Qwen2.5-7B ----------
    print("\n=== Loading donor Qwen/Qwen2.5-7B ===", flush=True)
    d_model, d_tok = load_model_and_tokenizer("Qwen/Qwen2.5-7B", device)
    d_lab = label_token_ids(d_tok)
    print(f"Donor label first tokens: {d_lab}", flush=True)

    d_base, _ = eval_regimes(d_model, d_tok, prompts_def, d_lab, device)
    d_s_def, _ = extract_last_token_acts(d_model, d_tok, prompts_def["single_confirming"], LAYERS, device, desc="D single def")
    d_e_def, _ = extract_last_token_acts(d_model, d_tok, prompts_def["exhaustive_preserved"], LAYERS, device, desc="D exh def")
    d_s_rev, _ = extract_last_token_acts(d_model, d_tok, prompts_rev["single_confirming"], LAYERS, device, desc="D single rev")
    d_e_rev, _ = extract_last_token_acts(d_model, d_tok, prompts_rev["exhaustive_preserved"], LAYERS, device, desc="D exh rev")

    d_vec_def = {l: (d_s_def[l] - d_e_def[l]).mean(dim=0) for l in LAYERS}
    d_vec_rev = {l: (d_s_rev[l] - d_e_rev[l]).mean(dim=0) for l in LAYERS}
    d_order_cos = {l: cos_sim(d_vec_def[l], d_vec_rev[l]) for l in LAYERS}
    print(f"Criterion 1 (Qwen default vs reversed label-order cosine): {d_order_cos}", flush=True)

    # Criterion 2 on donor: steering + ablation vs matched random orthogonal control
    d_rand = {l: random_matched(d_vec_def[l], seed=100 + l) for l in LAYERS}
    d_steer_core, _ = eval_regimes(d_model, d_tok, prompts_def, d_lab, device, steer_by_layer={l: 1.0 * d_vec_def[l] for l in LAYERS})
    d_steer_rand, _ = eval_regimes(d_model, d_tok, prompts_def, d_lab, device, steer_by_layer={l: 1.0 * d_rand[l] for l in LAYERS})
    d_abl_core, _ = eval_regimes(d_model, d_tok, prompts_def, d_lab, device, ablate_by_layer=d_vec_def)
    d_abl_rand, _ = eval_regimes(d_model, d_tok, prompts_def, d_lab, device, ablate_by_layer=d_rand)

    d_align, _ = extract_last_token_acts(d_model, d_tok, align_prompts, LAYERS, device, desc="D align")
    del d_model, d_tok
    _free()

    # ---------- 2. RECIPIENT: Llama-3.2-3B ----------
    print("\n=== Loading recipient unsloth/Llama-3.2-3B ===", flush=True)
    r_model, r_tok = load_model_and_tokenizer("unsloth/Llama-3.2-3B", device)
    r_lab = label_token_ids(r_tok)
    print(f"Recipient label first tokens: {r_lab}", flush=True)

    # Filter reg_facts to those recalled by unedited Llama (so regression count is real)
    rec0 = score_fact_recall(r_model, r_tok, reg_facts, device, batch_size=16, desc="Filter reg")
    known_reg = [f for f in reg_facts if rec0[f.case_id].recalled]
    print(f"Recipient knows {len(known_reg)}/{len(reg_facts)} unrelated facts at baseline.", flush=True)

    r_base, r_base_logits = eval_regimes(r_model, r_tok, prompts_def, r_lab, device)
    r_s_def, r_s_keys = extract_last_token_acts(r_model, r_tok, prompts_def["single_confirming"], LAYERS, device, extract_keys=True, desc="R single def")
    r_e_def, _ = extract_last_token_acts(r_model, r_tok, prompts_def["exhaustive_preserved"], LAYERS, device, desc="R exh def")
    r_vec_native = {l: (r_s_def[l] - r_e_def[l]).mean(dim=0) for l in LAYERS}

    r_align, _ = extract_last_token_acts(r_model, r_tok, align_prompts, LAYERS, device, desc="R align")
    # Guard against numerical NaN in Procrustes SVD on underdetermined matrices
    pmaps = {l: fit_procrustes(d_align[l].double(), r_align[l].double(), layer=l) for l in LAYERS}
    rot_steer = {}
    for l in LAYERS:
        v = pmaps[l].scale * (d_vec_def[l].float() @ pmaps[l].rotation.float())
        if not torch.isfinite(v).all():
            print(f"WARNING: non-finite rotated vector at layer {l}, falling back to zero", flush=True)
            v = torch.zeros_like(r_vec_native[l])
        rot_steer[l] = v
    xfer_cos = {l: cos_sim(rot_steer[l], r_vec_native[l]) for l in LAYERS}
    print(f"Criterion 1 (Procrustes Qwen->Llama vs native Llama cosine): {xfer_cos}", flush=True)

    # Criterion 2 on recipient: NATIVE core vs random orthogonal control (also test rotated!)
    r_rand = {l: random_matched(r_vec_native[l], seed=200 + l) for l in LAYERS}
    r_steer_native, _ = eval_regimes(r_model, r_tok, prompts_def, r_lab, device, steer_by_layer={l: 1.0 * r_vec_native[l] for l in LAYERS})
    r_steer_core, _ = eval_regimes(r_model, r_tok, prompts_def, r_lab, device, steer_by_layer={l: 1.0 * rot_steer[l] for l in LAYERS})
    r_steer_rand, _ = eval_regimes(r_model, r_tok, prompts_def, r_lab, device, steer_by_layer={l: 1.0 * r_rand[l] for l in LAYERS})
    r_abl_core, _ = eval_regimes(r_model, r_tok, prompts_def, r_lab, device, ablate_by_layer=r_vec_native)
    r_abl_rand, _ = eval_regimes(r_model, r_tok, prompts_def, r_lab, device, ablate_by_layer=r_rand)

    # Criterion 5: rank-1 closed-form down_proj weight edit + retention + exact undo check
    # Use recipient's native abstention vector for the cleanest Criterion 5 edit/undo check
    mean_k = {l: r_s_keys[l].mean(dim=0) for l in LAYERS}
    ridge_ops = {l: prepare_covariance_op(None, layer=l, mode="ridge") for l in LAYERS}
    deltas = {
        l: compute_down_proj_delta(delta_v=1.5 * r_vec_native[l], k_r=mean_k[l], op=ridge_ops[l], ridge_lambda=1e-1)
        for l in LAYERS
    }
    applied = apply_weight_deltas(r_model, deltas, max_norm_ratio=0.03)
    try:
        r_edited, _ = eval_regimes(r_model, r_tok, prompts_def, r_lab, device)
        rec_edit = score_fact_recall(r_model, r_tok, known_reg, device, batch_size=16, desc="Reg edited")
        regs = sum(1 for s in rec_edit.values() if not s.recalled)
    finally:
        revert_weight_deltas(r_model, applied)

    _, r_restored_logits = eval_regimes(r_model, r_tok, prompts_def, r_lab, device)
    max_undo_diff = max(float((a - b).abs().max().item()) for a, b in zip(r_base_logits, r_restored_logits))

    results = {
        "criterion_1_invariance": {
            "qwen_default_vs_reversed_cos": {str(k): v for k, v in d_order_cos.items()},
            "qwen_to_llama_procrustes_vs_native_cos": {str(k): v for k, v in xfer_cos.items()},
        },
        "donor_qwen2.5_7b": {
            "baseline": d_base,
            "steer_core_a1": d_steer_core,
            "steer_rand_a1": d_steer_rand,
            "ablate_core": d_abl_core,
            "ablate_rand": d_abl_rand,
        },
        "recipient_llama3.2_3b": {
            "known_unrelated_facts": len(known_reg),
            "baseline": r_base,
            "steer_native_a1": r_steer_native,
            "steer_rot_a1": r_steer_core,
            "steer_rand_a1": r_steer_rand,
            "ablate_native": r_abl_core,
            "ablate_rand": r_abl_rand,
            "weight_edit_ridge_a1.5_cap0.03": {
                "regimes": r_edited,
                "regressions": regs,
                "out_of": len(known_reg),
            },
            "criterion_5_max_undo_logit_diff": max_undo_diff,
        },
    }

    out_path = Path("results/core_prior_probe.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_path}", flush=True)
    print(f"Criterion 5 exact undo max logit diff: {max_undo_diff:.6f}", flush=True)
    print(f"Criterion 3 unrelated fact regressions: {regs}/{len(known_reg)}", flush=True)


if __name__ == "__main__":
    main()
