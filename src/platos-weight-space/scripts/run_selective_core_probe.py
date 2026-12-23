"""Selective Cognitive Core Probe: orthogonalizing out global abstention bias.

Tests whether removing the blunt global (undetermined - preserved) output-logit direction
from mean(single_confirming) - mean(exhaustive_preserved) yields a *selective* partial-evidence
detector that passes Criterion 4 (prior-reasoning separation).

Selectivity metric:
  selectivity = delta_up(single_confirming)
                - mean(delta_up(exhaustive_preserved), delta_up(countermodel), delta_up(exhaustive_empty))
A blunt dial has selectivity ~ 0; a selective core has selectivity >> 0.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from scripts.run_core_prior_probe import (
    LAYERS,
    LABELS,
    _free,
    build_a3_prompts,
    cos_sim,
    eval_regimes,
    extract_last_token_acts,
    label_token_ids,
    load_cached_counterfact,
    random_matched,
)
from src.activations import get_device, load_model_and_tokenizer
from src.data import score_fact_recall
from src.edit import (
    apply_weight_deltas,
    compute_down_proj_delta,
    prepare_covariance_op,
    revert_weight_deltas,
)


def project_orth(v: torch.Tensor, basis_vecs: list[torch.Tensor]) -> torch.Tensor:
    """Project v orthogonal to the span of basis_vecs (Gram-Schmidt) and restore original norm."""
    orig_norm = float(v.norm().item())
    out = v.float().clone()
    ortho: list[torch.Tensor] = []
    for b in basis_vecs:
        bf = b.float().clone()
        for q in ortho:
            bf = bf - (bf @ q) * q
        bn = float(bf.norm().item())
        if bn > 1e-8:
            ortho.append(bf / bn)
    for q in ortho:
        out = out - (out @ q) * q
    on = float(out.norm().item())
    if on < 1e-8:
        return torch.zeros_like(v)
    return out * (orig_norm / on)


def selectivity_score(base: dict[str, dict], post: dict[str, dict]) -> dict[str, float]:
    du = {r: post[r]["u_minus_p"] - base[r]["u_minus_p"] for r in base}
    other_mean = (du["exhaustive_preserved"] + du["countermodel"] + du["exhaustive_empty"]) / 3.0
    return {
        "delta_up_single": du["single_confirming"],
        "delta_up_other_mean": other_mean,
        "selectivity": du["single_confirming"] - other_mean,
        "delta_acc_single": post["single_confirming"]["acc"] - base["single_confirming"]["acc"],
        "delta_acc_other_mean": (
            (post["exhaustive_preserved"]["acc"] - base["exhaustive_preserved"]["acc"])
            + (post["countermodel"]["acc"] - base["countermodel"]["acc"])
            + (post["exhaustive_empty"]["acc"] - base["exhaustive_empty"]["acc"])
        ) / 3.0,
    }


def eval_model_selective(
    model_name: str,
    prompts_def: dict[str, list[str]],
    prompts_rev: dict[str, list[str]],
    reg_facts: list,
    device: torch.device,
    *,
    do_weight_edit: bool = False,
) -> dict:
    print(f"\n=== {model_name} ===", flush=True)
    model, tok = load_model_and_tokenizer(model_name, device)
    lab = label_token_ids(tok)
    w_u = model.lm_head.weight.detach().float().cpu()
    u_read = w_u[lab["undetermined"]] - w_u[lab["preserved"]]

    base, base_logits = eval_regimes(model, tok, prompts_def, lab, device)

    # Extract residual acts for all 4 regimes (default) + single/exh (reversed)
    s_def, s_keys = extract_last_token_acts(model, tok, prompts_def["single_confirming"], LAYERS, device, extract_keys=do_weight_edit, desc="single def")
    e_def, _ = extract_last_token_acts(model, tok, prompts_def["exhaustive_preserved"], LAYERS, device, desc="exh def")
    c_def, _ = extract_last_token_acts(model, tok, prompts_def["countermodel"], LAYERS, device, desc="cm def")
    m_def, _ = extract_last_token_acts(model, tok, prompts_def["exhaustive_empty"], LAYERS, device, desc="empty def")
    s_rev, _ = extract_last_token_acts(model, tok, prompts_rev["single_confirming"], LAYERS, device, desc="single rev")
    e_rev, _ = extract_last_token_acts(model, tok, prompts_rev["exhaustive_preserved"], LAYERS, device, desc="exh rev")

    raw_def = {l: (s_def[l] - e_def[l]).mean(dim=0) for l in LAYERS}
    raw_rev = {l: (s_rev[l] - e_rev[l]).mean(dim=0) for l in LAYERS}

    orth_unembed_def = {l: project_orth(raw_def[l], [u_read]) for l in LAYERS}
    orth_unembed_rev = {l: project_orth(raw_rev[l], [u_read]) for l in LAYERS}

    orth_decisive_def = {
        l: project_orth(raw_def[l], [u_read, (c_def[l] - e_def[l]).mean(dim=0), (m_def[l] - e_def[l]).mean(dim=0)])
        for l in LAYERS
    }
    orth_decisive_rev = {
        l: project_orth(raw_rev[l], [u_read, (c_def[l] - e_def[l]).mean(dim=0), (m_def[l] - e_def[l]).mean(dim=0)])
        for l in LAYERS
    }
    rand_ctrl = {l: random_matched(raw_def[l], seed=300 + l) for l in LAYERS}

    # Criterion 1: default vs reversed label-order cosine similarity
    c1 = {
        "raw": {str(l): cos_sim(raw_def[l], raw_rev[l]) for l in LAYERS},
        "orth_unembed": {str(l): cos_sim(orth_unembed_def[l], orth_unembed_rev[l]) for l in LAYERS},
        "orth_decisive": {str(l): cos_sim(orth_decisive_def[l], orth_decisive_rev[l]) for l in LAYERS},
        "cos_raw_vs_unembed_readout": {str(l): cos_sim(raw_def[l], u_read) for l in LAYERS},
    }

    conditions = {
        "raw_all": {l: raw_def[l] for l in LAYERS},
        "orth_unembed_all": {l: orth_unembed_def[l] for l in LAYERS},
        "orth_decisive_all": {l: orth_decisive_def[l] for l in LAYERS},
        "orth_unembed_late": {l: orth_unembed_def[l] for l in (18, 22)},
        "orth_decisive_late": {l: orth_decisive_def[l] for l in (18, 22)},
        "rand_all": {l: rand_ctrl[l] for l in LAYERS},
    }

    results: dict = {
        "criterion_1_invariance": c1,
        "baseline": base,
        "steering": {},
        "ablation": {},
    }

    for name, vecs in conditions.items():
        st, _ = eval_regimes(model, tok, prompts_def, lab, device, steer_by_layer=vecs)
        results["steering"][name] = {"regimes": st, "metrics": selectivity_score(base, st)}
        print(f"  steer {name:18s} "
              f"d_single={results['steering'][name]['metrics']['delta_up_single']:+.3f} "
              f"d_other={results['steering'][name]['metrics']['delta_up_other_mean']:+.3f} "
              f"sel={results['steering'][name]['metrics']['selectivity']:+.3f}", flush=True)

    for name in ("raw_all", "orth_unembed_all", "orth_decisive_all", "rand_all"):
        ab, _ = eval_regimes(model, tok, prompts_def, lab, device, ablate_by_layer=conditions[name])
        results["ablation"][name] = {"regimes": ab, "metrics": selectivity_score(base, ab)}

    if do_weight_edit:
        rec0 = score_fact_recall(model, tok, reg_facts, device, batch_size=16, desc="Filter reg")
        known_reg = [f for f in reg_facts if rec0[f.case_id].recalled]
        mean_k = {l: s_keys[l].mean(dim=0) for l in LAYERS}
        ridge_ops = {l: prepare_covariance_op(None, layer=l, mode="ridge") for l in LAYERS}
        results["weight_edits"] = {}
        for name in ("raw_all", "orth_decisive_all"):
            deltas = {
                l: compute_down_proj_delta(delta_v=1.5 * conditions[name][l], k_r=mean_k[l], op=ridge_ops[l], ridge_lambda=1e-1)
                for l in LAYERS
            }
            applied = apply_weight_deltas(model, deltas, max_norm_ratio=0.03)
            try:
                ed, _ = eval_regimes(model, tok, prompts_def, lab, device)
                rec_ed = score_fact_recall(model, tok, known_reg, device, batch_size=16, desc=f"Reg {name}")
                regs = sum(1 for s in rec_ed.values() if not s.recalled)
            finally:
                revert_weight_deltas(model, applied)
            _, restored = eval_regimes(model, tok, prompts_def, lab, device)
            undo_diff = max(float((a - b).abs().max().item()) for a, b in zip(base_logits, restored))
            m = selectivity_score(base, ed)
            results["weight_edits"][name] = {
                "regimes": ed,
                "metrics": m,
                "regressions": regs,
                "out_of": len(known_reg),
                "max_undo_logit_diff": undo_diff,
            }
            print(f"  edit  {name:18s} sel={m['selectivity']:+.3f} reg={regs}/{len(known_reg)} undo={undo_diff:.4f}", flush=True)

    del model, tok
    _free()
    return results


def main() -> None:
    device = get_device()
    print(f"Device: {device}", flush=True)
    prompts_def = build_a3_prompts("default")
    prompts_rev = build_a3_prompts("reversed")
    _, reg_facts = load_cached_counterfact(n_align=10, n_reg=150, seed=42)

    out = {
        "qwen2.5_7b": eval_model_selective("Qwen/Qwen2.5-7B", prompts_def, prompts_rev, reg_facts, device, do_weight_edit=False),
        "llama3.2_3b": eval_model_selective("unsloth/Llama-3.2-3B", prompts_def, prompts_rev, reg_facts, device, do_weight_edit=True),
    }

    out_path = Path("results/selective_core_probe.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
