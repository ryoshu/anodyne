"""Cognitive Core Protocol 2 · Stage 1: Cross-domain, cross-format, and polarity-flip representation sweep."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.run_extraction_core_stage0 import load_a3_reports, load_ga4_reports, make_prompt
from scripts.run_lean_order_augmentation import write_results
from src.activations import get_device, load_model_and_tokenizer


def build_decision_prefix(tok, row: dict, condition: str) -> str:
    prompt, _, keys = make_prompt(row, condition)
    chat = tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    # Teacher-force exact JSON prefix immediately before the boolean value of the scope key.
    # For default/adversarial: keys[0] == "exhaustive" -> `{"exhaustive": `
    # For inverted: keys[0] == "partial" -> `{"partial": `
    scope_key = keys[0]
    return chat + f'{{"{scope_key}": '


@torch.inference_mode()
def collect_layer_residuals(model, tok, device, rows, condition: str, batch_size: int):
    prefixes = [build_decision_prefix(tok, r, condition) for r in rows]
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    n_layers = model.config.num_hidden_layers
    per_layer = [[] for _ in range(n_layers)]
    logits_true_false = []

    true_id = tok.encode("true", add_special_tokens=False)
    false_id = tok.encode("false", add_special_tokens=False)
    assert len(true_id) == 1 and len(false_id) == 1, f"Non-single-token bools: {true_id}, {false_id}"
    tid, fid = true_id[0], false_id[0]

    for start in range(0, len(prefixes), batch_size):
        chunk = prefixes[start : start + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        out = model(**enc, output_hidden_states=True, use_cache=False)
        # hidden_states[0] is embeddings; hidden_states[l+1] is output of transformer layer l
        for l in range(n_layers):
            h = out.hidden_states[l + 1][:, -1, :].float().cpu()
            per_layer[l].append(h)
        last_logits = out.logits[:, -1, :].float()
        logits_true_false.append((last_logits[:, tid] - last_logits[:, fid]).cpu())

    H = [torch.cat(chunks, dim=0) for chunks in per_layer]  # list of [N, d]
    margins = torch.cat(logits_true_false, dim=0)  # [N]
    return H, margins, tid, fid


def unit_diff(H_pos: torch.Tensor, H_neg: torch.Tensor, u_bool: torch.Tensor | None = None) -> torch.Tensor:
    v = H_pos.mean(dim=0) - H_neg.mean(dim=0)
    if u_bool is not None:
        u = F.normalize(u_bool, dim=0)
        v = v - (v @ u) * u
    return F.normalize(v, dim=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instruct-checkpoint", type=Path, default=Path("cache/qwen2.5-7b-instruct"))
    parser.add_argument("--output", type=Path, default=Path("results/extraction_core_stage1.json"))
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    a3 = load_a3_reports()
    ga4 = load_ga4_reports()
    all_rows = a3 + ga4
    if args.check_only:
        print(f"Verified Stage 1 inputs: {len(a3)} A3 + {len(ga4)} GA4 = {len(all_rows)} reports")
        return

    device = get_device()
    print(f"Loading Qwen2.5-7B-Instruct from {args.instruct_checkpoint} on {device}", flush=True)
    model, tok = load_model_and_tokenizer(str(args.instruct_checkpoint), device)

    print("Collecting default-schema residuals...", flush=True)
    H_def, m_def, tid, fid = collect_layer_residuals(model, tok, device, all_rows, "default", args.batch_size)
    print("Collecting inverted-schema (partial) residuals...", flush=True)
    H_inv, m_inv, _, _ = collect_layer_residuals(model, tok, device, all_rows, "inverted", args.batch_size)

    # Unembedding boolean direction u_bool = W_U["true"] - W_U["false"]
    W_U = model.lm_head.weight.detach().float().cpu()
    u_bool = F.normalize(W_U[tid] - W_U[fid], dim=0)

    # Verify teacher-forced logit accuracy
    exh_mask = torch.tensor([r["gold"]["exhaustive"] for r in all_rows])
    a3_mask = torch.tensor([r["domain"] == "A3" for r in all_rows])
    ga4_mask = ~a3_mask
    log_mask = torch.tensor([r["wording"] in ("log", "ci_log") for r in all_rows])
    nar_mask = ~log_mask

    def_acc_a3 = ((m_def[a3_mask] > 0) == exh_mask[a3_mask]).float().mean().item()
    def_acc_ga4 = ((m_def[ga4_mask] > 0) == exh_mask[ga4_mask]).float().mean().item()
    inv_acc_a3 = ((m_inv[a3_mask] > 0) == (~exh_mask[a3_mask])).float().mean().item()
    inv_acc_ga4 = ((m_inv[ga4_mask] > 0) == (~exh_mask[ga4_mask])).float().mean().item()
    print(f"Teacher-forced scope acc: def(A3={def_acc_a3:.3f}, GA4={def_acc_ga4:.3f}) | inv(A3={inv_acc_a3:.3f}, GA4={inv_acc_ga4:.3f})", flush=True)

    # Random GL(d) shear invariance check on dual-space pairing at peak layer
    d = W_U.shape[1]
    g = torch.Generator().manual_seed(42)
    G = torch.eye(d) + 0.15 * torch.randn(d, d, generator=g) / (d ** 0.5)
    G_inv_T = torch.linalg.inv(G).T

    layer_stats = []
    for l in range(len(H_def)):
        hd, hi = H_def[l], H_inv[l]
        # Raw directions (exhaustive=True minus exhaustive=False)
        v_a3_raw = unit_diff(hd[a3_mask & exh_mask], hd[a3_mask & ~exh_mask])
        v_ga4_raw = unit_diff(hd[ga4_mask & exh_mask], hd[ga4_mask & ~exh_mask])
        # Orthogonalized against u_bool
        v_a3 = unit_diff(hd[a3_mask & exh_mask], hd[a3_mask & ~exh_mask], u_bool)
        v_ga4 = unit_diff(hd[ga4_mask & exh_mask], hd[ga4_mask & ~exh_mask], u_bool)
        v_log = unit_diff(hd[log_mask & exh_mask], hd[log_mask & ~exh_mask], u_bool)
        v_nar = unit_diff(hd[nar_mask & exh_mask], hd[nar_mask & ~exh_mask], u_bool)
        # Polarity-inverted: partial=True (= exhaustive=False) minus partial=False (= exhaustive=True)
        # Note: if representation tracks SEMANTIC exhaustiveness (not literal "true"), then
        #   (hi[exh] - hi[~exh]) should align POSITIVELY with (hd[exh] - hd[~exh]),
        #   equivalently (hi[partial=True] - hi[partial=False]) should align NEGATIVELY with (hd[exh=True] - hd[exh=False]).
        v_all_def = unit_diff(hd[exh_mask], hd[~exh_mask], u_bool)
        v_all_partial_true = unit_diff(hi[~exh_mask], hi[exh_mask], u_bool)

        cos_dom_raw = float((v_a3_raw @ v_ga4_raw).item())
        cos_dom_orth = float((v_a3 @ v_ga4).item())
        cos_fmt_orth = float((v_log @ v_nar).item())
        cos_pol_orth = float((v_all_def @ v_all_partial_true).item())
        cos_u_bool = float(((hd[exh_mask].mean(0) - hd[~exh_mask].mean(0)).pipe(lambda x: F.normalize(x, dim=0) @ u_bool)).item()) if hasattr(torch.Tensor, "pipe") else float((F.normalize(hd[exh_mask].mean(0) - hd[~exh_mask].mean(0), dim=0) @ u_bool).item())

        # Selectivity score: high cross-domain alignment AND strong negative polarity-flip (semantic, not literal "true")
        sem_score = cos_dom_orth * (-cos_pol_orth)
        layer_stats.append({
            "layer": l,
            "cos_domain_raw": round(cos_dom_raw, 4),
            "cos_domain_orth": round(cos_dom_orth, 4),
            "cos_format_orth": round(cos_fmt_orth, 4),
            "cos_polarity_orth": round(cos_pol_orth, 4),
            "cos_with_u_bool": round(cos_u_bool, 4),
            "semantic_score": round(sem_score, 4),
        })

    # GL(d) check at peak semantic_score layer
    best = max(layer_stats, key=lambda x: x["semantic_score"])
    l_best = best["layer"]
    v_best = unit_diff(H_def[l_best][exh_mask], H_def[l_best][~exh_mask], u_bool)
    dual_orig = float((v_best @ u_bool).item())
    dual_sheared = float(((G @ v_best) @ (G_inv_T @ u_bool)).item())
    v_a3_b = unit_diff(H_def[l_best][a3_mask & exh_mask], H_def[l_best][a3_mask & ~exh_mask], u_bool)
    v_ga4_b = unit_diff(H_def[l_best][ga4_mask & exh_mask], H_def[l_best][ga4_mask & ~exh_mask], u_bool)
    primal_cos_sheared = float(F.cosine_similarity((G @ v_a3_b).unsqueeze(0), (G @ v_ga4_b).unsqueeze(0)).item())

    top5 = sorted(layer_stats, key=lambda x: x["semantic_score"], reverse=True)[:5]
    print("\nTop 5 semantic-scope layers (u_bool projected out):")
    for row in top5:
        print(f"  L{row['layer']:02d}: dom_orth={row['cos_domain_orth']:+.3f} fmt_orth={row['cos_format_orth']:+.3f} pol_orth={row['cos_polarity_orth']:+.3f} u_bool={row['cos_with_u_bool']:+.3f} score={row['semantic_score']:+.3f}")

    out = {
        "teacher_forced_acc": {
            "def_a3": def_acc_a3, "def_ga4": def_acc_ga4,
            "inv_a3": inv_acc_a3, "inv_ga4": inv_acc_ga4,
        },
        "peak_layer": best,
        "top5_layers": top5,
        "gl_d_check": {
            "layer": l_best,
            "dual_orig": dual_orig,
            "dual_sheared": dual_sheared,
            "dual_abs_err": abs(dual_orig - dual_sheared),
            "primal_cos_orig": best["cos_domain_orth"],
            "primal_cos_sheared": primal_cos_sheared,
        },
        "layers": layer_stats,
    }
    write_results(args.output, out)
    print("Saved Stage 1 results to", args.output, flush=True)


if __name__ == "__main__":
    main()
