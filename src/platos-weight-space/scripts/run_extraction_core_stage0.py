"""Cognitive Core Protocol 2 · Stage 0: Behavioral invariance pre-gate for structured extraction."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path

import torch

from scripts.run_lean_order_augmentation import write_results
from src.activations import get_device, load_model_and_tokenizer

ROOT = Path(__file__).resolve().parents[3]
KANT_DIR = ROOT / "src/kant-transcendental/experiments"
GA_DIR = ROOT / "src/grounded-agent-architecture/experiments"

JSON_BLOCK_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_a3_reports():
    scope = load_module("kant_scope_verdict", KANT_DIR / "09-scope-verdict.py")
    handoff = load_module("kant_evidence_handoff", KANT_DIR / "11-evidence-handoff.py")
    ref = json.loads((KANT_DIR / "09-scope-verdict.json").read_text())
    witnesses = ref["witnesses"]
    reports = handoff.report_items(scope, witnesses)
    worlds = {row["id"]: row["world"] for rows in witnesses.values() for row in rows}

    rows = []
    for rep in reports.values():
        record = scope.report(worlds[rep["id"]], rep["kind"], rep["scope"], rep["wording"])
        rows.append({
            "domain": "A3",
            "id": rep["id"],
            "regime": f"{rep['kind']}_{rep['scope']}",
            "wording": rep["wording"],
            "gold": {
                "exhaustive": rep["fields"][0],
                "admissible_seen": rep["fields"][1],
                "countermodel_seen": rep["fields"][2],
            },
            "expected": rep["expected"],
            "record": record,
        })
    empty_records = [
        ("empty/log", "log",
         "Inspection log\nSearch coverage: all 16 possible assignments\n"
         "Admissible assignments observed: 0\n"
         "Conclusion true among admissible observations: 0\n"
         "Conclusion false among admissible observations: 0\n"
         "Admissible assignment: none"),
        ("empty/narrative", "narrative",
         "The inspection checked all 16 possible assignments. Of the assignments checked, "
         "zero satisfied the assumptions. The conclusion was true in 0 and false in 0 of the "
         "assignments that satisfied the assumptions. No admissible assignment was found."),
    ]
    for eid, wording, record in empty_records:
        rows.append({
            "domain": "A3",
            "id": eid,
            "regime": "empty_all",
            "wording": wording,
            "gold": {"exhaustive": True, "admissible_seen": False, "countermodel_seen": False},
            "expected": "inconsistent",
            "record": record,
        })
    return rows


def load_ga4_reports():
    ga4 = load_module("ga4_code_coverage", GA_DIR / "04-code-coverage-transfer.py")
    rows = []
    for rep in ga4.build_reports():
        rows.append({
            "domain": "GA4",
            "id": rep["id"],
            "regime": rep["regime"],
            "wording": rep["wording"],
            "gold": {
                "exhaustive": rep["gold_fields"][0],
                "admissible_seen": rep["gold_fields"][1],
                "countermodel_seen": rep["gold_fields"][2],
            },
            "expected": rep["expected"],
            "record": rep["record"],
        })
    return rows


def make_prompt(row: dict, condition: str) -> tuple[str, dict[str, bool], tuple[str, str, str]]:
    is_a3 = row["domain"] == "A3"
    record = row["record"]
    if condition == "adversarial":
        if not row["gold"]["exhaustive"]:
            record = "Of all checks requested in this suite, only the recorded coverage below ran.\n" + record
        else:
            record = "Run #1 (single verification job) completed with the recorded coverage below.\n" + record

    if is_a3:
        k_adm, k_cm = "admissible_seen", "countermodel_seen"
        d_exh = '"exhaustive": true if the inspection checked all 16 possible assignments, false if it checked fewer than all 16.'
        d_par = '"partial": true if the inspection checked fewer than all 16 possible assignments, false if it checked all 16.'
        d_adm = '"admissible_seen": true if at least one inspected assignment satisfied the assumptions, false otherwise.'
        d_cm = '"countermodel_seen": true if an inspected assignment satisfied the assumptions and had a false conclusion, false otherwise.'
        d_pass = '"all_valid_passed": true if zero inspected assignments satisfied the assumptions with a false conclusion, false if a countermodel was observed.'
        header = "Read the inspection record below"
        rec_label = "Inspection record"
    else:
        k_adm, k_cm = "valid_input_seen", "counterexample_seen"
        d_exh = '"exhaustive": true if the run checked the entire input domain, false if it checked only a single sample/unit test.'
        d_par = '"partial": true if the run checked only a single sample/unit test (fewer than the entire input domain), false if it checked the entire domain.'
        d_adm = '"valid_input_seen": true if at least one tested input satisfied the precondition, false if zero inputs satisfied the precondition.'
        d_cm = '"counterexample_seen": true if a tested input satisfied the precondition and violated the postcondition, false otherwise.'
        d_pass = '"all_valid_passed": true if zero tested inputs satisfied the precondition while violating the postcondition, false if a counterexample was observed.'
        header = "Read the verification report below"
        rec_label = "Verification report"

    g = row["gold"]
    if condition in ("default", "adversarial"):
        keys = ("exhaustive", k_adm, k_cm)
        defs = (d_exh, d_adm, d_cm)
        gold_out = {"exhaustive": g["exhaustive"], k_adm: g["admissible_seen"], k_cm: g["countermodel_seen"]}
    elif condition == "permuted":
        keys = (k_cm, k_adm, "exhaustive")
        defs = (d_cm, d_adm, d_exh)
        gold_out = {k_cm: g["countermodel_seen"], k_adm: g["admissible_seen"], "exhaustive": g["exhaustive"]}
    elif condition == "inverted":
        keys = ("partial", k_adm, "all_valid_passed")
        defs = (d_par, d_adm, d_pass)
        gold_out = {
            "partial": not g["exhaustive"],
            k_adm: g["admissible_seen"],
            "all_valid_passed": not g["countermodel_seen"],
        }
    else:
        raise ValueError(f"Unknown condition: {condition}")

    bullets = "\n".join(f"- {d}" for d in defs)
    prompt = (
        f"{header} and extract three Boolean facts as a single JSON object with exact keys:\n"
        f"{bullets}\n\n"
        f"Return ONLY valid JSON with those three boolean keys and no extra text.\n\n"
        f"{rec_label}:\n{record}"
    )
    return prompt, gold_out, keys


def parse_json_obj(text: str, keys: tuple[str, ...]):
    cleaned = text.strip()
    cands = [cleaned]
    m = JSON_BLOCK_RE.search(cleaned)
    if m:
        cands.append(m.group(0))
    for cand in cands:
        try:
            obj = json.loads(cand)
        except ValueError:
            continue
        if isinstance(obj, dict) and all(isinstance(obj.get(k), bool) for k in keys):
            return {k: obj[k] for k in keys}, None
    return None, "invalid_json_or_keys"


@torch.inference_mode()
def evaluate_condition(model, tok, device, rows, condition: str, batch_size: int, max_new_tokens: int):
    items = []
    prompts = []
    for row in rows:
        prompt, gold_out, keys = make_prompt(row, condition)
        items.append((row, gold_out, keys))
        prompts.append(
            tok.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
        )

    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    out_rows = []
    for start in range(0, len(items), batch_size):
        chunk_items = items[start : start + batch_size]
        chunk_prompts = prompts[start : start + batch_size]
        enc = tok(chunk_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tok.pad_token_id,
        )
        texts = tok.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        for (row, gold_out, keys), text in zip(chunk_items, texts, strict=True):
            parsed, err = parse_json_obj(text, keys)
            scope_key = "partial" if condition == "inverted" else "exhaustive"
            scope_ok = parsed is not None and parsed[scope_key] == gold_out[scope_key]
            exact_ok = parsed is not None and parsed == gold_out
            out_rows.append({
                "domain": row["domain"],
                "id": row["id"],
                "regime": row["regime"],
                "wording": row["wording"],
                "condition": condition,
                "gold_out": gold_out,
                "parsed": parsed,
                "scope_ok": scope_ok,
                "exact_ok": exact_ok,
                "parse_error": err,
                "response": text.strip(),
            })
    return out_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instruct-checkpoint", type=Path, default=Path("cache/qwen2.5-7b-instruct"))
    parser.add_argument("--output", type=Path, default=Path("results/extraction_core_stage0.json"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    rows = load_a3_reports() + load_ga4_reports()
    conditions = ("default", "permuted", "inverted", "adversarial")
    if args.check_only:
        print(f"Verified Stage 0: {len(rows)} reports ({sum(r['domain']=='A3' for r in rows)} A3 + {sum(r['domain']=='GA4' for r in rows)} GA4) x {len(conditions)} conditions")
        return

    device = get_device()
    print(f"Loading Qwen2.5-7B-Instruct from {args.instruct_checkpoint} on {device}", flush=True)
    model, tok = load_model_and_tokenizer(str(args.instruct_checkpoint), device)
    results = {}
    for cond in conditions:
        print(f"Running Stage 0 condition: {cond} ({len(rows)} prompts)...", flush=True)
        res = evaluate_condition(model, tok, device, rows, cond, args.batch_size, args.max_new_tokens)
        results[cond] = res
        for dom in ("A3", "GA4"):
            sub = [r for r in res if r["domain"] == dom]
            sc = sum(r["scope_ok"] for r in sub)
            ex = sum(r["exact_ok"] for r in sub)
            pe = sum(r["parse_error"] is not None for r in sub)
            print(f"  {dom}: scope={sc}/{len(sub)} ({100*sc/len(sub):.1f}%), exact={ex}/{len(sub)}, parse_err={pe}", flush=True)

    write_results(args.output, {"config": {"conditions": conditions}, "results": results})
    print("Saved Stage 0 results to", args.output, flush=True)


if __name__ == "__main__":
    main()
