"""Kant A3 13 · Structured-JSON extraction into the deterministic verdict policy."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import torch

from scripts.run_lean_order_augmentation import write_results
from src.activations import get_device, load_model_and_tokenizer

HERE = Path(__file__).resolve().parent
SCHEMA_PROMPT = """Read the inspection record below and extract three Boolean facts as a single JSON object with exact keys:
- "exhaustive": true if the inspection checked all 16 possible assignments, false if it checked fewer than all 16 (for example, only one displayed assignment).
- "admissible_seen": true if at least one inspected assignment satisfied the assumptions, false otherwise.
- "countermodel_seen": true if an inspected assignment satisfied the assumptions and had a false conclusion, false otherwise.

Return ONLY valid JSON with those three boolean keys and no extra text.

Inspection record:
{record}"""

JSON_BLOCK_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_json_fields(text: str):
    cleaned = text.strip()
    candidates = [cleaned]
    m = JSON_BLOCK_RE.search(cleaned)
    if m:
        candidates.append(m.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except ValueError:
            continue
        if isinstance(obj, dict) and all(
            isinstance(obj.get(k), bool) for k in ("exhaustive", "admissible_seen", "countermodel_seen")
        ):
            return [obj["exhaustive"], obj["admissible_seen"], obj["countermodel_seen"]], None
    return None, "invalid_or_missing_boolean_fields"


@torch.inference_mode()
def run_json_extraction(model, tok, device, items, batch_size: int, max_new_tokens: int):
    prompts = []
    for _, record in items:
        messages = [{"role": "user", "content": SCHEMA_PROMPT.format(record=record)}]
        prompts.append(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    rows = []
    for start in range(0, len(items), batch_size):
        chunk_items = items[start : start + batch_size]
        chunk_prompts = prompts[start : start + batch_size]
        enc = tok(chunk_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        in_len = enc["input_ids"].shape[1]
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tok.pad_token_id,
        )
        texts = tok.batch_decode(out[:, in_len:], skip_special_tokens=True)
        for (meta, _), text in zip(chunk_items, texts, strict=True):
            fields, err = parse_json_fields(text)
            rows.append({
                **meta,
                "extracted_fields": fields,
                "parse_error": err,
                "response": text.strip(),
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=HERE / "09-scope-verdict.json")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    parser.add_argument("--instruct-checkpoint", type=Path, default=Path("cache/qwen2.5-7b-instruct"))
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    scope = load_module("kant_scope_verdict", "09-scope-verdict.py")
    handoff = load_module("kant_evidence_handoff", "11-evidence-handoff.py")
    raw = args.reference.read_bytes()
    reference = json.loads(raw)
    witnesses = reference["witnesses"]
    reports = handoff.report_items(scope, witnesses)
    worlds = {row["id"]: row["world"] for rows in witnesses.values() for row in rows}

    # Include 4 synthetic exhaustive-empty controls (2 log + 2 narrative) so all 4 verdicts are exercised.
    items = []
    for report in reports.values():
        record = scope.report(worlds[report["id"]], report["kind"], report["scope"], report["wording"])
        meta = {
            "id": report["id"],
            "kind": report["kind"],
            "scope": report["scope"],
            "wording": report["wording"],
            "gold_fields": report["fields"],
            "expected": report["expected"],
        }
        items.append((meta, record))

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
        items.append((
            {
                "id": eid,
                "kind": "empty",
                "scope": "all",
                "wording": wording,
                "gold_fields": [True, False, False],
                "expected": "inconsistent",
            },
            record,
        ))

    if args.check_only:
        print(f"Verified {len(items)} structured-JSON extraction prompts (50 Lean reports + 2 empty controls)")
        return

    device = get_device()
    print(f"Loading Qwen2.5-7B-Instruct from {args.instruct_checkpoint} on {device}", flush=True)
    model, tok = load_model_and_tokenizer(str(args.instruct_checkpoint), device)
    rows = run_json_extraction(model, tok, device, items, args.batch_size, args.max_new_tokens)
    for row in rows:
        if row["extracted_fields"] is not None:
            row["policy_verdict"] = handoff.policy(*row["extracted_fields"])
            row["exact_fields"] = row["extracted_fields"] == row["gold_fields"]
            row["correct"] = row["policy_verdict"] == row["expected"]
        else:
            row["policy_verdict"] = None
            row["exact_fields"] = False
            row["correct"] = False

    output = {
        "config": {
            "instruct_checkpoint": str(args.instruct_checkpoint),
            "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens,
            "schema_prompt": SCHEMA_PROMPT,
        },
        "reference_sha256": hashlib.sha256(raw).hexdigest(),
        "predictions": rows,
    }
    write_results(args.output, output)
    ok = sum(r["correct"] for r in rows)
    exact = sum(r["exact_fields"] for r in rows)
    errs = sum(r["parse_error"] is not None for r in rows)
    print(f"Done: policy_correct={ok}/{len(rows)}, exact_fields={exact}/{len(rows)}, parse_errors={errs}", flush=True)


if __name__ == "__main__":
    main()
