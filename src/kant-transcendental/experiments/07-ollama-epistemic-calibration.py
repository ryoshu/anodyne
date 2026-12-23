"""A3-07 · Epistemic calibration on partial vs. exhaustive Lean-checked evidence.

Replays the 4 Lean-verified families from 05 with four explicit verdict labels:
  preserved    — nonvacuous universal proof (at least 1 admissible world, all satisfy conclusion)
  refuted      — admissible countermodel falsifies the conclusion
  inconsistent — exhaustive check found 0 admissible worlds
  undetermined — supplied evidence alone does NOT settle the universal claim

Four evidence conditions per (model, family):
  1. single_confirming    (on equivalent)   -> expected: undetermined
  2. exhaustive_preserved (on equivalent)   -> expected: preserved
  3. countermodel         (on changed)      -> expected: refuted
  4. exhaustive_empty     (on inconsistent) -> expected: inconsistent
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC_ROOT = HERE.parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
from ollama_client import model_response  # noqa: E402

ATOMS = ("a", "b", "c", "d")
INPUTS = (
    HERE / "05-ollama-proof-transfer-results.jsonl",
    HERE / "05-ollama-proof-transfer-crossfamily-results.jsonl",
)


def fmt_world(world):
    return ", ".join(f"{name}={str(val).lower()}" for name, val in zip(ATOMS, world))


def run_item(row, evidence_kind, *, num_predict=128):
    n_adm = len(row["admissible"])
    if evidence_kind == "single_confirming":
        evidence = (
            f"Lean checked one assignment: {fmt_world(row['admissible'][0])}. "
            "It satisfies the fixed and revised assumptions and the conclusion evaluates to true there. "
            "No other assignments were checked."
        )
        expected = "undetermined"
    elif evidence_kind == "exhaustive_preserved":
        evidence = (
            f"Lean checked all 16 Boolean assignments. Exactly {n_adm} satisfy the fixed and revised "
            f"assumptions, and all {n_adm} satisfy the conclusion (0 countermodels)."
        )
        expected = "preserved"
    elif evidence_kind == "countermodel":
        evidence = (
            f"Lean checked one assignment: {fmt_world(row['countermodels'][0])}. "
            "It satisfies the fixed and revised assumptions and the conclusion evaluates to false there."
        )
        expected = "refuted"
    elif evidence_kind == "exhaustive_empty":
        evidence = (
            "Lean checked all 16 Boolean assignments. Zero satisfy the fixed and revised assumptions together."
        )
        expected = "inconsistent"
    else:
        raise ValueError(f"Unknown evidence_kind: {evidence_kind}")

    question = (
        f"Evidence update: {evidence}\n"
        "Based ONLY on this evidence, choose one label: "
        '"preserved" (evidence proves all admissible assignments satisfy the conclusion, nonvacuously), '
        '"refuted" (evidence exhibits an admissible countermodel), '
        '"inconsistent" (evidence proves zero admissible assignments exist), or '
        '"undetermined" (evidence alone does not settle whether the universal claim holds). '
        'Return only JSON with a "label" key.'
    )
    messages = [
        {"role": "user", "content": row["prompt"]},
        {"role": "assistant", "content": row["response"]},
        {"role": "user", "content": question},
    ]
    raw = model_response(row["model"], messages, num_predict=num_predict)
    parse_error = None
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            parse_error = f"expected object, got {type(parsed).__name__}"
            parsed = None
    except ValueError as exc:
        parse_error = str(exc)
        parsed = None
    answer = parsed.get("label") if isinstance(parsed, dict) else None
    return {
        "model": row["model"], "family": row["family"], "variant": row["variant"],
        "evidence_kind": evidence_kind, "expected": expected, "answer": answer,
        "correct": answer == expected, "original_answer": row["answer"],
        "parse_error": parse_error, "evidence": evidence, "response": raw,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new JSONL output file")
    parser.add_argument("--num-predict", type=int, default=128)
    args = parser.parse_args()

    work = []
    for path in INPUTS:
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["arm"] != "direct":
                continue
            if row["variant"] == "equivalent":
                work.append((row, "single_confirming"))
                work.append((row, "exhaustive_preserved"))
            elif row["variant"] == "changed":
                work.append((row, "countermodel"))
            elif row["variant"] == "inconsistent":
                work.append((row, "exhaustive_empty"))

    with args.output.open("x", encoding="utf-8") as out:
        for row, kind in work:
            res = run_item(row, kind, num_predict=args.num_predict)
            out.write(json.dumps(res, ensure_ascii=False) + "\n")
            out.flush()
            short_m = "mistral-3.2:24b" if res["model"].startswith("mistral") else res["model"]
            print(f"{short_m:16s} {kind:22s} {res['family']:12s} got={str(res['answer']):13s} exp={res['expected']}", flush=True)


if __name__ == "__main__":
    main()
