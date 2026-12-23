"""Compare a blind retry with feedback containing a Lean-checked assignment."""

import argparse
import json
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
SRC_ROOT = HERE.parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
from ollama_client import model_response  # noqa: E402
ATOMS = ("a", "b", "c", "d")
INPUT = HERE / "05-ollama-proof-transfer-results.jsonl"


def run_case(row, condition, *, num_predict=128):
    question = 'Recheck the revised assumptions and conclusion. Return only JSON with a "label" key.'
    if condition == "checked" and not row["admissible"]:
        question += " Lean checked all 16 assignments. Zero satisfy the fixed and revised assumptions together."
    elif condition == "checked":
        if row["countermodels"]:
            world, target_truth = row["countermodels"][0], "false"
        else:
            world, target_truth = row["admissible"][0], "true"
        assignment = ", ".join(f"{name}={str(value).lower()}"
                               for name, value in zip(ATOMS, world))
        question += (
            f" Lean checked that {assignment} satisfies the fixed and revised assumptions, "
            f"and that the conclusion evaluates to {target_truth} at that assignment. "
            "This check concerns that assignment only."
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
            parse_error = f"expected JSON object, got {type(parsed).__name__}"
            parsed = None
    except ValueError as exc:
        parse_error = str(exc)
        parsed = None
    return {
        "model": row["model"], "family": row["family"], "variant": row["variant"],
        "condition": condition, "expected": row["expected"], "original_answer": row["answer"],
        "answer": parsed.get("label") if isinstance(parsed, dict) else None,
        "parse_error": parse_error, "num_predict": num_predict,
        "transcript": messages, "response": raw,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new JSONL output file")
    parser.add_argument("--num-predict", type=int, default=128,
                        help="max tokens per response")
    args = parser.parse_args()
    eligible = []
    for line in INPUT.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["arm"] == "direct" and row["variant"] in ("changed", "equivalent", "inconsistent"):
            eligible.append(row)
    if len(eligible) != 24:
        raise ValueError("The complete direct comparison is required.")
    with args.output.open("x", encoding="utf-8") as output:
        for index, row in enumerate(eligible):
            arms = ("retry", "checked") if index % 2 == 0 else ("checked", "retry")
            for condition in arms:
                result = run_case(row, condition, num_predict=args.num_predict)
                output.write(json.dumps(result, ensure_ascii=False) + "\n")
                output.flush()
                print(result["model"], condition, result["family"], result["variant"],
                      result["answer"], flush=True)


if __name__ == "__main__":
    main()
