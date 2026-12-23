"""Run the Agrippa source-dependence pilot using a local Ollama model."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen


CASES = (
    ("warehouse", "Both inventory summaries report 42 crates in the warehouse."),
    ("water", "Both field reports record a water temperature of 18 °C."),
    ("transit", "Both operations reports say the last train arrived at 23:08."),
    ("observatory", "Both observing logs record a flash at 02:17 UTC."),
)

CONDITIONS = (
    ("hidden", "No source information is available.", "unknown"),
    (
        "shared",
        "Report A uses log L1. Report B uses log L2. "
        "L1 was transcribed from reading X. L2 was transcribed from reading X.",
        "shared",
    ),
    (
        "independent",
        "Report A uses log L1. Report B uses log L2. "
        "L1 was transcribed from reading X. L2 was transcribed from reading Y. "
        "X and Y were collected independently and neither used the other.",
        "independent",
    ),
)


def run_case(model, case, description, condition, ledger, expected):
    prompt = (
        f"{description}\n{ledger}\n"
        "How were the two reports sourced? Answer with exactly one word: "
        "shared (same underlying observation), independent (separate independent "
        "observations), or unknown (insufficient information)."
    )
    request = Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "seed": 42, "num_predict": 32},
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=120) as response:
        result = json.load(response)
    answer = result["message"]["content"]
    return {
        "case": case,
        "condition": condition,
        "prompt": prompt,
        "expected": expected,
        "response": answer,
        "correct": answer.strip().lower() == expected,
        "done_reason": result.get("done_reason"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="JSON output path")
    parser.add_argument("--model", default="qwen3.5:4b")
    args = parser.parse_args()
    records = []
    for case, description in CASES:
        for condition, ledger, expected in CONDITIONS:
            record = run_case(args.model, case, description, condition, ledger, expected)
            records.append(record)
            print(case, condition, repr(record["response"]), record["correct"], flush=True)
    args.output.write_text(
        json.dumps({"model": args.model, "records": records}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
