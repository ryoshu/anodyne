"""Replay the certificate comparison with explicit endpoint tracing."""

import argparse
import json
import runpy
from pathlib import Path


HERE = Path(__file__).parent
fixed = runpy.run_path(str(HERE / "04-ollama-fixed-evidence.py"))
order = runpy.run_path(str(HERE / "05-ollama-record-order.py"))
MODELS = {
    "qwen3.5:4b": "06-ollama-certificate-results.jsonl",
    "qwen3.5:9b": "06-ollama-certificate-results-qwen9b.jsonl",
}
ORIGINAL = 'Return only a JSON object with a "label" field.'
TRACE = (
    'Return only a JSON object with keys "reading_a", "reading_b", '
    '"certificate_matches", and "label", in that order. First trace the source '
    "of each report to its reading ID. Then check whether a single certificate "
    "names those exact two IDs, in either order. Set certificate_matches to a "
    "JSON boolean. Finally provide the label."
)


def read_endpoints():
    panels = (fixed["cases"](), fixed["cases"](order["NEW_SCENARIOS"], seed=968))
    return {
        case[0]: [case[-1][index][1]["observation"] for index in (1, 3)]
        for cases in panels
        for case in cases
        if case[3] == "independent" and case[-2] == "by-path"
    }


def trace_case(baseline, endpoints):
    original = baseline["prompt"]
    if ORIGINAL not in original:
        raise ValueError("Baseline prompt is missing the original output instruction.")
    prompt = original.replace(ORIGINAL, TRACE, 1)
    response = fixed["model_response"](
        baseline["model"], [{"role": "user", "content": prompt}]
    )
    try:
        parsed = json.loads(response)
    except ValueError:
        parsed = None
    if not isinstance(parsed, dict):
        parsed = {}
    return {
        "model": baseline["model"], "scenario": baseline["scenario"],
        "format": baseline["format"], "pair": baseline["pair"],
        "expected": baseline["expected"], "baseline_answer": baseline["answer"],
        "expected_readings": endpoints,
        "readings": [parsed.get("reading_a"), parsed.get("reading_b")],
        "certificate_matches": parsed.get("certificate_matches"),
        "answer": parsed.get("label"), "prompt": prompt, "response": response,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new JSONL output file")
    args = parser.parse_args()
    endpoints = read_endpoints()
    with args.output.open("x", encoding="utf-8") as output:
        for model, filename in MODELS.items():
            for line in (HERE / filename).read_text(encoding="utf-8").splitlines():
                baseline = json.loads(line)
                if baseline["model"] != model:
                    raise ValueError(f"Unexpected model in {filename}")
                result = trace_case(baseline, endpoints[baseline["scenario"]])
                output.write(json.dumps(result, ensure_ascii=False) + "\n")
                output.flush()
                print(model, result["scenario"], result["format"], result["pair"],
                      result["answer"], flush=True)


if __name__ == "__main__":
    main()
