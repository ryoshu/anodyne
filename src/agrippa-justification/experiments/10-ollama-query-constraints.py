"""Compare free and enumerated choices during bounded evidence search."""

import argparse
import json
import runpy
from pathlib import Path


HERE = Path(__file__).parent
search = runpy.run_path(str(HERE / "03-ollama-evidence-search.py"))
verified = runpy.run_path(str(HERE / "09-ollama-verified-search.py"))
terminal = runpy.run_path(str(HERE / "08-certificate-replay.py"))["terminal"]
BUDGET = search["BUDGET"]
ANSWERS = ("answer shared", "answer independent", "answer unknown")


def run_case(model, condition, name, pair, description, reports, records, initial, expected,
             *, require_paths=False):
    prompt = (
        f"Two reports, A and B, agree that {description}. "
        f"Report references: {json.dumps(reports)}. "
        "A source field points to another record. An observation field identifies a "
        "terminal reading. An independent_of field certifies independent collection "
        "for the named pair of readings. Label the reports shared if both paths reach "
        "the same reading, independent if a certificate covers their exact two readings, "
        f"or unknown if the retrieved records do not establish either. You have {BUDGET} "
        'requests. On each turn, choose one listed option and return it in the JSON key "choice".'
    )
    messages = []
    available = set(initial)
    retrieved = {}
    requests = []
    illegal = []
    answer = None
    error = None
    while True:
        trace_ready = all(terminal(start, retrieved) is not None for start in reports.values())
        if not require_paths or trace_ready:
            options = list(ANSWERS)
        elif len(requests) == BUDGET or not (available - retrieved.keys()):
            options = ["answer unknown"]
        else:
            options = []
        if len(requests) < BUDGET:
            options.extend(f"query {key}" for key in sorted(available - retrieved.keys()))
        messages.append({"role": "user", "content": f"{prompt}\nOptions: {json.dumps(options)}"})
        choice_schema = {"type": "string"}
        if condition == "constrained":
            choice_schema["enum"] = options
        schema = {
            "type": "object",
            "properties": {"choice": choice_schema},
            "required": ["choice"],
            "additionalProperties": False,
        }
        raw = search["model_response"](model, messages, schema)
        messages.append({"role": "assistant", "content": raw})
        try:
            choice = json.loads(raw)["choice"]
            if not isinstance(choice, str):
                raise ValueError("choice must be a string")
        except (ValueError, KeyError, TypeError):
            error = "invalid response format"
            break

        if choice in ANSWERS and (not require_paths or choice in options):
            answer = choice.removeprefix("answer ")
            break
        if not choice.startswith("query ") or len(requests) == BUDGET:
            error = "invalid action or request budget exceeded"
            illegal.append(choice)
            break
        key = choice.removeprefix("query ")
        requests.append(key)
        if choice not in options:
            illegal.append(choice)
            prompt = f"Record {key} was outside the request options."
        else:
            retrieved[key] = records[key]
            prompt = f"Record {key}: {json.dumps(retrieved[key])}."
            if source := retrieved[key].get("source"):
                available.add(source)
        prompt += f" Requests remaining: {BUDGET - len(requests)}."

    reference = verified["follow_references"](reports, records)
    return {
        "model": model, "condition": condition, "scenario": name, "pair": pair,
        "expected": expected, "answer": answer,
        "require_paths": require_paths,
        "verified_answer": search["warranted"](reports, retrieved),
        "complete_trace": reference.keys() <= retrieved.keys(),
        "requests": requests, "illegal_choices": illegal, "error": error,
        "retrieved_records": retrieved, "transcript": messages,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new JSONL output file")
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as output:
        for model in verified["MODELS"]:
            for index, case in enumerate(verified["scenarios"]()):
                conditions = ("free", "constrained") if index % 2 == 0 else ("constrained", "free")
                for condition in conditions:
                    result = run_case(model, condition, *case)
                    output.write(json.dumps(result, ensure_ascii=False) + "\n")
                    output.flush()
                    print(model, condition, result["scenario"], result["pair"],
                          result["answer"], result["verified_answer"],
                          result["complete_trace"], result["illegal_choices"], flush=True)


if __name__ == "__main__":
    main()
