"""Evaluate live evidence acquisition and verify verdicts from retrieved records."""

import argparse
import json
import runpy
from pathlib import Path


HERE = Path(__file__).parent
search = runpy.run_path(str(HERE / "03-ollama-evidence-search.py"))
fixed = runpy.run_path(str(HERE / "04-ollama-fixed-evidence.py"))
order = runpy.run_path(str(HERE / "05-ollama-record-order.py"))
MODELS = ("qwen3.5:4b", "qwen3.5:9b")


def scenarios():
    panels = (fixed["cases"](), fixed["cases"](order["NEW_SCENARIOS"], seed=968))
    for panel in panels:
        for name, claim, reports, variant, _, layout, rows in panel:
            if variant != "independent" or layout != "by-path":
                continue
            references = dict(zip(("A", "B"), reports))
            distractor, distractor_record = rows[-1]
            available = sorted([*reports, distractor])
            for pair in ("valid", "wrong"):
                records = dict(rows)
                if pair == "wrong":
                    key, observation = rows[3]
                    records[key] = {**observation, "independent_of": distractor_record["observation"]}
                expected = "independent" if pair == "valid" else "unknown"
                description = "the recorded result was " + claim.removeprefix("both reports recorded ")
                yield name, pair, description, references, records, available, expected


def follow_references(reports, records):
    """Fetch each revealed source in turn, within the same query budget."""
    retrieved = {}
    for current in reports.values():
        visited = set()
        while current is not None and current not in visited:
            visited.add(current)
            if current not in retrieved:
                if len(retrieved) == search["BUDGET"]:
                    return retrieved
                retrieved[current] = records[current]
            current = retrieved[current].get("source")
    return retrieved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new JSONL output file")
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as output:
        for model in MODELS:
            for name, pair, description, reports, records, available, expected in scenarios():
                result = search["run_case"](
                    model, "plain", name, description, reports, records, available, expected,
                    include_records=True,
                )
                guided = follow_references(reports, records)
                result.update({
                    "pair": pair,
                    "request_budget": search["BUDGET"],
                    "guided_records": guided,
                    "guided_verdict": search["warranted"](reports, guided),
                })
                output.write(json.dumps(result, ensure_ascii=False) + "\n")
                output.flush()
                print(model, name, pair, result["answer"], result["warranted"],
                      result["requests"], result["error"] or "", flush=True)


if __name__ == "__main__":
    main()
