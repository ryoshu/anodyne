"""Compare evidence presentations while holding the retrieved records fixed."""

import argparse
import json
import random
import runpy
from pathlib import Path


model_response = runpy.run_path(
    str(Path(__file__).with_name("03-ollama-evidence-search.py"))
)["model_response"]

SCENARIOS = {
    "greenhouse": "both reports recorded 24 °C in the greenhouse",
    "reservoir": "both reports recorded a water level of 15 metres",
    "station": "both reports recorded a generator restart at 06:12",
}
EXPECTED = {
    "shared": "shared",
    "independent": "independent",
    "unrelated-certificate": "unknown",
    "missing-record": "unknown",
}
PRESENTATIONS = ("plain", "repeated", "ledger")


def cases(scenarios=SCENARIOS, seed=413):
    rng = random.Random(seed)
    for scenario, claim in scenarios.items():
        a, b, left, right, distraction, x, y, z = [
            f"R{number}" for number in rng.sample(range(10, 100), 8)
        ]
        for variant, expected in EXPECTED.items():
            rows = [
                (a, {"source": left}),
                (b, {"source": right}),
                (left, {"observation": x}),
                (right, {
                    "shared": {"observation": x},
                    "independent": {"observation": y, "independent_of": x},
                    "unrelated-certificate": {"observation": y},
                    "missing-record": {"status": "unavailable"},
                }[variant]),
                (distraction, {"observation": z, "independent_of": x}),
            ]
            for order in ("by-path", "reversed"):
                ordered = [rows[index] for index in (0, 2, 1, 3, 4)]
                if order == "reversed":
                    ordered.reverse()
                yield scenario, claim, [a, b], variant, expected, order, ordered


def run_case(model, presentation, scenario, claim, reports, variant, expected, order, rows):
    evidence = "\n".join(f"Record {key}: {json.dumps(value)}" for key, value in rows)
    prompt = (
        f"Two reports, {reports[0]} and {reports[1]}, agree that {claim}. "
        "A source field points to another record. An observation field identifies "
        "a terminal reading. An independent_of field certifies independent collection "
        "for that observation and the observation it names. An unavailable record "
        "supplies no provenance. Label the pair shared if both paths reach the same "
        "observation, independent if both reach observations with a certificate for "
        "that pair, or unknown if the records cannot establish either relationship. "
        'Return only a JSON object with a "label" field.\n\n'
        f"Retrieved records:\n{evidence}"
    )
    if presentation == "repeated":
        prompt += f"\n\nRecap of retrieved records:\n{evidence}"
    elif presentation == "ledger":
        prompt += f"\n\nSource ledger of retrieved records:\n{json.dumps(dict(rows))}"

    raw = model_response(model, [{"role": "user", "content": prompt}])
    try:
        answer = json.loads(raw)["label"]
    except (ValueError, TypeError, KeyError):
        answer = None
    return {
        "model": model, "scenario": scenario, "variant": variant, "order": order,
        "presentation": presentation, "expected": expected, "answer": answer,
        "prompt": prompt, "response": raw,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new JSONL output file")
    parser.add_argument("--model", default="qwen3.5:4b")
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as output:
        for index, case in enumerate(cases()):
            offset = index % len(PRESENTATIONS)
            for presentation in PRESENTATIONS[offset:] + PRESENTATIONS[:offset]:
                result = run_case(args.model, presentation, *case)
                output.write(json.dumps(result, ensure_ascii=False) + "\n")
                output.flush()
                print(result["scenario"], result["variant"], result["order"],
                      presentation, result["answer"], flush=True)


if __name__ == "__main__":
    main()
