"""Vary report order and distractor position independently using local Ollama."""

import argparse
import json
import runpy
from pathlib import Path


HERE = Path(__file__).parent
fixed = runpy.run_path(str(HERE / "04-ollama-fixed-evidence.py"))
warranted = runpy.run_path(str(HERE / "03-ollama-evidence-search.py"))["warranted"]

NEW_SCENARIOS = {
    "orchard": "both reports recorded 11 boxes of apples",
    "clinic": "both reports recorded 17 arrivals before noon",
    "harbor": "both reports recorded a tide height of 2.1 metres",
}

# The reversal also exchanges the two report groups.
ORDERS = {
    "report-first,distractor-last": (0, 1, 2, 3, 4),
    "report-first,distractor-first": (4, 0, 1, 2, 3),
    "source-first,distractor-last": (1, 0, 3, 2, 4),
    "source-first,distractor-first": (4, 1, 0, 3, 2),
    "full-reversal": (4, 3, 2, 1, 0),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new JSONL output file")
    parser.add_argument("--model", default="qwen3.5:4b")
    args = parser.parse_args()
    panels = (
        ("original", fixed["cases"]()),
        ("new", fixed["cases"](NEW_SCENARIOS, seed=968)),
    )
    with args.output.open("x", encoding="utf-8") as output:
        for panel, cases in panels:
            for index, (scenario, claim, reports, variant, expected, _, rows) in enumerate(
                case for case in cases if case[-2] == "by-path"
            ):
                orders = list(ORDERS.items())
                offset = index % len(orders)
                for order, positions in orders[offset:] + orders[:offset]:
                    ordered = [rows[position] for position in positions]
                    label = warranted(dict(zip(("A", "B"), reports)), dict(ordered))
                    if label != expected:
                        raise ValueError(f"{scenario}/{variant}/{order}: {label} != {expected}")
                    result = fixed["run_case"](
                        args.model, "plain", scenario, claim, reports, variant,
                        expected, order, ordered,
                    )
                    result["panel"] = panel
                    output.write(json.dumps(result, ensure_ascii=False) + "\n")
                    output.flush()
                    print(panel, scenario, variant, order, result["answer"], flush=True)


if __name__ == "__main__":
    main()
