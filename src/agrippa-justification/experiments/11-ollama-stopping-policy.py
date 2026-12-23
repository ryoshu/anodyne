"""Require both report paths before offering a verdict in bounded search."""

import argparse
import json
import runpy
from pathlib import Path


HERE = Path(__file__).parent
menu = runpy.run_path(str(HERE / "10-ollama-query-constraints.py"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new JSONL output file")
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as output:
        for model in menu["verified"]["MODELS"]:
            for case in menu["verified"]["scenarios"]():
                result = menu["run_case"](model, "constrained", *case, require_paths=True)
                output.write(json.dumps(result, ensure_ascii=False) + "\n")
                output.flush()
                print(model, result["scenario"], result["pair"], result["answer"],
                      result["verified_answer"], result["complete_trace"], flush=True)


if __name__ == "__main__":
    main()
