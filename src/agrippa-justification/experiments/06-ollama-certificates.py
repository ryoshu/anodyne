"""Compare ways to express an independence certificate in local Ollama."""

import argparse
import json
import runpy
from pathlib import Path


HERE = Path(__file__).parent
fixed = runpy.run_path(str(HERE / "04-ollama-fixed-evidence.py"))
order = runpy.run_path(str(HERE / "05-ollama-record-order.py"))
FORMATS = ("field", "record", "sentence")


def run_case(model, case, form, valid_pair):
    scenario, claim, reports, _, _, _, rows = case
    left, right, distractor = (rows[index][1]["observation"] for index in (1, 3, 4))
    other = left if valid_pair else distractor
    lines = [f"Record {key}: {json.dumps(value)}" for key, value in rows[:3]]
    right_key = rows[3][0]
    if form == "field":
        reading = {"observation": right, "independent_of": other}
        lines.append(f"Record {right_key}: {json.dumps(reading)}")
    else:
        lines.append(f'Record {right_key}: {{"observation": "{right}"}}')
        if form == "record":
            certificate = {"independent_readings": [right, other]}
            lines.append(f"Certificate record: {json.dumps(certificate)}")
        else:
            lines.append(f"Certificate: Readings {right} and {other} were collected independently.")
    lines.append(f"Record {rows[4][0]}: {json.dumps(rows[4][1])}")
    prompt = (
        f"Two reports, {reports[0]} and {reports[1]}, agree that {claim}. "
        "A source field points to another record. An observation field identifies "
        "a terminal reading. The independent_of field, a certificate record, or "
        "a certificate sentence can certify independent collection for the two "
        "readings it specifies. Label the pair shared if both paths reach the same "
        "reading, independent if both reach readings with a certificate for that "
        "pair, or unknown if the records cannot establish either relationship. "
        'Return only a JSON object with a "label" field.\n\n'
        "Retrieved records:\n" + "\n".join(lines)
    )
    response = fixed["model_response"](model, [{"role": "user", "content": prompt}])
    try:
        answer = json.loads(response)["label"]
    except (ValueError, TypeError, KeyError):
        answer = None
    return {
        "model": model, "scenario": scenario, "format": form,
        "pair": "valid" if valid_pair else "wrong",
        "expected": "independent" if valid_pair else "unknown",
        "answer": answer, "prompt": prompt, "response": response,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new JSONL output file")
    parser.add_argument("--model", default="qwen3.5:4b")
    args = parser.parse_args()
    panels = (fixed["cases"](), fixed["cases"](order["NEW_SCENARIOS"], seed=968))
    with args.output.open("x", encoding="utf-8") as output:
        for cases in panels:
            for index, case in enumerate(c for c in cases if c[3] == "independent" and c[-2] == "by-path"):
                for valid_pair in ((True, False) if index % 2 == 0 else (False, True)):
                    offset = (index + int(valid_pair)) % len(FORMATS)
                    for form in FORMATS[offset:] + FORMATS[:offset]:
                        result = run_case(args.model, case, form, valid_pair)
                        output.write(json.dumps(result, ensure_ascii=False) + "\n")
                        output.flush()
                        print(result["scenario"], form, result["pair"], result["answer"], flush=True)


if __name__ == "__main__":
    main()
