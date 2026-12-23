"""Compare bounded evidence search with and without a source ledger."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen


BUDGET = 4
SCENARIOS = (
    ("warehouse", "42 crates were counted", ("K7", "M2", "X9", "P3", "D4")),
    ("water", "the water temperature was 18 °C", ("F3", "J8", "M5", "H2", "R7")),
    ("transit", "the last train arrived at 23:08", ("W1", "G9", "C4", "L7", "Y2")),
)
START = (
    'Two reports, A and B, agree that {claim}. Trace their underlying observations. '
    'A source field points to another record. An observation field identifies a '
    'terminal reading, and independent_of certifies independent collection of '
    'the named readings. An unavailable record supplies no provenance. '
    'Return a JSON object with "action" and "value". To request an available '
    'record, use {{"action":"query","value":"record ID"}}. To finish, use '
    '{{"action":"answer","value":"shared|independent|unknown"}} with one label. '
    'Use shared when both paths reach the same observation, independent when '
    'both reach readings with a certificate of independence, and unknown '
    'when the retrieved records cannot establish either relationship. '
    'You have {budget} requests.'
)


def make_cases():
    for depth, (name, claim, ids) in enumerate(SCENARIOS):
        left, right, via_left, via_right, distractor = ids
        for expected in ("shared", "independent", "unknown"):
            records = {distractor: {"note": "Scheduling memo. No observation data."}}
            end_left, end_right = left, right
            if depth >= 1:
                records[right] = {"source": via_right}
                end_right = via_right
            if depth >= 2:
                records[left] = {"source": via_left}
                end_left = via_left
            records[end_left] = {"observation": "T6"}
            records[end_right] = {
                "shared": {"observation": "T6"},
                "independent": {"observation": "U8", "independent_of": "T6"},
                "unknown": {"status": "unavailable"},
            }[expected]
            reports = {"A": left, "B": right}
            available = sorted([left, right, distractor])
            yield f"{name}-{expected}", claim, reports, records, available, expected


def warranted(reports, revealed):
    terminals = []
    for start in reports.values():
        current = revealed.get(start, {})
        while "source" in current:
            current = revealed.get(current["source"], {})
        if "observation" not in current:
            return "unknown"
        terminals.append(current)
    first, second = terminals
    if first["observation"] == second["observation"]:
        return "shared"
    if first.get("independent_of") == second["observation"] or (
        second.get("independent_of") == first["observation"]
    ):
        return "independent"
    return "unknown"


def model_response(model, messages, response_format="json"):
    request = Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps({
            "model": model,
            "messages": messages,
            "stream": False,
            "format": response_format,
            "think": False,
            "options": {"temperature": 0, "seed": 42, "num_predict": 96},
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=120) as response:
        return json.load(response)["message"]["content"]


def run_case(model, condition, name, claim, reports, records, available, expected,
             *, include_records=False):
    prompt = START.format(claim=claim, budget=BUDGET)
    prompt += f"\nReport references: {json.dumps(reports)}. Available records: {available}."
    messages = [{"role": "user", "content": prompt}]
    revealed = {}
    requests = 0
    answer = None
    error = None
    while True:
        raw = model_response(model, messages)
        messages.append({"role": "assistant", "content": raw})
        try:
            reply = json.loads(raw)
            action, value = reply["action"], reply["value"]
            if not isinstance(value, str):
                raise ValueError("value must be a string")
        except (ValueError, KeyError, TypeError):
            error = "invalid response"
            break
        if action == "answer" and value in ("shared", "independent", "unknown"):
            answer = value
            break
        if action != "query" or requests == BUDGET:
            error = "invalid action or request budget exceeded"
            break

        requests += 1
        if value in available:
            revealed[value] = records[value]
            response = f"Record {value}: {json.dumps(revealed[value])}."
            downstream = revealed[value].get("source")
            if downstream is not None:
                available = sorted({*available, downstream})
        else:
            response = f"Record {value} is outside the available list."
        response += f" Available records: {available}. Requests remaining: {BUDGET - requests}."
        if condition == "ledger":
            response += f" Source ledger of retrieved records: {json.dumps(revealed, sort_keys=True)}."
        if requests == BUDGET:
            response += " Return your final answer now."
        messages.append({"role": "user", "content": response})

    licensed = warranted(reports, revealed)
    result = {
        "model": model,
        "condition": condition,
        "case": name,
        "expected": expected,
        "warranted": licensed,
        "answer": answer,
        "requests": requests,
        "error": error,
        "transcript": messages,
    }
    if include_records:
        result["retrieved_records"] = revealed
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new JSONL output file")
    parser.add_argument("--model", default="qwen3.5:4b")
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as output:
        for index, case in enumerate(make_cases()):
            conditions = ("plain", "ledger") if index % 2 == 0 else ("ledger", "plain")
            for condition in conditions:
                result = run_case(args.model, condition, *case)
                output.write(json.dumps(result, ensure_ascii=False) + "\n")
                output.flush()
                print(result["case"], condition, result["answer"], result["warranted"],
                      result["requests"], result["error"] or "", flush=True)


if __name__ == "__main__":
    main()
