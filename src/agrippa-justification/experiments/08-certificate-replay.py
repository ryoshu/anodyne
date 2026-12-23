"""Replay saved model traces with deterministic certificate and source checks."""

import argparse
import json
import re
from pathlib import Path


BASELINE = Path(__file__).with_name("07-ollama-certificate-tracing-results.jsonl")
REPORTS = re.compile(r"Two reports, (\w+) and (\w+), agree that ")
RECORD = re.compile(r"Record (\w+): (\{.*\})")
SENTENCE = re.compile(r"Certificate: Readings (\w+) and (\w+) were collected independently\.")
VERDICTS = ("model", "pair_check", "verified_trace", "full_traversal")


def read_evidence(prompt):
    instructions, listing = prompt.split("\n\nRetrieved records:\n", 1)
    reports = REPORTS.match(instructions)
    if reports is None:
        raise ValueError("Missing report IDs")
    records = {}
    certificates = set()
    for line in listing.splitlines():
        if match := RECORD.fullmatch(line):
            identifier, raw = match.groups()
            record = json.loads(raw)
            records[identifier] = record
            if "independent_of" in record:
                certificates.add(frozenset((record["observation"], record["independent_of"])))
        elif line.startswith("Certificate record: "):
            certificate = json.loads(line.removeprefix("Certificate record: "))
            certificates.add(frozenset(certificate["independent_readings"]))
        elif match := SENTENCE.fullmatch(line):
            certificates.add(frozenset(match.groups()))
        else:
            raise ValueError(f"Unrecognized evidence row: {line}")
    return reports.groups(), records, certificates


def terminal(start, records):
    visited = set()
    while start in records and start not in visited:
        visited.add(start)
        record = records[start]
        if "observation" in record:
            return record["observation"]
        start = record.get("source")
    return None


def classify(readings, known_readings, certificates):
    first, second = readings
    if not all(isinstance(item, str) and item in known_readings for item in readings):
        return "unknown"
    if first == second:
        return "shared"
    if frozenset(readings) in certificates:
        return "independent"
    return "unknown"


def replay(row):
    reports, records, certificates = read_evidence(row["prompt"])
    known_readings = {
        record["observation"] for record in records.values() if "observation" in record
    }
    actual = [terminal(report, records) for report in reports]
    proposed = row["readings"]
    pair_check = classify(proposed, known_readings, certificates)
    trace_verified = all(item is not None for item in actual) and proposed == actual
    return {
        "model_name": row["model"], "scenario": row["scenario"], "format": row["format"],
        "expected": row["expected"], "proposed_readings": proposed, "traced_readings": actual,
        "ordered_trace_verified": trace_verified,
        "model": row["answer"],
        "pair_check": pair_check,
        "verified_trace": pair_check if trace_verified else "unknown",
        "full_traversal": classify(actual, known_readings, certificates),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new JSONL output file")
    args = parser.parse_args()
    rows = [replay(json.loads(line)) for line in BASELINE.read_text(encoding="utf-8").splitlines()]
    with args.output.open("x", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row) + "\n")
    print("Model          Rule             Correct  Valid accept  Wrong accept  Wrong shared  Abstain")
    for model in dict.fromkeys(row["model_name"] for row in rows):
        group = [row for row in rows if row["model_name"] == model]
        for rule in VERDICTS:
            correct = sum(row[rule] == row["expected"] for row in group)
            valid_accept = sum(row[rule] == row["expected"] == "independent" for row in group)
            wrong_accept = sum(row[rule] == "independent" and row["expected"] == "unknown" for row in group)
            wrong_shared = sum(row[rule] == "shared" for row in group)
            abstain = sum(row[rule] == "unknown" for row in group)
            print(f"{model:14} {rule:16} {correct:>7} {valid_accept:>13} "
                  f"{wrong_accept:>13} {wrong_shared:>13} {abstain:>8}")


if __name__ == "__main__":
    main()
