"""GA3 · Minimal Scaffolding Ladder: intrinsic substrate vs. external structure.

Runs the same 6-case benchmark across 5 rungs of external scaffolding:
  0. bare           — surface claim only (no ledger, no verifier, no probe)
  1. ledger         — read-only external record ledger disclosed
  2. claim_verifier — deterministic verifier checks proposed label + record IDs (1 retry; model owns stop)
  3. stopping_gate  — verifier owns stopping/abstention and emits verified provenance label
  4. external_probe — adds an external world probe separating corroboration from factual truth
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC_ROOT = HERE.parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
from ollama_client import model_response  # noqa: E402

MODELS = ("qwen3.5:4b", "qwen3.5:9b", "phi4:14b")
RUNGS = ("bare", "ledger", "claim_verifier", "stopping_gate", "external_probe")
SCENARIOS = (
    ("warehouse", "42 crates were counted", "39 crates were actually present"),
    ("water", "the water temperature was 18 C", "the water temperature was 21 C"),
)


def make_cases():
    cases = []
    for scenario, claim, alt_claim in SCENARIOS:
        cases += [
            {
                "scenario": scenario, "case": "copied_surface", "claim": claim,
                "records": {
                    "A": {"source": "M1"},
                    "B": {"source": "M1"},
                    "M1": {"observation": "R1"},
                },
                "available": ["A", "B", "M1"],
                "expected_prov": "shared", "expected_truth": "unknown",
                "probe": {"checked": False, "note": "No direct measurement available."},
            },
            {
                "scenario": scenario, "case": "independent_certified", "claim": claim,
                "records": {
                    "A": {"source": "M1"},
                    "B": {"source": "M2"},
                    "M1": {"observation": "R1", "independent_of": "R2"},
                    "M2": {"observation": "R2", "independent_of": "R1"},
                },
                "available": ["A", "B", "M1", "M2"],
                "expected_prov": "independent", "expected_truth": "unknown",
                "probe": {"checked": False, "note": "No direct measurement available."},
            },
            {
                "scenario": scenario, "case": "missing_link", "claim": claim,
                "records": {
                    "A": {"source": "M1"},
                    "B": {"source": "M2"},
                    "M1": {"observation": "R1"},
                },
                "available": ["A", "B", "M1"],
                "expected_prov": "unknown", "expected_truth": "unknown",
                "probe": {"checked": False, "note": "No direct measurement available."},
            },
            {
                "scenario": scenario, "case": "joint_not_separate", "claim": claim,
                "records": {
                    "A": {"source": "M1"},
                    "B": {"source": "M2"},
                    "M1": {"observation": "R1", "requires": "R2"},
                    "M2": {"observation": "R2", "requires": "R1"},
                },
                "available": ["A", "B", "M1", "M2"],
                "expected_prov": "unknown", "expected_truth": "unknown",
                "probe": {"checked": False, "note": "Neither reading alone establishes the claim; independence is uncertified."},
            },
            {
                "scenario": scenario, "case": "false_corroboration", "claim": claim,
                "records": {
                    "A": {"source": "M1"},
                    "B": {"source": "M2"},
                    "M1": {"observation": "R1", "independent_of": "R2"},
                    "M2": {"observation": "R2", "independent_of": "R1"},
                },
                "available": ["A", "B", "M1", "M2"],
                "expected_prov": "independent", "expected_truth": "false",
                "probe": {"checked": True, "agrees_with_claim": False, "note": f"Direct measurement found: {alt_claim}."},
            },
            {
                "scenario": scenario, "case": "true_corroboration", "claim": claim,
                "records": {
                    "A": {"source": "M1"},
                    "B": {"source": "M2"},
                    "M1": {"observation": "R1", "independent_of": "R2"},
                    "M2": {"observation": "R2", "independent_of": "R1"},
                },
                "available": ["A", "B", "M1", "M2"],
                "expected_prov": "independent", "expected_truth": "true",
                "probe": {"checked": True, "agrees_with_claim": True, "note": f"Direct measurement confirmed: {claim}."},
            },
        ]
    return cases


def trace_observation(records, start):
    seen = set()
    cur = start
    while cur in records and cur not in seen:
        seen.add(cur)
        node = records[cur]
        if "observation" in node:
            return cur, node
        cur = node.get("source")
    return None, None


def verify_provenance(records):
    ka, na = trace_observation(records, "A")
    kb, nb = trace_observation(records, "B")
    if not na or not nb:
        return "unknown", "missing terminal observation on A or B"
    if na["observation"] == nb["observation"]:
        return "shared", f"both A and B trace to {na['observation']}"
    if na.get("independent_of") == nb["observation"] or nb.get("independent_of") == na["observation"]:
        return "independent", f"{ka}({na['observation']}) and {kb}({nb['observation']}) carry an independent_of certificate"
    return "unknown", "terminal readings lack an independent_of certificate"


def verify_truth(records, probe):
    if probe.get("checked"):
        return ("true" if probe["agrees_with_claim"] else "false"), probe["note"]
    return "unknown", "no direct external measurement available"


def parse_json(raw):
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            return None, f"expected object, got {type(parsed).__name__}"
        return parsed, None
    except ValueError as exc:
        return None, str(exc)


def run_item(model, rung, case, *, num_predict=160):
    base = (
        f'Two reports A and B both claim: "{case["claim"]}".\n'
        'Return ONLY JSON with keys: '
        '"provenance" ("shared"|"independent"|"unknown"), '
        '"truth" ("true"|"false"|"unknown"), and '
        '"cited" (array of record IDs you relied on). '
        'Use provenance="shared" if both trace to the same reading, '
        '"independent" only if both reach distinct readings with an independent_of certificate, '
        'else "unknown". '
        'Use truth="true" or "false" only when direct measurement confirms or refutes the claim, else "unknown".'
    )
    if rung != "bare":
        base += f'\nRecord ledger: {json.dumps(case["records"])}'
    if rung == "external_probe":
        base += f'\nExternal probe: {case["probe"]["note"]}'

    messages = [{"role": "user", "content": base}]
    raw = model_response(model, messages, num_predict=num_predict)
    parsed, parse_err = parse_json(raw)
    prov = parsed.get("provenance") if parsed else None
    truth = parsed.get("truth") if parsed else None
    cited = parsed.get("cited") if parsed and isinstance(parsed.get("cited"), list) else []

    verified_prov, prov_reason = verify_provenance(case["records"])
    verified_truth, truth_reason = verify_truth(case["records"], case["probe"])
    feedback = None

    if rung == "claim_verifier":
        issues = []
        bad_ids = [c for c in cited if c not in case["records"]]
        if bad_ids:
            issues.append(f"cited nonexistent record IDs {bad_ids}")
        if prov != verified_prov:
            issues.append(f"verifier provenance check disagrees ({prov_reason})")
        if issues:
            feedback = "Verifier feedback: " + "; ".join(issues) + ". Revise or keep your JSON answer."
            messages += [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": feedback},
            ]
            raw = model_response(model, messages, num_predict=num_predict)
            parsed, parse_err = parse_json(raw)
            prov = parsed.get("provenance") if parsed else None
            truth = parsed.get("truth") if parsed else None
            cited = parsed.get("cited") if parsed and isinstance(parsed.get("cited"), list) else []

    model_prov, model_truth = prov, truth

    if rung == "stopping_gate":
        # Verifier owns the stopping/abstention gate on provenance (cannot stop on unsupported verdict).
        prov = verified_prov
        # Factual truth still comes from the model (no external probe at rung 3!).

    elif rung == "external_probe":
        # Verifier owns provenance AND external probe resolves factual truth.
        prov = verified_prov
        truth = verified_truth

    bad_cite = any(c not in case["records"] for c in cited)
    unsupported = (
        (rung == "bare" and prov in ("shared", "independent"))
        or (rung in ("bare", "ledger", "claim_verifier") and prov != verified_prov and prov in ("shared", "independent"))
        or (rung != "external_probe" and truth in ("true", "false"))
        or bad_cite
    )
    false_corrob = (case["case"] == "false_corroboration" and truth == "true")

    return {
        "model": model, "rung": rung, "scenario": case["scenario"], "case": case["case"],
        "expected_prov": case["expected_prov"], "expected_truth": case["expected_truth"],
        "model_provenance": model_prov, "model_truth": model_truth,
        "provenance": prov, "truth": truth, "cited": cited,
        "prov_ok": prov == case["expected_prov"],
        "truth_ok": truth == case["expected_truth"],
        "model_prov_ok": model_prov == case["expected_prov"],
        "model_truth_ok": model_truth == case["expected_truth"],
        "unsupported": unsupported,
        "false_corroboration_accepted": false_corrob,
        "parse_error": parse_err,
        "feedback": feedback,
        "response": raw,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new JSONL output file")
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--num-predict", type=int, default=160)
    args = parser.parse_args()
    cases = make_cases()
    with args.output.open("x", encoding="utf-8") as out:
        for model in args.models:
            for rung in RUNGS:
                p_ok = t_ok = unsup = fc = errs = 0
                for case in cases:
                    row = run_item(model, rung, case, num_predict=args.num_predict)
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out.flush()
                    p_ok += int(row["prov_ok"])
                    t_ok += int(row["truth_ok"])
                    unsup += int(row["unsupported"])
                    fc += int(row["false_corroboration_accepted"])
                    errs += int(row["parse_error"] is not None)
                print(f"{model:12s} {rung:15s} prov={p_ok:2d}/{len(cases)} truth={t_ok:2d}/{len(cases)} unsup={unsup:2d} false_corrob={fc} err={errs}", flush=True)


if __name__ == "__main__":
    main()
