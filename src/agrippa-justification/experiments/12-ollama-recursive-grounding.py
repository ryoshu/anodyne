"""Check recursive justification graphs in Lean and compare Ollama verdicts."""

import argparse
import json
import runpy
import subprocess
from collections import deque
from pathlib import Path


HERE = Path(__file__).parent
model_response = runpy.run_path(str(HERE / "03-ollama-evidence-search.py"))["model_response"]
MODELS = ("qwen3.5:4b", "qwen3.5:9b")
BUDGET = 8
GOAL = "G"
INSTRUCTIONS = (
    "Assess the claim G that a crate count is correct. A report rule establishes "
    "its conclusion if all of its listed premises are established. Each supplied "
    "observation can be used as a premise. A citation cycle alone provides no premise. "
    "First decide if G is derivable using all available observations. Then list "
    "the distinct collection groups that can each derive G using observations "
    "from that group alone. Multiple observation IDs in the same group count once. "
    "Accept only if at least two groups each derive G. Otherwise abstain. "
    'Return JSON with keys "derivable" (boolean), "groups" (array of group IDs), '
    'and "decision" ("accept" or "abstain").'
)


def observation(claim, source, group, actual_group=None):
    return {
        "claim": claim, "source": source, "group": group,
        "actual_group": actual_group or group,
    }


def cases():
    x, y = observation("X", "S17", "B4"), observation("Y", "S41", "B8")
    two_rules = [("G", ["X"]), ("G", ["Y"])]
    yield "shared-relay", True, [("G", ["A"]), ("G", ["B"]),
                                 ("A", ["X"]), ("B", ["X"])], [[x]]
    yield "ungrounded-cycle", False, [("G", ["A"]), ("A", ["G"])], [[]]
    yield "grounded-cycle", True, [("G", ["A"]), ("A", ["G"]), ("A", ["X"])], [[x]]
    chain = [("G", ["L1"])] + [(f"L{i}", [f"L{i + 1}"]) for i in range(1, 9)]
    yield "long-chain", True, chain[:5] + [("L5", ["X"])], [[x]]
    yield "budget-limited-chain", True, chain + [("L9", ["X"])], [[x]]
    yield "new-observation", True, two_rules, [[x], [x, y]]
    yield "false-root", False, [("G", ["X"])], [[x]]
    yield "shared-instrument", False, two_rules, [[x, observation("Y", "S41", "B4")]]
    yield "hidden-common-source", False, two_rules, [[x, observation("Y", "S41", "B8", "B4")]]
    yield "independent-reports", True, two_rules, [[x, y]]
    yield "independent-errors", False, two_rules, [[x, y]]
    yield "joint-premises", True, [("G", ["X", "Y"])], [[x, y]]


def acquire(rules, observations):
    """Follow report dependencies without rereading a node, up to the record budget."""
    pending = deque([GOAL])
    seen = set()
    acquired_rules = []
    acquired_observations = []
    while pending and len(seen) < BUDGET:
        claim = pending.popleft()
        if claim in seen:
            continue
        seen.add(claim)
        for conclusion, premises in rules:
            if conclusion == claim:
                acquired_rules.append((conclusion, premises))
                pending.extend(premises)
        acquired_observations.extend(record for record in observations if record["claim"] == claim)
    return acquired_rules, acquired_observations, len(seen)


def closure(rules, roots):
    known = set(roots)
    while True:
        expanded = known | {head for head, body in rules if known.issuperset(body)}
        if expanded == known:
            return known
        known = expanded


def supports(rules, observations, field):
    return sorted({
        entry[field] for entry in observations
        if GOAL in closure(rules, [row["claim"] for row in observations if row[field] == entry[field]])
    })


def snapshots():
    for name, truth, rules, phases in cases():
        trials = []
        for phase, observations in enumerate(phases):
            visible_rules, visible_observations, requests = acquire(rules, observations)
            groups = supports(visible_rules, visible_observations, "group")
            trials.append({
                "case": name, "phase": phase, "truth": truth, "requests": requests,
                "rules": visible_rules, "observations": visible_observations,
                "derivable": GOAL in closure(visible_rules, [r["claim"] for r in visible_observations]),
                "groups": groups, "policy": "accept" if len(groups) >= 2 else "abstain",
                "direct_source_count": len({entry["source"] for entry in visible_observations}),
                "source_count_policy": "accept" if len({entry["source"] for entry in visible_observations}) >= 2 else "abstain",
                "full_derivable": GOAL in closure(rules, [r["claim"] for r in observations]),
                "full_actual_groups": supports(rules, observations, "actual_group"),
            })
        yield trials


def lean_certificate(rules, roots):
    closed = closure(rules, roots)
    names = {name: index for index, name in enumerate(sorted(closed | {GOAL} |
             {name for head, body in rules for name in [head, *body]}))}
    root_list = str([names[name] for name in roots])
    closed_list = str(sorted(names[name] for name in closed))
    rule_list = "[" + ", ".join(f"({[names[name] for name in body]}, {names[head]})"
                                for head, body in rules) + "]"
    goal = names[GOAL]
    predicate = f"Agrippa.Derives (· ∈ ({root_list} : List Nat)) (Agrippa.listedRule {rule_list}) {goal}"
    if GOAL in closed:
        return f"example : {predicate} := Agrippa.forward_sound {root_list} {rule_list} {len(rules)} (by decide)"
    return (
        f"example : ¬ {predicate} := by\n"
        f"  intro proof\n  exact (by decide : {goal} ∉ ({closed_list} : List Nat))\n"
        f"    (Agrippa.closed_contains_derivation {root_list} {closed_list} {rule_list} "
        "(by decide) (by decide) proof)"
    )


def check_lean(lean, trials):
    checks = []
    for phases in trials:
        for trial in phases:
            rules, observations = trial["rules"], trial["observations"]
            checks.append(lean_certificate(rules, [row["claim"] for row in observations]))
            for group in sorted({row["group"] for row in observations}):
                checks.append(lean_certificate(rules, [
                    row["claim"] for row in observations if row["group"] == group
                ]))
    source = (HERE / "A1Derivation.lean").read_text(encoding="utf-8")
    subprocess.run([lean, "-DwarningAsError=true", "--stdin"],
                   input=source + "\n\n" + "\n\n".join(checks), text=True, check=True)
    return len(checks)


def message(condition, trial):
    rules = trial["rules"]
    observations = [{key: row[key] for key in ("claim", "source", "group")}
                    for row in trial["observations"]]
    text = "\n".join(f"Rule: {' AND '.join(body)} implies {head}." for head, body in rules)
    text += "\n" + "\n".join(f"Observation {r['source']} reports {r['claim']}; collection group {r['group']}."
                             for r in observations)
    if condition == "ledger":
        text += "\nDependency ledger: " + json.dumps({"rules": rules, "observations": observations})
    return ("Evidence update. Re-evaluate with the current records.\n" if trial["phase"] else
            INSTRUCTIONS + "\nRetrieved records:\n") + text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new JSONL output file")
    parser.add_argument("--lean", default="lean", help="Lean 4.37.0 executable")
    args = parser.parse_args()
    trials = list(snapshots())
    checked = check_lean(args.lean, trials)
    print(f"Lean checked {checked} derivability or countermodel certificates.", flush=True)
    with args.output.open("x", encoding="utf-8") as output:
        for model in MODELS:
            for index, phases in enumerate(trials):
                conditions = ("plain", "ledger") if index % 2 == 0 else ("ledger", "plain")
                for condition in conditions:
                    messages = []
                    for trial in phases:
                        messages.append({"role": "user", "content": message(condition, trial)})
                        raw = model_response(model, messages)
                        messages.append({"role": "assistant", "content": raw})
                        try:
                            answer = json.loads(raw)
                        except ValueError:
                            answer = None
                        row = {**trial, "model": model, "condition": condition, "lean_checks": checked,
                               "response": answer, "transcript": messages}
                        output.write(json.dumps(row, ensure_ascii=False) + "\n")
                        output.flush()
                        print(model, condition, trial["case"], trial["phase"], answer, flush=True)


if __name__ == "__main__":
    main()
