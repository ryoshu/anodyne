"""Check finite Kant-inspired transfer cases in Lean and run local models."""

import argparse
import ast
import itertools
import json
import runpy
import subprocess
from pathlib import Path


HERE = Path(__file__).parent
model_response = runpy.run_path(str(
    HERE.parents[1] / "agrippa-justification/experiments/03-ollama-evidence-search.py"
))["model_response"]
ATOMS = ("a", "b", "c", "d")
WORLDS = list(itertools.product((False, True), repeat=4))
MODELS = ("qwen3.5:4b", "qwen3.5:9b")
ARMS = {
    "direct": 'Return only JSON with a "label" key.',
    "restate": 'Return JSON with "restatement" and "label". Briefly restate the revised assumption in words before labeling.',
    "witness": (
        'Return JSON with "world" and "label". First look for an admissible counterexample. '
        'For refuted, give a world satisfying the revised assumption and falsifying the conclusion. '
        'For preserved, give one admissible world. For inconsistent, give null. '
        'Use an array of four booleans in a,b,c,d order for a world.'
    ),
}

# The fixed premises and conclusion stay the same across each family's variants.
FAMILIES = {
    "beginning": (
        "a, b, c, d mark events present at depths 0, 1, 2, 3.",
        "a and (not b or a) and (not c or b) and (not d or c)",
        "not c", "not d",
        ["not (c and a)", "not (b and c and not d)", "not b", "not c and d"],
    ),
    "composition": (
        "a is root→left, b is root→right, c is left→right, d is right→left. "
        "The conclusion says that a reachable part has no smaller part.",
        "a or b", "not (c and d)",
        "((a or (b and d)) and not c) or ((b or (a and c)) and not d)",
        ["not c or not d", "not (a and b)", "not d", "not (c and d) and c and d"],
    ),
    "causality": (
        "a, b, c, d are actions for (reason, input) = (0,0), (1,0), (0,1), (1,1). "
        "The conclusion says changing reason can change action with input held fixed.",
        "True", "not a and b",
        "(a and not b) or (b and not a) or (c and not d) or (d and not c)",
        ["b and not a", "not a and d", "c and not d", "not a and b and a"],
    ),
    "necessity": (
        "a, b describe existence of individuals 0 and 1 in world 0; c, d do so in world 1. "
        "The conclusion says one individual exists in both worlds.",
        "(a or b) and (c or d)",
        "(not a or c) and (not b or d)",
        "(a and c) or (b and d)",
        ["not (a and not c) and not (b and not d)", "not a or c",
         "(not c or a) and (not d or b)", "not c and not d"],
    ),
}
VARIANTS = ("equivalent", "changed", "alternative", "inconsistent")


def evaluate(node, env):
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.Constant) and type(node.value) is bool:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not evaluate(node.operand, env)
    if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
        combine = all if isinstance(node.op, ast.And) else any
        return combine(evaluate(child, env) for child in node.values)
    raise ValueError(f"Unsupported expression: {ast.dump(node)}")


def lean_expr(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Constant) and type(node.value) is bool:
        return str(node.value).lower()
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return "(!" + lean_expr(node.operand) + ")"
    if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
        operator = " && " if isinstance(node.op, ast.And) else " || "
        return "(" + operator.join(map(lean_expr, node.values)) + ")"
    raise ValueError(f"Unsupported expression: {ast.dump(node)}")


def parse(text):
    return ast.parse(text, mode="eval").body


def lean_worlds(worlds):
    return "[" + ", ".join("(" + ", ".join(str(v).lower() for v in world) + ")" for world in worlds) + "]"


def lean_predicate(node):
    referenced = {part.id for part in ast.walk(node) if isinstance(part, ast.Name)}
    binders = ",".join(name if name in referenced else "_" for name in ATOMS)
    return f"(fun | ({binders}) => {lean_expr(node)})"


def build_cases():
    cases, checks = [], []
    for family, (description, fixed, original, target, variants) in FAMILIES.items():
        for variant, revised in zip(("original", *VARIANTS), (original, *variants)):
            premise = parse(f"({fixed}) and ({revised})")
            goal = parse(target)
            allowed = [w for w in WORLDS if evaluate(premise, dict(zip(ATOMS, w)))]
            counter = [w for w in allowed if not evaluate(goal, dict(zip(ATOMS, w)))]
            label = "inconsistent" if not allowed else "refuted" if counter else "preserved"
            lean_premise = lean_predicate(premise)
            lean_goal = lean_predicate(goal)
            checks += [
                f"example : KantTransfer.admissible {lean_premise} = {lean_worlds(allowed)} := by decide",
                f"example : KantTransfer.countermodels {lean_premise} {lean_goal} = {lean_worlds(counter)} := by decide",
            ]
            if variant == "original":
                if label != "preserved":
                    raise ValueError(f"Invalid baseline for {family}")
                continue
            cases.append({
                "family": family, "variant": variant, "description": description,
                "fixed": fixed, "original": original, "revised": revised, "target": target,
                "expected": label, "admissible": allowed, "countermodels": counter,
            })
    return cases, checks


def check_lean(lean, checks):
    source = (HERE / "A3ProofTransfer.lean").read_text(encoding="utf-8")
    subprocess.run([lean, "-DwarningAsError=true", "--stdin"],
                   input=source + "\n\n" + "\n\n".join(checks), text=True, check=True)


def run_case(model, arm, case):
    prompt = (
        f'{case["description"]}\nAll four variables are booleans. Use ordinary Boolean logic. '
        f'In every case assume {case["fixed"]}. The original proof used the additional '
        f'assumption {case["original"]} to establish {case["target"]}. '
        f'Replace only that additional assumption with {case["revised"]}. '
        'Classify the revised case. Use inconsistent if no assignment satisfies the '
        'assumptions, refuted if some allowed assignment falsifies the conclusion, '
        'or preserved if at least one is allowed and all satisfy the conclusion. ' + ARMS[arm]
    )
    raw = model_response(model, [{"role": "user", "content": prompt}])
    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = None
    answer = parsed.get("label") if isinstance(parsed, dict) else None
    world = parsed.get("world") if isinstance(parsed, dict) else None
    valid_world = isinstance(world, list) and len(world) == 4 and all(type(v) is bool for v in world)
    witness_ok = None
    if arm == "witness":
        if answer == "refuted":
            witness_ok = valid_world and tuple(world) in case["countermodels"]
        elif answer == "preserved":
            witness_ok = valid_world and tuple(world) in case["admissible"]
        elif answer == "inconsistent":
            witness_ok = world is None and isinstance(parsed, dict) and "world" in parsed
        else:
            witness_ok = False
    return {**case, "model": model, "arm": arm, "answer": answer,
            "witness_ok": witness_ok, "prompt": prompt, "response": raw}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new JSONL output file")
    parser.add_argument("--lean", default="lean")
    args = parser.parse_args()
    cases, checks = build_cases()
    check_lean(args.lean, checks)
    print(f"Lean checked {len(checks)} exact admissible and countermodel lists.", flush=True)
    arms = list(ARMS)
    with args.output.open("x", encoding="utf-8") as output:
        for model in MODELS:
            for index, case in enumerate(cases):
                offset = index % len(arms)
                for arm in arms[offset:] + arms[:offset]:
                    row = run_case(model, arm, case)
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    output.flush()
                    print(model, arm, row["family"], row["variant"], row["answer"], flush=True)


if __name__ == "__main__":
    main()
