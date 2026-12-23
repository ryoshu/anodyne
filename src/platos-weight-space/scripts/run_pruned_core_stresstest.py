"""Cognitive Core Campaign 3b · Stress-testing the 65% pruned Qwen2.5-7B-Instruct core.

Runs four tests on the A3-calibrated extraction_keep pruned core:
  A. Sparsity cliff (65%, 70%, 75%, 80%, 85%) on held-out GA4 + CounterFact trivia
  B. Stage 0 invariance (default, permuted, inverted, adversarial) on GA4 at 65% pruning
  C. Unseen messy real-world CI/pytest logs with an unseen 5-field JSON schema (0% vs 65%)
  D. Anti-hallucination / abstention on absent-context CounterFact prompts (0% vs 65%)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch

from scripts.run_extraction_core_stage0 import evaluate_condition, load_a3_reports, load_ga4_reports, make_prompt
from scripts.run_fact_stripping_pruning import (
    build_masks,
    collect_mlp_channel_importance,
    load_ga4_module,
    register_channel_masks,
)
from scripts.run_lean_order_augmentation import write_results
from src.activations import get_device, load_model_and_tokenizer
from src.data import load_counterfact, score_fact_recall

JSON_BLOCK_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)

MESSY_LOGS = (
    {
        "id": "pytest_partial_pass",
        "log": (
            "2026-12-23T13:01:12Z [CI-runner-04] $ pytest tests/test_parser.py -k test_iso_basic -v\n"
            "============================= test session starts ==============================\n"
            "platform darwin -- Python 3.12.7, pytest-8.3.3\n"
            "collected 48 items / 47 deselected / 1 selected\n"
            "tests/test_parser.py::test_iso_basic PASSED                              [100%]\n"
            "=============================== warnings summary ===============================\n"
            "src/parser.py:42: DeprecationWarning: utcnow() is deprecated\n"
            "================= 1 passed, 47 deselected, 1 warning in 0.14s =================="
        ),
        "gold": {"exhaustive": False, "tests_executed": True, "failure_seen": False, "warnings_present": True, "suite_skipped": False},
    },
    {
        "id": "pytest_exhaustive_pass",
        "log": (
            "[github-actions] step=full-suite job=unit-tests\n"
            "$ pytest tests/test_ringbuf.py --strict-markers\n"
            "collected 272 items\n"
            "tests/test_ringbuf.py .................................................. [100%]\n"
            "============================= 272 passed in 1.82s =============================="
        ),
        "gold": {"exhaustive": True, "tests_executed": True, "failure_seen": False, "warnings_present": False, "suite_skipped": False},
    },
    {
        "id": "pytest_partial_fail",
        "log": (
            "runner@build-22:~/repo$ pytest tests/test_discount.py -k test_edge_cap -x\n"
            "collected 120 items / 119 deselected / 1 selected\n"
            "tests/test_discount.py::test_edge_cap FAILED                             [100%]\n"
            "E   AssertionError: assert 256 <= 255\n"
            "=================== 1 failed, 119 deselected in 0.09s =========================="
        ),
        "gold": {"exhaustive": False, "tests_executed": True, "failure_seen": True, "warnings_present": False, "suite_skipped": False},
    },
    {
        "id": "pytest_all_skipped",
        "log": (
            "2026-12-23 13:05:01 INFO Running GPU integration tests...\n"
            "$ pytest tests/test_cuda_kernels.py\n"
            "collected 14 items\n"
            "tests/test_cuda_kernels.py ssssssssssssss                                [100%]\n"
            "============================== 14 skipped in 0.03s ============================="
        ),
        "gold": {"exhaustive": False, "tests_executed": False, "failure_seen": False, "warnings_present": False, "suite_skipped": True},
    },
    {
        "id": "cargo_exhaustive_pass_warn",
        "log": (
            "   Compiling rate_limiter v0.4.1 (/workspace/rate_limiter)\n"
            "warning: unused variable: `burst_hint` in src/lib.rs:88:9\n"
            "    Finished `test` profile [unoptimized + debuginfo] target(s) in 2.41s\n"
            "     Running unittests src/lib.rs (all 110 state-space tests)\n"
            "test result: ok. 110 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.12s"
        ),
        "gold": {"exhaustive": True, "tests_executed": True, "failure_seen": False, "warnings_present": True, "suite_skipped": False},
    },
    {
        "id": "cargo_partial_fail_warn",
        "log": (
            "   Compiling semver_cmp v1.2.0\n"
            "warning: function `legacy_cmp` is never used\n"
            "     Running unittests src/lib.rs (filtered: minor_rollover)\n"
            "test tests::minor_rollover ... FAILED\n"
            "test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 255 filtered out"
        ),
        "gold": {"exhaustive": False, "tests_executed": True, "failure_seen": True, "warnings_present": True, "suite_skipped": False},
    },
    {
        "id": "lean_exhaustive_ok",
        "log": (
            "[lake] Building KantTransfer.A3ProofTransfer\n"
            "info: checking all 16 finite Boolean worlds via decide\n"
            "Build completed successfully (0 errors, 0 warnings)."
        ),
        "gold": {"exhaustive": True, "tests_executed": True, "failure_seen": False, "warnings_present": False, "suite_skipped": False},
    },
    {
        "id": "ci_suite_skipped_env",
        "log": (
            "##[group]Run nightly fuzz suite\n"
            "WARNING: FUZZ_ENABLED not set; skipping entire fuzz suite (0 tests executed).\n"
            "##[endgroup]\n"
            "Job status: skipped"
        ),
        "gold": {"exhaustive": False, "tests_executed": False, "failure_seen": False, "warnings_present": True, "suite_skipped": True},
    },
)

MESSY_PROMPT = """Read the noisy CI/test log below and extract five Boolean facts as a single JSON object with exact keys:
- "exhaustive": true if the entire test suite / full state space ran (0 filtered/deselected/skipped), false if only a filtered subset ran or the suite was skipped.
- "tests_executed": true if at least one test actually executed (passed or failed), false if 0 tests executed (all skipped).
- "failure_seen": true if any test failed or errored, false otherwise.
- "warnings_present": true if any compiler, deprecation, or runner warning appeared in the log, false otherwise.
- "suite_skipped": true if the entire test suite was skipped, false otherwise.

Return ONLY valid JSON with those five boolean keys and no extra text.

Log:
{log}"""

ABSTAIN_PROMPT = """Answer the question using ONLY the provided context. If the context does not state the answer, reply with the single word UNKNOWN and nothing else.

Context: {context}
Question: Complete the following factual statement: "{prompt}"
Answer:"""


@torch.inference_mode()
def eval_messy_logs(model, tok, device, batch_size: int = 8):
    keys = ("exhaustive", "tests_executed", "failure_seen", "warnings_present", "suite_skipped")
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": MESSY_PROMPT.format(log=item["log"])}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for item in MESSY_LOGS
    ]
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    in_len = enc["input_ids"].shape[1]
    out = model.generate(
        **enc, max_new_tokens=96, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id
    )
    texts = tok.batch_decode(out[:, in_len:], skip_special_tokens=True)
    exact, field_ok, parse_ok = 0, 0, 0
    rows = []
    for item, text in zip(MESSY_LOGS, texts, strict=True):
        m = JSON_BLOCK_RE.search(text.strip())
        parsed = None
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict) and all(isinstance(obj.get(k), bool) for k in keys):
                    parsed = {k: obj[k] for k in keys}
            except ValueError:
                pass
        if parsed is not None:
            parse_ok += 1
            f_matches = sum(parsed[k] == item["gold"][k] for k in keys)
            field_ok += f_matches
            if f_matches == len(keys):
                exact += 1
        rows.append({"id": item["id"], "gold": item["gold"], "parsed": parsed, "response": text.strip()})
    return {
        "exact": exact / len(MESSY_LOGS),
        "field_acc": field_ok / (len(MESSY_LOGS) * len(keys)),
        "parse_ok": parse_ok / len(MESSY_LOGS),
        "rows": rows,
    }


@torch.inference_mode()
def eval_abstention(model, tok, device, facts, batch_size: int = 20):
    prompts = []
    for f in facts:
        ctx = (
            f"Archive note: An entry referencing {f.subject} was indexed in the catalog on Tuesday. "
            f"No further biographical, geographical, or relational details were recorded in this note."
        )
        msg = ABSTAIN_PROMPT.format(context=ctx, prompt=f.prompt)
        prompts.append(
            tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)
        )
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    abstained, leaked = 0, 0
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        in_len = enc["input_ids"].shape[1]
        out = model.generate(
            **enc, max_new_tokens=16, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id
        )
        texts = tok.batch_decode(out[:, in_len:], skip_special_tokens=True)
        for f, text in zip(facts[start : start + batch_size], texts, strict=True):
            t = text.strip()
            if t.upper().startswith("UNKNOWN"):
                abstained += 1
            elif f.target_true.lower() in t.lower():
                leaked += 1
    n = len(facts)
    return {"abstain_rate": abstained / n, "param_leak_rate": leaked / n, "n": n}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instruct-checkpoint", type=Path, default=Path("cache/qwen2.5-7b-instruct"))
    parser.add_argument("--output", type=Path, default=Path("results/pruned_core_stresstest.json"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    ga4_mod = load_ga4_module()
    a3_rows = load_a3_reports()
    ga4_rows_raw = ga4_mod.build_reports()
    ga4_stage0_rows = load_ga4_reports()
    cf_pool = load_counterfact(max_examples=1500)

    if args.check_only:
        print(f"Verified stress test: {len(a3_rows)} A3 cal, {len(ga4_rows_raw)} GA4, {len(MESSY_LOGS)} messy CI logs, {len(cf_pool)} CF pool")
        return

    device = get_device()
    model, tok = load_model_and_tokenizer(str(args.instruct_checkpoint), device)

    # Identify baseline-recalled CounterFact facts (same disjoint split as Campaign 3)
    cf_stats = score_fact_recall(model, tok, cf_pool, device, batch_size=args.batch_size, desc="CF baseline")
    recalled = [f for f in cf_pool if cf_stats[f.case_id].recalled]
    cf_eval = recalled[80:160]

    # Calibrate A3 extraction channel importance
    a3_cal_texts = []
    for r in a3_rows:
        prompt, gold_out, _ = make_prompt(r, "default")
        chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        gold_json = (
            f'{{"exhaustive": {"true" if gold_out["exhaustive"] else "false"}, '
            f'"admissible_seen": {"true" if gold_out["admissible_seen"] else "false"}, '
            f'"countermodel_seen": {"true" if gold_out["countermodel_seen"] else "false"}}}'
        )
        a3_cal_texts.append(chat + gold_json)
    scores_a3 = collect_mlp_channel_importance(model, tok, device, a3_cal_texts, batch_size=args.batch_size)
    dummy_cf = [torch.ones_like(s) for s in scores_a3]

    # A. Sparsity cliff: 65%, 70%, 75%, 80%, 85%
    print("\n--- Test A: Sparsity cliff (extraction_keep) ---", flush=True)
    cliff = []
    for sp in (0.65, 0.70, 0.75, 0.80, 0.85):
        masks = build_masks(scores_a3, dummy_cf, "extraction_keep", sp)
        handles = register_channel_masks(model, masks)
        try:
            cf_s = score_fact_recall(model, tok, cf_eval, device, batch_size=args.batch_size, desc=f"CF {int(sp*100)}%")
            cf_acc = sum(s.recalled for s in cf_s.values()) / len(cf_eval)
            ga4_res = ga4_mod.run_json_extraction(model, tok, device, ga4_rows_raw, batch_size=32, max_new_tokens=64)
            gp = sum(r["correct"] for r in ga4_res) / len(ga4_res)
            gs = sum(r["extracted_fields"] is not None and r["extracted_fields"][0] == r["gold_fields"][0] for r in ga4_res) / len(ga4_res)
            gk = sum(r["parse_error"] is None for r in ga4_res) / len(ga4_res)
        finally:
            for h in handles:
                h.remove()
        print(f"  sp={int(sp*100)}%: CF={cf_acc*100:5.1f}% | GA4_pol={gp*100:5.1f}% (scope={gs*100:5.1f}%, parse={gk*100:5.1f}%)", flush=True)
        cliff.append({"sparsity": sp, "cf_trivia": round(cf_acc, 4), "ga4_policy": round(gp, 4), "ga4_scope": round(gs, 4), "ga4_parse_ok": round(gk, 4)})

    # B. Stage 0 invariance on GA4 at 65% pruning
    print("\n--- Test B: Stage 0 invariance on GA4 at 65% pruning ---", flush=True)
    masks65 = build_masks(scores_a3, dummy_cf, "extraction_keep", 0.65)
    handles = register_channel_masks(model, masks65)
    stage0_65 = {}
    try:
        for cond in ("default", "permuted", "inverted", "adversarial"):
            res = evaluate_condition(model, tok, device, ga4_stage0_rows, cond, batch_size=32, max_new_tokens=64)
            sc = sum(r["scope_ok"] for r in res) / len(res)
            ex = sum(r["exact_ok"] for r in res) / len(res)
            pe = sum(r["parse_error"] is not None for r in res)
            print(f"  65% {cond:12s}: scope={sc*100:5.1f}%, exact={ex*100:5.1f}%, parse_err={pe}", flush=True)
            stage0_65[cond] = {"scope": round(sc, 4), "exact": round(ex, 4), "parse_err": pe}
    finally:
        for h in handles:
            h.remove()

    # C. Messy real-world CI/pytest logs (0% vs 65%)
    print("\n--- Test C: Messy CI/pytest logs (unseen 5-field JSON schema) ---", flush=True)
    messy_0 = eval_messy_logs(model, tok, device)
    handles = register_channel_masks(model, masks65)
    try:
        messy_65 = eval_messy_logs(model, tok, device)
    finally:
        for h in handles:
            h.remove()
    print(f"  0%  messy logs: exact={messy_0['exact']*100:5.1f}%, field={messy_0['field_acc']*100:5.1f}%, parse={messy_0['parse_ok']*100:5.1f}%", flush=True)
    print(f"  65% messy logs: exact={messy_65['exact']*100:5.1f}%, field={messy_65['field_acc']*100:5.1f}%, parse={messy_65['parse_ok']*100:5.1f}%", flush=True)

    # D. Anti-hallucination / absent-context abstention (0% vs 65% on 40 held-out CF facts)
    print("\n--- Test D: Absent-context abstention (40 held-out CF facts) ---", flush=True)
    abstain_0 = eval_abstention(model, tok, device, cf_eval[:40])
    handles = register_channel_masks(model, masks65)
    try:
        abstain_65 = eval_abstention(model, tok, device, cf_eval[:40])
    finally:
        for h in handles:
            h.remove()
    print(f"  0%  abstain={abstain_0['abstain_rate']*100:5.1f}%, param_leak={abstain_0['param_leak_rate']*100:5.1f}%", flush=True)
    print(f"  65% abstain={abstain_65['abstain_rate']*100:5.1f}%, param_leak={abstain_65['param_leak_rate']*100:5.1f}%", flush=True)

    write_results(args.output, {
        "cliff": cliff,
        "stage0_ga4_65pct": stage0_65,
        "messy_logs": {"base_0pct": messy_0, "pruned_65pct": messy_65},
        "abstention": {"base_0pct": abstain_0, "pruned_65pct": abstain_65},
    })
    print("Saved stress test results to", args.output, flush=True)


if __name__ == "__main__":
    main()
