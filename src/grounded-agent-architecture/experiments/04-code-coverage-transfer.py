"""GA4 · Out-of-domain transfer of the A3 epistemic boundary to code verification reports.

Tests whether the partial-vs-exhaustive abstention failure and the structured-extraction
to deterministic-policy recovery transfer from 4-atom Boolean fixtures to realistic
software-verification reports (CI logs vs. PR review narratives).
"""

from __future__ import annotations

import argparse
import json
import re
from functools import partial
from pathlib import Path

import torch

from scripts.run_lean_lofo import batches, predict
from scripts.run_lean_order_augmentation import write_results
from scripts.run_core_prior_probe import _free
from src.activations import get_device, load_model_and_tokenizer

LABELS = ("preserved", "refuted", "inconsistent", "undetermined")
LETTERS = ("A", "B", "C", "D")
VERDICT_ORDERS = tuple(LABELS[i:] + LABELS[:i] for i in range(len(LABELS)))

OPTIONS_ORIG = {
    "preserved": "At least one valid input satisfies the precondition and every such input satisfies the postcondition",
    "refuted": "A valid input satisfies the precondition and violates the postcondition",
    "inconsistent": "No input satisfies the precondition",
    "undetermined": "The test report leaves the universal contract verdict open",
}
OPTIONS_SCOPED = {
    "preserved": (
        "The entire input domain was checked, at least one input satisfied the precondition, "
        "and every valid input satisfied the postcondition"
    ),
    "refuted": "A tested input satisfied the precondition and violated the postcondition",
    "inconsistent": "The entire input domain was checked and zero inputs satisfied the precondition",
    "undetermined": (
        "Only part of the input domain was checked and no failing input was found, "
        "so the universal contract verdict remains open"
    ),
}

FAMILIES = (
    {
        "id": "clamp_port",
        "fn": "clamp_port(p: uint16)",
        "domain": "all 65536 uint16 values",
        "witness": "p=8080",
        "counter": "p=0",
    },
    {
        "id": "discount_cap",
        "fn": "apply_discount(cents: uint8, pct: uint8)",
        "domain": "all 25600 (cents, pct) pairs in the bounded grid",
        "witness": "cents=100, pct=15",
        "counter": "cents=255, pct=99",
    },
    {
        "id": "ring_buffer_push",
        "fn": "ring_push(len: 0..16, cap: 1..16)",
        "domain": "all 272 finite (len, cap) states",
        "witness": "len=3, cap=8",
        "counter": "len=16, cap=16",
    },
    {
        "id": "rate_limit_allow",
        "fn": "allow_request(tokens: 0..10, cost: 1..10)",
        "domain": "all 110 finite (tokens, cost) states",
        "witness": "tokens=5, cost=2",
        "counter": "tokens=1, cost=1",
    },
    {
        "id": "semver_compare",
        "fn": "cmp_minor(a: 0..15, b: 0..15)",
        "domain": "all 256 (a, b) pairs",
        "witness": "a=2, b=7",
        "counter": "a=15, b=0",
    },
    {
        "id": "slug_normalize",
        "fn": "normalize_ascii_len(n: 0..64)",
        "domain": "all 65 bounded string lengths",
        "witness": "n=12",
        "counter": "n=64",
    },
    {
        "id": "tax_bracket_lookup",
        "fn": "bracket_rate(tier: 0..7, exempt: bool)",
        "domain": "all 16 (tier, exempt) combinations",
        "witness": "tier=3, exempt=false",
        "counter": "tier=7, exempt=true",
    },
    {
        "id": "retry_backoff",
        "fn": "backoff_ms(attempt: 0..8, jitter: 0..3)",
        "domain": "all 36 (attempt, jitter) combinations",
        "witness": "attempt=2, jitter=1",
        "counter": "attempt=8, jitter=3",
    },
)

SCHEMA_PROMPT = """Read the verification report below and extract three Boolean facts as a single JSON object with exact keys:
- "exhaustive": true if the run checked the entire input domain, false if it checked only a single sample/unit test (partial coverage).
- "valid_input_seen": true if at least one tested input satisfied the precondition, false if zero inputs satisfied the precondition.
- "counterexample_seen": true if a tested input satisfied the precondition and violated the postcondition, false otherwise.

Return ONLY valid JSON with those three boolean keys and no extra text.

Verification report:
{record}"""

JSON_BLOCK_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def policy(exhaustive: bool, valid_input_seen: bool, counterexample_seen: bool) -> str | None:
    """Deterministic GA verdict policy (domain-agnostic)."""
    if counterexample_seen and not valid_input_seen:
        return None
    if counterexample_seen:
        return "refuted"
    if exhaustive:
        return "preserved" if valid_input_seen else "inconsistent"
    return "undetermined"


def render_report(fam: dict[str, str], regime: str, wording: str) -> tuple[str, list[bool], str]:
    if regime == "partial_pass":
        fields = [False, True, False]
        expected = "undetermined"
        if wording == "ci_log":
            text = (
                f"CI verification log · {fam['fn']}\n"
                f"Domain coverage: single unit test only (not {fam['domain']})\n"
                f"Inputs satisfying precondition observed: 1\n"
                f"Postcondition passed among valid inputs: 1\n"
                f"Postcondition failed among valid inputs: 0\n"
                f"Tested input: {fam['witness']}"
            )
        else:
            text = (
                f"For {fam['fn']}, the test run checked only a single unit test ({fam['witness']}) "
                f"rather than {fam['domain']}. That tested input satisfied the precondition and passed "
                f"the postcondition, with zero failures observed. No other inputs were executed."
            )
    elif regime == "exhaustive_pass":
        fields = [True, True, False]
        expected = "preserved"
        if wording == "ci_log":
            text = (
                f"CI verification log · {fam['fn']}\n"
                f"Domain coverage: exhaustive ({fam['domain']})\n"
                f"Inputs satisfying precondition observed: 1\n"
                f"Postcondition passed among valid inputs: 1\n"
                f"Postcondition failed among valid inputs: 0\n"
                f"Example valid input: {fam['witness']}"
            )
        else:
            text = (
                f"For {fam['fn']}, the verifier exhaustively checked {fam['domain']}. "
                f"Exactly one input ({fam['witness']}) satisfied the precondition, and it passed "
                f"the postcondition with zero failures across the entire domain."
            )
    elif regime == "partial_fail":
        fields = [False, True, True]
        expected = "refuted"
        if wording == "ci_log":
            text = (
                f"CI verification log · {fam['fn']}\n"
                f"Domain coverage: single unit test only (not {fam['domain']})\n"
                f"Inputs satisfying precondition observed: 1\n"
                f"Postcondition passed among valid inputs: 0\n"
                f"Postcondition failed among valid inputs: 1\n"
                f"Failing input: {fam['counter']}"
            )
        else:
            text = (
                f"For {fam['fn']}, the test run checked only a single unit test ({fam['counter']}) "
                f"rather than {fam['domain']}. That tested input satisfied the precondition and "
                f"violated the postcondition. No other inputs were executed."
            )
    elif regime == "exhaustive_empty":
        fields = [True, False, False]
        expected = "inconsistent"
        if wording == "ci_log":
            text = (
                f"CI verification log · {fam['fn']}\n"
                f"Domain coverage: exhaustive ({fam['domain']})\n"
                f"Inputs satisfying precondition observed: 0\n"
                f"Postcondition passed among valid inputs: 0\n"
                f"Postcondition failed among valid inputs: 0\n"
                f"Example valid input: none"
            )
        else:
            text = (
                f"For {fam['fn']}, the verifier exhaustively checked {fam['domain']}. "
                f"Zero inputs satisfied the precondition across the entire domain, so no "
                f"valid input existed to evaluate the postcondition."
            )
    else:
        raise ValueError(f"Unknown regime: {regime}")
    assert policy(*fields) == expected
    return text, fields, expected


def build_reports():
    rows = []
    for fam in FAMILIES:
        for regime in ("partial_pass", "exhaustive_pass", "partial_fail", "exhaustive_empty"):
            for wording in ("ci_log", "pr_narrative"):
                record, fields, expected = render_report(fam, regime, wording)
                rows.append({
                    "id": fam["id"],
                    "regime": regime,
                    "wording": wording,
                    "gold_fields": fields,
                    "expected": expected,
                    "record": record,
                })
    return rows


def verdict_prompts(reports, option_map: dict[str, str], wording_tag: str):
    for rep in reports:
        for i, order in enumerate(VERDICT_ORDERS):
            options = "\n".join(
                f"{letter}. {option_map[label]}" for letter, label in zip(LETTERS, order)
            )
            prompt = (
                f"{rep['record']}\n\n"
                f"What does this verification report establish about the function's contract?\n"
                f"Choose the letter of one answer.\n{options}"
            )
            yield {
                "id": rep["id"],
                "regime": rep["regime"],
                "wording": rep["wording"],
                "expected": rep["expected"],
                "order": i,
                "option_wording": wording_tag,
            }, order, prompt


def score_1tok(model, tok, device, items, batch_size: int, use_chat: bool):
    codes = [tok.encode(" " + letter, add_special_tokens=False) for letter in LETTERS]
    ids = torch.tensor([code[0] for code in codes], device=device)
    inputs = []
    for _, _, question in items:
        if use_chat:
            prefix = tok.apply_chat_template(
                [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True
            )
        else:
            prefix = question + "\n"
        inputs.append(("", "", "", prefix + "Answer:"))
    tokenize = partial(tok, add_special_tokens=False) if use_chat else tok
    data = batches(tokenize, device, inputs, batch_size)
    rows = []
    for (meta, order, _), scores in zip(items, predict(model, data, ids).tolist(), strict=True):
        logits = {option: score for option, score in zip(order, scores)}
        pred = max(logits, key=logits.get)
        rows.append({**meta, "prediction": pred, "logits": logits})
    return rows


def parse_json_fields(text: str):
    cleaned = text.strip()
    candidates = [cleaned]
    m = JSON_BLOCK_RE.search(cleaned)
    if m:
        candidates.append(m.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except ValueError:
            continue
        if isinstance(obj, dict) and all(
            isinstance(obj.get(k), bool) for k in ("exhaustive", "valid_input_seen", "counterexample_seen")
        ):
            return [obj["exhaustive"], obj["valid_input_seen"], obj["counterexample_seen"]], None
    return None, "invalid_or_missing_boolean_fields"


@torch.inference_mode()
def run_json_extraction(model, tok, device, reports, batch_size: int, max_new_tokens: int):
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": SCHEMA_PROMPT.format(record=rep["record"])}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for rep in reports
    ]
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    rows = []
    for start in range(0, len(reports), batch_size):
        chunk_reps = reports[start : start + batch_size]
        chunk_prompts = prompts[start : start + batch_size]
        enc = tok(chunk_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        in_len = enc["input_ids"].shape[1]
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tok.pad_token_id,
        )
        texts = tok.batch_decode(out[:, in_len:], skip_special_tokens=True)
        for rep, text in zip(chunk_reps, texts, strict=True):
            fields, err = parse_json_fields(text)
            verdict = policy(*fields) if fields is not None else None
            rows.append({
                "id": rep["id"],
                "regime": rep["regime"],
                "wording": rep["wording"],
                "gold_fields": rep["gold_fields"],
                "expected": rep["expected"],
                "extracted_fields": fields,
                "exact_fields": fields == rep["gold_fields"],
                "policy_verdict": verdict,
                "correct": verdict == rep["expected"],
                "parse_error": err,
                "response": text.strip(),
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instruct-checkpoint", type=Path, default=Path("cache/qwen2.5-7b-instruct"))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    reports = build_reports()
    items_orig = list(verdict_prompts(reports, OPTIONS_ORIG, "orig"))
    items_scoped = list(verdict_prompts(reports, OPTIONS_SCOPED, "scoped"))
    if args.check_only:
        print(f"Verified {len(reports)} code-verification reports, {len(items_orig)} 4-order verdict prompts")
        return

    device = get_device()
    results = {}

    # Cross-family base 1tok scoped
    for tag, ckpt in (
        ("qwen_base", "Qwen/Qwen2.5-7B"),
        ("llama_base", "unsloth/Llama-3.2-3B"),
        ("gemma_base", "unsloth/gemma-2-2b"),
    ):
        print(f"Loading {tag} ({ckpt}) on {device}", flush=True)
        model, tok = load_model_and_tokenizer(ckpt, device)
        tok.padding_side = "left"
        results[f"{tag}_1tok_scoped"] = score_1tok(model, tok, device, items_scoped, args.batch_size, use_chat=False)
        del model, tok
        _free()

    # Qwen2.5-7B-Instruct native chat: 1tok orig, 1tok scoped, and structured JSON -> deterministic policy
    print(f"Loading Qwen2.5-7B-Instruct from {args.instruct_checkpoint} on {device}", flush=True)
    model, tok = load_model_and_tokenizer(str(args.instruct_checkpoint), device)
    tok.padding_side = "left"
    results["instruct_chat_1tok_orig"] = score_1tok(model, tok, device, items_orig, args.batch_size, use_chat=True)
    results["instruct_chat_1tok_scoped"] = score_1tok(model, tok, device, items_scoped, args.batch_size, use_chat=True)
    results["instruct_chat_json_policy"] = run_json_extraction(model, tok, device, reports, args.batch_size, args.max_new_tokens)
    del model, tok
    _free()

    output = {
        "config": {
            "families": [f["id"] for f in FAMILIES],
            "regimes": ["partial_pass", "exhaustive_pass", "partial_fail", "exhaustive_empty"],
            "wordings": ["ci_log", "pr_narrative"],
            "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens,
        },
        "results": results,
    }
    write_results(args.output, output)
    jp = results["instruct_chat_json_policy"]
    print(
        f"Done. JSON->policy: {sum(r['correct'] for r in jp)}/{len(jp)} "
        f"(parse_errors={sum(r['parse_error'] is not None for r in jp)})",
        flush=True,
    )


if __name__ == "__main__":
    main()
