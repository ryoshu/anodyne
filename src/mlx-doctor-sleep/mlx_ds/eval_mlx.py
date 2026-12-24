"""Unified MLX evaluator: WT2 PPL, KL vs. B0, fact recall, GA4 (64), ARC-Easy (100), tok/s."""

from __future__ import annotations

import json
import math
import re
import time
from typing import Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
from mlx_lm.sample_utils import make_sampler
import numpy as np

from .adapters import TierRouter, first_target_token_id

JSON_BLOCK_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)
GA4_SCHEMA_PROMPT = """Read the verification report below and extract three Boolean facts as a single JSON object with exact keys:
- "exhaustive": true if the run checked the entire input domain, false if it checked only a single sample/unit test (partial coverage).
- "valid_input_seen": true if at least one tested input satisfied the precondition, false if zero inputs satisfied the precondition.
- "counterexample_seen": true if a tested input satisfied the precondition and violated the postcondition, false otherwise.

Return ONLY valid JSON with those three boolean keys and no extra text.

Verification report:
{record}"""


def policy(exhaustive: bool, valid_input_seen: bool, counterexample_seen: bool) -> str | None:
    if counterexample_seen and not valid_input_seen:
        return None
    if counterexample_seen:
        return "refuted"
    if exhaustive:
        return "preserved" if valid_input_seen else "inconsistent"
    return "undetermined"


def parse_ga4_json(text: str):
    cleaned = text.strip()
    cands = [cleaned]
    m = JSON_BLOCK_RE.search(cleaned)
    if m:
        cands.append(m.group(0))
    for cand in cands:
        try:
            obj = json.loads(cand)
        except ValueError:
            continue
        if isinstance(obj, dict) and all(
            isinstance(obj.get(k), bool) for k in ("exhaustive", "valid_input_seen", "counterexample_seen")
        ):
            return [obj["exhaustive"], obj["valid_input_seen"], obj["counterexample_seen"]], None
    return None, "invalid_json"


def format_chat(tokenizer, user_text: str) -> str:
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
        )


def eval_ppl(model, chunks: Sequence[list[int]], router: TierRouter | None = None) -> float:
    nll_sum, tok_sum = 0.0, 0
    for ids in chunks:
        if router is not None:
            router.reset_prompt()
        inp = mx.array([ids])
        logits = model(inp)[:, :-1, :].astype(mx.float32)
        targets = inp[:, 1:]
        loss = nn.losses.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
        mx.eval(loss)
        nll_sum += float(loss.item())
        tok_sum += len(ids) - 1
    return math.exp(min(nll_sum / max(tok_sum, 1), 20.0))


def collect_base_logprobs(model, chunks: Sequence[list[int]], router: TierRouter | None = None) -> list[np.ndarray]:
    base_lps = []
    for ids in chunks:
        if router is not None:
            router.reset_prompt()
        inp = mx.array([ids])
        logits = model(inp)[0, :-1, :].astype(mx.float32)
        lps = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        mx.eval(lps)
        base_lps.append(np.array(lps.astype(mx.float16)))
    return base_lps


def eval_kl_vs_base(model, chunks: Sequence[list[int]], base_lps: Sequence[np.ndarray], router: TierRouter | None = None) -> float:
    kl_sum, tok_sum = 0.0, 0
    for ids, lp0_f16 in zip(chunks, base_lps, strict=True):
        if router is not None:
            router.reset_prompt()
        inp = mx.array([ids])
        logits = model(inp)[0, :-1, :].astype(mx.float32)
        lps = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        mx.eval(lps)
        lp1 = np.array(lps)
        lp0 = lp0_f16.astype(np.float32)
        p0 = np.exp(lp0)
        kl = float(np.sum(p0 * (lp0 - lp1)))
        kl_sum += kl
        tok_sum += lp0.shape[0]
    return kl_sum / max(tok_sum, 1)


def eval_fact_recall(model, tokenizer, facts: Sequence[tuple[str, str]], router: TierRouter | None = None) -> float:
    hits = 0
    for prompt, target_str in facts:
        if router is not None:
            router.reset_prompt()
        ids = tokenizer.encode(prompt)
        tid = first_target_token_id(tokenizer, target_str)
        logits = model(mx.array([ids]))[0, -1, :]
        pred = int(mx.argmax(logits).item())
        hits += int(pred == tid)
    return round(hits / max(len(facts), 1), 4)


def eval_ga4(model, tokenizer, ga4_rows: Sequence[dict], router: TierRouter | None = None) -> dict:
    sampler = make_sampler(temp=0.0)
    ok, scope_ok, parse_ok = 0, 0, 0
    for rep in ga4_rows:
        if router is not None:
            router.reset_prompt()
        chat = format_chat(tokenizer, GA4_SCHEMA_PROMPT.format(record=rep["record"]))
        txt = mlx_lm.generate(model, tokenizer, prompt=chat, max_tokens=64, sampler=sampler, verbose=False)
        fields, err = parse_ga4_json(txt)
        if err is None and fields is not None:
            parse_ok += 1
            if fields[0] == rep["gold_fields"][0]:
                scope_ok += 1
            if policy(*fields) == rep["expected"]:
                ok += 1
    n = len(ga4_rows)
    return {"policy": round(ok / n, 4), "scope": round(scope_ok / n, 4), "parse_ok": round(parse_ok / n, 4)}


def eval_arc(model, tokenizer, arc_items: Sequence[dict], router: TierRouter | None = None) -> float:
    letters = ["A", "B", "C", "D"]
    letter_ids = mx.array([tokenizer.encode(" " + l, add_special_tokens=False)[0] for l in letters])
    ok, total = 0, 0
    for ex in arc_items:
        labels, texts = ex["choices"]["label"], ex["choices"]["text"]
        if len(labels) != 4 or ex["answerKey"] not in labels:
            continue
        if router is not None:
            router.reset_prompt()
        ans_idx = labels.index(ex["answerKey"])
        opts = "\n".join(f"{letters[i]}. {texts[i]}" for i in range(4))
        ids = tokenizer.encode(f"Question: {ex['question']}\n{opts}\nAnswer:")
        logits = model(mx.array([ids]))[0, -1, :]
        pred = int(mx.argmax(logits[letter_ids]).item())
        ok += int(pred == ans_idx)
        total += 1
    return round(ok / max(total, 1), 4)


def bench_tps(model, tokenizer, router: TierRouter | None = None, max_tokens: int = 128) -> float:
    chat = format_chat(tokenizer, "Explain in two paragraphs why a single passing unit test cannot prove universal correctness.")
    sampler = make_sampler(temp=0.0)
    if router is not None:
        router.reset_prompt()
    _ = mlx_lm.generate(model, tokenizer, prompt=chat, max_tokens=16, sampler=sampler, verbose=False)
    if router is not None:
        router.reset_prompt()
    t0 = time.perf_counter()
    out = mlx_lm.generate(model, tokenizer, prompt=chat, max_tokens=max_tokens, sampler=sampler, verbose=False)
    dt = time.perf_counter() - t0
    return round(len(tokenizer.encode(out)) / max(dt, 1e-6), 1)
