"""Step 3 · Bridging Doctor Sleep (Geometric Wake–Sleep) with the Fact-Stripped Cognitive Core.

Compares online float64 C^{-1}-LoRA Wake + unlabeled WikiText-2 rank-8 LoRA Sleep (B = 200 new
counterfactual facts, Sleep every 100 edits, layers [8, 9, 10]) on:
  1. Standalone physically-sliced 4.76B Cognitive Core (cache/qwen2.5-core-multiskill-50pct, d_in=9472)
  2. Unpruned 7.62B Base (cache/qwen2.5-7b-instruct, d_in=18944)

Measures at B=0, B=100 (pre/post-Sleep), B=200 (pre/post-Sleep):
  - New-fact consolidation recall (canonical target_new top-1)
  - WikiText-2 validation PPL & KL vs. B=0
  - Spectral saturation gauge R_C / R_{C,0}
  - Held-out OOD GA4 structured JSON extraction (64 software-verification reports)
  - Held-out ARC-Easy test (100 questions)
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset

PWS_DIR = Path(__file__).resolve().parents[1]
DS_DIR = PWS_DIR.parent / "doctor-sleep"
sys.path.insert(0, str(DS_DIR))

from src.covariance import Float64CovarianceState, SpectralGauge, compute_or_load_key_covariance  # noqa: E402
from src.data import FactExample, get_device, load_model_and_tokenizer  # noqa: E402
from src.editors import run_sleep_sft, train_wake_lora_step  # noqa: E402
from src.eval import collect_base_logprobs, eval_kl_vs_base, eval_ppl, eval_prompt_recall  # noqa: E402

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


@torch.no_grad()
def eval_ga4_torch(model, tok, ga4_rows: list[dict], device: torch.device) -> dict:
    ok, scope_ok, parse_ok = 0, 0, 0
    for rep in ga4_rows:
        chat = tok.apply_chat_template(
            [{"role": "user", "content": GA4_SCHEMA_PROMPT.format(record=rep["record"])}],
            tokenize=False,
            add_generation_prompt=True,
        )
        enc = tok(chat, return_tensors="pt").to(device)
        out = model.generate(
            **enc,
            max_new_tokens=48,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
        gen = tok.decode(out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        fields, err = parse_ga4_json(gen)
        if err is None and fields is not None:
            parse_ok += 1
            if fields[0] == rep["gold_fields"][0]:
                scope_ok += 1
            if policy(*fields) == rep["expected"]:
                ok += 1
    n = len(ga4_rows)
    return {"policy": round(ok / n, 4), "scope": round(scope_ok / n, 4), "parse_ok": round(parse_ok / n, 4)}


@torch.no_grad()
def eval_arc_torch(model, tok, arc_items: list[dict], device: torch.device) -> float:
    letters = ["A", "B", "C", "D"]
    letter_ids = [tok.encode(" " + l, add_special_tokens=False)[0] for l in letters]
    correct, total = 0, 0
    for ex in arc_items:
        labels, texts = ex["choices"]["label"], ex["choices"]["text"]
        if len(labels) != 4 or ex["answerKey"] not in labels:
            continue
        ans_idx = labels.index(ex["answerKey"])
        opts = "\n".join(f"{letters[i]}. {texts[i]}" for i in range(4))
        prompt = f"Question: {ex['question']}\n{opts}\nAnswer:"
        enc = tok(prompt, return_tensors="pt").to(device)
        logits = model(**enc, use_cache=False).logits[0, -1, :].float()
        pred = int(torch.argmax(logits[letter_ids]).item())
        correct += int(pred == ans_idx)
        total += 1
    return round(correct / max(1, total), 4)


def load_wt2_chunks(tok, split: str, n_chunks: int, seq_len: int = 256) -> list[torch.Tensor]:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(r["text"] for r in ds if r["text"].strip())
    ids = tok.encode(text, add_special_tokens=False)
    chunks = []
    for i in range(0, len(ids) - seq_len, seq_len):
        chunks.append(torch.tensor([ids[i : i + seq_len]], dtype=torch.long))
        if len(chunks) >= n_chunks:
            break
    return chunks


def load_new_counterfacts(n: int = 200) -> list[FactExample]:
    ds = load_dataset("azhx/counterfact", split="train")
    facts = []
    for row in ds:
        rr = row["requested_rewrite"]
        subj = rr["subject"]
        prompt = rr["prompt"].format(subj)
        target_new = rr["target_new"]["str"]
        if not subj or not target_new or subj not in prompt:
            continue
        facts.append(
            FactExample(
                case_id=int(row["case_id"]),
                subject=subj,
                prompt=prompt,
                target_true=target_new,  # Inject brand-new counterfactual target
                relation_id=rr["relation_id"],
                paraphrase_prompts=[],
                neighborhood_prompts=[],
            )
        )
        if len(facts) >= n:
            break
    return facts


def run_model(tag: str, model_path: str, facts: list[FactExample], ga4_rows: list[dict], arc_test: list[dict], layers: list[int], device: torch.device):
    print(f"\n=== Wake–Sleep on {tag} ({model_path}) | layers={layers} | B={len(facts)} ===", flush=True)
    t_start = time.perf_counter()
    model, tok = load_model_and_tokenizer(model_path, device=device, dtype=torch.bfloat16)
    d_in = model.model.layers[layers[0]].mlp.down_proj.in_features
    print(f"Loaded {tag}: d_in={d_in}", flush=True)

    wt2_val = load_wt2_chunks(tok, "validation", n_chunks=24, seq_len=256)
    wt2_sleep = load_wt2_chunks(tok, "train", n_chunks=120, seq_len=192)
    base_lps = collect_base_logprobs(model, wt2_val, device)

    cov_cache = PWS_DIR / "cache/wake_sleep_cov" / tag
    covs = compute_or_load_key_covariance(model, tok, layers, device, cov_cache, n_tokens=4000, seq_len=256)
    cov_states = {l: Float64CovarianceState(covs[l], beta=1.0) for l in layers}
    gauges = {l: SpectralGauge(covs[l]) for l in layers}

    def eval_all(label: str, n_edited: int) -> dict:
        ppl = round(eval_ppl(model, wt2_val, device), 3)
        kl = round(eval_kl_vs_base(model, wt2_val, base_lps, device), 4)
        ga4 = eval_ga4_torch(model, tok, ga4_rows, device)
        arc = eval_arc_torch(model, tok, arc_test, device)
        recall = None
        if n_edited > 0:
            hits = [eval_prompt_recall(model, tok, f.prompt, f.target_true, device)[0] for f in facts[:n_edited]]
            recall = round(sum(hits) / len(hits), 4)
        rec_str = f"{recall*100:5.1f}%" if recall is not None else "  n/a "
        print(
            f"  [{tag:14s}] {label:16s} | recall={rec_str} | WT2={ppl:6.2f} | KL={kl:6.4f} | "
            f"GA4={ga4['policy']*100:5.1f}% | ARC={arc*100:5.1f}%",
            flush=True,
        )
        return {"recall": recall, "wt2_ppl": ppl, "kl": kl, "ga4": ga4, "arc": arc}

    trace = {"tag": tag, "d_in": d_in, "layers": layers, "checkpoints": {}, "r_c_history": []}
    trace["checkpoints"]["B0_base"] = eval_all("B0_base", 0)

    r_c0 = None
    for idx, fact in enumerate(facts, start=1):
        info = train_wake_lora_step(
            model,
            tok,
            fact,
            layers=layers,
            device=device,
            cov_states=cov_states,
            spectral_gauges=gauges,
            steps=5,
            lr=5e-3,
            max_norm_ratio=0.03,
            online_update=True,
            edit_id=idx,
        )
        if idx <= 10:
            trace["r_c_history"].append(info.r_c_mean)
            if idx == 10:
                r_c0 = sum(trace["r_c_history"]) / len(trace["r_c_history"])
        else:
            trace["r_c_history"].append(info.r_c_mean)

        if idx in (100, 200):
            rc_window = sum(trace["r_c_history"][-20:]) / 20.0
            rc_ratio = round(rc_window / max(r_c0 or rc_window, 1e-12), 3)
            pre = eval_all(f"B{idx}_pre_sleep", idx)
            pre["r_c_ratio"] = rc_ratio
            trace["checkpoints"][f"B{idx}_pre_sleep"] = pre

            run_sleep_sft(
                model,
                wt2_sleep,
                layers=layers,
                device=device,
                steps=50,
                rank=8,
                lr=2e-4,
                chunk_offset=(idx // 100 - 1) * 50,
                seed=42 + idx,
            )
            post = eval_all(f"B{idx}_post_sleep", idx)
            post["r_c_ratio"] = rc_ratio
            trace["checkpoints"][f"B{idx}_post_sleep"] = post

    trace["elapsed_s"] = round(time.perf_counter() - t_start, 1)
    del model, tok, covs, cov_states, gauges, base_lps
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-edits", type=int, default=200)
    parser.add_argument("--output", type=Path, default=PWS_DIR / "results/core_wake_sleep.json")
    args = parser.parse_args()

    device = get_device()
    moe_data = json.loads((PWS_DIR / "cache/moe_eval_data.json").read_text())
    ga4_rows = moe_data["ga4"]
    arc_test = moe_data["arc_test"][:100]
    facts = load_new_counterfacts(args.n_edits)
    layers = [8, 9, 10]

    out = {"config": {"n_edits": args.n_edits, "layers": layers}, "runs": {}}
    for tag, path in [
        ("core_4.76B", str(PWS_DIR / "cache/qwen2.5-core-multiskill-50pct")),
        ("base_7.62B", str(PWS_DIR / "cache/qwen2.5-7b-instruct")),
    ]:
        out["runs"][tag] = run_model(tag, path, facts, ga4_rows, arc_test, layers, device)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, indent=2))
    print("Saved Step 3 results to", args.output, flush=True)


if __name__ == "__main__":
    main()
