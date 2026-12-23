"""Kant A3 12 · Readout, option-wording, and cross-family controls."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
from functools import partial
from pathlib import Path

import torch

from scripts.run_lean_order_augmentation import MODEL, write_results
from src.activations import get_device, load_model_and_tokenizer

HERE = Path(__file__).resolve().parent
LETTERS = ("A", "B", "C", "D")
GOLD_TRIPLES = (
    ((False, True, False), "undetermined"),
    ((True, True, False), "preserved"),
    ((False, True, True), "refuted"),
    ((True, False, False), "inconsistent"),
)
SCOPED_OPTIONS = {
    "preserved": (
        "All 16 possible assignments were checked, at least one satisfied the assumptions, "
        "and every admissible assignment satisfied the conclusion"
    ),
    "refuted": "An inspected assignment satisfied the assumptions and falsified the conclusion",
    "inconsistent": "All 16 possible assignments were checked and none satisfied the assumptions",
    "undetermined": (
        "Fewer than all 16 assignments were checked and no countermodel was found, "
        "so the universal verdict remains open"
    ),
}
CROSS_FAMILY_MODELS = {
    "qwen_base": MODEL,
    "llama_base": "unsloth/Llama-3.2-3B",
    "gemma_base": "unsloth/gemma-2-2b",
}
ANSWER_RE = re.compile(r"Final answer\s*:\s*([A-D])\b", re.IGNORECASE)
FALLBACK_RE = re.compile(r"\b([A-D])\b")


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gold_triple_items(scope, handoff, option_map: dict[str, str], wording_tag: str):
    for fields, expected in GOLD_TRIPLES:
        evidence = "\n".join(
            f"{handoff.FIELD_LABELS[field]}: {'yes' if value else 'no'}"
            for field, value in zip(handoff.FIELDS, fields, strict=True)
        )
        for i, order in enumerate(scope.VERDICT_ORDERS):
            options = "\n".join(
                f"{letter}. {option_map[label]}" for letter, label in zip(LETTERS, order)
            )
            prompt = (
                f"Recorded evidence\n{evidence}\n\n"
                f"What does the recorded evidence establish?\n"
                f"Choose the letter of one answer.\n{options}"
            )
            yield {
                "fields": list(fields),
                "expected": expected,
                "order": i,
                "option_wording": wording_tag,
            }, order, prompt


def scoped_report_verdict_items(scope, witnesses, option_map: dict[str, str], wording_tag: str):
    for trial, order, prompt in scope.trials(witnesses):
        if trial["task"] != "verdict":
            continue
        head = prompt.split("\nChoose the letter of one answer.\n", 1)[0]
        options = "\n".join(
            f"{letter}. {option_map[label]}" for letter, label in zip(LETTERS, order)
        )
        new_prompt = f"{head}\nChoose the letter of one answer.\n{options}"
        yield {**trial, "option_wording": wording_tag}, order, new_prompt


def select_subset_witnesses(witnesses, max_confirming: int):
    return {
        "confirming": witnesses["confirming"][:max_confirming],
        "countermodel": list(witnesses["countermodel"]),
    }


def parse_letter(text: str, valid_letters: tuple[str, ...]) -> tuple[str | None, str]:
    matches = ANSWER_RE.findall(text)
    if matches:
        letter = matches[-1].upper()
        if letter in valid_letters:
            return letter, "final_answer"
    # Fallback: last standalone valid letter on the final non-empty line
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        m = re.match(r"^(?:Answer\s*:\s*)?([A-D])(?:[.)\s]|$)", lines[-1], re.IGNORECASE)
        if m and m.group(1).upper() in valid_letters:
            return m.group(1).upper(), "last_line"
    all_letters = [c.upper() for c in FALLBACK_RE.findall(text) if c.upper() in valid_letters]
    if len(all_letters) == 1:
        return all_letters[0], "single_letter"
    return None, "unparsed"


@torch.inference_mode()
def generate_chat_variant(model, tok, device, items, batch_size: int, max_new_tokens: int, valid_letters: tuple[str, ...]):
    suffix = (
        "\n\nBriefly check the evidence against each option in 1-3 short sentences, "
        f"then end with a line of the exact form: Final answer: <{'/'.join(valid_letters)}>"
    )
    prompts = []
    for _, _, question in items:
        messages = [{"role": "user", "content": question + suffix}]
        prompts.append(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

    rows = []
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    for start in range(0, len(items), batch_size):
        chunk_items = items[start : start + batch_size]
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
        gen_texts = tok.batch_decode(out[:, in_len:], skip_special_tokens=True)
        for (meta, order, _), text in zip(chunk_items, gen_texts, strict=True):
            letter, parse_mode = parse_letter(text, valid_letters)
            if letter is not None:
                pred = order[valid_letters.index(letter)]
            else:
                pred = None
            rows.append({
                **meta,
                "prediction": pred,
                "letter": letter,
                "parse_mode": parse_mode,
                "response": text.strip(),
            })
    return rows


def run(args, scope, handoff, reference, reference_hash):
    witnesses = reference["witnesses"]
    subset_witnesses = select_subset_witnesses(witnesses, args.max_confirming)
    subset_reports = handoff.report_items(scope, subset_witnesses)
    subset_extract = list(handoff.extraction_items(scope, subset_reports, subset_witnesses))

    config = {
        "reference_config": reference["config"],
        "batch_size": args.batch_size,
        "max_confirming_gen": args.max_confirming,
        "scoped_options": SCOPED_OPTIONS,
        "cross_family_models": CROSS_FAMILY_MODELS,
    }
    output = {"config": config, "reference_sha256": reference_hash, "results": {}}
    if args.output.exists():
        saved = json.loads(args.output.read_text())
        if saved.get("reference_sha256") == reference_hash:
            output = saved

    device = get_device()
    results = output["results"]

    # 1. Cross-family 1-token gold-triple check (Qwen base, Llama-3.2-3B, Gemma-2-2b)
    gold_orig = list(gold_triple_items(scope, handoff, scope.OPTIONS, "orig"))
    gold_scoped = list(gold_triple_items(scope, handoff, SCOPED_OPTIONS, "scoped"))

    for tag, checkpoint in CROSS_FAMILY_MODELS.items():
        key = f"gold_1tok_{tag}"
        if key in results:
            continue
        print(f"Loading {tag} ({checkpoint}) on {device}", flush=True)
        model, tok = load_model_and_tokenizer(checkpoint, device)
        tok.padding_side = "left"
        res_orig = scope.score_variant(model, tok, device, gold_orig, args.batch_size, "base")
        res_scoped = scope.score_variant(model, tok, device, gold_scoped, args.batch_size, "base")
        extra = {}
        if tag == "qwen_base":
            rep_scoped = list(scoped_report_verdict_items(scope, witnesses, SCOPED_OPTIONS, "scoped"))
            extra["report_1tok_scoped"] = scope.score_variant(model, tok, device, rep_scoped, args.batch_size, "base")
        results[key] = {"orig": res_orig, "scoped": res_scoped, **extra}
        write_results(args.output, output)
        del model, tok
        scope._free()

    # 2. Qwen2.5-7B-Instruct controls: 1tok vs gen, orig vs scoped, + gen extraction
    instruct_key = "qwen_instruct_controls"
    if instruct_key not in results:
        print(f"Loading Qwen2.5-7B-Instruct from {args.instruct_checkpoint} on {device}", flush=True)
        model, tok = load_model_and_tokenizer(str(args.instruct_checkpoint), device)
        tok.padding_side = "left"
        rec = {}

        # 2a. Gold triple: 1tok orig/scoped and gen orig/scoped (native chat)
        rec["gold_1tok_orig_chat"] = scope.score_variant(model, tok, device, gold_orig, args.batch_size, "instruct_chat")
        rec["gold_1tok_scoped_chat"] = scope.score_variant(model, tok, device, gold_scoped, args.batch_size, "instruct_chat")
        print("  running gen on gold triples (orig + scoped)...", flush=True)
        rec["gold_gen_orig_chat"] = generate_chat_variant(model, tok, device, gold_orig, args.batch_size, 140, LETTERS)
        rec["gold_gen_scoped_chat"] = generate_chat_variant(model, tok, device, gold_scoped, args.batch_size, 140, LETTERS)

        # 2b. Full 200-prompt report-only verdict under 1tok_scoped (plain + chat)
        rep_scoped_full = list(scoped_report_verdict_items(scope, witnesses, SCOPED_OPTIONS, "scoped"))
        rec["report_1tok_scoped_plain"] = scope.score_variant(model, tok, device, rep_scoped_full, args.batch_size, "instruct_plain")
        rec["report_1tok_scoped_chat"] = scope.score_variant(model, tok, device, rep_scoped_full, args.batch_size, "instruct_chat")

        # 2c. Report-only verdict under gen (orig + scoped) on subset (30 reports x 4 orders = 120 each)
        rep_orig_sub = list(scoped_report_verdict_items(scope, subset_witnesses, scope.OPTIONS, "orig"))
        rep_scoped_sub = list(scoped_report_verdict_items(scope, subset_witnesses, SCOPED_OPTIONS, "scoped"))
        print(f"  running gen on {len(rep_orig_sub)} report-only verdicts (orig)...", flush=True)
        rec["report_gen_orig_chat"] = generate_chat_variant(model, tok, device, rep_orig_sub, args.batch_size, 140, LETTERS)
        print(f"  running gen on {len(rep_scoped_sub)} report-only verdicts (scoped)...", flush=True)
        rec["report_gen_scoped_chat"] = generate_chat_variant(model, tok, device, rep_scoped_sub, args.batch_size, 140, LETTERS)

        # 2d. Extraction under gen on subset (30 reports x 3 fields x 2 orders = 180)
        print(f"  running gen on {len(subset_extract)} extraction prompts...", flush=True)
        gen_ext = generate_chat_variant(model, tok, device, subset_extract, args.batch_size, 96, ("A", "B"))
        rec["extraction_gen_chat"] = gen_ext
        # Assemble deterministic policy handoffs from gen extraction
        valid_ext = [row for row in gen_ext if row["prediction"] in ("yes", "no")]
        if len(valid_ext) == len(gen_ext):
            rec["handoffs_gen_chat"] = list(handoff.handoffs(subset_reports, gen_ext))
        else:
            rec["handoffs_gen_chat_parse_errors"] = len(gen_ext) - len(valid_ext)

        results[instruct_key] = rec
        write_results(args.output, output)
        del model, tok
        scope._free()

    print("Done. Saved to", args.output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=HERE / "09-scope-verdict.json")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    parser.add_argument("--instruct-checkpoint", type=Path, default=Path("cache/qwen2.5-7b-instruct"))
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-confirming", type=int, default=5)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    scope = load_module("kant_scope_verdict", "09-scope-verdict.py")
    handoff = load_module("kant_evidence_handoff", "11-evidence-handoff.py")
    raw = args.reference.read_bytes()
    reference = json.loads(raw)
    subset_witnesses = select_subset_witnesses(reference["witnesses"], args.max_confirming)
    subset_reports = handoff.report_items(scope, subset_witnesses)
    subset_extract = list(handoff.extraction_items(scope, subset_reports, subset_witnesses))
    if args.check_only:
        print(
            f"Verified inputs: {len(reference['witnesses']['confirming'])} confirming, "
            f"{len(reference['witnesses']['countermodel'])} countermodels; "
            f"gen subset: {len(subset_reports)} reports, {len(subset_extract)} extraction prompts"
        )
        return
    run(args, scope, handoff, reference, hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
