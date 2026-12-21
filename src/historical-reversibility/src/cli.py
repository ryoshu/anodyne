"""Command-line entry points for the four experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import tempfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch

from .covariance import clear_device_cache, compute_or_load_key_covariance
from .data import build_streams, first_target_token_id, load_arc_easy, load_c4_splits
from .data import load_counterfact, load_gate_stream, load_wikitext_chunks
from .eval import encode
from .experiment import PairedExperiment, save_json


def parser(mode):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="unsloth/gemma-2-2b" if mode == "gemma" else "unsloth/Llama-3.2-3B")
    p.add_argument("--model-revision")
    p.add_argument("--counterfact-revision")
    p.add_argument("--wikitext-revision")
    p.add_argument("--c4-revision")
    p.add_argument("--arc-revision")
    p.add_argument("--device", default="auto")
    p.add_argument("--output", type=Path, default=Path("results"))
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--scratch", type=Path)
    p.add_argument("--cov-cache", type=Path, help="Explicitly reuse verified WikiText covariance tensors.")
    p.add_argument("--c4-cache", type=Path, help="Use a tokenized C4 stream saved as train and val lists.")
    p.add_argument("--wake-cap", type=float, default=0.03,
                   help="Maximum Wake write norm as a fraction of the base layer norm.")
    p.add_argument("--save-write-directions", action="store_true",
                   help="Save the leading singular vectors of proposed rank-one Wake writes.")
    p.add_argument("--seed", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--a", type=int, default=100)
    p.add_argument("--b", type=int, default=400)
    p.add_argument("--layers", type=int, nargs="+", default=[6, 7, 8, 9, 10])
    p.add_argument("--horizons", type=int, nargs="+", default=[100, 400, 1000])
    p.add_argument("--wake-steps", type=int, default=5)
    p.add_argument("--sleep-steps", type=int, default=50)
    p.add_argument("--sleep-every", type=int, default=200)
    p.add_argument("--cov-tokens", type=int, default=10000)
    p.add_argument("--text-chunks", type=int, default=64)
    p.add_argument("--arc-questions", type=int, default=200)
    p.add_argument("--overlap-fraction", type=float, default=0.25)
    p.add_argument("--stream-attempt-facts", type=int)
    if mode in ("mechanism", "horizon"):
        p.add_argument("--cohorts-from", type=Path, metavar="FACTORIAL_DIR",
                       help="Reuse ordered Part 1 disjoint FP32 cohorts. Horizon runs extend B as needed.")
    if mode == "mechanism":
        diagnostic = p.add_mutually_exclusive_group()
        diagnostic.add_argument("--sensitivity-only", action="store_true",
                                help="Train B twice with a small perturbation to the first Wake initialization.")
        diagnostic.add_argument("--realized-first-write", type=float, metavar="FRACTION",
                                help="Train retain-only controls with a matched relative first-write perturbation.")
        diagnostic.add_argument("--base-only", action="store_true", help="Evaluate the full unedited panel.")
        diagnostic.add_argument("--save-b-generations", action="store_true",
                                help="Record prompt-only B generations before and after deletion and on retain-only.")
        p.add_argument("--perturbation", type=float, default=1e-5,
                       help="Relative L2 perturbation of the first B adapter's initial right factor.")
        p.add_argument("--sensitivity-repeats", type=int, default=3,
                       help="Number of independent directions per seed for --realized-first-write.")
    p.add_argument("--min-effect", type=float, help="Prespecified minimum primary KL excess in nats.")
    p.add_argument("--num-tolerance", type=float, help="Prespecified numerical KL tolerance in nats.")
    p.add_argument("--condition", nargs="+", help="Run selected named conditions.")
    p.add_argument("--spectral", action=argparse.BooleanOptionalAction, default=mode in ("horizon", "gemma"))
    p.add_argument("--calibration-only", action="store_true", help="Run rollback pilots without the main audit.")
    p.add_argument("--smoke", action="store_true", help="Use a small synthetic fixture without downloads.")
    return p


def configurations(mode, layers):
    if mode == "factorial":
        return {f"{split}_{precision}": (split, precision, layers, "late", False, False, False)
                for split in ("disjoint", "overlapping") for precision in ("bf16_fp16", "fp32")}
    return {
        "wake_online": ("disjoint", "fp32", layers, "late", False, False, False),
        "early_downdate": ("disjoint", "fp32", layers, "early", False, False, False),
        "wake_static": ("disjoint", "fp32", layers, "static", False, False, True),
        "frozen_inputs": ("disjoint", "fp32", layers, "static", False, True, True),
        "frozen_install_inputs": ("disjoint", "fp32", layers, "static", False, "install_only", True),
        "single_layer_static": ("disjoint", "fp32", layers[:1], "static", False, False, True),
        "interleaved_sleep": ("disjoint", "fp32", layers, "late", True, False, False),
    }


def alternate_covariances(model, layers, chunks, device):
    cov = {layer: torch.zeros((model.model.layers[layer].mlp.down_proj.in_features,) * 2, dtype=torch.float64)
           for layer in layers}
    counts = dict.fromkeys(layers, 0)
    handles = []

    def capture(layer, x):
        x = x.detach().cpu().float().flatten(0, 1).double()
        cov[layer].addmm_(x.T, x)
        counts[layer] += len(x)

    for layer in layers:
        module = model.model.layers[layer].mlp.down_proj
        handles.append(module.register_forward_pre_hook(
            lambda _module, args, layer=layer: capture(layer, args[0])))
    try:
        with torch.no_grad():
            for ids in chunks:
                model(input_ids=ids.to(device), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
        clear_device_cache(device)
    return {layer: value.div_(max(counts[layer], 1)).float() for layer, value in cov.items()}


SPECTRAL_C4_CHUNKS = 80


def c4_budget(mode, text_chunks, horizons, sleep_every, sleep_steps, spectral):
    """Compute C4 chunk counts for (val, spectral, sleep, recovery)."""
    mode_has_sleep = mode in ("mechanism", "horizon", "gemma")
    mode_has_recovery = mode in ("horizon", "gemma")
    n_val = text_chunks
    n_spectral = SPECTRAL_C4_CHUNKS if (spectral or mode_has_sleep or mode_has_recovery) else 0
    n_sleep = (1 + max(horizons) // sleep_every) * sleep_steps if (mode_has_sleep or mode_has_recovery) else 0
    n_recovery = sleep_steps if mode_has_recovery else 0
    return n_val, n_spectral, n_sleep, n_recovery


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def content_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def prepare(mode, args, horizons):
    if args.smoke:
        from .smoke import fixture
        return fixture(args)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.model_revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.model_revision, dtype=args.dtype).to(args.device).eval()
    resolved_model = getattr(model.config, "_commit_hash", None) or tokenizer.init_kwargs.get("_commit_hash")
    if not resolved_model and args.model_revision and len(args.model_revision) == 40:
        resolved_model = args.model_revision if all(c in "0123456789abcdefABCDEF" for c in args.model_revision) else None
    args.resolved_model_revision = resolved_model
    facts = load_counterfact(max_examples=args.stream_attempt_facts, revision=args.counterfact_revision)
    n_val, n_spectral, n_sleep, n_recovery = c4_budget(
        mode, args.text_chunks, horizons, args.sleep_every, args.sleep_steps, args.spectral)
    c4 = load_c4_splits(
        tokenizer, n_val=n_val, n_spectral=n_spectral, n_sleep=n_sleep, n_recovery=n_recovery,
        revision=args.c4_revision, cache_path=args.c4_cache)
    wiki = load_wikitext_chunks(tokenizer, "validation", args.text_chunks, revision=args.wikitext_revision) if args.text_chunks else []
    cache_key = hashlib.sha256(json.dumps([
        args.model, resolved_model, args.model_revision,
        args.wikitext_revision, args.cov_tokens, str(args.dtype),
    ]).encode()).hexdigest()[:16]
    local_cov = args.cache / cache_key
    cov = compute_or_load_key_covariance(model, tokenizer, args.layers, args.device,
                                         local_cov, args.cov_cache,
                                         args.cov_tokens, revision=args.wikitext_revision)
    for layer, matrix in cov.items():
        dimension = model.model.layers[layer].mlp.down_proj.in_features
        if matrix.shape != (dimension, dimension) or not torch.isfinite(matrix).all():
            raise ValueError(f"Invalid cached covariance for layer {layer}")
    secondary = alternate_covariances(model, args.layers, c4["spectral"], args.device) if args.spectral else {}
    text = {name: chunks for name, chunks in (("WT2", wiki), ("C4", c4["val"])) if chunks}
    arc = load_arc_easy(args.arc_questions, revision=args.arc_revision) if args.arc_questions else []
    cov_sources = {}
    for layer in cov:
        source = local_cov / f"cov_layer_{layer}.pt"
        external = not source.is_file() and args.cov_cache is not None
        if external:
            source = args.cov_cache / source.name
        cov_sources[layer] = {"path": str(source.resolve()), "sha256": file_sha256(source),
                              "external_cache": external}
        sidecar = source.with_suffix(".json")
        if sidecar.is_file() and not external:
            cov_sources[layer]["calibration"] = json.loads(sidecar.read_text())
    args.inputs = {
        "counterfact": {"revision": args.counterfact_revision,
                        "facts_sha256": content_sha256([asdict(fact) for fact in facts])},
        "wikitext": {"revision": args.wikitext_revision,
                     "evaluation_tokens_sha256": content_sha256([ids.tolist() for ids in wiki])},
        "c4": {"revision": args.c4_revision, "chunks": {name: len(chunks) for name, chunks in c4.items()},
               "split_sha256": {name: content_sha256([ids.tolist() for ids in chunks])
                                for name, chunks in c4.items()}},
        "arc": {"revision": args.arc_revision,
                "questions_sha256": content_sha256([asdict(question) for question in arc])},
        "covariances": cov_sources,
    }
    if args.c4_cache is not None:
        args.inputs["c4"].update(path=str(args.c4_cache.resolve()), sha256=file_sha256(args.c4_cache))
    if args.spectral:
        spectrum_key = content_sha256([
            {layer: row["sha256"] for layer, row in cov_sources.items()},
            args.inputs["c4"]["split_sha256"]["spectral"],
            resolved_model, str(args.dtype),
        ])[:16]
        args.spectrum_cache = args.cache / f"spectra-{spectrum_key}"
    save_json(args.output / "input_provenance.json", {
        "model": args.model, "resolved_model_revision": resolved_model, "inputs": args.inputs,
    })
    return model, tokenizer, facts, cov, secondary, text, c4["sleep"], c4["recovery"], arc


def primary(result, horizon):
    return result["horizons"][horizon]["post_deletion"]["A_paraphrase"]["kl"]


def numerical_floor(result):
    return max(control["behavior"]["A_paraphrase"]["kl"] for control in result["calibration"].values())


def gate(values, tolerance, minimum):
    if not values or tolerance is None or minimum is None:
        return "thresholds_unset"
    if all(floor <= tolerance and observed - tolerance >= minimum and observed > tolerance
           for observed, floor in values):
        return "passed"
    return "inconclusive"


def main(mode):
    p = parser(mode)
    args = p.parse_args()
    sensitivity = getattr(args, "sensitivity_only", False)
    realized_first_write = getattr(args, "realized_first_write", None)
    base_only = getattr(args, "base_only", False)
    if args.smoke:
        args.a, args.b, args.horizons, args.layers = 2, 3, [1, 3], [0, 1]
        args.wake_steps, args.sleep_steps, args.sleep_every = 1, 1, 2
        args.seed = args.seed[:1]
        torch.set_num_threads(1)
    if args.calibration_only and mode != "factorial":
        p.error("--calibration-only is supported by the factorial runner")
    if (min(args.a, args.b, args.wake_steps, args.sleep_steps, args.sleep_every, *args.horizons) < 1
            or min(args.layers) < 0 or len(set(args.layers)) != len(args.layers)
            or not 0 < args.overlap_fraction <= 1 or not 0 < args.wake_cap <= 1
            or any(v is not None and v < 0 for v in (args.num_tolerance, args.min_effect))):
        p.error("invalid cohort size, step count, layer list, overlap fraction, or threshold")
    args.device = torch.device(
        ("cpu" if args.smoke else "mps" if torch.backends.mps.is_available()
         else "cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    args.dtype = torch.bfloat16
    specs = configurations(mode, args.layers)
    defaults = ["wake_online", "interleaved_sleep"] if mode in ("horizon", "gemma") else [
        name for name in specs if name != "frozen_install_inputs"]
    names = args.condition or defaults
    if sensitivity or base_only or realized_first_write is not None:
        if args.condition and args.condition != ["wake_online"]:
            p.error("diagnostic runs use the Wake-only configuration")
        if sensitivity and not 0 < args.perturbation < 1:
            p.error("--perturbation must be between zero and one")
        if realized_first_write is not None and (not 0 < realized_first_write < 1 or args.sensitivity_repeats < 1):
            p.error("--realized-first-write must be between zero and one and --sensitivity-repeats must be positive")
        names = ["wake_online"]
    if mode == "factorial" and args.calibration_only and not args.condition:
        names = [name for name in names if name.startswith("disjoint_")]
    if unknown := set(names).difference(specs):
        p.error(f"unknown condition: {sorted(unknown)}")
    recovery = mode in ("horizon", "gemma")
    horizon = sorted(set(args.horizons)) if mode == "horizon" else [args.b]
    model, tokenizer, facts, cov, secondary, text, sleep, recovery_sleep, arc = prepare(mode, args, horizon)
    mode_has_overlap = any(spec[0] == "overlapping" for spec in specs.values())
    difficulty = {}
    if not args.smoke and mode_has_overlap:
        # Score a deterministic candidate pool once and match on base target log probability.
        with torch.no_grad():
            pad = tokenizer.pad_token_id
            if pad is None:
                pad = tokenizer.eos_token_id
            if pad is None:
                pad = 0
            for start in range(0, len(facts), 8):
                batch = facts[start:start + 8]
                encoded = [encode(tokenizer, fact.prompt).squeeze(0).flip(0) for fact in batch]
                inputs = torch.nn.utils.rnn.pad_sequence(
                    encoded, batch_first=True, padding_value=pad).flip(1).to(args.device)
                lengths = torch.tensor([len(ids) for ids in encoded], device=args.device)
                mask = torch.arange(inputs.shape[1], device=args.device) >= (
                    inputs.shape[1] - lengths[:, None])
                position = (mask.long().cumsum(-1) - 1).clamp_min(0)
                scores = model(input_ids=inputs, attention_mask=mask, position_ids=position,
                               use_cache=False).logits[:, -1].float().log_softmax(-1)
                targets = [first_target_token_id(tokenizer, fact.target_true) for fact in batch]
                values = scores[torch.arange(len(batch), device=args.device), targets].tolist()
                difficulty.update((fact.case_id, value) for fact, value in zip(batch, values))
        clear_device_cache(args.device)
    if args.scratch is not None:
        args.scratch.mkdir(parents=True, exist_ok=True)
    provenance = {key: str(value) if isinstance(value, (Path, torch.device, torch.dtype)) else value
                  for key, value in vars(args).items()}
    provenance["resolved_model_revision"] = getattr(args, "resolved_model_revision",
                                                  getattr(model.config, "_commit_hash", None))
    cohort_dir = getattr(args, "cohorts_from", None)
    saved_streams = {}
    if cohort_dir is not None:
        try:
            for seed in args.seed:
                source = cohort_dir / f"{seed}_disjoint_fp32.json"
                saved_streams[seed] = load_gate_stream(
                    source, facts, tokenizer, seed, args.a, args.b,
                    provenance["resolved_model_revision"] or args.model_revision,
                    retained_count=max(horizon))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            p.error(f"could not load Part 1 cohorts: {exc}")
    gate_values = []
    for seed in list(args.seed):
        args.seed = seed
        streams = saved_streams.get(seed)
        if streams is None:
            streams = build_streams(facts, tokenizer, args.a, max(horizon), seed, args.overlap_fraction,
                                    require_overlap=mode_has_overlap, difficulty=difficulty)
        for name in names:
            split, precision, layers, constraint, interleaved, frozen, measure_inputs = specs[name]
            retained = getattr(streams, split)
            print(f"{mode}: seed {seed}, {name}", flush=True)
            with tempfile.TemporaryDirectory(prefix="historical-", dir=args.scratch) as temporary:
                experiment = PairedExperiment(args, model, tokenizer, cov, layers, (streams.expired, retained),
                                              precision, Path(temporary), text, sleep, arc, secondary,
                                              recovery_chunks=recovery_sleep)
                try:
                    if sensitivity:
                        result = experiment.sensitivity(args.perturbation)
                    elif realized_first_write is not None:
                        result = experiment.calibrated_sensitivity(realized_first_write, args.sensitivity_repeats)
                    elif base_only:
                        result = {"base": evaluate(experiment.editor, experiment.probes(len(retained)),
                                                   tokenizer=tokenizer)}
                    elif args.calibration_only:
                        experiment.initialize_states()
                        replay = []
                        experiment.wake_cohort(retained, "B", True, replay, compress=False)
                        result = {"calibration": {"a_only": experiment.calibrate(),
                                                  "frozen_b": experiment.calibrate(replay)}}
                        replay.clear()
                    else:
                        run_calibration = mode == "factorial" or (mode in ("horizon", "gemma") and not interleaved)
                        result = experiment.run(
                            horizon, constraint, interleaved, frozen, measure_inputs, recovery,
                            calibration=run_calibration, spectral=args.spectral,
                            retained_panel_size=min(100, min(horizon)) if mode == "horizon" else None)
                finally:
                    experiment.reset()
                    experiment.editor.close()
            a_tokens = {first_target_token_id(tokenizer, f.target_true) for f in streams.expired}
            retained_logps = [difficulty[f.case_id] for f in retained if f.case_id in difficulty]
            condition = "sensitivity_floor" if sensitivity else "base_panel" if base_only else name
            if realized_first_write is not None:
                condition = "calibrated_sensitivity"
            result["design"] = {"condition": condition, "seed": seed, "precision": precision, "layers": layers,
                                "expired_ids": [f.case_id for f in streams.expired],
                                "retained_ids": [f.case_id for f in retained],
                                "overlap": sum(first_target_token_id(tokenizer, f.target_true) in a_tokens
                                               for f in retained) / len(retained),
                                "relation_counts": dict(sorted(Counter(f.relation_id for f in retained).items())),
                                "base_target_logp_available": bool(difficulty),
                                "mean_base_target_logp": statistics.mean(retained_logps) if retained_logps else None,
                                "config": provenance}
            if cohort_dir is not None:
                result["design"]["cohort_source"] = str((cohort_dir / f"{seed}_disjoint_fp32.json").resolve())
            if mode == "factorial" and "calibration" in result:
                result["numerical_floor_kl"] = numerical_floor(result)
                if name == "disjoint_fp32" and not args.calibration_only:
                    gate_values.append((primary(result, max(horizon)), result["numerical_floor_kl"]))
            if experiment.write_directions:
                direction_path = args.output / mode / f"{seed}_{condition}_directions.pt"
                direction_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(experiment.write_directions, direction_path)
                result["design"]["wake_directions"] = direction_path.name
            save_json(args.output / mode / f"{seed}_{condition}.json", result)
    if gate_values:
        save_json(args.output / mode / "gate.json", {
            "status": gate(gate_values, args.num_tolerance, args.min_effect),
            "prespecified_numerical_tolerance": args.num_tolerance,
            "prespecified_minimum_excess": args.min_effect,
            "observed_kl_and_measured_control": gate_values,
            "excess_over_control": [observed - floor for observed, floor in gate_values],
            "excess_over_tolerance": (
                [observed - args.num_tolerance for observed, _ in gate_values]
                if args.num_tolerance is not None else None
            ),
        })
