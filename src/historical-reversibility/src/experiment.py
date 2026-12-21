"""Sequential paired experiments with disk-backed checkpoints and probe references."""

from __future__ import annotations

import hashlib
import json
import math
import resource
import shutil
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from .covariance import Float64CovarianceState, clear_device_cache, spectral_profile
from .editors import Editor, Update
from .eval import encode, evaluate, generate_b_answers, make_probes, summarize_subset


def seed_for(seed, phase, index, fact=0):
    key = f"{seed}:{phase}:{index}:{fact}".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=4).digest(), "big")


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
    try:
        pending.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


class PairedExperiment:
    def __init__(self, args, model, tokenizer, covariances, layers, streams, precision,
                 work, text, sleep_chunks, questions, secondary_covariances=None, recovery_chunks=None):
        self.args = args
        self.tokenizer = tokenizer
        self.work = work
        self.layers = layers
        self.expired, self.retained = streams
        self.text, self.sleep_chunks, self.questions = text, sleep_chunks, questions
        self.recovery_chunks = sleep_chunks if recovery_chunks is None else recovery_chunks
        self.secondary_covariances = secondary_covariances or {}
        self.editor = Editor(model, layers, args.device, args.dtype, precision, covariances,
                             wake_cap=getattr(args, "wake_cap", 0.03))
        self.wake_writes = {}
        self.write_directions = {}
        self.record_directions = getattr(args, "save_write_directions", False)
        self.snapshot("base")

    def path(self, name, layer):
        return self.work / name / f"{layer}.pt"

    def save_layer(self, name, layer, tensor):
        path = self.path(name, layer)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(tensor.detach().cpu(), path)

    def snapshot(self, name):
        for layer, module in self.editor.modules.items():
            self.save_layer(name, layer, module.weight)

    @torch.no_grad()
    def restore(self, name):
        for layer, module in self.editor.modules.items():
            module.weight.copy_(load(self.path(name, layer)))

    def probes(self, horizon, small=False):
        return make_probes(self.tokenizer, self.expired, self.retained[:horizon],
                           {} if small else self.text, [] if small else self.questions)

    def reset(self):
        self.restore("base")
        for state in self.editor.states.values():
            state.release()
        self.editor.states.clear()
        clear_device_cache(self.args.device)

    def initialize_states(self):
        for state in self.editor.states.values():
            state.release()
        self.editor.states.clear()
        for layer in self.layers:
            cov = self.editor.covariances[layer]
            path = self.path("p0", layer)
            state = Float64CovarianceState(
                cov, track_keys=True, p_inv_init=load(path) if path.exists() else None)
            if not path.exists():
                self.save_layer("p0", layer, state.p_inv)
            self.editor.states[layer] = state

    def remove_a_constraints(self, early=False):
        result = {}
        for layer, state in self.editor.states.items():
            report = state.downdate_by_ids(range(-len(self.expired), 0))
            row = {"removed": report.downdated_ids, "skipped": report.skipped_guard_ids}
            if early:
                initial = load(self.path("p0", layer))
                row["relative_to_initial"] = float((state.p_inv - initial).norm() / initial.norm())
            result[layer] = row
        return result

    def record_wake(self, arm, fact, updates):
        self.wake_writes.setdefault(arm, []).append({
            "case_id": fact.case_id, "clip_scale": {layer: update.scale for layer, update in updates.items()},
        })
        if self.record_directions:
            self.write_directions.setdefault(arm, []).append({
                "case_id": fact.case_id,
                "layers": {layer: {
                    "left": torch.nn.functional.normalize(update.left.flatten(), dim=0),
                    "right": torch.nn.functional.normalize(update.right.flatten(), dim=0),
                } for layer, update in updates.items()},
            })

    def clip_summary(self):
        summary = {}
        for arm, rows in self.wake_writes.items():
            scales = [scale for row in rows for scale in row["clip_scale"].values()]
            clipped = sum(scale < 1.0 for scale in scales)
            summary[arm] = {"layer_writes": len(scales), "clipped": clipped,
                            "fraction_clipped": clipped / len(scales)}
        return summary

    def layer_spectrum(self, layer, basis):
        covariances = self.editor.covariances if basis == "wikitext" else self.secondary_covariances
        cache_dir = getattr(self.args, "spectrum_cache", None)
        if cache_dir is None:
            return torch.linalg.eigh(covariances[layer])
        path = cache_dir / f"{basis}_{layer}.pt"
        if path.is_file():
            return load(path)
        spectrum = tuple(torch.linalg.eigh(covariances[layer]))
        cache_dir.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache_dir, delete=False) as stream:
            pending = Path(stream.name)
        try:
            torch.save(spectrum, pending)
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
        return spectrum

    def wake_cohort(self, facts, phase, online, traces=None, compress=True, proposal_name=None,
                    *, record_as=None, perturbation=0.0, first_snapshot=None, first_adjustment=None):
        raw_updates = [] if proposal_name is not None else None
        for index, fact in enumerate(facts, start=phase == "B"):
            update = self.editor.wake(
                self.tokenizer, fact, self.args.wake_steps, seed_for(self.args.seed, phase, index, fact.case_id),
                index - len(facts) if phase == "A" else index, online,
                perturbation=perturbation if index == 1 and phase == "B" else 0.0)
            if index == 1:
                if first_adjustment is not None:
                    first_adjustment(update)
                if first_snapshot is not None:
                    self.snapshot(first_snapshot)
            if record_as is not None:
                self.record_wake(record_as, fact, update)
            if traces is not None:
                traces.append({layer: item.compressed() for layer, item in update.items()} if compress else update)
            if raw_updates is not None:
                raw_updates.append(update)
            if (index + 1) % 50 == 0:
                clear_device_cache(self.args.device)
        if proposal_name is not None:
            for layer in self.layers:
                left = torch.cat([u[layer].left.double() * u[layer].scale for u in raw_updates], dim=1)
                right = torch.cat([u[layer].right.double() for u in raw_updates], dim=0)
                self.save_layer(proposal_name, layer, left @ right)
                del left, right
            raw_updates.clear()

    def trace_accounting(self, traces, proposal_name):
        totals = {name: 0.0 for name in (
            "proposal", "stored_trace", "actual", "trace_storage_error",
            "merge_arithmetic_error", "trace_vs_actual_error")}
        layers = {}
        for layer in self.layers:
            proposal = load(self.path(proposal_name, layer)).double()
            left = torch.cat([trace[layer].left.float() for trace in traces], dim=1)
            right = torch.cat([trace[layer].right.float() for trace in traces], dim=0)
            stored = (left @ right).double()
            actual = load(self.path("installed", layer)).double() - load(self.path("base", layer)).double()
            norms = {
                "proposal": float(proposal.norm()),
                "stored_trace": float(stored.norm()),
                "actual": float(actual.norm()),
                "trace_storage_error": float((stored - proposal).norm()),
                "merge_arithmetic_error": float((actual - proposal).norm()),
                "trace_vs_actual_error": float((stored - actual).norm()),
            }
            for name, val in norms.items():
                totals[name] += val**2
            layers[layer] = {
                **norms,
                "relative_trace_storage_error": norms["trace_storage_error"] / norms["proposal"] if norms["proposal"] else None,
                "relative_merge_arithmetic_error": norms["merge_arithmetic_error"] / norms["proposal"] if norms["proposal"] else None,
                "relative_trace_vs_actual_error": norms["trace_vs_actual_error"] / norms["actual"] if norms["actual"] else None,
            }
            del proposal, left, right, stored, actual
        agg = {name: math.sqrt(val) for name, val in totals.items()}
        return {
            "norms": agg,
            "relative_trace_storage_error": agg["trace_storage_error"] / agg["proposal"] if agg["proposal"] else None,
            "relative_merge_arithmetic_error": agg["merge_arithmetic_error"] / agg["proposal"] if agg["proposal"] else None,
            "relative_trace_vs_actual_error": agg["trace_vs_actual_error"] / agg["actual"] if agg["actual"] else None,
            "layers": layers,
        }

    def sleep(self, arm, index, account=True, recovery=False):
        pool = self.recovery_chunks if recovery else self.sleep_chunks
        # Recovery controls for the corpus across horizons. Its index is the
        # retained edit count, which keys the initialization independently of run order.
        offset = 0 if recovery else index * self.args.sleep_steps
        end = offset + self.args.sleep_steps
        if end > len(pool):
            kind = "recovery" if recovery else "sleep"
            raise ValueError(f"Insufficient {kind} chunks: needed [{offset}:{end}], have {len(pool)}")
        chunks = pool[offset:end]
        if account:
            self.snapshot("before_sleep")
        phase = "recovery" if recovery else "sleep"
        updates = self.editor.sleep(chunks, self.args.sleep_steps, seed_for(self.args.seed, phase, index))
        diagnostics = {}
        if account:
            for layer, module in self.editor.modules.items():
                difference = module.weight.detach().cpu().double() - load(
                    self.path("before_sleep", layer)).double()
                path = self.path(arm + "_sleep", layer)
                prior_sleep = load(path) if path.exists() else 0
                original = load(self.path("base", layer)).double()
                cumulative_wake = load(self.path("before_sleep", layer)).double() - original - prior_sleep
                reference_a = (load(self.path("installed", layer)).double() - original
                               if arm == "install" else None)
                raw = updates[layer].dense().double()

                def signed_cosine(left, right):
                    if right is None:
                        return None
                    norm = float(left.norm() * right.norm())
                    return float((left * right).sum()) / norm if norm else None

                diagnostics[layer] = {
                    "raw_norm": float(raw.norm()),
                    "realized_norm": float(difference.norm()),
                    "raw_cosine_to_cumulative_wake": signed_cosine(raw, cumulative_wake),
                    "raw_cosine_to_A": signed_cosine(raw, reference_a),
                    "realized_cosine_to_cumulative_wake": signed_cosine(difference, cumulative_wake),
                    "realized_cosine_to_A": signed_cosine(difference, reference_a),
                }
                self.save_layer(arm + "_sleep", layer, difference + prior_sleep)
        return diagnostics

    def delete(self, traces, before, trace_only=False):
        if self.editor.precision == "bf16_fp16" and not trace_only:
            self.editor.subtract_trace(traces)
            return
        with torch.no_grad():
            for layer, module in self.editor.modules.items():
                installed = load(self.path("installed", layer)).double()
                original = load(self.path("base", layer)).double()
                if trace_only:
                    left = torch.cat([trace[layer].left.float() for trace in traces], dim=1)
                    right = torch.cat([trace[layer].right.float() for trace in traces], dim=0)
                    delta = (left @ right).double()
                else:
                    delta = installed - original
                expected = load(self.path(before, layer)).double() - delta
                module.weight.copy_(expected.to(dtype=module.weight.dtype))

    def residuals(self, retain, before, interleaved, spectral, calibration=False):
        if spectral and not calibration:
            for state in self.editor.states.values():
                state.drop_device_cache()
            clear_device_cache(self.args.device)
        totals = {name: 0.0 for name in (
            "endpoint", "wake", "sleep", "arithmetic", "retain_wake", "install_wake", "a")}
        rows = {}
        dot, install_dot = 0.0, 0.0
        for layer, module in self.editor.modules.items():
            base = load(self.path("base", layer)).double()
            a = load(self.path("installed", layer)).double() - base
            target = load(self.path(retain, layer)).double()
            pre = load(self.path(before, layer)).double()
            post = module.weight.detach().cpu().double()
            row = {"endpoint": post - target, "arithmetic": post - (pre - a), "a": a}
            if interleaved:
                sleep_a = load(self.path("install_sleep", layer))
                sleep_b = load(self.path("retain_sleep", layer))
                row["sleep"] = sleep_a - sleep_b
                row["retain_wake"] = target - base - sleep_b
            else:
                row["sleep"] = torch.zeros_like(a)
                row["retain_wake"] = target - base
            row["wake"] = row["endpoint"] - row["arithmetic"] - row["sleep"]
            row["install_wake"] = row["wake"] + row["retain_wake"]
            dot += float((row["endpoint"] * a).sum())
            layer_install_dot = float((row["install_wake"] * a).sum())
            install_dot += layer_install_dot
            rows[layer] = {name: float(value.norm()) for name, value in row.items()}
            layer_scale = rows[layer]["install_wake"] * rows[layer]["a"]
            rows[layer]["install_wake_cosine_to_A"] = layer_install_dot / layer_scale if layer_scale else None
            base_norm = float(base.norm())
            rows[layer]["install_wake_relative_to_base"] = (
                rows[layer]["install_wake"] / base_norm if base_norm else None)
            rows[layer]["relative_deletion_error"] = (
                rows[layer]["arithmetic"] / rows[layer]["a"] if rows[layer]["a"] else None
            )
            for name in totals:
                totals[name] += rows[layer][name]**2
            if spectral and not calibration:
                spectrum = self.layer_spectrum(layer, "wikitext")
                rows[layer]["spectral"] = {
                    name: spectral_profile(row[name], spectrum)
                    for name in ("endpoint", "wake", "sleep", "arithmetic")
                }
                del spectrum
                if layer in self.secondary_covariances:
                    sec_spectrum = self.layer_spectrum(layer, "c4")
                    rows[layer]["secondary_spectral"] = spectral_profile(row["endpoint"], sec_spectrum)
                    del sec_spectrum
        if spectral and not calibration:
            clear_device_cache(self.args.device)
        norms = {name: math.sqrt(value) for name, value in totals.items()}
        scale = norms["endpoint"] * norms["a"]
        install_scale = norms["install_wake"] * norms["a"]
        return {"norms": norms, "layers": rows, "cosine_to_A": dot / scale if scale else None,
                "install_wake_cosine_to_A": install_dot / install_scale if install_scale else None,
                "relative_to_B": norms["endpoint"] / norms["retain_wake"] if norms["retain_wake"] else None,
                "relative_deletion_error": norms["arithmetic"] / norms["a"] if norms["a"] else None}

    def sensitivity(self, perturbation):
        """Compare two independently trained retain-only histories on the same B stream."""
        self.wake_writes = {}
        self.write_directions = {}
        self.reset()
        probes = self.probes(len(self.retained))
        base = evaluate(self.editor, probes, tokenizer=self.tokenizer)
        ref_dir = self.work / "sensitivity_ref"
        for variant in ("reference", "perturbed"):
            self.reset()
            self.initialize_states()
            is_reference = variant == "reference"
            self.wake_cohort(self.retained, "B", True, record_as=variant,
                            perturbation=0.0 if is_reference else perturbation,
                            first_snapshot=variant + "_first")
            if is_reference:
                self.snapshot("sensitivity_end")
                reference = evaluate(self.editor, probes, ref_dir, write_reference=True,
                                     tokenizer=self.tokenizer)
        return {
            "base": base, "retain": reference,
            "perturbed_vs_retain": evaluate(self.editor, probes, ref_dir, tokenizer=self.tokenizer),
            "perturbation": {"relative_initial_right_factor": perturbation,
                             **self.first_write_difference("perturbed_first")},
            "weights": self.sensitivity_weights(),
            "wake_writes": self.wake_writes,
            "clip_summary": self.clip_summary(),
        }

    def first_write_difference(self, snapshot):
        first_sq, reference_sq = 0.0, 0.0
        for layer in self.layers:
            before = load(self.path("base", layer)).double()
            reference = load(self.path("reference_first", layer)).double()
            observed = load(self.path(snapshot, layer)).double()
            first_sq += float((observed - reference).norm()) ** 2
            reference_sq += float((reference - before).norm()) ** 2
        return {
            "first_realized_write_difference": math.sqrt(first_sq),
            "reference_first_realized_write_norm": math.sqrt(reference_sq),
            "relative_first_realized_write_difference":
                math.sqrt(first_sq / reference_sq) if reference_sq else None,
        }

    def sensitivity_weights(self):
        residual_sq, reference_sq = 0.0, 0.0
        for layer, module in self.editor.modules.items():
            before = load(self.path("base", layer)).double()
            expected = load(self.path("sensitivity_end", layer)).double()
            observed = module.weight.detach().cpu().double()
            residual_sq += float((observed - expected).norm()) ** 2
            reference_sq += float((expected - before).norm()) ** 2
        return {
            "endpoint_residual": math.sqrt(residual_sq),
            "retain_wake": math.sqrt(reference_sq),
            "relative_to_B": math.sqrt(residual_sq / reference_sq) if reference_sq else None,
        }

    def calibrated_sensitivity(self, target, repeats):
        """Compare matched B streams after perturbing the first realized edit."""
        self.wake_writes = {}
        self.write_directions = {}
        self.reset()
        probes = self.probes(len(self.retained))
        base = evaluate(self.editor, probes, tokenizer=self.tokenizer)
        ref_dir = self.work / "sensitivity_ref"
        self.initialize_states()
        self.wake_cohort(self.retained, "B", True, record_as="reference",
                        first_snapshot="reference_first")
        self.snapshot("sensitivity_end")
        reference = evaluate(self.editor, probes, ref_dir, write_reference=True, tokenizer=self.tokenizer)
        reference_norm = self.first_write_difference("reference_first")["reference_first_realized_write_norm"]
        if reference_norm == 0.0:
            raise ValueError("cannot perturb a zero first write by a relative amount")

        comparisons = []
        for index in range(1, repeats + 1):
            variant = f"repeat_{index}"
            rng = torch.Generator(device="cpu").manual_seed(seed_for(self.args.seed, "realized_write", index))
            self.reset()
            self.initialize_states()

            def adjust(updates):
                layer = self.layers[0]
                update = updates[layer]
                right = torch.nn.functional.normalize(update.right, dim=1)
                direction = torch.randn(update.right.shape, generator=rng)
                direction -= (direction * right).sum() * right
                left = torch.nn.functional.normalize(update.left, dim=0)
                delta = Update(left, torch.nn.functional.normalize(direction, dim=1), target * reference_norm)
                self.editor.merge({layer: delta})
                self.snapshot("perturbed_first")
                realized = self.first_write_difference("perturbed_first")
                actual = realized["relative_first_realized_write_difference"]
                if not math.isclose(actual, target, rel_tol=0.01):
                    raise ValueError(f"{variant}: realized first-write change {actual:.6g}, expected {target:.6g}")
                print(f"sensitivity: seed {self.args.seed}, {variant}, realized first-write change {actual:.6g}",
                      flush=True)

            self.wake_cohort(self.retained, "B", True, record_as=variant, first_adjustment=adjust)
            comparisons.append({
                "repeat": index,
                "perturbation": {"target_relative_first_realized_write_difference": target,
                                 **self.first_write_difference("perturbed_first")},
                "perturbed_vs_retain": evaluate(self.editor, probes, ref_dir, tokenizer=self.tokenizer),
                "weights": self.sensitivity_weights(),
            })
        return {
            "base": base, "retain": reference, "repeats": comparisons,
            "wake_writes": self.wake_writes,
            "clip_summary": self.clip_summary(),
        }

    def calibrate(self, replay=None, *, online=True):
        self.reset()
        probes = self.probes(len(replay) if replay else 0, small=True)
        with torch.no_grad():
            if replay:
                for update in replay:
                    self.editor.merge(update)
            self.snapshot("fixed_reference")
        ref_dir = self.work / ("cal_ref_frozen_b" if replay else "cal_ref_a_only")
        evaluate(self.editor, probes, ref_dir, write_reference=True, tokenizer=self.tokenizer)
        self.reset()
        self.initialize_states()
        traces = []
        self.wake_cohort(self.expired, "A", online, traces, proposal_name="cal_a_proposal")
        self.snapshot("installed")
        if replay:
            for update in replay:
                self.editor.merge(update)
        self.snapshot("cal_pre")
        self.delete(traces, "cal_pre")
        result = {"behavior": evaluate(self.editor, probes, ref_dir, tokenizer=self.tokenizer),
                  "weights": self.residuals("fixed_reference", "cal_pre", False, False, True),
                  "trace_accounting": self.trace_accounting(traces, "cal_a_proposal")}
        self.restore("cal_pre")
        self.delete(traces, "cal_pre", trace_only=self.editor.precision == "fp32")
        if self.editor.precision == "bf16_fp16":
            # Compare the compressed subtraction with the realized trace on the same endpoint.
            with torch.no_grad():
                for layer, module in self.editor.modules.items():
                    intended = load(self.path("cal_pre", layer)).double() - (
                        load(self.path("installed", layer)).double() - load(self.path("base", layer)).double())
                    module.weight.copy_(intended.to(dtype=module.weight.dtype))
        result["alternate_trace"] = {
            "weights": self.residuals("fixed_reference", "cal_pre", False, False, True),
            "behavior": evaluate(self.editor, probes, ref_dir, tokenizer=self.tokenizer),
        }
        shutil.rmtree(ref_dir, ignore_errors=True)
        clear_device_cache(self.args.device)
        return result

    def _operator_checkpoint(self, horizon, constraint, mutate):
        late_downdate = {}
        operator_diff = {}
        a_ids = range(-len(self.expired), 0)
        for layer, state in self.editor.states.items():
            ref = load(self.path(f"retain_p_{horizon}", layer))
            if constraint == "late":
                if mutate:
                    report = state.downdate_by_ids(a_ids)
                    p_inv = state.p_inv
                else:
                    p_inv, report = state.preview_downdate_by_ids(a_ids)
                late_downdate[layer] = {"removed": report.downdated_ids, "skipped": report.skipped_guard_ids}
            else:
                p_inv = state.p_inv
            operator_diff[layer] = float((p_inv - ref).norm() / ref.norm())
            if not mutate and constraint == "late":
                del p_inv
            del ref
        return late_downdate if constraint == "late" else None, operator_diff

    def run(self, horizons, constraint="late", interleaved=False, frozen=False, measure_inputs=False,
            recovery=False, calibration=False, spectral=False, retained_panel_size=None):
        self.wake_writes = {}
        self.write_directions = {}
        self.reset()
        self.initialize_states()
        references, results = {}, {}
        replay = []
        activity = {}
        calibrations = {}
        checkpoints = set(horizons)
        max_horizon = max(checkpoints)
        panel = self.probes(0, small=True)
        base = evaluate(self.editor, self.probes(max_horizon), tokenizer=self.tokenizer)
        save_b_generations = getattr(self.args, "save_b_generations", False)

        def record_b_generations(endpoint, checkpoint, probes):
            if save_b_generations:
                print(f"generating B answers: seed {self.args.seed}, {checkpoint}", flush=True)
                endpoint.setdefault("prompt_only_b", {})[checkpoint] = generate_b_answers(
                    self.editor, probes, self.tokenizer)

        # Sleep indices are fixed relative to B and paired across both histories.
        sleep_at = {0, *range(self.args.sleep_every, max_horizon + 1, self.args.sleep_every)}
        for arm in ("retain", "install"):
            if arm == "install":
                if calibration:
                    online = constraint != "static"
                    calibrations["a_only"] = self.calibrate(online=online)
                    a_floor = calibrations["a_only"]["behavior"]["A_paraphrase"]["kl"]
                    for horizon in sorted(checkpoints):
                        frozen_b = self.calibrate(replay[:horizon], online=online)
                        results[horizon]["numerical_floor_kl"] = max(
                            a_floor, frozen_b["behavior"]["A_paraphrase"]["kl"])
                        if horizon == max_horizon:
                            calibrations["frozen_b"] = frozen_b
                        else:
                            results[horizon]["frozen_b_calibration"] = frozen_b
                    replay.clear()
                self.reset()
                self.initialize_states()
                traces = []
                self.wake_cohort(self.expired, "A", constraint != "static", traces,
                                proposal_name="a_proposal", record_as="install_A")
                activity["installed"] = evaluate(self.editor, panel, tokenizer=self.tokenizer)
                self.snapshot("installed")
                activity["a_trace_accounting"] = self.trace_accounting(traces, "a_proposal")
                if constraint == "early":
                    activity["early_downdate"] = self.remove_a_constraints(early=True)
            def paired_sleep(position):
                sleep_panel = self.probes(position, small=True)
                sleep_panel = [probe for probe in sleep_panel if probe.group.endswith("canonical")]
                sleep_records = activity.setdefault("sleep", {}).setdefault(position, {})
                before = self.work / f"sleep_before_{position}"
                after = self.work / f"sleep_after_{position}"
                writing = arm == "retain"
                sleep_records[arm] = {
                    "before": evaluate(self.editor, sleep_panel, before, write_reference=writing,
                                       tokenizer=self.tokenizer),
                    "weights": self.sleep(arm, position // self.args.sleep_every),
                    "after": evaluate(self.editor, sleep_panel, after, write_reference=writing,
                                      tokenizer=self.tokenizer),
                }

            if interleaved:
                paired_sleep(0)
            feature_drift = {layer: [] for layer in self.layers}
            for i, fact in enumerate(self.retained, start=1):
                if i > max_horizon:
                    break
                features = None
                if measure_inputs or frozen:
                    ids = encode(self.tokenizer, fact.prompt)
                    current = self.editor.inputs(ids)
                    for layer, x in current.items():
                        path = self.path(f"features_{i}", layer)
                        if arm == "retain":
                            self.save_layer(f"features_{i}", layer, x)
                        else:
                            reference = load(path)
                            feature_drift[layer].append(float(
                                (x.float() - reference.float()).norm() / reference.float().norm().clamp_min(1e-12)))
                    if frozen and (arm == "install" or frozen != "install_only"):
                        features = current if arm == "retain" else {
                            layer: load(self.path(f"features_{i}", layer)) for layer in self.layers}
                update = self.editor.wake(
                    self.tokenizer, fact, self.args.wake_steps, seed_for(self.args.seed, "B", i, fact.case_id),
                    i, constraint != "static", features)
                self.record_wake(arm + "_B", fact, update)
                if arm == "retain" and calibration:
                    replay.append(update)
                if i % 50 == 0:
                    clear_device_cache(self.args.device)
                if interleaved and i in sleep_at:
                    paired_sleep(i)
                if i not in checkpoints:
                    continue
                probes = self.probes(i)
                if arm == "retain":
                    references[i] = self.work / f"ref_{i}"
                    self.snapshot(f"retain_{i}")
                    for layer, state in self.editor.states.items():
                        self.save_layer(f"retain_p_{i}", layer, state.p_inv)
                    for layer in self.layers:
                        path = self.path("retain_sleep", layer)
                        if interleaved:
                            self.save_layer(f"retain_sleep_{i}", layer, load(path))
                    results[i] = {
                        "retain": evaluate(self.editor, probes, references[i], write_reference=True,
                                           tokenizer=self.tokenizer)
                    }
                    record_b_generations(results[i], "retain", probes)
                    if recovery:
                        self.sleep(arm, i, account=False, recovery=True)
                        results[i]["retain_recovered"] = evaluate(
                            self.editor, probes, self.work / f"recovered_ref_{i}", write_reference=True,
                            tokenizer=self.tokenizer)
                        self.restore(f"retain_{i}")
                    clear_device_cache(self.args.device)
                else:
                    endpoint = results[i]
                    before = f"pre_{i}"
                    self.snapshot(before)
                    pre_ref_dir = self.work / f"pre_ref_{i}"
                    endpoint["pre_deletion"] = evaluate(
                        self.editor, probes, references[i], tokenizer=self.tokenizer,
                        save_reference_dir=pre_ref_dir)
                    record_b_generations(endpoint, "pre_deletion", probes)
                    if interleaved:
                        for layer in self.layers:
                            self.save_layer("retain_sleep", layer, load(self.path(f"retain_sleep_{i}", layer)))
                    self.delete(traces, before)
                    endpoint["post_deletion"], extras = evaluate(
                        self.editor, probes, references[i], tokenizer=self.tokenizer,
                        extra_ref_dirs={"post_vs_pre_deletion": pre_ref_dir})
                    endpoint["post_vs_pre_deletion"] = extras["post_vs_pre_deletion"]
                    record_b_generations(endpoint, "post_deletion", probes)
                    shutil.rmtree(pre_ref_dir, ignore_errors=True)
                    endpoint["weights"] = self.residuals(f"retain_{i}", before, interleaved, spectral)
                    if recovery:
                        self.sleep(arm, i, account=False, recovery=True)
                        endpoint["recovered_vs_original"] = evaluate(
                            self.editor, probes, references[i], tokenizer=self.tokenizer)
                        endpoint["recovered_vs_recovered"] = evaluate(
                            self.editor, probes, self.work / f"recovered_ref_{i}", tokenizer=self.tokenizer)
                    late_downdate, operator_diff = self._operator_checkpoint(
                        i, constraint, mutate=(i == max_horizon))
                    if late_downdate is not None:
                        endpoint["late_downdate"] = late_downdate
                    endpoint["operator_relative_difference"] = operator_diff
                    if i < max_horizon:
                        self.restore(before)
                    clear_device_cache(self.args.device)
            if arm == "install" and (measure_inputs or frozen):
                activity["relative_input_drift"] = feature_drift
        base_correct = {row["key"]: row["correct"] for row in base["A_canonical"]["rows"]}
        installed_keys = [row["key"] for row in activity["installed"]["A_canonical"]["rows"]
                          if row["correct"] and not base_correct[row["key"]]]
        retained_panel = ([fact.case_id for fact in self.retained[:retained_panel_size]]
                          if retained_panel_size is not None else None)
        for endpoint in results.values():
            endpoint["expired_recall_changes"] = {}
            for probe in ("A_canonical", "A_paraphrase"):
                if probe not in base:
                    continue
                post_accuracy = endpoint["post_deletion"][probe]["accuracy"]
                endpoint["expired_recall_changes"][probe] = {
                    "initial_install_gain": activity["installed"][probe]["accuracy"] - base[probe]["accuracy"],
                    "change_at_deletion": post_accuracy - endpoint["pre_deletion"][probe]["accuracy"],
                    "post_deletion_minus_retain": post_accuracy - endpoint["retain"][probe]["accuracy"],
                }
            for checkpoint in ("retain", "pre_deletion", "post_deletion", "post_vs_pre_deletion",
                               "recovered_vs_original", "recovered_vs_recovered", "retain_recovered"):
                if checkpoint not in endpoint:
                    continue
                evaluated = endpoint[checkpoint]
                evaluated["A_installed_only"] = summarize_subset(evaluated["A_canonical"], installed_keys)
                if "A_paraphrase" in evaluated:
                    evaluated["A_installed_paraphrase"] = summarize_subset(
                        evaluated["A_paraphrase"], installed_keys)
                if retained_panel is not None:
                    for probe in ("canonical", "paraphrase"):
                        group = evaluated.get(f"B_{probe}")
                        if group is not None:
                            evaluated[f"B_fixed_{probe}"] = summarize_subset(group, retained_panel)
        result = {"base": base, "activity": activity, "installed_keys": installed_keys, "horizons": results,
                  "wake_writes": self.wake_writes,
                  "clip_summary": self.clip_summary(),
                  "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
                  (1 if sys.platform == "darwin" else 1024)}
        if calibrations:
            result["calibration"] = calibrations
        if retained_panel is not None:
            result["retained_panel_ids"] = retained_panel
        return result
