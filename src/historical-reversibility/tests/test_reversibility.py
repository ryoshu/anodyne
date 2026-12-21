import hashlib
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from src.cli import c4_budget, gate, main as cli_main
from src.covariance import compute_or_load_key_covariance
from src.data import build_streams, first_target_token_id, load_c4_splits, load_gate_stream
from src.eval import Probe, answer_matches, divergence, generate_b_answers, observe
from src.experiment import PairedExperiment, seed_for
from src.smoke import fixture


@pytest.fixture
def toy():
    torch.set_num_threads(1)
    args = SimpleNamespace(
        device=torch.device("cpu"), dtype=torch.bfloat16, layers=[0, 1], seed=42,
        spectral=False, wake_steps=1, sleep_steps=1, sleep_every=2,
    )
    return args, fixture(args)


def test_disjoint_and_matched_overlap(toy):
    _, (_, tokenizer, facts, *_) = toy
    pairs = build_streams(facts, tokenizer, 2, 3, 42, 1 / 3)
    tokens = {first_target_token_id(tokenizer, f.target_true) for f in pairs.expired}
    relations = {f.relation_id for f in pairs.expired}
    subjects = {f.subject for f in pairs.expired}
    for retained in (pairs.disjoint, pairs.overlapping):
        assert len(retained) == 3
        assert not relations.intersection(f.relation_id for f in retained)
        assert not subjects.intersection(f.subject for f in retained)
    assert [f.relation_id for f in pairs.disjoint] == [f.relation_id for f in pairs.overlapping]
    assert all(first_target_token_id(tokenizer, f.target_true) not in tokens for f in pairs.disjoint)
    assert sum(first_target_token_id(tokenizer, f.target_true) in tokens for f in pairs.overlapping) == 1


def test_kl_and_js():
    p = torch.tensor([[0.25, 0.75]], dtype=torch.float64).log()
    q = torch.tensor([[0.60, 0.40]], dtype=torch.float64).log()
    kl, js = divergence(p, q)
    assert float(kl) == pytest.approx(0.2525893102281925)
    assert float(js) == pytest.approx(float(divergence(q, p)[1]))
    assert tuple(map(float, divergence(p, p))) == pytest.approx((0, 0), abs=1e-14)


def test_prompt_only_generation_excludes_target_tokens():
    def greedy_generate(ids, max_new_tokens, *, eos_token_id, stop):
        assert ids.tolist() == [[1, 2]]
        assert max_new_tokens == 16
        assert eos_token_id == 0 and stop(9) and not stop(8)
        return [8, 9]

    text = {8: " Paris", 9: "\n"}
    tokenizer = SimpleNamespace(eos_token_id=0, decode=lambda ids, **_: "".join(text[i] for i in ids))
    probe = Probe("B_canonical", 42, torch.tensor([[1, 2, 3]]), 1, torch.tensor([[3]]), target_text="Paris")
    result = generate_b_answers(SimpleNamespace(greedy_generate=greedy_generate), [probe], tokenizer)
    assert result["B_canonical"]["rows"][0]["generated"] == " Paris\n"
    assert result["B_canonical"]["full_answer_exact"] == 1.0


def test_fp32_rollback_and_nested_recovery(toy, tmp_path):
    args, (model, tokenizer, facts, cov, secondary, text, sleep, recovery_sleep, questions) = toy
    streams = build_streams(facts, tokenizer, 2, 3, 42, require_overlap=False)
    run = PairedExperiment(args, model, tokenizer, cov, args.layers,
                           (streams.expired, streams.disjoint), "fp32", tmp_path, text, sleep,
                           questions, secondary, recovery_chunks=recovery_sleep)
    try:
        result = run.run([1, 3], interleaved=True, recovery=True, calibration=True)
    finally:
        run.reset()
        run.editor.close()
    a_only = result["calibration"]["a_only"]
    assert a_only["weights"]["relative_deletion_error"] < 1e-5
    assert a_only["behavior"]["A_paraphrase"]["kl"] < 1e-9
    assert "trace_accounting" in a_only
    assert a_only["trace_accounting"]["relative_merge_arithmetic_error"] < 1e-3
    assert result["calibration"]["frozen_b"]["weights"]["relative_deletion_error"] < 1e-5
    assert set(result["horizons"]) == {1, 3}
    assert result["horizons"][3]["weights"]["norms"]["sleep"] > 0
    assert "recovered_vs_recovered" in result["horizons"][1]
    assert "post_vs_pre_deletion" in result["horizons"][1]
    assert "late_downdate" in result["horizons"][1]
    assert "operator_relative_difference" in result["horizons"][1]
    assert "late_downdate" in result["horizons"][3]
    assert all("relative_deletion_error" in row for row in result["horizons"][3]["weights"]["layers"].values())


def test_normalized_answer_boundary_matching():
    assert answer_matches(" France.", "France")
    assert answer_matches("  france, Europe", "France")
    assert answer_matches("\"New York\"\nNext line", "New York")
    assert answer_matches("U.S.,", "U.S.")
    assert answer_matches("New York", "New York")
    assert not answer_matches("New York City", "New York")
    assert not answer_matches("U.S. Army", "U.S.")
    assert not answer_matches("France 24", "France")
    assert not answer_matches("Frances", "France")
    assert not answer_matches("French", "France")
    assert not answer_matches("17.5", "17")
    assert not answer_matches("1,700", "1")
    assert not answer_matches("17:05", "17")
    assert not answer_matches("Jean-Pierre", "Jean")
    assert not answer_matches("Jean‑Pierre", "Jean")
    assert not answer_matches("People's Republic", "People")
    assert answer_matches("17. Next line", "17")
    assert answer_matches("Jean'", "Jean")


@pytest.mark.parametrize("pieces", [("17", ".", "5"), ("Jean", "-", "Pierre")])
def test_answer_looks_past_punctuation_token(pieces):
    tokens = dict(enumerate(("<prompt>", *pieces)))
    logits = torch.zeros(1, 2, len(tokens))
    logits[0, 0, 1] = logits[0, 1, 2] = 1
    editor = SimpleNamespace(
        logits=lambda _ids: logits,
        greedy_generate=lambda *_args, **_kwargs: [1, 2, 3],
    )
    tokenizer = SimpleNamespace(
        eos_token_id=None,
        decode=lambda ids, **_kwargs: "".join(tokens[token] for token in ids),
    )
    probe = Probe("A_canonical", 1, torch.tensor([[0, 1]]), 0, torch.tensor([[1]]),
                  target_text=pieces[0])
    result = observe(editor, probe, tokenizer)
    assert result[2] is True
    assert result[3] is False


def test_c4_budget_invariant_to_flags():
    assert c4_budget("horizon", 64, [100, 400, 1000], 200, 50, True) == (64, 80, 300, 50)
    assert c4_budget("horizon", 64, [100, 400, 1000], 200, 50, False) == (64, 80, 300, 50)
    assert c4_budget("gemma", 64, [400], 200, 50, True) == (64, 80, 150, 50)
    assert c4_budget("gemma", 64, [400], 200, 50, False) == (64, 80, 150, 50)
    assert c4_budget("mechanism", 64, [400], 200, 50, True) == (64, 80, 150, 0)
    assert c4_budget("mechanism", 64, [400], 200, 50, False) == (64, 80, 150, 0)
    assert c4_budget("factorial", 64, [400], 200, 50, False)[0] == 64
    assert c4_budget("factorial", 64, [400], 200, 50, True)[:2] == (64, 80)


def test_horizon_selection_preserves_recovery_corpus(monkeypatch):
    monkeypatch.setattr("src.data.load_dataset", lambda *_args, **_kwargs: (
        {"text": f"{i} " + "x" * 120} for i in range(500)))
    tokenizer = lambda text, **_kwargs: {"input_ids": torch.full((1, 32), int(text.split()[0]))}

    def splits(horizons):
        n_val, n_spectral, n_sleep, n_recovery = c4_budget("horizon", 64, horizons, 200, 50, True)
        return load_c4_splits(tokenizer, n_val, n_spectral, n_sleep, n_recovery)

    full, single = splits([100, 400, 1000]), splits([400])
    for key in ("val", "spectral", "recovery"):
        assert [int(t[0, 0]) for t in full[key]] == [int(t[0, 0]) for t in single[key]]
    assert int(full["recovery"][-1][0, 0]) < int(full["sleep"][0][0, 0])


def test_cached_c4_preserves_stream_order(tmp_path):
    cache = tmp_path / "c4.pt"
    chunks = [torch.full((1, 32), i) for i in range(9)]
    torch.save({"train": chunks[:6], "val": chunks[6:]}, cache)
    parts = load_c4_splits(None, n_val=2, n_spectral=1, n_recovery=2, n_sleep=3, cache_path=cache)
    actual = {name: [int(chunk[0, 0]) for chunk in group] for name, group in parts.items()}
    assert actual == {"val": [0, 1], "spectral": [2], "recovery": [3, 4], "sleep": [5, 6, 7]}


def test_fresh_covariance_records_exact_calibration_tokens(toy, tmp_path, monkeypatch):
    from transformers import BatchEncoding

    args, (model, *_rest) = toy
    monkeypatch.setattr("src.covariance.load_dataset", lambda *_args, **_kwargs: [{"text": "test"}])

    def tokenizer(_text, **_kwargs):
        return BatchEncoding({"input_ids": torch.arange(8).reshape(1, 8)})

    covariances = compute_or_load_key_covariance(model, tokenizer, [0], args.device, tmp_path,
                                                n_tokens=8, seq_len=8)
    calibration = json.loads((tmp_path / "cov_layer_0.json").read_text())
    assert calibration["split"] == "train"
    assert calibration["tokens_sha256"] == hashlib.sha256(b"[[0,1,2,3,4,5,6,7]]\n").hexdigest()
    assert calibration["actual_tokens"] == 8
    assert torch.isfinite(covariances[0]).all()


def test_layer_spectrum_is_reused(tmp_path, monkeypatch):
    experiment = PairedExperiment.__new__(PairedExperiment)
    experiment.args = SimpleNamespace(spectrum_cache=tmp_path)
    experiment.editor = SimpleNamespace(covariances={0: torch.eye(3)})
    original = experiment.layer_spectrum(0, "wikitext")

    def unexpected_recompute(*_args, **_kwargs):
        pytest.fail("recomputed a cached eigendecomposition")

    monkeypatch.setattr(torch.linalg, "eigh", unexpected_recompute)
    reused = experiment.layer_spectrum(0, "wikitext")
    for before, after in zip(original, reused):
        torch.testing.assert_close(before, after)


def test_mechanism_preflight(tmp_path, monkeypatch):
    out = tmp_path / "mechanism"
    base = ["prog", "--smoke", "--output", str(out.parent)]
    monkeypatch.setattr(sys, "argv", [*base, "--sensitivity-only", "--perturbation", "0.001"])
    cli_main("mechanism")
    sensitivity = json.loads((out / "42_sensitivity_floor.json").read_text())
    assert sensitivity["perturbation"]["first_realized_write_difference"] > 0
    assert sensitivity["perturbed_vs_retain"]["A_paraphrase"]["kl"] >= 0
    assert sensitivity["weights"]["relative_to_B"] >= 0
    assert set(sensitivity["base"]) >= {"WT2", "C4", "B_paraphrase"}

    monkeypatch.setattr(sys, "argv", [*base, "--condition", "wake_static", "frozen_install_inputs",
                                    "--wake-cap", "0.01", "--save-write-directions"])
    cli_main("mechanism")
    live = json.loads((out / "42_wake_static.json").read_text())
    frozen = json.loads((out / "42_frozen_install_inputs.json").read_text())
    h = frozen["horizons"]["3"]
    assert h["retain"] == live["horizons"]["3"]["retain"]
    assert frozen["wake_writes"]["retain_B"] == live["wake_writes"]["retain_B"]
    assert len(frozen["wake_writes"]["install_B"]) == 3
    assert frozen["design"]["config"]["wake_cap"] == 0.01
    assert 0 <= frozen["clip_summary"]["install_B"]["fraction_clipped"] <= 1
    assert h["weights"]["norms"]["install_wake"] > 0
    assert -1 <= h["weights"]["install_wake_cosine_to_A"] <= 1
    directions = torch.load(out / frozen["design"]["wake_directions"], weights_only=True)
    for side in ("left", "right"):
        assert float(directions["install_B"][0]["layers"][0][side].norm()) == pytest.approx(1)


def test_recovery_seed_uses_retained_edit_count(toy, tmp_path, monkeypatch):
    args, (model, tokenizer, facts, cov, secondary, text, sleep, recovery_pool, questions) = toy
    streams = build_streams(facts, tokenizer, 2, 3, 42, require_overlap=False)
    experiment = PairedExperiment(
        args, model, tokenizer, cov, args.layers, (streams.expired, streams.disjoint), "fp32",
        tmp_path, text, sleep, questions, secondary, recovery_chunks=recovery_pool[:1],
    )
    original_sleep = experiment.editor.sleep
    calls = []

    def record(chunks, steps, seed):
        calls.append((chunks[0].tolist(), seed))
        return original_sleep(chunks, steps, seed)

    monkeypatch.setattr(experiment.editor, "sleep", record)
    try:
        experiment.run([1, 3], recovery=True)
        full = calls.copy()
        calls.clear()
        experiment.run([3], recovery=True)
        expected = (recovery_pool[0].tolist(), seed_for(args.seed, "recovery", 3))
        assert [full[1], full[3]] == calls == [expected, expected]
    finally:
        experiment.reset()
        experiment.editor.close()


def test_factorial_disjoint_cohort_invariant_to_condition(tmp_path, monkeypatch):
    full_dir = tmp_path / "full"
    single_dir = tmp_path / "single"
    monkeypatch.setattr(sys, "argv", ["prog", "--smoke", "--output", str(full_dir)])
    cli_main("factorial")
    monkeypatch.setattr(sys, "argv", ["prog", "--smoke", "--condition", "disjoint_fp32", "--output", str(single_dir)])
    cli_main("factorial")
    full = json.loads((full_dir / "factorial" / "42_disjoint_fp32.json").read_text())
    single = json.loads((single_dir / "factorial" / "42_disjoint_fp32.json").read_text())
    assert full["design"]["expired_ids"] == single["design"]["expired_ids"]
    assert full["design"]["retained_ids"] == single["design"]["retained_ids"]

    mechanism_dir = tmp_path / "mechanism"
    cohort_dir = full_dir / "factorial"
    monkeypatch.setattr(sys, "argv", [
        "prog", "--smoke", "--cohorts-from", str(cohort_dir), "--output", str(mechanism_dir),
    ])
    cli_main("mechanism")
    results = sorted((mechanism_dir / "mechanism").glob("*.json"))
    assert len(results) == 6
    for result in results:
        design = json.loads(result.read_text())["design"]
        assert design["expired_ids"] == full["design"]["expired_ids"]
        assert design["retained_ids"] == full["design"]["retained_ids"]
        assert design["cohort_source"] == str(cohort_dir / "42_disjoint_fp32.json")


def test_anchored_horizon_run_reproduces_gate(toy, tmp_path, monkeypatch):
    gate_dir = tmp_path / "gate"
    horizon_dir = tmp_path / "horizon"
    monkeypatch.setattr(sys, "argv", [
        "prog", "--smoke", "--condition", "disjoint_fp32", "--output", str(gate_dir),
    ])
    cli_main("factorial")
    cohort_dir = gate_dir / "factorial"
    source = cohort_dir / "42_disjoint_fp32.json"
    anchor = json.loads(source.read_text())
    _, (_, tokenizer, facts, *_) = toy
    extended = load_gate_stream(source, facts, tokenizer, 42, 2, 3, "synthetic", retained_count=7)
    shorter = load_gate_stream(source, facts, tokenizer, 42, 2, 3, "synthetic", retained_count=5)
    assert extended.disjoint[:5] == shorter.disjoint
    assert [f.case_id for f in extended.disjoint[:3]] == anchor["design"]["retained_ids"]
    assert len({f.subject for f in extended.disjoint}) == 7
    assert not {f.subject for f in extended.expired} & {f.subject for f in extended.disjoint}
    assert not {f.relation_id for f in extended.expired} & {f.relation_id for f in extended.disjoint}
    targets = lambda cohort: {first_target_token_id(tokenizer, f.target_true) for f in cohort}
    assert not targets(extended.expired) & targets(extended.disjoint)

    monkeypatch.setattr(sys, "argv", [
        "prog", "--smoke", "--output", str(horizon_dir), "--cohorts-from", str(cohort_dir),
    ])
    cli_main("horizon")
    result = json.loads((horizon_dir / "horizon" / "42_wake_online.json").read_text())
    assert result["design"]["expired_ids"] == anchor["design"]["expired_ids"]
    assert result["design"]["retained_ids"] == anchor["design"]["retained_ids"]
    assert result["retained_panel_ids"] == anchor["design"]["retained_ids"][:1]
    assert result["horizons"]["3"]["post_deletion"]["A_paraphrase"]["kl"] == (
        anchor["horizons"]["3"]["post_deletion"]["A_paraphrase"]["kl"])
    for endpoint in result["horizons"].values():
        fixed = endpoint["post_deletion"]["B_fixed_paraphrase"]
        assert fixed["items"] == 1
        assert "lost" in fixed and "gained" in fixed
        assert endpoint["numerical_floor_kl"] >= 0
    shorter_replay = result["horizons"]["1"]["frozen_b_calibration"]
    assert shorter_replay["behavior"]["B_canonical"]["items"] == 1
    longest_replay = result["calibration"]["frozen_b"]
    assert longest_replay["behavior"]["B_canonical"]["items"] == 3
    assert result["horizons"]["3"]["numerical_floor_kl"] == anchor["numerical_floor_kl"]
    sleep = json.loads((horizon_dir / "horizon" / "42_interleaved_sleep.json").read_text())
    assert sleep["retained_panel_ids"] == result["retained_panel_ids"]
    assert all("numerical_floor_kl" not in endpoint for endpoint in sleep["horizons"].values())


def test_calibration_replay_preserves_fp32_precision(toy, tmp_path):
    args, (model, tokenizer, facts, cov, secondary, text, sleep, recovery_sleep, questions) = toy
    streams = build_streams(facts, tokenizer, 2, 3, 42, require_overlap=False)
    run = PairedExperiment(args, model, tokenizer, cov, args.layers,
                           (streams.expired, streams.disjoint), "fp32", tmp_path, text, sleep,
                           questions, secondary, recovery_chunks=recovery_sleep)
    try:
        run.initialize_states()
        replay = []
        run.wake_cohort(streams.disjoint, "B", True, replay, compress=False)
        assert all(u.left.dtype == torch.float32 and u.right.dtype == torch.float32
                   for entry in replay for u in entry.values())
        cal = run.calibrate(replay)
        assert cal["weights"]["relative_deletion_error"] < 1e-5
    finally:
        run.reset()
        run.editor.close()


def test_gate_requires_thresholds_and_all_streams():
    assert gate([(0.12, 0.001)], None, 0.1) == "thresholds_unset"
    assert gate([(0.12, 0.001)], 0.01, 0.1) == "passed"
    assert gate([(0.12, 0.001), (0.10, 0.001)], 0.01, 0.1) == "inconclusive"
    assert gate([(0.12, 0.02)], 0.01, 0.1) == "inconclusive"


def test_non_primary_rerun_preserves_gate(tmp_path, monkeypatch):
    base = ["prog", "--smoke", "--output", str(tmp_path),
            "--num-tolerance", "1e-14", "--min-effect", "0", "--condition"]
    monkeypatch.setattr(sys, "argv", [*base, "disjoint_fp32"])
    cli_main("factorial")
    path = tmp_path / "factorial" / "gate.json"
    before = path.read_bytes()
    assert json.loads(before)["observed_kl_and_measured_control"]
    monkeypatch.setattr(sys, "argv", [*base, "overlapping_fp32"])
    cli_main("factorial")
    assert path.read_bytes() == before


@pytest.mark.parametrize("family", ["llama", "gemma"])
def test_huggingface_projection_hooks(toy, family):
    from transformers import Gemma2Config, Gemma2ForCausalLM, LlamaConfig, LlamaForCausalLM

    from src.covariance import Float64CovarianceState
    from src.editors import Editor
    from src.eval import encode

    args, (_, tokenizer, facts, *_rest) = toy
    common = dict(vocab_size=len(tokenizer.vocab), hidden_size=16, intermediate_size=24,
                  num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1)
    if family == "gemma":
        model = Gemma2ForCausalLM(Gemma2Config(**common, head_dim=8, query_pre_attn_scalar=8))
    else:
        model = LlamaForCausalLM(LlamaConfig(**common))
    model.to(dtype=args.dtype).eval()
    cov = {layer: torch.eye(24) for layer in args.layers}
    editor = Editor(model, args.layers, args.device, args.dtype, "fp32", cov)
    editor.states = {layer: Float64CovarianceState(matrix) for layer, matrix in cov.items()}
    try:
        ids = encode(tokenizer, facts[0].prompt)
        original = editor.logits(ids)
        updates = editor.wake(tokenizer, facts[0], 1, 42, 0, online=False)
        assert all(update.dense().norm() > 0 for update in updates.values())
        assert torch.isfinite(editor.logits(ids)).all()
        editor.merge(updates, sign=-1)
        torch.testing.assert_close(editor.logits(ids), original, atol=1e-5, rtol=1e-5)
    finally:
        editor.close()
