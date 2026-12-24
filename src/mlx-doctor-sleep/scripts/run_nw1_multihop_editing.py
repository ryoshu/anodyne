"""NW-1 · Multi-Hop Compositional Reasoning Over Continual Weight Edits.

Tests two falsifiable hypotheses on frozen 4-bit MLX models with online float64 C^{-1}-LoRA
Wake + Wake-orthogonal KL Sleep:
  - H1a (Recurrent Compositional Propagation): Does 3x recurrent looping in Inkling-2-Mini
    (`mid_looped_3x [8..11]`) turn single-hop edits into latent 2-hop composition without CoT,
    beating non-looped bands (`[2..5]`, `[18..21]`) and non-looped `Qwen3-30B-A3B`?
    Includes a fixed-weight inference loop-depth ablation (`3L -> 2L -> 1L`).
  - H1b (Conflicting-Chain Interference): On conflicting 2-hop chains where old parametric trivia
    competes with newly woken facts, does trivia-stripping (`8.4 GB` Qwen3 Core vs `16 GB` Unpruned)
    reduce stale old-answer leakage?

Arms (B=60 verified 2-hop chains + 30 unedited specificity chains, 30-step KL Sleep):
  1. qwen3_core_8.4gb          (layers [12..16], d=2048)
  2. qwen3_unpruned_16gb       (layers [12..16], d=2048)
  3. inkling2_early_non_looped (layers [2..5],   d=2304)
  4. inkling2_mid_looped_3x    (layers [8..11],  d=2304, + 1L/2L/3L inference sweep)
  5. inkling2_late_non_looped  (layers [18..21], d=2304)
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import resource
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm.sample_utils import make_sampler
import numpy as np
from datasets import load_dataset
from optiq.models import install_vendored

install_vendored()

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from mlx_ds import (  # noqa: E402
    Float64CovarianceState,
    SpectralGauge,
    compute_or_load_key_covariance,
    install_memory_blocks,
    run_sleep_sft,
    train_wake_step,
)
from mlx_ds.adapters import first_target_token_id  # noqa: E402
from mlx_ds.eval_mlx import (  # noqa: E402
    collect_base_logprobs,
    eval_arc,
    eval_kl_vs_base,
    eval_ppl,
    format_chat,
)
from run_inkling2_looped_sleep import (  # noqa: E402
    compute_looped_cov,
    install_inkling_blocks,
    sleep_kl_inkling,
    uninstall_inkling_blocks,
    wake_step_inkling,
)


# High-frequency City -> Country bridge table (survives trivia-stripping on 8.4 GB cores)
CITY_TO_COUNTRY: dict[str, str] = {
    "Paris": "France",
    "Tokyo": "Japan",
    "Berlin": "Germany",
    "Rome": "Italy",
    "Madrid": "Spain",
    "Moscow": "Russia",
    "Beijing": "China",
    "Cairo": "Egypt",
    "Seoul": "South Korea",
    "Athens": "Greece",
    "Lisbon": "Portugal",
    "Stockholm": "Sweden",
    "Warsaw": "Poland",
    "Bangkok": "Thailand",
    "Hanoi": "Vietnam",
    "Dublin": "Ireland",
    "Ottawa": "Canada",
    "Canberra": "Australia",
    "Lima": "Peru",
    "Nairobi": "Kenya",
    "Prague": "Czech",
    "Vienna": "Austria",
    "Oslo": "Norway",
    "Helsinki": "Finland",
    "Jakarta": "Indonesia",
    "Ankara": "Turkey",
    "London": "United Kingdom",
    "Amsterdam": "Netherlands",
    "Brussels": "Belgium",
    "Bern": "Switzerland",
    "Brasilia": "Brazil",
    "Baghdad": "Iraq",
}

# Curated real-world entities with unambiguous canonical city & country (conflicting 2-hop chains)
FAMOUS_ENTITIES: list[tuple[str, str, str, str]] = [
    # (subject, relation_template_city, old_city, relation_template_country)
    ("the Eiffel Tower", "The Eiffel Tower is located in", "Paris", "The Eiffel Tower is located in the country of"),
    ("the Louvre Museum", "The Louvre Museum is located in", "Paris", "The Louvre Museum is located in the country of"),
    ("the Colosseum", "The Colosseum is located in", "Rome", "The Colosseum is located in the country of"),
    ("the Parthenon", "The Parthenon is located in", "Athens", "The Parthenon is located in the country of"),
    ("the Kremlin", "The Kremlin is located in", "Moscow", "The Kremlin is located in the country of"),
    ("Big Ben", "Big Ben is located in", "London", "Big Ben is located in the country of"),
    ("the Brandenburg Gate", "The Brandenburg Gate is located in", "Berlin", "The Brandenburg Gate is located in the country of"),
    ("the Prado Museum", "The Prado Museum is located in", "Madrid", "The Prado Museum is located in the country of"),
    ("the Forbidden City", "The Forbidden City is located in", "Beijing", "The Forbidden City is located in the country of"),
    ("the Great Sphinx", "The Great Sphinx is located in", "Cairo", "The Great Sphinx is located in the country of"),
    ("Sony Corporation", "The headquarters of Sony Corporation is located in", "Tokyo", "The headquarters of Sony Corporation is located in the country of"),
    ("Toyota Motor", "The headquarters of Toyota Motor is located in", "Tokyo", "The headquarters of Toyota Motor is located in the country of"),
    ("Nintendo", "The headquarters of Nintendo is located in", "Tokyo", "The headquarters of Nintendo is located in the country of"),
    ("Samsung Electronics", "The headquarters of Samsung Electronics is located in", "Seoul", "The headquarters of Samsung Electronics is located in the country of"),
    ("Hyundai Motor", "The headquarters of Hyundai Motor is located in", "Seoul", "The headquarters of Hyundai Motor is located in the country of"),
    ("Siemens", "The headquarters of Siemens is located in", "Berlin", "The headquarters of Siemens is located in the country of"),
    ("Volkswagen", "The headquarters of Volkswagen is located in", "Berlin", "The headquarters of Volkswagen is located in the country of"),
    ("Renault", "The headquarters of Renault is located in", "Paris", "The headquarters of Renault is located in the country of"),
    ("Airbus", "The headquarters of Airbus is located in", "Paris", "The headquarters of Airbus is located in the country of"),
    ("Ferrari", "The headquarters of Ferrari is located in", "Rome", "The headquarters of Ferrari is located in the country of"),
    ("Nokia", "The headquarters of Nokia is located in", "Helsinki", "The headquarters of Nokia is located in the country of"),
    ("Ericsson", "The headquarters of Ericsson is located in", "Stockholm", "The headquarters of Ericsson is located in the country of"),
    ("Spotify", "The headquarters of Spotify is located in", "Stockholm", "The headquarters of Spotify is located in the country of"),
    ("Philips", "The headquarters of Philips is located in", "Amsterdam", "The headquarters of Philips is located in the country of"),
    ("Heineken", "The headquarters of Heineken is located in", "Amsterdam", "The headquarters of Heineken is located in the country of"),
    ("Nestle", "The headquarters of Nestle is located in", "Bern", "The headquarters of Nestle is located in the country of"),
    ("Novartis", "The headquarters of Novartis is located in", "Bern", "The headquarters of Novartis is located in the country of"),
    ("Ryanair", "The headquarters of Ryanair is located in", "Dublin", "The headquarters of Ryanair is located in the country of"),
    ("Qantas", "The headquarters of Qantas is located in", "Canberra", "The headquarters of Qantas is located in the country of"),
    ("Petrobras", "The headquarters of Petrobras is located in", "Brasilia", "The headquarters of Petrobras is located in the country of"),
    ("the British Museum", "The British Museum is located in", "London", "The British Museum is located in the country of"),
    ("Buckingham Palace", "Buckingham Palace is located in", "London", "Buckingham Palace is located in the country of"),
    ("the Rijksmuseum", "The Rijksmuseum is located in", "Amsterdam", "The Rijksmuseum is located in the country of"),
    ("the Acropolis", "The Acropolis is located in", "Athens", "The Acropolis is located in the country of"),
    ("the Vatican Museums", "The Vatican Museums is located in", "Rome", "The Vatican Museums is located in the country of"),
    ("the Trevi Fountain", "The Trevi Fountain is located in", "Rome", "The Trevi Fountain is located in the country of"),
    ("Notre-Dame Cathedral", "Notre-Dame Cathedral is located in", "Paris", "Notre-Dame Cathedral is located in the country of"),
    ("the Arc de Triomphe", "The Arc de Triomphe is located in", "Paris", "The Arc de Triomphe is located in the country of"),
    ("Shibuya Crossing", "Shibuya Crossing is located in", "Tokyo", "Shibuya Crossing is located in the country of"),
    ("Senso-ji Temple", "Senso-ji Temple is located in", "Tokyo", "Senso-ji Temple is located in the country of"),
    ("Gyeongbokgung Palace", "Gyeongbokgung Palace is located in", "Seoul", "Gyeongbokgung Palace is located in the country of"),
    ("the Bolshoi Theatre", "The Bolshoi Theatre is located in", "Moscow", "The Bolshoi Theatre is located in the country of"),
    ("Red Square", "Red Square is located in", "Moscow", "Red Square is located in the country of"),
    ("the Temple of Heaven", "The Temple of Heaven is located in", "Beijing", "The Temple of Heaven is located in the country of"),
    ("Tiananmen Square", "Tiananmen Square is located in", "Beijing", "Tiananmen Square is located in the country of"),
    ("the Egyptian Museum", "The Egyptian Museum is located in", "Cairo", "The Egyptian Museum is located in the country of"),
    ("the Grand Palace", "The Grand Palace is located in", "Bangkok", "The Grand Palace is located in the country of"),
    ("Wat Arun", "Wat Arun is located in", "Bangkok", "Wat Arun is located in the country of"),
    ("Charles Bridge", "Charles Bridge is located in", "Prague", "Charles Bridge is located in the country of"),
    ("Prague Castle", "Prague Castle is located in", "Prague", "Prague Castle is located in the country of"),
    ("Schonbrunn Palace", "Schonbrunn Palace is located in", "Vienna", "Schonbrunn Palace is located in the country of"),
    ("the Vienna State Opera", "The Vienna State Opera is located in", "Vienna", "The Vienna State Opera is located in the country of"),
    ("the Royal Palace of Madrid", "The Royal Palace of Madrid is located in", "Madrid", "The Royal Palace of Madrid is located in the country of"),
    ("Belem Tower", "Belem Tower is located in", "Lisbon", "Belem Tower is located in the country of"),
    ("the Atomium", "The Atomium is located in", "Brussels", "The Atomium is located in the country of"),
    ("the Grand Place", "The Grand Place is located in", "Brussels", "The Grand Place is located in the country of"),
    ("Trinity College", "Trinity College is located in", "Dublin", "Trinity College is located in the country of"),
    ("the Guinness Storehouse", "The Guinness Storehouse is located in", "Dublin", "The Guinness Storehouse is located in the country of"),
    ("the Nobel Museum", "The Nobel Museum is located in", "Stockholm", "The Nobel Museum is located in the country of"),
    ("the Vasa Museum", "The Vasa Museum is located in", "Stockholm", "The Vasa Museum is located in the country of"),
    ("the Viking Ship Museum", "The Viking Ship Museum is located in", "Oslo", "The Viking Ship Museum is located in the country of"),
    ("the Royal Castle of Warsaw", "The Royal Castle of Warsaw is located in", "Warsaw", "The Royal Castle of Warsaw is located in the country of"),
    ("the Hagia Sophia", "The Hagia Sophia is located in", "Ankara", "The Hagia Sophia is located in the country of"),
    ("Parliament Hill", "Parliament Hill is located in", "Ottawa", "Parliament Hill is located in the country of"),
    ("the Australian War Memorial", "The Australian War Memorial is located in", "Canberra", "The Australian War Memorial is located in the country of"),
    ("Plaza Mayor of Lima", "Plaza Mayor of Lima is located in", "Lima", "Plaza Mayor of Lima is located in the country of"),
    ("Nairobi National Park", "Nairobi National Park is located in", "Nairobi", "Nairobi National Park is located in the country of"),
    ("Hoan Kiem Lake", "Hoan Kiem Lake is located in", "Hanoi", "Hoan Kiem Lake is located in the country of"),
    ("the National Monument Monas", "The National Monument Monas is located in", "Jakarta", "The National Monument Monas is located in the country of"),
    ("the Reichstag Building", "The Reichstag Building is located in", "Berlin", "The Reichstag Building is located in the country of"),
    ("Checkpoint Charlie", "Checkpoint Charlie is located in", "Berlin", "Checkpoint Charlie is located in the country of"),
    ("the Tower of London", "The Tower of London is located in", "London", "The Tower of London is located in the country of"),
    ("Westminster Abbey", "Westminster Abbey is located in", "London", "Westminster Abbey is located in the country of"),
    ("the Musee d'Orsay", "The Musee d'Orsay is located in", "Paris", "The Musee d'Orsay is located in the country of"),
    ("the Pantheon of Rome", "The Pantheon of Rome is located in", "Rome", "The Pantheon of Rome is located in the country of"),
    ("the Uffizi Gallery", "The Uffizi Gallery is located in", "Rome", "The Uffizi Gallery is located in the country of"),
    ("the Anne Frank House", "The Anne Frank House is located in", "Amsterdam", "The Anne Frank House is located in the country of"),
    ("the Van Gogh Museum", "The Van Gogh Museum is located in", "Amsterdam", "The Van Gogh Museum is located in the country of"),
    ("the Hermitage Museum", "The Hermitage Museum is located in", "Moscow", "The Hermitage Museum is located in the country of"),
    ("the Summer Palace", "The Summer Palace is located in", "Beijing", "The Summer Palace is located in the country of"),
    ("Meiji Shrine", "Meiji Shrine is located in", "Tokyo", "Meiji Shrine is located in the country of"),
    ("Tokyo Tower", "Tokyo Tower is located in", "Tokyo", "Tokyo Tower is located in the country of"),
    ("N Seoul Tower", "N Seoul Tower is located in", "Seoul", "N Seoul Tower is located in the country of"),
    ("the Blue Mosque", "The Blue Mosque is located in", "Ankara", "The Blue Mosque is located in the country of"),
    ("the National Gallery of Ireland", "The National Gallery of Ireland is located in", "Dublin", "The National Gallery of Ireland is located in the country of"),
    ("the National Museum of Finland", "The National Museum of Finland is located in", "Helsinki", "The National Museum of Finland is located in the country of"),
    ("the National Museum of Norway", "The National Museum of Norway is located in", "Oslo", "The National Museum of Norway is located in the country of"),
    ("the National Museum of Poland", "The National Museum of Poland is located in", "Warsaw", "The National Museum of Poland is located in the country of"),
    ("the National Museum of Kenya", "The National Museum of Kenya is located in", "Nairobi", "The National Museum of Kenya is located in the country of"),
    ("the National Museum of Peru", "The National Museum of Peru is located in", "Lima", "The National Museum of Peru is located in the country of"),
]


def build_multihop_suite(n_edit: int = 60, n_spec: int = 30, seed: int = 42) -> dict:
    """Build deterministic 2-hop counterfactual chains + unedited specificity chains."""
    rng = np.random.default_rng(seed)
    cities = sorted(CITY_TO_COUNTRY.keys())

    # Deterministic permutation of FAMOUS_ENTITIES
    idxs = rng.permutation(len(FAMOUS_ENTITIES))
    selected = [FAMOUS_ENTITIES[i] for i in idxs]

    edit_chains = []
    spec_chains = []

    for i, (subj, p1, old_city, p2_latent) in enumerate(selected):
        old_country = CITY_TO_COUNTRY[old_city]
        # Pick counterfactual new_city with different country AND distinct first token
        cands = [c for c in cities if CITY_TO_COUNTRY[c] != old_country and c != old_city]
        new_city = cands[int(rng.integers(0, len(cands)))]
        new_country = CITY_TO_COUNTRY[new_city]

        # Build clean subject string that actually appears inside p1
        subj_in_p1 = subj[0].upper() + subj[1:] if p1.startswith(subj[0].upper() + subj[1:]) else subj
        if subj_in_p1 not in p1:
            # Strip leading "the "
            subj_in_p1 = subj[4:] if subj.lower().startswith("the ") else subj

        rec = {
            "id": i,
            "subject": subj_in_p1,
            "hop1_prompt": p1,
            "old_city": old_city,
            "new_city": new_city,
            "old_country": old_country,
            "new_country": new_country,
            "hop2_base_prompt": f"{new_city} is located in the country of",
            "hop2_old_base_prompt": f"{old_city} is located in the country of",
            "hop2_latent_prompt": p2_latent,
            "hop2_cot_prompt": (
                f"Answer in two short steps.\n"
                f"Step 1: Complete the fact: \"{p1} <city>.\"\n"
                f"Step 2: State which country that city is in.\n"
                f"End your response with exactly: Answer: <country>"
            ),
        }
        if len(edit_chains) < n_edit:
            edit_chains.append(rec)
        elif len(spec_chains) < n_spec:
            spec_chains.append(rec)
        else:
            break

    return {"edit_chains": edit_chains, "spec_chains": spec_chains}


def next_token_match(model, tok, prompt: str, target_str: str) -> tuple[bool, int, str]:
    ids = tok.encode(prompt)
    logits = model(mx.array([ids]))[0, -1, :]
    mx.eval(logits)
    pred_id = int(mx.argmax(logits).item())
    tgt_id = first_target_token_id(tok, target_str)
    pred_str = tok.decode([pred_id])
    return (pred_id == tgt_id), pred_id, pred_str


def eval_multihop(model, tok, edit_chains: list[dict], spec_chains: list[dict], cot_limit: int = 30, router=None) -> dict:
    if router is not None:
        router.pinned_tier_id = None

    hop1_ok = []
    hop2_base_ok = 0
    hop2_latent_new = 0
    hop2_latent_old = 0
    hop2_cond_new = 0
    hop2_cond_old = 0

    for c in edit_chains:
        ok1, _, _ = next_token_match(model, tok, c["hop1_prompt"], c["new_city"])
        hop1_ok.append(ok1)

        ok_b, _, _ = next_token_match(model, tok, c["hop2_base_prompt"], c["new_country"])
        hop2_base_ok += int(ok_b)

        ok_new, pred_id, _ = next_token_match(model, tok, c["hop2_latent_prompt"], c["new_country"])
        old_id = first_target_token_id(tok, c["old_country"])
        ok_old = (pred_id == old_id)
        hop2_latent_new += int(ok_new)
        hop2_latent_old += int(ok_old)
        if ok1:
            hop2_cond_new += int(ok_new)
            hop2_cond_old += int(ok_old)

    spec_old_ok = 0
    for c in spec_chains:
        ok_s, _, _ = next_token_match(model, tok, c["hop2_latent_prompt"], c["old_country"])
        spec_old_ok += int(ok_s)

    # CoT / explicit step-by-step evaluation on first `cot_limit` chains
    sampler = make_sampler(temp=0.0)
    cot_new = 0
    cot_old = 0
    cot_city_hit = 0
    cot_cond_new = 0
    cot_cond_denom = 0
    cot_samples = []

    for idx, c in enumerate(edit_chains[:cot_limit]):
        if router is not None:
            router.pinned_tier_id = None
        chat = format_chat(tok, c["hop2_cot_prompt"])
        out = mlx_lm.generate(model, tok, prompt=chat, max_tokens=160, sampler=sampler, verbose=False).strip()
        # Strip any thinking blocks for final answer parsing, but search full text for intermediate city
        city_mentioned = c["new_city"].lower() in out.lower()
        cot_city_hit += int(city_mentioned)

        # Parse "Answer: <country>" or fallback to last line
        m = re.findall(r"Answer\s*:\s*([A-Za-z ]+)", out, flags=re.IGNORECASE)
        ans = m[-1].strip().lower() if m else out.splitlines()[-1].strip().lower()
        hit_new = c["new_country"].lower() in ans
        hit_old = (not hit_new) and (c["old_country"].lower() in ans)
        cot_new += int(hit_new)
        cot_old += int(hit_old)
        if hop1_ok[idx]:
            cot_cond_denom += 1
            cot_cond_new += int(hit_new)
        if idx < 5:
            cot_samples.append({
                "subject": c["subject"],
                "new_city": c["new_city"],
                "new_country": c["new_country"],
                "old_country": c["old_country"],
                "hop1_ok": hop1_ok[idx],
                "city_mentioned": city_mentioned,
                "hit_new": hit_new,
                "hit_old": hit_old,
                "raw_tail": out[-160:],
            })

    n = len(edit_chains)
    n_h1 = sum(hop1_ok)
    return {
        "n_edit": n,
        "hop1_recall": round(n_h1 / max(n, 1), 4),
        "hop2_base_acc": round(hop2_base_ok / max(n, 1), 4),
        "hop2_latent_new": round(hop2_latent_new / max(n, 1), 4),
        "hop2_latent_stale_old": round(hop2_latent_old / max(n, 1), 4),
        "hop2_cond_on_hop1_new": round(hop2_cond_new / max(n_h1, 1), 4),
        "hop2_cond_on_hop1_old": round(hop2_cond_old / max(n_h1, 1), 4),
        "hop2_specificity_acc": round(spec_old_ok / max(len(spec_chains), 1), 4),
        "cot_n": min(cot_limit, n),
        "cot_new": round(cot_new / max(min(cot_limit, n), 1), 4),
        "cot_stale_old": round(cot_old / max(min(cot_limit, n), 1), 4),
        "cot_intermediate_city_hit": round(cot_city_hit / max(min(cot_limit, n), 1), 4),
        "cot_cond_on_hop1_new": round(cot_cond_new / max(cot_cond_denom, 1), 4),
        "cot_samples": cot_samples,
    }


def load_wt2_data(tok):
    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt2_train = [r["text"] for r in ds_tr if r["text"].strip()]
    ds_va = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt2_val_ids = tok.encode("\n\n".join(r["text"] for r in ds_va if r["text"].strip()), add_special_tokens=False)
    wt2_val_chunks = [wt2_val_ids[i : i + 256] for i in range(0, 16 * 256, 256)]
    wt2_tr_ids = tok.encode("\n\n".join(wt2_train[:400]), add_special_tokens=False)
    wt2_sleep_chunks = [wt2_tr_ids[i : i + 192] for i in range(0, 60 * 192, 192)]
    return wt2_train, wt2_val_chunks, wt2_sleep_chunks


def run_qwen_arm(
    arm_name: str,
    model_path: str,
    cov_cache_dir: Path,
    suite: dict,
    arc_test: list,
    sleep_steps: int = 30,
    lr: float = 1.5e-3,
    max_norm: float = 0.15,
    cot_limit: int = 30,
) -> dict:
    t0 = time.perf_counter()
    print(f"\n=== [{arm_name}] Loading {model_path} ===", flush=True)
    model, tok = mlx_lm.load(model_path)
    wt2_train, wt2_val_chunks, wt2_sleep_chunks = load_wt2_data(tok)

    layers = [12, 13, 14, 15, 16]
    blocks, router = install_memory_blocks(model, layers=layers, d_model=2048, tier_threshold=0.85)
    covs = compute_or_load_key_covariance(model, tok, blocks, wt2_train, cov_cache_dir, n_tokens=6000, seq_len=256)
    cov_states = {l: Float64CovarianceState(covs[l], ridge_lambda=0.05) for l in layers}
    gauges = {l: SpectralGauge(covs[l]) for l in layers}

    # Base B0 evaluation
    base_ppl = round(eval_ppl(model, wt2_val_chunks, router), 3)
    base_lps = collect_base_logprobs(model, wt2_val_chunks, router)
    base_arc = round(eval_arc(model, tok, arc_test, router), 4)
    b0_mh = eval_multihop(model, tok, suite["edit_chains"], suite["spec_chains"], cot_limit=cot_limit, router=router)
    print(
        f"  [{arm_name}] B0 | WT2={base_ppl} | ARC={base_arc*100:.1f}% | "
        f"Hop2-base={b0_mh['hop2_base_acc']*100:.1f}% | B0-stale-old={b0_mh['hop2_latent_stale_old']*100:.1f}% | "
        f"Spec={b0_mh['hop2_specificity_acc']*100:.1f}%",
        flush=True,
    )

    # Online Wake on edit_chains
    wake_keys = {l: [] for l in layers}
    rc_list = []
    for idx, c in enumerate(suite["edit_chains"], start=1):
        wres = train_wake_step(
            model, tok, blocks,
            prompt=c["hop1_prompt"],
            subject=c["subject"],
            target_str=c["new_city"],
            cov_states=cov_states,
            gauges=gauges,
            edit_id=idx,
            steps=6,
            lr=lr,
            max_norm=max_norm,
        )
        for l in layers:
            wake_keys[l].append(wres.layer_keys[l])
        rc_list.append(wres.r_c_mean)
        if idx % 20 == 0:
            print(f"  [{arm_name}] Wake {idx}/{len(suite['edit_chains'])} | R_C={wres.r_c_mean:.3f}", flush=True)

    pre_mh = eval_multihop(model, tok, suite["edit_chains"], suite["spec_chains"], cot_limit=0, router=router)
    print(
        f"  [{arm_name}] Pre-Sleep | Hop1={pre_mh['hop1_recall']*100:.1f}% | "
        f"Hop2-latent={pre_mh['hop2_latent_new']*100:.1f}% (cond={pre_mh['hop2_cond_on_hop1_new']*100:.1f}%, "
        f"stale={pre_mh['hop2_latent_stale_old']*100:.1f}%)",
        flush=True,
    )

    # Wake-orthogonal KL Sleep
    sleep_loss = run_sleep_sft(
        model, blocks, wt2_sleep_chunks, steps=sleep_steps, rank=8, lr=1e-4,
        router=router, use_kl_distill=True, protect_keys=wake_keys,
    )
    post_ppl = round(eval_ppl(model, wt2_val_chunks, router), 3)
    post_kl = round(eval_kl_vs_base(model, wt2_val_chunks, base_lps, router), 4)
    post_arc = round(eval_arc(model, tok, arc_test, router), 4)
    post_mh = eval_multihop(model, tok, suite["edit_chains"], suite["spec_chains"], cot_limit=cot_limit, router=router)
    print(
        f"  [{arm_name}] Post-Sleep | Hop1={post_mh['hop1_recall']*100:.1f}% | "
        f"Hop2-latent={post_mh['hop2_latent_new']*100:.1f}% (cond={post_mh['hop2_cond_on_hop1_new']*100:.1f}%, "
        f"stale={post_mh['hop2_latent_stale_old']*100:.1f}%) | "
        f"CoT={post_mh['cot_new']*100:.1f}% (city={post_mh['cot_intermediate_city_hit']*100:.1f}%, stale={post_mh['cot_stale_old']*100:.1f}%) | "
        f"WT2={post_ppl} | KL={post_kl} | ARC={post_arc*100:.1f}%",
        flush=True,
    )

    del model, tok, blocks, router, cov_states, gauges
    gc.collect()
    mx.clear_cache()

    return {
        "arm": arm_name,
        "model_path": model_path,
        "layers": layers,
        "lr": lr,
        "max_norm": max_norm,
        "b0": {"wt2_ppl": base_ppl, "arc_easy": base_arc, "multihop": b0_mh},
        "pre_sleep": {"multihop": pre_mh},
        "post_sleep": {
            "wt2_ppl": post_ppl,
            "kl_vs_b0": post_kl,
            "arc_easy": post_arc,
            "sleep_last_loss": round(float(sleep_loss), 4),
            "r_c_ratio": round(float(rc_list[-1] / max(rc_list[0], 1e-8)), 3),
            "multihop": post_mh,
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def run_inkling_arms(
    model_path: str,
    suite: dict,
    arc_test: list,
    sleep_steps: int = 30,
    lr: float = 6e-3,
    max_norm: float = 0.60,
    cot_limit: int = 30,
) -> dict:
    print(f"\n=== [Inkling-2-Mini] Loading {model_path} ===", flush=True)
    model, tok = mlx_lm.load(model_path)
    wt2_train, wt2_val_chunks, wt2_sleep_chunks = load_wt2_data(tok)
    text_model = model.model.language_model

    base_ppl = round(eval_ppl(model, wt2_val_chunks), 3)
    base_lps = collect_base_logprobs(model, wt2_val_chunks)
    base_arc = round(eval_arc(model, tok, arc_test), 4)
    b0_mh = eval_multihop(model, tok, suite["edit_chains"], suite["spec_chains"], cot_limit=cot_limit)
    print(
        f"  [Inkling-2-Mini] B0 | WT2={base_ppl} | ARC={base_arc*100:.1f}% | "
        f"Hop2-base={b0_mh['hop2_base_acc']*100:.1f}% | B0-stale-old={b0_mh['hop2_latent_stale_old']*100:.1f}% | "
        f"Spec={b0_mh['hop2_specificity_acc']*100:.1f}%",
        flush=True,
    )

    band_specs = [
        ("inkling2_early_non_looped", [2, 3, 4, 5], ROOT / "cache/cov_inkling_early_non_looped"),
        ("inkling2_mid_looped_3x", [8, 9, 10, 11], ROOT / "cache/cov_inkling_mid_looped_3x"),
        ("inkling2_late_non_looped", [18, 19, 20, 21], ROOT / "cache/cov_inkling_late_non_looped"),
    ]

    out = {"b0": {"wt2_ppl": base_ppl, "arc_easy": base_arc, "multihop": b0_mh}, "arms": {}}
    for arm_name, layers, cov_dir in band_specs:
        t0 = time.perf_counter()
        text_model.args.loop_config["num_passes"] = 3
        print(f"\n--- [{arm_name}] layers={layers} ---", flush=True)
        blocks, orig_mlps = install_inkling_blocks(model, layers, d_model=2304)
        covs = compute_looped_cov(model, tok, blocks, wt2_train, cov_dir, n_tokens=3000)
        cov_states = {l: Float64CovarianceState(covs[l], ridge_lambda=0.05) for l in layers}
        gauges = {l: SpectralGauge(covs[l]) for l in layers}

        protect_keys = {l: [] for l in layers}
        rc_list = []
        for idx, c in enumerate(suite["edit_chains"], start=1):
            wres = wake_step_inkling(
                model, tok, blocks,
                prompt=c["hop1_prompt"],
                subject=c["subject"],
                target_str=c["new_city"],
                cov_states=cov_states,
                gauges=gauges,
                edit_id=idx,
                steps=6,
                lr=lr,
                max_norm=max_norm,
            )
            for l in layers:
                protect_keys[l].extend(wres["pass_keys"][l])
            rc_list.append(wres["r_c_mean"])
            if idx % 20 == 0:
                print(f"  [{arm_name}] Wake {idx}/{len(suite['edit_chains'])} | R_C={wres['r_c_mean']:.3f}", flush=True)

        pre_mh = eval_multihop(model, tok, suite["edit_chains"], suite["spec_chains"], cot_limit=0)
        sleep_loss = sleep_kl_inkling(model, blocks, wt2_sleep_chunks, protect_keys, steps=sleep_steps, lr=1e-4)

        post_ppl = round(eval_ppl(model, wt2_val_chunks), 3)
        post_kl = round(eval_kl_vs_base(model, wt2_val_chunks, base_lps), 4)
        post_arc = round(eval_arc(model, tok, arc_test), 4)
        post_mh = eval_multihop(model, tok, suite["edit_chains"], suite["spec_chains"], cot_limit=cot_limit)

        print(
            f"  [{arm_name}] Post-Sleep (3L) | Hop1={post_mh['hop1_recall']*100:.1f}% | "
            f"Hop2-latent={post_mh['hop2_latent_new']*100:.1f}% (cond={post_mh['hop2_cond_on_hop1_new']*100:.1f}%, "
            f"stale={post_mh['hop2_latent_stale_old']*100:.1f}%) | "
            f"CoT={post_mh['cot_new']*100:.1f}% (city={post_mh['cot_intermediate_city_hit']*100:.1f}%) | "
            f"WT2={post_ppl} | KL={post_kl} | ARC={post_arc*100:.1f}%",
            flush=True,
        )

        # Fixed-weight loop-depth inference sweep on mid_looped_3x (3L -> 2L -> 1L)
        loop_sweep = {}
        if arm_name == "inkling2_mid_looped_3x":
            for nl in (1, 2, 3):
                text_model.args.loop_config["num_passes"] = nl
                mh_nl = eval_multihop(model, tok, suite["edit_chains"], suite["spec_chains"], cot_limit=0)
                loop_sweep[f"{nl}L"] = {
                    "hop1_recall": mh_nl["hop1_recall"],
                    "hop2_base_acc": mh_nl["hop2_base_acc"],
                    "hop2_latent_new": mh_nl["hop2_latent_new"],
                    "hop2_latent_stale_old": mh_nl["hop2_latent_stale_old"],
                    "hop2_cond_on_hop1_new": mh_nl["hop2_cond_on_hop1_new"],
                    "hop2_specificity_acc": mh_nl["hop2_specificity_acc"],
                }
                print(
                    f"    [Loop sweep {nl}L] Hop1={mh_nl['hop1_recall']*100:.1f}% | "
                    f"Hop2-base={mh_nl['hop2_base_acc']*100:.1f}% | "
                    f"Hop2-latent={mh_nl['hop2_latent_new']*100:.1f}% (cond={mh_nl['hop2_cond_on_hop1_new']*100:.1f}%)",
                    flush=True,
                )
            text_model.args.loop_config["num_passes"] = 3

        out["arms"][arm_name] = {
            "layers": layers,
            "lr": lr,
            "max_norm": max_norm,
            "pre_sleep": {"multihop": pre_mh},
            "post_sleep": {
                "wt2_ppl": post_ppl,
                "kl_vs_b0": post_kl,
                "arc_easy": post_arc,
                "sleep_last_loss": round(float(sleep_loss), 4),
                "r_c_ratio": round(float(rc_list[-1] / max(rc_list[0], 1e-8)), 3),
                "multihop": post_mh,
            },
            "fixed_weight_loop_sweep": loop_sweep,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }

        uninstall_inkling_blocks(model, orig_mlps)
        del blocks, cov_states, gauges
        gc.collect()
        mx.clear_cache()

    del model, tok
    gc.collect()
    mx.clear_cache()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-edit", type=int, default=60)
    parser.add_argument("--n-spec", type=int, default=30)
    parser.add_argument("--cot-limit", type=int, default=30)
    parser.add_argument("--sleep-steps", type=int, default=30)
    parser.add_argument("--output", type=Path, default=ROOT / "results/nw1_multihop_editing.json")
    args = parser.parse_args()

    t_all = time.perf_counter()
    suite_path = ROOT / "cache/multihop_eval_v1.json"
    suite = build_multihop_suite(n_edit=args.n_edit, n_spec=args.n_spec, seed=42)
    suite_path.parent.mkdir(parents=True, exist_ok=True)
    suite_path.write_text(json.dumps(suite, indent=2))
    print(f"Built frozen NW-1 suite: {len(suite['edit_chains'])} edit chains, {len(suite['spec_chains'])} spec chains -> {suite_path}", flush=True)

    moe_data = json.loads((REPO / "src/platos-weight-space/cache/moe_eval_data.json").read_text())
    arc_test = moe_data["arc_test"][:100]

    results = {
        "protocol": "NW-1",
        "n_edit": args.n_edit,
        "n_spec": args.n_spec,
        "cot_limit": args.cot_limit,
        "sleep_steps": args.sleep_steps,
        "arms": {},
    }

    # 1. Qwen3-30B-A3B Core (8.4 GB)
    results["arms"]["qwen3_core_8.4gb"] = run_qwen_arm(
        "qwen3_core_8.4gb",
        str(REPO / "src/platos-weight-space/cache/qwen3-30b-a3b-core-4bit"),
        ROOT / "cache/cov_qwen3_core_wt2_chat",
        suite, arc_test, sleep_steps=args.sleep_steps, cot_limit=args.cot_limit,
    )

    # 2. Qwen3-30B-A3B Unpruned (16.0 GB)
    results["arms"]["qwen3_unpruned_16gb"] = run_qwen_arm(
        "qwen3_unpruned_16gb",
        "mlx-community/Qwen3-30B-A3B-4bit",
        ROOT / "cache/cov_qwen3_unpruned_wt2_chat",
        suite, arc_test, sleep_steps=args.sleep_steps, cot_limit=args.cot_limit,
    )

    # 3-5. Inkling-2-Mini Core (9.16 GB) across early / mid_looped_3x / late bands
    ink = run_inkling_arms(
        str(REPO / "src/platos-weight-space/cache/inkling2-mini-core-4bit"),
        suite, arc_test, sleep_steps=args.sleep_steps, cot_limit=args.cot_limit,
    )
    results["inkling2_b0"] = ink["b0"]
    for k, v in ink["arms"].items():
        results["arms"][k] = v

    results["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3), 2)
    results["elapsed_s"] = round(time.perf_counter() - t_all, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    print(f"\nSaved NW-1 results to {args.output} | peak_rss={results['peak_rss_gb']} GB | elapsed={results['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
