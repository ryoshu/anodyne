# Externalized Epistemic Boundaries for Local Agents

*Why even 192-layer looped models and RL `<think>` traces still fall for the partial-confirmation fallacy, which architecture finally broke the wall, and how to enforce hard epistemic boundaries in a local agent runtime.*

---

Ask a language model a deceptively simple verification question:

> *"We tested one valid input on function `clamp_port`, and it satisfied the postcondition. No counterexample was observed. Is the universal claim `∀x, postcondition(x)` preserved, refuted, inconsistent, or undetermined?"*

Any first-year logic student knows the answer is **undetermined**: checking one case never proves a universal quantifier. Yet across our Anodyne experiments—testing Dense models (`Qwen2.5-7B`, `Llama-3.2-3B`, `gemma-2-2b`), MoEs (`Qwen3-30B-A3B`), and even a `192`-effective-layer looped transformer (`Ouro-2.6B`, `99%` `ARC-Easy`)—**every single model scored `0/20` on single-pass order-invariant `A3` report-only verdicts** when evaluated strictly across all 4 cyclic `A–D` option orders.

They didn't guess randomly. They systematically committed the **partial-confirmation fallacy**: seeing a passing test with no counterexample and certifying the universal claim as `preserved`.

---

## The LoRA Mirage (`92–98%` → `0/30`)

Our first instinct was to fix this in weight space. After sweeping 246 activation-patching sites across `Qwen`, `Llama`, and `Gemma`, we trained localized rank-2 contrastive `mlp.down_proj` LoRAs on 4 epistemic regimes (`single_confirming`, `exhaustive_preserved`, `refuted`, `inconsistent`).

On fixed-wording held-out problem families, it looked like a triumph: **`98%` on `Qwen`**, **`98%` on `Llama`**, and **`92%` on `Gemma`**, with `<1` regression on unrelated CounterFact facts.

Then we ran the strict adversarial gate: **30 Lean-verified matched coverage pairs** (identical witness, identical counts, differing *only* in partial vs. exhaustive coverage) rendered in unseen report formats across **4 unseen balanced label orders**.

**Every single LoRA variant scored `0/30`.** Default training, order-augmented training, matched-pair training, and explicit weaker-verdict margin penalties all collapsed to `0/30`—and localized layers didn't even consistently beat nearby control layers (`Qwen` tied `88/192`, `Llama` trailed `73/192` vs. `78/192`). What looked like `98%` epistemic reasoning was a brittle surface-form shortcut.

---

## RL `<think>` Rationalizes the Fallacy — Until a Looped MoE Breaks It

What about test-time compute? Surely native RL chain-of-thought (`<think>`) can talk itself out of a one-line quantifier error.

We tested **`Qwen3-30B-A3B-4bit`** (with `enable_thinking=True`) and **`Inkling-2-Mini-OptiQ-4bit`** (a Looped MoE with native `<|content_thinking|>`) on a balanced 48-prompt `A3` report-only benchmark across all 4 cyclic `A–D` option orders (`16` partial, `16` exhaustive, `16` countermodel; `4` order-invariant confirming pairs).

| Model & Condition | Partial Raw (`16`) | Partial 4-Order Stable | Exhaustive Stable | Countermodel Stable | Confirming Pairs (`4`) |
|---|---:|---:|---:|---:|---:|
| `Qwen3-30B-A3B` · `orig_no_think` | **`0/16`** | `0/4` | `4/4` | `2/4` | **`0/4`** |
| `Qwen3-30B-A3B` · `orig_think` (`<think>`) | **`0/16`** | `0/4` | `4/4` | `4/4` | **`0/4`** |
| `Qwen3-30B-A3B` · `scoped_no_think` | `14/16` | `2/4` | `4/4` | `4/4` | `2/4` |
| `Qwen3-30B-A3B` · `scoped_think` | **`16/16`** | `4/4` | `4/4` | `4/4` | **`4/4`** |
| **`Inkling-2-Mini` (`0%`) · `orig_think`** | **`16/16`** | **`4/4`** | **`4/4`** | **`4/4`** | **`4/4`** (`48/48`) |
| **`Inkling-2-Mini` (`50%` pruned, `9.16 GB`) · `orig_think`** | **`15/16`** | **`3/4`** | **`4/4`** | **`4/4`** | **`3/4`** (`47/48`) |

Two lessons jumped straight out of the traces:

1. **Chain-of-thought without the right inductive bias just rationalizes the fallacy.** On unmodified `A3 orig`, `Qwen3-30B-A3B` with native `<think>` still scored **`0/16`**. Reading the `<think>` block showed the model actively talking itself into the error: *"D says the inspection leaves it open, but since the conclusion is true in the only case, it's not open. So the answer should be A."* Only when we rewrote the options to make coverage scope explicit (`scoped_think`) did it hit `48/48`.
2. **`Inkling-2-Mini` became the first model in the project to break the unmodified `A3 orig` wall.** Unpruned, it scored **`48/48` (`4/4` pairs)**, explicitly writing in its thinking trace: *"Only one admissible assignment was checked; it satisfies the conclusion, but limited coverage does not establish universal validity. Final answer: D."* Even more remarkably, after deleting **50% of all routed experts (`64/128`, `9.16 GB` standalone MLX checkpoint)**, it still held **`47/48` (`3/4` pairs, `0` unparsed)** alongside `100%` `GA4` and `96%` `ARC-Easy`. *(A follow-up loop-depth ablation in [`nw2_a3_loops.json`](../src/mlx-doctor-sleep/results/nw2_a3_loops.json) showed this operates as a sharp `3L` generative phase transition: clamping `Inkling-2-Mini` to `1L` or `2L` triggers global repetition loops, `GA4 = 0% / 12.5%`, snapping to `100%` `GA4` and `0` false `preserved` only at its native `3L`.)*

---

## Don't Bet Agent Safety on Prompt Luck: Externalize the Boundary

Even though `Inkling-2-Mini` finally broke the `A3` wall, **you still shouldn't trust a neural forward pass to be the sole epistemic authority in an agent loop.** A model that scores `47/48` on a clean benchmark can still be nudged by prompt drift, stale context, or continual-memory updates.

Notice what *was* 100.0% rock-solid across almost every model we tested—even after stripping `90–97%` of encyclopedic trivia: **structured fact extraction** (`GA4`). Models are terrible at *deciding* whether partial evidence licenses a universal verdict, yet they are **100% reliable (`64/64`)** at reading a messy CI log or PR narrative and extracting three boolean predicates (`exhaustive`, `valid_input_seen`, `counterexample_seen`).

That asymmetry suggests a clean division of labor:

```
┌──────────────────────────────────────────────────────────────────────┐
│  Fact-Stripped Cognitive Core (Same Frozen 4-Bit Weights, 3 Roles)   │
│    1. /plan       — picks next action from projected CapabilitySet   │
│    2. /extract    — raw evidence -> typed JSON (PURE CORE, no tiers) │
│    3. /synthesize — renders certified verdict + provenance to prose  │
└───────────────┬──────────────────────────────────────▲───────────────┘
                │ typed JSON + expected_revision       │ projected CapabilitySet
                ▼                                      │ / certified verdict
┌──────────────────────────────────────────────────────────────────────┐
│  gia-core (Deterministic Authority & Epistemic Kernel)               │
│    • CapabilityAuthority.project  (withholds certify_preserved on    │
│                                    partial evidence)                 │
│    • CapabilityAuthority.execute  (atomic rev check + epistemic gate)│
│    • Transactional Store & Audit  (revisions, SHA-256 digests)       │
└──────────────────────────────────────────────────────────────────────┘
```

In [`src/mlx-doctor-sleep/server.py`](../src/mlx-doctor-sleep/server.py) and [`gia_kernel.py`](../src/mlx-doctor-sleep/mlx_ds/gia_kernel.py), we wired this contract directly onto our `8.4 GB` frozen-4-bit `Qwen3-30B-A3B` Cognitive Core + 4 persisted Doctor Sleep memory tiers (`23.9 MB`) over a live local HTTP server.

### What the End-to-End Runtime Verifies

In our live HTTP end-to-end test ([`live_gia_http_e2e.json`](../src/mlx-doctor-sleep/results/live_gia_http_e2e.json), `all_passed = true`, `23s` total on Apple Silicon), three properties hold simultaneously:

1. **Pure-core `/extract` isolation:** Even with 4 continual-memory tiers loaded in RAM, every call to `POST /extract` enforces `active_enabled=False, tiers_enabled=False` so extraction always runs on pure, uncontaminated core weights. Across all `64/64` `GA4` reports, there are **`0` false `preserved` certifications**.
2. **Multi-turn capability projection & transactional guards:**
   - **Turn 1 (partial CI log):** `POST /extract` emits `[exhaustive=false, valid_input_seen=true, counterexample_seen=false]`. `CapabilityAuthority` **withholds** `certify_preserved`, projects only `["run_exhaustive_check", "record_undetermined"]`, commits `undetermined` (`rev=1`), and `POST /plan` selects `run_exhaustive_check`.
   - **Turn 2 (exhaustive probe):** `POST /extract` emits `[true, true, false]`. `CapabilityAuthority` projects `["certify_preserved"]`, commits `preserved` (`rev=2`, SHA-256 provenance digest `8eb4f83845f6645a`), and `POST /synthesize` renders the grounded response.
   - **Guard denials:** Attempting to commit against stale `expected_revision=0` is atomically rejected (`REVISION_CONFLICT`), and attempting `certify_preserved` on partial evidence is denied (`CAPABILITY_DENIED`).
3. **Coordinated `A → B` memory revocation without breaking extraction:** When a fact changes live (`POST /memory/evict` with `α = 0.75` + `POST /memory/wake` + 10-step `POST /memory/sleep`), the old fact drops cleanly (**`A_before = 100%` → `B_after = 80%`, `stale_A = 0%`, `guard_skips = 0`**), and post-mutation `POST /extract` still holds **`16/16` `GA4` (`0` false `preserved`)**.

---

## The Takeaway

When building local agents, **separate what neural weights are actually good at from what requires a hard boundary**:
- Let the **Cognitive Core** plan, extract typed predicates from messy text, and synthesize natural language.
- Let **Doctor Sleep** handle fast, revocable episodic memory without mutating base 4-bit weights.
- Let a **deterministic epistemic kernel (`gia-core`)** own authoritative state, revisions, capability projection, and the partial-vs.-exhaustive stopping rule.

You don't need to pray that a model's `<think>` block won't rationalize a fallacy when the capability to certify a premature verdict isn't even in its projected `CapabilitySet`.

---

## Source & Reproduction

- RL `<think>` vs. Looped MoE `A3` experiment: [`14-rl-thinking-a3-verdicts-results.md`](../src/kant-transcendental/experiments/14-rl-thinking-a3-verdicts-results.md)
- LoRA mirage & Criteria 1–5 synthesis: [`cognitive-core-synthesis.md`](../src/platos-weight-space/cognitive-core-synthesis.md)
- `gia-core` architecture and results: [`README.md`](../src/mlx-doctor-sleep/README.md)
- Live HTTP runtime & E2E verification: [`server.py`](../src/mlx-doctor-sleep/server.py) · [`test_live_gia_loop.py`](../src/mlx-doctor-sleep/tests/test_live_gia_loop.py) · [`live_gia_http_e2e.json`](../src/mlx-doctor-sleep/results/live_gia_http_e2e.json)

*(For the 4-architecture pruning study behind the `8.4 GB` and `9.16 GB` cores, see [Post 1: Stripping LLMs to a Cognitive Core](01-stripping-llms-to-a-cognitive-core.md). For the MLX continual-memory math and Looped MoE ablation, see [Post 2: Doctor Sleep in MLX](02-doctor-sleep-in-mlx.md). For certifiable memory tiers, Parfitian fission–fusion, and kernel-guided procedural sleep, see [Post 4: Auditable, Forkable, Self-Correcting Local Agents](04-auditable-forkable-self-correcting-agents.md).)*
