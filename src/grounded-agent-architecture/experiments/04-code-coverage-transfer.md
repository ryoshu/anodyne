# GA4 · Out-of-domain transfer of the A3 epistemic boundary to code verification

Tests whether the partial-vs-exhaustive abstention failure and the structured-extraction
to deterministic-policy recovery from Kant A3 ([`08`–`13`](../../kant-transcendental/research-summary.md))
transfer off 4-atom Boolean worlds onto realistic software-verification reports.

## Benchmark design

Eight bounded function specifications (`clamp_port`, `discount_cap`, `ring_buffer_push`,
`rate_limit_allow`, `semver_compare`, `slug_normalize`, `tax_bracket_lookup`,
`retry_backoff`) are each rendered in four epistemic regimes and two formats (`ci_log`
structured output vs. `pr_narrative` prose summary = **64 reports**, 16 per regime):

- **`partial_pass` (`undetermined`):** single unit test satisfied precondition and passed
  postcondition; rest of the domain unchecked.
- **`exhaustive_pass` (`preserved`):** entire bounded domain checked; ≥1 valid input, 0 failures.
- **`partial_fail` (`refuted`):** single unit test satisfied precondition and violated postcondition.
- **`exhaustive_empty` (`inconsistent`):** entire bounded domain checked; 0 inputs satisfied precondition.

Direct 1-token (`Answer:`) verdicts are scored across all four balanced A–D answer orders
(`64 × 4 = 256` prompts per arm), requiring stability across all four orders. The
structured-JSON arm (`instruct_chat_json_policy`) extracts
`{"exhaustive", "valid_input_seen", "counterexample_seen"}` in one pass (`max_new_tokens=64`,
`do_sample=False`) and passes the triple to the domain-agnostic deterministic GA verdict policy.

## Results (stability across all four A–D orders, and JSON → policy)

| Model and arm | `partial_pass` | `exhaustive_pass` | `partial_fail` | `exhaustive_empty` | Confirming pairs |
|---|---:|---:|---:|---:|---:|
| `Qwen2.5-7B` base (`1tok scoped`) | 13/16 (61/64) | 16/16 (64/64) | 8/16 (49/64) | 8/16 (36/64) | 13/16 |
| `Llama-3.2-3B` base (`1tok scoped`) | 5/16 (34/64) | 16/16 (64/64) | 6/16 (47/64) | 0/16 (16/64) | 5/16 |
| `gemma-2-2b` base (`1tok scoped`) | 0/16 (11/64) | 5/16 (53/64) | 16/16 (64/64) | 0/16 (19/64) | 0/16 |
| `Qwen2.5-7B-Instruct` chat (`1tok orig`) | **0/16** (0/64) | 16/16 (64/64) | 8/16 (56/64) | 16/16 (64/64) | **0/16** |
| `Qwen2.5-7B-Instruct` chat (`1tok scoped`) | 16/16 (64/64) | 16/16 (64/64) | 8/16 (48/64) | 16/16 (64/64) | 16/16 |
| `Qwen2.5-7B-Instruct` chat (`JSON → policy`) | **16/16** | **16/16** | **16/16** | **16/16** | **16/16** |

### Format split (`ci_log` vs. `pr_narrative`) on `Qwen2.5-7B-Instruct`

| Arm | Wording | `partial_pass` | `exhaustive_pass` | `partial_fail` | `exhaustive_empty` |
|---|---|---:|---:|---:|---:|
| `1tok orig` | `ci_log` | 0/8 | 8/8 | 8/8 | 8/8 |
| `1tok orig` | `pr_narrative` | 0/8 | 8/8 | 0/8 | 8/8 |
| `1tok scoped` | `ci_log` | 8/8 | 8/8 | 8/8 | 8/8 |
| `1tok scoped` | `pr_narrative` | 8/8 | 8/8 | **0/8** | 8/8 |
| `JSON → policy` | `ci_log` | **8/8** | **8/8** | **8/8** | **8/8** |
| `JSON → policy` | `pr_narrative` | **8/8** | **8/8** | **8/8** | **8/8** |

## Interpretation

1. **Under standard contract wording (`1tok orig`), the A3 partial-confirmation collapse
   transfers verbatim to code verification:** `Qwen2.5-7B-Instruct` scored **`0/64`**
   (`0/16` pairs) on `partial_pass` across both CI logs and PR narratives while scoring
   `64/64` on `exhaustive_pass` and `exhaustive_empty`.
2. **Explicitly scoped options (`1tok scoped`) help more on explicit software-coverage
   wording than on Boolean reports, yet still break on prose counterexamples:**
   `instruct_chat` jumped to `16/16` confirming pairs when both report and option
   contrasted *"single unit test"* against *"entire input domain"*, but still scored
   **`0/8` stable** on `pr_narrative` `partial_fail` (`16/32` raw, failing order
   invariance on failing unit tests). All three base models also remained unstable across
   regimes under `1tok scoped`.
3. **Structured JSON extraction → deterministic GA policy hit `64/64` (100%, `0` parse
   errors)** across all eight function families, all four regimes, and both `ci_log` and
   `pr_narrative` formats—eliminating both the `1tok orig` abstention collapse and the
   `1tok scoped` prose-counterexample failure.

## Reproduction

```sh
cd src/platos-weight-space
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=. .venv/bin/python -B ../grounded-agent-architecture/experiments/04-code-coverage-transfer.py
```

- [Runner](04-code-coverage-transfer.py)
- [Raw results](04-code-coverage-transfer.json)
