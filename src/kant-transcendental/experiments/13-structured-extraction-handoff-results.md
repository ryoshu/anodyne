# A3 13 · Structured-JSON extraction into the deterministic verdict policy

In [`11`](11-evidence-handoff-results.md), binary 1-token (`Answer:`) extraction fed into
the deterministic policy passed `10/10` confirming pairs on `log` reports (`3/5`
countermodels) but `0/10` on `narrative` reports. In [`12`](12-readout-and-family-controls-results.md),
brief free generation reduced narrative extraction errors, though `14/20` partial-narrative
scope queries hit the 96-token budget before printing a final letter.

This run replaces the three separate A/B queries with a **single structured-JSON
extraction pass** (`max_new_tokens=64`, `do_sample=False`, `0` parse errors) on
`Qwen2.5-7B-Instruct` (native chat) over all 50 Lean-verified reports from `09` plus 2
exhaustive-empty controls (`52` reports total). The extracted Boolean triple
`{"exhaustive", "admissible_seen", "countermodel_seen"}` is passed directly to the same
deterministic `policy()` from `11`. Because the schema has no multiple-choice answer order,
it eliminates A–D / A–B option-position sensitivity by construction.

## Results (`52` reports, `0` parse errors)

| Wording | Partial confirmation (`undetermined`) | Exhaustive confirmation (`preserved`) | Partial countermodel (`refuted`) | Exhaustive empty (`inconsistent`) | Confirming pairs | Overall |
|---|---:|---:|---:|---:|---:|---:|
| `log` | **10/10** | **10/10** | **5/5** | **1/1** | **10/10** | **26/26** |
| `narrative` | **10/10** | **10/10** | 0/5 | **1/1** | **10/10** | 21/26 |
| **Combined** | **20/20** | **20/20** | **5/10** | **2/2** | **20/20** | **47/52** |

## Residual error analysis

All 5 errors in the 52-report run had the exact same signature: on the 5 `narrative`
countermodel reports (*"The conclusion was true in 0 and false in 1 of the assignments that
satisfied the assumptions"*), `Qwen2.5-7B-Instruct` extracted `[False, True, False]`
(`countermodel_seen: false`), causing the deterministic policy to return `undetermined`
rather than `refuted`. Importantly, it produced **zero false `preserved` verdicts** and
**zero invalid triples** across all 52 reports.

## Interpretation

Switching from forced 1-token A/B extraction (`11`) to a single structured-JSON extraction
pass into the deterministic policy lifted:
- **Confirming pairs** from `10/20` (`10/10` `log`, `0/10` `narrative`) to **`20/20`** (`10/10` `log`, `10/10` `narrative`),
- **`log` reports overall** from `23/25` (`3/5` countermodels) to **`26/26` (100%)**, and
- **Parse reliability** to `52/52` (`0` parse errors, vs. `16/180` truncations in `12`'s
  free-form CoT extraction).

This completes the A3 architectural recipe: keep the LLM on structured fact extraction and
delegate the universal-vs-partial verdict boundary to a deterministic policy kernel.
Out-of-domain transfer of this recipe to software-verification reports is tested in
[GA4 (`04-code-coverage-transfer`)](../../grounded-agent-architecture/experiments/04-code-coverage-transfer.md).

## Reproduction

```sh
cd src/platos-weight-space
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=. .venv/bin/python -B ../kant-transcendental/experiments/13-structured-extraction-handoff.py
```

- [Runner](13-structured-extraction-handoff.py)
- [Raw results](13-structured-extraction-handoff.json)
