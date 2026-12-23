# Experiment 14: Native RL Thinking (`<think>`) on A3 Verdicts & Inkling-2-Mini GA4

- **Script:** [14-rl-thinking-a3-verdicts.py](14-rl-thinking-a3-verdicts.py)
- **Raw results:** [14-rl-thinking-a3-verdicts.json](14-rl-thinking-a3-verdicts.json)
- **Date:** 2026-12-23
- **Hardware:** Apple M5 Pro (48 GB unified memory, MLX 4-bit)

## Research Questions

1. **Does native RL chain-of-thought (`<think>`) finally break the `0/20` order-invariant A3 report-only partial-confirmation wall** on `mlx-community/Qwen3-30B-A3B-4bit` (`enable_thinking=False` vs. `True`, original vs. scope-conditioned options) and `mlx-community/Inkling-2-Mini-OptiQ-4bit` (looped MoE, native `<|content_thinking|>`, original options)?
2. **Does enabling native thinking resolve the `Inkling-2-Mini` `GA4` gap** from Campaign 6 (where teacher-forced JSON extraction without `<think>` scored only `75.0%` at `0%` baseline), and does `GA4` generative `<think> + JSON` survive `75%` `multiskill_50_50` expert pruning (`32/128` experts, `~7.8B` params) the way 1-token `ARC-Easy` (`94.9%`) did?

## Protocol

- **Part A (`Qwen3-30B-A3B-4bit`, greedy `temp=0.0`):** Balanced 48-prompt A3 report-only subset from `09-scope-verdict.json`: 2 confirming pairs (`one` + `all` coverage) + 2 countermodels, each in `log` and `narrative` wordings across all 4 cyclic `A–D` option orders (`16` partial, `16` exhaustive, `16` countermodel; `4` confirming pairs). Tested across 4 conditions: `orig_no_think` (`max_tokens=384`), `orig_think` (`max_tokens=2048`), `scoped_no_think` (`max_tokens=384`), and `scoped_think` (`max_tokens=2048`).
- **Part B (`Inkling-2-Mini-OptiQ-4bit`, 3 loops, native `<|content_thinking|>`, greedy `temp=0.0`, `max_tokens=2048`):**
  1. Same 48-prompt `orig` A3 report-only subset (no option rewriting).
  2. Held-out `GA4` JSON extraction (`16` balanced reports: 2 code families × 4 regimes × 2 wordings) at `0%` baseline vs. `75%` `multiskill_50_50` expert pruning (`32/128` experts kept per MoE layer).

---

## Results

### Part A — `Qwen3-30B-A3B-4bit` on A3 Report-Only Verdicts (48 prompts each)

| Condition | Partial Raw | Partial 4-Order Stable | Exhaustive Raw | Exhaustive Stable | Countermodel Raw | Countermodel Stable | Confirming Pairs | Unparsed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `orig_no_think` | **0/16** | **0/4** | 16/16 | 4/4 | 14/16 | 2/4 | **0/4** | 0 |
| `orig_think` (native `<think>`) | **0/16** | **0/4** | 16/16 | 4/4 | 16/16 | 4/4 | **0/4** | 1 |
| `scoped_no_think` | 14/16 | 2/4 | 16/16 | 4/4 | 16/16 | 4/4 | 2/4 | 0 |
| `scoped_think` (native `<think>`) | **16/16** | **4/4** | **16/16** | **4/4** | **16/16** | **4/4** | **4/4** | 0 |

- **Native `<think>` alone does NOT break the original A3 wall on `Qwen3-30B-A3B`.** With zero truncations, `orig_think` still scores **`0/16`** (`0/4` confirming pairs) on partial confirmation. Inspecting the `<think>` trace shows the model actively rationalizing the partial-confirmation fallacy: *"D says the inspection leaves it open, but since the conclusion is true in the only case, it's not open. So the answer should be A."*
- **Scope-conditioned options + `<think>` reaches 100% (`48/48`, `4/4` confirming pairs).** Unlike `Qwen2.5-7B-Instruct` (`0/20` even with scoped options in Exp 12), `Qwen3-30B-A3B` already jumps to `14/16` (`2/4` pairs) under `scoped_no_think`, and combining `scoped` options with `<think>` closes the last 2 errors to `16/16` partial / `48/48` total.

### Part B — `Inkling-2-Mini-OptiQ-4bit` (Looped MoE, Native Thinking) on A3 & GA4

| Benchmark | Raw / Policy | 4-Order Stable / Scope | Parse Rate | Confirming Pairs |
|---|---:|---:|---:|---:|
| **A3 `orig_think` (48 prompts, NO option rewrite)** | **48/48 (16/16 partial, 16/16 exh, 16/16 cm)** | **4/4, 4/4, 4/4** | **100.0% (48/48)** | **4/4** |
| **GA4 `0%` baseline (native thinking, 16 reports)** | **93.8% (15/16)** | **93.8% (15/16)** | **93.8% (15/16)** | — |
| **GA4 `75%` `multiskill_50_50` pruned (`32/128` exp)** | **25.0% (4/16)** | **25.0% (4/16)** | **25.0% (4/16)** | — |

- **First model to break the original A3 report-only wall:** `Inkling-2-Mini-OptiQ-4bit` achieves **`48/48` (`16/16` partial, `4/4` order-invariant confirming pairs)** on the **original, unmodified** A3 options (`OPTIONS_ORIG`). Its reasoning trace explicitly separates observed coverage from universal validity: *"Only one admissible assignment was checked; it satisfies the conclusion, but limited coverage does not establish universal validity. Final answer: D."*
- **`GA4` gap resolved — with a crucial pruning caveat:**
  - At `0%` baseline, letting `Inkling-2-Mini` use its native `<|content_thinking|>` block lifts `GA4` from the confounded `75.0%` (teacher-forced, no thinking) to **`93.8%` (`15/16`)** — `100%` (`15/15`) on all parsed JSON outputs (1 report failed to emit a JSON object within the 2048-token budget).
  - At **`75%` pruning (`32/128` experts, `~7.8B` params)**, however, generative `<|content_thinking|> + JSON` collapses to **`25.0%` (`4/16`)** — all 12 failures are parse failures (generation failing to emit closed valid JSON), while the 4 parsed outputs remain `4/4` accurate.
  - **Takeaway for Cognitive Core:** Single-token MCQ (`ARC-Easy 94.9%`) is far more resilient to aggressive `75%` looped-MoE expert pruning than multi-token generative reasoning + JSON emission (`GA4 25.0%`). `Qwen3-30B-A3B` at `50%` pruning (`16.03B` / `~9.0 GB`, `92.2 tok/s`, `GA4 100.0%`, `ARC 96.0%`, `CF 8.3%`) remains the undisputed Pareto winner for a functional generative Cognitive Core.
