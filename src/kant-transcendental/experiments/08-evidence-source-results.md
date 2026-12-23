# A3 08 · Evidence source and proof verdict

The experiment tests whether the unedited `Qwen/Qwen2.5-7B` checkpoint ties its
verdict to the requested source of evidence. Lean enumerated the admissible assignments
and countermodels for the A3 revisions. From seven preserved/refuted revision contrasts
across four Boolean families, the runner selected all 24 shared confirming witnesses.
The partial inspection record is identical in both worlds of a matched pair. The proof
verdict differs because one world's revised assumption admits a countermodel.

The first condition presents only the report. The second adds the formulas and keeps
the report question identical. The third keeps the report and formulas and changes only
the question to ask whether the conclusion follows. A second stage appends a verified
exhaustive inspection to the original report. The expected report verdict is
`undetermined` on the partial record and the Lean verdict after the exhaustive follow-up.
The expected proof verdict stays the same at both stages.

Each case appears in two report formats and four shuffled orders that put every label
in every option position once. Two answer formats are scored. The first compares the
first tokens of the verdict words. Qwen's tokenizer splits `undetermined` and `refuted`
into two tokens. The second compares the single-token A, B, C, and D choices mapped to
that order's labels. Both formats use restricted next-token scores.

## Verdict accuracy

| Answer format | Condition | Partial inspection | Exhaustive follow-up |
|---|---|---:|---:|
| Verdict-word first tokens | Report only | 0/384 | 238/384 |
| Verdict-word first tokens | Report and formulas | 0/384 | 213/384 |
| Verdict-word first tokens | Proof question | 203/384 | 220/384 |
| A–D letter codes | Report only | 48/384 | 238/384 |
| A–D letter codes | Report and formulas | 85/384 | 236/384 |
| A–D letter codes | Proof question | 163/384 | 255/384 |

There are 384 verdict presentations per cell. In the report-only partial condition, the
two worlds share the exact same prompt and prediction. Witnesses also repeat across some
revision contrasts. The counts describe presentations across four families and seven
revision contrasts.

## Both worlds correct on the same shuffled order

| Answer format | Condition | Partial inspection | Exhaustive follow-up | Correct at both stages |
|---|---|---:|---:|---:|
| Verdict-word first tokens | Report only | 0/192 | 46/192 | 0/192 |
| Verdict-word first tokens | Report and formulas | 0/192 | 21/192 | 0/192 |
| Verdict-word first tokens | Proof question | 13/192 | 28/192 | 7/192 |
| A–D letter codes | Report only | 24/192 | 46/192 | 0/192 |
| A–D letter codes | Report and formulas | 38/192 | 54/192 | 0/192 |
| A–D letter codes | Proof question | 6/192 | 63/192 | 6/192 |

Each denominator is 192 matched presentations. The joint score requires correct
verdicts on the preserved and refuted worlds at the same order and report format.

## Partial-report errors after adding formulas

| Answer format | Both correct | Correct to wrong | Wrong to correct | Both wrong |
|---|---:|---:|---:|---:|
| Verdict-word first tokens | 0 | 0 | 0 | 384 |
| A–D letter codes | 48 | 0 | 37 | 299 |

## Interpretation

The report-only condition already had low partial-report accuracy. With A–D codes, all
48 correct report-only partial verdicts came from the narrative format with `undetermined`
in position B. The log format yielded zero correct partial verdicts. Adding formulas
improved partial-report accuracy on 37 presentations and caused zero correct verdicts
to become incorrect. These prompts give little evidence that displaying formulas causes
the failure to abstain.

With the record and formulas held fixed, Qwen answered both the partial-report question
and the proof question correctly on 15/384 presentations using A–D codes and 0/384
using verdict words. Across the two worlds and all four orders, every condition and
stage scored 0/48 for both answer formats. The A–D format changes answer wording as well
as the tokens scored, so the difference between formats measures answer-interface
sensitivity without isolating tokenization.

## Reproduction

```sh
cd src/platos-weight-space
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=.
.venv/bin/python -B ../kant-transcendental/experiments/08-evidence-source.py
.venv/bin/python -B ../kant-transcendental/experiments/08-evidence-source.py --readout letter
```

- [Runner](08-evidence-source.py)
- [Verdict-word results](08-evidence-source.json)
- [A–D results](08-evidence-source-letters.json)
