# A3 · Proof transfer across interpretations

**Status: Paused.** Research design only. Resume after the laptop is available and the direction is revisited. No model runs or results are recorded.

## Question

Given a Lean theorem proved under one interpretation of an informal claim, can an LLM determine which conclusions survive a change in the assumptions or definitions? Can it produce a checked proof or countermodel for its judgment?

## Model

Start with a small set of Anodyne results from Kant, Parfit, or Searle. Freeze each original theorem, definitions, assumptions, and proof. Create variants that change one assumption or quantifier scope at a time. Record a mapping between the original and revised objects so the conclusion has a comparable meaning.

For each variant, ask the model to classify the original conclusion as preserved, refuted by a countermodel, or unresolved. Require a Lean proof in the revised setting or a Lean-checked countermodel satisfying the revised assumptions. A failed proof search counts as unresolved.

For example, KTA4 distinguishes a world having some individual from one individual existing in every world. A changed quantifier order requires checking the conclusion against the new existence relation.

## Hypotheses and controls

The proposed hypothesis is that explicitly comparing assumptions and seeking countermodels reduces false claims of preservation relative to direct reproving at a matched budget.

Compare direct reproving, a roundtrip specification check, and a counterexample guided approach. Include equivalent rewrites, irrelevant assumption changes, genuinely necessary assumptions, and inconsistent assumptions as controls. Check that each countermodel satisfies the revised premises and falsifies the mapped conclusion. Check premise satisfiability where possible.

## Evaluation

Measure false preservation claims, checked proofs, checked countermodels, unresolved cases, and resource use. For proposed repairs, record the additional assumption and check its sufficiency. Report minimality only relative to a declared finite set of candidate changes and a stated cost.

Use independently reviewed variants and labels, held out from prompt development. Record model versions, prompts, seeds, budgets, Lean version, and proof dependencies. Separate correctness within the formal model from fidelity to the informal claim.

## Prior work

- [Faults in Our Formal Benchmarking](https://arxiv.org/abs/2606.29493) audits Lean benchmarks for defects including vacuity and missing hypotheses.
- [Faithful Autoformalization via Roundtrip Verification and Repair](https://arxiv.org/abs/2604.25031) checks equivalence across translations and guides repair.
- [Eliciting Specifications](https://arxiv.org/abs/2610.22382) studies clarification before Lean specification generation.
- [ARTEMIS](https://cs.stanford.edu/people/trippel/pubs/mendoza_ICSE26.pdf) generates distinguishing traces for candidate requirements.
- [Validating Autoformalized Specifications via Contrapuntal Languages](https://arxiv.org/abs/2610.30059) uses distinct representations and equivalence checks to reduce correlated errors.
- [How to Define Certain Answers](https://ijcai.org/proceedings/2015/609) provides precedent for conclusions shared across possible interpretations.

These works cover much of the proposed machinery. The possible contribution is a controlled evaluation of proof transfer under explicit assumption changes. Novelty remains unestablished.

## Stop rule

Before running, review the closest work for an equivalent benchmark and select a small set of independently checkable variants. Stop or revise the question if the benchmark duplicates existing work or the variants encode their own answers.
