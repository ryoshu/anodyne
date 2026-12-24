# The structural foundations of cognition and agency
## An open research map — philosophy, mathematics, computation, and experiment

### Orientation

Investigate the structures that make cognition, meaning, coherence, and agency possible. Do not start with a unified theory, a predetermined metaphysical position, or a commitment that all the projects are related.

The working metaphor is an **attractor basin**. Different investigations may converge on shared mathematical structures — invariance, identifiability, compositionality, global coherence, and legitimate transformation — despite starting from very different questions. That convergence is an observation to test, not a thesis to defend. A project that does not converge can still yield a valuable result.

### Core research question

> What is the minimal structure necessary for coherent cognition?
>
> **Corollary:** Which properties of cognition are intrinsic to the reasoning substrate, and which emerge only through its relationship with an external world?

Sparked by Andrej Karpathy's comments on a *Cognitive Core*. The individual threads in this repository explore different faces of this boundary—from what a reasoning substrate can guarantee internally (derivability, consistency, invariance) to what requires external anchors, evidence, provenance, or verification. Falsifiable targets for reaching a cognitive core via Plato’s Key, ablation, and weight-space programming are defined in [`cognitive-core-criteria.md`](cognitive-core-criteria.md).

### The recurring question

> What must remain structurally true for a representation, inference, agent, or normative system to retain the property we attribute to it, and what kinds of transformations destroy that property?

There are three complementary ways to approach it:

| Method | Role |
|---|---|
| Philosophy | Identify the conceptual question, competing meanings, and assumptions. |
| Formal mathematics and Lean | Determine what follows necessarily within specified definitions and model classes; construct precise counterexamples. |
| Empirical computation | Determine what happens in actual implemented systems, including learned representations and agents. |

Formal proofs are not empirical observations. Empirical patterns are not necessary truths. A philosophical interpretation is not automatically justified by a theorem about a proxy. Keep all three distinct while using each to guide the others.

## 1. Research axes

### A. Searle — What makes a representation meaningful?

**Philosophical origin:** The Chinese Room, semantic grounding, intentionality, and the limits of formal computation.

**Questions:** Does behavioral competence entail semantic content? Does mechanistic understanding of a learned representation establish what it refers to? What evidence distinguishes competing interpretations?

**Experiments:** Finite semantic models, observational and interventional equivalence, reference anchors and historical provenance, counterexamples where internal causal structure is identifiable while external reference is not.

**Status:** Literature and research brief completed. Extensive mathematical prior art makes novelty of basic semantic-underdetermination results uncertain. Treat existing results as infrastructure and investigate specific distinctions rather than trying to settle the Chinese Room.

**Boundary:** Identifiable reference, causal grounding, intrinsic intentionality and conscious experience are distinct.

### B. Kant — What makes cognition coherent, and what makes an action universally justifiable?

There are two distinct Kantian threads.

**Practical philosophy (active):** Can the formulations of the categorical imperative be related without additional substantive moral assumptions? Kroy's formalization provides a narrower entry point: does invariance under exchanging names imply unrestricted substitution? The existing proof note reports a failure and a repaired equivalence with additional conditions.

**Experiments:** Verify the scope of the countermodels, test individuality collapse under unrestricted substitution, characterize local permission transport versus global invariance, and compare alternative semantics. Later, if justified, independently define universalizability and humanity/agency respect and establish conditional relationships.

**Theoretical philosophy (exploratory):** Are there independently justifiable structural preconditions for coherent experience? [KTA1](kant-transcendental/experiments/01-finite-evidence-results.md) studies whether finite observations identify a temporal beginning. Further models of synthesis and identity should define the property independently of the invariant they seek to derive.

**Boundary:** The formalization of a Kantian argument is not a verification of Kant's moral or transcendental philosophy. Kroy's equivalence is about his formal reconstruction, not the full meaning of the categorical imperative.

### C. Nietzsche — What makes self-transformation legitimate?

**Philosophical origin:** Self-overcoming and revaluation of values.

**Questions:** Can an agent revise the standards by which it evaluates revision without retaining a higher-order invariant? Can locally endorsed revisions compose into a globally justified transformation? What distinguishes justified change from mere drift?

**Experiments:** Define finite value systems and revision operators. Compare first-order preferences, metapreferences, admissibility constraints, and reflective endorsement. Construct revision sequences with local acceptability but endpoint inconsistency; compare path independence under explicit assumptions. Look for countermodels to the claim that some invariant must survive every justified change.

**Status:** Conceptual candidate, not a formal reconstruction or verified philosophical result. Adjacent fields include belief revision, reflective agency, preference change and self-modification; a separate prior-art review is needed before any originality claim.

**Boundary:** A Nietzsche-inspired model of revision is not a claim that Nietzsche endorsed a mathematical theory of rational self-modification. Justification, psychological transformation, and computational self-modification should not be collapsed into one notion.

### D. Korsgaard — Does agency itself entail normative constraint?

**Philosophical origin:** Constitutivist accounts of normativity and self-constitution.

**Questions:** Can reflective, coherent practical agency exist without moral obligations? Which additional commitments bridge instrumental rationality and respect for rational agency?

**Experiments:** Construct alternative finite accounts of agency, reasons, and reflective endorsement. Independently define a narrow moral property, then seek models of agency without that property and characterize sufficient bridge assumptions. Compare with the Kantian thread without assuming equivalence.

**Status:** Exploratory candidate.

**Boundary:** An amoral optimizing agent is not necessarily a counterexample to Korsgaard; it must instantiate the constitutive account being tested.

### E. Parfit — What persists when an agent changes or branches?

**Philosophical origin:** Psychological continuity, personal identity, and branching survival.

**Questions:** Which features of identity persist through copying, merging, memory alteration, or restoration? Is continuity an equivalence relation, a directed relation, or something richer?

**Experiments:** Model histories as branching graphs, vary persistence criteria, and find countermodels to particular identity axioms under duplication or merging. Compare agent checkpoint/fork systems as engineering analogues.

**Status:** Exploratory; elementary branching/identity contradictions are already familiar, so seek a nontrivial question about structural constraints.

**Boundary:** The identity of a software agent is an engineering and formal-model question; it does not settle human psychological or phenomenal identity.

### F. Quine, Putnam, Wittgenstein, and Hume — What does evidence determine?

These are adjacent questions rather than a single project.

- Quine and Putnam: alternative interpretations can preserve relational or truth structure; examine identifiability relative to fixed external constraints.
- Wittgenstein / rule-following: finite observations may be consistent with competing continuation rules; separate behavior from the rule attributed to it.
- Hume: past observations do not by themselves determine future regularities; identify what changes when inductive assumptions are added.

**Experiments:** Finite models in which all observed patterns agree but a withheld intervention or continuation differs. Ask which assumptions or observations discriminate the hypotheses; identify irreducible ambiguity.

**Boundary:** Many basic results are already established in model theory, learning theory and philosophy; the value may be a shared experimental vocabulary rather than mathematical novelty.

## 2. Empirical and architectural counterparts

### Representational geometry / Plato's Key

Question: Do learned representations have reproducible structural relationships, and can they be deliberately manipulated? Weight-space interventions can establish causal effects under tested conditions. They do not automatically establish external reference or intrinsic understanding.

Potential shared variables: identifiability, reparameterization symmetries, local compositionality, causal effects, cross-model transfer, side effects. Use empirical controls and distinguish coordinate artifacts from invariant structure.

### Holonomy and state persistence

Question: Can locally plausible state transitions compose to produce globally inconsistent trajectories? Your previous TTRPG evaluation work explores this empirically. Deterministic external state/invariant enforcement is a candidate architectural response.

Potential shared variables: global realizability, consistency under composition, dependence on paths and history, constraints on allowed transformations. Do not label every local/global discrepancy "holonomy"; reserve technical language for cases with an appropriate formal structure.

### Grounded Agent Architecture

Question: Which aspects of truth, state, constraints and action admissibility should be enforced independently of a model's fluent reasoning?

Potential shared variables: external grounding, invariants under action, provenance, stable identity, and independently verifiable state transitions.

Architecture can serve as a realization of a theory, but architectural utility is not itself a proof of a philosophical claim.

## 3. A common experimental vocabulary (tentative)

The table expresses recurring candidate abstractions, **not established equivalences across disciplines**.

| Candidate structure | Philosophical questions | Computational questions |
|---|---|---|
| Meaning and identifiability | Searle, Quine, Putnam | What does a representation encode or refer to? |
| Local-to-global consistency | Kant, rule-following | Do locally valid transitions compose to a valid global state? |
| Invariance and symmetry | Kant/Kroy, identity | What survives a relabeling, reparameterization or change of perspective? |
| Constrained transformation | Nietzsche, self-constitution | What changes can an agent justify or execute without violating a requirement? |
| Persistence and branching | Parfit, Kantian synthesis | Which identity claims survive copies and divergent histories? |
| Normative agency | Kant, Korsgaard | Which obligations or protected capacities follow from a model of agency? |

A minimal mathematical template for exploring a thread:

- X: objects or states (representations, worlds, policies, histories, agents).
- T: chosen class of admissible transformations or transitions.
- P: independently defined property of interest.
- E: observation or evidence regime, where relevant.
- C: assumptions, model constraints, and background semantics.

Ask whether P is preserved under T; whether evidence E identifies P; whether local satisfaction extends globally; which assumptions in C are necessary; and whether counterexamples exist. Sometimes the correct answer is that the vocabulary does not fit.

## 4. Working style: build a base of experiments

Each project should be able to stand alone.

1. Isolate one question with a clear object and test.
2. Register the model, hypothesis, definitions and intended interpretation before pursuing the result.
3. Reproduce established results as baselines where useful.
4. Attempt both a proof and a countermodel. Design negative controls that would reveal a vacuous definition.
5. Use Lean when a mathematical statement is clear; use executable experiments when it is empirical.
6. Record assumptions, verified results, failed attempts, and precise scope.
7. Consider links to other experiments **after** obtaining a result. No obligation to integrate the result into a grand thesis.

### Experiment record format

```yaml
id: unique_short_id
question:
origin: # philosophical text, mathematical prior art, or engineering observation
hypothesis:
model_or_system:
definitions_and_assumptions:
method: # Lean | executable test | conceptual reconstruction | literature
controls:
result: # proved | refuted | empirical | bounded_search | unresolved
evidence:
scope_and_limitations:
related_work:
possible_connections: # optional, with evidence level
next_question:
```

Keep proof statements, empirical measurements, and analogies separate. Put references at the level of each experiment rather than requiring a single exhaustive literature review up front.

### Stop rules

- A formalization encodes its own conclusion: revise it or archive it as a baseline.
- A result is known: reproduce if useful, but label it accurately.
- A counterexample defeats the initial hypothesis: preserve it and revise the question.
- A connection to the broader program is merely metaphorical: record it as an analogy, not a theorem.
- A promising study spawns several branches: select the smallest falsifiable one and leave the rest in a backlog.
- If a project does not connect to the other work, it is still allowed to succeed.

## 5. Experiment portfolio status

| Thread | Completed work | Status |
|---|---|---|
| Kant / Kroy | Refutation & repair of Kroy's equivalence, individuality collapse, forward-implication audit, finite-pattern closure, uniform witnesses (`Kant.lean`, `Audit.lean`) | Complete |
| Kant (transcendental) | `KTA1`–`KTA4` formal baselines + `A3 05`–`13` proof transfer, epistemic calibration, behavioral dissection, and structured-JSON → deterministic policy handoff (`20/20` confirming pairs) | Complete |
| Searle | Finite reference-identification (`T3`–`T5`), adaptive tree bounds, binary synchronization wiring (`Searle.lean`, `Audit.lean`) | Complete |
| Nietzsche, Korsgaard, Parfit, Quine–Putnam, Wittgenstein, Hume | Standalone Lean 4.37.0 proofs and empirical/enumeration records across all six philosophical axes | Complete |
| Agrippa | `A1Derivation.lean` + `02`–`12` recursive AI verification, certificate replay, stopping policy, and grounding series | Complete |
| Plato’s Key & Holonomy | `PK1`–`PK2` (`GL(d)` dual-space invariance across 10 seeds) and `HS1`–`HS2` (discrete flatness + 6-room simulation) | Complete |
| Grounded Agent Architecture | `GA1` Lean kernel, `GA2` 15k-step eval, `GA3` scaffolding ladder, `GA4` out-of-domain code-coverage transfer (`64/64`), and [Externalized Boundary Synthesis](grounded-agent-architecture/externalized-boundary-synthesis.md) | Complete |
| Plato’s Weight Space & Continual Editing | Five continual-editing studies + Cognitive Core **Campaigns 1–7** ([synthesis](platos-weight-space/cognitive-core-synthesis.md)): verdict boundary, low-rank subspace, 3-family dense MLP pruning (`4.76B` export + Wake–Sleep bridge), MoE `Qwen3-30B-A3B` (`8.4 GB` standalone export), Looped `Ouro-2.6B`, and Looped MoE `Inkling-2-Mini` (`9.16 GB` standalone export, `GA4 100%`, `A3 47/48`, `ARC 96%`) | Complete |
| Unified MLX Runtime (`mlx-doctor-sleep`) | Single-process Apple Silicon MLX Doctor Sleep (`d=2048` parallel side-branch, mean-centered `TierRouter`, `α=0.75` LRU, routed SVD-LoRA tiers, Looped MoE pass-coherence study) + live HTTP `gia-core` bridge ([README](mlx-doctor-sleep/README.md)) | Complete |

## 6. Selected anchors for later reading

- Searle, *Minds, Brains, and Programs* (1980): https://www.cs.tufts.edu/comp/50cog/readings/searle.html
- Kant, *Groundwork of the Metaphysics of Morals*, especially Ak. 4:421–439: https://web.stanford.edu/~jsabol/certainty/readings/kant_groundwork.pdf
- Kroy, *Moral Competence* (1975), Part 3: https://doi.org/10.1515/9783110899276
- Nietzsche, *Thus Spoke Zarathustra* and *On the Genealogy of Morality* (philosophical prompts for the self-transformation thread).
- Korsgaard, *The Sources of Normativity* and *Self-Constitution* (philosophical prompts for the agency thread).
- Parfit, *Reasons and Persons* (philosophical prompt for identity and continuity).
- Prior thread-specific research briefs and current Kroy proof note.

The later threads in this map are hypotheses and research questions, not completed literature reviews or claims of originality.

## Agrippa · Justification and evidence

The [Agrippa study](agrippa-justification/README.md) models finite derivations and the dependence of conclusions on supplied premises. The completed local experiments examine evidence retrieval, stopping conditions, independent corroboration, and the separation between derivability and factual truth. [Research summary](agrippa-justification/research-summary.md)

## Final principle

Do not attempt to fit all experiments into a theory of cognition. Create enough independently well-specified experiments that any genuine shared structure has a chance to become visible.

**The attractor is something to discover, not something to impose.**
