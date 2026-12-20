# Beyond the Chinese Room
## Machine-verified semantic identifiability and the limits of computational evidence
**Research scoping brief / Codex handoff — 19 December 2026**

### Abstract

Searle's Chinese Room argument disputes the sufficiency of program implementation for intentional understanding. The enduring dispute is not merely deductive: it depends on competing accounts of computation, semantic content, reference, grounding, system boundaries, and mind. This project proposes a machine-checked comparative reconstruction in Lean 4, followed by a restricted mathematical investigation of semantic identifiability under specified evidence regimes. It should neither assume that syntax precludes semantics nor define understanding as successful behavior. Its aim is to isolate assumptions, construct countermodels, and determine what observational, mechanistic, interventional, and historical evidence can and cannot identify.

### Scope and novelty status

**Update after authenticated GitHub search, 19 December 2026.** Public Lean precedents include Tollens, formal-logos, and SituationistAI's Systems Reply. The [updated originality review](prior-art.md) supersedes the initial search finding below.

A targeted public-web and arXiv full-text search on 19 December 2026 found extensive philosophical reconstructions and adjacent mathematical results, but no identified published mechanization of Searle and the major replies in a shared Lean/Isabelle/Coq framework. This is **not** a priority claim or exhaustive database/repository audit. Searches included "Chinese room" + formalization/formalisation/axiomatization/formal proof/Lean 4/Isabelle/HOL/Coq/Agda/Mizar/theorem prover/proof assistant, and targeted Github, Isabelle, arXiv and semantic grounding/identifiability literature. Repository code indexing and non-English literature coverage were limited. Perform a fresh systematic literature/code search before asserting originality.

Already-known results include model-theoretic permutation arguments, nonidentifiability of unsupervised factors, semantic emulation limitations from ungrounded assertions, information-theoretic limitations on intended-meaning recovery, causal abstraction under interventions, group-theoretic bases, and active experimental identification. Re-proving these in Lean is valuable infrastructure, not automatically novel mathematics.

## 1. Philosophical reconstruction

Use separate modules for:

- Searle's 1980 thought experiment and later syntax/semantics argument. Strong AI concerns program implementation being sufficient for mental states; it does not assert that no artificial physical system could ever think.
- Systems reply and internalization rejoinder. Distinguish operator, physical whole, and implemented functional subsystem; physical inclusion is not semantic inheritance.
- Robot reply and rejoinder. Distinguish causal coupling from successful semantic identifiability, and both from intrinsic intentionality.
- Chalmers's subsymbolic and causal-implementation replies. Don't identify an abstract program with a running physical causal system.
- Harnad's symbol grounding and Rapaport's syntactic/conceptual-role semantics.
- Externalist/historical reference (Mandelkern & Linzen), internalist limitations (Baggio & Murphy), and inferential/conceptual-role semantics (Piantadosi & Hill).

For each reconstruction annotate primary-text passages, the scope of the quantifiers (one program, all programs, all realizations, possible systems), and the interpretation of each predicate. Searle's generic insufficiency conclusion should not be inferred from the existence of a single failed realization without a suitable bridge premise. Flag any ambiguity between insufficiency of an abstract description, insufficiency of its physical realization, and lack of evidence for a particular property.

### Keep properties separate

Use independently defined predicates where possible: syntactic success; inferential preservation; behavioral equivalence; functional/causal abstraction; referential identifiability relative to a declared model class; speaker-meaning recovery; historical provenance; intrinsic intentionality; phenomenal consciousness. Last two may be abstract philosophical predicates in argument reconstructions but must not be assigned operational definitions by fiat. No result about identifiability alone settles either.

### Test argument independence

1. Verify valid conclusions assuming explicit bridge axioms.
2. Remove each contested axiom independently and construct finite countermodels where possible.
3. Establish consistency/nonvacuity via models for the joint premises. A proof of inconsistency is a result, not permission to conclude anything about understanding.
4. Compare interpretations under a common signature. Never define the desired conclusion into a premise.
5. Distinguish a countermodel to an inference from a counterexample to a real-world metaphysical claim.

## 2. Restricted finite mathematical model

Start with deterministic finite transition systems (not neural network tensors):

- Model R = (S, A, O, step, observe, s0) with internal states, actions and observations.
- World W = (X, U, Y, worldStep, worldObserve, x0), with separately fixed intervention names and outcomes.
- Interpretations H: candidate maps from internal representations to world referents/abstract world states, optionally paired with action maps and provenance. Initially use bijections for the symmetry case; then admit non-bijective mappings and hypotheses not related by a symmetry.
- Experiment e: a defined input/action/intervention sequence with a specified observation channel and initial conditions. Prediction p(h,e) is derived from the transition semantics and candidate interpretation, not an unexplained label oracle.
- Evidence D: observations from allowed experiments. Compatible(H,D) = hypotheses satisfying all observations/constraints. State the realizability assumption h* in H and truthful measurements.
- Identifiability: for a consistent D, all compatible hypotheses agree on a specified target t(h). Full-map identification is stronger than identifying a target property. Define equivalence up to a justified gauge separately.

Distinguish experiments that see internal traces from experiments whose outcome labels are independently grounded. Explicitly hold external referents fixed when claiming different references. Relabeling the entire model, including external labels and observation semantics, is a gauge change, not necessarily a substantive semantic difference.

## 3. First proof suite (candidate targets; not yet Lean-verified)

### T0 — Reconstruction validity and independence
Prove the narrower valid conditional implications in the Searle reconstructions. Build countermodels to part-to-whole inheritance and existential-to-universal overreach under explicitly listed weakened assumptions. Do not equate finite toy properties with understanding.

### T1 — Equivariant evidence cannot distinguish hypotheses
Assume two interpretations differ by an action of a symmetry group and all available experimental predictions are invariant under that action. Derive equivalence of entire finite observation histories for deterministic adaptive policies (induction on steps), including feedback/update if it is equivariant. This prevents uniform identification of any target that differs between the hypotheses. Internal intervention evidence is NOT automatically invariant; specify instrument channels and assumptions.

This is a standard kind of indistinguishability theorem; use it as a baseline, not a novelty claim.

### T2 — Residual symmetry with named anchors
For H a torsor for a finite faithful group action, fixed reference anchors restrict the candidate transformations to a pointwise stabilizer. In this restricted model, full interpretation identifiability is equivalent to a trivial residual stabilizer. Show exact cardinalities for small examples. General admissible hypothesis spaces need not be a single orbit: include an example with ambiguity despite no nontrivial within-orbit symmetries.

Group-theoretic bases and determining sets already establish the core mathematics. The project must add something beyond renaming them semantic grounding.

### T3 — Evidence regime separation
Construct witnesses showing that:
- equivalent behavior can coexist with inequivalent internal causal structures;
- perfect internal causal abstraction can coexist with two fixed-world reference assignments compatible with all tested internal interventions;
- some grounded external observations remove one ambiguity but leave another;
- direct physical intervention is not necessary for identifiability in all finite models: trustworthy historically grounded linguistic evidence may distinguish interpretations;
- adding sensors/actuators alone does not guarantee discrimination if every allowed experiment preserves a symmetry.

For each witness prove agreement on the specific evidence regime, disagreement on the chosen target, and membership of both models in the admissible class. If one regime entails another by definition, label tautological implications separately.

### T4 — Active identification / minimal grounding evidence
For finite H and a target t, define an experiment family as target-separating if every pair with different t-values has some experiment with different predicted outputs. Prove necessity/sufficiency for identification given all experiments (finite truthful noiseless setting). Define adaptive experiment trees with leaf target labels and prove the lower bound that a binary tree of worst-case depth d has at most 2^d leaves; require at least as many leaves as distinguishable targets. Compare minimum nonadaptive test sets and optimal adaptive trees by executable enumeration for tiny worlds.

Known decision-tree/separating-family mathematics. New research would need to constrain physically realizable interventions, learning histories, compositional abstraction, or other nontrivial structure and derive a result not reducible to the baseline.

### T5 — Candidate research-level target
Investigate **identifiability of external reference under combined evidence regimes**, with (i) internal causal abstraction, (ii) partially observed real-world interventions, and (iii) independently auditable historical reference anchors. Characterize equivalence classes, conditions for unique reference (or an explicitly defined weaker target), and cases where individually insufficient channels jointly identify the target. Use structurally constrained hypotheses and experiments, not arbitrary lookup tables. Determine whether such characterization is already covered by Li et al., Geiger et al., Zaghw et al., existing CRL or active causal discovery. If it reduces to intersection of equivalence relations, treat it as infrastructure, not a publishable result.

## 4. Executable toy worlds

1. Four positions arranged in an undirected cycle with dihedral symmetry D4. Edges alone admit 8 automorphisms. One named vertex leaves 2; two opposite named vertices leave 2; two adjacent named vertices leave 1. Construct actual experimental predictions rather than interpreting anchor labels as mysterious semantics.
2. Two behaviorally equivalent realizations of a toggle: a minimal two-state mechanism and a four-state mechanism with an additional hidden variable. Explicitly distinguish causal properties accessible only under internal interventions.
3. Two observationally identical world interfaces differing in fixed external reference assignment; design an independently anchored intervention that distinguishes them and a symmetric intervention that cannot.
4. A historical text channel issuing signed/reference-anchored statements, modeled as a specified reliable data-generating mechanism, and a sensor channel with different residual ambiguity. Prove exact conditions for joint identification. The trust assumption is explicit.
5. Negative control: ambiguity due to hypotheses lying outside a single symmetry orbit, and an inconsistent evidence set; never call empty compatibility unique identification.

## 5. Lean implementation plan

Suggested layout (adapt to current Mathlib API):

    Searle/
      Arguments.lean
      Countermodels.lean
      TransitionSystem.lean
      Evidence.lean
      Identifiability.lean
      Symmetry.lean
      Adaptive.lean
      Grounding.lean
      Examples/Square.lean
      Examples/Room.lean
      Examples/Provenance.lean
    README.md
    docs/argument-map.md
    docs/prior-art.md
    docs/theorem-audit.md
    lakefile.toml
    lean-toolchain

Use Lean 4 + pinned Mathlib; start with simple finite types and explicit transition functions. Mathlib group-action and model-theory libraries may reduce proof burden. Avoid a heavyweight SCM/formal language formalization initially. Use decidable finite enumeration for concrete witnesses; prove general statements compositionally. Record the exact toolchain and build instructions. Cross-check primary text before writing axioms.

Acceptance criteria:
- Clean `lake build`; no `sorry`, `admit`, or unexamined project axioms.
- `#print axioms` for headline results; document standard classical assumptions as distinct from substantive philosophical premises.
- Every countermodel checks all antecedents and negates the exact claimed consequent.
- Every unique-identification theorem includes nonemptiness/realizability (or uses unique existence).
- Every theorem has a natural-language interpretation, precise scope, and known-prior-art tag.
- Include negative tests for gauge-only changes, trivial worlds, incomplete experiment sets, and empty evidence compatibility.
- Label assumptions, definitions, baseline lemmas, verified results, conjectures, and empirical hypotheses separately.
- Never claim a proof that an LLM does or does not understand. Claims concern operational properties relative to specified models.

**Milestone 0:** Prior art, argument map, and precise signature.
**Milestone 1:** T0 to T2, finite witnesses, proof audit.
**Milestone 2:** T3 and T4; discover whether T5 yields a genuinely stronger theorem.
**Milestone 3:** Only if justified, empirical linkage to Plato's Key: measure which candidate concept alignments survive internal or cross-model interventions and independently specified world tests. Keep empirical validation separate from mathematical proof.

## 6. Core bibliography and why it matters

### Philosophy
- Searle, J. (1980). Minds, Brains, and Programs. Original argument. https://www.cs.tufts.edu/comp/50cog/readings/searle.html
- Stanford Encyclopedia of Philosophy, The Chinese Room Argument. Broad guide to replies; revised 2024. https://plato.stanford.edu/entries/chinese-room/
- Chalmers, D. (1992). Subsymbolic Structure and the Chinese Room. Distinguishes relevant concepts of syntax/semantics. https://consc.net/papers/subsymbolic.pdf
- Chalmers, D. (1996). Does a Rock Implement Every Finite-State Automaton? Causal constraints on implementation. https://consc.net/papers/rock.html
- Harnad, S. (1989). Minds, Machines and Searle. Logical and empirical distinctions. https://www.southampton.ac.uk/~harnad/Papers/Harnad/harnad89.searle.html
- Harnad, S. (1990). The Symbol Grounding Problem. https://www.sciencedirect.com/science/article/pii/0167278990900876
- Rapaport, W. J. Syntactic Semantics. Alternative understanding via structure and interpretation. https://cse.buffalo.edu/~rapaport/Papers/synsemapa.pdf
- Button, T. (2011). The Metamathematics of Putnam's Model-Theoretic Arguments. Erkenntnis 74, 321–349. Permutation argument and limitations. https://discovery.ucl.ac.uk/id/eprint/10091141/

### Semantics and language models
- Bender & Koller (2020). Climbing towards NLU: On Meaning, Form, and Understanding in the Age of Data. ACL. https://aclanthology.org/2020.acl-main.463/
- Merrill, Goldberg, Schwartz & Smith (2021). Provable Limitations of Acquiring Meaning from Ungrounded Form. TACL 9, 1047–1060. Semantic emulation positive and uncomputability results; closest direct mathematical precursor. https://aclanthology.org/2021.tacl-1.62/
- Piantadosi & Hill (2022). Meaning Without Reference in Large Language Models. Conceptual-role alternative. https://arxiv.org/abs/2208.02957
- Asher et al. (2023). Limits for Learning with Language Models. Learning limitations in formal truth-conditional semantics. https://arxiv.org/abs/2306.12213
- Mandelkern & Linzen (2024). Do Language Models' Words Refer? Computational Linguistics. Inherited causal histories of language. https://aclanthology.org/2024.cl-3.12/
- Baggio & Murphy (2026). On the Referential Capacity of Language Models: An Internalist Rejoinder to Mandelkern Linzen. Computational Linguistics. https://aclanthology.org/2026.cl-3.9/
- Cheng & Cotterell (2026 preprint). A Formal Limitation on Learning Human Language From Textual Corpora. Information-theoretic intended-meaning recovery bounds, not intrinsic intentionality. https://arxiv.org/abs/2608.28560

### Causal representation learning and mechanistic interpretability
- Locatello et al. (2019). Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations. Nonidentifiability absent inductive bias. https://proceedings.mlr.press/v97/locatello19a.html
- Brehmer et al. (2022). Weakly Supervised Causal Representation Learning. Conditions for interventional latent causal identification. https://papers.nips.cc/paper_files/paper/2022/file/fa567e2b2c870f8f09a87b6e73370869-Paper-Conference.pdf
- von Kügelgen (2024). Identifiable Causal Representation Learning: Unsupervised, Multi-View, and Multi-Environment. Overview/thesis. https://arxiv.org/abs/2406.13371
- Geiger et al. (2025). Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability. JMLR 26(83), 1–64. https://www.jmlr.org/beta/papers/v26/23-0058.html
- Li, Kaba & Ravanbakhsh (2025). On the Identifiability of Causal Abstractions. AISTATS. https://proceedings.mlr.press/v258/li25g.html
- Bortolotti et al. (2025 preprint). Shortcuts and Identifiability in Concept-based Models from a Neuro-Symbolic Lens. https://arxiv.org/abs/2502.11245
- Zaghw, Brendel & Reizinger (October 2026 preprint). When Do Learned Blocks Preserve Causal Meaning? Block Identifiability and Constructive Causal Abstractions. Important overlap with Plato's Key. https://arxiv.org/abs/2610.18155
- Vafa et al. (2024 preprint). Evaluating the World Model Implicit in a Generative Model. Myhill–Nerode-inspired finite-state world model evaluation. https://arxiv.org/abs/2406.03689

### Mechanization and adjacent mathematics
- Stanford Computational Metaphysics project: methodology of automated/interactive axiomatic investigation. https://frege.stanford.edu/cm/
- Kirchner et al. (2019). Computer Science and Metaphysics: A Cross-Fertilization. Computer-assisted discovery and analysis. https://orbilu.uni.lu/handle/10993/40546
- Mathlib group-action faithful-action infrastructure: https://leanprover-community.github.io/mathlib4_docs/Mathlib/Algebra/Group/Action/Faithful.html
- Boutin, Identifying Graph Automorphisms Using Determining Sets. Pointwise stabilizers, symmetry breaking. https://academics.hamilton.edu/mathematics/dboutin/Determining.pdf
- Mussmann et al. (2018). Generalized Binary Search for Split-Neighborly Problems. Active identification prior art. https://proceedings.mlr.press/v84/mussmann18a/mussmann18a.pdf

## 7. Guardrail against scope creep

First demonstrate a real distinction between mechanistic identification and external reference under a common finite model. Establish how particular evidence breaks it. Do not launch a general theory of consciousness, transformer formalization or philosophical proof of strong AI in the first pass. If all results merely instantiate known model theory, causal identifiability, or group/action theory, reposition the work as a machine-verified comparative philosophical analysis or narrow the next conjecture. The goal is an explanatory theorem, not a theorem count.

**No Lean source was executed or verified in this literature/scoping pass.** All proposed theorem targets remain candidates until implemented and checked; literature novelty is provisional.
