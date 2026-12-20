# The Unity of the Moral Law
## A machine-verified investigation of Kant's categorical imperative

**Research brief and Codex handoff**

### Abstract

In the *Groundwork of the Metaphysics of Morals*, Kant presents multiple formulations of the categorical imperative (CI) and claims that they express one underlying moral law. Contemporary Kant scholarship disputes the sense in which the formulations are equivalent and the assumptions required to relate them. Existing computational work formalizes individual formulations, including the Universal Law Formula in Isabelle/HOL and the Humanity Formula using causal agency models. This project proposes a comparative, machine-verified reconstruction in Lean 4. Its initial goal is to determine when independently specified universalizability tests imply the prohibition on treating rational agency merely as a means, and when the reverse implication fails. It will distinguish logical validity, normative assumptions, contingent model dynamics, and interpretive choices. The intended contribution is a theorem or countermodel that clarifies the relationship between formulations, not simply another implementation of Kantian moral reasoning.

## 1. The question

**Can the universalizability of a maxim entail respect for rational agency, or does the Formula of Humanity introduce independent normative content?**

The three principal formulations to compare are:

| Formulation | Working question | Groundwork references (Akademie pagination) |
|---|---|---|
| Universal Law (FUL) | Could the maxim be rationally willed as a law applying to all similarly situated rational agents? | Ak. 4:421–424 |
| Humanity (FH) | Does the maxim treat rational nature, in oneself and others, as an end rather than merely as an instrument? | Ak. 4:428–430 |
| Autonomy / Kingdom of Ends (FA/FKE) | Could the maxim be adopted by rational agents who are simultaneously subject to and co-legislators of universal laws? | Ak. 4:431–439 |

The Formula of the Law of Nature is a variant of FUL, and the Kingdom of Ends elaborates the autonomy formulation. These distinctions matter. Kant characterizes the formulations in terms of form, matter (ends), and complete determination of maxims (4:436). His claim that they express the same law (4:435–436) is neither obviously an analytic identity nor necessarily a claim that every operational test returns identical verdicts.

The research must distinguish:

1. Conceptual equivalence: whether the formulations have the same meaning.
2. Derivational equivalence: whether each is derivable from the others given a foundation.
3. Extensional or practical equivalence: whether each licenses the same maxims and duties across an admissible class of situations.
4. Coincidence on examples: agreement on a finite benchmark, which is much weaker than equivalence.

**Primary target:** extensional equivalence and one-way implications under explicit, independently motivated assumptions. Derivational equivalence is a secondary analysis of selected philosophical reconstructions. The project should not claim to prove that morality follows from pure logic.

## 2. Prior art and novelty gate

A targeted literature search found substantial relevant prior work. A new Lean port by itself does not establish philosophical or mathematical originality.

| Work | Contribution and consequence |
|---|---|
| Kroy (1976), *A Partial Formalization of Kant's Categorical Imperative* | Deontic treatment of the first two formulas, according to Singh's discussion. **Priority reading:** obtain and analyze the full text before claiming a comparative gap. The bibliographic record was verified, but the full argument was not reviewed in this scoping pass. |
| Powers (2005, 2006), *Deontological Machine Ethics* and *Prospects for a Kantian Machine* | Consistency tests and limitations of automated Kantian ethics; beware vacuous formalism. |
| Lindner & Bentzen (2018), *A Formalization of Kant's Second Formulation of the Categorical Imperative* | Causal agency models with moral patients, goals, action effects, and strict/wide readings of FH. Baseline for the humanity side. |
| Singh (2022), *Automated Kantian Ethics: A Faithful Implementation* | Isabelle/HOL formalization of FUL using dyadic deontic logic and the practical-contradiction interpretation. Implements Kroy's FUL, tests maxim representation, universalization, and obligation properties. Code is publicly available. |
| Levine et al. (2020), *The Logic of Universalization Guides Moral Judgment* | Mathematical and empirical accounts of universalization in moral judgment. Relevant to modeling collective adoption and distinguishing normative argument from descriptive psychology. |
| Roemer (2010), *Kantian Equilibrium* | Game-theoretic common strategy variation; mathematically relevant, but not a full account of the CI. |
| Bruhacs (2026 preprint), *Internalizing Universal Law* | Dynamic model updates for universal adoption, contradiction-in-conception/will tests, paraconsistent deontics, and claimed formal results about autonomy/stability and complexity. Direct prior art for dynamic universalization. Verify results and status before relying on them. |
| Reath (2013), *Formal Approaches to Kant's Formula of Humanity* | Directly addresses the tension between formal FUL and substantive FH, considering agency-based readings of FH. Essential philosophical antecedent. |

**Potential gap:** a shared mechanized semantics that compares independently defined FUL and FH, locates the causal and normative assumptions required for each implication, and demonstrates failure under their removal. Extend to FKE only after the pair is understood.

This is a provisional gap, not a verified claim of firstness. The search included Kant/CI + Lean 4, Isabelle/HOL, theorem prover, formalization, maxim, universalization, humanity, equivalence, and countermodel; indexed repository searches are incomplete. Inspect Kroy, Singh's actual source, Lindner–Bentzen, Reath, Bruhacs, and citation networks before designing a new semantics. If the precise implication and independence result already exists, narrow or abandon the contribution rather than simply reimplementing it.

## 3. Hypotheses

**H1 (Primary):** Some independently defensible models of universalization allow stable role-asymmetric instrumentalization. Excluding such cases requires additional assumptions about rationally necessary ends, exposure to affected roles, or how universal adoption changes practical agency.

**H2:** In a suitably constrained finite multi-agent model, a narrow negative agency-respect requirement follows from the rational-will element of FUL under independently specified causal persistence, role coverage, and protected-agency assumptions. Determine whether these assumptions are necessary in the defined model class.

**H3 (Asymmetry):** Negative humanity-respect alone may not imply universalizability, because collective adoption can undermine a maxim's enabling practice or purpose even when individual execution does not treat anybody merely as a means. Adding positive/wide duties or richer FH accounts may change this. Compare variants rather than declaring Kant refuted.

**H4 (Secondary, deferred):** Individual maxim acceptability may not imply joint co-legislative feasibility. Determine whether an independently described idealized public normative order adds a composition requirement or follows from the other formulations when strengthened.

These are conjectures to test. A negative result, a countermodel, or an inability to find noncircular bridge assumptions is acceptable.

## 4. Shared finite semantics

Start with a small deterministic model, not an unrestricted deontic logic or a real-world ethics engine.

- Agent: finite type of rational agents, with independently defined capacities and roles.
- Situation: finite state, including practices, resources, permissions, information, roles, and effective choices.
- Action: available intervention; transition semantics derived from joint action profile.
- End: predicate over histories or attainable outcomes. Distinguish a maxim's contingent end from rationally necessary capacities/ends and from other agents' freely adopted ends.
- Maxim: a conditional policy plus its practical purpose, not just an action. Represent context predicate, chosen action rule, and end.
- Universalization: a derived transition/profile in which all eligible agents adopt the maxim when its conditions obtain. Others follow stated background policies. Define simultaneous vs iterative adoption, what is public, and how enabling institutions are updated.
- Agency: a structurally specified ability to form and pursue ends, deliberate with relevant information, refuse, or choose among effective alternatives. These are candidate formal proxies, not the definition of humanity in all Kantian philosophy.
- Affected person: include the acting agent. Self-regarding duties must not disappear by quantifying only over other persons.
- Rational will: a stipulated but independently motivated account of rational willing; distinguish actual desire, informed assent, hypothetical consent, and necessary rational commitments.

### Independently defined tests

**FUL variants.**

- Conception/feasibility test (C): the universally adopted policy and its enabling practice remain coherent and possible in the modeled world. Distinguish logical from institutional impossibility.
- Practical-contradiction variant (P): the universal adoption of the maxim does not undermine the very means or purpose by which the maxim is intended to work. Do not equate "not every agent achieves an exclusive competitive end" with contradiction without argument; use a negative-control example.
- Will test (W): the universalized world is compatible with independently identified commitments or necessary ends of rational agents. Compare actor-only, affected-role, and all-rational-agent quantification; these are distinct readings, not silently interchangeable.
- Record which versions of C/P and W implement which readings. Avoid defining FUL using FH or incorporating the desired verdict.

**FH variants.**

- Negative/strict proxy: distinguish ordinary mutually endorsed use of another's capacities from bypassing relevant deliberation or making another's rational capacities an instrument while denying an effective opportunity for rational choice. Model causal dependence, relevant information, coercion/choice and rationally required constraints separately.
- Stronger agency proxy: protect rational agency even where an agent actually assents to its degradation. Actual consent is neither automatically sufficient nor necessary for all Kantian judgments.
- Wide/positive proxy: an agent's maxims and policy must make room for appropriate support of humanity and the permissible ends of self and others. Treat wide duties as latitude-bearing requirements on policies or sets of maxims; do not make all unhelpful single acts automatically prohibited.

Humanity is rational nature, not simply preference satisfaction, welfare, or a biological species label. The proposed proxies are contestable interpretations. Never identify FH with a single Boolean consent flag.

**FKE (later).** Specify a public law set, rational co-legislator status, public reasons and joint realization independently. Do not define FKE = FUL AND FH, since equivalence would then be uninformative. It is not simple preference unanimity, majority voting, or a Pareto condition.

## 5. First research theorem: a restricted bridge from universal will to agency-respect

The intended result is not the tautology "if universalizability implies humanity, then universalizability implies humanity."

Use a finite execution model with actual profile x and universalized profile U(m,x), a fixed maxim m, and a relation linking the actual and universalized role-conditioned contexts.

Define separately:

- Used(m,x,p): p's agency or activity is causally used in executing m.
- Options(x,p): effective deliberative choices available to p in scenario x.
- RefusalBlocked(m,x,p): p lacks a meaningful alternative to participation because of the mechanism executing m; also distinguish informational bypass from unavailable options.
- Hminus(m,x): there is no p for whom the narrower instrumental-use-and-bypass failure occurs. This is only a strict operational proxy for FH.
- W(m,x,a): the specified rational-will test of the acting agent a; for every scenario/role in its declared consideration set after universalizing m, the independently specified rationally necessary options remain attainable.

Candidate bridge assumptions, each represented and justified independently:

- B1 — Causal persistence: under eligible-role universalization the relevant dependence/bypass mechanism is preserved in a corresponding situation. Test cases where adoption changes an institution instead.
- B2 — Role coverage: the will test includes affected-agent roles and circumstances relevant to the mechanism. This is a substantive interpretation of universal willing; it cannot be silently identified with identity-label symmetry.
- B3 — Necessary agency: the relevant class of effective autonomous choices is among the rationally necessary conditions included in W, rather than a contingent preference for one's own advantage.

Candidate conditional implication:

    B1 ∧ B2 ∧ B3 ⊢ (FUL_Will(m,x,a) → Hminus(m,x))

Make the universalization and the relation between actual and counterfactual circumstances concrete. Prove the result by unfolding the semantics, not by asserting a bridge axiom that is logically equivalent to the conclusion. A failure witness for Hminus should produce a specific violation of W in the universalized model if B1–B3 hold.

**Critical challenge:** this implication may become trivial if the bridge assumptions just encode the desired outcome. If so, demote it to a baseline. Seek a nonvacuous weakest-condition characterization within a causal transition class, or identify a richer, independently motivated countermodel that changes a philosophical interpretation.

### Independence and minimality

For each premise set, show a satisfying finite model and permissive as well as prohibitive cases. For each B_i, attempt to remove it and produce a model satisfying the retained assumptions and the relevant FUL test while violating the FH proxy. If no such model exists, the premise may be redundant, implied by another, or the search class too restricted.

Report inclusion-minimal sufficient sets only relative to a declared candidate assumption vocabulary and model class. Exhaustive enumeration of finite models is not a proof of unrestricted necessity. Distinguish a bounded model-checking result from a general theorem. Any unrestricted claim requires a mathematical proof.

## 6. Countermodel and benchmark suite

Examples are probes of formal interpretations, not predetermined moral verdicts. Each must state a maxim with context, action, and purpose, and provide explicit causal/state semantics for actual and universalized worlds.

| Case | What it should test |
|---|---|
| False promising | Institutional dependence, loss of trust under universal adoption, bypass of informed endorsement. Reproduce Kant's canonical example under explicit dynamics. |
| Honest mutually endorsed exchange | Ordinary use of another as a means need not be *mere* use. Must allow nontrivial permissible maxims. |
| Stable asymmetric authority arrangement | Whether role-symmetric rules can preserve an asymmetric denial of effective agency; actor-only willing versus affected-role coverage. Avoid equivocation between role predicates and named exceptions. |
| Unnecessary narrow maxim of distinction | A unique badge or signal loses its distinguishing purpose if everyone adopts the same policy. A stress test of purpose-based FUL: verify whether it is an artifact of overly strong universal success criteria, not a claim that ordinary competition is immoral. |
| Refusal of all aid | Contradiction in will under possible dependency; negative FH versus positive/wide FH. Model policy rather than a single refusal. |
| Neglect of one's capacities | Agency-directed wide duties to self; avoid reducing FH to interpersonal consent. |
| Self-instrumentalization | A person voluntarily subordinates their rational self-direction to external approval. Vary actual assent and rational-agency conditions independently. Test the limits of a consent-only FH. This is a Kant-inspired test, not a claimed direct Kantian derivation. |
| Redescription attack | Extensionally identical conditional policies should agree on the same modeled practical purpose, while the same outward act done for a different end may yield a different judgment. Compare morally irrelevant identity predicates against genuinely relevant role/context predicates. |

Kant's classical examples ground interpretation (Ak. 4:421–424 and 4:429–430), not an exhaustive moral benchmark. Add tests designed to make the formalization fail; do not tune definitions solely to match expected judgments.

### Research outputs and stopping rule

Produce a matrix for all independently specified formula variants (both directions, including "not yet proved"), a dependency graph for bridge premises, machine-certified countermodels, and a short interpretive analysis for each discrepancy. If a strong result relies on a premise under active philosophical dispute, identify the dispute rather than describing the result as a proof of Kantian morality.

Start with FUL/FH. FKE is a genuine second project. If all results are artifacts of independently asserted Boolean predicates, arbitrary maxim conditioning, or known literature, halt and reformulate. Do not build a general Kantian agent, ethical deployment system, or full metaphysics of autonomy in the first pass.

## 7. Lean implementation and verification

Proposed project:

    CategoricalImperative/
      Core/World.lean
      Core/Maxim.lean
      Core/Agency.lean
      Formulas/UniversalLaw.lean
      Formulas/Humanity.lean
      Formulas/KingdomOfEnds.lean  -- defer
      Theorems/Bridge.lean
      Theorems/Independence.lean
      Theorems/Redescription.lean
      Examples/Promising.lean
      Examples/Exchange.lean
      Examples/RoleAsymmetry.lean
      Examples/SelfAgency.lean
      Examples/Aid.lean
      docs/argument_map.md
      docs/prior_art.md
      docs/theorem_audit.md
      README.md

Use Lean 4 and pinned Mathlib. Start with finite types, decidable relations, explicit transition functions and exhaustive examples. A deep embedding of deontic logic is optional later; first specify the relevant semantic conditions. Read and reproduce an independently justified bounded version of Singh's FUL and Lindner–Bentzen's FH; document differences rather than claiming fidelity by name. Compare Kroy's treatment after obtaining the full paper.

Acceptance criteria:

- Clean lake build, no sorry/admit or unexplained project axioms; audit headline theorems with #print axioms.
- Explicit classification of each assumption as logical, descriptive/causal, interpretive, or normative.
- Prove models are nonempty and consistent; include both a permitted and a prohibited maxim.
- Countermodels witness every antecedent and negate the exact consequent; no unconstrained arbitrary predicates as the substantive result.
- Keep strict/wide duties and duties to self/others separate.
- Distinguish naming symmetry, role symmetry, universal policy adoption, and rational acceptance.
- Compare multiple defensible maxim descriptions, interpretations of contradiction, and formulations of consent.
- Axiom minimality must state its search space and model scope.
- Each theorem gets a primary-text or secondary-literature rationale, an English meaning, and the precise limits of the inference.
- Never claim Lean validates moral truth or real-world judgments from unverified facts.

**M0:** Obtain Kroy's paper, inspect cited implementations, annotate Groundwork and competing interpretations, freeze argument map.

**M1:** Build finite semantics. Reproduce positive and negative baselines. Verify or refute the initial bridge conditional.

**M2:** Independence/countermodel analysis and sensitivity to interpretations, including maxim redescription. Identify at least one nontrivial result beyond prior art.

**M3:** Only if warranted, extend to joint realizability and the Kingdom of Ends.

## 8. Annotated bibliography

### Primary text and philosophical interpretations

- Immanuel Kant (1785), *Groundwork of the Metaphysics of Morals*. Use Akademie references, especially 4:421–424, 4:428–430, 4:431–439 and 4:435–436. Translation: https://web.stanford.edu/~jsabol/certainty/readings/kant_groundwork.pdf
- Stanford Encyclopedia of Philosophy, *Kant's Moral Philosophy*, especially sections 5–10 and the discussion of types of equivalence in section 9. https://plato.stanford.edu/entries/kant-moral/
- Christine M. Korsgaard, *Kant's Formula of Universal Law*, in *Creating the Kingdom of Ends*. Competing interpretations of contradiction and the practical-contradiction reading. https://www.cambridge.org/core/books/abs/creating-the-kingdom-of-ends/kants-formula-of-universal-law/049A36819D4FFF993CC8A992FF94DA59
- Korsgaard, *Kant's Formula of Humanity*. Relation of form, matter and autonomous legislation. https://www.cambridge.org/core/books/abs/creating-the-kingdom-of-ends/kants-formula-of-humanity/B80B20594EEBC138867C12DDAB428E6E
- Allen W. Wood, *Kant's Ethical Thought*, chapter 3, *The Formula of Universal Law*. https://www.cambridge.org/core/books/abs/kants-ethical-thought/formula-of-universal-law/5AEB7C602CCC4996292388BC3F24C9B1
- Andrews Reath (2013), *Formal Approaches to Kant's Formula of Humanity*. Essential bridge literature on agency-based interpretations. https://doi.org/10.1093/acprof:oso/9780195395686.003.0010
- Henry E. Allison (2011), *Kant's Groundwork for the Metaphysics of Morals: A Commentary*, especially rational agency and practical equivalence. https://doi.org/10.1093/acprof:oso/9780199691531.003.0007

### Formal and computational prior art

- Moshe Kroy (1976), *A Partial Formalization of Kant's Categorical Imperative. An Application of Deontic Logic to Classical Moral Philosophy*. Kant-Studien 67, 192–209. https://doi.org/10.1515/kant.1976.67.1-4.192
- Thomas M. Powers (2005), *Deontological Machine Ethics*. https://cdn.aaai.org/Symposia/Fall/2005/FS-05-06/FS05-06-012.pdf
- Felix Lindner & Martin Mose Bentzen (2018), *A Formalization of Kant's Second Formulation of the Categorical Imperative*. https://arxiv.org/abs/1801.03160
- Lavanya Singh (2022), *Automated Kantian Ethics: A Faithful Implementation*. https://arxiv.org/abs/2207.10152 ; source: https://github.com/lsingh123/automatedkantianethics
- Sydney Levine et al. (2020), *The Logic of Universalization Guides Moral Judgment*. PNAS 117(42), 26158–26169. https://pmc.ncbi.nlm.nih.gov/articles/PMC7584905/
- John E. Roemer (2010), *Kantian Equilibrium*. Scandinavian Journal of Economics 112(1), 1–24. https://doi.org/10.1111/j.1467-9442.2009.01592.x
- Lorand Bruhacs (2026 preprint), *Internalizing Universal Law: A Paraconsistent Reconstruction of Kant's Categorical Imperative*. https://philarchive.org/archive/BRUIUL ; https://doi.org/10.5281/zenodo.18702225
- Richard Evans, Marek Sergot & Andrew Stephenson (2020), *Formalizing Kant's Rules: A Logic of Conditional Imperatives and Permissives*. Related formalization of Kantian rules in cognitive architecture, not a CI equivalence result. https://doi.org/10.1007/s10992-019-09531-x

## 9. Broader significance

Universal adoption is a structural question: a rule that is individually intelligible may destroy the context that makes it work when adopted collectively. Humanity is a different question: which aspects of agency must remain protected? If the two are equivalent under some conditions, those conditions explain how a universal law relates to rational agency. If not, the countermodels locate the additional normative content or the defect in a particular reconstruction.

For artificial agency, the framework could later inform whether policy consistency and role invariance suffice for non-instrumental treatment, or whether rational-agent constraints must be stated independently. This is a later application, not evidence that current AI is a Kantian rational moral agent.

**Research principle:** Do not set out to prove Kant right. Set out to discover exactly what would have to be true for his claim of unity to hold.

*Status: literature-scoping and research design only. Proposed theorems, countermodels and claimed gap have not yet been Lean-verified. No full systematic prior-art review or source-code audit has been completed.*
