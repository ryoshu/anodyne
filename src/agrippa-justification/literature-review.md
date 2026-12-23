# Literature review · Agrippa’s trilemma

## The philosophical problem

The regress argument asks how a belief can be justified when each reason itself calls for justification. The familiar alternatives are a stopping point, circular support, and an infinite regress. Foundationalists allow basic justification, coherentists locate justification in a system of beliefs, and infinitists defend an unending sequence of reasons. Each position disputes some part of the skeptical argument. Coherentism need not endorse a proposition as its own deductive proof.

Sources include [SEP, Skepticism](https://plato.stanford.edu/entries/skepticism/), [SEP, Formal Epistemology](https://plato.stanford.edu/entries/formal-epistemology/), and [Contemporary Responses to Agrippa’s Trilemma](https://academic.oup.com/edited-volume/28229/chapter-abstract/213296563).

## Formal background

The Lean model uses finite derivations from explicitly designated premises. A rule can have several required premises. A derivation may reuse an earlier claim, and rules may form cycles. The model asks what follows from the supplied premises and rules. It does not assign truth or epistemic authority to the premises.

[Provenance Semirings](https://doi.org/10.1145/1265530.1265535) studies how database results depend on input facts and their derivations. The A1 lemma about adding derived premises is a standard substitution or cut principle. The model is a baseline for the later experiment.

Lean reports axiom dependencies through `#print axioms`. The [Lean reference](https://lean-lang.org/doc/reference/latest/Axioms/) explains the role of axioms and the trust involved in proof checking.

## Evidence and AI

Shared provenance can make apparently separate reports dependent. [Dependencies in evidential reports](https://www.sciencedirect.com/science/article/pii/S0010027720301621) discusses how reports arise and how their dependencies affect evidential reasoning. Distinct sources can also be correlated, so separate identifiers alone cannot establish independence.

An AI verification workflow can generate multiple explanations from the same inputs. The proposed experiment asks whether an agent recognizes that dependence when it reports confidence or requests further evidence. The [Grounded Agent Architecture](../grounded-agent-architecture/README.md) supplies a related model of independent checks and replay.

## Scope and prior art

The proof of derivation substitution is established logic. A finite derivation graph is a limited analogue of the regress problem. It does not resolve the epistemic status of basic beliefs, coherent systems, or infinite reasons.

The literature search identified substantial overlap in formal epistemology, proof provenance, and evidential dependence. No mathematical novelty is claimed. The proposed AI evaluation remains unrun and its novelty requires a further review of agent evaluation and provenance research.
