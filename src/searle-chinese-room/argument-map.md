# Chinese Room argument map

## Scope

John Searle's 1980 target article frames the Systems Reply around the individual operator and the larger system that includes the rules, memory and symbol stores. The reply treats the operator's failure to understand as compatible with understanding by the system. Searle's rejoinder imagines the individual internalizing those components, then renews the claim that the individual understands no Chinese. The relevant passage is “I. The Systems Reply” on p. 419. [Searle, Minds, Brains, and Programs](https://cse.buffalo.edu/~rapaport/Papers/Papers.by.Others/Searle/searle80-MindsBrainsProgs-BBS.pdf#page=3)

## Part-to-whole inference

Let `understands` be an uninterpreted predicate on possible bearers of understanding. Use separate terms for the operator, physical room, and implemented functional subsystem. The operator and functional subsystem are modeled as parts of the room in the finite witness.

- `wholeFailsWithBridge` checks the conditional inference from the operator's failure to the room's failure. The bridge says that understanding by this room would entail understanding by this operator.
- `partWholeCountermodel` checks both part relations, the operator's failure, and the room's understanding in the same three-bearer model. The last fact falsifies the proposed conclusion.
- `bridgePremisesSatisfiable` verifies that the operator's failure and the bridge can hold together with the operator's part relation.

The bridge is a premise of this reconstruction. The operator and room terms can be instantiated in arbitrary domains. Each application concerns the chosen pair of bearers.

## Internalization inference

`originalFailsWithInternalization` checks a second conditional. If the original system's understanding would survive internalization in the relevant bearer, and that bearer lacks understanding, the original system lacks understanding. Here the bridge concerns preservation across realizations. It is distinct from the inheritance premise about a part and a whole. The scope includes one original system and its proposed internalized counterpart. The identity of the relevant bearer in the internalized case remains contested. [Stanford Encyclopedia of Philosophy, The Systems Reply](https://plato.stanford.edu/entries/chinese-room/#SystRepl)

These are logical checks on local inferences. Generalizing to every program or every physical realization would require further premises. The finite witness uses an assignment to an abstract predicate, so its conclusion concerns entailment.

## Scope of a failed realization

`failedRealizationRefutesSufficiency` checks that a realization implementing a particular program and failing to understand refutes the claim that every realization of that program understands. `oneFailureCompatibleWithAnotherProgramSufficient` exhibits two programs and two realizations. One realization fails for its program, and every realization of the other program satisfies the predicate. Both programs have an implementation. This separates refuting one program's sufficiency from ruling out the sufficiency of every program.

## Syntax, content, and implementation

Searle's 1980 abstract targets program implementation as a sufficient condition of intentionality. His later syntax argument treats programs as formally defined and minds as having content. His implementation objection also questions how a physical system acquires a computational description. These are different claims. In particular, the claim that a formal description supplies insufficient grounds for content is weaker than an exclusion principle saying that every bearer satisfying a formal description lacks intrinsic content. [Searle, Minds, Brains, and Programs, abstract](https://www.cambridge.org/core/journals/behavioral-and-brain-sciences/article/abs/minds-brains-and-programs/DC644B47A4299C637C89772FACC2706A) · [Searle, Is the Brain's Mind a Computer Program?, pp. 26–31](https://www.cs.princeton.edu/courses/archive/spr06/cos116/Is_The_Brains_Mind_A_Computer_Program.pdf) · [Searle, Is the Brain a Digital Computer?, §§ I and IV](https://courses.cs.umbc.edu/471/papers/searle.htm)

`lacksUnderstandingOfMissingContent` exposes the stronger exclusion premise and the premise that understanding requires the relevant content. Each can be removed independently, with a model satisfying the remaining premises and allowing understanding. This is a conditional for one bearer at a time. `everyProgramFailsGivenCoverage` shows the additional coverage required by the failed-realization argument for a conclusion about every program in the model.

Chalmers's subsymbolic reply distinguishes the level of primitive operations from the level at which representation is attributed. His implementation account also requires causal structure supporting counterfactual transitions. `fineGrainedRealization` gives a surjective coding from four physical states to two formal states, with commutation for every physical state and input. `fineGrainedDistinction` exhibits two physical states with the same formal code. `sameActualRunNoImplementation` uses a frozen device agreeing on the observed code along arbitrarily repeated hold commands. No coding can track the formal toggle under the alternative input. The toy commuting-map definition captures one aspect of Chalmers's implementation account and leaves the attribution of content open. [Chalmers, Subsymbolic Structure and the Chinese Room, §§ 3–4](https://consc.net/papers/subsymbolic.pdf) · [Chalmers, Does a Rock Implement Every Finite-State Automaton?, §§ II–III](https://consc.net/papers/rock.html)

## Robot reply and symbol grounding

Searle's Robot Reply introduces perception and action to the larger system. His rejoinder concedes that this adds causal relations and disputes that the addition supplies intentionality to the program. `couplingWithoutIdentification` checks that both alignments have responsive sensors and agree on the selected world evidence while disagreeing on a fixed referent. `operationalFactsUnderdetermineIntentionality` shows the effect of leaving the intentionality predicate unconstrained. It is a logical independence result about the signature, with no conclusion about what a suitably coupled physical system would understand. Each claim is relative to the declared sensors, actions, candidate class, and target. [Searle, Minds, Brains, and Programs, § II, pp. 420–421](https://cse.buffalo.edu/~rapaport/Papers/Papers.by.Others/Searle/searle80-MindsBrainsProgs-BBS.pdf#page=4)

Harnad's proposal distinguishes iconic projections, invariant categorical discrimination, and systematic combinations of symbols grounded in those categories. `detectorDiscrimination` models category discrimination under variation of one irrelevant perceptual feature. It checks the category detector stage for every stimulus in the finite domain. The detector has no modeled learning history, compositional semantics, or intrinsic content. [Harnad, The Symbol Grounding Problem, §§ 3.1–3.3](https://www.southampton.ac.uk/~harnad/Papers/Harnad/harnad90.sgproblem.html)

## Syntactic semantics and conceptual role

Rapaport's syntactic semantics treats systematic relations within a cognitive domain as part of an account of narrow understanding. Piantadosi and Hill focus on the internal relations that give a representational state its conceptual role. The common formal fragment here is preservation of a specified relation across a mapping. `preservesRelationChains` extends local preservation to every finite chain of relation steps, and `relationalRoleWithoutUniqueReference` gives two mappings that preserve all the square's role edges and disagree on a fixed-world referent. That witness separates relational preservation from unique reference. Rich linguistic inference, holism, and the sufficiency of a conceptual role for meaning remain outside this fragment. [Rapaport, Holism, Conceptual-Role Semantics, and Syntactic Semantics](https://www.cse.buffalo.edu/~rapaport/Papers/crs.pdf) · [Rapaport, Implementation Is Semantic Interpretation](https://cse.buffalo.edu/~rapaport/Papers/implementation-jetai.pdf) · [Piantadosi and Hill, Meaning Without Reference in Large Language Models](https://arxiv.org/abs/2208.02957)

## Historical reference and context

Mandelkern and Linzen make a case that language model outputs can participate in causal histories of community use. Baggio and Murphy grant a qualified version for a narrower class of expressions and discuss tokenization, internal reconstruction, and situated cases such as indexicals. The distinction here is between a token's provenance, whether transmission preserves its referential use, and the context needed to determine a particular referent. [Mandelkern and Linzen, Do Language Models' Words Refer?, §§ 2–4](https://aclanthology.org/2024.cl-3.12/) · [Baggio and Murphy, On the Referential Capacity of Language Models, §§ 2–3](https://aclanthology.org/2026.cl-3.9/)

`referenceWithTransmissionBridge` checks the causal-chain inference for every finite chain from an originating use, conditional on reference at the source and preservation along every link in that chain. `sharedHistoryDifferentUse` places a name use and a quotation in copying chains with the same origin, while assigning them different use conditions. This witness removes preservation from the copying relation. It illustrates a boundary of the reconstruction and does not attribute a copying-only criterion to Mandelkern and Linzen. `sameExpressionDifferentContext` shows how one deictic rule can yield different referents in two speaker contexts. Neither example makes a claim about what particular systems can do with language.
