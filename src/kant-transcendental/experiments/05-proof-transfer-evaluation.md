# A3 · Finite proof transfer across premise changes

## Prior work and scope

The Lean benchmark audit documents vacuous statements and missing hypotheses. Roundtrip verification checks logical equivalence across formalizations, and specification elicitation studies when clarifying questions improve Lean specifications. This experiment supplies the revised premises explicitly and asks whether the old conclusion still follows. It measures recognition of countermodels and inconsistent premises. [Benchmark audit](https://arxiv.org/abs/2606.29493) · [Roundtrip verification](https://arxiv.org/abs/2604.25031) · [Eliciting Specifications](https://arxiv.org/abs/2610.22382)

Refuto is a close precedent. It searches for admissible reinterpretations of symbols under retained theorems and checks whether a reference reading survives. The experiment here is a small diagnostic comparison of response protocols on fixed premise changes with exhaustive reference labels. Its novelty is unestablished. [Refuto](https://arxiv.org/abs/2612.29792)

## Design

Use four finite models inspired by KTA1–KTA4. The target and fixed premises stay constant in each family. The replaced premise may have the same meaning, preserve the conclusion for a different reason, admit a countermodel, or conflict with the fixed premises. These finite models are new fixtures for the evaluation. The original KTA1–KTA4 theorem statements are unchanged. The proof checker enumerates all 16 Boolean worlds and distinguishes nonvacuous preservation, refutation, and inconsistent premises.

Run the two local Qwen models on the same 16 variants under three instructions. The direct arm asks for a label. The restatement arm asks for a short interpretation of the revised premise before labeling. The witness arm asks for a countermodel, an admissible world, or null depending on the verdict. Restatement is a prompt control for this study. A full roundtrip equivalence check would require a second formalization step.

Compare label accuracy, false preservation, and the validity of claimed countermodels. For preservation, one admissible world checks satisfiability only. The universal claim is checked by Lean against the complete set. A null value for inconsistency supplies no proof of its own. We check the complete admissible list for that label. The runner uses the Agrippa settings with temperature zero, seed 42, and no model thinking output requested.
