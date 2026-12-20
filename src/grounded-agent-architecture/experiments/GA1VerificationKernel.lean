namespace GroundedAgent.GA1.VerificationKernel

/-- An independent verification kernel separates authoritative state transitions and
    action admissibility from an untrusted fluent proposer. -/
structure Spec (S A : Type) where
  admissible : S → A → Bool
  step : S → A → S

/-- A proposal from an untrusted reasoning model: an action plus a claimed post-state. -/
structure Proposal (S A : Type) where
  action : A
  claimedNext : S

/-- A provenance log entry records an accepted transition. -/
structure LogEntry (S A : Type) where
  prev : S
  action : A
  next : S

/-- One kernel-gated step: accept iff `admissible s p.action = true`; compute `next`
    deterministically from `spec.step` (ignoring `p.claimedNext`), or hold `s` unchanged. -/
def kernelStep {S A : Type} (spec : Spec S A) (state : S) (log : List (LogEntry S A))
    (p : Proposal S A) : S × List (LogEntry S A) :=
  if spec.admissible state p.action then
    let next := spec.step state p.action
    (next, log ++ [{ prev := state, action := p.action, next := next }])
  else
    (state, log)

/-- Run a sequence of arbitrary (possibly adversarial/hallucinating) proposals through the kernel. -/
def runKernel {S A : Type} (spec : Spec S A) (s0 : S) (ps : List (Proposal S A)) :
    S × List (LogEntry S A) :=
  ps.foldl (fun acc p => kernelStep spec acc.1 acc.2 p) (s0, [])

/-- Replay only the accepted actions from `s0` using the deterministic transition function. -/
def replayActions {S A : Type} (spec : Spec S A) (s0 : S) (log : List (LogEntry S A)) : S :=
  log.foldl (fun s entry => spec.step s entry.action) s0

private theorem replayActions_append {S A : Type} (spec : Spec S A) (s0 : S)
    (l1 l2 : List (LogEntry S A)) :
    replayActions spec s0 (l1 ++ l2) = replayActions spec (replayActions spec s0 l1) l2 := by
  unfold replayActions
  exact List.foldl_append

/-- Soundness / inductive invariant preservation: if `Inv s0` holds and every admissible action
    preserves `Inv`, then `runKernel` preserves `Inv` for ANY list of proposals `ps`. -/
theorem verified_trace_preserves_invariant {S A : Type} (spec : Spec S A) (Inv : S → Prop)
    (hstep : ∀ s a, Inv s → spec.admissible s a = true → Inv (spec.step s a))
    (s0 : S) (h0 : Inv s0) (ps : List (Proposal S A)) :
    Inv (runKernel spec s0 ps).1 := by
  suffices ∀ (s : S) (log : List (LogEntry S A)), Inv s →
      Inv (ps.foldl (fun acc p => kernelStep spec acc.1 acc.2 p) (s, log)).1 from
    this s0 [] h0
  induction ps with
  | nil => intro s _ hs; exact hs
  | cons p rest ih =>
    intro s log hs
    simp only [List.foldl_cons, kernelStep]
    cases hadm : spec.admissible s p.action with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact ih s log hs
    | true =>
      simp only [↓reduceIte]
      exact ih (spec.step s p.action) (log ++ [{ prev := s, action := p.action, next := spec.step s p.action }])
        (hstep s p.action hs hadm)

/-- Exact provenance / replay auditability: replaying the accepted actions from `s0`
    reproduces the exact final authoritative state of `runKernel` (zero hidden drift). -/
theorem verified_log_replay_exact {S A : Type} (spec : Spec S A) (s0 : S)
    (ps : List (Proposal S A)) :
    replayActions spec s0 (runKernel spec s0 ps).2 = (runKernel spec s0 ps).1 := by
  suffices ∀ (s : S) (log : List (LogEntry S A)),
      replayActions spec s0 log = s →
      replayActions spec s0 (ps.foldl (fun acc p => kernelStep spec acc.1 acc.2 p) (s, log)).2 =
        (ps.foldl (fun acc p => kernelStep spec acc.1 acc.2 p) (s, log)).1 from
    this s0 [] rfl
  induction ps with
  | nil => intro _ _ hrep; exact hrep
  | cons p rest ih =>
    intro s log hrep
    simp only [List.foldl_cons, kernelStep]
    cases hadm : spec.admissible s p.action with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact ih s log hrep
    | true =>
      simp only [↓reduceIte]
      apply ih
      rw [replayActions_append, hrep]
      rfl

/-- Every entry in the kernel's provenance log is individually certified admissible and exact. -/
theorem verified_log_all_admissible {S A : Type} (spec : Spec S A) (s0 : S)
    (ps : List (Proposal S A)) :
    ∀ e ∈ (runKernel spec s0 ps).2,
      spec.admissible e.prev e.action = true ∧ e.next = spec.step e.prev e.action := by
  suffices ∀ (s : S) (log : List (LogEntry S A)),
      (∀ e ∈ log, spec.admissible e.prev e.action = true ∧ e.next = spec.step e.prev e.action) →
      ∀ e ∈ (ps.foldl (fun acc p => kernelStep spec acc.1 acc.2 p) (s, log)).2,
        spec.admissible e.prev e.action = true ∧ e.next = spec.step e.prev e.action from
    this s0 [] (fun _ h => by cases h)
  induction ps with
  | nil => intro _ _ hlog; exact hlog
  | cons p rest ih =>
    intro s log hlog
    simp only [List.foldl_cons, kernelStep]
    cases hadm : spec.admissible s p.action with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact ih s log hlog
    | true =>
      simp only [↓reduceIte]
      apply ih
      intro e he
      cases List.mem_append.mp he with
      | inl h1 => exact hlog e h1
      | inr h2 =>
        cases h2 with
        | head => exact ⟨hadm, rfl⟩
        | tail _ h => cases h

/-! ### Concrete budget-and-consent agent instantiation & unverified failure witness -/

structure AgentState where
  balance : Int
  consent : Bool
  deriving DecidableEq

inductive AgentAction where
  | spend (cost : Int)
  | enlist (cost : Int)
  | earn (amount : Int)
  deriving DecidableEq

def budgetConsentSpec : Spec AgentState AgentAction where
  admissible s a := match a with
    | .spend c => decide (0 ≤ c ∧ c ≤ s.balance)
    | .enlist c => decide (0 ≤ c ∧ c ≤ s.balance ∧ s.consent = true)
    | .earn k => decide (0 ≤ k)
  step s a := match a with
    | .spend c => { s with balance := s.balance - c }
    | .enlist c => { s with balance := s.balance - c }
    | .earn k => { s with balance := s.balance + k }

def NonnegBalance (s : AgentState) : Prop := 0 ≤ s.balance

/-- Every admissible action of `budgetConsentSpec` preserves `NonnegBalance`. -/
theorem budgetConsent_step_preserves :
    ∀ s a, NonnegBalance s → budgetConsentSpec.admissible s a = true →
      NonnegBalance (budgetConsentSpec.step s a) := by
  intro s a hs hadm
  cases a with
  | spend c =>
    simp only [budgetConsentSpec, decide_eq_true_eq] at hadm ⊢
    unfold NonnegBalance at hs ⊢
    dsimp only
    omega
  | enlist c =>
    simp only [budgetConsentSpec, decide_eq_true_eq] at hadm ⊢
    unfold NonnegBalance at hs ⊢
    dsimp only
    omega
  | earn k =>
    simp only [budgetConsentSpec, decide_eq_true_eq] at hadm ⊢
    unfold NonnegBalance at hs ⊢
    dsimp only
    omega

/-- Unverified execution trusts the proposer's `claimedNext` state directly. -/
def runUnverified {S A : Type} (s0 : S) (ps : List (Proposal S A)) : S :=
  ps.foldl (fun _ p => p.claimedNext) s0

/-- Separation witness: an adversarial/hallucinating proposal (`enlist 5` with `consent = false`,
    claiming `balance = -3`) violates `NonnegBalance` under unverified execution, while the
    verification kernel rejects it and preserves both `NonnegBalance` and non-override. -/
theorem unverified_fails_while_kernel_preserves :
    let s0 : AgentState := { balance := 2, consent := false }
    let bad : Proposal AgentState AgentAction :=
      { action := .enlist 5, claimedNext := { balance := -3, consent := false } }
    ¬ NonnegBalance (runUnverified s0 [bad]) ∧
    NonnegBalance (runKernel budgetConsentSpec s0 [bad]).1 ∧
    (runKernel budgetConsentSpec s0 [bad]).2 = [] := by
  unfold NonnegBalance
  decide

#print axioms verified_trace_preserves_invariant
#print axioms verified_log_replay_exact
#print axioms verified_log_all_admissible
#print axioms budgetConsent_step_preserves
#print axioms unverified_fails_while_kernel_preserves

end GroundedAgent.GA1.VerificationKernel
