namespace Searle

/-- Each observation records the experiment and the outcome it actually returned. -/
def Compatible {H E O : Type} (predict : H → E → O) (admissible : H → Prop)
    (data : List (E × O)) (h : H) : Prop :=
  admissible h ∧ ∀ observation ∈ data, predict h observation.1 = observation.2

/-- Identification requires a compatible hypothesis and agreement on the target. -/
def Identifies {H T : Type} (compatible : H → Prop) (target : H → T) : Prop :=
  (∃ h, compatible h) ∧
    ∀ h k, compatible h → compatible k → target h = target k

theorem notIdentifiedOfDisagreement {H T : Type} {compatible : H → Prop}
    {target : H → T} {h k : H}
    (left : compatible h) (right : compatible k) (different : target h ≠ target k) :
    ¬ Identifies compatible target :=
  fun identified => different (identified.2 h k left right)

/-- Renaming both the instrument outputs and the recorded outcomes preserves compatibility. -/
theorem compatibleAfterRelabeling {H E O O' : Type} (predict : H → E → O)
    (admissible : H → Prop) (data : List (E × O)) (h : H)
    (rename : O → O') (injective : Function.Injective rename) :
    Compatible (fun k query => rename (predict k query)) admissible
      (data.map fun obs => (obs.1, rename obs.2)) h ↔ Compatible predict admissible data h := by
  constructor
  · intro ⟨valid, agrees⟩
    refine ⟨valid, fun obs member => injective ?_⟩
    exact agrees (obs.1, rename obs.2) (List.mem_map_of_mem member)
  · intro ⟨valid, agrees⟩
    refine ⟨valid, ?_⟩
    intro obs member
    obtain ⟨original, originalMember, rfl⟩ := List.mem_map.mp member
    exact congrArg rename (agrees original originalMember)

theorem singletonIdentifiesWithoutEvidence {E O T : Type} (predict : Unit → E → O)
    (target : Unit → T) : Identifies (Compatible predict (fun _ => True) []) target := by
  refine ⟨⟨(), trivial, by simp⟩, ?_⟩
  rintro ⟨⟩ ⟨⟩ _ _
  rfl

/-- A deterministic policy may choose its next query from its whole transcript. -/
def runPolicy {H E O : Type} (predict : H → E → O)
    (policy : List (E × O) → E) (h : H) : Nat → List (E × O) → List (E × O)
  | 0, history => history
  | n + 1, history =>
    let query := policy history
    runPolicy predict policy h n (history ++ [(query, predict h query)])

theorem adaptiveHistoriesAgree {H E O : Type} (predict : H → E → O)
    (policy : List (E × O) → E) (h k : H)
    (agree : ∀ query, predict h query = predict k query)
    (steps : Nat) (history : List (E × O)) :
    runPolicy predict policy h steps history = runPolicy predict policy k steps history := by
  induction steps generalizing history with
  | zero => rfl
  | succ steps ih =>
    simp only [runPolicy, agree (policy history)]
    exact ih _

/-- With stateful instruments each experiment updates the state before the next query. -/
def runStatefulPolicy {S E O : Type} (step : S → E → S × O)
    (policy : List (E × O) → E) : Nat → S → List (E × O) → List (E × O)
  | 0, _, history => history
  | n + 1, state, history =>
    let query := policy history
    let (next, observed) := step state query
    runStatefulPolicy step policy n next (history ++ [(query, observed)])

theorem statefulHistoriesAgree {S E O : Type} (step : S → E → S × O)
    (policy : List (E × O) → E) (transform : S → S)
    (commutes : ∀ state query, step (transform state) query =
      (transform (step state query).1, (step state query).2))
    (steps : Nat) (state : S) (history : List (E × O)) :
    runStatefulPolicy step policy steps (transform state) history =
      runStatefulPolicy step policy steps state history := by
  induction steps generalizing state history with
  | zero => rfl
  | succ steps ih =>
    let query := policy history
    change (let (next, observed) := step (transform state) query
      runStatefulPolicy step policy steps next (history ++ [(query, observed)])) =
      (let (next, observed) := step state query
      runStatefulPolicy step policy steps next (history ++ [(query, observed)]))
    rw [commutes]
    exact ih _ _

theorem cannotDecodeDifferentTargets {H History T : Type}
    (transcript : H → History) (target : H → T) {h k : H}
    (sameEvidence : transcript h = transcript k) (differentTargets : target h ≠ target k) :
    ¬ ∃ decode : History → T, ∀ x, decode (transcript x) = target x := by
  rintro ⟨decode, correct⟩
  exact differentTargets ((correct h).symm.trans
    ((congrArg decode sameEvidence).trans (correct k)))

end Searle
