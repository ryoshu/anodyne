import Kant.KroyModelSet

namespace Kant.KroyModelSet

private def tables (values : List α) : (k : Nat) → List (Fin k → α)
  | 0 => [Fin.elim0]
  | k + 1 => values.flatMap fun a => (tables values k).map (Fin.cases a)

private theorem mem_tables (values : List α) (f : Fin k → α)
    (h : ∀ i, f i ∈ values) : f ∈ tables values k := by
  induction k with
  | zero =>
    apply List.mem_singleton.mpr
    funext i
    exact Fin.elim0 i
  | succ k ih =>
    apply List.mem_flatMap.mpr
    refine ⟨f 0, h 0, List.mem_map.mpr ⟨fun i => f i.succ, ih _ (fun i => h i.succ), ?_⟩⟩
    funext i
    induction i using Fin.cases <;> rfl

private def terms (n bound : Nat) : List (Term n) :=
  (List.range bound).map Sum.inl ++ (List.finRange n).map Sum.inr

private theorem term_eventually (t : Term n) : ∃ k, ∀ bound ≥ k, t ∈ terms n bound := by
  cases t with
  | inl a =>
    exact ⟨a + 1, fun _ h => List.mem_append_left _
      (List.mem_map.mpr ⟨a, List.mem_range.mpr (Nat.lt_of_succ_le h), rfl⟩)⟩
  | inr i => exact ⟨0, fun _ _ => List.mem_append_right _
      (List.mem_map.mpr ⟨i, List.mem_finRange i, rfl⟩)⟩

private theorem terms_eventually (f : Fin k → Term n) :
    ∃ bound, ∀ b ≥ bound, ∀ i, f i ∈ terms n b := by
  induction k with
  | zero => exact ⟨0, fun _ _ i => Fin.elim0 i⟩
  | succ k ih =>
    obtain ⟨a, ha⟩ := term_eventually (f 0)
    obtain ⟨c, hc⟩ := ih (fun i => f i.succ)
    refine ⟨max a c, fun b hb i => ?_⟩
    induction i using Fin.cases with
    | zero => exact ha b (Nat.le_trans (Nat.le_max_left _ _) hb)
    | succ i => exact hc b (Nat.le_trans (Nat.le_max_right _ _) hb) i

private def modes (n b : Nat) : List (Modality n) :=
  [.deontic] ++ (terms n b).map Modality.belief ++ (terms n b).map Modality.wish

private theorem mode_eventually (m : Modality n) : ∃ k, ∀ b ≥ k, m ∈ modes n b := by
  cases m with
  | deontic => exact ⟨0, fun _ _ => by simp [modes]⟩
  | belief t =>
    obtain ⟨k, h⟩ := term_eventually t
    exact ⟨k, fun b hb => by simp [modes, h b hb]⟩
  | wish t =>
    obtain ⟨k, h⟩ := term_eventually t
    exact ⟨k, fun b hb => by simp [modes, h b hb]⟩

private def base (n b : Nat) : List (Formula n) :=
  ((terms n b).flatMap fun a => (terms n b).map (Formula.equal a)) ++
    ((List.range b).flatMap fun k => (List.range b).flatMap fun symbol =>
      (tables (terms n b) k).map (Formula.atom k symbol))

/-- Enumerate bounded formulas by constructor depth and numerical parameter bound. -/
private def formulas (n b : Nat) : Nat → List (Formula n)
  | 0 => base n b
  | depth + 1 =>
    let ps := formulas n b depth
    base n b ++ ps ++ ps.map Formula.neg ++
      (ps.flatMap fun p => ps.map (Formula.conj p)) ++
      (ps.flatMap fun p => ps.map (Formula.disj p)) ++
      (formulas (n + 1) b depth).map Formula.all ++
      (formulas (n + 1) b depth).map Formula.ex ++
      ((modes n b).flatMap fun m => ps.map (Formula.box m)) ++
      ((modes n b).flatMap fun m => ps.map (Formula.diamond m))

private theorem base_mem (p : Formula n) {b : Nat} (h : p ∈ base n b) :
    ∀ d, p ∈ formulas n b d
  | 0 => h
  | _ + 1 => by simp [formulas, h]

private theorem formulas_eventually (p : Formula n) :
    ∃ k d, ∀ b ≥ k, ∀ depth ≥ d, p ∈ formulas n b depth := by
  induction p with
  | equal a c =>
    obtain ⟨x, hx⟩ := term_eventually a
    obtain ⟨y, hy⟩ := term_eventually c
    refine ⟨max x y, 0, fun b hb d _ => base_mem _ ?_ d⟩
    simp [base, hx b (Nat.le_trans (Nat.le_max_left _ _) hb),
      hy b (Nat.le_trans (Nat.le_max_right _ _) hb)]
  | atom arity symbol args =>
    obtain ⟨k, hk⟩ := terms_eventually args
    refine ⟨max (max (arity + 1) (symbol + 1)) k, 0, fun b hb d _ => base_mem _ ?_ d⟩
    have ar : arity < b := Nat.lt_of_succ_le
      (Nat.le_trans (Nat.le_max_left _ _) (Nat.le_trans (Nat.le_max_left _ _) hb))
    have sy : symbol < b := Nat.lt_of_succ_le
      (Nat.le_trans (Nat.le_max_right _ _) (Nat.le_trans (Nat.le_max_left _ _) hb))
    have argsIn := mem_tables _ args (hk b (Nat.le_trans (Nat.le_max_right _ _) hb))
    exact List.mem_append_right _ (List.mem_flatMap.mpr ⟨arity, List.mem_range.mpr ar,
      List.mem_flatMap.mpr ⟨symbol, List.mem_range.mpr sy, List.mem_map.mpr ⟨args, argsIn, rfl⟩⟩⟩)
  | neg p ih | all p ih | ex p ih =>
    obtain ⟨k, d, h⟩ := ih
    refine ⟨k, d + 1, fun b hb depth hd => ?_⟩
    cases depth with
    | zero => contradiction
    | succ depth =>
      have hp := h b hb depth (Nat.le_of_succ_le_succ hd)
      simp [formulas, hp]
  | conj p q ihp ihq | disj p q ihp ihq =>
    obtain ⟨kp, dp, hp⟩ := ihp
    obtain ⟨kq, dq, hq⟩ := ihq
    refine ⟨max kp kq, max dp dq + 1, fun b hb depth hd => ?_⟩
    cases depth with
    | zero => contradiction
    | succ depth =>
      have depthOK := Nat.le_of_succ_le_succ hd
      have pm := hp b (Nat.le_trans (Nat.le_max_left _ _) hb) depth
        (Nat.le_trans (Nat.le_max_left _ _) depthOK)
      have qm := hq b (Nat.le_trans (Nat.le_max_right _ _) hb) depth
        (Nat.le_trans (Nat.le_max_right _ _) depthOK)
      simp [formulas, pm, qm]
  | box m p ih | diamond m p ih =>
    obtain ⟨k, d, h⟩ := ih
    obtain ⟨j, hm⟩ := mode_eventually m
    refine ⟨max k j, d + 1, fun b hb depth hd => ?_⟩
    cases depth with
    | zero => contradiction
    | succ depth =>
      have pm := h b (Nat.le_trans (Nat.le_max_left _ _) hb) depth
        (Nat.le_of_succ_le_succ hd)
      have mm := hm b (Nat.le_trans (Nat.le_max_right _ _) hb)
      simp [formulas, pm, mm]

def sentenceBatch (index : Nat) : List (Formula 0) := formulas 0 index index

theorem mem_some_sentenceBatch (p : Formula 0) : ∃ n, p ∈ sentenceBatch n := by
  obtain ⟨k, d, h⟩ := formulas_eventually p
  exact ⟨max k d, h _ (Nat.le_max_left _ _) _ (Nat.le_max_right _ _)⟩

end Kant.KroyModelSet
