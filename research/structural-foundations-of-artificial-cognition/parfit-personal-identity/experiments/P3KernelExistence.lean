import Std

namespace Parfit.P3.KernelExistence

/-- A finite topologically ordered DAG of person-stages and continuity links. -/
structure History (n : Nat) where
  edge : Fin n → Fin n → Bool
  acyclic : ∀ u v, edge u v = true → u.val < v.val

/-! ### Core `Rat` algebra helpers -/

private theorem rat_mul_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
  exact Rat.mul_pos ha hb

private theorem rat_mul_nonneg {a b : Rat} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a * b := by
  exact Rat.mul_nonneg ha hb

private theorem rat_inv_pos {a : Rat} (ha : 0 < a) : 0 < a⁻¹ := by
  exact Rat.inv_pos.mpr ha

private theorem rat_div_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  rw [Rat.div_def]
  exact rat_mul_pos ha (rat_inv_pos hb)

private theorem rat_div_self {a : Rat} (ha : a ≠ 0) : a / a = 1 := by
  rw [Rat.div_def, Rat.mul_inv_cancel a ha]

private theorem rat_mul_div_cancel_left {a b c : Rat} (hb : b ≠ 0) :
    (a * b / c) * (c / b) = a * (c / c) := by
  grind

/-! ### Finite sums over `Fin n` -/

/-- Sum of a rational function over `Fin n`. -/
def sumFin : {n : Nat} → (Fin n → Rat) → Rat
  | 0, _ => 0
  | _ + 1, f => f 0 + sumFin (fun i => f i.succ)

theorem sumFin_congr {n : Nat} {f g : Fin n → Rat} (h : ∀ i, f i = g i) :
    sumFin f = sumFin g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumFin, h 0]
    rw [ih (fun i => h i.succ)]

theorem sumFin_zero {n : Nat} : sumFin (fun _ : Fin n => (0 : Rat)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumFin, ih]
    exact Rat.add_zero 0

theorem sumFin_add {n : Nat} (f g : Fin n → Rat) :
    sumFin (fun i => f i + g i) = sumFin f + sumFin g := by
  induction n with
  | zero =>
    simp only [sumFin]
    exact (Rat.add_zero 0).symm
  | succ n ih =>
    simp only [sumFin, ih]
    grind

theorem sumFin_mul_left {n : Nat} (c : Rat) (f : Fin n → Rat) :
    c * sumFin f = sumFin (fun i => c * f i) := by
  induction n with
  | zero =>
    simp only [sumFin]
    exact Rat.mul_zero c
  | succ n ih =>
    simp only [sumFin, ← ih]
    grind

theorem sumFin_mul_right {n : Nat} (f : Fin n → Rat) (c : Rat) :
    sumFin f * c = sumFin (fun i => f i * c) := by
  induction n with
  | zero =>
    simp only [sumFin]
    exact Rat.zero_mul c
  | succ n ih =>
    simp only [sumFin, ← ih]
    grind

theorem sumFin_comm {m n : Nat} (f : Fin m → Fin n → Rat) :
    sumFin (fun i => sumFin (fun j => f i j)) = sumFin (fun j => sumFin (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [sumFin]
    symm
    exact sumFin_zero
  | succ m ih =>
    simp only [sumFin, ih, sumFin_add]

theorem sumFin_nonneg {n : Nat} {f : Fin n → Rat} (h : ∀ i, 0 ≤ f i) :
    0 ≤ sumFin f := by
  induction n with
  | zero => exact Rat.le_refl
  | succ n ih =>
    simp only [sumFin]
    have h0 := h 0
    have hr := ih (fun i => h i.succ)
    grind

theorem sumFin_pos_of_nonneg_of_pos {n : Nat} {f : Fin n → Rat}
    (hnn : ∀ i, 0 ≤ f i) (k : Fin n) (hk : 0 < f k) : 0 < sumFin f := by
  induction n with
  | zero => exact Fin.elim0 k
  | succ n ih =>
    simp only [sumFin]
    cases k using Fin.cases with
    | zero =>
      have hr := sumFin_nonneg (fun i => hnn i.succ)
      grind
    | succ k' =>
      have h0 := hnn 0
      have hr := ih (fun i => hnn i.succ) k' hk
      grind

theorem sumFin_single {n : Nat} (k : Fin n) (a : Rat) :
    sumFin (fun i : Fin n => if i == k then a else 0) = a := by
  induction n with
  | zero => exact Fin.elim0 k
  | succ n ih =>
    simp only [sumFin]
    cases k using Fin.cases with
    | zero =>
      have h0 : ((0 : Fin (n + 1)) == (0 : Fin (n + 1))) = true := by simp
      have hrest : sumFin (fun i : Fin n => if i.succ == (0 : Fin (n + 1)) then a else 0) = 0 := by
        rw [sumFin_congr (g := fun _ => 0)]
        · exact sumFin_zero
        · intro i
          have : (i.succ == (0 : Fin (n + 1))) = false := beq_false_of_ne (Fin.succ_ne_zero i)
          simp [this]
      rw [hrest]
      simp only [h0, ↓reduceIte]
      exact Rat.add_zero a
    | succ k' =>
      have h0 : ((0 : Fin (n + 1)) == k'.succ) = false :=
        beq_false_of_ne (Fin.ne_of_lt (Fin.succ_pos k'))
      simp only [h0, Bool.false_eq_true, ↓reduceIte, Rat.zero_add]
      have hrest : (fun i : Fin n => if i.succ == k'.succ then a else 0) =
          (fun i : Fin n => if i == k' then a else 0) := by
        funext i
        by_cases h : i = k'
        · subst h; simp
        · have h1 : (i == k') = false := beq_false_of_ne h
          have h2 : (i.succ == k'.succ) = false :=
            beq_false_of_ne (fun heq => h (Fin.succ_inj.mp heq))
          simp [h1, h2]
      rw [hrest, ih k']

/-! ### Sinks and computable reachability -/

/-- Sink predicate: `u` has no outgoing edges. -/
def isSink {n : Nat} (H : History n) (u : Fin n) : Bool :=
  (List.finRange n).all fun v => !H.edge u v

theorem isSink_true_iff {n : Nat} (H : History n) (u : Fin n) :
    isSink H u = true ↔ ∀ v, H.edge u v = false := by
  simp [isSink, List.all_eq_true, List.mem_finRange]

theorem isSink_false_iff {n : Nat} (H : History n) (u : Fin n) :
    isSink H u = false ↔ ∃ v, H.edge u v = true := by
  constructor
  · intro h
    by_cases hex : ∃ v, H.edge u v = true
    · exact hex
    · have hall : ∀ v, H.edge u v = false := by
        intro v
        cases he : H.edge u v with
        | false => rfl
        | true => exact absurd ⟨v, he⟩ hex
      have := (isSink_true_iff H u).mpr hall
      rw [this] at h
      cases h
  · rintro ⟨v, hv⟩
    cases hs : isSink H u with
    | false => rfl
    | true =>
      have := (isSink_true_iff H u).mp hs v
      rw [hv] at this
      cases this

/-- Fuel-bounded reachability (structurally recursive so `decide` reduces it directly). -/
def reachesFuel {n : Nat} (H : History n) : Nat → Fin n → Fin n → Bool
  | 0, u, v => u == v
  | k + 1, u, v =>
    if u == v then true
    else (List.finRange n).any fun c => H.edge u c && reachesFuel H k c v

/-- Computable reachability in `H`. -/
def reaches {n : Nat} (H : History n) (u v : Fin n) : Bool :=
  reachesFuel H n u v

/-- Whether `l` is a terminal leaf reachable from `u`. -/
def reachesLeaf {n : Nat} (H : History n) (u l : Fin n) : Bool :=
  isSink H l && reaches H u l

private theorem reachesFuel_eq_of_ge {n : Nat} (H : History n) :
    ∀ k1 k2 (u v : Fin n), n - u.val ≤ k1 → n - u.val ≤ k2 →
      reachesFuel H k1 u v = reachesFuel H k2 u v := by
  intro k1
  induction k1 with
  | zero =>
    intro k2 u v hk1 _
    have := u.isLt
    omega
  | succ k1 ih =>
    intro k2 u v hk1 hk2
    cases k2 with
    | zero =>
      have := u.isLt
      omega
    | succ k2 =>
      simp only [reachesFuel]
      by_cases heq : u == v
      · simp [heq]
      · simp only [heq, Bool.false_eq_true, ↓reduceIte]
        congr 1
        funext c
        cases he : H.edge u c with
        | false => rfl
        | true =>
          have hlt := H.acyclic u c he
          have hclt := c.isLt
          simp only [Bool.true_and]
          exact ih k2 c v (by omega) (by omega)

private theorem reaches_unfold {n : Nat} (H : History n) (u v : Fin n) :
    reaches H u v =
      if u == v then true
      else (List.finRange n).any fun c => H.edge u c && reaches H c v := by
  unfold reaches
  have h1 : reachesFuel H n u v = reachesFuel H (n + 1) u v :=
    reachesFuel_eq_of_ge H n (n + 1) u v (by omega) (by omega)
  rw [h1]
  rfl

theorem reaches_self {n : Nat} (H : History n) (u : Fin n) : reaches H u u = true := by
  rw [reaches_unfold]
  simp

theorem reaches_sink_iff {n : Nat} (H : History n) {u l : Fin n} (hs : isSink H u = true) :
    reaches H u l = true ↔ u = l := by
  constructor
  · intro hr
    rw [reaches_unfold] at hr
    by_cases heq : u == l
    · exact eq_of_beq heq
    · simp only [heq, Bool.false_eq_true, ↓reduceIte, List.any_eq_true, Bool.and_eq_true] at hr
      obtain ⟨c, _, hc, _⟩ := hr
      have hno := (isSink_true_iff H u).mp hs c
      rw [hno] at hc
      cases hc
  · intro heq; subst heq; exact reaches_self H u

theorem reachesLeaf_sink_iff {n : Nat} (H : History n) {u l : Fin n} (hs : isSink H u = true) :
    reachesLeaf H u l = true ↔ u = l := by
  simp only [reachesLeaf, Bool.and_eq_true]
  constructor
  · intro ⟨_, hr⟩; exact (reaches_sink_iff H hs).mp hr
  · intro heq; subst heq; exact ⟨hs, reaches_self H u⟩

theorem reachesLeaf_internal_iff {n : Nat} (H : History n) {u l : Fin n} (hns : isSink H u = false) :
    reachesLeaf H u l = true ↔ ∃ c, H.edge u c = true ∧ reachesLeaf H c l = true := by
  simp only [reachesLeaf, Bool.and_eq_true]
  constructor
  · intro ⟨hsl, hr⟩
    rw [reaches_unfold] at hr
    by_cases heq : u == l
    · have : u = l := eq_of_beq heq
      subst this
      rw [hsl] at hns
      cases hns
    · simp only [heq, Bool.false_eq_true, ↓reduceIte, List.any_eq_true, Bool.and_eq_true] at hr
      obtain ⟨c, _, he, hrc⟩ := hr
      exact ⟨c, he, hsl, hrc⟩
  · rintro ⟨c, he, hsl, hrc⟩
    refine ⟨hsl, ?_⟩
    rw [reaches_unfold]
    by_cases heq : u == l
    · simp [heq]
    · simp only [heq, Bool.false_eq_true, ↓reduceIte, List.any_eq_true, Bool.and_eq_true]
      exact ⟨c, List.mem_finRange c, he, hrc⟩

theorem exists_reachesLeaf {n : Nat} (H : History n) (u : Fin n) :
    ∃ l, reachesLeaf H u l = true := by
  suffices ∀ d (u : Fin n), n - u.val ≤ d → ∃ l, reachesLeaf H u l = true from
    this (n - u.val) u (Nat.le_refl _)
  intro d
  induction d with
  | zero =>
    intro u hu
    have := u.isLt
    omega
  | succ d ih =>
    intro u hu
    cases hs : isSink H u with
    | true => exact ⟨u, (reachesLeaf_sink_iff H hs).mpr rfl⟩
    | false =>
      obtain ⟨c, hc⟩ := (isSink_false_iff H u).mp hs
      have hlt := H.acyclic u c hc
      obtain ⟨l, hl⟩ := ih c (by omega)
      exact ⟨l, (reachesLeaf_internal_iff H hs).mpr ⟨c, hc, hl⟩⟩

/-! ### Branch-splitting kernels and induced leaf caring weights -/

/-- A strictly positive normalized branch-splitting caring kernel on `H`. -/
structure Kernel {n : Nat} (H : History n) where
  prob : Fin n → Fin n → Rat
  pos_of_edge : ∀ u v, H.edge u v = true → 0 < prob u v
  zero_of_not_edge : ∀ u v, H.edge u v = false → prob u v = 0
  sum_one : ∀ u, isSink H u = false → sumFin (fun v => prob u v) = 1

/-- Fuel-bounded leaf caring weight. -/
def leafWeightFuel {n : Nat} (H : History n) (K : Kernel H) : Nat → Fin n → Fin n → Rat
  | 0, u, l => if u == l then 1 else 0
  | k + 1, u, l =>
    if isSink H u then
      if u == l then 1 else 0
    else
      sumFin fun v => if H.edge u v then K.prob u v * leafWeightFuel H K k v l else 0

/-- Leaf caring weight `w(u, l)` induced by a branch-splitting kernel `K`. -/
def leafWeight {n : Nat} (H : History n) (K : Kernel H) (u l : Fin n) : Rat :=
  leafWeightFuel H K n u l

private theorem leafWeightFuel_eq_of_ge {n : Nat} (H : History n) (K : Kernel H) :
    ∀ k1 k2 (u l : Fin n), n - u.val ≤ k1 → n - u.val ≤ k2 →
      leafWeightFuel H K k1 u l = leafWeightFuel H K k2 u l := by
  intro k1
  induction k1 with
  | zero =>
    intro k2 u l hk1 _
    have := u.isLt
    omega
  | succ k1 ih =>
    intro k2 u l hk1 hk2
    cases k2 with
    | zero =>
      have := u.isLt
      omega
    | succ k2 =>
      simp only [leafWeightFuel]
      cases hs : isSink H u with
      | true => rfl
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        apply sumFin_congr
        intro v
        cases hv : H.edge u v with
        | false => rfl
        | true =>
          have hlt := H.acyclic u v hv
          have hvlt := v.isLt
          simp only [↓reduceIte]
          rw [ih k2 v l (by omega) (by omega)]

theorem leafWeight_unfold {n : Nat} (H : History n) (K : Kernel H) (u l : Fin n) :
    leafWeight H K u l =
      if isSink H u then
        if u == l then 1 else 0
      else
        sumFin fun v => if H.edge u v then K.prob u v * leafWeight H K v l else 0 := by
  unfold leafWeight
  have h1 : leafWeightFuel H K n u l = leafWeightFuel H K (n + 1) u l :=
    leafWeightFuel_eq_of_ge H K n (n + 1) u l (by omega) (by omega)
  rw [h1]
  rfl

theorem leafWeight_nonneg {n : Nat} (H : History n) (K : Kernel H) (u l : Fin n) :
    0 ≤ leafWeight H K u l := by
  suffices ∀ d (u : Fin n), n - u.val ≤ d → 0 ≤ leafWeight H K u l from
    this (n - u.val) u (Nat.le_refl _)
  intro d
  induction d with
  | zero =>
    intro u hu; have := u.isLt; omega
  | succ d ih =>
    intro u hu
    rw [leafWeight_unfold]
    cases hs : isSink H u with
    | true =>
      simp only [↓reduceIte]
      split <;> decide
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      apply sumFin_nonneg
      intro v
      cases hv : H.edge u v with
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        exact Rat.le_refl
      | true =>
        simp only [↓reduceIte]
        have hlt := H.acyclic u v hv
        have hp : 0 ≤ K.prob u v := Rat.le_of_lt (K.pos_of_edge u v hv)
        exact rat_mul_nonneg hp (ih v (by omega))

theorem leafWeight_pos_iff {n : Nat} (H : History n) (K : Kernel H) (u l : Fin n) :
    0 < leafWeight H K u l ↔ reachesLeaf H u l = true := by
  suffices ∀ d (u : Fin n), n - u.val ≤ d → (0 < leafWeight H K u l ↔ reachesLeaf H u l = true) from
    this (n - u.val) u (Nat.le_refl _)
  intro d
  induction d with
  | zero =>
    intro u hu; have := u.isLt; omega
  | succ d ih =>
    intro u hu
    rw [leafWeight_unfold]
    cases hs : isSink H u with
    | true =>
      simp only [↓reduceIte]
      rw [reachesLeaf_sink_iff H hs]
      by_cases heq : u == l
      · have heq' : u = l := eq_of_beq heq
        simp only [heq', beq_self_eq_true, ↓reduceIte, iff_true]
        decide
      · have hne : u ≠ l := fun h => heq (beq_iff_eq.mpr h)
        simp [heq, hne]
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      rw [reachesLeaf_internal_iff H hs]
      constructor
      · intro hpos
        by_cases hex : ∃ c, H.edge u c = true ∧ reachesLeaf H c l = true
        · exact hex
        · have hzero : sumFin (fun v => if H.edge u v then K.prob u v * leafWeight H K v l else 0) = 0 := by
            rw [sumFin_congr (g := fun _ => 0)]
            · exact sumFin_zero
            · intro v
              cases hv : H.edge u v with
              | false => simp
              | true =>
                simp only [↓reduceIte]
                have hlt := H.acyclic u v hv
                have hnot : ¬ (0 < leafWeight H K v l) := fun hvp =>
                  hex ⟨v, hv, (ih v (by omega)).mp hvp⟩
                have hnn := leafWeight_nonneg H K v l
                have hwl : leafWeight H K v l = 0 := by grind
                rw [hwl, Rat.mul_zero]
          rw [hzero] at hpos
          grind
      · rintro ⟨c, hc, hrc⟩
        have hlt := H.acyclic u c hc
        apply sumFin_pos_of_nonneg_of_pos _ c
        · simp only [hc, ↓reduceIte]
          exact rat_mul_pos (K.pos_of_edge u c hc) ((ih c (by omega)).mpr hrc)
        · intro v
          cases hv : H.edge u v with
          | false =>
            simp only [Bool.false_eq_true, ↓reduceIte]
            exact Rat.le_refl
          | true =>
            simp only [↓reduceIte]
            exact rat_mul_nonneg (Rat.le_of_lt (K.pos_of_edge u v hv)) (leafWeight_nonneg H K v l)

theorem leafWeight_eq_zero_of_not_reaches {n : Nat} (H : History n) (K : Kernel H)
    {u l : Fin n} (h : reachesLeaf H u l = false) : leafWeight H K u l = 0 := by
  have hnn := leafWeight_nonneg H K u l
  have hnp : ¬ (0 < leafWeight H K u l) := by
    intro hpos
    have hr := (leafWeight_pos_iff H K u l).mp hpos
    rw [h] at hr
    cases hr
  grind

theorem leafWeight_sum_one {n : Nat} (H : History n) (K : Kernel H) (u : Fin n) :
    sumFin (fun l => leafWeight H K u l) = 1 := by
  suffices ∀ d (u : Fin n), n - u.val ≤ d → sumFin (fun l => leafWeight H K u l) = 1 from
    this (n - u.val) u (Nat.le_refl _)
  intro d
  induction d with
  | zero =>
    intro u hu; have := u.isLt; omega
  | succ d ih =>
    intro u hu
    have hfun : (fun l => leafWeight H K u l) =
        (fun l => if isSink H u then (if u == l then 1 else 0)
          else sumFin fun v => if H.edge u v then K.prob u v * leafWeight H K v l else 0) := by
      funext l; exact leafWeight_unfold H K u l
    rw [hfun]
    cases hs : isSink H u with
    | true =>
      simp only [↓reduceIte]
      have hcomm : (fun l => if u == l then (1 : Rat) else 0) =
          (fun l => if l == u then (1 : Rat) else 0) := by
        funext l
        by_cases h : u = l
        · subst h; simp
        · have h1 : (u == l) = false := beq_false_of_ne h
          have h2 : (l == u) = false := beq_false_of_ne (Ne.symm h)
          simp [h1, h2]
      rw [hcomm, sumFin_single]
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      rw [sumFin_comm]
      have hinner : (fun v => sumFin (fun l => if H.edge u v then K.prob u v * leafWeight H K v l else 0)) =
          (fun v => K.prob u v) := by
        funext v
        cases hv : H.edge u v with
        | true =>
          simp only [↓reduceIte]
          have hlt := H.acyclic u v hv
          rw [← sumFin_mul_left, ih v (by omega), Rat.mul_one]
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte, sumFin_zero]
          exact (K.zero_of_not_edge u v hv).symm
      rw [hinner, K.sum_one u hs]

/-! ### Dynamic consistency and exact fractional tilings -/

/-- Dynamic consistency of a kernel across every edge `u → v` (proportionality on `Leaves(v)`). -/
def DynamicallyConsistentKernel {n : Nat} (H : History n) (K : Kernel H) : Prop :=
  ∀ u v, H.edge u v = true →
    ∀ l1 l2, reachesLeaf H v l1 = true → reachesLeaf H v l2 = true →
      leafWeight H K u l1 * leafWeight H K v l2 = leafWeight H K u l2 * leafWeight H K v l1

/-- Local exact fractional tiling condition at every internal node `u`:
    there exist strictly positive rational weights `c(v) > 0` on children `v` of `u`
    whose sum over children reaching `l` equals `1` for every leaf `l ∈ Leaves(u)`. -/
def HasExactFractionalTiling {n : Nat} (H : History n) : Prop :=
  ∀ u, isSink H u = false →
    ∃ c : Fin n → Rat,
      (∀ v, H.edge u v = true → 0 < c v) ∧
      ∀ l, reachesLeaf H u l = true →
        sumFin (fun v => if H.edge u v && reachesLeaf H v l then c v else 0) = 1

/-- Given any positive global leaf weights `q`, define `Z(u) = ∑_{l ∈ Leaves(u)} q(l)`. -/
def leafMass {n : Nat} (H : History n) (q : Fin n → Rat) (u : Fin n) : Rat :=
  sumFin fun l => if reachesLeaf H u l then q l else 0

theorem leafMass_pos {n : Nat} (H : History n) (q : Fin n → Rat)
    (hq : ∀ l, isSink H l = true → 0 < q l) (u : Fin n) : 0 < leafMass H q u := by
  obtain ⟨l, hl⟩ := exists_reachesLeaf H u
  have hsl : isSink H l = true := by
    simp only [reachesLeaf, Bool.and_eq_true] at hl
    exact hl.1
  apply sumFin_pos_of_nonneg_of_pos _ l
  · simp only [hl, ↓reduceIte]
    exact hq l hsl
  · intro l'
    cases hr : reachesLeaf H u l' with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact Rat.le_refl
    | true =>
      simp only [↓reduceIte]
      have hsl' : isSink H l' = true := by
        simp only [reachesLeaf, Bool.and_eq_true] at hr
        exact hr.1
      exact Rat.le_of_lt (hq l' hsl')

/-- Main theorem (sufficiency + prescribed global leaf weights):
    if `H` has an exact fractional tiling at every internal node, then for ANY positive
    global leaf weights `q`, there exists a dynamically consistent kernel whose induced
    leaf weights are the exact conditional distribution `q(l) / Z(u)` on `Leaves(u)`. -/
theorem exists_dc_kernel_for_global_weights {n : Nat} (H : History n)
    (htile : HasExactFractionalTiling H)
    (q : Fin n → Rat) (hq : ∀ l, isSink H l = true → 0 < q l) :
    ∃ K : Kernel H,
      DynamicallyConsistentKernel H K ∧
      ∀ u l, leafWeight H K u l = if reachesLeaf H u l then q l / leafMass H q u else 0 := by
  let cChoice : Fin n → Fin n → Rat := fun u =>
    if hs : isSink H u = false then Classical.choose (htile u hs) else fun _ => 0
  have hcPos : ∀ u, isSink H u = false → ∀ v, H.edge u v = true → 0 < cChoice u v := by
    intro u hs
    simp only [cChoice, hs, ↓reduceDIte]
    exact (Classical.choose_spec (htile u hs)).1
  have hcSum : ∀ u, isSink H u = false → ∀ l, reachesLeaf H u l = true →
      sumFin (fun v => if H.edge u v && reachesLeaf H v l then cChoice u v else 0) = 1 := by
    intro u hs
    simp only [cChoice, hs, ↓reduceDIte]
    exact (Classical.choose_spec (htile u hs)).2
  let K : Kernel H := {
    prob := fun u v =>
      if H.edge u v then cChoice u v * leafMass H q v / leafMass H q u else 0
    pos_of_edge := by
      intro u v hv
      have hns : isSink H u = false := (isSink_false_iff H u).mpr ⟨v, hv⟩
      simp only [hv, ↓reduceIte]
      exact rat_div_pos (rat_mul_pos (hcPos u hns v hv) (leafMass_pos H q hq v)) (leafMass_pos H q hq u)
    zero_of_not_edge := by
      intro u v hv
      simp [hv]
    sum_one := by
      intro u hs
      have hzu := leafMass_pos H q hq u
      have hzuNe : leafMass H q u ≠ 0 := by grind
      have hstep : sumFin (fun v => if H.edge u v then cChoice u v * leafMass H q v / leafMass H q u else 0) =
          sumFin (fun v => sumFin (fun l => if H.edge u v && reachesLeaf H v l then cChoice u v * q l else 0)) /
          leafMass H q u := by
        rw [Rat.div_def, sumFin_mul_right]
        apply sumFin_congr
        intro v
        cases hv : H.edge u v with
        | false =>
          simp only [Bool.false_eq_true, Bool.false_and, ↓reduceIte, sumFin_zero]
          exact (Rat.zero_mul _).symm
        | true =>
          simp only [Bool.true_and, ↓reduceIte, leafMass, sumFin_mul_left]
          have hinner : (fun l => cChoice u v * (if reachesLeaf H v l then q l else 0)) =
              (fun l => if reachesLeaf H v l then cChoice u v * q l else 0) := by
            funext l; split <;> simp
          rw [hinner, Rat.div_def]
      rw [hstep, sumFin_comm]
      have hinner2 : (fun l => sumFin (fun v => if H.edge u v && reachesLeaf H v l then cChoice u v * q l else 0)) =
          (fun l => if reachesLeaf H u l then q l else 0) := by
        funext l
        cases hrl : reachesLeaf H u l with
        | true =>
          simp only [↓reduceIte]
          have hfac : (fun v => if H.edge u v && reachesLeaf H v l then cChoice u v * q l else 0) =
              (fun v => (if H.edge u v && reachesLeaf H v l then cChoice u v else 0) * q l) := by
            funext v; split <;> simp
          rw [hfac, ← sumFin_mul_right, hcSum u hs l hrl, Rat.one_mul]
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte]
          rw [sumFin_congr (g := fun _ => 0)]
          · exact sumFin_zero
          · intro v
            cases hv : H.edge u v with
            | false => simp
            | true =>
              cases hrv : reachesLeaf H v l with
              | false => simp
              | true =>
                have hru := (reachesLeaf_internal_iff H hs).mpr ⟨v, hv, hrv⟩
                rw [hru] at hrl
                cases hrl
      rw [hinner2]
      change leafMass H q u / leafMass H q u = 1
      exact rat_div_self hzuNe
  }
  have hformula : ∀ u l, leafWeight H K u l = if reachesLeaf H u l then q l / leafMass H q u else 0 := by
    intro u
    suffices ∀ d (u : Fin n), n - u.val ≤ d →
        ∀ l, leafWeight H K u l = if reachesLeaf H u l then q l / leafMass H q u else 0 from
      this (n - u.val) u (Nat.le_refl _)
    intro d
    induction d with
    | zero =>
      intro u hu; have := u.isLt; omega
    | succ d ih =>
      intro u hu l
      rw [leafWeight_unfold]
      cases hs : isSink H u with
      | true =>
        simp only [↓reduceIte]
        have hz : leafMass H q u = q u := by
          unfold leafMass
          have hfun : (fun l' => if reachesLeaf H u l' then q l' else 0) =
              (fun l' => if l' == u then q u else 0) := by
            funext l'
            by_cases h : u = l'
            · subst h
              have hr := (reachesLeaf_sink_iff H hs).mpr rfl
              simp [hr]
            · have hr : reachesLeaf H u l' = false := by
                cases hrl : reachesLeaf H u l' with
                | false => rfl
                | true => exact absurd ((reachesLeaf_sink_iff H hs).mp hrl) h
              have hne : (l' == u) = false := beq_false_of_ne (Ne.symm h)
              simp [hr, hne]
          rw [hfun, sumFin_single]
        by_cases heq : u == l
        · have heq' : u = l := eq_of_beq heq
          subst heq'
          have hr := (reachesLeaf_sink_iff H hs).mpr rfl
          have hqu : q u ≠ 0 := by have := hq u hs; grind
          simp [hr, hz, rat_div_self hqu]
        · have hne : u ≠ l := fun h => heq (beq_iff_eq.mpr h)
          have hr : reachesLeaf H u l = false := by
            cases hrl : reachesLeaf H u l with
            | false => rfl
            | true => exact absurd ((reachesLeaf_sink_iff H hs).mp hrl) hne
          simp [heq, hr]
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        have hterms : (fun v => if H.edge u v then K.prob u v * leafWeight H K v l else 0) =
            (fun v => (if H.edge u v && reachesLeaf H v l then cChoice u v else 0) * (q l / leafMass H q u)) := by
          funext v
          cases hv : H.edge u v with
          | false => simp
          | true =>
            have hlt := H.acyclic u v hv
            have hwv := ih v (by omega) l
            simp only [↓reduceIte, Bool.true_and, hwv]
            cases hrv : reachesLeaf H v l with
            | false => simp
            | true =>
              have hzvNe : leafMass H q v ≠ 0 := by have := leafMass_pos H q hq v; grind
              simp only [↓reduceIte, K, hv]
              rw [Rat.div_def, Rat.div_def, Rat.div_def]
              have hcancel : leafMass H q v * (leafMass H q v)⁻¹ = 1 :=
                Rat.mul_inv_cancel _ hzvNe
              grind
        rw [hterms, ← sumFin_mul_right]
        cases hru : reachesLeaf H u l with
        | true =>
          rw [hcSum u hs l hru, Rat.one_mul]
          simp
        | false =>
          have hzero : sumFin (fun v => if H.edge u v && reachesLeaf H v l then cChoice u v else 0) = 0 := by
            rw [sumFin_congr (g := fun _ => 0)]
            · exact sumFin_zero
            · intro v
              cases hv : H.edge u v with
              | false => simp
              | true =>
                cases hrv : reachesLeaf H v l with
                | false => simp
                | true =>
                  have := (reachesLeaf_internal_iff H hs).mpr ⟨v, hv, hrv⟩
                  rw [this] at hru
                  cases hru
          rw [hzero]
          simp
  refine ⟨K, ?_, hformula⟩
  intro u v hv l1 l2 hl1 hl2
  have hns : isSink H u = false := (isSink_false_iff H u).mpr ⟨v, hv⟩
  have hul1 : reachesLeaf H u l1 = true := (reachesLeaf_internal_iff H hns).mpr ⟨v, hv, hl1⟩
  have hul2 : reachesLeaf H u l2 = true := (reachesLeaf_internal_iff H hns).mpr ⟨v, hv, hl2⟩
  rw [hformula u l1, hformula v l2, hformula u l2, hformula v l1]
  simp only [hul1, hl2, hul2, hl1, ↓reduceIte, Rat.div_def]
  grind

/-- Main characterization theorem: a finite DAG admits a strictly positive dynamically
    consistent branch-splitting kernel if and only if every internal node admits a
    strictly positive exact fractional tiling of its reachable leaves by its children's leaves. -/
theorem exists_dc_kernel_iff_exact_fractional_tiling {n : Nat} (H : History n) :
    (∃ K : Kernel H, DynamicallyConsistentKernel H K) ↔ HasExactFractionalTiling H := by
  constructor
  · rintro ⟨K, hdc⟩ u hs
    let α : Fin n → Rat := fun v =>
      sumFin fun l => if reachesLeaf H v l then leafWeight H K u l else 0
    have hαPos : ∀ v, H.edge u v = true → 0 < α v := by
      intro v hv
      obtain ⟨l, hl⟩ := exists_reachesLeaf H v
      have hul : reachesLeaf H u l = true := (reachesLeaf_internal_iff H hs).mpr ⟨v, hv, hl⟩
      apply sumFin_pos_of_nonneg_of_pos _ l
      · simp only [hl, ↓reduceIte]
        exact (leafWeight_pos_iff H K u l).mpr hul
      · intro l'
        split
        · exact leafWeight_nonneg H K u l'
        · exact Rat.le_refl
    have hcond : ∀ v, H.edge u v = true → ∀ l, reachesLeaf H v l = true →
        leafWeight H K u l = α v * leafWeight H K v l := by
      intro v hv l hl
      have hsum : sumFin (fun l2 => leafWeight H K u l * leafWeight H K v l2) =
          sumFin (fun l2 => if reachesLeaf H v l2 then leafWeight H K u l2 * leafWeight H K v l else 0) := by
        apply sumFin_congr
        intro l2
        cases hl2 : reachesLeaf H v l2 with
        | true =>
          simp only [↓reduceIte]
          exact hdc u v hv l l2 hl hl2
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte]
          rw [leafWeight_eq_zero_of_not_reaches H K hl2, Rat.mul_zero]
      rw [← sumFin_mul_left, leafWeight_sum_one H K v, Rat.mul_one] at hsum
      have hrhs : sumFin (fun l2 => if reachesLeaf H v l2 then leafWeight H K u l2 * leafWeight H K v l else 0) =
          α v * leafWeight H K v l := by
        rw [sumFin_mul_right]
        apply sumFin_congr
        intro l2
        split <;> simp
      rw [hsum, hrhs]
    refine ⟨fun v => if H.edge u v then K.prob u v / α v else 0, ?_, ?_⟩
    · intro v hv
      simp only [hv, ↓reduceIte]
      exact rat_div_pos (K.pos_of_edge u v hv) (hαPos v hv)
    · intro l hl
      have hwuPos : 0 < leafWeight H K u l := (leafWeight_pos_iff H K u l).mpr hl
      have hwuNe : leafWeight H K u l ≠ 0 := by grind
      have hexpand : leafWeight H K u l =
          sumFin (fun v => if H.edge u v then K.prob u v * leafWeight H K v l else 0) := by
        rw [leafWeight_unfold]
        simp [hs]
      have hfactor : sumFin (fun v => if H.edge u v then K.prob u v * leafWeight H K v l else 0) =
          sumFin (fun v => if H.edge u v && reachesLeaf H v l then K.prob u v / α v else 0) * leafWeight H K u l := by
        rw [sumFin_mul_right]
        apply sumFin_congr
        intro v
        cases hv : H.edge u v with
        | false => simp
        | true =>
          simp only [↓reduceIte, Bool.true_and]
          cases hrv : reachesLeaf H v l with
          | false =>
            simp only [Bool.false_eq_true, ↓reduceIte, Rat.zero_mul]
            rw [leafWeight_eq_zero_of_not_reaches H K hrv, Rat.mul_zero]
          | true =>
            simp only [↓reduceIte]
            have hαNe : α v ≠ 0 := by have := hαPos v hv; grind
            have hrel := hcond v hv l hrv
            rw [hrel, Rat.div_def]
            have hcancel : (α v)⁻¹ * α v = 1 := Rat.inv_mul_cancel _ hαNe
            grind
      have heq : leafWeight H K u l =
          sumFin (fun v => if H.edge u v && reachesLeaf H v l then K.prob u v / α v else 0) * leafWeight H K u l :=
        hexpand.trans hfactor
      have hsimp : (fun v => if H.edge u v && reachesLeaf H v l then
            (if H.edge u v then K.prob u v / α v else 0) else 0) =
          (fun v => if H.edge u v && reachesLeaf H v l then K.prob u v / α v else 0) := by
        funext v
        cases H.edge u v <;> simp
      rw [hsimp]
      have hmul : (sumFin (fun v => if H.edge u v && reachesLeaf H v l then K.prob u v / α v else 0) - 1) *
          leafWeight H K u l = 0 := by grind
      have hcancel := congrArg (fun x => x * (leafWeight H K u l)⁻¹) hmul
      simp only [Rat.zero_mul] at hcancel
      rw [Rat.mul_assoc, Rat.mul_inv_cancel _ hwuNe, Rat.mul_one] at hcancel
      grind
  · intro htile
    obtain ⟨K, hdc, _⟩ := exists_dc_kernel_for_global_weights H htile (fun _ => 1) (fun _ _ => by decide)
    exact ⟨K, hdc⟩

/-! ### Concrete 5-stage witnesses -/

/-- Rescued 5-stage DAG: `0 → {1, 3, 4}`, `1 → {2, 3, 4}`, `2 → 4`.
    Uniform weights fail dynamic consistency, yet an exact positive fractional tiling exists. -/
def rescuedDAG : History 5 where
  edge u v :=
    (u.val == 0 && (v.val == 1 || v.val == 3 || v.val == 4)) ||
    (u.val == 1 && (v.val == 2 || v.val == 3 || v.val == 4)) ||
    (u.val == 2 && v.val == 4)
  acyclic := by decide

theorem rescuedDAG_has_dc_kernel :
    ∃ K : Kernel rescuedDAG, DynamicallyConsistentKernel rescuedDAG K := by
  rw [exists_dc_kernel_iff_exact_fractional_tiling]
  intro u hu
  have hcases : u = 0 ∨ u = 1 ∨ u = 2 ∨ u = 3 ∨ u = 4 := by
    match u with
    | ⟨0, _⟩ => exact Or.inl rfl
    | ⟨1, _⟩ => exact Or.inr (Or.inl rfl)
    | ⟨2, _⟩ => exact Or.inr (Or.inr (Or.inl rfl))
    | ⟨3, _⟩ => exact Or.inr (Or.inr (Or.inr (Or.inl rfl)))
    | ⟨4, _⟩ => exact Or.inr (Or.inr (Or.inr (Or.inr rfl)))
  rcases hcases with rfl | rfl | rfl | rfl | rfl
  · refine ⟨fun v => if v.val == 1 || v.val == 3 || v.val == 4 then (1 : Rat) / 2 else 0, ?_, ?_⟩
    · decide +kernel
    · decide +kernel
  · refine ⟨fun v => if v.val == 3 then (1 : Rat) else if v.val == 2 || v.val == 4 then (1 : Rat) / 2 else 0, ?_, ?_⟩
    · decide +kernel
    · decide +kernel
  · refine ⟨fun v => if v.val == 4 then (1 : Rat) else 0, ?_, ?_⟩
    · decide +kernel
    · decide +kernel
  · cases hu
  · cases hu

/-- Symmetric-bypass impossible 5-stage DAG: `0 → {1, 2, 4}`, `1 → {3, 4}`, `2 → {3, 4}`.
    Every edge bypasses either all or none of its child's leaves, yet NO positive kernel
    is dynamically consistent (tiling forces `c(4) = 0`). -/
def symmetricBypassImpossibleDAG : History 5 where
  edge u v :=
    (u.val == 0 && (v.val == 1 || v.val == 2 || v.val == 4)) ||
    (u.val == 1 && (v.val == 3 || v.val == 4)) ||
    (u.val == 2 && (v.val == 3 || v.val == 4))
  acyclic := by decide

theorem symmetricBypassImpossibleDAG_no_dc_kernel :
    ¬ ∃ K : Kernel symmetricBypassImpossibleDAG, DynamicallyConsistentKernel symmetricBypassImpossibleDAG K := by
  rw [exists_dc_kernel_iff_exact_fractional_tiling]
  intro htile
  have hns0 : isSink symmetricBypassImpossibleDAG 0 = false := by decide
  obtain ⟨c, hcPos, hcSum⟩ := htile 0 hns0
  have h3 : reachesLeaf symmetricBypassImpossibleDAG 0 3 = true := by decide
  have h4 : reachesLeaf symmetricBypassImpossibleDAG 0 4 = true := by decide
  have hs3 := hcSum 3 h3
  have hs4 := hcSum 4 h4
  have hc4 : 0 < c 4 := hcPos 4 (by decide)
  have hb3 : ∀ v : Fin 5, (symmetricBypassImpossibleDAG.edge 0 v &&
      reachesLeaf symmetricBypassImpossibleDAG v 3) = (v == 1 || v == 2) := by decide
  have hb4 : ∀ v : Fin 5, (symmetricBypassImpossibleDAG.edge 0 v &&
      reachesLeaf symmetricBypassImpossibleDAG v 4) = (v == 1 || v == 2 || v == 4) := by decide
  have h3val : sumFin (fun v => if symmetricBypassImpossibleDAG.edge 0 v &&
      reachesLeaf symmetricBypassImpossibleDAG v 3 then c v else 0) = c 1 + c 2 := by
    rw [sumFin_congr (fun v => by rw [hb3 v])]
    simp [sumFin]
    grind
  have h4val : sumFin (fun v => if symmetricBypassImpossibleDAG.edge 0 v &&
      reachesLeaf symmetricBypassImpossibleDAG v 4 then c v else 0) = c 1 + c 2 + c 4 := by
    rw [sumFin_congr (fun v => by rw [hb4 v])]
    simp [sumFin]
    grind
  rw [h3val] at hs3
  rw [h4val] at hs4
  grind

#print axioms exists_dc_kernel_for_global_weights
#print axioms exists_dc_kernel_iff_exact_fractional_tiling
#print axioms rescuedDAG_has_dc_kernel
#print axioms symmetricBypassImpossibleDAG_no_dc_kernel

end Parfit.P3.KernelExistence
