module

public import CategoricalGnn.Inversion

/-!
# The theory of a posterior as coherent sequents

`Inversion.lean` states `prop:inversion` about the relation that the inversion translation
defines.  This file writes the four sequents of the theory of a posterior as syntax and
states the proposition about their translations.

* `postSingle`, `postTotal`, `postNonneg`, `postUnit`: the sequents.  `post` relates a state
  to at most one value; every state has a value; values are non-negative; and
  `⊤ ⊢ ∃ r₁. post(s₁, r₁) ∧ ∃ r₂. post(s₂, r₂) ∧ … ∧ unit(r₁ + … + rₙ)`, with one
  quantifier for each state in the order of a listing, each followed by its own `post`
  conjunct, and the sum folded from the left.
* `postTheory`: the four sequents.
* `model_postTheory_iff`: what it is for a structure of the signature of a posterior, on
  any carriers, to be a model of them.
* `model_invTr_postTheory_iff`: `prop:inversion`.  Over a finite commutative ring in which
  every element is non-negative, taken as an arithmetic, a tensor assignment satisfies the
  translations of the four sequents under the inversion translation of an outcome exactly
  when the evidence of that outcome is a unit.
* `model_invTr_postTheory_field_iff`: over an ordered field with `nonneg` the order, and no
  finiteness, a tensor assignment with non-negative joint masses satisfies them exactly
  when the evidence is not zero.

* `postHard`, `model_invTr_postHard`: the hard coding of the theory of a posterior, with no
  row for `post`, and that every model of the hard-coded architecture theory, on any
  carriers, satisfies its translation.
* `model_invTr_posterior_iff`: `prop:inversion` on any carriers.  A structure isomorphic to
  the structure of a tensor assignment satisfies the translation of every sequent of the
  theory of a posterior, hard coding included, exactly when the evidence of that assignment
  is a unit.
-/

@[expose] public section

namespace CategoricalGnn.ManySorted.Generative

open CategoricalGnn.ManySorted

/-! ## Terms and formulas of the signature of a posterior -/

section PostTerms

variable {S R : Type} {V : Type} {σ : V → PSort}

/-- The constant for a state or a value. -/
def pConst (s : PSort) (a : pCarrier S R s) : Term (psig S R) σ s :=
  Term.const (L := postSig) a

/-- The sum of two value terms. -/
def pAdd (t u : Term (psig S R) σ .value) : Term (psig S R) σ .value :=
  Term.app (L := psig S R) (Sum.inl POp.add) fun (i : Two) =>
    match i with
    | Two.fst => t
    | Two.snd => u

/-- The zero term. -/
def pZero : Term (psig S R) σ .value :=
  Term.app (L := psig S R) (Sum.inl POp.zero) fun (i : Empty) => i.elim

/-- The formula `post(s, r)`. -/
def fPost (s : Term (psig S R) σ .state) (r : Term (psig S R) σ .value) :
    Formula (psig S R) σ :=
  .rel (L := psig S R) PPred.post fun (i : Two) =>
    match i with
    | Two.fst => s
    | Two.snd => r

/-- The formula `nonneg(t)`. -/
def fPNonneg (t : Term (psig S R) σ .value) : Formula (psig S R) σ :=
  .rel (L := psig S R) PPred.nonneg fun (_ : Unit) => t

/-- The formula `unit(t)`. -/
def fPUnit (t : Term (psig S R) σ .value) : Formula (psig S R) σ :=
  .rel (L := psig S R) PPred.unit fun (_ : Unit) => t

/-- A term in a context with one more variable. -/
def pWk (s' : PSort) {s : PSort} (t : Term (psig S R) σ s) : Term (psig S R) (snoc σ s') s :=
  t.subst fun x => (Term.var (some x) : Term (psig S R) (snoc σ s') (snoc σ s' (some x)))

/-- The fresh variable of a context extended by a value. -/
def pNew : Term (psig S R) (snoc σ PSort.value) .value :=
  (Term.var none : Term (psig S R) (snoc σ PSort.value) (snoc σ PSort.value none))

/-- The body of the unit sequent for the states still to be given a value: for each, a
fresh value variable related to the state by `post`, and at the end `unit` of the sum
accumulated from the left. -/
def unitBody : (l : List S) → {V : Type} → {σ : V → PSort} →
    Option (Term (psig S R) σ .value) → Formula (psig S R) σ
  | [], _, _, none => fPUnit pZero
  | [], _, _, some t => fPUnit t
  | s :: l, _, _, acc =>
    .ex .value (.and (fPost (pConst .state s) pNew)
      (unitBody l (some (match acc with
        | none => pNew
        | some t => pAdd (pWk .value t) pNew))))

end PostTerms

/-! ## The sequents -/

section PostTheory

variable (S R : Type)

/-- The context of `post:single`: a state and two values. -/
def singleCtx : Three → PSort
  | .fst => .state
  | .snd => .value
  | .thd => .value

/-- `post(s, r) ∧ post(s, r') ⊢ r = r'`. -/
def postSingle : Sequent (psig S R) where
  V := Three
  ctx := singleCtx
  hyp := .and
    (fPost (Term.var Three.fst : Term (psig S R) singleCtx (singleCtx .fst))
      (Term.var Three.snd : Term (psig S R) singleCtx (singleCtx .snd)))
    (fPost (Term.var Three.fst : Term (psig S R) singleCtx (singleCtx .fst))
      (Term.var Three.thd : Term (psig S R) singleCtx (singleCtx .thd)))
  concl := .eq (Term.var Three.snd : Term (psig S R) singleCtx (singleCtx .snd))
    (Term.var Three.thd : Term (psig S R) singleCtx (singleCtx .thd))

/-- `⊤ ⊢_s ∃ r. post(s, r)`. -/
def postTotal : Sequent (psig S R) where
  V := Unit
  ctx _ := .state
  hyp := .top
  concl := .ex .value
    (fPost
      (Term.var (some ()) : Term (psig S R) (snoc (fun _ : Unit => PSort.state) PSort.value)
        (snoc (fun _ : Unit => PSort.state) PSort.value (some ())))
      pNew)

/-- The context of `post:nonneg`: a state and a value. -/
def nonnegCtx : Two → PSort
  | .fst => .state
  | .snd => .value

/-- `post(s, r) ⊢ nonneg(r)`. -/
def postNonneg : Sequent (psig S R) where
  V := Two
  ctx := nonnegCtx
  hyp := fPost (Term.var Two.fst : Term (psig S R) nonnegCtx (nonnegCtx .fst))
    (Term.var Two.snd : Term (psig S R) nonnegCtx (nonnegCtx .snd))
  concl := fPNonneg (Term.var Two.snd : Term (psig S R) nonnegCtx (nonnegCtx .snd))

variable {S} in
/-- `⊤ ⊢ ∃ r₁. post(s₁, r₁) ∧ ∃ r₂. post(s₂, r₂) ∧ … ∧ unit(r₁ + … + rₙ)`. -/
def postUnit (lS : Listing S) : Sequent (psig S R) where
  V := Empty
  ctx := Empty.elim
  hyp := .top
  concl := unitBody lS.list none

variable {S} in
/-- The four sequents of the theory of a posterior on states. -/
def postTheory (lS : Listing S) : Theory (psig S R) :=
  {postSingle S R, postTotal S R, postNonneg S R, postUnit R lS}

end PostTheory

/-! ## Models on any carriers -/

section Semantics

variable {S R : Type} (N : Structure (psig S R))

/-- The sum of two values in a structure. -/
def nAdd (a b : N.carrier .value) : N.carrier .value :=
  N.fn (.inl POp.add) fun (i : Two) =>
    match i with
    | Two.fst => a
    | Two.snd => b

/-- The zero of a structure. -/
def nZero : N.carrier .value :=
  N.fn (.inl POp.zero) fun (i : Empty) => i.elim

/-- The sum of a list of values folded from the left. -/
def nSum : List (N.carrier .value) → N.carrier .value
  | [] => nZero N
  | a :: l => l.foldl (nAdd N) a

/-- The sum of a list of values continued from an accumulated value, if there is one. -/
def nAcc : Option (N.carrier .value) → List (N.carrier .value) → N.carrier .value
  | none, rs => nSum N rs
  | some a, rs => rs.foldl (nAdd N) a

/-- The posterior relation of a structure. -/
def nPost (s : N.carrier .state) (r : N.carrier .value) : Prop :=
  N.rel PPred.post fun (i : Two) =>
    match i with
    | Two.fst => s
    | Two.snd => r

variable {V : Type} {σ : V → PSort}

theorem realize_fPost (ρ : Val N σ) (s : Term (psig S R) σ .state)
    (r : Term (psig S R) σ .value) :
    (fPost s r).Realize N ρ ↔ nPost N (s.eval N ρ) (r.eval N ρ) := by
  refine Iff.of_eq (congrArg (N.rel PPred.post) (funext fun i => ?_))
  cases i <;> rfl

theorem eval_pAdd (ρ : Val N σ) (t u : Term (psig S R) σ .value) :
    (pAdd t u).eval N ρ = nAdd N (t.eval N ρ) (u.eval N ρ) := by
  refine congrArg (N.fn (.inl POp.add)) (funext fun i => ?_)
  cases i <;> rfl

theorem eval_pZero (ρ : Val N σ) : (pZero : Term (psig S R) σ .value).eval N ρ = nZero N :=
  congrArg (N.fn (.inl POp.zero)) (funext fun i => i.elim)

theorem eval_pWk (ρ : Val N σ) (a : N.carrier .value) (t : Term (psig S R) σ .value) :
    (pWk .value t).eval N (snocVal N ρ a) = t.eval N ρ :=
  Term.eval_subst N _ _ t

theorem realize_post_const (ρ : Val N σ) (a : N.carrier .value) (s : S) :
    (fPost (pConst .state s) pNew).Realize N (snocVal N ρ a) ↔ nPost N (N.const .state s) a := by
  rw [realize_fPost]
  have hc : (pConst .state s : Term (psig S R) (snoc σ PSort.value) .state).eval N
      (snocVal N ρ a) = N.const .state s := Term.eval_const N _ _
  rw [hc]
  exact Iff.rfl

/-- The body of the unit sequent holds exactly when the remaining states can be given
posterior values whose sum, continued from the accumulated value, is a unit. -/
theorem realize_unitBody (l : List S) :
    ∀ {V : Type} {σ : V → PSort} (ρ : Val N σ) (acc : Option (Term (psig S R) σ .value)),
      (unitBody l acc).Realize N ρ ↔
        ∃ rs : List (N.carrier .value),
          List.Forall₂ (fun s r => nPost N (N.const .state s) r) l rs ∧
            N.rel PPred.unit fun (_ : Unit) => nAcc N (acc.map fun t => t.eval N ρ) rs := by
  induction l with
  | nil =>
    intro V σ ρ acc
    cases acc with
    | none =>
      constructor
      · intro h
        refine ⟨[], List.Forall₂.nil, ?_⟩
        have h' : N.rel PPred.unit fun (_ : Unit) =>
            (pZero : Term (psig S R) σ .value).eval N ρ := h
        rw [eval_pZero] at h'
        exact h'
      · rintro ⟨rs, hrs, hu⟩
        cases hrs
        have h' : N.rel PPred.unit fun (_ : Unit) =>
            (pZero : Term (psig S R) σ .value).eval N ρ := by
          rw [eval_pZero]
          exact hu
        exact h'
    | some t =>
      constructor
      · intro h
        exact ⟨[], List.Forall₂.nil, h⟩
      · rintro ⟨rs, hrs, hu⟩
        cases hrs
        exact hu
  | cons s l ih =>
    intro V σ ρ acc
    have step : ∀ a : N.carrier .value,
        ((match acc with
          | none => (pNew : Term (psig S R) (snoc σ PSort.value) .value)
          | some t => pAdd (pWk .value t) pNew).eval N (snocVal N ρ a)) =
          nAcc N (acc.map fun t => t.eval N ρ) [a] := by
      intro a
      cases acc with
      | none => rfl
      | some t =>
        show (pAdd (pWk .value t) pNew).eval N (snocVal N ρ a) = _
        rw [eval_pAdd, eval_pWk]
        rfl
    have fold : ∀ (a : N.carrier .value) (rs : List (N.carrier .value)),
        nAcc N (some (nAcc N (acc.map fun t => t.eval N ρ) [a])) rs =
          nAcc N (acc.map fun t => t.eval N ρ) (a :: rs) := by
      intro a rs
      cases acc <;> rfl
    constructor
    · rintro ⟨a, hpost, hrest⟩
      obtain ⟨rs, hrs, hu⟩ := (ih (snocVal N ρ a) _).1 hrest
      refine ⟨a :: rs, List.Forall₂.cons ?_ hrs, ?_⟩
      · exact (realize_post_const N ρ a s).1 hpost
      · have hu' : N.rel PPred.unit fun (_ : Unit) =>
            nAcc N (some (nAcc N (acc.map fun t => t.eval N ρ) [a])) rs := by
          have := hu
          simp only [Option.map_some] at this
          rw [step a] at this
          exact this
        rw [fold a rs] at hu'
        exact hu'
    · rintro ⟨rs, hrs, hu⟩
      obtain ⟨a, rs', hpost, hrs', rfl⟩ := List.forall₂_cons_left_iff.1 hrs
      refine ⟨a, (realize_post_const N ρ a s).2 hpost, (ih (snocVal N ρ a) _).2 ⟨rs', hrs', ?_⟩⟩
      simp only [Option.map_some]
      rw [step a, fold a rs']
      exact hu

theorem satisfied_postSingle :
    (postSingle S R).Satisfied N ↔ ∀ s r r', nPost N s r → nPost N s r' → r = r' := by
  constructor
  · intro h s r r' h1 h2
    exact h (fun i => match i with
      | Three.fst => s
      | Three.snd => r
      | Three.thd => r')
      ⟨(realize_fPost N _ _ _).2 h1, (realize_fPost N _ _ _).2 h2⟩
  · intro h ρ hyp
    exact h (ρ Three.fst) (ρ Three.snd) (ρ Three.thd)
      ((realize_fPost N ρ _ _).1 hyp.1) ((realize_fPost N ρ _ _).1 hyp.2)

theorem satisfied_postTotal :
    (postTotal S R).Satisfied N ↔ ∀ s, ∃ r, nPost N s r := by
  constructor
  · intro h s
    obtain ⟨r, hr⟩ := h (fun _ => s) trivial
    exact ⟨r, (realize_fPost N _ _ _).1 hr⟩
  · intro h ρ _
    obtain ⟨r, hr⟩ := h (ρ ())
    exact ⟨r, (realize_fPost N _ _ _).2 hr⟩

theorem satisfied_postNonneg :
    (postNonneg S R).Satisfied N ↔
      ∀ s r, nPost N s r → N.rel PPred.nonneg fun (_ : Unit) => r := by
  constructor
  · intro h s r hr
    exact h (fun i => match i with
      | Two.fst => s
      | Two.snd => r) ((realize_fPost N _ _ _).2 hr)
  · intro h ρ hyp
    exact h (ρ Two.fst) (ρ Two.snd) ((realize_fPost N ρ _ _).1 hyp)

theorem satisfied_postUnit (lS : Listing S) :
    (postUnit R lS).Satisfied N ↔
      ∃ rs : List (N.carrier .value),
        List.Forall₂ (fun s r => nPost N (N.const .state s) r) lS.list rs ∧
          N.rel PPred.unit fun (_ : Unit) => nSum N rs := by
  constructor
  · intro h
    exact (realize_unitBody N lS.list (fun x : Empty => x.elim) none).1
      (h (fun x : Empty => x.elim) trivial)
  · intro h ρ _
    exact (realize_unitBody N lS.list ρ none).2 h

/-- The models of the four posterior sequents, on any carriers. -/
theorem model_postTheory_iff (lS : Listing S) :
    Model N (postTheory R lS) ↔
      (∀ s r r', nPost N s r → nPost N s r' → r = r') ∧
      (∀ s, ∃ r, nPost N s r) ∧
      (∀ s r, nPost N s r → N.rel PPred.nonneg fun (_ : Unit) => r) ∧
      ∃ rs : List (N.carrier .value),
        List.Forall₂ (fun s r => nPost N (N.const .state s) r) lS.list rs ∧
          N.rel PPred.unit fun (_ : Unit) => nSum N rs := by
  unfold postTheory
  rw [model_insert_iff, model_insert_iff, model_insert_iff, model_singleton_iff,
    satisfied_postSingle, satisfied_postTotal, satisfied_postNonneg, satisfied_postUnit]

end Semantics

/-! ## The proposition for the translated sequents -/

/-- A list is related to its image under a function when each element is related to its
image. -/
theorem forall₂_map_self {α β : Type} (r : α → β → Prop) (f : α → β) (l : List α)
    (h : ∀ a, r a (f a)) : List.Forall₂ r l (l.map f) := by
  induction l with
  | nil => exact List.Forall₂.nil
  | cons a l ih => exact List.Forall₂.cons (h a) ih

section Proposition

variable {R : Type} [CommRing R] (nonneg : R → Prop) {S O U : Type} [Fintype S]
  (lS : Listing S) (θ : Payload S O U (semiringArith R nonneg)) (o : O)

/-- The posterior relation of the reduct is `r · e = A(o, s) · D(s)`. -/
theorem nPost_reduct (s : S) (r : R) :
    nPost ((invTr R lS o).reduct θ.toStructure) s r ↔
      r * ∑ t, θ.A o t * θ.D t = θ.A o s * θ.D s :=
  (Iff.of_eq (congrArg (((invTr R lS o).reduct θ.toStructure).rel PPred.post)
    (funext fun i => by cases i <;> rfl))).trans (reduct_post_ring nonneg lS θ o s r)

omit [Fintype S] in
/-- In the reduct the folded sum of a list of values is its sum in the ring. -/
theorem nSum_reduct (rs : List R) :
    nSum ((invTr R lS o).reduct θ.toStructure) rs = rs.sum := by
  cases rs with
  | nil => exact (List.sum_nil (α := R)).symm
  | cons a l =>
    exact (show l.foldl (fun x y : R => x + y) a = (a :: l).sum from
      (foldl_add_eq l a).trans (List.sum_cons (α := R)).symm)

/-- When the evidence is a unit and the posterior values are non-negative, a tensor
assignment satisfies the translations of the four posterior sequents. -/
theorem model_invTr_postTheory_of_isUnit (h : IsUnit (∑ s, θ.A o s * θ.D s))
    (hn : ∀ s, nonneg (θ.A o s * θ.D s * (↑h.unit⁻¹ : R))) :
    Model θ.toStructure ((invTr R lS o).theory (postTheory R lS)) := by
  rw [Translation.satisfaction_theory, model_postTheory_iff]
  have hv : ∀ s : S, nPost ((invTr R lS o).reduct θ.toStructure) s
      (θ.A o s * θ.D s * (↑h.unit⁻¹ : R)) := fun s =>
    (nPost_reduct nonneg lS θ o s _).2
      ((posterior_iff_of_isUnit (fun s => θ.A o s * θ.D s) h s _).2 rfl)
  have hval : ∀ (s : S) (r : R), nPost ((invTr R lS o).reduct θ.toStructure) s r →
      r = θ.A o s * θ.D s * (↑h.unit⁻¹ : R) := fun s r hr =>
    (posterior_iff_of_isUnit (fun s => θ.A o s * θ.D s) h s r).1
      ((nPost_reduct nonneg lS θ o s r).1 hr)
  have hsum : nSum ((invTr R lS o).reduct θ.toStructure)
      (lS.list.map fun s => θ.A o s * θ.D s * (↑h.unit⁻¹ : R)) = (1 : R) :=
    (nSum_reduct nonneg lS θ o _).trans
      ((lS.sum_map (M := R) fun s => θ.A o s * θ.D s * (↑h.unit⁻¹ : R)).trans
        (sum_posterior_of_isUnit (fun s => θ.A o s * θ.D s) h))
  refine ⟨fun s r r' h1 h2 => (hval s r h1).trans (hval s r' h2).symm, fun s => ⟨_, hv s⟩,
    fun s r hr => ?_, lS.list.map (fun s => θ.A o s * θ.D s * (↑h.unit⁻¹ : R)), ?_, hsum⟩
  · have hr' : nonneg r := (hval s r hr) ▸ hn s
    exact hr'
  · exact forall₂_map_self _ _ _ fun s => hv s

/-- If a tensor assignment satisfies the translations of the posterior sequents and there
is a state, then that state has exactly one posterior value. -/
theorem existsUnique_of_model_invTr_postTheory
    (hm : Model θ.toStructure ((invTr R lS o).theory (postTheory R lS))) (s : S) :
    ∃! r : R, r * ∑ t, θ.A o t * θ.D t = θ.A o s * θ.D s := by
  rw [Translation.satisfaction_theory, model_postTheory_iff] at hm
  obtain ⟨hsingle, htotal, -, -⟩ := hm
  obtain ⟨r, hr⟩ := htotal s
  exact ⟨r, (nPost_reduct nonneg lS θ o s r).1 hr, fun r' hr' =>
    hsingle s r' r ((nPost_reduct nonneg lS θ o s r').2 hr') hr⟩

omit [Fintype S] in
/-- If a tensor assignment satisfies the translations of the posterior sequents and there
is no state, then zero is one in the ring. -/
theorem zero_eq_one_of_model_invTr_postTheory [IsEmpty S]
    (hm : Model θ.toStructure ((invTr R lS o).theory (postTheory R lS))) : (0 : R) = 1 := by
  rw [Translation.satisfaction_theory, model_postTheory_iff] at hm
  obtain ⟨-, -, -, rs, hrs, hu⟩ := hm
  have hl : lS.list = [] := List.eq_nil_iff_forall_not_mem.2 fun a _ => isEmptyElim a
  rw [hl] at hrs
  cases hrs
  exact hu

/-- `prop:inversion` for the translated sequents.  Over a finite commutative ring in which
every element is non-negative, taken as an arithmetic, a tensor assignment satisfies the
translations of the four posterior sequents under the inversion translation of an outcome
exactly when the evidence of that outcome is a unit. -/
theorem model_invTr_postTheory_iff [Finite R] (hnn : ∀ r, nonneg r) :
    Model θ.toStructure ((invTr R lS o).theory (postTheory R lS)) ↔
      IsUnit (∑ s, θ.A o s * θ.D s) := by
  constructor
  · intro hm
    rcases isEmpty_or_nonempty S with hS | ⟨⟨s⟩⟩
    · have : Subsingleton R :=
        subsingleton_of_zero_eq_one (zero_eq_one_of_model_invTr_postTheory nonneg lS θ o hm)
      exact isUnit_of_subsingleton _
    · exact isUnit_of_existsUnique_posterior (fun s => θ.A o s * θ.D s) s
        (existsUnique_of_model_invTr_postTheory nonneg lS θ o hm s)
  · intro h
    exact model_invTr_postTheory_of_isUnit nonneg lS θ o h fun _ => hnn _

end Proposition

/-! ## Ordered fields and the rationals -/

section OrderedField

variable {K : Type} [Field K] [LinearOrder K] [IsStrictOrderedRing K] {S O U : Type}
  [Fintype S] (lS : Listing S) (θ : Payload S O U (semiringArith K fun r => 0 ≤ r)) (o : O)

/-- `prop:inversion` over an ordered field, with `nonneg` the order and no finiteness.  A
tensor assignment whose joint masses for an outcome are non-negative satisfies the
translations of the four posterior sequents exactly when the evidence of that outcome is
not zero.  The rationals are the case the package computes. -/
theorem model_invTr_postTheory_field_iff (hj : ∀ s, 0 ≤ θ.A o s * θ.D s) :
    Model θ.toStructure ((invTr K lS o).theory (postTheory K lS)) ↔
      ∑ s, θ.A o s * θ.D s ≠ 0 := by
  constructor
  · intro hm
    rcases isEmpty_or_nonempty S with hS | ⟨⟨s⟩⟩
    · exact absurd (zero_eq_one_of_model_invTr_postTheory _ lS θ o hm) zero_ne_one
    · exact (existsUnique_posterior_iff_ne_zero (fun s => θ.A o s * θ.D s) s).1
        (existsUnique_of_model_invTr_postTheory _ lS θ o hm s)
  · intro h
    refine model_invTr_postTheory_of_isUnit _ lS θ o (isUnit_iff_ne_zero.2 h) fun s => ?_
    have hinv : ((↑(isUnit_iff_ne_zero.2 h).unit⁻¹ : K)) = 1 / ∑ t, θ.A o t * θ.D t :=
      eq_div_of_mul_eq h (IsUnit.val_inv_mul _)
    show (0 : K) ≤ _
    rw [hinv]
    exact mul_nonneg (hj s) (div_nonneg zero_le_one (Finset.sum_nonneg fun t _ => hj t))

end OrderedField

/-! ## The hard coding of the theory of a posterior, and arbitrary carriers -/

section PostHard

variable {S O U : Type} {𝔸 : Arithmetic}

/-- The interpretation of each operation of the signature of a posterior: arithmetic. -/
def postFn (S : Type) (𝔸 : Arithmetic) :
    (f : POp) → ((i : pArity f) → pCarrier S 𝔸.R PSort.value) → 𝔸.R
  | .add, x => 𝔸.add (x Two.fst) (x Two.snd)
  | .mul, x => 𝔸.mul (x Two.fst) (x Two.snd)
  | .zero, _ => 𝔸.zero
  | .one, _ => 𝔸.one

/-- The states and the arithmetic as a structure for the signature of a posterior.  The
relation `post` is empty here; the hard coding below has no row for it. -/
@[reducible] def postBase (S : Type) (𝔸 : Arithmetic) : Structure postSig where
  carrier := pCarrier S 𝔸.R
  fn := postFn S 𝔸
  rel p x := match p with
    | .nonneg => 𝔸.nonneg (x ())
    | .unit => 𝔸.unit (x ())
    | .post => False

/-- The carriers of a posterior structure are finite when the states and the values are. -/
instance pCarrierFintype {R : Type} [Fintype S] [Fintype R] :
    (s : PSort) → Fintype (pCarrier S R s)
  | .state => inferInstanceAs (Fintype S)
  | .value => inferInstanceAs (Fintype R)

/-- The hard coding in the theory of a posterior: closure and distinctness for states and
values, a table row for every operation of arithmetic and a row for each of the predicates
`nonneg` and `unit`.  There is no row for `post`, which the posterior sequents constrain. -/
noncomputable def postHard (S : Type) (𝔸 : Arithmetic) [Fintype S] [Fintype 𝔸.R] :
    Theory (psig S 𝔸.R) :=
  {q | (∃ s, q = closureSeq (postBase S 𝔸) s) ∨
    (∃ s a b, a ≠ b ∧ q = distinctSeq (postBase S 𝔸) s a b) ∨
    (∃ f x, q = tableSeq (postBase S 𝔸) f x) ∨
    (∃ p x, p ≠ PPred.post ∧ (postBase S 𝔸).rel p x ∧ q = posSeq (postBase S 𝔸) p x) ∨
    ∃ p x, p ≠ PPred.post ∧ ¬(postBase S 𝔸).rel p x ∧ q = negSeq (postBase S 𝔸) p x}

variable (lS : Listing S) (o : O) (N : Structure (sig S O U 𝔸.R))

/-- In the reduct along the inversion translation, the constant of a state or a value is
the constant the structure already has for it. -/
theorem reduct_const_post (s : PSort) (a : pCarrier S 𝔸.R s) :
    ((invTr 𝔸.R lS o).reduct N).const s a = N.const (pSort s) (pEmb S O U 𝔸.R s a) :=
  Term.eval_const N _ _

variable [Fintype S] [Fintype O] [Fintype U] [Fintype 𝔸.R]

/-- The inversion translation sends the hard coding of the theory of a posterior to
consequences of the architecture theory: every model of the hard-coded architecture theory,
on any carriers, satisfies the translation of every hard-coding sequent of the theory of a
posterior. -/
theorem model_invTr_postHard (hN : Model N (archHard S O U 𝔸)) :
    Model N ((invTr 𝔸.R lS o).theory (postHard S 𝔸)) := by
  obtain ⟨hc, hd, ht, hp⟩ :=
    (model_hardCodingTheoryOn_iff (M := (Payload.zero S O U 𝔸).baseStructure) N IsArith).1 hN
  refine ((invTr 𝔸.R lS o).satisfaction_theory N _).2 ?_
  rintro q (⟨s, rfl⟩ | ⟨s, a, b, hab, rfl⟩ | ⟨f, x, rfl⟩ | ⟨p, x, hpost, hr, rfl⟩ |
    ⟨p, x, hpost, hr, rfl⟩)
  · refine (satisfied_closureSeq _ s).2 fun y => ?_
    cases s with
    | state =>
      obtain ⟨a, ha⟩ := hc GSort.state y
      exact ⟨a, ha.trans (reduct_const_post lS o N PSort.state a).symm⟩
    | value =>
      obtain ⟨a, ha⟩ := hc GSort.value y
      exact ⟨a, ha.trans (reduct_const_post lS o N PSort.value a).symm⟩
  · refine (satisfied_distinctSeq _ s a b).2 fun e => hab ?_
    have h := (reduct_const_post lS o N s a).symm.trans (e.trans (reduct_const_post lS o N s b))
    cases s with
    | state => exact hd GSort.state h
    | value => exact hd GSort.value h
  · refine (satisfied_tableSeq _ f x).2 ?_
    cases f with
    | add =>
      refine Eq.trans (congrArg (N.fn (Sum.inl GOp.add)) (funext fun i => ?_))
        ((ht GOp.add trivial x).trans (reduct_const_post lS o N PSort.value _).symm)
      cases i <;> exact reduct_const_post lS o N PSort.value _
    | mul =>
      refine Eq.trans (congrArg (N.fn (Sum.inl GOp.mul)) (funext fun i => ?_))
        ((ht GOp.mul trivial x).trans (reduct_const_post lS o N PSort.value _).symm)
      cases i <;> exact reduct_const_post lS o N PSort.value _
    | zero =>
      refine Eq.trans (congrArg (N.fn (Sum.inl GOp.zero)) (funext fun i => i.elim))
        ((ht GOp.zero trivial x).trans (reduct_const_post lS o N PSort.value _).symm)
    | one =>
      refine Eq.trans (congrArg (N.fn (Sum.inl GOp.one)) (funext fun i => i.elim))
        ((ht GOp.one trivial x).trans (reduct_const_post lS o N PSort.value _).symm)
  · refine (satisfied_posSeq (M := postBase S 𝔸) ((invTr 𝔸.R lS o).reduct N) p x).2 ?_
    cases p with
    | nonneg =>
      exact ((Iff.of_eq (congrArg (N.rel GPred.nonneg)
        (funext fun _ => reduct_const_post lS o N PSort.value (x ())))).trans
          (hp GPred.nonneg x)).2 hr
    | unit =>
      exact ((Iff.of_eq (congrArg (N.rel GPred.unit)
        (funext fun _ => reduct_const_post lS o N PSort.value (x ())))).trans
          (hp GPred.unit x)).2 hr
    | post => exact absurd rfl hpost
  · refine (satisfied_negSeq (M := postBase S 𝔸) ((invTr 𝔸.R lS o).reduct N) p x).2
      fun e => hr ?_
    cases p with
    | nonneg =>
      exact ((Iff.of_eq (congrArg (N.rel GPred.nonneg)
        (funext fun _ => reduct_const_post lS o N PSort.value (x ())))).trans
          (hp GPred.nonneg x)).1 e
    | unit =>
      exact ((Iff.of_eq (congrArg (N.rel GPred.unit)
        (funext fun _ => reduct_const_post lS o N PSort.value (x ())))).trans
          (hp GPred.unit x)).1 e
    | post => exact absurd rfl hpost

end PostHard

section Carriers

variable {R : Type} [CommRing R] (nonneg : R → Prop) {S O U : Type} [Fintype S] [Fintype O]
  [Fintype U] [Fintype R] (lS : Listing S) (o : O)

/-- `prop:inversion` on any carriers, with the hard coding.  Over a finite commutative ring
in which every element is non-negative, let `N` be a structure, on any carriers, that is
isomorphic to the structure of a tensor assignment `θ`; these are the models of the
hard-coded architecture theory.  Then `N` satisfies the translation of every sequent of the
theory of a posterior, its hard-coding sequents and its four posterior sequents, exactly
when the evidence of `θ` for the outcome is a unit. -/
theorem model_invTr_posterior_iff (hnn : ∀ r, nonneg r)
    (N : Structure (sig S O U R)) (θ : Payload S O U (semiringArith R nonneg))
    (e : Iso θ.toStructure N) :
    Model N ((invTr R lS o).theory
        (postHard S (semiringArith R nonneg) ∪ postTheory R lS)) ↔
      IsUnit (∑ s, θ.A o s * θ.D s) := by
  have hN : Model N (archHard S O U (semiringArith R nonneg)) :=
    (model_archHard_iff N).2 ⟨θ, ⟨e⟩⟩
  have hard := model_invTr_postHard (𝔸 := semiringArith R nonneg) lS o N hN
  rw [Translation.satisfaction_theory, model_union_iff]
  rw [Translation.satisfaction_theory] at hard
  refine (and_iff_right hard).trans ?_
  rw [← Translation.satisfaction_theory, ← e.model_iff]
  exact model_invTr_postTheory_iff nonneg lS θ o hnn

end Carriers

end CategoricalGnn.ManySorted.Generative
