module

public import CategoricalGnn.EvaluationTranslation
public import Mathlib.Algebra.Order.Field.Basic

/-!
# Bayesian inversion as a translation into a relation

`def:inversion` and `prop:inversion` of `docs/manuscript/03_generative.md`.

The posterior on states for an observed outcome `o` is `A(o, s) · D(s)` divided by the
evidence `e = A(o, s₁) · D(s₁) + … + A(o, sₘ) · D(sₘ)`.  The signature of arithmetic has no
division, so the posterior is a relation: `post(s, r)` holds when `r · e = A(o, s) · D(s)`.

* `postSig`, `invTr`: the signature of a posterior, with a predicate `post` on a state and
  a value, and the inversion translation into the generative signature, which is the
  identity on the shared symbols and sends `post(s, r)` to the equation above.
* `reduct_post`: over every arithmetic, the reduct of a tensor assignment along the
  inversion translation interprets `post` as that relation, with the evidence folded from
  the left in the order of the listing.
* `posterior_iff_of_isUnit`, `existsUnique_posterior_of_isUnit`,
  `sum_posterior_of_isUnit`: in a commutative ring, when the evidence is a unit each
  state has exactly one posterior value, the joint mass times the inverse of the evidence,
  and the values sum to one.
* `isUnit_of_existsUnique_posterior`: in a finite commutative ring, if some state has
  exactly one posterior value, the evidence is a unit.
* `isUnit_iff_posterior`: in a finite commutative ring the evidence is a unit exactly when
  every state has exactly one posterior value and some choice of values sums to one.
* `inversion_iff`: the same for the relation that the reduct interprets `post` as, over a
  finite commutative ring taken as an arithmetic.
* `existsUnique_posterior_iff_ne_zero`, `ne_zero_iff_posterior`, `inversion_field_iff`,
  `posterior_nonneg`: over a field, with no finiteness, a state has exactly one posterior
  value exactly when the evidence is not zero, the relation of the reduct is single-valued
  and total with values summing to one exactly then, and over an ordered field the
  posterior of non-negative joint masses is non-negative.

The statements are about the relation and about tensor assignments over the stated
arithmetic.  The sequents of the posterior theory are not written as syntax here: that
`post` is single-valued and total and that the values sum to a unit are stated directly
about the relation, with the sum a finite sum in the ring and not a fold along a listing.
`PosteriorTheory.lean` writes the sequents and states the proposition about their
translations.
The hypothesis of the finite statement cannot be dropped: over the integers the evidence
`2` is not a unit, and each joint mass that is even has exactly one posterior value.
-/

@[expose] public section

namespace CategoricalGnn.ManySorted.Generative

open CategoricalGnn.ManySorted

/-! ## The signature of a posterior and the translation -/

/-- The sorts of the theory of a posterior: states and values. -/
inductive PSort
  | state | value

/-- The operations of the theory of a posterior: those of arithmetic. -/
inductive POp
  | add | mul | zero | one

/-- The predicates: those of arithmetic and the posterior relation. -/
inductive PPred
  | nonneg | unit | post

/-- The argument positions of each operation. -/
def pArity : POp → Type
  | .add => Two
  | .mul => Two
  | .zero => Empty
  | .one => Empty

/-- The argument positions of each predicate: `post(s, r)` takes a state and a value. -/
def pPredArity : PPred → Type
  | .nonneg => Unit
  | .unit => Unit
  | .post => Two

/-- The sort of each argument of a predicate. -/
def pPredDom : (p : PPred) → pPredArity p → PSort
  | .nonneg, _ => .value
  | .unit, _ => .value
  | .post, Two.fst => .state
  | .post, Two.snd => .value

/-- The signature of a posterior on states over an arithmetic. -/
@[reducible] def postSig : Signature where
  Sorts := PSort
  Ops := POp
  arity := pArity
  dom _ _ := .value
  cod _ := .value
  Preds := PPred
  predArity := pPredArity
  predDom := pPredDom

/-- The carrier of each sort, for states `S` and values `R`. -/
def pCarrier (S R : Type) : PSort → Type
  | .state => S
  | .value => R

/-- The signature of a posterior with a constant for every state and every value. -/
abbrev psig (S R : Type) : Signature :=
  postSig.withConstants (pCarrier S R)

/-- The translation of sorts: states to states and values to values. -/
def pSort : PSort → GSort
  | .state => .state
  | .value => .value

/-- A state or a value of the theory of a posterior, as an element of the generative
signature's carrier. -/
def pEmb (S O U R : Type) : (s : PSort) → pCarrier S R s → gCarrier S O U R (pSort s)
  | .state, a => a
  | .value, a => a

section Translation

variable {S O U : Type} (R : Type) (lS : Listing S)

/-- The inversion translation `κ_o` of `def:inversion`: the identity on the symbols shared
with the generative signature, and `post(s, r) ↦ r · e = A(o, s) · D(s)`, where `e` is the
evidence term of the outcome `o`. -/
def invTr (o : O) : Translation (psig S R) (sig S O U R) where
  sort := pSort
  op f := match f with
    | .inl .add => tAdd (tVar _ Two.fst) (tVar _ Two.snd)
    | .inl .mul => tMul (tVar _ Two.fst) (tVar _ Two.snd)
    | .inl .zero => tZero
    | .inl .one => tOne
    | .inr ⟨s, a⟩ => tConst (pSort s) (pEmb S O U R s a)
  pred p := match p with
    | .nonneg => fNonneg (tVar _ ())
    | .unit => fUnit (tVar _ ())
    | .post =>
      .eq (tMul (tVar _ Two.snd) (evalTerm R lS (tConst .outcome o)))
        (tMul (tA (tConst .outcome o) (tVar _ Two.fst)) (tD (tVar _ Two.fst)))

end Translation

/-- The arguments of `post`: a state and a value. -/
def postArgs {S O U R : Type} (s : S) (r : R) :
    (i : Two) → gCarrier S O U R (pSort (pPredDom .post i))
  | Two.fst => s
  | Two.snd => r

section Reduct

variable {S O U : Type} {𝔸 : Arithmetic} (lS : Listing S) (θ : Payload S O U 𝔸)

/-- The evidence term of an outcome evaluates to the predicted value of that outcome. -/
theorem eval_evidence {V : Type} {σ : V → GSort} (ρ : Val θ.toStructure σ) (o : O) :
    (evalTerm 𝔸.R lS (tConst .outcome o) : Term (sig S O U 𝔸.R) σ .value).eval
      θ.toStructure ρ = θ.predict lS o :=
  (eval_tSum θ ρ _).trans (congrArg 𝔸.sum List.map_map)

/-- `def:inversion`: over every arithmetic, the reduct of a tensor assignment along the
inversion translation interprets `post` as the relation `r · e = A(o, s) · D(s)`, with the
evidence `e` computed in the arithmetic with the left fold. -/
theorem reduct_post (o : O)
    (x : (i : Two) → gCarrier S O U 𝔸.R (pSort (pPredDom .post i))) :
    ((invTr 𝔸.R lS o).reduct θ.toStructure).rel PPred.post x ↔
      𝔸.mul (x Two.snd) (θ.predict lS o) = 𝔸.mul (θ.A o (x Two.fst)) (θ.D (x Two.fst)) := by
  have he := congrArg (𝔸.mul (x Two.snd))
    (eval_evidence lS θ (σ := fun i => pSort (pPredDom .post i)) x o)
  exact ⟨fun h => he.symm.trans h, fun h => he.trans h⟩

end Reduct

/-! ## The relation in a commutative ring -/

section Ring

variable {R : Type} [CommRing R] {S : Type} [Fintype S] (j : S → R)

/-- When the evidence is a unit, the posterior relation holds of exactly the joint mass
times the inverse of the evidence. -/
theorem posterior_iff_of_isUnit (h : IsUnit (∑ t, j t)) (s : S) (r : R) :
    r * ∑ t, j t = j s ↔ r = j s * ↑h.unit⁻¹ := by
  constructor
  · intro hr
    rw [← hr, mul_assoc, IsUnit.mul_val_inv, mul_one]
  · rintro rfl
    rw [mul_assoc, IsUnit.val_inv_mul, mul_one]

/-- When the evidence is a unit, every state has exactly one posterior value. -/
theorem existsUnique_posterior_of_isUnit (h : IsUnit (∑ t, j t)) (s : S) :
    ∃! r, r * ∑ t, j t = j s :=
  ⟨j s * ↑h.unit⁻¹, (posterior_iff_of_isUnit j h s _).2 rfl,
    fun r hr => (posterior_iff_of_isUnit j h s r).1 hr⟩

/-- When the evidence is a unit, the posterior values sum to one. -/
theorem sum_posterior_of_isUnit (h : IsUnit (∑ t, j t)) :
    ∑ s, j s * ↑h.unit⁻¹ = 1 := by
  rw [← Finset.sum_mul, IsUnit.mul_val_inv]

/-- In a finite commutative ring, if some state has exactly one posterior value then the
evidence is a unit: multiplication by it is injective, hence onto. -/
theorem isUnit_of_existsUnique_posterior [Finite R] (s : S)
    (h : ∃! r, r * ∑ t, j t = j s) : IsUnit (∑ t, j t) := by
  obtain ⟨r₀, hr₀, huniq⟩ := h
  have hinj : Function.Injective fun r : R => r * ∑ t, j t := by
    intro a b hab
    have hab' : a * ∑ t, j t = b * ∑ t, j t := hab
    have h1 : (r₀ + (a - b)) * ∑ t, j t = j s := by
      rw [add_mul, sub_mul, hab', sub_self, add_zero, hr₀]
    have h2 := huniq _ h1
    have h3 : a - b = 0 := by
      have := congrArg (fun z => z - r₀) h2
      simpa using this
    exact sub_eq_zero.1 h3
  obtain ⟨r, hr⟩ := (Finite.injective_iff_surjective.1 hinj) 1
  exact IsUnit.of_mul_eq_one r (by rw [mul_comm]; exact hr)

/-- `prop:inversion` for the relation.  In a finite commutative ring the evidence is a unit
exactly when every state has exactly one posterior value and some choice of posterior
values sums to one. -/
theorem isUnit_iff_posterior [Finite R] :
    IsUnit (∑ t, j t) ↔
      (∀ s, ∃! r, r * ∑ t, j t = j s) ∧
        ∃ v : S → R, (∀ s, v s * ∑ t, j t = j s) ∧ ∑ s, v s = 1 := by
  constructor
  · intro h
    exact ⟨existsUnique_posterior_of_isUnit j h,
      fun s => j s * ↑h.unit⁻¹, fun s => (posterior_iff_of_isUnit j h s _).2 rfl,
      sum_posterior_of_isUnit j h⟩
  · rintro ⟨huniq, v, hv, hsum⟩
    rcases isEmpty_or_nonempty S with hS | ⟨⟨s⟩⟩
    · have h01 : (0 : R) = 1 := by
        rw [← hsum]
        exact (Finset.sum_of_isEmpty _).symm
      have : (∑ t, j t) = 1 := by
        rw [Finset.sum_of_isEmpty, h01]
      rw [this]
      exact isUnit_one
    · exact isUnit_of_existsUnique_posterior j s (huniq s)

end Ring

/-! ## The reduct over a commutative ring -/

section Inversion

variable {R : Type} [CommRing R] (nonneg : R → Prop)
  {S O U : Type} [Fintype S] (lS : Listing S)
  (θ : Payload S O U (semiringArith R nonneg))

/-- Over a commutative ring taken as an arithmetic, the relation that the reduct interprets
`post` as is `r · e = A(o, s) · D(s)` with the evidence `e` a finite sum in the ring. -/
theorem reduct_post_ring (o : O) (s : S) (r : R) :
    ((invTr R lS o).reduct θ.toStructure).rel PPred.post (postArgs s r) ↔
      r * ∑ t, θ.A o t * θ.D t = θ.A o s * θ.D s := by
  have hp : θ.predict lS o = ∑ s, θ.A o s * θ.D s :=
    semiringArith_total (nonneg := nonneg) lS _
  have h := reduct_post lS θ o (postArgs s r)
  rw [hp] at h
  exact h

/-- `prop:inversion`.  Over a finite commutative ring taken as an arithmetic, the relation
that the reduct along the inversion translation interprets `post` as is single-valued and
total, with values that sum to one for some choice, exactly when the evidence of the
outcome is a unit. -/
theorem inversion_iff [Finite R] (o : O) :
    IsUnit (∑ s, θ.A o s * θ.D s) ↔
      (∀ s : S, ∃! r : R,
          ((invTr R lS o).reduct θ.toStructure).rel PPred.post (postArgs s r)) ∧
        ∃ v : S → R,
          (∀ s, ((invTr R lS o).reduct θ.toStructure).rel PPred.post (postArgs s (v s))) ∧
            ∑ s, v s = 1 := by
  have key := reduct_post_ring nonneg lS θ o
  rw [isUnit_iff_posterior fun s => θ.A o s * θ.D s]
  exact ⟨fun ⟨hu, v, hv, hs⟩ =>
      ⟨fun s => (existsUnique_congr fun r => key s r).2 (hu s), v,
        fun s => (key s (v s)).2 (hv s), hs⟩,
    fun ⟨hu, v, hv, hs⟩ =>
      ⟨fun s => (existsUnique_congr fun r => key s r).1 (hu s), v,
        fun s => (key s (v s)).1 (hv s), hs⟩⟩

end Inversion

/-! ## Fields and the rationals -/

section Field

variable {K : Type} [Field K] {S : Type} [Fintype S] (j : S → K)

/-- Over a field, a state has exactly one posterior value exactly when the evidence is not
zero.  No finiteness of the field is needed. -/
theorem existsUnique_posterior_iff_ne_zero (s : S) :
    (∃! r, r * ∑ t, j t = j s) ↔ ∑ t, j t ≠ 0 := by
  constructor
  · rintro ⟨r₀, hr₀, huniq⟩ h0
    have h1 : (r₀ + 1) * ∑ t, j t = j s := by
      rw [h0, mul_zero]
      rw [h0, mul_zero] at hr₀
      exact hr₀
    have h2 := huniq _ h1
    have : (1 : K) = 0 := by
      have := congrArg (fun z => z - r₀) h2
      simp at this
    exact one_ne_zero this
  · intro h
    exact existsUnique_posterior_of_isUnit j (isUnit_iff_ne_zero.2 h) s

/-- Over a field with evidence that is not zero, the posterior value is the joint mass
divided by the evidence, and the values sum to one. -/
theorem posterior_div (h : ∑ t, j t ≠ 0) :
    (∀ s r, r * ∑ t, j t = j s ↔ r = j s / ∑ t, j t) ∧ ∑ s, j s / ∑ t, j t = 1 := by
  refine ⟨fun s r => ?_, ?_⟩
  · rw [eq_div_iff h]
  · rw [← Finset.sum_div, div_self h]

/-- Over a field the evidence is not zero exactly when every state has exactly one
posterior value and some choice of posterior values sums to one. -/
theorem ne_zero_iff_posterior :
    ∑ t, j t ≠ 0 ↔
      (∀ s, ∃! r, r * ∑ t, j t = j s) ∧
        ∃ v : S → K, (∀ s, v s * ∑ t, j t = j s) ∧ ∑ s, v s = 1 := by
  constructor
  · intro h
    exact ⟨fun s => (existsUnique_posterior_iff_ne_zero j s).2 h,
      fun s => j s / ∑ t, j t, fun s => ((posterior_div j h).1 s _).2 rfl,
      (posterior_div j h).2⟩
  · rintro ⟨huniq, v, -, hsum⟩
    rcases isEmpty_or_nonempty S with hS | ⟨⟨s⟩⟩
    · exact absurd (hsum.symm.trans (Finset.sum_of_isEmpty _)) one_ne_zero
    · exact (existsUnique_posterior_iff_ne_zero j s).1 (huniq s)

/-- `prop:inversion` over a field, with no finiteness.  For a field taken as an arithmetic,
the relation that the reduct along the inversion translation interprets `post` as is
single-valued and total, with values that sum to one for some choice, exactly when the
evidence of the outcome is not zero. -/
theorem inversion_field_iff (nonneg : K → Prop) {O U : Type} (lS : Listing S)
    (θ : Payload S O U (semiringArith K nonneg)) (o : O) :
    ∑ s, θ.A o s * θ.D s ≠ 0 ↔
      (∀ s : S, ∃! r : K,
          ((invTr K lS o).reduct θ.toStructure).rel PPred.post (postArgs s r)) ∧
        ∃ v : S → K,
          (∀ s, ((invTr K lS o).reduct θ.toStructure).rel PPred.post (postArgs s (v s))) ∧
            ∑ s, v s = 1 := by
  have key := reduct_post_ring nonneg lS θ o
  rw [ne_zero_iff_posterior fun s => θ.A o s * θ.D s]
  exact ⟨fun ⟨hu, v, hv, hs⟩ =>
      ⟨fun s => (existsUnique_congr fun r => key s r).2 (hu s), v,
        fun s => (key s (v s)).2 (hv s), hs⟩,
    fun ⟨hu, v, hv, hs⟩ =>
      ⟨fun s => (existsUnique_congr fun r => key s r).1 (hu s), v,
        fun s => (key s (v s)).1 (hv s), hs⟩⟩

/-- Over an ordered field, the posterior of non-negative joint masses is non-negative. -/
theorem posterior_nonneg {K : Type} [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    {S : Type} [Fintype S] (j : S → K) (hj : ∀ s, 0 ≤ j s) (s : S) :
    0 ≤ j s / ∑ t, j t :=
  div_nonneg (hj s) (Finset.sum_nonneg fun t _ => hj t)

end Field

end CategoricalGnn.ManySorted.Generative
