module

public import CategoricalGnn.FactorizedEvaluation
public import CategoricalGnn.Inversion
public import CategoricalGnn.PosteriorTheory

/-!
# Bayesian inversion for a family of state factors, with marginals

For a likelihood over a family of state factors (`Factorized.lean`), this file states and
proves `prop:inversion` of `docs/manuscript/03_generative.md` for the posterior on joint
states and for the posterior marginal at a single factor, and relates the two.

* PART A/B (`JPSort`, `JPPred`, `jpsig`, `jointInvTr`, `jointPostTheory`,
  `model_jointInvTr_postTheory_iff`, `model_jointInvTr_postTheory_field_iff`): the joint
  posterior over the full dependent product of the factors' states, as its own signature
  and theory, paralleling `PosteriorTheory.lean`'s single-factor layer. The translated
  joint sequents hold exactly when the evidence of the outcome, summed over the joint
  states, is a unit (or, over an ordered field, is non-zero).
* PART C (`margSort`, `margInvTr`, `margMass`, `model_margInvTr_postTheory_iff`,
  `model_margInvTr_postTheory_iff_evidence`): the posterior marginal at a factor `f0`,
  reusing the generic single-factor theory `postTheory`/`nPost`/`model_postTheory_iff` of
  `PosteriorTheory.lean` directly, since the marginal's reduct is a structure over the same
  signature family `psig (S f0) R`. The translated marginal sequents at `f0` hold exactly
  when the marginal total at `f0` is a unit, equivalently (`model_margInvTr_postTheory_iff_evidence`)
  when the joint evidence is a unit, since the two totals agree
  (`sum_margMass_eq_evidence`).
* `existsUnique_posterior_marginal_eq_sum_joint`: compatibility of the two. At a state `s0`
  of `f0` where both the marginal and the joint sequents are satisfied, the unique marginal
  posterior value at `s0` equals the sum, over joint states agreeing with `s0` at `f0`, of
  the unique joint posterior values.

The hard coding of the joint and marginal theories on arbitrary carriers, as in
`PosteriorTheory.lean`'s `PostHard` section, is left as a follow-up.
-/

@[expose] public section

namespace CategoricalGnn.ManySorted.Factorized

open CategoricalGnn.ManySorted
open CategoricalGnn.ManySorted.Generative (Arithmetic Listing Two Three GPred PPred PSort
  pPredDom postSig psig pCarrier isUnit_iff_posterior posterior_iff_of_isUnit
  existsUnique_posterior_of_isUnit sum_posterior_of_isUnit isUnit_of_existsUnique_posterior
  fPost fPNonneg fPUnit pConst pAdd pZero pWk pNew unitBody postSingle postTotal postNonneg
  postUnit postTheory singleCtx nonnegCtx model_postTheory_iff nPost nSum realize_fPost
  realize_post_const realize_unitBody forall₂_map_self semiringArith semiringArith_total
  postArgs invTr Payload reduct_post_ring foldl_add_eq existsUnique_posterior_iff_ne_zero)

variable {F M : Type} {S : F → Type} {O : M → Type} {U : F → Type}

/-! ## PART A: the joint posterior signature -/

/-- The sorts of the theory of a joint posterior: a sort for the state of each factor, and
a sort of values. -/
inductive JPSort (F : Type)
  | state (f : F) | value

/-- The predicates: those of arithmetic, and the posterior relation `post` on a joint state
and a value, one argument per factor plus the value. -/
inductive JPPred
  | nonneg | unit | post

/-- The argument positions of `post`: a state for every factor (`some f`) and a value
(`none`). -/
def jpPredArity : JPPred → Type
  | .nonneg => Unit
  | .unit => Unit
  | .post => Option F

/-- The sort of each argument of a predicate. -/
def jpPredDom : (p : JPPred) → jpPredArity (F := F) p → JPSort F
  | .nonneg, _ => .value
  | .unit, _ => .value
  | .post, none => .value
  | .post, some f => .state f

/-- The signature of a posterior on joint states over an arithmetic. -/
@[reducible] def jpSig (F : Type) : Signature where
  Sorts := JPSort F
  Ops := Generative.POp
  arity := Generative.pArity
  dom _ _ := .value
  cod _ := .value
  Preds := JPPred
  predArity := jpPredArity
  predDom := jpPredDom

/-- The carrier of each sort: the state of each factor, or the values. -/
def jpCarrier (S : F → Type) (R : Type) : JPSort F → Type
  | .state f => S f
  | .value => R

/-- The signature with a constant for every state and every value. -/
abbrev jpsig (S : F → Type) (R : Type) : Signature :=
  (jpSig F).withConstants (jpCarrier S R)

/-- The translation of sorts: the state of each factor to the state of that factor, values
to values. -/
def jpSort : JPSort F → FSort F M
  | .state f => .state f
  | .value => .value

/-- A state or a value of the theory of a joint posterior, as an element of the factorized
signature's carrier. -/
def jpEmb (S : F → Type) (O : M → Type) (U : F → Type) (R : Type) :
    (s : JPSort F) → jpCarrier S R s → fCarrier S O U R (jpSort (M := M) s)
  | .state _, a => a
  | .value, a => a

section Terms

variable {R : Type} {V : Type} {σ : V → FSort F M}

/-- The term for `A m (o, s)` multiplied, from the left and in the order of the listing of
the factors, by the prior of each factor at its state, with every state a term (a free
variable or a constant) instead of a fixed value. -/
def weightTermOf (lF : Listing F) (m : M) (o : Term (sig S O U R) σ (.outcome m))
    (sT : (f : F) → Term (sig S O U R) σ (.state f)) : Term (sig S O U R) σ .value :=
  lF.list.foldl (fun t f => tMul t (tD f (sT f))) (tA m o sT)

end Terms

section Translation

variable {S : F → Type} {O : M → Type} {U : F → Type} (R : Type) (lF : Listing F)

/-- The joint inversion translation: the identity on the symbols shared with the
factorized signature, and `post(s, r) ↦ r · e = A m (o, s) · D f₁ (s f₁) · … · D fₖ (s fₖ)`,
where `e` is the evidence term of the outcome `o` of the modality `m`. -/
def jointInvTr (lJ : Listing ((f : F) → S f)) (m : M) (o : O m) :
    Translation (jpsig S R) (sig S O U R) where
  sort := jpSort
  op f := match f with
    | .inl .add => tAdd (tVar _ Two.fst) (tVar _ Two.snd)
    | .inl .mul => tMul (tVar _ Two.fst) (tVar _ Two.snd)
    | .inl .zero => tZero
    | .inl .one => tOne
    | .inr ⟨s, a⟩ => tConst (jpSort s) (jpEmb S O U R s a)
  pred p := match p with
    | .nonneg => fNonneg (tVar _ ())
    | .unit => fUnit (tVar _ ())
    | .post =>
      .eq (tMul (tVar _ none) (evalTerm R lF lJ m (tConst (.outcome m) o)))
        (weightTermOf lF m (tConst (.outcome m) o) fun f => tVar _ (some f))

end Translation

/-- The arguments of `post`: a state for every factor and a value. -/
def jointPostArgs {S : F → Type} {O : M → Type} {U : F → Type} {R : Type}
    (s : (f : F) → S f) (r : R) :
    (i : Option F) → fCarrier S O U R (jpSort (M := M) (jpPredDom .post i))
  | none => r
  | some f => s f

section Reduct

variable {S : F → Type} {O : M → Type} {U : F → Type} {𝔸 : Arithmetic} (lF : Listing F)
  (lJ : Listing ((f : F) → S f)) (θ : Payload S O U 𝔸)

/-- The evidence term of an outcome evaluates to the predicted value of that outcome, for a
constant outcome term. -/
theorem eval_evalTerm_const {V : Type} {σ : V → FSort F M} (ρ : Val θ.toStructure σ) (m : M)
    (o : O m) :
    (evalTerm 𝔸.R lF lJ m (tConst (.outcome m) o) :
        Term (sig S O U 𝔸.R) σ .value).eval θ.toStructure ρ = θ.predict lF lJ m o :=
  (eval_tSum θ ρ _).trans (congrArg 𝔸.sum (List.map_map.trans (List.map_congr_left fun s _ =>
    eval_foldl_tMul θ ρ s lF.list _)))

/-- The left fold building the weight term evaluates entrywise, for every family of state
terms (not only constants). -/
theorem eval_foldl_tMul_term {V : Type} {σ : V → FSort F M} (ρ : Val θ.toStructure σ)
    (sT : (f : F) → Term (sig S O U 𝔸.R) σ (.state f)) (l : List F) :
    ∀ t : Term (sig S O U 𝔸.R) σ .value,
      (l.foldl (fun t f => tMul t (tD f (sT f))) t).eval θ.toStructure ρ =
        l.foldl (fun r f => 𝔸.mul r (θ.D f ((sT f).eval θ.toStructure ρ))) (t.eval θ.toStructure ρ) := by
  induction l with
  | nil => intro t; rfl
  | cons f l ih => intro t; exact ih _

/-- The weight term evaluates to the fold, from the left and in the order of the listing of
the factors, of the likelihood multiplied by each factor's prior at the evaluated state. -/
theorem eval_weightTermOf {V : Type} {σ : V → FSort F M} (ρ : Val θ.toStructure σ) (m : M)
    (o : Term (sig S O U 𝔸.R) σ (.outcome m))
    (sT : (f : F) → Term (sig S O U 𝔸.R) σ (.state f)) :
    (weightTermOf lF m o sT).eval θ.toStructure ρ =
      lF.list.foldl (fun r f => 𝔸.mul r (θ.D f ((sT f).eval θ.toStructure ρ)))
        (θ.A m (o.eval θ.toStructure ρ) fun f => (sT f).eval θ.toStructure ρ) :=
  eval_foldl_tMul_term θ ρ sT lF.list _

/-- Over every arithmetic, the reduct of a tensor assignment along the joint inversion
translation interprets `post` as the relation `r · e = A m (o, s) · D f₁ (s f₁) · … ·
D fₖ (s fₖ)`, with the evidence `e` and the joint mass both computed in the arithmetic with
the left fold. -/
theorem jointReduct_post (m : M) (o : O m)
    (x : (i : Option F) → fCarrier S O U 𝔸.R (jpSort (M := M) (jpPredDom .post i))) :
    ((jointInvTr 𝔸.R lF lJ m o).reduct θ.toStructure).rel JPPred.post x ↔
      𝔸.mul (x none) (θ.predict lF lJ m o) =
        lF.list.foldl (fun r f => 𝔸.mul r (θ.D f (x (some f)))) (θ.A m o fun f => x (some f)) := by
  have he := congrArg (𝔸.mul (x none)) (eval_evalTerm_const lF lJ θ x m o)
  have hw := eval_weightTermOf lF θ x m (tConst (.outcome m) o) fun f => tVar _ (some f)
  exact ⟨fun h => he.symm.trans (h.trans hw), fun h => he.trans (h.trans hw.symm)⟩

end Reduct

section RingJoint

variable {R : Type} [CommRing R] (nonneg : R → Prop) {S U : F → Type} {O : M → Type}
  [Fintype F] [DecidableEq F] [∀ f, Fintype (S f)] (lF : Listing F)
  (lJ : Listing ((f : F) → S f)) (θ : Payload S O U (semiringArith R nonneg))

/-- Over a commutative ring taken as an arithmetic, the relation that the reduct along the
joint inversion translation interprets `post` as is `r · e = A m (o, s₁, …, sₖ) · D f₁ s₁ ·
… · D fₖ sₖ`, with the evidence `e` a finite sum, over the joint states, of the likelihood
times the product of the priors. -/
theorem jointReduct_post_ring (m : M) (o : O m) (s : (f : F) → S f) (r : R) :
    ((jointInvTr R lF lJ m o).reduct θ.toStructure).rel JPPred.post (jointPostArgs s r) ↔
      r * ∑ t : (f : F) → S f, θ.A m o t * ∏ f, θ.D f (t f) =
        θ.A m o s * ∏ f, θ.D f (s f) := by
  have hp : θ.predict lF lJ m o = ∑ t : (f : F) → S f, θ.A m o t * ∏ f, θ.D f (t f) :=
    (semiringArith_total lJ _).trans (Finset.sum_congr rfl fun t _ => weight_eq lF θ m o t)
  rw [← hp, ← weight_eq lF θ m o s]
  exact jointReduct_post lF lJ θ m o (jointPostArgs s r)

/-- `prop:inversion`, for the joint posterior. Over a finite commutative ring taken as an
arithmetic, the relation that the reduct along the joint inversion translation interprets
`post` as is single-valued and total over the joint states, with values that sum to one for
some choice, exactly when the evidence of the outcome is a unit. -/
theorem joint_inversion_iff [Finite R] (m : M) (o : O m) :
    IsUnit (∑ t : (f : F) → S f, θ.A m o t * ∏ f, θ.D f (t f)) ↔
      (∀ s : (f : F) → S f, ∃! r : R,
          ((jointInvTr R lF lJ m o).reduct θ.toStructure).rel JPPred.post (jointPostArgs s r)) ∧
        ∃ v : ((f : F) → S f) → R,
          (∀ s, ((jointInvTr R lF lJ m o).reduct θ.toStructure).rel JPPred.post
              (jointPostArgs s (v s))) ∧
            ∑ s, v s = 1 := by
  have key := jointReduct_post_ring nonneg lF lJ θ m o
  rw [isUnit_iff_posterior fun t => θ.A m o t * ∏ f, θ.D f (t f)]
  exact ⟨fun ⟨hu, v, hv, hs⟩ =>
      ⟨fun s => (existsUnique_congr fun r => key s r).2 (hu s), v,
        fun s => (key s (v s)).2 (hv s), hs⟩,
    fun ⟨hu, v, hv, hs⟩ =>
      ⟨fun s => (existsUnique_congr fun r => key s r).1 (hu s), v,
        fun s => (key s (v s)).1 (hv s), hs⟩⟩

end RingJoint

/-! ## PART B: the joint posterior theory, as sequents -/

section JointPostTerms

variable {S : F → Type} {R : Type} {V : Type} {σ : V → JPSort F}

/-- The constant for a factor's state or a value. -/
def jpConst (s : JPSort F) (a : jpCarrier S R s) : Term (jpsig S R) σ s :=
  Term.const (L := jpSig F) a

/-- The sum of two value terms. -/
def jpAdd (t u : Term (jpsig S R) σ .value) : Term (jpsig S R) σ .value :=
  Term.app (L := jpsig S R) (Sum.inl Generative.POp.add) fun (i : Two) =>
    match i with
    | Two.fst => t
    | Two.snd => u

/-- The zero term. -/
def jpZero : Term (jpsig S R) σ .value :=
  Term.app (L := jpsig S R) (Sum.inl Generative.POp.zero) fun (i : Empty) => i.elim

/-- The formula `post(s₁, …, sₖ, r)`, for a state term of each factor. -/
def fJPost (sT : (f : F) → Term (jpsig S R) σ (.state f)) (r : Term (jpsig S R) σ .value) :
    Formula (jpsig S R) σ :=
  .rel (L := jpsig S R) JPPred.post fun i => match i with
    | none => r
    | some f => sT f

/-- The formula `nonneg(t)`. -/
def fJPNonneg (t : Term (jpsig S R) σ .value) : Formula (jpsig S R) σ :=
  .rel (L := jpsig S R) JPPred.nonneg fun (_ : Unit) => t

/-- The formula `unit(t)`. -/
def fJPUnit (t : Term (jpsig S R) σ .value) : Formula (jpsig S R) σ :=
  .rel (L := jpsig S R) JPPred.unit fun (_ : Unit) => t

/-- A term in a context with one more variable. -/
def jpWk (s' : JPSort F) {s : JPSort F} (t : Term (jpsig S R) σ s) :
    Term (jpsig S R) (snoc σ s') s :=
  t.subst fun x => (Term.var (some x) : Term (jpsig S R) (snoc σ s') (snoc σ s' (some x)))

/-- The fresh variable of a context extended by a value. -/
def jpNew : Term (jpsig S R) (snoc σ JPSort.value) .value :=
  (Term.var none : Term (jpsig S R) (snoc σ JPSort.value) (snoc σ JPSort.value none))

/-- The body of the joint unit sequent for the joint states still to be given a value: for
each, a fresh value variable related to the joint state by `post`, and at the end `unit` of
the sum accumulated from the left. -/
def jointUnitBody : (l : List ((f : F) → S f)) → {V : Type} → {σ : V → JPSort F} →
    Option (Term (jpsig S R) σ .value) → Formula (jpsig S R) σ
  | [], _, _, none => fJPUnit jpZero
  | [], _, _, some t => fJPUnit t
  | s :: l, _, _, acc =>
    .ex .value (.and (fJPost (fun f => jpConst (.state f) (s f)) jpNew)
      (jointUnitBody l (some (match acc with
        | none => jpNew
        | some t => jpAdd (jpWk .value t) jpNew))))

end JointPostTerms

section JointPostTheory

variable (S : F → Type) (R : Type)

/-- The context of `post:single` for the joint posterior: a state for every factor, shared
by both occurrences, and two values. -/
def jointSingleCtx : F ⊕ Two → JPSort F
  | .inl f => .state f
  | .inr .fst => .value
  | .inr .snd => .value

/-- `post(s, r) ∧ post(s, r') ⊢ r = r'`, for the joint posterior. -/
def jointPostSingle : Sequent (jpsig S R) where
  V := F ⊕ Two
  ctx := jointSingleCtx
  hyp := .and
    (fJPost (fun f => Term.var (Sum.inl f) : (f : F) →
        Term (jpsig S R) (jointSingleCtx) (jointSingleCtx (Sum.inl f)))
      (Term.var (Sum.inr Two.fst) :
        Term (jpsig S R) (jointSingleCtx) (jointSingleCtx (Sum.inr Two.fst))))
    (fJPost (fun f => Term.var (Sum.inl f) : (f : F) →
        Term (jpsig S R) (jointSingleCtx) (jointSingleCtx (Sum.inl f)))
      (Term.var (Sum.inr Two.snd) :
        Term (jpsig S R) (jointSingleCtx) (jointSingleCtx (Sum.inr Two.snd))))
  concl := .eq
    (Term.var (Sum.inr Two.fst) :
      Term (jpsig S R) (jointSingleCtx) (jointSingleCtx (Sum.inr Two.fst)))
    (Term.var (Sum.inr Two.snd) :
      Term (jpsig S R) (jointSingleCtx) (jointSingleCtx (Sum.inr Two.snd)))

/-- `⊤ ⊢_{s₁,…,sₖ} ∃ r. post(s₁, …, sₖ, r)`, for the joint posterior. -/
def jointPostTotal : Sequent (jpsig S R) where
  V := F
  ctx f := .state f
  hyp := .top
  concl := .ex .value
    (fJPost (fun f => (Term.var (some f) :
        Term (jpsig S R) (snoc (fun f : F => JPSort.state f) .value)
          (snoc (fun f : F => JPSort.state f) .value (some f)))) jpNew)

/-- The context of `post:nonneg` for the joint posterior: a state for every factor and a
value. -/
def jointNonnegCtx : F ⊕ Unit → JPSort F
  | .inl f => .state f
  | .inr () => .value

/-- `post(s, r) ⊢ nonneg(r)`, for the joint posterior. -/
def jointPostNonneg : Sequent (jpsig S R) where
  V := F ⊕ Unit
  ctx := jointNonnegCtx
  hyp := fJPost (fun f => Term.var (Sum.inl f) : (f : F) →
      Term (jpsig S R) (jointNonnegCtx) (jointNonnegCtx (Sum.inl f)))
    (Term.var (Sum.inr ()) :
      Term (jpsig S R) (jointNonnegCtx) (jointNonnegCtx (Sum.inr ())))
  concl := fJPNonneg
    (Term.var (Sum.inr ()) :
      Term (jpsig S R) (jointNonnegCtx) (jointNonnegCtx (Sum.inr ())))

variable {S} in
/-- `⊤ ⊢ ∃ r₁. post(s₁, r₁) ∧ ∃ r₂. post(s₂, r₂) ∧ … ∧ unit(r₁ + … + rₙ)`, with one
quantifier for each joint state in the order of a listing. -/
def jointPostUnit (lJ : Listing ((f : F) → S f)) : Sequent (jpsig S R) where
  V := Empty
  ctx := Empty.elim
  hyp := .top
  concl := jointUnitBody lJ.list none

variable {S} in
/-- The four sequents of the theory of a joint posterior on states. -/
def jointPostTheory (lJ : Listing ((f : F) → S f)) : Theory (jpsig S R) :=
  {jointPostSingle S R, jointPostTotal S R, jointPostNonneg S R, jointPostUnit R lJ}

end JointPostTheory

/-! ## Models of the joint posterior theory, on any carriers -/

section JointSemantics

variable {S : F → Type} {R : Type} (N : Structure (jpsig S R))

/-- The sum of two values in a structure. -/
def njAdd (a b : N.carrier .value) : N.carrier .value :=
  N.fn (.inl Generative.POp.add) fun (i : Two) =>
    match i with
    | Two.fst => a
    | Two.snd => b

/-- The zero of a structure. -/
def njZero : N.carrier .value :=
  N.fn (.inl Generative.POp.zero) fun (i : Empty) => i.elim

/-- The sum of a list of values folded from the left. -/
def njSum : List (N.carrier .value) → N.carrier .value
  | [] => njZero N
  | a :: l => l.foldl (njAdd N) a

/-- The sum of a list of values continued from an accumulated value, if there is one. -/
def njAcc : Option (N.carrier .value) → List (N.carrier .value) → N.carrier .value
  | none, rs => njSum N rs
  | some a, rs => rs.foldl (njAdd N) a

/-- The posterior relation of a structure, on a joint state given factor by factor. -/
def njPost (s : (f : F) → N.carrier (.state f)) (r : N.carrier .value) : Prop :=
  N.rel JPPred.post fun i => match i with
    | none => r
    | some f => s f

variable {V : Type} {σ : V → JPSort F}

theorem realize_fJPost (ρ : Val N σ) (sT : (f : F) → Term (jpsig S R) σ (.state f))
    (r : Term (jpsig S R) σ .value) :
    (fJPost sT r).Realize N ρ ↔ njPost N (fun f => (sT f).eval N ρ) (r.eval N ρ) := by
  refine Iff.of_eq (congrArg (N.rel JPPred.post) (funext fun i => ?_))
  cases i <;> rfl

theorem eval_jpAdd (ρ : Val N σ) (t u : Term (jpsig S R) σ .value) :
    (jpAdd t u).eval N ρ = njAdd N (t.eval N ρ) (u.eval N ρ) := by
  refine congrArg (N.fn (.inl Generative.POp.add)) (funext fun i => ?_)
  cases i <;> rfl

theorem eval_jpZero (ρ : Val N σ) :
    (jpZero : Term (jpsig S R) σ .value).eval N ρ = njZero N :=
  congrArg (N.fn (.inl Generative.POp.zero)) (funext fun i => i.elim)

theorem eval_jpWk (ρ : Val N σ) (a : N.carrier .value) (t : Term (jpsig S R) σ .value) :
    (jpWk .value t).eval N (snocVal N ρ a) = t.eval N ρ :=
  Term.eval_subst N _ _ t

theorem realize_jpost_const (ρ : Val N σ) (a : N.carrier .value) (s : (f : F) → S f) :
    (fJPost (fun f => jpConst (.state f) (s f)) jpNew).Realize N (snocVal N ρ a) ↔
      njPost N (fun f => N.const (.state f) (s f)) a := by
  rw [realize_fJPost]
  have hc : ∀ f, (jpConst (.state f) (s f) :
      Term (jpsig S R) (snoc σ JPSort.value) (.state f)).eval N (snocVal N ρ a) =
        N.const (.state f) (s f) := fun f => Term.eval_const N _ _
  simp only [hc]
  exact Iff.rfl

/-- The body of the joint unit sequent holds exactly when the remaining joint states can be
given posterior values whose sum, continued from the accumulated value, is a unit. -/
theorem realize_jointUnitBody (l : List ((f : F) → S f)) :
    ∀ {V : Type} {σ : V → JPSort F} (ρ : Val N σ) (acc : Option (Term (jpsig S R) σ .value)),
      (jointUnitBody l acc).Realize N ρ ↔
        ∃ rs : List (N.carrier .value),
          List.Forall₂ (fun s r => njPost N (fun f => N.const (.state f) (s f)) r) l rs ∧
            N.rel JPPred.unit fun (_ : Unit) => njAcc N (acc.map fun t => t.eval N ρ) rs := by
  induction l with
  | nil =>
    intro V σ ρ acc
    cases acc with
    | none =>
      constructor
      · intro h
        refine ⟨[], List.Forall₂.nil, ?_⟩
        have h' : N.rel JPPred.unit fun (_ : Unit) =>
            (jpZero : Term (jpsig S R) σ .value).eval N ρ := h
        rw [eval_jpZero] at h'
        exact h'
      · rintro ⟨rs, hrs, hu⟩
        cases hrs
        have h' : N.rel JPPred.unit fun (_ : Unit) =>
            (jpZero : Term (jpsig S R) σ .value).eval N ρ := by
          rw [eval_jpZero]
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
          | none => (jpNew : Term (jpsig S R) (snoc σ JPSort.value) .value)
          | some t => jpAdd (jpWk .value t) jpNew).eval N (snocVal N ρ a)) =
          njAcc N (acc.map fun t => t.eval N ρ) [a] := by
      intro a
      cases acc with
      | none => rfl
      | some t =>
        show (jpAdd (jpWk .value t) jpNew).eval N (snocVal N ρ a) = _
        rw [eval_jpAdd, eval_jpWk]
        rfl
    have fold : ∀ (a : N.carrier .value) (rs : List (N.carrier .value)),
        njAcc N (some (njAcc N (acc.map fun t => t.eval N ρ) [a])) rs =
          njAcc N (acc.map fun t => t.eval N ρ) (a :: rs) := by
      intro a rs
      cases acc <;> rfl
    constructor
    · rintro ⟨a, hpost, hrest⟩
      obtain ⟨rs, hrs, hu⟩ := (ih (snocVal N ρ a) _).1 hrest
      refine ⟨a :: rs, List.Forall₂.cons ?_ hrs, ?_⟩
      · exact (realize_jpost_const N ρ a s).1 hpost
      · have hu' : N.rel JPPred.unit fun (_ : Unit) =>
            njAcc N (some (njAcc N (acc.map fun t => t.eval N ρ) [a])) rs := by
          have := hu
          simp only [Option.map_some] at this
          rw [step a] at this
          exact this
        rw [fold a rs] at hu'
        exact hu'
    · rintro ⟨rs, hrs, hu⟩
      obtain ⟨a, rs', hpost, hrs', rfl⟩ := List.forall₂_cons_left_iff.1 hrs
      refine ⟨a, (realize_jpost_const N ρ a s).2 hpost, (ih (snocVal N ρ a) _).2 ⟨rs', hrs', ?_⟩⟩
      simp only [Option.map_some]
      rw [step a, fold a rs']
      exact hu

theorem satisfied_jointPostSingle :
    (jointPostSingle S R).Satisfied N ↔
      ∀ (s : (f : F) → N.carrier (.state f)) (r r' : N.carrier .value),
        njPost N s r → njPost N s r' → r = r' := by
  constructor
  · intro h s r r' h1 h2
    exact h (fun i => match i with
      | Sum.inl f => s f
      | Sum.inr Two.fst => r
      | Sum.inr Two.snd => r')
      ⟨(realize_fJPost N _ _ _).2 h1, (realize_fJPost N _ _ _).2 h2⟩
  · intro h ρ hyp
    exact h (fun f => ρ (Sum.inl f)) (ρ (Sum.inr Two.fst)) (ρ (Sum.inr Two.snd))
      ((realize_fJPost N ρ _ _).1 hyp.1) ((realize_fJPost N ρ _ _).1 hyp.2)

theorem satisfied_jointPostTotal :
    (jointPostTotal S R).Satisfied N ↔
      ∀ s : (f : F) → N.carrier (.state f), ∃ r, njPost N s r := by
  constructor
  · intro h s
    obtain ⟨r, hr⟩ := h s trivial
    exact ⟨r, (realize_fJPost N _ _ _).1 hr⟩
  · intro h ρ _
    obtain ⟨r, hr⟩ := h ρ
    exact ⟨r, (realize_fJPost N _ _ _).2 hr⟩

theorem satisfied_jointPostNonneg :
    (jointPostNonneg S R).Satisfied N ↔
      ∀ (s : (f : F) → N.carrier (.state f)) (r : N.carrier .value),
        njPost N s r → N.rel JPPred.nonneg fun (_ : Unit) => r := by
  constructor
  · intro h s r hr
    exact h (fun i => match i with
      | Sum.inl f => s f
      | Sum.inr () => r) ((realize_fJPost N _ _ _).2 hr)
  · intro h ρ hyp
    exact h (fun f => ρ (Sum.inl f)) (ρ (Sum.inr ())) ((realize_fJPost N ρ _ _).1 hyp)

theorem satisfied_jointPostUnit (lJ : Listing ((f : F) → S f)) :
    (jointPostUnit R lJ).Satisfied N ↔
      ∃ rs : List (N.carrier .value),
        List.Forall₂ (fun s r => njPost N (fun f => N.const (.state f) (s f)) r) lJ.list rs ∧
          N.rel JPPred.unit fun (_ : Unit) => njSum N rs := by
  constructor
  · intro h
    exact (realize_jointUnitBody N lJ.list (fun x : Empty => x.elim) none).1
      (h (fun x : Empty => x.elim) trivial)
  · intro h ρ _
    exact (realize_jointUnitBody N lJ.list ρ none).2 h

/-- The models of the four joint posterior sequents, on any carriers. -/
theorem model_jointPostTheory_iff (lJ : Listing ((f : F) → S f)) :
    Model N (jointPostTheory R lJ) ↔
      (∀ (s : (f : F) → N.carrier (.state f)) (r r' : N.carrier .value),
        njPost N s r → njPost N s r' → r = r') ∧
      (∀ s : (f : F) → N.carrier (.state f), ∃ r, njPost N s r) ∧
      (∀ (s : (f : F) → N.carrier (.state f)) (r : N.carrier .value),
        njPost N s r → N.rel JPPred.nonneg fun (_ : Unit) => r) ∧
      ∃ rs : List (N.carrier .value),
        List.Forall₂ (fun s r => njPost N (fun f => N.const (.state f) (s f)) r) lJ.list rs ∧
          N.rel JPPred.unit fun (_ : Unit) => njSum N rs := by
  unfold jointPostTheory
  rw [model_insert_iff, model_insert_iff, model_insert_iff, model_singleton_iff,
    satisfied_jointPostSingle, satisfied_jointPostTotal, satisfied_jointPostNonneg,
    satisfied_jointPostUnit]

end JointSemantics

/-! ## The proposition for the translated joint sequents -/

section JointProposition

variable {R : Type} [CommRing R] (nonneg : R → Prop) {S U : F → Type} {O : M → Type}
  [Fintype F] [DecidableEq F] [∀ f, Fintype (S f)] (lF : Listing F)
  (lJ : Listing ((f : F) → S f)) (θ : Payload S O U (semiringArith R nonneg)) (m : M) (o : O m)

/-- The joint posterior relation of the reduct is `r · e = A m (o, s) · D f₁ s₁ · … ·
D fₖ sₖ`. -/
theorem njPost_reduct (s : (f : F) → S f) (r : R) :
    njPost ((jointInvTr R lF lJ m o).reduct θ.toStructure) s r ↔
      r * ∑ t : (f : F) → S f, θ.A m o t * ∏ f, θ.D f (t f) =
        θ.A m o s * ∏ f, θ.D f (s f) :=
  (Iff.of_eq (congrArg (((jointInvTr R lF lJ m o).reduct θ.toStructure).rel JPPred.post)
    (funext fun i => by cases i <;> rfl))).trans (jointReduct_post_ring nonneg lF lJ θ m o s r)

omit [Fintype F] [DecidableEq F] [∀ f, Fintype (S f)] in
/-- In the reduct the folded sum of a list of values is its sum in the ring. -/
theorem njSum_reduct (rs : List R) :
    njSum ((jointInvTr R lF lJ m o).reduct θ.toStructure) rs = rs.sum := by
  cases rs with
  | nil => exact (List.sum_nil (α := R)).symm
  | cons a l =>
    exact (show l.foldl (fun x y : R => x + y) a = (a :: l).sum from
      (foldl_add_eq l a).trans (List.sum_cons (α := R)).symm)

/-- When the evidence is a unit and the joint posterior values are non-negative, a tensor
assignment satisfies the translations of the four joint posterior sequents. -/
theorem model_jointInvTr_postTheory_of_isUnit
    (h : IsUnit (∑ t : (f : F) → S f, θ.A m o t * ∏ f, θ.D f (t f)))
    (hn : ∀ s : (f : F) → S f, nonneg (θ.A m o s * (∏ f, θ.D f (s f)) * (↑h.unit⁻¹ : R))) :
    Model θ.toStructure ((jointInvTr R lF lJ m o).theory (jointPostTheory R lJ)) := by
  rw [Translation.satisfaction_theory, model_jointPostTheory_iff]
  have hv : ∀ s : (f : F) → S f, njPost ((jointInvTr R lF lJ m o).reduct θ.toStructure) s
      (θ.A m o s * (∏ f, θ.D f (s f)) * (↑h.unit⁻¹ : R)) := fun s =>
    (njPost_reduct nonneg lF lJ θ m o s _).2
      ((posterior_iff_of_isUnit (fun t => θ.A m o t * ∏ f, θ.D f (t f)) h s _).2 rfl)
  have hval : ∀ (s : (f : F) → S f) (r : R),
      njPost ((jointInvTr R lF lJ m o).reduct θ.toStructure) s r →
      r = θ.A m o s * (∏ f, θ.D f (s f)) * (↑h.unit⁻¹ : R) := fun s r hr =>
    (posterior_iff_of_isUnit (fun t => θ.A m o t * ∏ f, θ.D f (t f)) h s r).1
      ((njPost_reduct nonneg lF lJ θ m o s r).1 hr)
  have hsum : njSum ((jointInvTr R lF lJ m o).reduct θ.toStructure)
      (lJ.list.map fun s => θ.A m o s * (∏ f, θ.D f (s f)) * (↑h.unit⁻¹ : R)) = (1 : R) :=
    (njSum_reduct nonneg lF lJ θ m o _).trans
      ((lJ.sum_map (M := R) fun s => θ.A m o s * (∏ f, θ.D f (s f)) * (↑h.unit⁻¹ : R)).trans
        (sum_posterior_of_isUnit (fun t => θ.A m o t * ∏ f, θ.D f (t f)) h))
  refine ⟨fun s r r' h1 h2 => (hval s r h1).trans (hval s r' h2).symm, fun s => ⟨_, hv s⟩,
    fun s r hr => ?_, lJ.list.map (fun s => θ.A m o s * (∏ f, θ.D f (s f)) * (↑h.unit⁻¹ : R)),
    ?_, hsum⟩
  · have hr' : nonneg r := (hval s r hr) ▸ hn s
    exact hr'
  · exact forall₂_map_self _ _ _ fun s => hv s

/-- If a tensor assignment satisfies the translations of the joint posterior sequents and
there is a joint state, then that joint state has exactly one posterior value. -/
theorem existsUnique_of_model_jointInvTr_postTheory
    (hm : Model θ.toStructure ((jointInvTr R lF lJ m o).theory (jointPostTheory R lJ)))
    (s : (f : F) → S f) :
    ∃! r : R, r * ∑ t : (f : F) → S f, θ.A m o t * ∏ f, θ.D f (t f) =
      θ.A m o s * ∏ f, θ.D f (s f) := by
  rw [Translation.satisfaction_theory, model_jointPostTheory_iff] at hm
  obtain ⟨hsingle, htotal, -, -⟩ := hm
  obtain ⟨r, hr⟩ := htotal s
  exact ⟨r, (njPost_reduct nonneg lF lJ θ m o s r).1 hr, fun r' hr' =>
    hsingle s r' r ((njPost_reduct nonneg lF lJ θ m o s r').2 hr') hr⟩

omit [Fintype F] [DecidableEq F] [∀ f, Fintype (S f)] in
/-- If a tensor assignment satisfies the translations of the joint posterior sequents and
there is no joint state, then zero is one in the ring. -/
theorem zero_eq_one_of_model_jointInvTr_postTheory [IsEmpty ((f : F) → S f)]
    (hm : Model θ.toStructure ((jointInvTr R lF lJ m o).theory (jointPostTheory R lJ))) :
    (0 : R) = 1 := by
  rw [Translation.satisfaction_theory, model_jointPostTheory_iff] at hm
  obtain ⟨-, -, -, rs, hrs, hu⟩ := hm
  have hl : lJ.list = [] := List.eq_nil_iff_forall_not_mem.2 fun a _ => isEmptyElim a
  rw [hl] at hrs
  cases hrs
  exact hu

/-- `prop:inversion` for the translated joint sequents.  Over a finite commutative ring in
which every element is non-negative, taken as an arithmetic, a tensor assignment satisfies
the translations of the four joint posterior sequents under the joint inversion
translation of an outcome exactly when the evidence of that outcome is a unit. -/
theorem model_jointInvTr_postTheory_iff [Finite R] (hnn : ∀ r, nonneg r) :
    Model θ.toStructure ((jointInvTr R lF lJ m o).theory (jointPostTheory R lJ)) ↔
      IsUnit (∑ t : (f : F) → S f, θ.A m o t * ∏ f, θ.D f (t f)) := by
  constructor
  · intro hm
    rcases isEmpty_or_nonempty ((f : F) → S f) with hS | ⟨⟨s⟩⟩
    · have : Subsingleton R :=
        subsingleton_of_zero_eq_one
          (zero_eq_one_of_model_jointInvTr_postTheory nonneg lF lJ θ m o hm)
      exact isUnit_of_subsingleton _
    · exact isUnit_of_existsUnique_posterior (fun t => θ.A m o t * ∏ f, θ.D f (t f)) s
        (existsUnique_of_model_jointInvTr_postTheory nonneg lF lJ θ m o hm s)
  · intro h
    exact model_jointInvTr_postTheory_of_isUnit nonneg lF lJ θ m o h fun _ => hnn _

end JointProposition

/-! ## Ordered fields and the rationals, for the joint posterior -/

section JointOrderedField

variable {K : Type} [Field K] [LinearOrder K] [IsStrictOrderedRing K] {S U : F → Type}
  {O : M → Type} [Fintype F] [DecidableEq F] [∀ f, Fintype (S f)] (lF : Listing F)
  (lJ : Listing ((f : F) → S f)) (θ : Payload S O U (semiringArith K fun r => 0 ≤ r))
  (m : M) (o : O m)

/-- `prop:inversion` over an ordered field for the joint posterior, with `nonneg` the order
and no finiteness.  A tensor assignment whose joint masses for an outcome are non-negative
satisfies the translations of the four joint posterior sequents exactly when the evidence
of that outcome is not zero.  The rationals are the case the package computes. -/
theorem model_jointInvTr_postTheory_field_iff
    (hj : ∀ s : (f : F) → S f, 0 ≤ θ.A m o s * ∏ f, θ.D f (s f)) :
    Model θ.toStructure ((jointInvTr K lF lJ m o).theory (jointPostTheory K lJ)) ↔
      ∑ t : (f : F) → S f, θ.A m o t * ∏ f, θ.D f (t f) ≠ 0 := by
  constructor
  · intro hm
    rcases isEmpty_or_nonempty ((f : F) → S f) with hS | ⟨⟨s⟩⟩
    · exact absurd (zero_eq_one_of_model_jointInvTr_postTheory _ lF lJ θ m o hm) zero_ne_one
    · exact (existsUnique_posterior_iff_ne_zero (fun t => θ.A m o t * ∏ f, θ.D f (t f)) s).1
        (existsUnique_of_model_jointInvTr_postTheory _ lF lJ θ m o hm s)
  · intro h
    refine model_jointInvTr_postTheory_of_isUnit _ lF lJ θ m o (isUnit_iff_ne_zero.2 h)
      fun s => ?_
    have hinv : ((↑(isUnit_iff_ne_zero.2 h).unit⁻¹ : K)) =
        1 / ∑ t : (f : F) → S f, θ.A m o t * ∏ f, θ.D f (t f) :=
      eq_div_of_mul_eq h (IsUnit.val_inv_mul _)
    show (0 : K) ≤ _
    rw [hinv]
    exact mul_nonneg (hj s) (div_nonneg zero_le_one (Finset.sum_nonneg fun t _ => hj t))

end JointOrderedField

/-! ## PART C: the marginal posterior, for one factor -/

section MarginalSignature

variable (S : F → Type) (O : M → Type) (U : F → Type) (R : Type)

/-- The translation of sorts for the marginal at a factor: a state of that factor, and
values. -/
def margSort (f0 : F) : PSort → FSort F M
  | .state => .state f0
  | .value => .value

/-- A state of that factor or a value, as an element of the factorized carrier. -/
def margEmb (f0 : F) :
    (s : PSort) → pCarrier (S f0) R s → fCarrier S O U R (margSort (M := M) f0 s)
  | .state, a => a
  | .value, a => a

/-- The arguments of `post`, for the marginal: a state of the factor and a value. -/
def margPostArgs (f0 : F) (s0 : S f0) (r : R) :
    (i : Two) → fCarrier S O U R (margSort (M := M) f0 (pPredDom .post i))
  | Two.fst => s0
  | Two.snd => r

end MarginalSignature

section MarginalExtend

variable {S : F → Type} (f0 : F) [DecidableEq F]

/-- A joint state built from a state of the factor `f0` and a state of every other
factor. -/
def extendAt (a : S f0) (b : (f' : { f' : F // f' ≠ f0 }) → S f'.1) (f : F) : S f :=
  if h : f = f0 then h ▸ a else b ⟨f, h⟩

/-- `extendAt` and the pair of its own two parts are mutually inverse: a bijection between
the joint states and a state of `f0` paired with a state of every other factor. -/
def splitEquiv : ((f : F) → S f) ≃ S f0 × ((f' : { f' : F // f' ≠ f0 }) → S f'.1) where
  toFun t := (t f0, fun f' => t f'.1)
  invFun p := extendAt f0 p.1 p.2
  left_inv t := by
    funext f
    show extendAt f0 (t f0) (fun f' => t f'.1) f = t f
    unfold extendAt
    split_ifs with h
    · subst h; rfl
    · rfl
  right_inv p := by
    obtain ⟨a, b⟩ := p
    show (extendAt f0 a b f0, fun f' : { f' : F // f' ≠ f0 } => extendAt f0 a b f'.1) = (a, b)
    have ha : extendAt f0 a b f0 = a := by
      unfold extendAt
      split_ifs with h
      · rfl
      · exact absurd rfl h
    have hb : (fun f' : { f' : F // f' ≠ f0 } => extendAt f0 a b f'.1) = b := by
      funext f'
      unfold extendAt
      split_ifs with h
      · exact absurd h f'.2
      · rfl
    rw [ha, hb]

end MarginalExtend

section MarginalTerms

variable {S : F → Type} {R : Type} (f0 : F) [DecidableEq F] {V : Type} {σ : V → FSort F M}

/-- The same extension, for terms: a term of the factor `f0`'s state extended by a term of
every other factor's state. -/
def extendTerm (s0 : Term (sig S O U R) σ (.state f0))
    (sC : (f' : { f' : F // f' ≠ f0 }) → Term (sig S O U R) σ (.state f'.1)) (f : F) :
    Term (sig S O U R) σ (.state f) :=
  if h : f = f0 then h ▸ s0 else sC ⟨f, h⟩

/-- The term of the marginal mass at a state of `f0`: the sum, over a listing of the states
of the other factors, of the joint summand at the state they extend. -/
def margTerm (lF : Listing F) (lC : Listing ((f' : { f' : F // f' ≠ f0 }) → S f'.1)) (m : M)
    (o : Term (sig S O U R) σ (.outcome m)) (s0 : Term (sig S O U R) σ (.state f0)) :
    Term (sig S O U R) σ .value :=
  tSum (lC.list.map fun sC =>
    weightTermOf lF m o (extendTerm f0 s0 fun f' => tConst (.state f'.1) (sC f')))

end MarginalTerms

section MarginalTranslation

variable {S : F → Type} {O : M → Type} {U : F → Type} (R : Type) (f0 : F) [DecidableEq F]
  (lF : Listing F) (lC : Listing ((f' : { f' : F // f' ≠ f0 }) → S f'.1))
  (lJ : Listing ((f : F) → S f))

/-- The marginal inversion translation at a factor `f0`: the identity on the shared
symbols, and `post(s₀, r) ↦ r · e = m(s₀)`, where `e` is the evidence term of the outcome
and `m(s₀)` is the marginal mass term at `s₀`. -/
def margInvTr (m : M) (o : O m) : Translation (psig (S f0) R) (sig S O U R) where
  sort := margSort f0
  op f := match f with
    | .inl Generative.POp.add => tAdd (tVar _ Two.fst) (tVar _ Two.snd)
    | .inl Generative.POp.mul => tMul (tVar _ Two.fst) (tVar _ Two.snd)
    | .inl Generative.POp.zero => tZero
    | .inl Generative.POp.one => tOne
    | .inr ⟨s, a⟩ => tConst (margSort f0 s) (margEmb S O U R f0 s a)
  pred p := match p with
    | .nonneg => fNonneg (tVar _ ())
    | .unit => fUnit (tVar _ ())
    | .post =>
      .eq (tMul (tVar _ Two.snd) (evalTerm R lF lJ m (tConst (.outcome m) o)))
        (margTerm f0 lF lC m (tConst (.outcome m) o) (tVar _ Two.fst))

end MarginalTranslation

section MarginalReduct

variable {S : F → Type} {O : M → Type} {U : F → Type} {𝔸 : Arithmetic} (f0 : F)
  [DecidableEq F] (lF : Listing F) (lC : Listing ((f' : { f' : F // f' ≠ f0 }) → S f'.1))
  (lJ : Listing ((f : F) → S f)) (θ : Payload S O U 𝔸)

/-- The extension of a state term and a family of state terms evaluates entrywise to the
extension of their evaluations. -/
theorem eval_extendTerm {V : Type} {σ : V → FSort F M} (ρ : Val θ.toStructure σ)
    (s0 : Term (sig S O U 𝔸.R) σ (.state f0))
    (sT : (f' : { f' : F // f' ≠ f0 }) → Term (sig S O U 𝔸.R) σ (.state f'.1)) (f : F) :
    (extendTerm f0 s0 sT f).eval θ.toStructure ρ =
      extendAt f0 (s0.eval θ.toStructure ρ) (fun f' => (sT f').eval θ.toStructure ρ) f := by
  by_cases h : f = f0
  · have hLHS : extendTerm f0 s0 sT f = h ▸ s0 := dite_eq_left h
    have hRHS : extendAt f0 (s0.eval θ.toStructure ρ)
        (fun f' => (sT f').eval θ.toStructure ρ) f = h ▸ (s0.eval θ.toStructure ρ) :=
      dite_eq_left h
    rw [hLHS, hRHS]
    cases h
    rfl
  · have hLHS : extendTerm f0 s0 sT f = sT ⟨f, h⟩ := dite_eq_right h
    have hRHS : extendAt f0 (s0.eval θ.toStructure ρ)
        (fun f' => (sT f').eval θ.toStructure ρ) f = (sT ⟨f, h⟩).eval θ.toStructure ρ :=
      dite_eq_right h
    rw [hLHS, hRHS]

/-- The term of the marginal mass evaluates to the sum, over the listing of the states of
the other factors, of the weight at the joint state extending the evaluated state of `f0`
by them. -/
theorem eval_margTerm {V : Type} {σ : V → FSort F M} (ρ : Val θ.toStructure σ) (m : M)
    (o : Term (sig S O U 𝔸.R) σ (.outcome m)) (s0 : Term (sig S O U 𝔸.R) σ (.state f0)) :
    (margTerm f0 lF lC m o s0).eval θ.toStructure ρ =
      𝔸.sum (lC.list.map fun sC =>
        lF.list.foldl (fun r f => 𝔸.mul r (θ.D f (extendAt f0 (s0.eval θ.toStructure ρ) sC f)))
          (θ.A m (o.eval θ.toStructure ρ) (extendAt f0 (s0.eval θ.toStructure ρ) sC))) := by
  unfold margTerm
  exact (eval_tSum θ ρ _).trans (congrArg 𝔸.sum (List.map_map.trans (List.map_congr_left fun sC _ =>
    (eval_weightTermOf lF θ ρ m o _).trans (by
      have hext : ∀ f, (extendTerm f0 s0 (fun f' => tConst (.state f'.1) (sC f')) f).eval
          θ.toStructure ρ = extendAt f0 (s0.eval θ.toStructure ρ) sC f := fun f => by
        rw [eval_extendTerm]
        congr 1
      simp only [hext]
      rfl))))

/-- Over every arithmetic, the reduct of a tensor assignment along the marginal inversion
translation interprets `post` as the relation `r · e = m(s₀)`, with the evidence `e` the
joint evidence and `m(s₀)` the marginal mass at `s₀`, both computed in the arithmetic. -/
theorem margReduct_post (m : M) (o : O m)
    (x : (i : Two) → fCarrier S O U 𝔸.R (margSort (M := M) f0 (pPredDom .post i))) :
    ((margInvTr 𝔸.R f0 lF lC lJ m o).reduct θ.toStructure).rel PPred.post x ↔
      𝔸.mul (x Two.snd) (θ.predict lF lJ m o) =
        𝔸.sum (lC.list.map fun sC =>
          lF.list.foldl (fun r f => 𝔸.mul r (θ.D f (extendAt f0 (x Two.fst) sC f)))
            (θ.A m o (extendAt f0 (x Two.fst) sC))) := by
  have he := congrArg (𝔸.mul (x Two.snd)) (eval_evalTerm_const lF lJ θ x m o)
  have hm := eval_margTerm f0 lF lC θ x m (tConst (.outcome m) o) (tVar _ Two.fst)
  exact ⟨fun h => he.symm.trans (h.trans hm), fun h => he.trans (h.trans hm.symm)⟩

end MarginalReduct

section RingMarginal

variable {R : Type} [CommRing R] (nonneg : R → Prop) {S U : F → Type} {O : M → Type}
  [Fintype F] [DecidableEq F] [∀ f, Fintype (S f)] (f0 : F) (lF : Listing F)
  (lC : Listing ((f' : { f' : F // f' ≠ f0 }) → S f'.1)) (lJ : Listing ((f : F) → S f))
  (θ : Payload S O U (semiringArith R nonneg))

/-- The marginal mass of a state of the factor `f0` in the prediction of an outcome: the
sum, over every state of the other factors, of the joint weight at the extension. -/
def margMass (m : M) (o : O m) (s0 : S f0) : R :=
  ∑ sC : (f' : { f' : F // f' ≠ f0 }) → S f'.1,
    θ.A m o (extendAt f0 s0 sC) * ∏ f, θ.D f (extendAt f0 s0 sC f)

/-- Over a commutative ring, the relation that the reduct along the marginal inversion
translation interprets `post` as is `r · e = m(s₀)`, with `e` the joint evidence of the
outcome and `m(s₀)` the marginal mass at `s₀`. -/
theorem margReduct_post_ring (m : M) (o : O m) (s0 : S f0) (r : R) :
    ((margInvTr R f0 lF lC lJ m o).reduct θ.toStructure).rel PPred.post
        (margPostArgs S O U R f0 s0 r) ↔
      r * ∑ t : (f : F) → S f, θ.A m o t * ∏ f, θ.D f (t f) = margMass nonneg f0 θ m o s0 := by
  have hp : θ.predict lF lJ m o = ∑ t : (f : F) → S f, θ.A m o t * ∏ f, θ.D f (t f) :=
    (semiringArith_total lJ _).trans (Finset.sum_congr rfl fun t _ => weight_eq lF θ m o t)
  have hmass : (semiringArith R nonneg).total lC
      (fun sC => θ.weight lF m o (extendAt f0 s0 sC)) = margMass nonneg f0 θ m o s0 :=
    (semiringArith_total lC _).trans
      (Finset.sum_congr rfl fun sC _ => weight_eq lF θ m o (extendAt f0 s0 sC))
  rw [← hp, ← hmass]
  exact margReduct_post f0 lF lC lJ θ m o (margPostArgs S O U R f0 s0 r)

/-- Bridges the generic posterior relation to the ring-level marginal mass equation. -/
theorem margPost_reduct (m : M) (o : O m) (s0 : S f0) (r : R) :
    nPost ((margInvTr R f0 lF lC lJ m o).reduct θ.toStructure) s0 r ↔
      r * ∑ t : (f : F) → S f, θ.A m o t * ∏ f, θ.D f (t f) = margMass nonneg f0 θ m o s0 :=
  (Iff.of_eq (congrArg (((margInvTr R f0 lF lC lJ m o).reduct θ.toStructure).rel PPred.post)
    (funext fun i => by cases i <;> rfl))).trans (margReduct_post_ring nonneg f0 lF lC lJ θ m o s0 r)

/-- The joint evidence summed over the marginal masses of every state of `f0` is the same
joint evidence as the sum of the joint mass over every joint state. -/
theorem sum_margMass_eq_evidence (m : M) (o : O m) :
    ∑ s0 : S f0, margMass nonneg f0 θ m o s0 = ∑ t : (f : F) → S f, θ.A m o t * ∏ f, θ.D f (t f) := by
  have hprod : (∑ p : S f0 × ((f' : { f' : F // f' ≠ f0 }) → S f'.1),
      θ.A m o (extendAt f0 p.1 p.2) * ∏ f, θ.D f (extendAt f0 p.1 p.2 f)) =
      ∑ s0, ∑ sC, θ.A m o (extendAt f0 s0 sC) * ∏ f, θ.D f (extendAt f0 s0 sC f) :=
    Fintype.sum_prod_type _
  have hcomp := Equiv.sum_comp (splitEquiv f0)
    (fun p : S f0 × ((f' : { f' : F // f' ≠ f0 }) → S f'.1) =>
      θ.A m o (extendAt f0 p.1 p.2) * ∏ f, θ.D f (extendAt f0 p.1 p.2 f))
  have heq : ∀ t : (f : F) → S f,
      θ.A m o (extendAt f0 (splitEquiv f0 t).1 (splitEquiv f0 t).2) *
        ∏ f, θ.D f (extendAt f0 (splitEquiv f0 t).1 (splitEquiv f0 t).2 f) =
      θ.A m o t * ∏ f, θ.D f (t f) := fun t =>
    congrArg (fun x : (f : F) → S f => θ.A m o x * ∏ f, θ.D f (x f)) ((splitEquiv f0).left_inv t)
  show ∑ s0, ∑ sC, θ.A m o (extendAt f0 s0 sC) * ∏ f, θ.D f (extendAt f0 s0 sC f) = _
  rw [← hprod, ← hcomp]
  exact Finset.sum_congr rfl fun t _ => heq t

end RingMarginal

/-! ## The proposition for the translated marginal sequents -/

section MarginalProposition

variable {R : Type} [CommRing R] (nonneg : R → Prop) {S U : F → Type} {O : M → Type}
  [Fintype F] [DecidableEq F] [∀ f, Fintype (S f)] (f0 : F) (lF : Listing F)
  (lC : Listing ((f' : { f' : F // f' ≠ f0 }) → S f'.1)) (lJ : Listing ((f : F) → S f))
  (lS0 : Listing (S f0)) (θ : Payload S O U (semiringArith R nonneg)) (m : M) (o : O m)

omit [Fintype F] [∀ f, Fintype (S f)] in
/-- In the reduct of the marginal inversion translation the folded sum of a list of values
is its sum in the ring. -/
theorem margSum_reduct (rs : List R) :
    nSum ((margInvTr R f0 lF lC lJ m o).reduct θ.toStructure) rs = rs.sum := by
  cases rs with
  | nil => exact (List.sum_nil (α := R)).symm
  | cons a l =>
    exact (show l.foldl (fun x y : R => x + y) a = (a :: l).sum from
      (foldl_add_eq l a).trans (List.sum_cons (α := R)).symm)

/-- The marginal posterior relation of the reduct, with the joint evidence replaced by the
marginal total, which equals it by `sum_margMass_eq_evidence`. -/
theorem margPost_reduct' (s0 : S f0) (r : R) :
    nPost ((margInvTr R f0 lF lC lJ m o).reduct θ.toStructure) s0 r ↔
      r * ∑ s0' : S f0, margMass nonneg f0 θ m o s0' = margMass nonneg f0 θ m o s0 := by
  rw [margPost_reduct nonneg f0 lF lC lJ θ m o s0 r, sum_margMass_eq_evidence nonneg f0 θ m o]

/-- When the marginal total is a unit and the marginal masses are non-negative, a tensor
assignment satisfies the translations of the four marginal posterior sequents at `f0`. -/
theorem model_margInvTr_postTheory_of_isUnit
    (h : IsUnit (∑ s0 : S f0, margMass nonneg f0 θ m o s0))
    (hn : ∀ s0 : S f0, nonneg (margMass nonneg f0 θ m o s0 * (↑h.unit⁻¹ : R))) :
    Model θ.toStructure ((margInvTr R f0 lF lC lJ m o).theory (postTheory R lS0)) := by
  rw [Translation.satisfaction_theory, model_postTheory_iff]
  have hv : ∀ s0 : S f0, nPost ((margInvTr R f0 lF lC lJ m o).reduct θ.toStructure) s0
      (margMass nonneg f0 θ m o s0 * (↑h.unit⁻¹ : R)) := fun s0 =>
    (margPost_reduct' nonneg f0 lF lC lJ θ m o s0 _).2
      ((posterior_iff_of_isUnit (margMass nonneg f0 θ m o) h s0 _).2 rfl)
  have hval : ∀ (s0 : S f0) (r : R),
      nPost ((margInvTr R f0 lF lC lJ m o).reduct θ.toStructure) s0 r →
      r = margMass nonneg f0 θ m o s0 * (↑h.unit⁻¹ : R) := fun s0 r hr =>
    (posterior_iff_of_isUnit (margMass nonneg f0 θ m o) h s0 r).1
      ((margPost_reduct' nonneg f0 lF lC lJ θ m o s0 r).1 hr)
  have hsum : nSum ((margInvTr R f0 lF lC lJ m o).reduct θ.toStructure)
      (lS0.list.map fun s0 => margMass nonneg f0 θ m o s0 * (↑h.unit⁻¹ : R)) = (1 : R) :=
    (margSum_reduct nonneg f0 lF lC lJ θ m o _).trans
      ((lS0.sum_map (M := R) fun s0 => margMass nonneg f0 θ m o s0 * (↑h.unit⁻¹ : R)).trans
        (sum_posterior_of_isUnit (margMass nonneg f0 θ m o) h))
  refine ⟨fun s0 r r' h1 h2 => (hval s0 r h1).trans (hval s0 r' h2).symm, fun s0 => ⟨_, hv s0⟩,
    fun s0 r hr => ?_, lS0.list.map (fun s0 => margMass nonneg f0 θ m o s0 * (↑h.unit⁻¹ : R)),
    ?_, hsum⟩
  · have hr' : nonneg r := (hval s0 r hr) ▸ hn s0
    exact hr'
  · exact forall₂_map_self _ _ _ fun s0 => hv s0

/-- If a tensor assignment satisfies the translations of the marginal posterior sequents at
`f0` and there is a state of `f0`, then that state has exactly one marginal posterior
value. -/
theorem existsUnique_of_model_margInvTr_postTheory
    (hm : Model θ.toStructure ((margInvTr R f0 lF lC lJ m o).theory (postTheory R lS0)))
    (s0 : S f0) :
    ∃! r : R, r * ∑ t : (f : F) → S f, θ.A m o t * ∏ f, θ.D f (t f) =
      margMass nonneg f0 θ m o s0 := by
  rw [Translation.satisfaction_theory, model_postTheory_iff] at hm
  obtain ⟨hsingle, htotal, -, -⟩ := hm
  obtain ⟨r, hr⟩ := htotal s0
  exact ⟨r, (margPost_reduct nonneg f0 lF lC lJ θ m o s0 r).1 hr, fun r' hr' =>
    hsingle s0 r' r ((margPost_reduct nonneg f0 lF lC lJ θ m o s0 r').2 hr') hr⟩

omit [Fintype F] [∀ f, Fintype (S f)] in
/-- If a tensor assignment satisfies the translations of the marginal posterior sequents at
`f0` and there is no state of `f0`, then zero is one in the ring. -/
theorem zero_eq_one_of_model_margInvTr_postTheory [IsEmpty (S f0)]
    (hm : Model θ.toStructure ((margInvTr R f0 lF lC lJ m o).theory (postTheory R lS0))) :
    (0 : R) = 1 := by
  rw [Translation.satisfaction_theory, model_postTheory_iff] at hm
  obtain ⟨-, -, -, rs, hrs, hu⟩ := hm
  have hl : lS0.list = [] := List.eq_nil_iff_forall_not_mem.2 fun a _ => isEmptyElim a
  rw [hl] at hrs
  cases hrs
  exact hu

/-- `prop:inversion` for the translated marginal sequents at `f0`.  Over a finite
commutative ring in which every element is non-negative, taken as an arithmetic, a tensor
assignment satisfies the translations of the four marginal posterior sequents under the
marginal inversion translation of an outcome exactly when the marginal total at `f0` of
that outcome is a unit. -/
theorem model_margInvTr_postTheory_iff [Finite R] (hnn : ∀ r, nonneg r) :
    Model θ.toStructure ((margInvTr R f0 lF lC lJ m o).theory (postTheory R lS0)) ↔
      IsUnit (∑ s0 : S f0, margMass nonneg f0 θ m o s0) := by
  constructor
  · intro hm
    rcases isEmpty_or_nonempty (S f0) with hS0 | ⟨⟨s0⟩⟩
    · have : Subsingleton R :=
        subsingleton_of_zero_eq_one
          (zero_eq_one_of_model_margInvTr_postTheory nonneg f0 lF lC lJ lS0 θ m o hm)
      exact isUnit_of_subsingleton _
    · have heu := existsUnique_of_model_margInvTr_postTheory nonneg f0 lF lC lJ lS0 θ m o hm s0
      rw [← sum_margMass_eq_evidence nonneg f0 θ m o] at heu
      exact isUnit_of_existsUnique_posterior (margMass nonneg f0 θ m o) s0 heu
  · intro h
    exact model_margInvTr_postTheory_of_isUnit nonneg f0 lF lC lJ lS0 θ m o h fun _ => hnn _

/-- `prop:inversion` for the translated marginal sequents at `f0`, stated with the joint
evidence: a tensor assignment satisfies the translations of the four marginal posterior
sequents at `f0` exactly when the evidence of the outcome, summed over every joint state,
is a unit. -/
theorem model_margInvTr_postTheory_iff_evidence [Finite R] (hnn : ∀ r, nonneg r) :
    Model θ.toStructure ((margInvTr R f0 lF lC lJ m o).theory (postTheory R lS0)) ↔
      IsUnit (∑ t : (f : F) → S f, θ.A m o t * ∏ f, θ.D f (t f)) := by
  rw [← sum_margMass_eq_evidence nonneg f0 θ m o]
  exact model_margInvTr_postTheory_iff nonneg f0 lF lC lJ lS0 θ m o hnn

/-- Compatibility of the marginal and joint posteriors: at any state `s0` of `f0` where
both the marginal and the joint sequents are satisfied, the unique marginal posterior value
at `s0` equals the sum, over joint states agreeing with `s0` at `f0`, of the unique joint
posterior values. -/
theorem existsUnique_posterior_marginal_eq_sum_joint
    (hm : Model θ.toStructure ((margInvTr R f0 lF lC lJ m o).theory (postTheory R lS0)))
    (hj : Model θ.toStructure ((jointInvTr R lF lJ m o).theory (jointPostTheory R lJ)))
    (s0 : S f0) (r : R) (hr : r * ∑ t : (f : F) → S f, θ.A m o t * ∏ f, θ.D f (t f) =
      margMass nonneg f0 θ m o s0) :
    r = ∑ sC : (f' : { f' : F // f' ≠ f0 }) → S f'.1,
        (existsUnique_of_model_jointInvTr_postTheory nonneg lF lJ θ m o hj
          (extendAt f0 s0 sC)).choose := by
  have hunique := existsUnique_of_model_margInvTr_postTheory nonneg f0 lF lC lJ lS0 θ m o hm s0
  refine hunique.unique hr ?_
  have hchoose : ∀ sC : (f' : { f' : F // f' ≠ f0 }) → S f'.1,
      (existsUnique_of_model_jointInvTr_postTheory nonneg lF lJ θ m o hj
          (extendAt f0 s0 sC)).choose *
        ∑ t : (f : F) → S f, θ.A m o t * ∏ f, θ.D f (t f) =
      θ.A m o (extendAt f0 s0 sC) * ∏ f, θ.D f (extendAt f0 s0 sC f) := fun sC =>
    (existsUnique_of_model_jointInvTr_postTheory nonneg lF lJ θ m o hj
      (extendAt f0 s0 sC)).choose_spec.1
  calc (∑ sC : (f' : { f' : F // f' ≠ f0 }) → S f'.1,
        (existsUnique_of_model_jointInvTr_postTheory nonneg lF lJ θ m o hj
          (extendAt f0 s0 sC)).choose) *
      ∑ t : (f : F) → S f, θ.A m o t * ∏ f, θ.D f (t f)
      = ∑ sC : (f' : { f' : F // f' ≠ f0 }) → S f'.1,
          (existsUnique_of_model_jointInvTr_postTheory nonneg lF lJ θ m o hj
            (extendAt f0 s0 sC)).choose *
            ∑ t : (f : F) → S f, θ.A m o t * ∏ f, θ.D f (t f) := Finset.sum_mul _ _ _
    _ = ∑ sC : (f' : { f' : F // f' ≠ f0 }) → S f'.1,
          θ.A m o (extendAt f0 s0 sC) * ∏ f, θ.D f (extendAt f0 s0 sC f) :=
        Finset.sum_congr rfl fun sC _ => hchoose sC
    _ = margMass nonneg f0 θ m o s0 := rfl

end MarginalProposition

/-! ## Ordered fields and the rationals, for the marginal posterior -/

section MarginalOrderedField

variable {K : Type} [Field K] [LinearOrder K] [IsStrictOrderedRing K] {S U : F → Type}
  {O : M → Type} [Fintype F] [DecidableEq F] [∀ f, Fintype (S f)] (f0 : F) (lF : Listing F)
  (lC : Listing ((f' : { f' : F // f' ≠ f0 }) → S f'.1)) (lJ : Listing ((f : F) → S f))
  (lS0 : Listing (S f0)) (θ : Payload S O U (semiringArith K fun r => 0 ≤ r))
  (m : M) (o : O m)

/-- `prop:inversion` over an ordered field for the marginal posterior at `f0`, with `nonneg`
the order and no finiteness. A tensor assignment whose joint masses for an outcome are
non-negative satisfies the translations of the four marginal posterior sequents at `f0`
exactly when the joint evidence of that outcome is not zero. -/
theorem model_margInvTr_postTheory_field_iff
    (hj : ∀ s : (f : F) → S f, 0 ≤ θ.A m o s * ∏ f, θ.D f (s f)) :
    Model θ.toStructure ((margInvTr K f0 lF lC lJ m o).theory (postTheory K lS0)) ↔
      ∑ t : (f : F) → S f, θ.A m o t * ∏ f, θ.D f (t f) ≠ 0 := by
  constructor
  · intro hm
    rcases isEmpty_or_nonempty (S f0) with hS0 | ⟨⟨s0⟩⟩
    · exact absurd
        (zero_eq_one_of_model_margInvTr_postTheory _ f0 lF lC lJ lS0 θ m o hm) zero_ne_one
    · have heu := existsUnique_of_model_margInvTr_postTheory _ f0 lF lC lJ lS0 θ m o hm s0
      rw [← sum_margMass_eq_evidence _ f0 θ m o] at heu ⊢
      exact (existsUnique_posterior_iff_ne_zero (margMass _ f0 θ m o) s0).1 heu
  · intro h
    have h' : ∑ s0 : S f0, margMass (fun r : K => 0 ≤ r) f0 θ m o s0 ≠ 0 := by
      rw [sum_margMass_eq_evidence]
      exact h
    have hmn : ∀ s0 : S f0, 0 ≤ margMass (fun r : K => 0 ≤ r) f0 θ m o s0 := fun s0 =>
      Finset.sum_nonneg fun sC _ => hj (extendAt f0 s0 sC)
    refine model_margInvTr_postTheory_of_isUnit _ f0 lF lC lJ lS0 θ m o
      (isUnit_iff_ne_zero.2 h') fun s0 => ?_
    have hinv : ((↑(isUnit_iff_ne_zero.2 h').unit⁻¹ : K)) =
        1 / ∑ s0' : S f0, margMass (fun r : K => 0 ≤ r) f0 θ m o s0' :=
      eq_div_of_mul_eq h' (IsUnit.val_inv_mul _)
    show (0 : K) ≤ _
    rw [hinv]
    exact mul_nonneg (hmn s0) (div_nonneg zero_le_one (Finset.sum_nonneg fun s0' _ => hmn s0'))

end MarginalOrderedField

end CategoricalGnn.ManySorted.Factorized
