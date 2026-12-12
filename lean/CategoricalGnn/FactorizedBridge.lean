module

public import CategoricalGnn.Factorized
public import FepSketches.gnn_denotation_factorized

/-!
# A factorized model and FEP_Formal's factorized payload

FEP_Formal's module `FEP.GnnFactorized` (file `gnn_denotation_factorized.lean`) has a
payload for a family of state factors and a family of modalities, `FactorizedPayload`, and
its joint payload `FactorizedPayload.joint` on the product of the state factors, the product
of the modalities and the product of the controls, with every entry the product of the
entries of the components.  It proves that each payload condition of FEP_Formal's
`DiscreteConforms` holds of the joint payload when it holds of every component.

This file relates a rational factorized tensor assignment of this project to that module.

* `Payload.toFactorized`: the assignment as a `FactorizedPayload`, each entry cast to the
  reals.
* `toFactorized_joint`: its joint payload is the cast of the products of the rational
  entries, so a product formed over the rationals and then cast is the same payload.
* `toFactorized_likelihood`, `toFactorized_transition`, `toFactorized_initialState`,
  `toFactorized_habit`: an assignment that satisfies the law sequents has components that
  meet FEP_Formal's payload conditions, the habit of a factor when the model has one.
* `toFactorized_lawful_iff`: the components meet FEP_Formal's `FactorizedPayload.Lawful`
  exactly when the assignment satisfies the law sequents with a habit for every factor and
  every preference vector is a law.
* `joint_payload_of_isStochastic`: with a habit for every factor, the joint payload meets
  the likelihood, transition, initial-state and habit payload fields of `DiscreteConforms`.
* `joint_payload_of_isStochastic_abd`: for any habit predicate the first three hold.
* `model_stochTheory_joint_payload`: the same from a model of the stochastic theory.

The last three are FEP_Formal's own theorems applied to the components.  Only this
direction holds: a joint payload can be stochastic when the factors are not, since the
totals of two priors can be `2` and `1/2`.  The stochastic theory does not constrain the
preference tensor, and `FactorizedPayload.Lawful` asks that it be a law, so
`FactorizedPayload.Lawful.joint` is not used here.
-/

@[expose] public section

namespace CategoricalGnn.ManySorted.Factorized

open CategoricalGnn.ManySorted
open CategoricalGnn.ManySorted.Generative (Arithmetic Listing ratArith ratArith_total)
open Finset FEP.GnnDenotation
open FEP.GnnFactorized (FactorizedPayload)

variable {F M : Type} [Fintype F] [DecidableEq F] [Fintype M] [DecidableEq M]
  {S : F → Type} {O : M → Type} {U : F → Type}

/-- A rational factorized tensor assignment as a FEP_Formal factorized payload: each entry
cast to the reals. -/
def Payload.toFactorized (θ : Payload S O U ratArith) : FactorizedPayload S O U where
  aLikelihood m o s := (Rat.cast (θ.A m o s) : ℝ)
  bTransition f n p u := (Rat.cast (θ.B f n p u) : ℝ)
  cPreferences m o := (Rat.cast (θ.C m o) : ℝ)
  dInitialState f s := (Rat.cast (θ.D f s) : ℝ)
  eHabit f u := (Rat.cast (θ.E f u) : ℝ)

variable [∀ f, Fintype (S f)] [∀ m, Fintype (O m)] [∀ f, Fintype (U f)]
  (lS : (f : F) → Listing (S f)) (lO : (m : M) → Listing (O m))
  (lU : (f : F) → Listing (U f)) (θ : Payload S O U ratArith)

omit [DecidableEq F] [DecidableEq M] [(f : F) → Fintype (S f)] [(m : M) → Fintype (O m)] [(f : F) → Fintype (U f)] in
/-- The joint payload of the cast assignment is the cast of the products of the rational
entries. -/
theorem toFactorized_joint :
    θ.toFactorized.joint =
      castPayload (fun o s => (∏ m, θ.A m (o m) s : ℚ))
        (fun n p a => (∏ f, θ.B f (n f) (p f) (a f) : ℚ))
        (fun o => (∏ m, θ.C m (o m) : ℚ)) (fun s => (∏ f, θ.D f (s f) : ℚ))
        (fun a => (∏ f, θ.E f (a f) : ℚ)) := by
  unfold FactorizedPayload.joint Payload.toFactorized castPayload
  congr 1 <;> (repeat (apply funext; intro)) <;> exact (Rat.cast_prod _ _).symm

omit [Fintype F] [DecidableEq F] [Fintype M] [DecidableEq M] [(f : F) → Fintype (S f)] [(f : F) → Fintype (U f)] in
/-- Each likelihood of a stochastic assignment is a FEP_Formal likelihood payload. -/
theorem toFactorized_likelihood {hab : F → Prop} (h : θ.IsStochastic lS lO lU hab) (m : M) :
    LikelihoodPayload (θ.toFactorized.aLikelihood m) :=
  (isKernel_iff_likelihoodPayload (θ.A m)).1
    ⟨h.nonnegA m, fun s => (ratArith_total _ _).symm.trans (h.unitA m s)⟩

omit [Fintype F] [DecidableEq F] [Fintype M] [DecidableEq M] [(m : M) → Fintype (O m)] [(f : F) → Fintype (U f)] in
/-- Each transition tensor of a stochastic assignment is a FEP_Formal kernel payload. -/
theorem toFactorized_transition {hab : F → Prop} (h : θ.IsStochastic lS lO lU hab) (f : F) :
    KernelPayload (θ.toFactorized.bTransition f) :=
  (forall_isKernel_iff_kernelPayload (θ.B f)).1 fun u =>
    ⟨fun n p => h.nonnegB f n p u, fun p => (ratArith_total _ _).symm.trans (h.unitB f p u)⟩

omit [Fintype F] [DecidableEq F] [Fintype M] [DecidableEq M] [(m : M) → Fintype (O m)] [(f : F) → Fintype (U f)] in
/-- Each prior of a stochastic assignment is a FEP_Formal vector law. -/
theorem toFactorized_initialState {hab : F → Prop} (h : θ.IsStochastic lS lO lU hab) (f : F) :
    VectorLaw (θ.toFactorized.dInitialState f) :=
  (isLaw_iff_vectorLaw (θ.D f)).1 ⟨h.nonnegD f, (ratArith_total _ _).symm.trans (h.unitD f)⟩

omit [Fintype F] [DecidableEq F] [Fintype M] [DecidableEq M] [(f : F) → Fintype (S f)] [(m : M) → Fintype (O m)] in
/-- Each habit that a stochastic assignment has is a FEP_Formal vector law. -/
theorem toFactorized_habit {hab : F → Prop} (h : θ.IsStochastic lS lO lU hab) (f : F)
    (hf : hab f) : VectorLaw (θ.toFactorized.eHabit f) :=
  (isLaw_iff_vectorLaw (θ.E f)).1
    ⟨h.nonnegE f hf, (ratArith_total _ _).symm.trans (h.unitE f hf)⟩

/-- For nonnegative entries, a product over a finite family is a vector law exactly
when the product of the factors' totals is `1`; the factors themselves need not be
laws, since the totals of two priors can be `2` and `1 / 2`.  Delegates directly to
upstream `FEP.GnnFactorized.vectorLaw_pi_iff` (merged in FEP_Formal PR #298). -/
theorem vectorLaw_pi_iff {I : Type*} [Fintype I] [DecidableEq I] {X : I → Type*}
    [∀ i, Fintype (X i)] (v : (i : I) → X i → ℝ) (hnonneg : ∀ i x, 0 ≤ v i x) :
    VectorLaw (fun x : (i : I) → X i => ∏ i, v i (x i)) ↔ ∏ i, ∑ y, v i y = 1 :=
  FEP.GnnFactorized.vectorLaw_pi_iff v hnonneg

/-- A product of rational vectors over a finite family (a prior or a preference
vector, read over the same index on every factor) is a law exactly when the product
of the factors' totals is `1`; the factors themselves need not be laws. -/
theorem isLaw_pi_iff {I : Type*} [Fintype I] [DecidableEq I] {X : I → Type*}
    [∀ i, Fintype (X i)] (w : (i : I) → X i → ℚ) (hnonneg : ∀ i x, 0 ≤ w i x) :
    IsLaw (fun x : (i : I) → X i => ∏ i, w i (x i)) ↔ ∏ i, ∑ y, w i y = 1 := by
  have hv : ∀ i x, 0 ≤ ((w i x : ℚ) : ℝ) := fun i x => by exact_mod_cast hnonneg i x
  rw [isLaw_iff_vectorLaw]
  have hfun : (fun x : (i : I) → X i => ((∏ i, w i (x i) : ℚ) : ℝ)) =
      fun x : (i : I) → X i => ∏ i, ((w i (x i) : ℚ) : ℝ) := by
    funext x; push_cast; ring
  rw [hfun, vectorLaw_pi_iff _ hv]
  constructor
  · intro h; exact_mod_cast h
  · intro h; exact_mod_cast h

omit [Fintype F] [DecidableEq F] [Fintype M] [DecidableEq M] in
/-- The cast assignment is lawful in FEP_Formal's sense exactly when the assignment
satisfies the law sequents with a habit for every factor and every preference vector is a
law. -/
theorem toFactorized_lawful_iff :
    θ.toFactorized.Lawful ↔
      θ.IsStochastic lS lO lU (fun _ => True) ∧ ∀ m, IsLaw (R := ℚ) (θ.C m) := by
  constructor
  · intro h
    refine ⟨?_, fun m => (isLaw_iff_vectorLaw _).2 (h.cPayload m)⟩
    have hA := fun m => (isKernel_iff_likelihoodPayload (θ.A m)).2 (h.aPayload m)
    have hB := fun f => (forall_isKernel_iff_kernelPayload (θ.B f)).2 (h.bPayload f)
    have hD := fun f => (isLaw_iff_vectorLaw (θ.D f)).2 (h.dPayload f)
    have hE := fun f => (isLaw_iff_vectorLaw (θ.E f)).2 (h.ePayload f)
    exact
      { nonnegA := fun m => (hA m).nonneg
        unitA := fun m s => (ratArith_total _ _).trans ((hA m).sum_eq_one s)
        nonnegB := fun f n p u => (hB f u).nonneg n p
        unitB := fun f p u => (ratArith_total _ _).trans ((hB f u).sum_eq_one p)
        nonnegD := fun f => (hD f).nonneg
        unitD := fun f => (ratArith_total _ _).trans (hD f).sum_eq_one
        nonnegE := fun f _ => (hE f).nonneg
        unitE := fun f _ => (ratArith_total _ _).trans (hE f).sum_eq_one }
  · rintro ⟨h, hC⟩
    exact ⟨toFactorized_likelihood lS lO lU θ h, toFactorized_transition lS lO lU θ h,
      fun m => (isLaw_iff_vectorLaw _).1 (hC m), toFactorized_initialState lS lO lU θ h,
      fun f => toFactorized_habit lS lO lU θ h f trivial⟩

/-- The joint payload of a stochastic factorized assignment, with a habit for every factor,
meets the `A`, `B`, `D` and `E` payload fields of FEP_Formal's `DiscreteConforms`. -/
theorem joint_payload_of_isStochastic (h : θ.IsStochastic lS lO lU fun _ => True) :
    LikelihoodPayload θ.toFactorized.joint.aLikelihood ∧
      KernelPayload θ.toFactorized.joint.bTransition ∧
      VectorLaw θ.toFactorized.joint.dInitialState ∧
      VectorLaw θ.toFactorized.joint.eHabit :=
  ⟨FEP.GnnFactorized.joint_likelihoodPayload _ (toFactorized_likelihood lS lO lU θ h),
    FEP.GnnFactorized.joint_kernelPayload _ (toFactorized_transition lS lO lU θ h),
    FEP.GnnFactorized.joint_initialState _ (toFactorized_initialState lS lO lU θ h),
    FEP.GnnFactorized.joint_habit _ fun f => toFactorized_habit lS lO lU θ h f trivial⟩

omit [(f : F) → Fintype (U f)] in
/-- For any habit predicate, the joint payload of a stochastic factorized assignment meets
the `A`, `B` and `D` payload fields of `DiscreteConforms`. -/
theorem joint_payload_of_isStochastic_abd {hab : F → Prop}
    (h : θ.IsStochastic lS lO lU hab) :
    LikelihoodPayload θ.toFactorized.joint.aLikelihood ∧
      KernelPayload θ.toFactorized.joint.bTransition ∧
      VectorLaw θ.toFactorized.joint.dInitialState :=
  ⟨FEP.GnnFactorized.joint_likelihoodPayload _ (toFactorized_likelihood lS lO lU θ h),
    FEP.GnnFactorized.joint_kernelPayload _ (toFactorized_transition lS lO lU θ h),
    FEP.GnnFactorized.joint_initialState _ (toFactorized_initialState lS lO lU θ h)⟩

/-- A rational model of the factorized stochastic theory in which every factor has a habit
has a joint payload that meets the `A`, `B`, `D` and `E` payload fields of
`DiscreteConforms`. -/
theorem model_stochTheory_joint_payload
    (h : Model θ.toStructure (stochTheory S O U ℚ lS lO lU fun _ => True)) :
    LikelihoodPayload θ.toFactorized.joint.aLikelihood ∧
      KernelPayload θ.toFactorized.joint.bTransition ∧
      VectorLaw θ.toFactorized.joint.dInitialState ∧
      VectorLaw θ.toFactorized.joint.eHabit :=
  joint_payload_of_isStochastic lS lO lU θ ((model_stochTheory_iff θ lS lO lU _).1 h)

end CategoricalGnn.ManySorted.Factorized
