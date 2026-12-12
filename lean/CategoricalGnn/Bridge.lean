module

public import FepSketches.gnn_denotation
public import CategoricalGnn.Evaluation
public import Mathlib.Data.Rat.Cast.Order

/-!
# The stochastic theory and FEP_Formal's `DiscreteConforms`

The stochastic theory of `docs/manuscript/03_generative.md` asks, over an arithmetic, that the
likelihood `A`, each action slice of the transition `B`, the initial law `D` and the
habit `E` be non-negative with unit totals along their law axis, and leaves the
preference tensor `C` free.  FEP_Formal states the payload half of its conformance
predicate `FEP.GnnDenotation.DiscreteConforms` over the reals.

This file proves, for a payload with rational entries read into the reals:

* `isLaw_iff_vectorLaw`, `isKernel_iff_likelihoodPayload` and
  `forall_isKernel_iff_kernelPayload`: each law condition of the stochastic theory over
  `ℚ` holds exactly when the matching FEP_Formal payload condition holds of the cast.
* `stochastic_iff_payload`: a rational payload models the stochastic theory exactly when
  its cast meets the `A`, `B`, `D` and `E` payload fields of `DiscreteConforms`.
* `DiscreteConforms.stochastic`: every rational payload whose cast conforms models the
  stochastic theory.  The converse needs `C` to be a law, which the stochastic theory
  does not ask.
-/

@[expose] public section

namespace CategoricalGnn

open Finset FEP.GnnDenotation

section Cast

variable {S T P : Type*}

/-- The real payload denoted by rational tensors. -/
def castPayload {Outcome : Type*} (A : Outcome → S → ℚ) (B : S → S → P → ℚ)
    (C : Outcome → ℚ) (D : S → ℚ) (E : P → ℚ) : DiscretePayload S Outcome P where
  aLikelihood o s := A o s
  bTransition n p a := B n p a
  cPreferences o := C o
  dInitialState s := D s
  eHabit a := E a

/-- A rational law is a law over the reals after casting, and conversely. -/
theorem isLaw_iff_vectorLaw [Fintype S] (q : S → ℚ) :
    IsLaw q ↔ VectorLaw (fun s => (q s : ℝ)) := by
  constructor
  · rintro ⟨h0, h1⟩
    exact ⟨fun s => Rat.cast_nonneg.2 (h0 s), by rw [← Rat.cast_sum, h1, Rat.cast_one]⟩
  · rintro ⟨h0, h1⟩
    refine ⟨fun s => Rat.cast_nonneg.1 (h0 s), ?_⟩
    rw [← Rat.cast_sum] at h1
    exact_mod_cast h1

/-- A rational column-stochastic matrix is a FEP_Formal likelihood payload after casting. -/
theorem isKernel_iff_likelihoodPayload [Fintype T] (K : T → S → ℚ) :
    IsKernel K ↔ LikelihoodPayload (fun t s => (K t s : ℝ)) := by
  constructor
  · rintro ⟨h0, h1⟩
    exact ⟨fun t s => Rat.cast_nonneg.2 (h0 t s),
      fun s => by rw [← Rat.cast_sum, h1 s, Rat.cast_one]⟩
  · rintro ⟨h0, h1⟩
    refine ⟨fun t s => Rat.cast_nonneg.1 (h0 t s), fun s => ?_⟩
    have := h1 s
    rw [← Rat.cast_sum] at this
    exact_mod_cast this

/-- Every action slice of a rational transition is column-stochastic exactly when its cast
is a FEP_Formal kernel payload, ordered `(next, previous, action)`. -/
theorem forall_isKernel_iff_kernelPayload [Fintype S] (B : S → S → P → ℚ) :
    (∀ a, IsKernel (fun n p => B n p a)) ↔
      KernelPayload (fun n p a => (B n p a : ℝ)) := by
  constructor
  · intro h
    exact ⟨fun n p a => Rat.cast_nonneg.2 ((h a).nonneg n p),
      fun a p => by rw [← Rat.cast_sum, (h a).sum_eq_one p, Rat.cast_one]⟩
  · rintro ⟨h0, h1⟩ a
    refine ⟨fun n p => Rat.cast_nonneg.1 (h0 n p a), fun p => ?_⟩
    have := h1 a p
    rw [← Rat.cast_sum] at this
    exact_mod_cast this

/-- The law sequents of the stochastic theory over `ℚ`, for the tensors they constrain. -/
structure Stochastic {Outcome : Type*} [Fintype Outcome] [Fintype S] [Fintype P]
    (A : Outcome → S → ℚ) (B : S → S → P → ℚ) (D : S → ℚ) (E : P → ℚ) : Prop where
  likelihood : IsKernel A
  transition : ∀ a, IsKernel (fun n p => B n p a)
  initial : IsLaw D
  habit : IsLaw E

/-- A rational payload models the stochastic theory exactly when its cast meets the `A`,
`B`, `D` and `E` payload fields of FEP_Formal's `DiscreteConforms`. -/
theorem stochastic_iff_payload {Outcome : Type*} [Fintype Outcome] [Fintype S] [Fintype P]
    (A : Outcome → S → ℚ) (B : S → S → P → ℚ) (C : Outcome → ℚ) (D : S → ℚ) (E : P → ℚ) :
    Stochastic A B D E ↔
      (LikelihoodPayload (castPayload A B C D E).aLikelihood ∧
        KernelPayload (castPayload A B C D E).bTransition ∧
        VectorLaw (castPayload A B C D E).dInitialState ∧
        VectorLaw (castPayload A B C D E).eHabit) := by
  simp only [castPayload]
  rw [← isKernel_iff_likelihoodPayload, ← forall_isKernel_iff_kernelPayload,
    ← isLaw_iff_vectorLaw, ← isLaw_iff_vectorLaw]
  exact ⟨fun h => ⟨h.1, h.2, h.3, h.4⟩, fun ⟨h1, h2, h3, h4⟩ => ⟨h1, h2, h3, h4⟩⟩

/-- Every rational payload whose cast conforms to a GNN document in FEP_Formal's sense
models the stochastic theory. -/
theorem DiscreteConforms.stochastic {Outcome : Type*} [Fintype Outcome] [Fintype S]
    [Fintype P] {doc : FEP.GnnDocument.GnnDocument} {A : Outcome → S → ℚ}
    {B : S → S → P → ℚ} {C : Outcome → ℚ} {D : S → ℚ} {E : P → ℚ}
    (h : DiscreteConforms doc (castPayload A B C D E)) : Stochastic A B D E :=
  (stochastic_iff_payload A B C D E).2 ⟨h.aPayload, h.bPayload, h.dPayload, h.ePayload⟩

end Cast

end CategoricalGnn
