module

public import CategoricalGnn.InversionBridge
public import FepSketches.finite_information

/-!
# Minimizing variational free energy as satisfying the posterior relation

Issue 26, direction 3: is "free energy is minimized" a coherent presentation of
"the recognition law satisfies the posterior relation"?

FEP_Formal's `finiteKL` (file `finite_information.lean`) is non-negative and zero
exactly at equality (`finiteKL_nonneg`, `finiteKL_eq_zero_iff`), independently of the
`GenerativeModel` apparatus that its own `active_inference.lean` wraps posterior-form
variational free energy in. This file states the same KL-plus-surprisal quantity
directly at the law/kernel level that `InversionBridge.lean` already bridges, for a
rational recognition law `Q` against a rational prior `D` and rational column-stochastic
likelihood `A`.

* `recognitionFreeEnergy`: `finiteKL Q (FEP.FiniteKernel.posterior D A o) - log(predictive D A o)`,
  for `Q`, `D` cast to the reals.
* `surprisal_le_recognitionFreeEnergy`: the surprisal term lower-bounds it for every `Q`.
* `recognitionFreeEnergy_eq_surprisal_iff`: it attains that bound exactly when `Q`, cast to
  the reals, agrees everywhere with the posterior relation's unique value (`posterior_div`).

So, at a rational law and a rational column-stochastic likelihood with the evidence not
zero, minimizing this free energy over rational recognition laws is exactly satisfying
the posterior relation: direction 3 is a theorem, not only a conjecture, once free energy
is read as this KL-plus-surprisal quantity rather than reconstructed through a full
`GenerativeModel`. The reading matches `markov.py`'s own `variational_free_energy`, which
is `finite_kl(recognition, post) + outcome_surprisal`.
-/

@[expose] public section

namespace CategoricalGnn

open Finset CategoricalGnn.ManySorted.Generative

variable {S O : Type} [Fintype S] [Fintype O]

/-- Posterior-form variational free energy of a rational recognition law `Q`, cast to the
reals, against a rational law `D` and a rational column-stochastic likelihood `A`, at an
outcome `o` whose evidence is not zero. -/
noncomputable def recognitionFreeEnergy {D : S → ℚ} {A : O → S → ℚ} (hD : IsLaw D)
    (hA : IsKernel A) {o : O} (h : ∑ s, A o s * D s ≠ 0) {Q : S → ℚ} (hQ : IsLaw Q) : ℝ :=
  FEP.FiniteInformation.finiteKL hQ.toFiniteLaw
      (FEP.FiniteKernel.posterior hD.toFiniteLaw hA.toFiniteKernel o (evidence_pos hD hA h)) +
    -Real.log (FEP.FiniteKernel.predictive hD.toFiniteLaw hA.toFiniteKernel o)

/-- The surprisal term is a lower bound on `recognitionFreeEnergy`, for every recognition
law. -/
theorem surprisal_le_recognitionFreeEnergy {D : S → ℚ} {A : O → S → ℚ} (hD : IsLaw D)
    (hA : IsKernel A) {o : O} (h : ∑ s, A o s * D s ≠ 0) {Q : S → ℚ} (hQ : IsLaw Q) :
    -Real.log (FEP.FiniteKernel.predictive hD.toFiniteLaw hA.toFiniteKernel o) ≤
      recognitionFreeEnergy hD hA h hQ := by
  unfold recognitionFreeEnergy
  linarith [FEP.FiniteInformation.finiteKL_nonneg hQ.toFiniteLaw
    (FEP.FiniteKernel.posterior hD.toFiniteLaw hA.toFiniteKernel o (evidence_pos hD hA h))]

/-- Attaining that bound exactly means `Q`, cast to the reals, agrees everywhere with the
posterior relation's unique value: minimizing this free energy over rational recognition
laws is satisfying the posterior relation (`posterior_div`). -/
theorem recognitionFreeEnergy_eq_surprisal_iff {D : S → ℚ} {A : O → S → ℚ} (hD : IsLaw D)
    (hA : IsKernel A) {o : O} (h : ∑ s, A o s * D s ≠ 0) {Q : S → ℚ} (hQ : IsLaw Q) :
    recognitionFreeEnergy hD hA h hQ =
        -Real.log (FEP.FiniteKernel.predictive hD.toFiniteLaw hA.toFiniteKernel o) ↔
      ∀ s, (Q s : ℝ) = ((A o s * D s / ∑ t, A o t * D t : ℚ) : ℝ) := by
  unfold recognitionFreeEnergy
  rw [add_eq_right, FEP.FiniteInformation.finiteKL_eq_zero_iff]
  constructor
  · intro heq s
    have hs : (Q s : ℝ) =
        (FEP.FiniteKernel.posterior hD.toFiniteLaw hA.toFiniteKernel o
          (evidence_pos hD hA h)).mass s :=
      congrFun (congrArg FEP.FiniteLaw.mass heq) s
    exact hs.trans (posterior_div_cast_eq_finiteKernel_posterior hD hA h s).symm
  · intro hall
    apply FEP.FiniteLaw.ext_mass
    funext s
    exact (hall s).trans (posterior_div_cast_eq_finiteKernel_posterior hD hA h s)

end CategoricalGnn
