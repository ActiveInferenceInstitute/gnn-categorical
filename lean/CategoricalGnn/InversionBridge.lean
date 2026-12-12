module

public import CategoricalGnn.Inversion
public import FepSketches.finite_probability
public import Mathlib.Data.Rat.Cast.Order

/-!
# The posterior relation and FEP_Formal's Bayes posterior

FEP_Formal's module `FEP.FiniteKernel` (file `finite_probability.lean`) bundles a prior
`FiniteLaw` and a column-stochastic `FiniteKernel` on real-valued carriers, and defines
`posterior` by division, gated on a hypothesis that the predictive mass at the observed
outcome is positive (`posterior_mul_predictive` is its Bayes-reconstruction theorem).

`Inversion.lean`'s `post` is a relation over any arithmetic, stated without division;
`posterior_div`, `inversion_field_iff` and `posterior_nonneg` give, over a field with the
evidence not zero, that the relation is single-valued and total with the joint mass
divided by the evidence as its unique non-negative value.

This file relates the two where their scopes overlap: a rational law `D` and a rational
column-stochastic likelihood `A`.

* `IsLaw.toFiniteLaw`, `IsKernel.toFiniteKernel`: a rational law and a rational
  column-stochastic likelihood, cast to the reals, as FEP_Formal's `FiniteLaw` and
  `FiniteKernel` (from states to outcomes).
* `predictive_toFiniteKernel_eq`: the cast evidence is FEP_Formal's predictive mass.
* `evidence_pos`: the evidence not being zero, with both tensors non-negative, makes the
  predictive mass positive, supplying FEP_Formal's hypothesis for `posterior`.
* `posterior_div_cast_eq_finiteKernel_posterior`: the unique posterior value of the
  relation (`posterior_div`), cast to the reals, is FEP_Formal's posterior mass at the
  same state. `inversion_field_iff` and `posterior_nonneg` are what make that unique
  rational value, rather than an unrelated real number, the right thing to compare.

The relation remains more general than FEP_Formal's posterior in its arithmetic (any
field, not only the reals) and weaker in what it states (a relation that is single-valued
and total at non-zero evidence, not a bundled normalized law); the two agree exactly on
the rational, single-factor overlap this file states.
-/

@[expose] public section

namespace CategoricalGnn

open Finset CategoricalGnn.ManySorted.Generative

variable {S O : Type} [Fintype S] [Fintype O]

/-- A rational law, cast to the reals, as a FEP_Formal `FiniteLaw`. -/
def IsLaw.toFiniteLaw {D : S → ℚ} (hD : IsLaw D) : FEP.FiniteLaw S where
  mass s := (D s : ℝ)
  nonneg s := Rat.cast_nonneg.2 (hD.nonneg s)
  sum_one := by rw [← Rat.cast_sum, hD.sum_eq_one, Rat.cast_one]

/-- A rational column-stochastic likelihood `A : O → S → ℚ`, cast to the reals, as a
FEP_Formal `FiniteKernel` from states to outcomes. -/
def IsKernel.toFiniteKernel {A : O → S → ℚ} (hA : IsKernel A) : FEP.FiniteKernel S O where
  mass s o := (A o s : ℝ)
  nonneg s o := Rat.cast_nonneg.2 (hA.nonneg o s)
  sum_one s := by rw [← Rat.cast_sum, hA.sum_eq_one s, Rat.cast_one]

/-- The cast evidence `∑ s, A o s * D s` is FEP_Formal's predictive mass at `o`. -/
theorem predictive_toFiniteKernel_eq {D : S → ℚ} {A : O → S → ℚ}
    (hD : IsLaw D) (hA : IsKernel A) (o : O) :
    FEP.FiniteKernel.predictive hD.toFiniteLaw hA.toFiniteKernel o =
      ((∑ s, A o s * D s : ℚ) : ℝ) := by
  rw [FEP.FiniteKernel.predictive_mass, Rat.cast_sum]
  exact Finset.sum_congr rfl fun s _ => by
    show (D s : ℝ) * (A o s : ℝ) = ((A o s * D s : ℚ) : ℝ)
    rw [Rat.cast_mul, mul_comm]

/-- The evidence not being zero makes FEP_Formal's predictive mass positive, with both
tensors non-negative. -/
theorem evidence_pos {D : S → ℚ} {A : O → S → ℚ} (hD : IsLaw D) (hA : IsKernel A) {o : O}
    (h : ∑ s, A o s * D s ≠ 0) :
    0 < FEP.FiniteKernel.predictive hD.toFiniteLaw hA.toFiniteKernel o := by
  rw [predictive_toFiniteKernel_eq hD hA o]
  have hnonneg : (0 : ℚ) ≤ ∑ s, A o s * D s :=
    Finset.sum_nonneg fun s _ => mul_nonneg (hA.nonneg o s) (hD.nonneg s)
  exact_mod_cast lt_of_le_of_ne hnonneg (Ne.symm h)

/-- The unique posterior value of the relation (`posterior_div`), cast to the reals, is
FEP_Formal's posterior mass at the same state. -/
theorem posterior_div_cast_eq_finiteKernel_posterior {D : S → ℚ} {A : O → S → ℚ}
    (hD : IsLaw D) (hA : IsKernel A) {o : O} (h : ∑ s, A o s * D s ≠ 0) (s : S) :
    ((A o s * D s / ∑ t, A o t * D t : ℚ) : ℝ) =
      (FEP.FiniteKernel.posterior hD.toFiniteLaw hA.toFiniteKernel o
        (evidence_pos hD hA h)).mass s := by
  have hmass : (FEP.FiniteKernel.posterior hD.toFiniteLaw hA.toFiniteKernel o
      (evidence_pos hD hA h)).mass s =
      (D s : ℝ) * (A o s : ℝ) / FEP.FiniteKernel.predictive hD.toFiniteLaw hA.toFiniteKernel o :=
    rfl
  rw [hmass, predictive_toFiniteKernel_eq hD hA o, Rat.cast_div, Rat.cast_mul]
  ring

end CategoricalGnn
