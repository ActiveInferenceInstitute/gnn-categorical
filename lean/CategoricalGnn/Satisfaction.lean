module

public import Mathlib.ModelTheory.Semantics
public import CategoricalGnn.HardCodingLanguage

/-!
# Satisfaction, categoricity and fibers over a single-sorted language

Lean statements for the lemma and corollaries of `docs/manuscript/02_background.md` and
`docs/manuscript/03_generative.md` in the single-sorted case that Mathlib's
`FirstOrder.Language` covers.

* `satisfaction` and `satisfaction_theory` are `lem:satisfaction` for a language map
  `φ : L →ᴸ L'`: a sentence holds in the reduct `φ* M` exactly when its translation holds
  in `M`.  Mathlib's language maps send symbols to symbols; the manuscript's translations
  into defined terms are not covered.
* `hardCoding_categorical` is `cor:categorical`: two hard codings of the same `M` are
  related by exactly one isomorphism that fixes the constants.
* `model_iff_of_hardCoding` and `exists_hardCoding_model_iff` are `cor:unique`: a hard
  coding is a model of a theory `T` exactly when `M` is, so (with categoricity) the
  hard-coded theory has a model, unique up to unique isomorphism, exactly when `M`
  satisfies the laws.
* `fiber_model_iff` is `cor:fiber`: an `L'`-structure lies over a model of `S` and models
  `T'` exactly when it models `T' ∪ φ(S)`.
-/

@[expose] public section

namespace CategoricalGnn

open FirstOrder FirstOrder.Language

universe u v u' v' w w' w''

section Satisfaction

variable {L : Language.{u, v}} {L' : Language.{u', v'}} (φ : L →ᴸ L') (M : Type w)
  [L'.Structure M]

/-- `lem:satisfaction`: `φ* M ⊨ ψ ↔ M ⊨ φ(ψ)` for every `L`-sentence `ψ`. -/
theorem satisfaction (ψ : L.Sentence) :
    (letI := φ.reduct M; M ⊨ ψ) ↔ M ⊨ φ.onSentence ψ := by
  let _ := φ.reduct M
  exact (LHom.realize_onSentence M φ ψ).symm

/-- `lem:satisfaction` for theories: `φ* M ⊨ S ↔ M ⊨ φ(S)`. -/
theorem satisfaction_theory (S : L.Theory) :
    (letI := φ.reduct M; M ⊨ S) ↔ M ⊨ φ.onTheory S := by
  let _ := φ.reduct M
  exact (LHom.onTheory_model φ S).symm

/-- `cor:fiber`: `M` models `T'` and its reduct models `S` exactly when `M` models
`T' ∪ φ(S)`. -/
theorem fiber_model_iff (T' : L'.Theory) (S : L.Theory) :
    (M ⊨ T' ∧ (letI := φ.reduct M; M ⊨ S)) ↔ M ⊨ T' ∪ φ.onTheory S := by
  rw [Theory.model_union_iff, satisfaction_theory]

end Satisfaction

section HardCoding

variable {L : Language.{u, v}} {M : Type w} {N : Type w'} {N' : Type w''}
  [L.Structure M] [L.Structure N] [L.Structure N']

/-- `cor:categorical`: two hard codings of `M` are related by exactly one isomorphism that
sends each constant of the first to the same constant of the second. -/
theorem hardCoding_categorical {c : M → N} {c' : M → N'} (h : LHardCoding L M N c)
    (h' : LHardCoding L M N' c') : ∃! e : L.Equiv N N', ∀ a, e (c a) = c' a := by
  have hc : ∀ a, h.toEquiv a = c a := fun a => congrFun h.coe_toEquiv a
  have hc' : ∀ a, h'.toEquiv a = c' a := fun a => congrFun h'.coe_toEquiv a
  refine ⟨h'.toEquiv.comp h.toEquiv.symm, fun a => ?_, fun e he => ?_⟩
  · rw [Language.Equiv.comp_apply, ← hc a, Language.Equiv.symm_apply_apply, hc' a]
  · refine Language.Equiv.ext fun y => ?_
    obtain ⟨a, rfl⟩ := h.closure y
    rw [he a, Language.Equiv.comp_apply, ← hc a, Language.Equiv.symm_apply_apply, hc' a]

/-- `cor:unique`: a hard coding of `M` models `T` exactly when `M` does. -/
theorem model_iff_of_hardCoding {c : M → N} (h : LHardCoding L M N c) (T : L.Theory) :
    N ⊨ T ↔ M ⊨ T := by
  constructor
  · intro hN
    exact StrongHomClass.theory_model h.toEquiv.symm
  · intro hM
    exact StrongHomClass.theory_model h.toEquiv

/-- `cor:unique`: some hard coding of `M` models `T` exactly when `M` satisfies `T`. -/
theorem exists_hardCoding_model_iff (T : L.Theory) :
    (∃ (N : Type w) (_ : L.Structure N) (c : M → N), LHardCoding L M N c ∧ N ⊨ T) ↔
      M ⊨ T := by
  constructor
  · rintro ⟨N, _, c, h, hN⟩
    exact (model_iff_of_hardCoding h T).1 hN
  · intro hM
    exact ⟨M, inferInstance, _, LHardCoding.of_equiv (Language.Equiv.refl L M), hM⟩

end HardCoding

end CategoricalGnn
