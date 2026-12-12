module

public import CategoricalGnn.Factorized

/-!
# Factorized theories with the arithmetic hard coded: models on any carriers

`Factorized.lean` determines the models of the factorized stochastic and fixed theories
among the structures in which every constant denotes itself.  This file adds the hard
coding of every index set and of a finite arithmetic, as `HardCoded.lean` does for one
factor, and determines the models on arbitrary carriers.

* `archHard`: the hard coding of the states of each factor, the outcomes of each modality,
  the actions of each control and the arithmetic, with no sequent about a tensor.
* `model_archHard_iff`: a structure on any carriers is a model exactly when it is isomorphic,
  as a structure with constants, to the structure of a tensor assignment, and
  `payload_unique` says the assignment is determined.
* `model_stochHard_iff`, `model_fixHard_iff`: the stochastic and fixed theories.
* `fixHard_categorical`: any two models of the fixed theory, on any carriers, are related by
  exactly one isomorphism.

The index sets of each factor and each modality are finite, because closure is a finite
disjunction for each sort.  The families of factors and of modalities need not be finite.
-/

@[expose] public section

namespace CategoricalGnn.ManySorted.Factorized

open CategoricalGnn.ManySorted
open CategoricalGnn.ManySorted.Generative (Arithmetic Listing Two Three GPred)

variable {F M : Type} {S : F → Type} {O : M → Type} {U : F → Type} {𝔸 : Arithmetic}

/-- The operations of arithmetic, as opposed to the tensor operations. -/
def IsArith : FOp F M → Prop
  | .add => True
  | .mul => True
  | .zero => True
  | .one => True
  | .A _ => False
  | .B _ => False
  | .C _ => False
  | .D _ => False
  | .E _ => False

/-- The assignment with every entry zero.  It supplies the arithmetic and the index sets to
`archHard`, whose sequents do not mention its entries. -/
def Payload.zero (S : F → Type) (O : M → Type) (U : F → Type) (𝔸 : Arithmetic) :
    Payload S O U 𝔸 where
  A _ _ _ := 𝔸.zero
  B _ _ _ _ := 𝔸.zero
  C _ _ := 𝔸.zero
  D _ _ := 𝔸.zero
  E _ _ := 𝔸.zero

/-- The carriers of a factorized structure are finite when each index set and the values
are. -/
instance fCarrierFintype {R : Type} [∀ f, Fintype (S f)] [∀ m, Fintype (O m)]
    [∀ f, Fintype (U f)] [Fintype R] : (s : FSort F M) → Fintype (fCarrier S O U R s)
  | .state f => inferInstanceAs (Fintype (S f))
  | .outcome m => inferInstanceAs (Fintype (O m))
  | .action f => inferInstanceAs (Fintype (U f))
  | .value => inferInstanceAs (Fintype R)

/-- The arguments of a likelihood in a family of carriers: an outcome and a state of every
factor. -/
def carrierArgsA {c : FSort F M → Type} (m : M) (o : c (.outcome m))
    (s : (f : F) → c (.state f)) : (i : Option F) → c (fDom (FOp.A m) i)
  | none => o
  | some f => s f

/-- The arguments of a transition in a family of carriers. -/
def carrierArgsB {c : FSort F M → Type} (f : F) (n p : c (.state f)) (u : c (.action f)) :
    (i : Three) → c (fDom (FOp.B f) i)
  | .fst => n
  | .snd => p
  | .thd => u

section Theory

variable (S O U) (𝔸) [∀ f, Fintype (S f)] [∀ m, Fintype (O m)] [∀ f, Fintype (U f)]
  [Fintype 𝔸.R]

/-- The factorized architecture theory in full: the hard coding of every index set and of
the arithmetic, and no sequent about the tensor operations. -/
noncomputable def archHard : Theory (sig S O U 𝔸.R) :=
  hardCodingTheoryOn (Payload.zero S O U 𝔸).baseStructure IsArith

end Theory

section Classify

variable (N : Structure (sig S O U 𝔸.R))

/-- The tensor assignment that a structure defines through bijections from the index sets
and the values to its carriers. -/
noncomputable def pullback (e : (s : FSort F M) → fCarrier S O U 𝔸.R s ≃ N.carrier s) :
    Payload S O U 𝔸 where
  A m o s := (e .value).symm (N.base.fn (FOp.A m)
    (carrierArgsA (c := N.carrier) m (e (.outcome m) o) fun f => e (.state f) (s f)))
  B f n p u := (e .value).symm (N.base.fn (FOp.B f)
    (carrierArgsB (c := N.carrier) f (e (.state f) n) (e (.state f) p) (e (.action f) u)))
  C m o := (e .value).symm (N.base.fn (FOp.C m) fun _ => e (.outcome m) o)
  D f s := (e .value).symm (N.base.fn (FOp.D f) fun _ => e (.state f) s)
  E f u := (e .value).symm (N.base.fn (FOp.E f) fun _ => e (.action f) u)

/-- The constants of a structure are a hard coding of at most one tensor assignment. -/
theorem payload_unique {θ θ' : Payload S O U 𝔸}
    (h : HardCoding θ.baseStructure N.base N.const)
    (h' : HardCoding θ'.baseStructure N.base N.const) : θ = θ' := by
  refine Payload.ext (funext fun m => funext fun o => funext fun s => ?_)
    (funext fun f => funext fun n => funext fun p => funext fun u => ?_)
    (funext fun m => funext fun o => ?_) (funext fun f => funext fun s => ?_)
    (funext fun f => funext fun u => ?_)
  · exact h.distinct .value
      ((h.tables (FOp.A m) (carrierArgsA (c := fCarrier S O U 𝔸.R) m o s)).symm.trans
        (h'.tables (FOp.A m) _))
  · exact h.distinct .value
      ((h.tables (FOp.B f) (carrierArgsB (c := fCarrier S O U 𝔸.R) f n p u)).symm.trans
        (h'.tables (FOp.B f) _))
  · exact h.distinct .value ((h.tables (FOp.C m) fun _ => o).symm.trans (h'.tables (FOp.C m) _))
  · exact h.distinct .value ((h.tables (FOp.D f) fun _ => s).symm.trans (h'.tables (FOp.D f) _))
  · exact h.distinct .value ((h.tables (FOp.E f) fun _ => u).symm.trans (h'.tables (FOp.E f) _))

variable [∀ f, Fintype (S f)] [∀ m, Fintype (O m)] [∀ f, Fintype (U f)] [Fintype 𝔸.R]

/-- The models of the factorized architecture theory on any carriers: a structure is a model
exactly when its constants are a hard coding of the structure of some tensor assignment. -/
theorem model_archHard_iff_hardCoding :
    Model N (archHard S O U 𝔸) ↔
      ∃ θ : Payload S O U 𝔸, HardCoding θ.baseStructure N.base N.const := by
  constructor
  · intro h
    obtain ⟨hc, hd, ht, hp⟩ :=
      (model_hardCodingTheoryOn_iff (M := (Payload.zero S O U 𝔸).baseStructure) N IsArith).1 h
    let e : (s : FSort F M) → fCarrier S O U 𝔸.R s ≃ N.carrier s := fun s =>
      Equiv.ofBijective (N.const s) ⟨hd s, fun y => (hc s y).imp fun _ ha => ha.symm⟩
    refine ⟨pullback N e, hc, hd, fun f x => ?_, hp⟩
    cases f with
    | add => exact ht FOp.add trivial x
    | mul => exact ht FOp.mul trivial x
    | zero => exact ht FOp.zero trivial x
    | one => exact ht FOp.one trivial x
    | A m =>
      refine Eq.trans ?_ (Equiv.apply_symm_apply (e .value) _).symm
      exact congrArg (N.base.fn (FOp.A m)) (funext fun i => by cases i <;> rfl)
    | B f =>
      refine Eq.trans ?_ (Equiv.apply_symm_apply (e .value) _).symm
      exact congrArg (N.base.fn (FOp.B f)) (funext fun i => by cases i <;> rfl)
    | C m => exact (Equiv.apply_symm_apply (e .value) _).symm
    | D f => exact (Equiv.apply_symm_apply (e .value) _).symm
    | E f => exact (Equiv.apply_symm_apply (e .value) _).symm
  · rintro ⟨θ, h⟩
    refine (model_hardCodingTheoryOn_iff (M := (Payload.zero S O U 𝔸).baseStructure) N
      IsArith).2 ⟨h.closure, h.distinct, fun f hf x => ?_, h.preds⟩
    cases f with
    | add => exact h.tables FOp.add x
    | mul => exact h.tables FOp.mul x
    | zero => exact h.tables FOp.zero x
    | one => exact h.tables FOp.one x
    | A m => exact hf.elim
    | B f => exact hf.elim
    | C m => exact hf.elim
    | D f => exact hf.elim
    | E f => exact hf.elim

/-- The models of the factorized architecture theory on any carriers are the structures
isomorphic to the structure of a tensor assignment. -/
theorem model_archHard_iff :
    Model N (archHard S O U 𝔸) ↔ ∃ θ : Payload S O U 𝔸, Nonempty (Iso θ.toStructure N) :=
  (model_archHard_iff_hardCoding N).trans (exists_congr fun _ => iso_withSelf_iff.symm)

/-- A model of the factorized architecture theory is isomorphic to the structure of exactly
one tensor assignment. -/
theorem existsUnique_payload_of_model_archHard (h : Model N (archHard S O U 𝔸)) :
    ∃! θ : Payload S O U 𝔸, Nonempty (Iso θ.toStructure N) := by
  obtain ⟨θ, hθ⟩ := (model_archHard_iff N).1 h
  exact ⟨θ, hθ, fun θ' hθ' => payload_unique N (iso_withSelf_iff.1 hθ') (iso_withSelf_iff.1 hθ)⟩

/-- The models, on any carriers, of the factorized architecture theory together with any
theory `T`: the structures isomorphic to the structure of a tensor assignment that is a
model of `T` over the stated arithmetic. -/
theorem model_archHard_union_iff (T : Theory (sig S O U 𝔸.R)) :
    Model N (archHard S O U 𝔸 ∪ T) ↔
      ∃ θ : Payload S O U 𝔸, Nonempty (Iso θ.toStructure N) ∧ Model θ.toStructure T := by
  rw [model_union_iff, model_archHard_iff]
  constructor
  · rintro ⟨⟨θ, ⟨e⟩⟩, hT⟩
    exact ⟨θ, ⟨e⟩, (e.model_iff T).2 hT⟩
  · rintro ⟨θ, ⟨e⟩, hT⟩
    exact ⟨⟨θ, ⟨e⟩⟩, (e.model_iff T).1 hT⟩

variable (lS : (f : F) → Listing (S f)) (lO : (m : M) → Listing (O m))
  (lU : (f : F) → Listing (U f)) (hab : F → Prop)

/-- The models of the factorized stochastic theory on any carriers: the structures
isomorphic to the structure of a tensor assignment whose probability tensors are laws. -/
theorem model_stochHard_iff :
    Model N (archHard S O U 𝔸 ∪ stochTheory S O U 𝔸.R lS lO lU hab) ↔
      ∃ θ : Payload S O U 𝔸, Nonempty (Iso θ.toStructure N) ∧ θ.IsStochastic lS lO lU hab :=
  (model_archHard_union_iff N _).trans
    (exists_congr fun θ => and_congr_right fun _ => model_stochTheory_iff θ lS lO lU hab)

/-- The models of the factorized fixed theory on any carriers: when `θ₀` satisfies the law
sequents they are the structures isomorphic to the structure of `θ₀`, and otherwise there
are none. -/
theorem model_fixHard_iff (θ₀ : Payload S O U 𝔸) :
    Model N (archHard S O U 𝔸 ∪ fixTheory θ₀ lS lO lU hab) ↔
      Nonempty (Iso θ₀.toStructure N) ∧ θ₀.IsStochastic lS lO lU hab := by
  rw [model_archHard_union_iff]
  constructor
  · rintro ⟨θ, he, hθ⟩
    obtain ⟨rfl, hs⟩ := (model_fixTheory_iff θ lS lO lU hab θ₀).1 hθ
    exact ⟨he, hs⟩
  · rintro ⟨he, hs⟩
    exact ⟨θ₀, he, (model_fixTheory_iff θ₀ lS lO lU hab θ₀).2 ⟨rfl, hs⟩⟩

/-- `cor:unique`, second statement, for a factorized model: any two models of the fixed
theory, on any carriers, are related by exactly one isomorphism of structures with
constants. -/
theorem fixHard_categorical (θ₀ : Payload S O U 𝔸) (N' : Structure (sig S O U 𝔸.R))
    (h : Model N (archHard S O U 𝔸 ∪ fixTheory θ₀ lS lO lU hab))
    (h' : Model N' (archHard S O U 𝔸 ∪ fixTheory θ₀ lS lO lU hab)) :
    ∃ e : Iso N N', ∀ e' : Iso N N', e' = e :=
  (iso_withSelf_iff.1 ((model_fixHard_iff N lS lO lU hab θ₀).1 h).1).existsUnique_iso
    (iso_withSelf_iff.1 ((model_fixHard_iff N' lS lO lU hab θ₀).1 h').1)

end Classify

end CategoricalGnn.ManySorted.Factorized
