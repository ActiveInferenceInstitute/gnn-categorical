module

public import CategoricalGnn.Generative

/-!
# The generative theories with the arithmetic hard coded: models on any carriers

`Generative.lean` determines the models of the architecture, stochastic and fixed theories
among the structures in which every constant denotes itself.  This file adds the hard
coding of the index sets and of a finite arithmetic to the theories, so that they are
coherent theories with nothing left to the choice of structure, and determines their models
on arbitrary carriers.

* `archHard`: the architecture theory of `def:theories` in full.  It is the hard coding of
  the index sets and of the arithmetic: closure and distinctness for every sort, a table
  row for every operation of arithmetic and a row for every predicate.  The tensor
  operations have no sequents.
* `model_archHard_iff`: a structure on any carriers is a model of `archHard` exactly when it
  is isomorphic, by an isomorphism of structures with constants, to the structure of a
  tensor assignment; `payload_unique` says the assignment is determined.
* `model_archHard_union_iff`: the same for `archHard` together with any theory, which is
  then a condition on the assignment alone.
* `model_stochHard_iff`, `model_fixHard_iff`: the stochastic and fixed theories.
* `fixHard_categorical`: the second statement of `cor:unique`.  Any two models of the fixed
  theory, on any carriers, are related by exactly one isomorphism.
-/

@[expose] public section

namespace CategoricalGnn.ManySorted.Generative

open CategoricalGnn.ManySorted

variable {S O U : Type} {𝔸 : Arithmetic}

/-- The operations of arithmetic, as opposed to the tensor operations. -/
def IsArith : GOp → Prop
  | .add => True
  | .mul => True
  | .zero => True
  | .one => True
  | .A => False
  | .B => False
  | .C => False
  | .D => False
  | .E => False

/-- The assignment with every entry zero.  It supplies the arithmetic and the index sets to
`archHard`, whose sequents do not mention its entries. -/
def Payload.zero (S O U : Type) (𝔸 : Arithmetic) : Payload S O U 𝔸 where
  A _ _ := 𝔸.zero
  B _ _ _ := 𝔸.zero
  C _ := 𝔸.zero
  D _ := 𝔸.zero
  E _ := 𝔸.zero

/-- The carriers of a generative structure are finite when the index sets and the values
are. -/
instance gCarrierFintype {R : Type} [Fintype S] [Fintype O] [Fintype U] [Fintype R] :
    (s : GSort) → Fintype (gCarrier S O U R s)
  | .state => inferInstanceAs (Fintype S)
  | .outcome => inferInstanceAs (Fintype O)
  | .action => inferInstanceAs (Fintype U)
  | .value => inferInstanceAs (Fintype R)

/-- The arguments of `A`: an outcome and a state. -/
def argsA {c : GSort → Type} (o : c .outcome) (s : c .state) : (i : Two) → c (gDom .A i)
  | .fst => o
  | .snd => s

/-- The arguments of `B`: a next state, a previous state and an action. -/
def argsB {c : GSort → Type} (n p : c .state) (u : c .action) : (i : Three) → c (gDom .B i)
  | .fst => n
  | .snd => p
  | .thd => u

section Theory

variable (S O U) (𝔸) [Fintype S] [Fintype O] [Fintype U] [Fintype 𝔸.R]

/-- The architecture theory in full: the hard coding of the index sets and of the
arithmetic, and no sequent about the tensor operations. -/
noncomputable def archHard : Theory (sig S O U 𝔸.R) :=
  hardCodingTheoryOn (Payload.zero S O U 𝔸).baseStructure IsArith

end Theory

section Classify

variable (N : Structure (sig S O U 𝔸.R))

/-- The tensor assignment that a structure defines through bijections from the index sets
and the values to its carriers. -/
noncomputable def pullback (e : (s : GSort) → gCarrier S O U 𝔸.R s ≃ N.carrier s) :
    Payload S O U 𝔸 where
  A o s := (e .value).symm (N.base.fn GOp.A (argsA (c := N.carrier) (e .outcome o) (e .state s)))
  B n p u := (e .value).symm
    (N.base.fn GOp.B (argsB (c := N.carrier) (e .state n) (e .state p) (e .action u)))
  C o := (e .value).symm (N.base.fn GOp.C fun _ => e .outcome o)
  D s := (e .value).symm (N.base.fn GOp.D fun _ => e .state s)
  E u := (e .value).symm (N.base.fn GOp.E fun _ => e .action u)

/-- The constants of a structure are a hard coding of at most one tensor assignment. -/
theorem payload_unique {θ θ' : Payload S O U 𝔸}
    (h : HardCoding θ.baseStructure N.base N.const)
    (h' : HardCoding θ'.baseStructure N.base N.const) : θ = θ' := by
  refine Payload.ext (funext fun o => funext fun s => ?_)
    (funext fun n => funext fun p => funext fun u => ?_) (funext fun o => ?_)
    (funext fun s => ?_) (funext fun u => ?_)
  · exact h.distinct .value
      ((h.tables GOp.A (argsA (c := gCarrier S O U 𝔸.R) o s)).symm.trans (h'.tables GOp.A _))
  · exact h.distinct .value
      ((h.tables GOp.B (argsB (c := gCarrier S O U 𝔸.R) n p u)).symm.trans (h'.tables GOp.B _))
  · exact h.distinct .value ((h.tables GOp.C fun _ => o).symm.trans (h'.tables GOp.C _))
  · exact h.distinct .value ((h.tables GOp.D fun _ => s).symm.trans (h'.tables GOp.D _))
  · exact h.distinct .value ((h.tables GOp.E fun _ => u).symm.trans (h'.tables GOp.E _))

variable [Fintype S] [Fintype O] [Fintype U] [Fintype 𝔸.R]

/-- The models of the architecture theory on any carriers: a structure is a model exactly
when its constants are a hard coding of the structure of some tensor assignment. -/
theorem model_archHard_iff_hardCoding :
    Model N (archHard S O U 𝔸) ↔
      ∃ θ : Payload S O U 𝔸, HardCoding θ.baseStructure N.base N.const := by
  constructor
  · intro h
    obtain ⟨hc, hd, ht, hp⟩ :=
      (model_hardCodingTheoryOn_iff (M := (Payload.zero S O U 𝔸).baseStructure) N IsArith).1 h
    let e : (s : GSort) → gCarrier S O U 𝔸.R s ≃ N.carrier s := fun s =>
      Equiv.ofBijective (N.const s) ⟨hd s, fun y => (hc s y).imp fun _ ha => ha.symm⟩
    refine ⟨pullback N e, hc, hd, fun f x => ?_, hp⟩
    cases f with
    | add => exact ht GOp.add trivial x
    | mul => exact ht GOp.mul trivial x
    | zero => exact ht GOp.zero trivial x
    | one => exact ht GOp.one trivial x
    | A =>
      refine Eq.trans ?_ (Equiv.apply_symm_apply (e .value) _).symm
      exact congrArg (N.base.fn GOp.A) (funext fun i => by cases i <;> rfl)
    | B =>
      refine Eq.trans ?_ (Equiv.apply_symm_apply (e .value) _).symm
      exact congrArg (N.base.fn GOp.B) (funext fun i => by cases i <;> rfl)
    | C => exact (Equiv.apply_symm_apply (e .value) _).symm
    | D => exact (Equiv.apply_symm_apply (e .value) _).symm
    | E => exact (Equiv.apply_symm_apply (e .value) _).symm
  · rintro ⟨θ, h⟩
    refine (model_hardCodingTheoryOn_iff (M := (Payload.zero S O U 𝔸).baseStructure) N IsArith).2
      ⟨h.closure, h.distinct, fun f hf x => ?_, h.preds⟩
    cases f with
    | add => exact h.tables GOp.add x
    | mul => exact h.tables GOp.mul x
    | zero => exact h.tables GOp.zero x
    | one => exact h.tables GOp.one x
    | A => exact hf.elim
    | B => exact hf.elim
    | C => exact hf.elim
    | D => exact hf.elim
    | E => exact hf.elim

/-- The models of the architecture theory on any carriers are the structures isomorphic to
the structure of a tensor assignment. -/
theorem model_archHard_iff :
    Model N (archHard S O U 𝔸) ↔ ∃ θ : Payload S O U 𝔸, Nonempty (Iso θ.toStructure N) :=
  (model_archHard_iff_hardCoding N).trans (exists_congr fun _ => iso_withSelf_iff.symm)

/-- A model of the architecture theory is isomorphic to the structure of exactly one tensor
assignment. -/
theorem existsUnique_payload_of_model_archHard (h : Model N (archHard S O U 𝔸)) :
    ∃! θ : Payload S O U 𝔸, Nonempty (Iso θ.toStructure N) := by
  obtain ⟨θ, hθ⟩ := (model_archHard_iff N).1 h
  exact ⟨θ, hθ, fun θ' hθ' => payload_unique N (iso_withSelf_iff.1 hθ') (iso_withSelf_iff.1 hθ)⟩

/-- The models, on any carriers, of the architecture theory together with any theory `T`:
the structures isomorphic to the structure of a tensor assignment that is a model of `T`
over the stated arithmetic. -/
theorem model_archHard_union_iff (T : Theory (sig S O U 𝔸.R)) :
    Model N (archHard S O U 𝔸 ∪ T) ↔
      ∃ θ : Payload S O U 𝔸, Nonempty (Iso θ.toStructure N) ∧ Model θ.toStructure T := by
  rw [model_union_iff, model_archHard_iff]
  constructor
  · rintro ⟨⟨θ, ⟨e⟩⟩, hT⟩
    exact ⟨θ, ⟨e⟩, (e.model_iff T).2 hT⟩
  · rintro ⟨θ, ⟨e⟩, hT⟩
    exact ⟨⟨θ, ⟨e⟩⟩, (e.model_iff T).1 hT⟩

variable (lS : Listing S) (lO : Listing O) (lU : Listing U)

/-- The models of the stochastic theory on any carriers: the structures isomorphic to the
structure of a tensor assignment whose probability tensors are laws. -/
theorem model_stochHard_iff :
    Model N (archHard S O U 𝔸 ∪ stochTheory S O U 𝔸.R lS lO lU) ↔
      ∃ θ : Payload S O U 𝔸, Nonempty (Iso θ.toStructure N) ∧ θ.IsStochastic lS lO lU :=
  (model_archHard_union_iff N _).trans
    (exists_congr fun θ => and_congr_right fun _ => model_stochTheory_iff lS lO lU θ)

/-- The models of the fixed theory on any carriers: when `θ₀` satisfies the law sequents
they are the structures isomorphic to the structure of `θ₀`, and otherwise there are none. -/
theorem model_fixHard_iff (θ₀ : Payload S O U 𝔸) :
    Model N (archHard S O U 𝔸 ∪ fixTheory lS lO lU θ₀) ↔
      Nonempty (Iso θ₀.toStructure N) ∧ θ₀.IsStochastic lS lO lU := by
  rw [model_archHard_union_iff]
  constructor
  · rintro ⟨θ, he, hθ⟩
    obtain ⟨rfl, hs⟩ := (model_fixTheory_iff lS lO lU θ θ₀).1 hθ
    exact ⟨he, hs⟩
  · rintro ⟨he, hs⟩
    exact ⟨θ₀, he, (model_fixTheory_iff lS lO lU θ₀ θ₀).2 ⟨rfl, hs⟩⟩

/-- `cor:unique`, second statement: any two models of the fixed theory, on any carriers, are
related by exactly one isomorphism of structures with constants. -/
theorem fixHard_categorical (θ₀ : Payload S O U 𝔸) (N' : Structure (sig S O U 𝔸.R))
    (h : Model N (archHard S O U 𝔸 ∪ fixTheory lS lO lU θ₀))
    (h' : Model N' (archHard S O U 𝔸 ∪ fixTheory lS lO lU θ₀)) :
    ∃ e : Iso N N', ∀ e' : Iso N N', e' = e :=
  (iso_withSelf_iff.1 ((model_fixHard_iff N lS lO lU θ₀).1 h).1).existsUnique_iso
    (iso_withSelf_iff.1 ((model_fixHard_iff N' lS lO lU θ₀).1 h').1)

end Classify

end CategoricalGnn.ManySorted.Generative
