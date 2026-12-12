module

public import CategoricalGnn.Generative

/-!
# The generative theories over families of state factors and modalities

`Generative.lean` states the architecture, stochastic and fixed theories for one state
factor, one outcome modality and one control factor.  This file states them for a family
of state factors indexed by `F` and a family of outcome modalities indexed by `M`, as
`docs/manuscript/05_gnn.md` (factorized models) does for GNN files with one tensor for each
factor and each modality.

* `facSig`: a sort for each state factor, each modality and the control of each factor,
  and a sort of values; the operations of arithmetic; a likelihood `A m` for each modality,
  whose arguments are an outcome of that modality and a state of every factor; a transition
  `B f`, a prior `D f` and a habit `E f` for each factor; preferences `C m` for each
  modality.  `sig` adds a constant for every index and every value.
* `Payload`: a tensor assignment over an arithmetic, and `Payload.toStructure`, the
  structure in which every constant denotes itself.
* `stochTheory`: a non-negativity sequent and a unit sequent for each probability tensor,
  each unit sum folded from the left in the order of a listing.
* `model_stochTheory_iff`: an assignment is a model of the stochastic theory exactly when
  each of its probability tensors is a law in the sense of the arithmetic.
* `fixTheory`, `model_fixTheory_iff`, `existsUnique_model_fixTheory`: the fixed theory of an
  assignment has that assignment as its only model over the stated arithmetic, or none.

Each likelihood depends on the states of all factors, each factor has a control sort, and
each factor has a habit operation.  A GNN file fits this layout as follows, and
`model_stochTheory_liftA_iff` is the statement.  A likelihood that the file gives over
some of the factors is read through the restriction to those factors (`liftA`,
`restrict_surjective`).  A transition without an action axis has a control sort with one
element.  A factor without a habit is marked by the predicate `hab`, and its habit
operation is then unconstrained.

Models are taken over the stated arithmetic.  `FactorizedEvaluation.lean` states the
evaluation translation of each modality.  The hard coding on arbitrary carriers is in
`FactorizedHardCoded.lean`.  The bridge to FEP_Formal for one factor is in
`Bridge.lean` and `Generative.lean`, and `FactorizedBridge.lean` relates the joint payload of
a factorized model to the same payload conditions.
-/

@[expose] public section

namespace CategoricalGnn.ManySorted.Factorized

open CategoricalGnn.ManySorted
open CategoricalGnn.ManySorted.Generative (Arithmetic Listing Two Three GPred)

/-! ## Signature -/

/-- The sorts: the states of each factor, the outcomes of each modality, the actions of each
factor's control, and values. -/
inductive FSort (F M : Type)
  | state (f : F)
  | outcome (m : M)
  | action (f : F)
  | value

/-- The operations: those of arithmetic and one for each tensor of each factor and
modality. -/
inductive FOp (F M : Type)
  | add | mul | zero | one
  | A (m : M)
  | B (f : F)
  | C (m : M)
  | D (f : F)
  | E (f : F)

variable {F M : Type}

/-- The argument positions of each operation.  A likelihood has one position for the outcome
(`none`) and one for the state of each factor (`some f`). -/
def fArity : FOp F M → Type
  | .add => Two
  | .mul => Two
  | .zero => Empty
  | .one => Empty
  | .A _ => Option F
  | .B _ => Three
  | .C _ => Unit
  | .D _ => Unit
  | .E _ => Unit

/-- The sort of each argument: `A m [o, s₁, …]`, `B f [s', s, u]`, `C m [o]`, `D f [s]`,
`E f [u]`. -/
def fDom : (o : FOp F M) → fArity o → FSort F M
  | .add, _ => .value
  | .mul, _ => .value
  | .zero, _ => .value
  | .one, _ => .value
  | .A m, none => .outcome m
  | .A _, some f => .state f
  | .B f, Three.fst => .state f
  | .B f, Three.snd => .state f
  | .B f, Three.thd => .action f
  | .C m, _ => .outcome m
  | .D f, _ => .state f
  | .E f, _ => .action f

/-- The signature of a factorized discrete generative model over an arithmetic. -/
@[reducible] def facSig (F M : Type) : Signature where
  Sorts := FSort F M
  Ops := FOp F M
  arity := fArity
  dom := fDom
  cod _ := .value
  Preds := GPred
  predArity _ := Unit
  predDom _ _ := .value

/-- The carrier of each sort, for families of index types and values `R`. -/
def fCarrier (S : F → Type) (O : M → Type) (U : F → Type) (R : Type) : FSort F M → Type
  | .state f => S f
  | .outcome m => O m
  | .action f => U f
  | .value => R

/-- The signature with a constant for every index and every value. -/
abbrev sig (S : F → Type) (O : M → Type) (U : F → Type) (R : Type) : Signature :=
  (facSig F M).withConstants (fCarrier S O U R)

/-! ## Tensor assignments -/

/-- A tensor assignment over an arithmetic: a likelihood and preferences for each modality,
and a transition, a prior and a habit for each factor. -/
@[ext] structure Payload (S : F → Type) (O : M → Type) (U : F → Type) (𝔸 : Arithmetic) where
  /-- The likelihood `A m [o, s]`, with one state for every factor. -/
  A : (m : M) → O m → ((f : F) → S f) → 𝔸.R
  /-- The transition `B f [s', s, u]`. -/
  B : (f : F) → S f → S f → U f → 𝔸.R
  /-- The preferences `C m [o]`. -/
  C : (m : M) → O m → 𝔸.R
  /-- The prior `D f [s]`. -/
  D : (f : F) → S f → 𝔸.R
  /-- The habit `E f [u]`. -/
  E : (f : F) → U f → 𝔸.R

variable {S : F → Type} {O : M → Type} {U : F → Type} {𝔸 : Arithmetic}

/-- The interpretation of each operation by a tensor assignment. -/
def Payload.fn (θ : Payload S O U 𝔸) :
    (o : FOp F M) → ((i : fArity o) → fCarrier S O U 𝔸.R (fDom o i)) → 𝔸.R
  | .add, x => 𝔸.add (x Two.fst) (x Two.snd)
  | .mul, x => 𝔸.mul (x Two.fst) (x Two.snd)
  | .zero, _ => 𝔸.zero
  | .one, _ => 𝔸.one
  | .A m, x => θ.A m (x none) fun f => x (some f)
  | .B f, x => θ.B f (x Three.fst) (x Three.snd) (x Three.thd)
  | .C m, x => θ.C m (x ())
  | .D f, x => θ.D f (x ())
  | .E f, x => θ.E f (x ())

/-- A tensor assignment as a structure for the signature without constants. -/
@[reducible] def Payload.baseStructure (θ : Payload S O U 𝔸) : Structure (facSig F M) where
  carrier := fCarrier S O U 𝔸.R
  fn := θ.fn
  rel p x := match p with
    | .nonneg => 𝔸.nonneg (x ())
    | .unit => 𝔸.unit (x ())

/-- A tensor assignment as a structure over the stated arithmetic: index and value
constants denote themselves. -/
def Payload.toStructure (θ : Payload S O U 𝔸) : Structure (sig S O U 𝔸.R) :=
  θ.baseStructure.withSelf

/-! ## Terms -/

section Terms

variable {R : Type} {V : Type} {σ : V → FSort F M}

/-- A variable of a context, as a term over the signature with constants. -/
def tVar (σ : V → FSort F M) (x : V) : Term (sig S O U R) σ (σ x) :=
  Term.var x

/-- The constant for an index or a value. -/
def tConst (s : FSort F M) (a : fCarrier S O U R s) : Term (sig S O U R) σ s :=
  Term.const (L := facSig F M) a

/-- The sum of two value terms. -/
def tAdd (t u : Term (sig S O U R) σ .value) : Term (sig S O U R) σ .value :=
  Term.app (L := sig S O U R) (Sum.inl FOp.add) fun (i : Two) =>
    match i with
    | Two.fst => t
    | Two.snd => u

/-- The product of two value terms. -/
def tMul (t u : Term (sig S O U R) σ .value) : Term (sig S O U R) σ .value :=
  Term.app (L := sig S O U R) (Sum.inl FOp.mul) fun (i : Two) =>
    match i with
    | Two.fst => t
    | Two.snd => u

/-- The zero term. -/
def tZero : Term (sig S O U R) σ .value :=
  Term.app (L := sig S O U R) (Sum.inl FOp.zero) fun (i : Empty) => i.elim

/-- The one term. -/
def tOne : Term (sig S O U R) σ .value :=
  Term.app (L := sig S O U R) (Sum.inl FOp.one) fun (i : Empty) => i.elim

/-- The sum of a list of value terms folded from the left. -/
def tSum : List (Term (sig S O U R) σ .value) → Term (sig S O U R) σ .value
  | [] => tZero
  | t :: l => l.foldl tAdd t

/-- The arguments of a likelihood: an outcome term and a state term for every factor. -/
def argsA (m : M) (o : Term (sig S O U R) σ (.outcome m))
    (s : (f : F) → Term (sig S O U R) σ (.state f)) :
    (i : Option F) → Term (sig S O U R) σ (fDom (FOp.A m) i)
  | none => o
  | some f => s f

/-- The arguments of a transition: next state, previous state and action. -/
def argsB (f : F) (n p : Term (sig S O U R) σ (.state f)) (u : Term (sig S O U R) σ (.action f)) :
    (i : Three) → Term (sig S O U R) σ (fDom (FOp.B f) i)
  | .fst => n
  | .snd => p
  | .thd => u

/-- The entry term `A m (o, s)`. -/
def tA (m : M) (o : Term (sig S O U R) σ (.outcome m))
    (s : (f : F) → Term (sig S O U R) σ (.state f)) : Term (sig S O U R) σ .value :=
  Term.app (L := sig S O U R) (Sum.inl (FOp.A m)) (argsA m o s)

/-- The entry term `B f (s', s, u)`. -/
def tB (f : F) (n p : Term (sig S O U R) σ (.state f)) (u : Term (sig S O U R) σ (.action f)) :
    Term (sig S O U R) σ .value :=
  Term.app (L := sig S O U R) (Sum.inl (FOp.B f)) (argsB f n p u)

/-- The entry term `C m (o)`. -/
def tC (m : M) (o : Term (sig S O U R) σ (.outcome m)) : Term (sig S O U R) σ .value :=
  Term.app (L := sig S O U R) (Sum.inl (FOp.C m)) fun (_ : Unit) => o

/-- The entry term `D f (s)`. -/
def tD (f : F) (s : Term (sig S O U R) σ (.state f)) : Term (sig S O U R) σ .value :=
  Term.app (L := sig S O U R) (Sum.inl (FOp.D f)) fun (_ : Unit) => s

/-- The entry term `E f (u)`. -/
def tE (f : F) (u : Term (sig S O U R) σ (.action f)) : Term (sig S O U R) σ .value :=
  Term.app (L := sig S O U R) (Sum.inl (FOp.E f)) fun (_ : Unit) => u

/-- The formula `nonneg(t)`. -/
def fNonneg (t : Term (sig S O U R) σ .value) : Formula (sig S O U R) σ :=
  .rel (L := sig S O U R) GPred.nonneg fun (_ : Unit) => t

/-- The formula `unit(t)`. -/
def fUnit (t : Term (sig S O U R) σ .value) : Formula (sig S O U R) σ :=
  .rel (L := sig S O U R) GPred.unit fun (_ : Unit) => t

end Terms

section Eval

variable (θ : Payload S O U 𝔸) {V : Type} {σ : V → FSort F M} (ρ : Val θ.toStructure σ)

theorem eval_foldl_tAdd (l : List (Term (sig S O U 𝔸.R) σ .value)) :
    ∀ t : Term (sig S O U 𝔸.R) σ .value,
      (l.foldl tAdd t).eval θ.toStructure ρ =
        (l.map fun u => u.eval θ.toStructure ρ).foldl 𝔸.add (t.eval θ.toStructure ρ) := by
  induction l with
  | nil => intro t; rfl
  | cons u l ih => intro t; exact ih (tAdd t u)

/-- The left-folded sum of terms evaluates to the left-folded sum of their values. -/
theorem eval_tSum (l : List (Term (sig S O U 𝔸.R) σ .value)) :
    (tSum l).eval θ.toStructure ρ = 𝔸.sum (l.map fun u => u.eval θ.toStructure ρ) := by
  cases l with
  | nil => rfl
  | cons t l => exact eval_foldl_tAdd θ ρ l t

end Eval

/-! ## The stochastic theory -/

section Theories

variable (S O U) (R : Type)

/-- The context of a likelihood: an outcome and a state of every factor. -/
abbrev ctxA (m : M) : Option F → FSort F M :=
  fDom (FOp.A m)

/-- The context of a transition: a next state, a previous state and an action. -/
abbrev ctxB (f : F) : Three → FSort F M :=
  fDom (FOp.B f)

/-- The context with a previous state and an action of one factor. -/
def ctxSU (f : F) : Two → FSort F M
  | .fst => .state f
  | .snd => .action f

/-- `⊤ ⊢_{o,s} nonneg(A m (o, s))`. -/
def nonnegA (m : M) : Sequent (sig S O U R) where
  V := Option F
  ctx := ctxA m
  hyp := .top
  concl := fNonneg (tA m (tVar (ctxA m) none) fun f => tVar (ctxA m) (some f))

/-- `⊤ ⊢_s unit(A m (o₁, s) + … + A m (oₙ, s))`, with a state variable for every factor. -/
def unitA (m : M) (lO : Listing (O m)) : Sequent (sig S O U R) where
  V := F
  ctx f := .state f
  hyp := .top
  concl := fUnit (tSum (lO.list.map fun o =>
    tA m (tConst (.outcome m) o) fun f => tVar (fun f : F => FSort.state (M := M) f) f))

/-- `⊤ ⊢_{s',s,u} nonneg(B f (s', s, u))`. -/
def nonnegB (f : F) : Sequent (sig S O U R) where
  V := Three
  ctx := ctxB f
  hyp := .top
  concl := fNonneg (tB f (tVar (ctxB f) Three.fst) (tVar (ctxB f) Three.snd)
    (tVar (ctxB f) Three.thd))

/-- `⊤ ⊢_{s,u} unit(B f (s₁, s, u) + … + B f (sₙ, s, u))`. -/
def unitB (f : F) (lS : Listing (S f)) : Sequent (sig S O U R) where
  V := Two
  ctx := ctxSU f
  hyp := .top
  concl := fUnit (tSum (lS.list.map fun n =>
    tB f (tConst (.state f) n) (tVar (ctxSU f) Two.fst) (tVar (ctxSU f) Two.snd)))

/-- `⊤ ⊢_s nonneg(D f (s))`. -/
def nonnegD (f : F) : Sequent (sig S O U R) where
  V := Unit
  ctx _ := .state f
  hyp := .top
  concl := fNonneg (tD f (tVar (fun _ : Unit => FSort.state (M := M) f) ()))

/-- `⊤ ⊢ unit(D f (s₁) + … + D f (sₙ))`. -/
def unitD (f : F) (lS : Listing (S f)) : Sequent (sig S O U R) where
  V := Empty
  ctx := Empty.elim
  hyp := .top
  concl := fUnit (tSum (lS.list.map fun s => tD f (tConst (.state f) s)))

/-- `⊤ ⊢_u nonneg(E f (u))`. -/
def nonnegE (f : F) : Sequent (sig S O U R) where
  V := Unit
  ctx _ := .action f
  hyp := .top
  concl := fNonneg (tE f (tVar (fun _ : Unit => FSort.action (M := M) f) ()))

/-- `⊤ ⊢ unit(E f (u₁) + … + E f (uₙ))`. -/
def unitE (f : F) (lU : Listing (U f)) : Sequent (sig S O U R) where
  V := Empty
  ctx := Empty.elim
  hyp := .top
  concl := fUnit (tSum (lU.list.map fun u => tE f (tConst (.action f) u)))

variable (lS : (f : F) → Listing (S f)) (lO : (m : M) → Listing (O m))
  (lU : (f : F) → Listing (U f)) (hab : F → Prop)

/-- The stochastic theory of a factorized model: a non-negativity sequent and a unit sequent
for the likelihood of each modality, for the transition and the prior of each factor, and
for the habit of each factor that has one (`hab f`).  The preferences, and the habit
operation of a factor without a habit, are unconstrained. -/
def stochTheory : Theory (sig S O U R) :=
  {q | (∃ m, q = nonnegA S O U R m ∨ q = unitA S O U R m (lO m)) ∨
    (∃ f, q = nonnegB S O U R f ∨ q = unitB S O U R f (lS f)) ∨
    (∃ f, q = nonnegD S O U R f ∨ q = unitD S O U R f (lS f)) ∨
    ∃ f, hab f ∧ (q = nonnegE S O U R f ∨ q = unitE S O U R f (lU f))}

end Theories

/-- The probability tensors of a factorized assignment are laws in the sense of the
arithmetic. -/
structure Payload.IsStochastic (lS : (f : F) → Listing (S f)) (lO : (m : M) → Listing (O m))
    (lU : (f : F) → Listing (U f)) (hab : F → Prop) (θ : Payload S O U 𝔸) : Prop where
  /-- Each likelihood has non-negative entries. -/
  nonnegA : ∀ m o s, 𝔸.nonneg (θ.A m o s)
  /-- Each likelihood has unit total over outcomes, for every joint state. -/
  unitA : ∀ m s, 𝔸.unit (𝔸.total (lO m) fun o => θ.A m o s)
  /-- Each transition has non-negative entries. -/
  nonnegB : ∀ f n p u, 𝔸.nonneg (θ.B f n p u)
  /-- Each transition has unit total over next states. -/
  unitB : ∀ f p u, 𝔸.unit (𝔸.total (lS f) fun n => θ.B f n p u)
  /-- Each prior has non-negative entries. -/
  nonnegD : ∀ f s, 𝔸.nonneg (θ.D f s)
  /-- Each prior has unit total. -/
  unitD : ∀ f, 𝔸.unit (𝔸.total (lS f) (θ.D f))
  /-- Each habit that the model has has non-negative entries. -/
  nonnegE : ∀ f, hab f → ∀ u, 𝔸.nonneg (θ.E f u)
  /-- Each habit that the model has has unit total. -/
  unitE : ∀ f, hab f → 𝔸.unit (𝔸.total (lU f) (θ.E f))

section Models

variable (θ : Payload S O U 𝔸)

theorem satisfied_nonnegA (m : M) :
    (nonnegA S O U 𝔸.R m).Satisfied θ.toStructure ↔ ∀ o s, 𝔸.nonneg (θ.A m o s) :=
  ⟨fun h o s => h (fun i => match i with | none => o | some f => s f) trivial,
    fun h ρ _ => h (ρ none) fun f => ρ (some f)⟩

theorem satisfied_unitA (m : M) (lO : Listing (O m)) :
    (unitA S O U 𝔸.R m lO).Satisfied θ.toStructure ↔
      ∀ s, 𝔸.unit (𝔸.total lO fun o => θ.A m o s) := by
  have key : ∀ ρ : Val θ.toStructure fun f : F => FSort.state (M := M) f,
      (unitA S O U 𝔸.R m lO).concl.Realize θ.toStructure ρ ↔
        𝔸.unit (𝔸.total lO fun o => θ.A m o ρ) := fun ρ => by
    show 𝔸.unit ((tSum _).eval θ.toStructure ρ) ↔ _
    exact Iff.of_eq (congrArg 𝔸.unit
      ((eval_tSum θ ρ _).trans (congrArg 𝔸.sum List.map_map)))
  exact ⟨fun h s => (key s).1 (h s trivial), fun h ρ _ => (key ρ).2 (h ρ)⟩

theorem satisfied_nonnegB (f : F) :
    (nonnegB S O U 𝔸.R f).Satisfied θ.toStructure ↔ ∀ n p u, 𝔸.nonneg (θ.B f n p u) :=
  ⟨fun h n p u =>
      h (fun i => match i with | Three.fst => n | Three.snd => p | Three.thd => u) trivial,
    fun h ρ _ => h (ρ Three.fst) (ρ Three.snd) (ρ Three.thd)⟩

theorem satisfied_unitB (f : F) (lS : Listing (S f)) :
    (unitB S O U 𝔸.R f lS).Satisfied θ.toStructure ↔
      ∀ p u, 𝔸.unit (𝔸.total lS fun n => θ.B f n p u) := by
  have key : ∀ ρ : Val θ.toStructure (ctxSU (M := M) f),
      (unitB S O U 𝔸.R f lS).concl.Realize θ.toStructure ρ ↔
        𝔸.unit (𝔸.total lS fun n => θ.B f n (ρ Two.fst) (ρ Two.snd)) := fun ρ => by
    show 𝔸.unit ((tSum _).eval θ.toStructure ρ) ↔ _
    exact Iff.of_eq (congrArg 𝔸.unit
      ((eval_tSum θ ρ _).trans (congrArg 𝔸.sum List.map_map)))
  exact ⟨fun h p u =>
      (key fun i => match i with | Two.fst => p | Two.snd => u).1 (h _ trivial),
    fun h ρ _ => (key ρ).2 (h (ρ Two.fst) (ρ Two.snd))⟩

theorem satisfied_nonnegD (f : F) :
    (nonnegD S O U 𝔸.R f).Satisfied θ.toStructure ↔ ∀ s, 𝔸.nonneg (θ.D f s) :=
  ⟨fun h s => h (fun _ => s) trivial, fun h ρ _ => h (ρ ())⟩

theorem satisfied_unitD (f : F) (lS : Listing (S f)) :
    (unitD S O U 𝔸.R f lS).Satisfied θ.toStructure ↔ 𝔸.unit (𝔸.total lS (θ.D f)) := by
  have key : ∀ ρ : Val θ.toStructure (Empty.elim : Empty → FSort F M),
      (unitD S O U 𝔸.R f lS).concl.Realize θ.toStructure ρ ↔
        𝔸.unit (𝔸.total lS (θ.D f)) := fun ρ => by
    show 𝔸.unit ((tSum _).eval θ.toStructure ρ) ↔ _
    exact Iff.of_eq (congrArg 𝔸.unit
      ((eval_tSum θ ρ _).trans (congrArg 𝔸.sum List.map_map)))
  exact ⟨fun h => (key fun e => e.elim).1 (h _ trivial), fun h ρ _ => (key ρ).2 h⟩

theorem satisfied_nonnegE (f : F) :
    (nonnegE S O U 𝔸.R f).Satisfied θ.toStructure ↔ ∀ u, 𝔸.nonneg (θ.E f u) :=
  ⟨fun h u => h (fun _ => u) trivial, fun h ρ _ => h (ρ ())⟩

theorem satisfied_unitE (f : F) (lU : Listing (U f)) :
    (unitE S O U 𝔸.R f lU).Satisfied θ.toStructure ↔ 𝔸.unit (𝔸.total lU (θ.E f)) := by
  have key : ∀ ρ : Val θ.toStructure (Empty.elim : Empty → FSort F M),
      (unitE S O U 𝔸.R f lU).concl.Realize θ.toStructure ρ ↔
        𝔸.unit (𝔸.total lU (θ.E f)) := fun ρ => by
    show 𝔸.unit ((tSum _).eval θ.toStructure ρ) ↔ _
    exact Iff.of_eq (congrArg 𝔸.unit
      ((eval_tSum θ ρ _).trans (congrArg 𝔸.sum List.map_map)))
  exact ⟨fun h => (key fun e => e.elim).1 (h _ trivial), fun h ρ _ => (key ρ).2 h⟩

variable (lS : (f : F) → Listing (S f)) (lO : (m : M) → Listing (O m))
  (lU : (f : F) → Listing (U f)) (hab : F → Prop)

/-- A factorized tensor assignment over an arithmetic is a model of the stochastic theory
exactly when each of its probability tensors is a law in the sense of that arithmetic. -/
theorem model_stochTheory_iff :
    Model θ.toStructure (stochTheory S O U 𝔸.R lS lO lU hab) ↔
      θ.IsStochastic lS lO lU hab := by
  constructor
  · intro h
    exact
      { nonnegA := fun m => (satisfied_nonnegA θ m).1 (h _ (Or.inl ⟨m, Or.inl rfl⟩))
        unitA := fun m => (satisfied_unitA θ m (lO m)).1 (h _ (Or.inl ⟨m, Or.inr rfl⟩))
        nonnegB := fun f =>
          (satisfied_nonnegB θ f).1 (h _ (Or.inr (Or.inl ⟨f, Or.inl rfl⟩)))
        unitB := fun f =>
          (satisfied_unitB θ f (lS f)).1 (h _ (Or.inr (Or.inl ⟨f, Or.inr rfl⟩)))
        nonnegD := fun f =>
          (satisfied_nonnegD θ f).1 (h _ (Or.inr (Or.inr (Or.inl ⟨f, Or.inl rfl⟩))))
        unitD := fun f =>
          (satisfied_unitD θ f (lS f)).1 (h _ (Or.inr (Or.inr (Or.inl ⟨f, Or.inr rfl⟩))))
        nonnegE := fun f hf =>
          (satisfied_nonnegE θ f).1 (h _ (Or.inr (Or.inr (Or.inr ⟨f, hf, Or.inl rfl⟩))))
        unitE := fun f hf =>
          (satisfied_unitE θ f (lU f)).1
            (h _ (Or.inr (Or.inr (Or.inr ⟨f, hf, Or.inr rfl⟩)))) }
  · rintro h q (⟨m, rfl | rfl⟩ | ⟨f, rfl | rfl⟩ | ⟨f, rfl | rfl⟩ | ⟨f, hf, rfl | rfl⟩)
    · exact (satisfied_nonnegA θ m).2 (h.nonnegA m)
    · exact (satisfied_unitA θ m (lO m)).2 (h.unitA m)
    · exact (satisfied_nonnegB θ f).2 (h.nonnegB f)
    · exact (satisfied_unitB θ f (lS f)).2 (h.unitB f)
    · exact (satisfied_nonnegD θ f).2 (h.nonnegD f)
    · exact (satisfied_unitD θ f (lS f)).2 (h.unitD f)
    · exact (satisfied_nonnegE θ f).2 (h.nonnegE f hf)
    · exact (satisfied_unitE θ f (lU f)).2 (h.unitE f hf)

end Models

/-! ## The fixed theory -/

section Entries

variable (θ : Payload S O U 𝔸)

/-- `⊤ ⊢ t = c_r` in the empty context. -/
def entrySeq (t : Term (sig S O U 𝔸.R) (Empty.elim : Empty → FSort F M) .value) (r : 𝔸.R) :
    Sequent (sig S O U 𝔸.R) where
  V := Empty
  ctx := Empty.elim
  hyp := .top
  concl := .eq (s := FSort.value) t (tConst .value r)

/-- The entry sequents of a factorized tensor assignment, one for each entry of each
tensor. -/
def entries : Theory (sig S O U 𝔸.R) :=
  {q | (∃ m o s, q = entrySeq (tA m (tConst (.outcome m) o) fun f => tConst (.state f) (s f))
        (θ.A m o s)) ∨
    (∃ f n p u, q = entrySeq (tB f (tConst (.state f) n) (tConst (.state f) p)
        (tConst (.action f) u)) (θ.B f n p u)) ∨
    (∃ m o, q = entrySeq (tC m (tConst (.outcome m) o)) (θ.C m o)) ∨
    (∃ f s, q = entrySeq (tD f (tConst (.state f) s)) (θ.D f s)) ∨
    ∃ f u, q = entrySeq (tE f (tConst (.action f) u)) (θ.E f u)}

/-- The fixed theory of a factorized tensor assignment: the stochastic theory with every
entry fixed. -/
def fixTheory (lS : (f : F) → Listing (S f)) (lO : (m : M) → Listing (O m))
    (lU : (f : F) → Listing (U f)) (hab : F → Prop) : Theory (sig S O U 𝔸.R) :=
  stochTheory S O U 𝔸.R lS lO lU hab ∪ entries θ

theorem satisfied_entrySeq
    (t : Term (sig S O U 𝔸.R) (Empty.elim : Empty → FSort F M) .value) (r : 𝔸.R) :
    (entrySeq t r).Satisfied θ.toStructure ↔ t.eval θ.toStructure (fun e => e.elim) = r :=
  ⟨fun h => h (fun e => e.elim) trivial, fun h ρ _ => by
    have hρ : ρ = fun e => e.elim := funext fun e => e.elim
    subst hρ
    exact h⟩

/-- A factorized tensor assignment models the entry sequents of `θ₀` exactly when it is
`θ₀`. -/
theorem model_entries_iff (θ₀ : Payload S O U 𝔸) :
    Model θ.toStructure (entries θ₀) ↔ θ = θ₀ := by
  constructor
  · intro h
    refine Payload.ext (funext fun m => funext fun o => funext fun s => ?_)
      (funext fun f => funext fun n => funext fun p => funext fun u => ?_)
      (funext fun m => funext fun o => ?_) (funext fun f => funext fun s => ?_)
      (funext fun f => funext fun u => ?_)
    · exact (satisfied_entrySeq θ _ _).1 (h _ (Or.inl ⟨m, o, s, rfl⟩))
    · exact (satisfied_entrySeq θ _ _).1 (h _ (Or.inr (Or.inl ⟨f, n, p, u, rfl⟩)))
    · exact (satisfied_entrySeq θ _ _).1 (h _ (Or.inr (Or.inr (Or.inl ⟨m, o, rfl⟩))))
    · exact (satisfied_entrySeq θ _ _).1 (h _ (Or.inr (Or.inr (Or.inr (Or.inl ⟨f, s, rfl⟩)))))
    · exact (satisfied_entrySeq θ _ _).1 (h _ (Or.inr (Or.inr (Or.inr (Or.inr ⟨f, u, rfl⟩)))))
  · rintro rfl q
      (⟨m, o, s, rfl⟩ | ⟨f, n, p, u, rfl⟩ | ⟨m, o, rfl⟩ | ⟨f, s, rfl⟩ | ⟨f, u, rfl⟩) <;>
      exact (satisfied_entrySeq θ _ _).2 rfl

variable (lS : (f : F) → Listing (S f)) (lO : (m : M) → Listing (O m))
  (lU : (f : F) → Listing (U f)) (hab : F → Prop)

/-- The models of the fixed theory over the stated arithmetic: a factorized assignment
models `fixTheory θ₀` exactly when it is `θ₀` and `θ₀` is stochastic. -/
theorem model_fixTheory_iff (θ₀ : Payload S O U 𝔸) :
    Model θ.toStructure (fixTheory θ₀ lS lO lU hab) ↔
      θ = θ₀ ∧ θ₀.IsStochastic lS lO lU hab := by
  unfold fixTheory
  rw [model_union_iff, model_stochTheory_iff, model_entries_iff]
  exact ⟨fun ⟨h, e⟩ => ⟨e, e ▸ h⟩, fun ⟨e, h⟩ => ⟨e ▸ h, e⟩⟩

/-- `cor:unique`, first statement, for factorized models: the fixed theory of a stochastic
assignment has exactly one model over the stated arithmetic. -/
theorem existsUnique_model_fixTheory (θ₀ : Payload S O U 𝔸)
    (h : θ₀.IsStochastic lS lO lU hab) :
    ∃! θ : Payload S O U 𝔸, Model θ.toStructure (fixTheory θ₀ lS lO lU hab) :=
  ⟨θ₀, (model_fixTheory_iff θ₀ lS lO lU hab θ₀).2 ⟨rfl, h⟩,
    fun θ hθ => ((model_fixTheory_iff θ lS lO lU hab θ₀).1 hθ).1⟩

/-- The fixed theory of an assignment that fails a law sequent has no model over the stated
arithmetic. -/
theorem not_model_fixTheory (θ₀ : Payload S O U 𝔸) (h : ¬θ₀.IsStochastic lS lO lU hab) :
    ¬∃ θ : Payload S O U 𝔸, Model θ.toStructure (fixTheory θ₀ lS lO lU hab) :=
  fun ⟨θ, hθ⟩ => h ((model_fixTheory_iff θ lS lO lU hab θ₀).1 hθ).2

end Entries

/-! ## The shape of a file -/

section File

variable {X : M → Type} (π : (m : M) → ((f : F) → S f) → X m)

/-- A likelihood that a file gives over part of the state, read in the layout.  `π m` sends
a joint state to the part that the likelihood of `m` is indexed by, for example its
restriction to the factors joined to that tensor. -/
def liftA (A' : (m : M) → O m → X m → 𝔸.R) : (m : M) → O m → ((f : F) → S f) → 𝔸.R :=
  fun m o s => A' m o (π m s)

/-- The restriction of a joint state to the factors that satisfy `J`. -/
def restrict (J : F → Prop) (s : (f : F) → S f) : (f : { f // J f }) → S f.1 :=
  fun f => s f.1

/-- When every factor has a state, every state of the chosen factors extends to a joint
state. -/
theorem restrict_surjective [∀ f, Nonempty (S f)] (J : F → Prop) :
    Function.Surjective (restrict (S := S) J) := by
  classical
  intro x
  refine ⟨fun f => if h : J f then x ⟨f, h⟩ else Classical.arbitrary (S f), ?_⟩
  funext f
  show (if h : J f.1 then x ⟨f.1, h⟩ else Classical.arbitrary (S f.1)) = x f
  split
  · rfl
  · next h => exact absurd f.2 h

/-- A file's shape as a model of the layout.  Take a tensor assignment whose likelihoods are
given over part of the state, through projections `π m` that are onto.  It is a model of
the layout's stochastic theory exactly when each likelihood is a law for each value of the
part it is indexed by, and the transitions, the priors and the habits the model has are
laws.  A transition without an action axis is the case `U f = Unit`, and a factor without
a habit is the case `¬ hab f`. -/
theorem model_stochTheory_liftA_iff (hπ : ∀ m, Function.Surjective (π m))
    (A' : (m : M) → O m → X m → 𝔸.R) (B : (f : F) → S f → S f → U f → 𝔸.R)
    (C : (m : M) → O m → 𝔸.R) (D : (f : F) → S f → 𝔸.R) (E : (f : F) → U f → 𝔸.R)
    (lS : (f : F) → Listing (S f)) (lO : (m : M) → Listing (O m))
    (lU : (f : F) → Listing (U f)) (hab : F → Prop) :
    Model (Payload.toStructure (𝔸 := 𝔸) ⟨liftA π A', B, C, D, E⟩)
        (stochTheory S O U 𝔸.R lS lO lU hab) ↔
      (∀ m o x, 𝔸.nonneg (A' m o x)) ∧
      (∀ m x, 𝔸.unit (𝔸.total (lO m) fun o => A' m o x)) ∧
      (∀ f n p u, 𝔸.nonneg (B f n p u)) ∧
      (∀ f p u, 𝔸.unit (𝔸.total (lS f) fun n => B f n p u)) ∧
      (∀ f s, 𝔸.nonneg (D f s)) ∧
      (∀ f, 𝔸.unit (𝔸.total (lS f) (D f))) ∧
      (∀ f, hab f → ∀ u, 𝔸.nonneg (E f u)) ∧
      ∀ f, hab f → 𝔸.unit (𝔸.total (lU f) (E f)) := by
  rw [model_stochTheory_iff]
  constructor
  · intro h
    refine ⟨fun m o x => ?_, fun m x => ?_, h.nonnegB, h.unitB, h.nonnegD, h.unitD, h.nonnegE,
      h.unitE⟩
    · obtain ⟨s, rfl⟩ := hπ m x
      exact h.nonnegA m o s
    · obtain ⟨s, rfl⟩ := hπ m x
      exact h.unitA m s
  · rintro ⟨h1, h2, h3, h4, h5, h6, h7, h8⟩
    exact ⟨fun m o s => h1 m o (π m s), fun m s => h2 m (π m s), h3, h4, h5, h6, h7, h8⟩

end File

end CategoricalGnn.ManySorted.Factorized
