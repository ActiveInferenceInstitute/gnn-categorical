module

public import CategoricalGnn.ManySorted
public import CategoricalGnn.Bridge
public import Mathlib.Algebra.BigOperators.Group.Finset.Basic

/-!
# The architecture, stochastic and fixed theories as coherent theories

`docs/manuscript/03_generative.md` defines three nested theories of a discrete generative
model over an arithmetic.  This file writes them as many-sorted coherent theories in the
sense of `ManySorted.lean` and determines their models over a fixed arithmetic.

* `genSig`: sorts for hidden states, outcomes, actions and values; the operations of
  arithmetic; one operation for each tensor `A[o, s]`, `B[s', s, u]`, `C[o]`, `D[s]`,
  `E[u]`; the predicates `nonneg` and `unit`.  `sig` adds a constant for every index and
  every value.
* `Payload.toStructure`: a tensor assignment over an arithmetic, as a structure in which
  every constant denotes itself.  These are the models "over the stated arithmetic".
* `Listing`: an index set with its elements in a chosen order.  `Listing.fin n` is the
  index order on `Fin n`.
* `archTheory`, `stochTheory`, `fixTheory`: the three theories.  The law sequents are
  those of `eq:law`, with the unit sum over the constants of the law axis folded from the
  left in the order of the listing.
* `model_archTheory`, `model_stochTheory_iff`, `model_fixTheory_iff`: every assignment
  models the architecture theory; an assignment models the stochastic theory exactly when
  its probability tensors are laws in the sense of the arithmetic; an assignment models
  `fixTheory θ` exactly when it is `θ` and `θ` is stochastic.
* `existsUnique_model_fixTheory`, `not_model_fixTheory`: the first statement of
  `cor:unique`.
* `isStochastic_rat_iff`, `model_stochTheory_rat_iff_payload`: over the rationals, the
  models of the stochastic theory are the payloads that meet the `A`, `B`, `D` and `E`
  payload fields of FEP_Formal's `DiscreteConforms`.

Here constants are interpreted as themselves.  `HardCoded.lean` adds the hard coding of the
index sets and of a finite arithmetic and treats models on arbitrary carriers,
`EvaluationTranslation.lean` states the evaluation translation, and `Factorized.lean`
states the stochastic and fixed theories for families of state factors and modalities.
-/

@[expose] public section

namespace CategoricalGnn.ManySorted.Generative

open CategoricalGnn.ManySorted

/-! ## Signature -/

/-- The sorts: hidden states, outcomes, actions and values. -/
inductive GSort
  | state | outcome | action | value

/-- The operations: those of arithmetic and one for each tensor. -/
inductive GOp
  | add | mul | zero | one | A | B | C | D | E

/-- The predicates of arithmetic. -/
inductive GPred
  | nonneg | unit

/-- Two argument positions. -/
inductive Two
  | fst | snd

/-- Three argument positions. -/
inductive Three
  | fst | snd | thd

/-- The argument positions of each operation. -/
def gArity : GOp → Type
  | .add => Two
  | .mul => Two
  | .zero => Empty
  | .one => Empty
  | .A => Two
  | .B => Three
  | .C => Unit
  | .D => Unit
  | .E => Unit

/-- The sort of each argument: `A[o, s]`, `B[s', s, u]`, `C[o]`, `D[s]`, `E[u]`. -/
def gDom : (f : GOp) → gArity f → GSort
  | .add, _ => .value
  | .mul, _ => .value
  | .zero, _ => .value
  | .one, _ => .value
  | .A, Two.fst => .outcome
  | .A, Two.snd => .state
  | .B, Three.fst => .state
  | .B, Three.snd => .state
  | .B, Three.thd => .action
  | .C, _ => .outcome
  | .D, _ => .state
  | .E, _ => .action

/-- The signature of a discrete generative model over an arithmetic. -/
@[reducible] def genSig : Signature where
  Sorts := GSort
  Ops := GOp
  arity := gArity
  dom := gDom
  cod _ := .value
  Preds := GPred
  predArity _ := Unit
  predDom _ _ := .value

/-- The carrier of each sort, for index types `S`, `O`, `U` and values `R`. -/
def gCarrier (S O U R : Type) : GSort → Type
  | .state => S
  | .outcome => O
  | .action => U
  | .value => R

/-- The signature with a constant for every index and every value. -/
abbrev sig (S O U R : Type) : Signature :=
  genSig.withConstants (gCarrier S O U R)

/-! ## Arithmetics and tensor assignments -/

/-- An arithmetic: a structure for the signature of arithmetic (`def:arithmetic`). -/
structure Arithmetic where
  /-- The values. -/
  R : Type
  /-- Addition. -/
  add : R → R → R
  /-- Multiplication. -/
  mul : R → R → R
  /-- Zero. -/
  zero : R
  /-- One. -/
  one : R
  /-- The values accepted as non-negative. -/
  nonneg : R → Prop
  /-- The values accepted as a total probability of one. -/
  unit : R → Prop

/-- The sum of a list folded from the left: `((a₀ + a₁) + a₂) + …`, and zero for the
empty list. -/
def Arithmetic.sum (𝔸 : Arithmetic) : List 𝔸.R → 𝔸.R
  | [] => 𝔸.zero
  | a :: l => l.foldl 𝔸.add a

/-- A listing of an index set: every element exactly once, in a chosen order.  The order
is the order in which sums over the set are folded. -/
structure Listing (I : Type) where
  /-- The elements in order. -/
  list : List I
  /-- No element is repeated. -/
  nodup : list.Nodup
  /-- Every element occurs. -/
  complete : ∀ i, i ∈ list

/-- The index order on `Fin n`: `0, 1, …, n - 1`. -/
def Listing.fin (n : ℕ) : Listing (Fin n) where
  list := List.finRange n
  nodup := List.nodup_finRange n
  complete := List.mem_finRange

/-- The sum of a family over a listed index set is the finite sum, in any commutative
monoid. -/
theorem Listing.sum_map {I M : Type} [AddCommMonoid M] [Fintype I] (l : Listing I)
    (f : I → M) : (l.list.map f).sum = ∑ i, f i := by
  have h : (⟨l.list, Multiset.coe_nodup.2 l.nodup⟩ : Finset I) = Finset.univ :=
    Finset.eq_univ_of_forall fun i => l.complete i
  rw [← h]
  exact (Multiset.sum_coe _).symm

/-- The sum of a family folded from the left in the order of a listing. -/
def Arithmetic.total (𝔸 : Arithmetic) {I : Type} (l : Listing I) (f : I → 𝔸.R) : 𝔸.R :=
  𝔸.sum (l.list.map f)

/-- A tensor assignment over an arithmetic. -/
@[ext] structure Payload (S O U : Type) (𝔸 : Arithmetic) where
  /-- The likelihood `A[o, s]`. -/
  A : O → S → 𝔸.R
  /-- The transition `B[s', s, u]`. -/
  B : S → S → U → 𝔸.R
  /-- The preferences `C[o]`. -/
  C : O → 𝔸.R
  /-- The initial law `D[s]`. -/
  D : S → 𝔸.R
  /-- The habit `E[u]`. -/
  E : U → 𝔸.R

variable {S O U : Type} {𝔸 : Arithmetic}

/-- The interpretation of each operation by a tensor assignment. -/
def Payload.fn (θ : Payload S O U 𝔸) :
    (f : GOp) → ((i : gArity f) → gCarrier S O U 𝔸.R (gDom f i)) → 𝔸.R
  | .add, x => 𝔸.add (x Two.fst) (x Two.snd)
  | .mul, x => 𝔸.mul (x Two.fst) (x Two.snd)
  | .zero, _ => 𝔸.zero
  | .one, _ => 𝔸.one
  | .A, x => θ.A (x Two.fst) (x Two.snd)
  | .B, x => θ.B (x Three.fst) (x Three.snd) (x Three.thd)
  | .C, x => θ.C (x ())
  | .D, x => θ.D (x ())
  | .E, x => θ.E (x ())

/-- A tensor assignment as a structure for the signature without constants. -/
@[reducible] def Payload.baseStructure (θ : Payload S O U 𝔸) : Structure genSig where
  carrier := gCarrier S O U 𝔸.R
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

variable {R : Type} {V : Type} {σ : V → GSort}

/-- A variable of a context, as a term over the signature with constants. -/
def tVar (σ : V → GSort) (x : V) : Term (sig S O U R) σ (σ x) :=
  Term.var x

/-- The constant for an index or a value. -/
def tConst (s : GSort) (a : gCarrier S O U R s) : Term (sig S O U R) σ s :=
  Term.const (L := genSig) a

/-- The sum of two value terms. -/
def tAdd (t u : Term (sig S O U R) σ .value) : Term (sig S O U R) σ .value :=
  Term.app (L := sig S O U R) (Sum.inl GOp.add) fun (i : Two) =>
    match i with
    | Two.fst => t
    | Two.snd => u

/-- The product of two value terms. -/
def tMul (t u : Term (sig S O U R) σ .value) : Term (sig S O U R) σ .value :=
  Term.app (L := sig S O U R) (Sum.inl GOp.mul) fun (i : Two) =>
    match i with
    | Two.fst => t
    | Two.snd => u

/-- The zero term. -/
def tZero : Term (sig S O U R) σ .value :=
  Term.app (L := sig S O U R) (Sum.inl GOp.zero) fun (i : Empty) => i.elim

/-- The one term. -/
def tOne : Term (sig S O U R) σ .value :=
  Term.app (L := sig S O U R) (Sum.inl GOp.one) fun (i : Empty) => i.elim

/-- The sum of a list of value terms folded from the left. -/
def tSum : List (Term (sig S O U R) σ .value) → Term (sig S O U R) σ .value
  | [] => tZero
  | t :: l => l.foldl tAdd t

/-- The entry term `A(o, s)`. -/
def tA (o : Term (sig S O U R) σ .outcome) (s : Term (sig S O U R) σ .state) :
    Term (sig S O U R) σ .value :=
  Term.app (L := sig S O U R) (Sum.inl GOp.A) fun (i : Two) =>
    match i with
    | Two.fst => o
    | Two.snd => s

/-- The entry term `B(s', s, u)`. -/
def tB (n p : Term (sig S O U R) σ .state) (u : Term (sig S O U R) σ .action) :
    Term (sig S O U R) σ .value :=
  Term.app (L := sig S O U R) (Sum.inl GOp.B) fun (i : Three) =>
    match i with
    | Three.fst => n
    | Three.snd => p
    | Three.thd => u

/-- The entry term `C(o)`. -/
def tC (o : Term (sig S O U R) σ .outcome) : Term (sig S O U R) σ .value :=
  Term.app (L := sig S O U R) (Sum.inl GOp.C) fun (_ : Unit) => o

/-- The entry term `D(s)`. -/
def tD (s : Term (sig S O U R) σ .state) : Term (sig S O U R) σ .value :=
  Term.app (L := sig S O U R) (Sum.inl GOp.D) fun (_ : Unit) => s

/-- The entry term `E(u)`. -/
def tE (u : Term (sig S O U R) σ .action) : Term (sig S O U R) σ .value :=
  Term.app (L := sig S O U R) (Sum.inl GOp.E) fun (_ : Unit) => u

/-- The formula `nonneg(t)`. -/
def fNonneg (t : Term (sig S O U R) σ .value) : Formula (sig S O U R) σ :=
  .rel (L := sig S O U R) GPred.nonneg fun (_ : Unit) => t

/-- The formula `unit(t)`. -/
def fUnit (t : Term (sig S O U R) σ .value) : Formula (sig S O U R) σ :=
  .rel (L := sig S O U R) GPred.unit fun (_ : Unit) => t

end Terms

section Eval

variable (θ : Payload S O U 𝔸) {V : Type} {σ : V → GSort} (ρ : Val θ.toStructure σ)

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

/-! ## The three theories -/

section Theories

variable (S O U) (R : Type) (lS : Listing S) (lO : Listing O) (lU : Listing U)

/-- The context with an outcome and a state. -/
def ctxOS : Two → GSort
  | .fst => .outcome
  | .snd => .state

/-- The context with a next state, a previous state and an action. -/
def ctxSSU : Three → GSort
  | .fst => .state
  | .snd => .state
  | .thd => .action

/-- The context with a previous state and an action. -/
def ctxSU : Two → GSort
  | .fst => .state
  | .snd => .action

/-- `⊤ ⊢_{o,s} nonneg(A(o, s))`. -/
def nonnegA : Sequent (sig S O U R) where
  V := Two
  ctx := ctxOS
  hyp := .top
  concl := fNonneg (tA (tVar ctxOS Two.fst) (tVar ctxOS Two.snd))

/-- `⊤ ⊢_s unit(A(o₁, s) + … + A(oₙ, s))`. -/
def unitA : Sequent (sig S O U R) where
  V := Unit
  ctx _ := .state
  hyp := .top
  concl := fUnit (tSum (lO.list.map fun o =>
    tA (tConst .outcome o) (tVar (fun _ : Unit => GSort.state) ())))

/-- `⊤ ⊢_{s',s,u} nonneg(B(s', s, u))`. -/
def nonnegB : Sequent (sig S O U R) where
  V := Three
  ctx := ctxSSU
  hyp := .top
  concl := fNonneg (tB (tVar ctxSSU Three.fst) (tVar ctxSSU Three.snd)
    (tVar ctxSSU Three.thd))

/-- `⊤ ⊢_{s,u} unit(B(s₁, s, u) + … + B(sₙ, s, u))`. -/
def unitB : Sequent (sig S O U R) where
  V := Two
  ctx := ctxSU
  hyp := .top
  concl := fUnit (tSum (lS.list.map fun n =>
    tB (tConst .state n) (tVar ctxSU Two.fst)
      (tVar ctxSU Two.snd)))

/-- `⊤ ⊢_s nonneg(D(s))`. -/
def nonnegD : Sequent (sig S O U R) where
  V := Unit
  ctx _ := .state
  hyp := .top
  concl := fNonneg (tD (tVar (fun _ : Unit => GSort.state) ()))

/-- `⊤ ⊢ unit(D(s₁) + … + D(sₙ))`. -/
def unitD : Sequent (sig S O U R) where
  V := Empty
  ctx := Empty.elim
  hyp := .top
  concl := fUnit (tSum (lS.list.map fun s =>
    tD (tConst .state s)))

/-- `⊤ ⊢_u nonneg(E(u))`. -/
def nonnegE : Sequent (sig S O U R) where
  V := Unit
  ctx _ := .action
  hyp := .top
  concl := fNonneg (tE (tVar (fun _ : Unit => GSort.action) ()))

/-- `⊤ ⊢ unit(E(u₁) + … + E(uₙ))`. -/
def unitE : Sequent (sig S O U R) where
  V := Empty
  ctx := Empty.elim
  hyp := .top
  concl := fUnit (tSum (lU.list.map fun u =>
    tE (tConst .action u)))

/-- The architecture theory over the stated arithmetic: the tensor operations with no
sequents about them. -/
def archTheory : Theory (sig S O U R) :=
  ∅

/-- The stochastic theory: a non-negativity sequent and a unit sequent for each of the
probability tensors `A`, `B`, `D` and `E` (`eq:law`), each unit sum folded from the left in
the order of the listing of its law axis.  `C` is unconstrained. -/
def stochTheory : Theory (sig S O U R) :=
  {nonnegA S O U R, unitA S O U R lO, nonnegB S O U R, unitB S O U R lS, nonnegD S O U R,
    unitD S O U R lS, nonnegE S O U R, unitE S O U R lU}

end Theories

section Entries

variable (lS : Listing S) (lO : Listing O) (lU : Listing U) (θ : Payload S O U 𝔸)

omit lS lO lU θ in
/-- `⊤ ⊢ t = c_r` in the empty context. -/
def entrySeq (t : Term (sig S O U 𝔸.R) Empty.elim .value) (r : 𝔸.R) :
    Sequent (sig S O U 𝔸.R) where
  V := Empty
  ctx := Empty.elim
  hyp := .top
  concl := .eq (s := GSort.value) t (tConst .value r)

omit lS lO lU in
/-- The entry sequents of a tensor assignment: `⊤ ⊢ A(c_o, c_s) = c_{θ_A(o, s)}` and its
analogs, one for each entry of each tensor. -/
def entries : Theory (sig S O U 𝔸.R) :=
  {q | (∃ o s, q = entrySeq (tA (tConst .outcome o)
        (tConst .state s)) (θ.A o s)) ∨
    (∃ n p u, q = entrySeq (tB (tConst .state n)
        (tConst .state p) (tConst .action u)) (θ.B n p u)) ∨
    (∃ o, q = entrySeq (tC (tConst .outcome o)) (θ.C o)) ∨
    (∃ s, q = entrySeq (tD (tConst .state s)) (θ.D s)) ∨
    ∃ u, q = entrySeq (tE (tConst .action u)) (θ.E u)}

/-- The fixed theory of a tensor assignment: the stochastic theory with every entry
fixed. -/
def fixTheory : Theory (sig S O U 𝔸.R) :=
  stochTheory S O U 𝔸.R lS lO lU ∪ entries θ

end Entries

/-! ## Models over the stated arithmetic -/

/-- The probability tensors of an assignment are laws in the sense of the arithmetic:
entries are non-negative and each total along the law axis is a unit. -/
structure Payload.IsStochastic (lS : Listing S) (lO : Listing O) (lU : Listing U)
    (θ : Payload S O U 𝔸) : Prop where
  /-- The likelihood has non-negative entries. -/
  nonnegA : ∀ o s, 𝔸.nonneg (θ.A o s)
  /-- Each column of the likelihood has unit total. -/
  unitA : ∀ s, 𝔸.unit (𝔸.total lO fun o => θ.A o s)
  /-- The transition has non-negative entries. -/
  nonnegB : ∀ n p u, 𝔸.nonneg (θ.B n p u)
  /-- Each column of each action slice of the transition has unit total. -/
  unitB : ∀ p u, 𝔸.unit (𝔸.total lS fun n => θ.B n p u)
  /-- The initial law has non-negative entries. -/
  nonnegD : ∀ s, 𝔸.nonneg (θ.D s)
  /-- The initial law has unit total. -/
  unitD : 𝔸.unit (𝔸.total lS θ.D)
  /-- The habit has non-negative entries. -/
  nonnegE : ∀ u, 𝔸.nonneg (θ.E u)
  /-- The habit has unit total. -/
  unitE : 𝔸.unit (𝔸.total lU θ.E)

section Models

variable (lS : Listing S) (lO : Listing O) (lU : Listing U) (θ : Payload S O U 𝔸)

omit lS lO lU in
/-- Every tensor assignment is a model of the architecture theory. -/
theorem model_archTheory : Model θ.toStructure (archTheory S O U 𝔸.R) :=
  model_empty _

omit lS lO lU in
theorem satisfied_nonnegA :
    (nonnegA S O U 𝔸.R).Satisfied θ.toStructure ↔ ∀ o s, 𝔸.nonneg (θ.A o s) :=
  ⟨fun h o s => h (fun i => match i with | Two.fst => o | Two.snd => s) trivial,
    fun h ρ _ => h (ρ Two.fst) (ρ Two.snd)⟩

omit lS lU in
theorem satisfied_unitA :
    (unitA S O U 𝔸.R lO).Satisfied θ.toStructure ↔
      ∀ s, 𝔸.unit (𝔸.total lO fun o => θ.A o s) := by
  have key : ∀ ρ : Val θ.toStructure fun _ : Unit => GSort.state,
      (unitA S O U 𝔸.R lO).concl.Realize θ.toStructure ρ ↔
        𝔸.unit (𝔸.total lO fun o => θ.A o (ρ ())) := fun ρ => by
    show 𝔸.unit ((tSum _).eval θ.toStructure ρ) ↔ _
    exact Iff.of_eq (congrArg 𝔸.unit
      ((eval_tSum θ ρ _).trans (congrArg 𝔸.sum List.map_map)))
  exact ⟨fun h s => (key fun _ => s).1 (h (fun _ => s) trivial), fun h ρ _ => (key ρ).2 (h (ρ ()))⟩

omit lS lO lU in
theorem satisfied_nonnegB :
    (nonnegB S O U 𝔸.R).Satisfied θ.toStructure ↔ ∀ n p u, 𝔸.nonneg (θ.B n p u) :=
  ⟨fun h n p u =>
      h (fun i => match i with | Three.fst => n | Three.snd => p | Three.thd => u) trivial,
    fun h ρ _ => h (ρ Three.fst) (ρ Three.snd) (ρ Three.thd)⟩

omit lO lU in
theorem satisfied_unitB :
    (unitB S O U 𝔸.R lS).Satisfied θ.toStructure ↔
      ∀ p u, 𝔸.unit (𝔸.total lS fun n => θ.B n p u) := by
  have key : ∀ ρ : Val θ.toStructure ctxSU,
      (unitB S O U 𝔸.R lS).concl.Realize θ.toStructure ρ ↔
        𝔸.unit (𝔸.total lS fun n => θ.B n (ρ Two.fst) (ρ Two.snd)) := fun ρ => by
    show 𝔸.unit ((tSum _).eval θ.toStructure ρ) ↔ _
    exact Iff.of_eq (congrArg 𝔸.unit
      ((eval_tSum θ ρ _).trans (congrArg 𝔸.sum List.map_map)))
  exact ⟨fun h p u =>
      (key fun i => match i with | Two.fst => p | Two.snd => u).1 (h _ trivial),
    fun h ρ _ => (key ρ).2 (h (ρ Two.fst) (ρ Two.snd))⟩

omit lS lO lU in
theorem satisfied_nonnegD :
    (nonnegD S O U 𝔸.R).Satisfied θ.toStructure ↔ ∀ s, 𝔸.nonneg (θ.D s) :=
  ⟨fun h s => h (fun _ => s) trivial, fun h ρ _ => h (ρ ())⟩

omit lO lU in
theorem satisfied_unitD :
    (unitD S O U 𝔸.R lS).Satisfied θ.toStructure ↔ 𝔸.unit (𝔸.total lS θ.D) := by
  have key : ∀ ρ : Val θ.toStructure Empty.elim,
      (unitD S O U 𝔸.R lS).concl.Realize θ.toStructure ρ ↔ 𝔸.unit (𝔸.total lS θ.D) := fun ρ => by
    show 𝔸.unit ((tSum _).eval θ.toStructure ρ) ↔ _
    exact Iff.of_eq (congrArg 𝔸.unit
      ((eval_tSum θ ρ _).trans (congrArg 𝔸.sum List.map_map)))
  exact ⟨fun h => (key fun e => e.elim).1 (h _ trivial), fun h ρ _ => (key ρ).2 h⟩

omit lS lO lU in
theorem satisfied_nonnegE :
    (nonnegE S O U 𝔸.R).Satisfied θ.toStructure ↔ ∀ u, 𝔸.nonneg (θ.E u) :=
  ⟨fun h u => h (fun _ => u) trivial, fun h ρ _ => h (ρ ())⟩

omit lS lO in
theorem satisfied_unitE :
    (unitE S O U 𝔸.R lU).Satisfied θ.toStructure ↔ 𝔸.unit (𝔸.total lU θ.E) := by
  have key : ∀ ρ : Val θ.toStructure Empty.elim,
      (unitE S O U 𝔸.R lU).concl.Realize θ.toStructure ρ ↔ 𝔸.unit (𝔸.total lU θ.E) := fun ρ => by
    show 𝔸.unit ((tSum _).eval θ.toStructure ρ) ↔ _
    exact Iff.of_eq (congrArg 𝔸.unit
      ((eval_tSum θ ρ _).trans (congrArg 𝔸.sum List.map_map)))
  exact ⟨fun h => (key fun e => e.elim).1 (h _ trivial), fun h ρ _ => (key ρ).2 h⟩

/-- A tensor assignment over an arithmetic is a model of the stochastic theory exactly
when its probability tensors are laws in the sense of that arithmetic. -/
theorem model_stochTheory_iff :
    Model θ.toStructure (stochTheory S O U 𝔸.R lS lO lU) ↔ θ.IsStochastic lS lO lU := by
  unfold stochTheory
  simp only [model_insert_iff, model_singleton_iff, satisfied_nonnegA, satisfied_unitA,
    satisfied_nonnegB, satisfied_unitB, satisfied_nonnegD, satisfied_unitD, satisfied_nonnegE,
    satisfied_unitE]
  exact ⟨fun ⟨h1, h2, h3, h4, h5, h6, h7, h8⟩ => ⟨h1, h2, h3, h4, h5, h6, h7, h8⟩,
    fun h => ⟨h.nonnegA, h.unitA, h.nonnegB, h.unitB, h.nonnegD, h.unitD, h.nonnegE, h.unitE⟩⟩

omit lS lO lU in
theorem satisfied_entrySeq (t : Term (sig S O U 𝔸.R) Empty.elim .value) (r : 𝔸.R) :
    (entrySeq t r).Satisfied θ.toStructure ↔ t.eval θ.toStructure (fun e => e.elim) = r :=
  ⟨fun h => h (fun e => e.elim) trivial, fun h ρ _ => by
    have hρ : ρ = fun e => e.elim := funext fun e => e.elim
    subst hρ
    exact h⟩

omit lS lO lU in
/-- A tensor assignment models the entry sequents of `θ₀` exactly when it is `θ₀`. -/
theorem model_entries_iff (θ₀ : Payload S O U 𝔸) :
    Model θ.toStructure (entries θ₀) ↔ θ = θ₀ := by
  constructor
  · intro h
    refine Payload.ext (funext fun o => funext fun s => ?_)
      (funext fun n => funext fun p => funext fun u => ?_) (funext fun o => ?_)
      (funext fun s => ?_) (funext fun u => ?_)
    · exact (satisfied_entrySeq θ _ _).1 (h _ (Or.inl ⟨o, s, rfl⟩))
    · exact (satisfied_entrySeq θ _ _).1 (h _ (Or.inr (Or.inl ⟨n, p, u, rfl⟩)))
    · exact (satisfied_entrySeq θ _ _).1 (h _ (Or.inr (Or.inr (Or.inl ⟨o, rfl⟩))))
    · exact (satisfied_entrySeq θ _ _).1 (h _ (Or.inr (Or.inr (Or.inr (Or.inl ⟨s, rfl⟩)))))
    · exact (satisfied_entrySeq θ _ _).1 (h _ (Or.inr (Or.inr (Or.inr (Or.inr ⟨u, rfl⟩)))))
  · rintro rfl q (⟨o, s, rfl⟩ | ⟨n, p, u, rfl⟩ | ⟨o, rfl⟩ | ⟨s, rfl⟩ | ⟨u, rfl⟩) <;>
      exact (satisfied_entrySeq θ _ _).2 rfl

/-- The models of the fixed theory over the stated arithmetic: an assignment models
`fixTheory θ₀` exactly when it is `θ₀` and `θ₀` is stochastic. -/
theorem model_fixTheory_iff (θ₀ : Payload S O U 𝔸) :
    Model θ.toStructure (fixTheory lS lO lU θ₀) ↔ θ = θ₀ ∧ θ₀.IsStochastic lS lO lU := by
  unfold fixTheory
  rw [model_union_iff, model_stochTheory_iff, model_entries_iff]
  exact ⟨fun ⟨h, e⟩ => ⟨e, e ▸ h⟩, fun ⟨e, h⟩ => ⟨e ▸ h, e⟩⟩

/-- `cor:unique`, first statement: if `θ₀` satisfies the law sequents then the fixed
theory has exactly one model over the stated arithmetic. -/
theorem existsUnique_model_fixTheory (θ₀ : Payload S O U 𝔸) (h : θ₀.IsStochastic lS lO lU) :
    ∃! θ : Payload S O U 𝔸, Model θ.toStructure (fixTheory lS lO lU θ₀) :=
  ⟨θ₀, (model_fixTheory_iff lS lO lU θ₀ θ₀).2 ⟨rfl, h⟩,
    fun θ hθ => ((model_fixTheory_iff lS lO lU θ θ₀).1 hθ).1⟩

/-- `cor:unique`, first statement: if `θ₀` fails a law sequent then the fixed theory has
no model over the stated arithmetic. -/
theorem not_model_fixTheory (θ₀ : Payload S O U 𝔸) (h : ¬θ₀.IsStochastic lS lO lU) :
    ¬∃ θ : Payload S O U 𝔸, Model θ.toStructure (fixTheory lS lO lU θ₀) :=
  fun ⟨θ, hθ⟩ => h ((model_fixTheory_iff lS lO lU θ θ₀).1 hθ).2

end Models

/-! ## The rationals and FEP_Formal -/

/-- The arithmetic of the rationals: `nonneg r` is `0 ≤ r` and `unit r` is `r = 1`. -/
def ratArith : Arithmetic where
  R := ℚ
  add := (· + ·)
  mul := (· * ·)
  zero := 0
  one := 1
  nonneg r := 0 ≤ r
  unit r := r = 1

/-- In an additive monoid the left fold of a list from `a` is `a` plus the sum of the
list. -/
theorem foldl_add_eq {M : Type} [AddMonoid M] (l : List M) :
    ∀ a : M, l.foldl (· + ·) a = a + l.sum := by
  induction l with
  | nil => intro a; simp
  | cons b l ih => intro a; simp [ih, add_assoc]

theorem ratArith_sum (l : List ℚ) : ratArith.sum l = l.sum := by
  cases l with
  | nil => rfl
  | cons a l => exact (foldl_add_eq l a).trans List.sum_cons.symm

/-- Over the rationals the left-folded total is the finite sum, for every listing. -/
theorem ratArith_total {I : Type} [Fintype I] (l : Listing I) (f : I → ℚ) :
    ratArith.total l f = ∑ i, f i :=
  (ratArith_sum _).trans (l.sum_map f)

variable [Fintype S] [Fintype O] [Fintype U] (lS : Listing S) (lO : Listing O) (lU : Listing U)

/-- Over the rationals, the law sequents say exactly that `A` and every action slice of `B`
are column-stochastic and `D` and `E` are laws. -/
theorem isStochastic_rat_iff (θ : Payload S O U ratArith) :
    θ.IsStochastic lS lO lU ↔ Stochastic θ.A θ.B θ.D θ.E := by
  constructor
  · intro h
    exact ⟨⟨h.nonnegA, fun s => (ratArith_total _ _).symm.trans (h.unitA s)⟩,
      fun u => ⟨fun n p => h.nonnegB n p u, fun p => (ratArith_total _ _).symm.trans (h.unitB p u)⟩,
      ⟨h.nonnegD, (ratArith_total _ _).symm.trans h.unitD⟩,
      ⟨h.nonnegE, (ratArith_total _ _).symm.trans h.unitE⟩⟩
  · intro h
    exact ⟨h.likelihood.nonneg, fun s => (ratArith_total _ _).trans (h.likelihood.sum_eq_one s),
      fun n p u => (h.transition u).nonneg n p,
      fun p u => (ratArith_total _ _).trans ((h.transition u).sum_eq_one p),
      h.initial.nonneg, (ratArith_total _ _).trans h.initial.sum_eq_one,
      h.habit.nonneg, (ratArith_total _ _).trans h.habit.sum_eq_one⟩

open FEP.GnnDenotation in
/-- A rational tensor assignment is a model of the stochastic theory, as a coherent theory,
exactly when its cast meets the `A`, `B`, `D` and `E` payload fields of FEP_Formal's
`DiscreteConforms`. -/
theorem model_stochTheory_rat_iff_payload (θ : Payload S O U ratArith) :
    Model θ.toStructure (stochTheory S O U ℚ lS lO lU) ↔
      (LikelihoodPayload (castPayload θ.A θ.B θ.C θ.D θ.E).aLikelihood ∧
        KernelPayload (castPayload θ.A θ.B θ.C θ.D θ.E).bTransition ∧
        VectorLaw (castPayload θ.A θ.B θ.C θ.D θ.E).dInitialState ∧
        VectorLaw (castPayload θ.A θ.B θ.C θ.D θ.E).eHabit) :=
  (model_stochTheory_iff lS lO lU θ).trans
    ((isStochastic_rat_iff lS lO lU θ).trans (stochastic_iff_payload θ.A θ.B θ.C θ.D θ.E))

end CategoricalGnn.ManySorted.Generative
