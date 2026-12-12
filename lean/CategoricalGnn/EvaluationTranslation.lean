module

public import CategoricalGnn.HardCoded
public import CategoricalGnn.Evaluation
public import CategoricalGnn.Counterexample

/-!
# The evaluation translation

`def:evaluation` and `prop:evaluation` of `docs/manuscript/03_generative.md`, stated about the
translation itself.

* `lawSig`, `lawTheory`: the signature and the law sequents of the theory of a law on
  outcomes: sorts for outcomes and values, the operations of arithmetic, one operation
  `p : O → R`, and the sequents `⊤ ⊢_o nonneg(p(o))` and `⊤ ⊢ unit(p(o₁) + … + p(oₙ))`.
* `evalTr`: the evaluation translation, a `Translation` in the sense of `ManySorted.lean`.
  It is the identity on the shared symbols and sends `p(o)` to the term
  `A(o, s₁) · D(s₁) + … + A(o, sₘ) · D(sₘ)` of `eq:evaluation`, folded from the left.
* `reduct_p`: first statement of `prop:evaluation`.  Over every arithmetic the reduct of a
  tensor assignment interprets `p` as the predicted outcome values computed with the left
  fold.
* `model_reduct_lawTheory_iff`: over every arithmetic, the reduct is a model of the law
  sequents exactly when the predicted values are a law in the sense of the arithmetic.
* `model_reduct_lawTheory`, `model_evalTr_lawTheory`: second statement of
  `prop:evaluation` over the stated arithmetic.  Over a commutative semiring whose `unit`
  holds exactly of `1` and whose non-negative elements contain zero and are closed under sums
  and products, the reduct of every model of the stochastic theory is a model of the law
  sequents; equivalently every such model satisfies the translated law sequents.
* `model_evalTr_lawTheory_of_model_stochHard`: the same on arbitrary carriers when the
  semiring is finite.  Every model of the stochastic theory with its hard coding satisfies
  the translated law sequents.

* `grid_model_stochTheory_reduct_not_model_lawTheory`: `rem:semiring`.  Over the grid
  arithmetic with halves there is a model of the stochastic theory whose evaluation reduct
  is not a model of the law sequents.

* `lawHard`, `model_evalTr_lawHard`: the hard coding of the theory of a law, and that every
  model of the architecture theory satisfies its translation.
* `evalTr_interpretation`: over a finite commutative semiring under the hypothesis above,
  every model of the stochastic theory on any carriers satisfies the translation of the
  whole theory of a law, so the evaluation translation is an interpretation.

The action of the reduct on homomorphisms is in `ManySorted.lean` (`reductHom`).
-/

@[expose] public section

namespace CategoricalGnn.ManySorted.Generative

open CategoricalGnn.ManySorted

/-! ## The theory of a law on outcomes -/

/-- The sorts of the theory of a law: outcomes and values. -/
inductive LSort
  | outcome | value

/-- The operations of the theory of a law: those of arithmetic and the law `p`. -/
inductive LOp
  | add | mul | zero | one | p

/-- The argument positions of each operation. -/
def lArity : LOp → Type
  | .add => Two
  | .mul => Two
  | .zero => Empty
  | .one => Empty
  | .p => Unit

/-- The sort of each argument: `p(o)` takes an outcome. -/
def lDom : (f : LOp) → lArity f → LSort
  | .add, _ => .value
  | .mul, _ => .value
  | .zero, _ => .value
  | .one, _ => .value
  | .p, _ => .outcome

/-- The signature of a law on outcomes over an arithmetic. -/
@[reducible] def lawSig : Signature where
  Sorts := LSort
  Ops := LOp
  arity := lArity
  dom := lDom
  cod _ := .value
  Preds := GPred
  predArity _ := Unit
  predDom _ _ := .value

/-- The carrier of each sort, for outcomes `O` and values `R`. -/
def lCarrier (O R : Type) : LSort → Type
  | .outcome => O
  | .value => R

/-- The signature of a law with a constant for every outcome and every value. -/
abbrev lsig (O R : Type) : Signature :=
  lawSig.withConstants (lCarrier O R)

section LawTerms

variable {O R : Type} {V : Type} {σ : V → LSort}

/-- The constant for an outcome or a value. -/
def lConst (s : LSort) (a : lCarrier O R s) : Term (lsig O R) σ s :=
  Term.const (L := lawSig) a

/-- The sum of two value terms. -/
def lAdd (t u : Term (lsig O R) σ .value) : Term (lsig O R) σ .value :=
  Term.app (L := lsig O R) (Sum.inl LOp.add) fun (i : Two) =>
    match i with
    | Two.fst => t
    | Two.snd => u

/-- The zero term. -/
def lZero : Term (lsig O R) σ .value :=
  Term.app (L := lsig O R) (Sum.inl LOp.zero) fun (i : Empty) => i.elim

/-- The sum of a list of value terms folded from the left. -/
def lSum : List (Term (lsig O R) σ .value) → Term (lsig O R) σ .value
  | [] => lZero
  | t :: l => l.foldl lAdd t

/-- The term `p(o)`. -/
def lP (o : Term (lsig O R) σ .outcome) : Term (lsig O R) σ .value :=
  Term.app (L := lsig O R) (Sum.inl LOp.p) fun (_ : Unit) => o

end LawTerms

section LawTheory

variable (O R : Type) (lO : Listing O)

/-- `⊤ ⊢_o nonneg(p(o))`. -/
def nonnegP : Sequent (lsig O R) where
  V := Unit
  ctx _ := .outcome
  hyp := .top
  concl := .rel (L := lsig O R) GPred.nonneg fun (_ : Unit) =>
    lP (Term.var () : Term (lsig O R) (fun _ : Unit => LSort.outcome) .outcome)

/-- `⊤ ⊢ unit(p(o₁) + … + p(oₙ))`. -/
def unitP : Sequent (lsig O R) where
  V := Empty
  ctx := Empty.elim
  hyp := .top
  concl := .rel (L := lsig O R) GPred.unit fun (_ : Unit) =>
    lSum (lO.list.map fun o => lP (lConst .outcome o))

/-- The law sequents of the theory of a law on outcomes (`eq:law` for `p`). -/
def lawTheory : Theory (lsig O R) :=
  {nonnegP O R, unitP O R lO}

end LawTheory

/-! ## The translation -/

/-- The translation of sorts: outcomes to outcomes and values to values. -/
def lSort : LSort → GSort
  | .outcome => .outcome
  | .value => .value

/-- An outcome or a value of the theory of a law, as an element of the generative
signature's carrier. -/
def lEmb (S O U R : Type) : (s : LSort) → lCarrier O R s → gCarrier S O U R (lSort s)
  | .outcome, a => a
  | .value, a => a

section Translation

variable {S O U : Type} (R : Type) (lS : Listing S)

/-- The term `A(o, s₁) · D(s₁) + … + A(o, sₘ) · D(sₘ)` of `eq:evaluation`, in the context
with one outcome variable. -/
def evalTerm {V : Type} {σ : V → GSort} (o : Term (sig S O U R) σ .outcome) :
    Term (sig S O U R) σ .value :=
  tSum (lS.list.map fun s => tMul (tA o (tConst .state s)) (tD (tConst .state s)))

/-- The evaluation translation `ι` of `def:evaluation`: the identity on the symbols shared
with the generative signature, and `p(o) ↦ A(o, s₁) · D(s₁) + … + A(o, sₘ) · D(sₘ)`. -/
def evalTr : Translation (lsig O R) (sig S O U R) where
  sort := lSort
  op f := match f with
    | .inl .add => tAdd (tVar _ Two.fst) (tVar _ Two.snd)
    | .inl .mul => tMul (tVar _ Two.fst) (tVar _ Two.snd)
    | .inl .zero => tZero
    | .inl .one => tOne
    | .inl .p => evalTerm R lS (tVar _ ())
    | .inr ⟨s, a⟩ => tConst (lSort s) (lEmb S O U R s a)
  pred p := match p with
    | .nonneg => fNonneg (tVar _ ())
    | .unit => fUnit (tVar _ ())

end Translation

/-! ## The reduct -/

section Reduct

variable {S O U : Type} {𝔸 : Arithmetic} (lS : Listing S) (lO : Listing O)
  (θ : Payload S O U 𝔸)

/-- The predicted outcome values `o ↦ A(o, s₁) · D(s₁) + … + A(o, sₘ) · D(sₘ)`, computed in
the arithmetic with the left fold. -/
def Payload.predict (o : O) : 𝔸.R :=
  𝔸.total lS fun s => 𝔸.mul (θ.A o s) (θ.D s)

/-- `prop:evaluation`, first statement: over every arithmetic, the reduct of a tensor
assignment along the evaluation translation interprets `p` as the predicted outcome
values. -/
theorem reduct_p (x : Unit → O) :
    ((evalTr 𝔸.R lS).reduct θ.toStructure).fn (.inl LOp.p) x = θ.predict lS (x ()) :=
  (eval_tSum θ (σ := fun _ : Unit => GSort.outcome) x _).trans (congrArg 𝔸.sum List.map_map)

theorem eval_foldl_lAdd {V : Type} {σ : V → LSort}
    (ρ : Val ((evalTr 𝔸.R lS).reduct θ.toStructure) σ)
    (l : List (Term (lsig O 𝔸.R) σ .value)) :
    ∀ t : Term (lsig O 𝔸.R) σ .value,
      (l.foldl lAdd t).eval ((evalTr 𝔸.R lS).reduct θ.toStructure) ρ =
        (l.map fun u => u.eval ((evalTr 𝔸.R lS).reduct θ.toStructure) ρ).foldl 𝔸.add
          (t.eval ((evalTr 𝔸.R lS).reduct θ.toStructure) ρ) := by
  induction l with
  | nil => intro t; rfl
  | cons u l ih => intro t; exact ih (lAdd t u)

/-- In the reduct, the left-folded sum of terms evaluates to the left-folded sum of their
values in the arithmetic. -/
theorem eval_lSum {V : Type} {σ : V → LSort}
    (ρ : Val ((evalTr 𝔸.R lS).reduct θ.toStructure) σ)
    (l : List (Term (lsig O 𝔸.R) σ .value)) :
    (lSum l).eval ((evalTr 𝔸.R lS).reduct θ.toStructure) ρ =
      𝔸.sum (l.map fun u => u.eval ((evalTr 𝔸.R lS).reduct θ.toStructure) ρ) := by
  cases l with
  | nil => rfl
  | cons t l => exact eval_foldl_lAdd lS θ ρ l t

theorem satisfied_nonnegP :
    (nonnegP O 𝔸.R).Satisfied ((evalTr 𝔸.R lS).reduct θ.toStructure) ↔
      ∀ o, 𝔸.nonneg (θ.predict lS o) := by
  have key : ∀ x : Unit → O,
      (nonnegP O 𝔸.R).concl.Realize ((evalTr 𝔸.R lS).reduct θ.toStructure) x ↔
        𝔸.nonneg (θ.predict lS (x ())) := fun x =>
    Iff.of_eq (congrArg 𝔸.nonneg (reduct_p lS θ x))
  exact ⟨fun h o => (key fun _ => o).1 (h (fun _ => o) trivial), fun h ρ _ => (key ρ).2 (h (ρ ()))⟩

theorem satisfied_unitP :
    (unitP O 𝔸.R lO).Satisfied ((evalTr 𝔸.R lS).reduct θ.toStructure) ↔
      𝔸.unit (𝔸.total lO (θ.predict lS)) := by
  have key : ∀ ρ : Val ((evalTr 𝔸.R lS).reduct θ.toStructure) (Empty.elim : Empty → LSort),
      (unitP O 𝔸.R lO).concl.Realize ((evalTr 𝔸.R lS).reduct θ.toStructure) ρ ↔
        𝔸.unit (𝔸.total lO (θ.predict lS)) := fun ρ => by
    show 𝔸.unit ((lSum _).eval ((evalTr 𝔸.R lS).reduct θ.toStructure) ρ) ↔ _
    refine Iff.of_eq (congrArg 𝔸.unit ((eval_lSum lS θ ρ _).trans (congrArg 𝔸.sum ?_)))
    exact List.map_map.trans (List.map_congr_left fun o _ => reduct_p lS θ fun _ => o)
  exact ⟨fun h => (key fun e => e.elim).1 (h _ trivial), fun h ρ _ => (key ρ).2 h⟩

/-- Over every arithmetic, the evaluation reduct of a tensor assignment is a model of the
law sequents exactly when the predicted values are non-negative with a unit total. -/
theorem model_reduct_lawTheory_iff :
    Model ((evalTr 𝔸.R lS).reduct θ.toStructure) (lawTheory O 𝔸.R lO) ↔
      (∀ o, 𝔸.nonneg (θ.predict lS o)) ∧ 𝔸.unit (𝔸.total lO (θ.predict lS)) := by
  unfold lawTheory
  rw [model_insert_iff, model_singleton_iff, satisfied_nonnegP, satisfied_unitP]

end Reduct

/-! ## Commutative semirings -/

/-- The arithmetic of a commutative semiring with a chosen notion of non-negative: `unit`
holds exactly of `1`. -/
@[reducible] def semiringArith (R : Type) [CommSemiring R] (nonneg : R → Prop) : Arithmetic where
  R := R
  add := (· + ·)
  mul := (· * ·)
  zero := 0
  one := 1
  nonneg := nonneg
  unit r := r = 1

section Semiring

variable {R : Type} [CommSemiring R] {nonneg : R → Prop}

theorem semiringArith_sum (l : List R) : (semiringArith R nonneg).sum l = l.sum := by
  cases l with
  | nil => rfl
  | cons a l => exact (foldl_add_eq l a).trans List.sum_cons.symm

/-- Over a commutative semiring the left-folded total is the finite sum, for every
listing. -/
theorem semiringArith_total {I : Type} [Fintype I] (l : Listing I) (f : I → R) :
    (semiringArith R nonneg).total l f = ∑ i, f i :=
  (semiringArith_sum _).trans (l.sum_map f)

variable {S O U : Type} [Fintype S] [Fintype O] (lS : Listing S) (lO : Listing O)
  (lU : Listing U)

/-- `prop:evaluation`, second statement, over the stated arithmetic: if the arithmetic is a
commutative semiring in which `unit` holds exactly of `1`, zero is non-negative, and sums and
products of non-negative elements are non-negative, then the evaluation reduct of every
model of the stochastic theory is a model of the law sequents. -/
theorem model_reduct_lawTheory (h0 : nonneg 0) (hadd : ∀ a b, nonneg a → nonneg b → nonneg (a + b))
    (hmul : ∀ a b, nonneg a → nonneg b → nonneg (a * b))
    (θ : Payload S O U (semiringArith R nonneg)) (hθ : θ.IsStochastic lS lO lU) :
    Model ((evalTr R lS).reduct θ.toStructure) (lawTheory O R lO) := by
  have hp : ∀ o, θ.predict lS o = ∑ s, θ.A o s * θ.D s := fun o => semiringArith_total lS _
  refine (model_reduct_lawTheory_iff lS lO θ).2 ⟨fun o => ?_, ?_⟩
  · show nonneg (θ.predict lS o)
    rw [hp]
    exact Finset.sum_induction _ nonneg hadd h0
      fun s _ => hmul _ _ (hθ.nonnegA o s) (hθ.nonnegD s)
  · show (semiringArith R nonneg).total lO (θ.predict lS) = 1
    rw [semiringArith_total]
    simp_rw [hp]
    exact sum_predict_eq_one (fun s => (semiringArith_total lO _).symm.trans (hθ.unitA s))
      ((semiringArith_total lS _).symm.trans hθ.unitD)

/-- `prop:evaluation`, second statement, as a statement about translated sequents: under the
same hypotheses every model of the stochastic theory over the stated arithmetic satisfies
the translations of the law sequents. -/
theorem model_evalTr_lawTheory (h0 : nonneg 0) (hadd : ∀ a b, nonneg a → nonneg b → nonneg (a + b))
    (hmul : ∀ a b, nonneg a → nonneg b → nonneg (a * b))
    (θ : Payload S O U (semiringArith R nonneg))
    (hθ : Model θ.toStructure (stochTheory S O U R lS lO lU)) :
    Model θ.toStructure ((evalTr R lS).theory (lawTheory O R lO)) :=
  ((evalTr R lS).satisfaction_theory _ _).2
    (model_reduct_lawTheory lS lO lU h0 hadd hmul θ ((model_stochTheory_iff lS lO lU θ).1 hθ))

/-- `prop:evaluation`, second statement, on arbitrary carriers: for a finite commutative
semiring under the same hypotheses, every model of the stochastic theory with its hard
coding satisfies the translations of the law sequents. -/
theorem model_evalTr_lawTheory_of_model_stochHard [Fintype U] [Fintype R] (h0 : nonneg 0)
    (hadd : ∀ a b, nonneg a → nonneg b → nonneg (a + b))
    (hmul : ∀ a b, nonneg a → nonneg b → nonneg (a * b))
    (N : Structure (sig S O U R))
    (hN : Model N (archHard S O U (semiringArith R nonneg) ∪ stochTheory S O U R lS lO lU)) :
    Model N ((evalTr R lS).theory (lawTheory O R lO)) := by
  obtain ⟨θ, ⟨e⟩, hθ⟩ := (model_stochHard_iff (𝔸 := semiringArith R nonneg) N lS lO lU).1 hN
  exact (e.model_iff _).1
    (model_evalTr_lawTheory lS lO lU h0 hadd hmul θ ((model_stochTheory_iff lS lO lU θ).2 hθ))

end Semiring

/-! ## The hard coding of the theory of a law -/

section LawHard

variable {S O U : Type} {𝔸 : Arithmetic}

/-- The operations of arithmetic in the signature of a law, as opposed to the law `p`. -/
def IsLawArith : LOp → Prop
  | .add => True
  | .mul => True
  | .zero => True
  | .one => True
  | .p => False

/-- The interpretation of each operation of the signature of a law: arithmetic, and the
zero function for `p`, whose values the hard coding does not mention. -/
def lawFn (O : Type) (𝔸 : Arithmetic) :
    (f : LOp) → ((i : lArity f) → lCarrier O 𝔸.R (lDom f i)) → 𝔸.R
  | .add, x => 𝔸.add (x Two.fst) (x Two.snd)
  | .mul, x => 𝔸.mul (x Two.fst) (x Two.snd)
  | .zero, _ => 𝔸.zero
  | .one, _ => 𝔸.one
  | .p, _ => 𝔸.zero

/-- The outcomes and the arithmetic as a structure for the signature of a law. -/
@[reducible] def lawBase (O : Type) (𝔸 : Arithmetic) : Structure lawSig where
  carrier := lCarrier O 𝔸.R
  fn := lawFn O 𝔸
  rel p x := match p with
    | .nonneg => 𝔸.nonneg (x ())
    | .unit => 𝔸.unit (x ())

/-- The carriers of a law structure are finite when the outcomes and the values are. -/
instance lCarrierFintype {R : Type} [Fintype O] [Fintype R] :
    (s : LSort) → Fintype (lCarrier O R s)
  | .outcome => inferInstanceAs (Fintype O)
  | .value => inferInstanceAs (Fintype R)

/-- The hard coding in the theory of a law: closure and distinctness for outcomes and
values, a table row for every operation of arithmetic and a row for every predicate.  With
`lawTheory` it is the theory of a law of `def:evaluation`. -/
noncomputable def lawHard (O : Type) (𝔸 : Arithmetic) [Fintype O] [Fintype 𝔸.R] :
    Theory (lsig O 𝔸.R) :=
  hardCodingTheoryOn (lawBase O 𝔸) IsLawArith

variable (lS : Listing S) (N : Structure (sig S O U 𝔸.R))

/-- In the reduct along the evaluation translation, the constant of an outcome or a value
is the constant the structure already has for it. -/
theorem reduct_const (s : LSort) (a : lCarrier O 𝔸.R s) :
    ((evalTr 𝔸.R lS).reduct N).const s a = N.const (lSort s) (lEmb S O U 𝔸.R s a) :=
  Term.eval_const N _ _

variable [Fintype S] [Fintype O] [Fintype U] [Fintype 𝔸.R]

/-- The evaluation translation sends the hard coding of the theory of a law to consequences
of the architecture theory: every model of the architecture theory, on any carriers,
satisfies the translation of every hard-coding sequent of the theory of a law. -/
theorem model_evalTr_lawHard (hN : Model N (archHard S O U 𝔸)) :
    Model N ((evalTr 𝔸.R lS).theory (lawHard O 𝔸)) := by
  obtain ⟨hc, hd, ht, hp⟩ :=
    (model_hardCodingTheoryOn_iff (M := (Payload.zero S O U 𝔸).baseStructure) N IsArith).1 hN
  refine ((evalTr 𝔸.R lS).satisfaction_theory N _).2 ?_
  refine (model_hardCodingTheoryOn_iff (M := lawBase O 𝔸) _ IsLawArith).2
    ⟨fun s y => ?_, fun s a b hab => ?_, fun f hf x => ?_, fun p x => ?_⟩
  · cases s with
    | outcome =>
      obtain ⟨a, ha⟩ := hc GSort.outcome y
      exact ⟨a, ha.trans (reduct_const lS N LSort.outcome a).symm⟩
    | value =>
      obtain ⟨a, ha⟩ := hc GSort.value y
      exact ⟨a, ha.trans (reduct_const lS N LSort.value a).symm⟩
  · have h := (reduct_const lS N s a).symm.trans (hab.trans (reduct_const lS N s b))
    cases s with
    | outcome => exact hd GSort.outcome h
    | value => exact hd GSort.value h
  · cases f with
    | add =>
      refine Eq.trans (congrArg (N.fn (Sum.inl GOp.add)) (funext fun i => ?_))
        ((ht GOp.add trivial x).trans (reduct_const lS N LSort.value _).symm)
      cases i <;> exact reduct_const lS N LSort.value _
    | mul =>
      refine Eq.trans (congrArg (N.fn (Sum.inl GOp.mul)) (funext fun i => ?_))
        ((ht GOp.mul trivial x).trans (reduct_const lS N LSort.value _).symm)
      cases i <;> exact reduct_const lS N LSort.value _
    | zero =>
      refine Eq.trans (congrArg (N.fn (Sum.inl GOp.zero)) (funext fun i => i.elim))
        ((ht GOp.zero trivial x).trans (reduct_const lS N LSort.value _).symm)
    | one =>
      refine Eq.trans (congrArg (N.fn (Sum.inl GOp.one)) (funext fun i => i.elim))
        ((ht GOp.one trivial x).trans (reduct_const lS N LSort.value _).symm)
    | p => exact hf.elim
  · cases p with
    | nonneg =>
      exact (Iff.of_eq (congrArg (N.rel GPred.nonneg)
        (funext fun _ => reduct_const lS N LSort.value (x ())))).trans (hp GPred.nonneg x)
    | unit =>
      exact (Iff.of_eq (congrArg (N.rel GPred.unit)
        (funext fun _ => reduct_const lS N LSort.value (x ())))).trans (hp GPred.unit x)

end LawHard

/-! ## The evaluation translation is an interpretation -/

section Interpretation

variable {S O U R : Type} [CommSemiring R] {nonneg : R → Prop} [Fintype S] [Fintype O]
  [Fintype U] [Fintype R] (lS : Listing S) (lO : Listing O) (lU : Listing U)

/-- `prop:evaluation`, second statement, with the hard coding included.  Over a finite
commutative semiring in which `unit` holds exactly of `1`, zero is non-negative and
non-negative elements are closed under sums and products, every model of the hard-coded
stochastic theory `archHard ∪ stochTheory`, on any carriers, satisfies the translation of
every sequent of the theory of a law: its hard-coding sequents and its law sequents.  This
is the statement about set-valued models; derivability of the translated sequents is not
stated. -/
theorem evalTr_interpretation (h0 : nonneg 0)
    (hadd : ∀ a b, nonneg a → nonneg b → nonneg (a + b))
    (hmul : ∀ a b, nonneg a → nonneg b → nonneg (a * b))
    (N : Structure (sig S O U R))
    (hN : Model N (archHard S O U (semiringArith R nonneg) ∪ stochTheory S O U R lS lO lU)) :
    Model N ((evalTr R lS).theory (lawHard O (semiringArith R nonneg) ∪ lawTheory O R lO)) := by
  have hard := model_evalTr_lawHard (𝔸 := semiringArith R nonneg) lS N
    ((model_union_iff _ _ _).1 hN).1
  have laws := model_evalTr_lawTheory_of_model_stochHard lS lO lU h0 hadd hmul N hN
  exact ((evalTr R lS).satisfaction_theory N _).2 ((model_union_iff _ _ _).2
    ⟨((evalTr R lS).satisfaction_theory N _).1 hard,
      ((evalTr R lS).satisfaction_theory N _).1 laws⟩)

end Interpretation

/-! ## The grid arithmetic: the hypothesis is needed -/

section Grid

open CategoricalGnn.Grid

/-- The grid arithmetic with halves and an overflow element (`Counterexample.lean`). -/
def gridArith : Arithmetic where
  R := G
  add := Grid.add
  mul := Grid.mul
  zero := G.zero
  one := G.one
  nonneg := NonOver
  unit := IsUnit'

/-- The two booleans in the order `false, true`. -/
def boolListing : Listing Bool where
  list := [false, true]
  nodup := by decide
  complete b := by cases b <;> decide

/-- The one element of `Unit`. -/
def unitListing : Listing Unit where
  list := [()]
  nodup := by decide
  complete _ := List.mem_singleton.2 rfl

/-- The assignment of the counterexample: likelihood and prior with every entry `1/2`, the
identity transition, zero preferences and the one habit on a single action. -/
def gridPayload : Payload Bool Bool Unit gridArith where
  A := Aex
  B
    | true, true, _ => G.one
    | false, false, _ => G.one
    | _, _, _ => G.zero
  C _ := G.zero
  D := Dex
  E _ := G.one

/-- The assignment of the counterexample satisfies the law sequents over the grid. -/
theorem gridPayload_isStochastic :
    gridPayload.IsStochastic boolListing boolListing unitListing where
  nonnegA := Aex_stochastic.1
  unitA := Aex_stochastic.2
  nonnegB n p u := by
    cases n <;> cases p <;>
      first
        | exact (by decide : G.one ≠ G.over)
        | exact (by decide : G.zero ≠ G.over)
  unitB p u := by
    cases p <;> exact (rfl : G.one = G.one)
  nonnegD := Dex_stochastic.1
  unitD := Dex_stochastic.2
  nonnegE _ := (by decide : G.one ≠ G.over)
  unitE := (rfl : G.one = G.one)

/-- `rem:semiring`: over the grid arithmetic there is a model of the stochastic theory whose
evaluation reduct is not a model of the law sequents.  So over this arithmetic the
evaluation translation does not send the law sequents to consequences of the stochastic
theory. -/
theorem grid_model_stochTheory_reduct_not_model_lawTheory :
    Model gridPayload.toStructure (stochTheory Bool Bool Unit G boolListing boolListing unitListing) ∧
      ¬Model ((evalTr G boolListing).reduct gridPayload.toStructure)
        (lawTheory Bool G boolListing) :=
  ⟨(model_stochTheory_iff _ _ _ gridPayload).2 gridPayload_isStochastic, fun h =>
    predict_not_law.1 false
      (((model_reduct_lawTheory_iff boolListing boolListing gridPayload).1 h).1 false)⟩

end Grid

end CategoricalGnn.ManySorted.Generative
