"""A bounded chase (forward-saturation) prover for coherent sequents, over any :class:`Theory`.

A proof state is a finite set of named elements, closed under a congruence (so that every
operation term has a well-defined value) and carrying a set of predicate facts. Given a
theory's sequents as rewrite rules, the chase repeatedly finds an assignment of a sequent's
context variables to existing elements that satisfies the premise but not yet the
conclusion, and extends the state to satisfy it: a conjunction of equations and facts
directly, each disjunct of a disjunction as a branch, and an existentially quantified
variable by reusing an existing element if one already works and otherwise introducing a
fresh one. This terminates within a caller-supplied bound on rounds and on the number of
elements; past the bound the result is reported honestly as "not found", never as a
refutation.

Soundness is by construction: every step only asserts what the fired sequent licenses.
Completeness (that a true coherent entailment is always found within *some* bound) is the
chase literature's result and is cited, not reproved here. :func:`replay` independently
re-executes a recorded :class:`Proof`'s steps from the same initial branches and checks
each one is actually licensed, decoupled from whatever order :func:`chase` found them in.

Scope. The congruence closure here is a simple, repeatedly-renormalized union-find plus
operation-application table: correct, but quadratic in the table size per union rather
than the near-linear classical algorithm, which is fine at the small sizes a bounded chase
explores. :func:`_fire_one` prioritizes contradictions first, then deterministic
non-branching rules (ground arithmetic table equations and predicates before quantified
rules), and finally branching or existential rules (such as closure axioms), so a finite
arithmetic's operation tables saturate and close contradictions before branching on tensor
values. :func:`entails` regresses against :func:`categorical_gnn.coherent.entails`'s
decisions on schema theories, and :func:`derive_evaluation_laws` derives the translated
law sequents of the outcome-law theory from the hard-coded stochastic theory on a small
shape over finite commutative semirings (and refutes the grid arithmetic with overflow),
with every proof re-verified by :func:`replay`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import count, product

from .arithmetic import Arithmetic
from .generative import GenerativeTheories, Shape
from .logic import And, Bottom, Eq, Exists, Formula, Or, Pred, Sequent, Term, Theory, Top, Var

type Element = int


class ChaseError(Exception):
    """A recorded proof step is not actually licensed by the theory, or is not live."""


@dataclass
class ProofState:
    """One branch: a finite congruence-closed carrier with facts, named by its path."""

    branch: tuple[int, ...] = ()
    sorts: dict[Element, str] = field(default_factory=dict)
    parent: dict[Element, Element] = field(default_factory=dict)
    table: dict[tuple[str, tuple[Element, ...]], Element] = field(default_factory=dict)
    facts: set[tuple[str, tuple[Element, ...]]] = field(default_factory=set)
    payload: Mapping[str, Element] = field(default_factory=dict)
    _next: int = 0

    def fresh(self, sort: str) -> Element:
        """Introduce a brand new element of the given sort."""
        element = self._next
        self._next += 1
        self.sorts[element] = sort
        self.parent[element] = element
        return element

    def find(self, element: Element) -> Element:
        """The canonical representative of an element's congruence class."""
        root = element
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[element] != root:
            self.parent[element], element = root, self.parent[element]
        return root

    def elements_of(self, sort: str) -> list[Element]:
        """The representatives of the given sort, one per class."""
        return [e for e in self.sorts if self.find(e) == e and self.sorts[e] == sort]

    def union(self, a: Element, b: Element) -> None:
        """Merge two elements' classes, then re-close the table and facts to a fixpoint."""
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            lo, hi = (ra, rb) if ra < rb else (rb, ra)
            self.parent[hi] = lo
            self._close()

    def _close(self) -> None:
        changed = True
        while changed:
            changed = False
            canon: dict[tuple[str, tuple[Element, ...]], Element] = {}
            for (op, args), value in self.table.items():
                key = (op, tuple(self.find(a) for a in args))
                value = self.find(value)
                if key in canon and canon[key] != value:
                    ra, rb = canon[key], value
                    lo, hi = (ra, rb) if ra < rb else (rb, ra)
                    self.parent[hi] = lo
                    changed = True
                else:
                    canon[key] = value
            self.table = canon
            self.facts = {(name, tuple(self.find(a) for a in args)) for name, args in self.facts}

    def apply_op(self, op: str, args: tuple[Element, ...], sort: str) -> Element:
        """The element an operation applied to these arguments denotes, creating it if new."""
        key = (op, tuple(self.find(a) for a in args))
        if key not in self.table:
            self.table[key] = self.fresh(sort)
        return self.find(self.table[key])

    def add_fact(self, name: str, args: tuple[Element, ...]) -> None:
        self.facts.add((name, tuple(self.find(a) for a in args)))

    def holds_fact(self, name: str, args: tuple[Element, ...]) -> bool:
        return (name, tuple(self.find(a) for a in args)) in self.facts

    def copy(self) -> ProofState:
        """An independent duplicate, keeping this state's branch path and payload."""
        clone = ProofState(branch=self.branch, payload=self.payload)
        clone.sorts = dict(self.sorts)
        clone.parent = dict(self.parent)
        clone.table = dict(self.table)
        clone.facts = set(self.facts)
        clone._next = self._next
        return clone


@dataclass(frozen=True)
class Step:
    """One fired sequent: its name, the assignment used, and which branch it fired on."""

    sequent: str
    assignment: Mapping[str, Element]
    branch: tuple[int, ...]
    index: int | None = None


@dataclass(frozen=True)
class Proof:
    """The ordered steps a chase run fired, each independently re-checkable by :func:`replay`."""

    steps: tuple[Step, ...]


@dataclass(frozen=True)
class ChaseResult:
    """The outcome of a bounded chase run: its final branches and the proof that reached them."""

    status: str
    """``"saturated"`` if every branch reached a fixpoint, else ``"bound-exhausted"``."""
    branches: tuple[ProofState, ...]
    proof: Proof


@dataclass(frozen=True)
class Derivation:
    """One derived sequent, its proof, its branch count, and whether :func:`replay` verified it."""

    name: str
    status: str
    proved: bool
    branches: int
    steps: int
    proof: Proof
    replayed: bool


def lookup_term(state: ProofState, term: Term, assignment: Mapping[str, Element]) -> Element | None:
    """The element a term denotes using only operation applications already in the table.

    Returns ``None`` rather than creating anything, so checking whether a formula already
    holds never has the side effect of extending the state.
    """
    if isinstance(term, Var):
        return assignment.get(term.name)
    args: list[Element] = []
    for arg in term.args:
        value = lookup_term(state, arg, assignment)
        if value is None:
            return None
        args.append(state.find(value))
    key = (term.op, tuple(args))
    if key not in state.table:
        return None
    return state.find(state.table[key])


def build_term(
    state: ProofState, term: Term, theory: Theory, assignment: Mapping[str, Element]
) -> Element:
    """The element a term denotes, applying operations (and creating results) as needed."""
    if isinstance(term, Var):
        return assignment[term.name]
    args = tuple(build_term(state, arg, theory, assignment) for arg in term.args)
    op = theory.signature.operation(term.op)
    return state.apply_op(term.op, args, op.result)


def satisfies(state: ProofState, formula: Formula, assignment: Mapping[str, Element]) -> bool:
    """Whether a ground coherent formula holds in this state, searching existing elements only.

    Existential and disjunctive subformulas are checked against the elements the state
    already has; this never introduces a new element, so it is safe to call to decide
    whether a sequent still needs firing.
    """
    if isinstance(formula, Top):
        return True
    if isinstance(formula, Eq):
        left = lookup_term(state, formula.left, assignment)
        right = lookup_term(state, formula.right, assignment)
        return left is not None and right is not None and state.find(left) == state.find(right)
    if isinstance(formula, Pred):
        args = [lookup_term(state, arg, assignment) for arg in formula.args]
        return None not in args and state.holds_fact(
            formula.name, tuple(a for a in args if a is not None)
        )
    if isinstance(formula, And):
        return all(satisfies(state, part, assignment) for part in formula.parts)
    if isinstance(formula, Or):
        return any(satisfies(state, part, assignment) for part in formula.parts)
    if isinstance(formula, Exists):
        return any(
            satisfies(state, formula.body, {**assignment, formula.var.name: element})
            for element in state.elements_of(formula.var.sort)
        )
    return False  # Bottom


_fresh_names = count()


def _rename_term(term: Term, old: str, new: Var) -> Term:
    if isinstance(term, Var):
        return new if term.name == old else term
    return term.__class__(term.op, tuple(_rename_term(arg, old, new) for arg in term.args))


def _rename(formula: Formula, old: str, new: Var) -> Formula:
    """Replace a free variable by name with a fresh one; the body never binds that name again."""
    if isinstance(formula, Eq):
        return Eq(_rename_term(formula.left, old, new), _rename_term(formula.right, old, new))
    if isinstance(formula, Pred):
        return Pred(formula.name, tuple(_rename_term(arg, old, new) for arg in formula.args))
    if isinstance(formula, And):
        return And(tuple(_rename(part, old, new) for part in formula.parts))
    if isinstance(formula, Or):
        return Or(tuple(_rename(part, old, new) for part in formula.parts))
    if isinstance(formula, Exists):
        return Exists(formula.var, _rename(formula.body, old, new))
    return formula  # Top or Bottom


def disjuncts(formula: Formula) -> list[tuple[tuple[Var, ...], tuple[Formula, ...]]]:
    """The formula's disjunctive normal form: branches of (fresh existentials, atoms).

    Each branch is one existential-conjunctive disjunct `∃w… e_1 ∧ … ∧ e_k`, returned as
    its freshly named existential variables and its atomic (``Eq``/``Pred``) conjuncts.
    Falsity is the empty list of branches; truth is one branch with neither.
    """
    if isinstance(formula, Top):
        return [((), ())]
    if isinstance(formula, Eq | Pred):
        return [((), (formula,))]
    if isinstance(formula, And):
        branches: list[tuple[tuple[Var, ...], tuple[Formula, ...]]] = [((), ())]
        for part in formula.parts:
            branches = [
                (left_fresh + right_fresh, left_atoms + right_atoms)
                for left_fresh, left_atoms in branches
                for right_fresh, right_atoms in disjuncts(part)
            ]
        return branches
    if isinstance(formula, Or):
        return [branch for part in formula.parts for branch in disjuncts(part)]
    if isinstance(formula, Exists):
        fresh = Var(f"_chase{next(_fresh_names)}", formula.var.sort)
        body = _rename(formula.body, formula.var.name, fresh)
        return [((fresh, *rest), atoms) for rest, atoms in disjuncts(body)]
    return []  # Bottom


def _has_bottom(formula: Formula) -> bool:
    if isinstance(formula, Bottom):
        return True
    if isinstance(formula, And):
        return any(_has_bottom(part) for part in formula.parts)
    if isinstance(formula, Or):
        return all(_has_bottom(part) for part in formula.parts)
    if isinstance(formula, Exists):
        return _has_bottom(formula.body)
    return False


def _is_deterministic(formula: Formula) -> bool:
    if isinstance(formula, Top | Eq | Pred):
        return True
    if isinstance(formula, And):
        return all(_is_deterministic(part) for part in formula.parts)
    return False


def _sequent_tier(sequent: Sequent) -> tuple[int, int]:
    """Priority: (0) contradictions, (1) deterministic rules (ground first), (2) branching."""
    ground = 0 if not sequent.context else 1
    if _has_bottom(sequent.conclusion):
        return (0, ground)
    if _is_deterministic(sequent.conclusion):
        return (1, ground)
    return (2, ground)


def _assert_atom(
    theory: Theory, state: ProofState, atom: Formula, assignment: Mapping[str, Element]
) -> None:
    if isinstance(atom, Eq):
        state.union(
            build_term(state, atom.left, theory, assignment),
            build_term(state, atom.right, theory, assignment),
        )
    elif isinstance(atom, Pred):
        args = tuple(build_term(state, a, theory, assignment) for a in atom.args)
        state.add_fact(atom.name, args)
    else:
        raise ChaseError(f"not an atomic coherent formula: {atom!r}")


def _fire(
    theory: Theory, state: ProofState, conclusion: Formula, assignment: Mapping[str, Element]
) -> list[ProofState]:
    """Branch on the conclusion's disjuncts, asserting each branch's fresh witnesses and atoms."""
    children = []
    for index, (fresh_vars, atoms) in enumerate(disjuncts(conclusion)):
        child = state.copy()
        child.branch = (*state.branch, index)
        witness = dict(assignment)
        for var in fresh_vars:
            witness[var.name] = child.fresh(var.sort)
        for atom in atoms:
            _assert_atom(theory, child, atom, witness)
        children.append(child)
    return children


def _assignments(state: ProofState, context: Sequence[Var]) -> list[dict[str, Element]]:
    domains = [state.elements_of(var.sort) for var in context]
    names = [var.name for var in context]
    return [dict(zip(names, combo, strict=True)) for combo in product(*domains)]


def _fire_one(
    theory: Theory, state: ProofState, ordered: Sequence[tuple[int, Sequent]]
) -> tuple[int, str, dict[str, Element], list[ProofState]] | None:
    """Fire the highest-priority sequent whose premise holds and conclusion does not."""
    for index, sequent in ordered:
        for assignment in _assignments(state, sequent.context):
            if satisfies(state, sequent.premise, assignment) and not satisfies(
                state, sequent.conclusion, assignment
            ):
                children = _fire(theory, state, sequent.conclusion, assignment)
                return index, sequent.name, assignment, children
    return None


def initial_branches(theory: Theory, context: Sequence[Var], premise: Formula) -> list[ProofState]:
    """One branch per disjunct of the premise, with fresh elements for the context and witnesses.

    Each branch's ``payload`` is the assignment of the context variables to its elements, for
    a caller (:func:`entails`) that needs to evaluate a further formula over the same context
    once the branch has saturated.
    """
    branches = []
    for index, (fresh_vars, atoms) in enumerate(disjuncts(premise)):
        state = ProofState(branch=(index,))
        assignment = {var.name: state.fresh(var.sort) for var in context}
        for var in fresh_vars:
            assignment[var.name] = state.fresh(var.sort)
        for atom in atoms:
            _assert_atom(theory, state, atom, assignment)
        state.payload = assignment
        branches.append(state)
    return branches


def chase(
    theory: Theory, initial: Sequence[ProofState], *, max_rounds: int, max_elements: int
) -> ChaseResult:
    """Fire applicable sequents, one per live branch per round, until no branch has one.

    Stops and reports ``"bound-exhausted"`` once a branch exceeds ``max_elements`` or
    ``max_rounds`` elapses with some branch still changing; never claims those branches are
    saturated, and never reports a conclusion absent there as a refutation.
    """
    ordered = sorted(enumerate(theory.sequents), key=lambda pair: (_sequent_tier(pair[1]), pair[0]))
    branches: dict[tuple[int, ...], ProofState] = {b.branch: b for b in initial}
    steps: list[Step] = []
    for _ in range(max_rounds):
        changed = False
        for path in list(branches):
            branch = branches.get(path)
            if branch is None or len(branch.sorts) > max_elements:
                continue
            fired = _fire_one(theory, branch, ordered)
            if fired is None:
                continue
            index, name, assignment, children = fired
            del branches[path]
            for child in children:
                branches[child.branch] = child
            steps.append(Step(name, assignment, path, index=index))
            changed = True
        if any(len(b.sorts) > max_elements for b in branches.values()):
            return ChaseResult("bound-exhausted", tuple(branches.values()), Proof(tuple(steps)))
        if not changed:
            return ChaseResult("saturated", tuple(branches.values()), Proof(tuple(steps)))
    return ChaseResult("bound-exhausted", tuple(branches.values()), Proof(tuple(steps)))


def replay(theory: Theory, initial: Sequence[ProofState], proof: Proof) -> tuple[ProofState, ...]:
    """Independently re-fire exactly the recorded steps from the same initial branches.

    Raises :class:`ChaseError` if a step's branch is not live, its premise does not hold
    there, or its conclusion already held, instead of trusting the search that found it.
    """
    branches = {b.branch: b.copy() for b in initial}
    by_name = {s.name: s for s in theory.sequents}
    for step in proof.steps:
        branch = branches.pop(step.branch, None)
        if branch is None:
            raise ChaseError(f"replay: no live branch {step.branch} for {step.sequent!r}")
        if step.index is not None:
            if not 0 <= step.index < len(theory.sequents):
                raise ChaseError(f"replay: out-of-range sequent index {step.index}")
            sequent = theory.sequents[step.index]
            if sequent.name != step.sequent:
                raise ChaseError(
                    f"replay: step index {step.index} is {sequent.name!r}, "
                    f"expected {step.sequent!r}"
                )
        else:
            sequent = by_name[step.sequent]
        if not satisfies(branch, sequent.premise, step.assignment):
            raise ChaseError(f"replay: the premise of {step.sequent!r} does not hold")
        if satisfies(branch, sequent.conclusion, step.assignment):
            raise ChaseError(f"replay: the conclusion of {step.sequent!r} already held")
        for child in _fire(theory, branch, sequent.conclusion, step.assignment):
            branches[child.branch] = child
    return tuple(branches.values())


def entails(
    theory: Theory,
    context: Sequence[Var],
    premise: Formula,
    conclusion: Formula,
    *,
    max_rounds: int = 12,
    max_elements: int = 32,
) -> bool | None:
    """Whether the premise entails the conclusion, decided by a bounded chase.

    ``True`` or ``False`` once every branch the premise opens saturates within the bound;
    ``None`` ("not found within the bound") if some branch is still open, which this
    function never reports as a refutation.
    """
    result = chase(
        theory,
        initial_branches(theory, context, premise),
        max_rounds=max_rounds,
        max_elements=max_elements,
    )
    if result.status != "saturated":
        return None
    return all(satisfies(branch, conclusion, branch.payload) for branch in result.branches)


def derive_sequent(
    theory: Theory, sequent: Sequent, *, max_rounds: int = 64, max_elements: int = 64
) -> Derivation:
    """Derive ``sequent`` from ``theory`` within the bound and re-verify via :func:`replay`."""
    initial = initial_branches(theory, sequent.context, sequent.premise)
    result = chase(theory, initial, max_rounds=max_rounds, max_elements=max_elements)
    if result.status != "saturated":
        return Derivation(
            sequent.name,
            result.status,
            False,
            len(result.branches),
            len(result.proof.steps),
            result.proof,
            False,
        )
    replayed = replay(theory, initial, result.proof)
    proved = all(
        satisfies(branch, sequent.conclusion, branch.payload) for branch in result.branches
    )
    replayed_ok = (
        all(satisfies(branch, sequent.conclusion, branch.payload) for branch in replayed) == proved
    )
    return Derivation(
        sequent.name,
        result.status,
        proved,
        len(result.branches),
        len(result.proof.steps),
        result.proof,
        replayed_ok,
    )


def derive_evaluation_laws(
    shape: Shape,
    arithmetic: Arithmetic,
    *,
    max_rounds: int = 64,
    max_elements: int = 64,
    include_hard_coding: bool = False,
) -> tuple[Derivation, ...]:
    """Derive the evaluation-translated law sequents from the hard-coded stochastic theory.

    Requires a finite arithmetic so its hard coding is in ``stochastic``. By default
    derives the two law sequents (``nonneg:p`` and ``unit:p``) of ``outcome_laws``; pass
    ``include_hard_coding=True`` to derive every sequent of ``outcome_laws``. Each proof is
    independently re-verified by :func:`replay`.
    """
    if not arithmetic.finite:
        raise ValueError(f"{arithmetic.name} is not finite; its hard coding is not written out")
    theories = GenerativeTheories(shape, arithmetic)
    targets = (
        theories.outcome_laws.sequents
        if include_hard_coding
        else tuple(s for s in theories.outcome_laws.sequents if s.name in ("nonneg:p", "unit:p"))
    )
    return tuple(
        derive_sequent(
            theories.stochastic,
            theories.evaluation.sequent(target),
            max_rounds=max_rounds,
            max_elements=max_elements,
        )
        for target in targets
    )
