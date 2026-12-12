"""Many-sorted coherent logic: signatures, terms, formulae, sequents and theories.

The vocabulary follows Definitions 2.5 to 2.13 of Pugh, Grundy, Cirstea and Harris,
"Presenting Neural Networks via Coherent Functors" (arXiv:2604.15100). A coherent
formula is built from atomic formulae with finite conjunction, finite disjunction and
existential quantification. A coherent theory is a set of sequents between such
formulae. Everything here is a finite symbolic presentation; nothing in this module
constructs a syntactic category.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import cached_property


class LogicError(ValueError):
    """A signature, term, formula or sequent is not well formed."""


@dataclass(frozen=True, slots=True)
class Var:
    """A variable of a named sort."""

    name: str
    sort: str


@dataclass(frozen=True, slots=True)
class App:
    """An operation symbol applied to argument terms. A constant has no arguments."""

    op: str
    args: tuple[Term, ...] = ()


type Term = Var | App


@dataclass(frozen=True, slots=True)
class Top:
    """Truth."""


@dataclass(frozen=True, slots=True)
class Bottom:
    """Falsity."""


@dataclass(frozen=True, slots=True)
class Eq:
    """Equality of two terms of the same sort."""

    left: Term
    right: Term


@dataclass(frozen=True, slots=True)
class Pred:
    """A predicate symbol applied to argument terms."""

    name: str
    args: tuple[Term, ...] = ()


@dataclass(frozen=True, slots=True)
class And:
    """Finite conjunction. The empty conjunction is truth."""

    parts: tuple[Formula, ...]


@dataclass(frozen=True, slots=True)
class Or:
    """Finite disjunction. The empty disjunction is falsity."""

    parts: tuple[Formula, ...]


@dataclass(frozen=True, slots=True)
class Exists:
    """Existential quantification over one variable."""

    var: Var
    body: Formula


type Formula = Top | Bottom | Eq | Pred | And | Or | Exists

TOP = Top()
BOTTOM = Bottom()


@dataclass(frozen=True, slots=True)
class Operation:
    """An operation symbol with argument sorts and a result sort."""

    name: str
    args: tuple[str, ...]
    result: str


@dataclass(frozen=True, slots=True)
class Predicate:
    """A predicate symbol with argument sorts."""

    name: str
    args: tuple[str, ...]


@dataclass(frozen=True)
class Signature:
    """Sorts, operation symbols and predicate symbols (Definition 2.5)."""

    sorts: tuple[str, ...]
    operations: tuple[Operation, ...] = ()
    predicates: tuple[Predicate, ...] = ()

    def __post_init__(self) -> None:
        _require_unique("sort", self.sorts)
        _require_unique("operation", [op.name for op in self.operations])
        _require_unique("predicate", [pred.name for pred in self.predicates])
        known = set(self.sorts)
        for op in self.operations:
            if missing := {*op.args, op.result} - known:
                raise LogicError(f"operation {op.name} uses undeclared sorts {sorted(missing)}")
        for pred in self.predicates:
            if missing := set(pred.args) - known:
                raise LogicError(f"predicate {pred.name} uses undeclared sorts {sorted(missing)}")

    @cached_property
    def operation_table(self) -> dict[str, Operation]:
        return {op.name: op for op in self.operations}

    @cached_property
    def predicate_table(self) -> dict[str, Predicate]:
        return {pred.name: pred for pred in self.predicates}

    def operation(self, name: str) -> Operation:
        try:
            return self.operation_table[name]
        except KeyError:
            raise LogicError(f"unknown operation {name}") from None

    def predicate(self, name: str) -> Predicate:
        try:
            return self.predicate_table[name]
        except KeyError:
            raise LogicError(f"unknown predicate {name}") from None

    def extend(
        self,
        sorts: Iterable[str] = (),
        operations: Iterable[Operation] = (),
        predicates: Iterable[Predicate] = (),
    ) -> Signature:
        """Return a larger signature. A repeated symbol must repeat its declaration."""
        return Signature(
            _merge(self.sorts, sorts, "sort"),
            _merge(self.operations, operations, "operation"),
            _merge(self.predicates, predicates, "predicate"),
        )

    def includes(self, other: Signature) -> bool:
        """Whether every symbol of ``other`` is declared here with the same sorts."""
        return (
            set(other.sorts) <= set(self.sorts)
            and set(other.operations) <= set(self.operations)
            and set(other.predicates) <= set(self.predicates)
        )


@dataclass(frozen=True, slots=True)
class Sequent:
    """``premise ⊢ conclusion`` in a context of variables (Definition 2.12)."""

    context: tuple[Var, ...]
    premise: Formula
    conclusion: Formula
    name: str = ""


@dataclass(frozen=True)
class Theory:
    """A coherent theory: a signature with a finite list of sequents (Definition 2.13)."""

    name: str
    signature: Signature
    sequents: tuple[Sequent, ...] = ()
    notes: tuple[str, ...] = field(default=(), compare=False)

    def __post_init__(self) -> None:
        for sequent in self.sequents:
            check_sequent(self.signature, sequent)

    def extend(
        self,
        name: str,
        *,
        sorts: Iterable[str] = (),
        operations: Iterable[Operation] = (),
        predicates: Iterable[Predicate] = (),
        sequents: Iterable[Sequent] = (),
        notes: Iterable[str] = (),
    ) -> Theory:
        """Return an extension by symbols and sequents. Repeated sequents are kept once."""
        merged = list(self.sequents)
        merged.extend(s for s in sequents if s not in merged)
        return Theory(
            name,
            self.signature.extend(sorts, operations, predicates),
            tuple(merged),
            (*self.notes, *notes),
        )


def sort_of(signature: Signature, term: Term) -> str:
    """Return the sort of a term, checking every application against the signature."""
    if isinstance(term, Var):
        if term.sort not in signature.sorts:
            raise LogicError(f"variable {term.name} has undeclared sort {term.sort}")
        return term.sort
    op = signature.operation(term.op)
    actual = tuple(sort_of(signature, arg) for arg in term.args)
    if actual != op.args:
        raise LogicError(f"{term.op} expects sorts {op.args}, received {actual}")
    return op.result


def term_variables(term: Term) -> Iterator[Var]:
    """Yield the variables of a term, with repetition."""
    if isinstance(term, Var):
        yield term
    else:
        for arg in term.args:
            yield from term_variables(arg)


def free_variables(formula: Formula) -> frozenset[Var]:
    """Return the free variables of a formula (Definition 2.6)."""
    match formula:
        case Top() | Bottom():
            return frozenset()
        case Eq(left, right):
            return frozenset(term_variables(left)) | frozenset(term_variables(right))
        case Pred(_, args):
            return frozenset(var for arg in args for var in term_variables(arg))
        case And(parts) | Or(parts):
            return frozenset(var for part in parts for var in free_variables(part))
        case Exists(var, body):
            return free_variables(body) - {var}
    raise LogicError(f"not a coherent formula: {formula!r}")


def check_formula(signature: Signature, formula: Formula) -> None:
    """Raise :class:`LogicError` unless the formula is well sorted over the signature."""
    match formula:
        case Top() | Bottom():
            return
        case Eq(left, right):
            if sort_of(signature, left) != sort_of(signature, right):
                raise LogicError("an equation relates terms of different sorts")
        case Pred(name, args):
            pred = signature.predicate(name)
            actual = tuple(sort_of(signature, arg) for arg in args)
            if actual != pred.args:
                raise LogicError(f"{name} expects sorts {pred.args}, received {actual}")
        case And(parts) | Or(parts):
            for part in parts:
                check_formula(signature, part)
        case Exists(var, body):
            sort_of(signature, var)
            check_formula(signature, body)
        case _:
            raise LogicError(f"not a coherent formula: {formula!r}")


def check_sequent(signature: Signature, sequent: Sequent) -> None:
    """Check sorts, and that the context declares every free variable exactly once."""
    check_formula(signature, sequent.premise)
    check_formula(signature, sequent.conclusion)
    names = [var.name for var in sequent.context]
    _require_unique("context variable", names)
    for var in sequent.context:
        sort_of(signature, var)
    free = free_variables(sequent.premise) | free_variables(sequent.conclusion)
    if missing := free - set(sequent.context):
        label = sequent.name or "a sequent"
        raise LogicError(f"{label} leaves {sorted(v.name for v in missing)} out of its context")


def conjunction(parts: Iterable[Formula]) -> Formula:
    """Smart conjunction: the empty case is truth and a single part is returned as is."""
    items = tuple(parts)
    if not items:
        return TOP
    return items[0] if len(items) == 1 else And(items)


def disjunction(parts: Iterable[Formula]) -> Formula:
    """Smart disjunction: the empty case is falsity and a single part is returned as is."""
    items = tuple(parts)
    if not items:
        return BOTTOM
    return items[0] if len(items) == 1 else Or(items)


def constant(name: str) -> App:
    """A constant term."""
    return App(name)


def fragment(theory: Theory) -> str:
    """Name the smallest standard fragment of coherent logic that contains the theory.

    ``schema`` is the fragment of Corollary 3.2: sorts and unary operations only, with
    each sequent an unconditional equation between terms in one variable. ``algebraic``
    allows operations of any arity with unconditional equations. ``horn`` adds
    conjunctions and predicates, ``regular`` adds existential quantification, and
    ``coherent`` adds falsity and disjunction.
    """
    unconditional = all(
        isinstance(s.premise, Top) and isinstance(s.conclusion, Eq) for s in theory.sequents
    )
    if unconditional and not theory.signature.predicates:
        unary = all(len(op.args) == 1 for op in theory.signature.operations)
        return (
            "schema" if unary and all(len(s.context) == 1 for s in theory.sequents) else "algebraic"
        )
    used = {
        kind
        for sequent in theory.sequents
        for formula in (sequent.premise, sequent.conclusion)
        for kind in _connectives(formula)
    }
    if used & {"or", "bottom"}:
        return "coherent"
    return "regular" if "exists" in used else "horn"


def _connectives(formula: Formula) -> Iterator[str]:
    match formula:
        case Bottom():
            yield "bottom"
        case And(parts):
            for part in parts:
                yield from _connectives(part)
        case Or(parts):
            yield "or"
            for part in parts:
                yield from _connectives(part)
        case Exists(_, body):
            yield "exists"
            yield from _connectives(body)
        case _:
            return


def _require_unique(kind: str, names: Iterable[str]) -> None:
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise LogicError(f"duplicate {kind} {name}")
        seen.add(name)


def _merge[T](existing: tuple[T, ...], extra: Iterable[T], kind: str) -> tuple[T, ...]:
    merged = list(existing)
    names = {getattr(item, "name", item): item for item in existing}
    for item in extra:
        key = getattr(item, "name", item)
        if key in names:
            if names[key] != item:
                raise LogicError(f"{kind} {key} is redeclared with different sorts")
            continue
        names[key] = item
        merged.append(item)
    return tuple(merged)
