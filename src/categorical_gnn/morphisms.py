"""Interpretations between theories, their reducts, and colimits of presentations.

An interpretation sends each sort of a source theory to a sort of a target theory,
each operation to a term and each predicate to a formula. It plays the role of a
coherent functor between syntactic categories, restricted to interpretations that
send sorts to sorts. Precomposition with it turns a model of the target into a
structure for the source: this is the action on objects of ``Coh(ι, Set)`` in
arXiv:2604.15100, which the paper calls the inference functor. In this package it is
called the evaluation reduct, because it computes what a model entails and does not
invert a model on data.

Colimits are taken on presentations. The pushout of two theories over a shared
subtheory is the union of their symbols and sequents. The coequalizer that identifies
two closed terms adds one equation (the step used in Theorem 4.14 for weight fixing
and tying). The corresponding 2-colimits of coherent categories are cited from the
paper and from Kanalas (arXiv:2104.13239), not constructed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from .logic import (
    TOP,
    And,
    App,
    Bottom,
    Eq,
    Exists,
    Formula,
    LogicError,
    Or,
    Pred,
    Sequent,
    Term,
    Theory,
    Top,
    Var,
    check_formula,
    free_variables,
    sort_of,
    term_variables,
)
from .structures import Element, Structure, StructureError


@dataclass(frozen=True)
class Interpretation:
    """A translation of the symbols of ``source`` into terms and formulae of ``target``.

    ``operations[name]`` is a pair of formal parameters and a target term in those
    parameters. ``predicates[name]`` is a pair of formal parameters and a target
    formula. Symbols left out are sent to the symbol of the same name.
    """

    source: Theory
    target: Theory
    sorts: Mapping[str, str] = field(default_factory=dict)
    operations: Mapping[str, tuple[tuple[Var, ...], Term]] = field(default_factory=dict)
    predicates: Mapping[str, tuple[tuple[Var, ...], Formula]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        target = self.target.signature
        source = self.source.signature
        for kind, given, known in (
            ("sort", self.sorts, source.sorts),
            ("operation", self.operations, source.operation_table),
            ("predicate", self.predicates, source.predicate_table),
        ):
            if unknown := set(given) - set(known):
                raise LogicError(f"{self.source.name} has no {kind} {sorted(unknown)}")
        for name, (params, _image) in (*self.operations.items(), *self.predicates.items()):
            if len(set(params)) != len(params):
                raise LogicError(f"the image of {name} repeats a formal parameter")
        for sort in self.source.signature.sorts:
            if self.sort(sort) not in target.sorts:
                raise LogicError(f"sort {sort} has no image in {self.target.name}")
        for op in self.source.signature.operations:
            params, term = self.operation(op.name)
            if tuple(p.sort for p in params) != tuple(self.sort(s) for s in op.args):
                raise LogicError(f"the image of {op.name} has the wrong parameter sorts")
            if sort_of(target, term) != self.sort(op.result):
                raise LogicError(f"the image of {op.name} has the wrong result sort")
            if not set(term_variables(term)) <= set(params):
                raise LogicError(f"the image of {op.name} uses an undeclared parameter")
        for pred in self.source.signature.predicates:
            params, formula = self.predicate(pred.name)
            if tuple(p.sort for p in params) != tuple(self.sort(s) for s in pred.args):
                raise LogicError(f"the image of {pred.name} has the wrong parameter sorts")
            check_formula(target, formula)
            if not free_variables(formula) <= set(params):
                raise LogicError(f"the image of {pred.name} uses an undeclared parameter")

    def sort(self, name: str) -> str:
        return self.sorts.get(name, name)

    def operation(self, name: str) -> tuple[tuple[Var, ...], Term]:
        if name in self.operations:
            return self.operations[name]
        op = self.source.signature.operation(name)
        params = tuple(Var(f"_{i}", self.sort(s)) for i, s in enumerate(op.args))
        return params, App(name, params)

    def predicate(self, name: str) -> tuple[tuple[Var, ...], Formula]:
        if name in self.predicates:
            return self.predicates[name]
        pred = self.source.signature.predicate(name)
        params = tuple(Var(f"_{i}", self.sort(s)) for i, s in enumerate(pred.args))
        return params, Pred(name, params)

    def variable(self, var: Var) -> Var:
        """Translate a variable. A variable whose sort moves is renamed with its old sort.

        Two source variables with one name and different sorts stay distinct when
        the interpretation sends both sorts to one target sort.
        """
        image = self.sort(var.sort)
        return var if image == var.sort else Var(f"{var.name}@{var.sort}", image)

    def term(self, term: Term) -> Term:
        """Translate a source term into a target term."""
        if isinstance(term, Var):
            return self.variable(term)
        params, body = self.operation(term.op)
        return substitute(body, dict(zip(params, (self.term(a) for a in term.args), strict=True)))

    def formula(self, formula: Formula) -> Formula:
        """Translate a source formula into a target formula."""
        match formula:
            case Top() | Bottom():
                return formula
            case Eq(left, right):
                return Eq(self.term(left), self.term(right))
            case Pred(name, args):
                params, body = self.predicate(name)
                return substitute_formula(
                    body, dict(zip(params, (self.term(a) for a in args), strict=True))
                )
            case And(parts):
                return And(tuple(self.formula(p) for p in parts))
            case Or(parts):
                return Or(tuple(self.formula(p) for p in parts))
            case Exists(var, body):
                return Exists(self.variable(var), self.formula(body))
        raise LogicError(f"not a coherent formula: {formula!r}")

    def sequent(self, sequent: Sequent) -> Sequent:
        """Translate a source sequent into a target sequent."""
        return Sequent(
            tuple(self.variable(v) for v in sequent.context),
            self.formula(sequent.premise),
            self.formula(sequent.conclusion),
            sequent.name,
        )

    def reduct(self, model: Structure) -> Structure:
        """Precompose a structure for the target with this interpretation.

        The result interprets each source sort by the carrier of its image, each
        source operation by evaluating its image term and each source predicate by
        deciding its image formula.
        """
        if not model.signature.includes(self.target.signature):
            raise StructureError(f"the structure does not interpret {self.target.name}")

        def op_function(name: str):  # type: ignore[no-untyped-def]
            params, body = self.operation(name)
            return lambda args: model.evaluate(body, dict(zip(params, args, strict=True)))

        def pred_function(name: str):  # type: ignore[no-untyped-def]
            params, body = self.predicate(name)
            return lambda args: model.satisfies_formula(body, dict(zip(params, args, strict=True)))

        signature = self.source.signature
        return Structure(
            signature,
            {sort: model.carriers[self.sort(sort)] for sort in signature.sorts},
            {op.name: op_function(op.name) for op in signature.operations},
            {pred.name: pred_function(pred.name) for pred in signature.predicates},
        )

    def unpreserved(self, model: Structure) -> list[Sequent]:
        """The source sequents whose translations fail in a model of the target.

        An interpretation of theories must send every source sequent to a consequence
        of the target theory. No prover is included, so this is a semantic test on one
        model: an empty list for every model examined is evidence, not a derivation.
        """
        return [s for s in self.source.sequents if not model.satisfies(self.sequent(s))]


def substitute(term: Term, values: Mapping[Var, Term]) -> Term:
    """Replace variables in a term."""
    if isinstance(term, Var):
        return values.get(term, term)
    return App(term.op, tuple(substitute(arg, values) for arg in term.args))


def substitute_formula(formula: Formula, values: Mapping[Var, Term]) -> Formula:
    """Replace free variables in a formula, renaming bound variables to avoid capture."""
    match formula:
        case Top() | Bottom():
            return formula
        case Eq(left, right):
            return Eq(substitute(left, values), substitute(right, values))
        case Pred(name, args):
            return Pred(name, tuple(substitute(arg, values) for arg in args))
        case And(parts):
            return And(tuple(substitute_formula(p, values) for p in parts))
        case Or(parts):
            return Or(tuple(substitute_formula(p, values) for p in parts))
        case Exists(var, body):
            free = free_variables(body) - {var}
            inner = {k: v for k, v in values.items() if k in free}
            incoming = {w for v in inner.values() for w in term_variables(v)}
            if var in incoming:
                taken = {w.name for w in incoming | free_variables(body)}
                fresh = Var(_fresh(var.name, taken), var.sort)
                body = substitute_formula(body, {var: fresh})
                var = fresh
            return Exists(var, substitute_formula(body, inner))
    raise LogicError(f"not a coherent formula: {formula!r}")


def _fresh(name: str, taken: set[str]) -> str:
    """A variable name built from ``name`` that is not in ``taken``."""
    index = 1
    while f"{name}_{index}" in taken:
        index += 1
    return f"{name}_{index}"


def inclusion(source: Theory, target: Theory) -> Interpretation:
    """The interpretation that sends every symbol to itself."""
    if not target.signature.includes(source.signature):
        raise LogicError(f"{source.name} is not a subsignature of {target.name}")
    return Interpretation(source, target)


def pushout(name: str, left: Theory, right: Theory, shared: Theory) -> Theory:
    """Glue two theories along a shared subtheory, identifying symbols by name.

    Both theories must contain ``shared``. Any other symbol that carries the same
    name in both is a clash and is refused. A set-model of the result is a pair of
    models of ``left`` and ``right`` with the same reduct to ``shared``.
    """
    for theory in (left, right):
        if not theory.signature.includes(shared.signature):
            raise LogicError(f"{theory.name} does not contain {shared.name}")
    common = shared.signature
    for kind, a, b, c in (
        ("sort", left.signature.sorts, right.signature.sorts, common.sorts),
        (
            "operation",
            [o.name for o in left.signature.operations],
            [o.name for o in right.signature.operations],
            [o.name for o in common.operations],
        ),
        (
            "predicate",
            [p.name for p in left.signature.predicates],
            [p.name for p in right.signature.predicates],
            [p.name for p in common.predicates],
        ),
    ):
        if clash := (set(a) & set(b)) - set(c):
            raise LogicError(f"{kind} {sorted(clash)} is in both theories but not shared")
    return left.extend(
        name,
        sorts=right.signature.sorts,
        operations=right.signature.operations,
        predicates=right.signature.predicates,
        sequents=right.sequents,
        notes=right.notes,
    )


def impose_equation(theory: Theory, left: Term, right: Term, name: str = "") -> Theory:
    """Identify two closed terms: the presentation of the coequalizer of Theorem 4.14.

    The set-models of the result are the set-models of ``theory`` in which the two
    terms denote the same element.
    """
    if set(term_variables(left)) or set(term_variables(right)):
        raise LogicError("only closed terms can be identified")
    label = name or f"identify-{len(theory.sequents)}"
    return theory.extend(theory.name, sequents=[Sequent((), TOP, Eq(left, right), label)])


def reduct_map(
    interpretation: Interpretation, maps: Mapping[str, Mapping[Element, Element]]
) -> dict[str, Mapping[Element, Element]]:
    """The action of the evaluation reduct on a homomorphism of target models."""
    return {sort: maps[interpretation.sort(sort)] for sort in interpretation.source.signature.sorts}
