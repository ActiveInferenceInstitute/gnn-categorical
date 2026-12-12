"""Set-valued structures for a signature, and the models of a coherent theory.

A structure interprets each sort as a set, each operation as a total function and
each predicate as a subset (Definition 2.14, specialized to the category of sets).
Carriers are finite and listed, or intensional: an intensional carrier answers
membership queries but is never enumerated, which is how the IEEE doubles and the
rationals appear here. Validity of a sequent (Definition 2.16) is decided by
enumerating its context, so a sequent may only quantify over finite carriers.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterator, Mapping
from dataclasses import dataclass
from itertools import product
from typing import Any

from .logic import (
    And,
    Bottom,
    Eq,
    Exists,
    Formula,
    LogicError,
    Or,
    Pred,
    Sequent,
    Signature,
    Term,
    Theory,
    Top,
    Var,
)

type Element = Hashable
type Assignment = Mapping[Var, Element]


class StructureError(ValueError):
    """A structure does not interpret its signature, or a query cannot be decided."""


@dataclass(frozen=True)
class Intensional:
    """A carrier given by a membership test instead of a list of elements."""

    name: str
    contains: Callable[[Any], bool]

    def __contains__(self, element: object) -> bool:
        return bool(self.contains(element))


type Carrier = tuple[Element, ...] | Intensional


@dataclass(frozen=True)
class Structure:
    """An interpretation of a signature in sets.

    ``operations`` maps each operation name to a function of its argument tuple.
    ``predicates`` maps each predicate name to a membership test on argument tuples.
    Use :func:`table_structure` to build one from finite tables.
    """

    signature: Signature
    carriers: Mapping[str, Carrier]
    operations: Mapping[str, Callable[[tuple[Element, ...]], Element]]
    predicates: Mapping[str, Callable[[tuple[Element, ...]], bool]]

    def __post_init__(self) -> None:
        if set(self.carriers) != set(self.signature.sorts):
            raise StructureError("carriers must be given for exactly the declared sorts")
        if set(self.operations) != set(self.signature.operation_table):
            raise StructureError("operations must be given for exactly the declared symbols")
        if set(self.predicates) != set(self.signature.predicate_table):
            raise StructureError("predicates must be given for exactly the declared symbols")

    def elements(self, sort: str) -> tuple[Element, ...]:
        """List a finite carrier. An intensional carrier cannot be listed."""
        carrier = self.carriers[sort]
        if isinstance(carrier, Intensional):
            raise StructureError(f"sort {sort} has the intensional carrier {carrier.name}")
        return carrier

    def is_finite(self, sort: str) -> bool:
        return not isinstance(self.carriers[sort], Intensional)

    def apply(self, op: str, args: tuple[Element, ...]) -> Element:
        return self.operations[op](args)

    def holds(self, pred: str, args: tuple[Element, ...]) -> bool:
        return bool(self.predicates[pred](args))

    def evaluate(self, term: Term, assignment: Assignment) -> Element:
        """Evaluate a term under an assignment of its variables."""
        if isinstance(term, Var):
            try:
                return assignment[term]
            except KeyError:
                raise StructureError(f"variable {term.name} is unassigned") from None
        return self.apply(term.op, tuple(self.evaluate(arg, assignment) for arg in term.args))

    def satisfies_formula(self, formula: Formula, assignment: Assignment) -> bool:
        """Decide a coherent formula under an assignment (Definition 2.15 in sets)."""
        match formula:
            case Top():
                return True
            case Bottom():
                return False
            case Eq(left, right):
                return self.evaluate(left, assignment) == self.evaluate(right, assignment)
            case Pred(name, args):
                return self.holds(name, tuple(self.evaluate(arg, assignment) for arg in args))
            case And(parts):
                return all(self.satisfies_formula(part, assignment) for part in parts)
            case Or(parts):
                return any(self.satisfies_formula(part, assignment) for part in parts)
            case Exists(var, body):
                return any(
                    self.satisfies_formula(body, {**assignment, var: element})
                    for element in self.elements(var.sort)
                )
        raise LogicError(f"not a coherent formula: {formula!r}")

    def assignments(self, context: tuple[Var, ...]) -> Iterator[dict[Var, Element]]:
        """Enumerate every assignment of a context. Its sorts must have finite carriers."""
        for values in product(*(self.elements(var.sort) for var in context)):
            yield dict(zip(context, values, strict=True))

    def counterexample(self, sequent: Sequent) -> dict[Var, Element] | None:
        """Return an assignment that satisfies the premise and not the conclusion."""
        for assignment in self.assignments(sequent.context):
            if self.satisfies_formula(sequent.premise, assignment) and not self.satisfies_formula(
                sequent.conclusion, assignment
            ):
                return assignment
        return None

    def satisfies(self, sequent: Sequent) -> bool:
        """Whether a sequent is valid in this structure (Definition 2.16)."""
        return self.counterexample(sequent) is None

    def violations(self, theory: Theory) -> list[tuple[Sequent, dict[Var, Element]]]:
        """List the sequents of a theory that fail here, each with a counterexample."""
        if not self.signature.includes(theory.signature):
            raise StructureError(
                f"this structure does not interpret the signature of {theory.name}"
            )
        failures = []
        for sequent in theory.sequents:
            witness = self.counterexample(sequent)
            if witness is not None:
                failures.append((sequent, witness))
        return failures

    def is_model(self, theory: Theory) -> bool:
        """Whether every sequent of the theory is valid here (Definition 2.17)."""
        return not self.violations(theory)

    def check_closed(self) -> None:
        """Check that every operation is total and lands in its result carrier.

        Only operations whose argument sorts are all finite can be checked.
        """
        for op in self.signature.operations:
            if not all(self.is_finite(sort) for sort in op.args):
                continue
            result = self.carriers[op.result]
            for args in product(*(self.elements(sort) for sort in op.args)):
                try:
                    value = self.apply(op.name, args)
                except (KeyError, TypeError) as error:
                    raise StructureError(f"{op.name} is undefined at {args}") from error
                if value not in result:
                    raise StructureError(f"{op.name}{args} = {value!r} leaves sort {op.result}")

    def reduct(self, signature: Signature) -> Structure:
        """Forget the symbols outside a smaller signature."""
        if not self.signature.includes(signature):
            raise StructureError("a reduct needs a signature contained in this one")
        return Structure(
            signature,
            {sort: self.carriers[sort] for sort in signature.sorts},
            {op.name: self.operations[op.name] for op in signature.operations},
            {pred.name: self.predicates[pred.name] for pred in signature.predicates},
        )

    def expand(
        self,
        signature: Signature,
        *,
        carriers: Mapping[str, Carrier] | None = None,
        operations: Mapping[str, Callable[[tuple[Element, ...]], Element]] | None = None,
        predicates: Mapping[str, Callable[[tuple[Element, ...]], bool]] | None = None,
    ) -> Structure:
        """Interpret additional symbols of a larger signature."""
        return Structure(
            signature,
            {**self.carriers, **(carriers or {})},
            {**self.operations, **(operations or {})},
            {**self.predicates, **(predicates or {})},
        )


def table_structure(
    signature: Signature,
    carriers: Mapping[str, tuple[Element, ...]],
    operations: Mapping[str, Mapping[tuple[Element, ...], Element]] | None = None,
    predicates: Mapping[str, frozenset[tuple[Element, ...]] | set[tuple[Element, ...]]]
    | None = None,
) -> Structure:
    """Build a finite structure from operation tables and predicate extensions."""
    for sort, elements in carriers.items():
        if len(set(elements)) != len(elements):
            raise StructureError(f"sort {sort} lists an element twice")
    tables = {name: dict(table) for name, table in (operations or {}).items()}
    extents = {name: frozenset(extent) for name, extent in (predicates or {}).items()}
    structure = Structure(
        signature,
        dict(carriers),
        {name: table.__getitem__ for name, table in tables.items()},
        {name: extent.__contains__ for name, extent in extents.items()},
    )
    structure.check_closed()
    for pred in signature.predicates:
        for args in extents[pred.name]:
            if len(args) != len(pred.args) or any(
                arg not in carriers[sort] for arg, sort in zip(args, pred.args, strict=True)
            ):
                raise StructureError(f"{pred.name} holds outside its carriers at {args}")
    return structure


def operation_table(structure: Structure, name: str) -> dict[tuple[Element, ...], Element]:
    """Tabulate an operation whose argument sorts are finite."""
    op = structure.signature.operation(name)
    return {
        args: structure.apply(name, args)
        for args in product(*(structure.elements(sort) for sort in op.args))
    }


def predicate_extent(structure: Structure, name: str) -> frozenset[tuple[Element, ...]]:
    """List the tuples on which a predicate with finite argument sorts holds."""
    pred = structure.signature.predicate(name)
    return frozenset(
        args
        for args in product(*(structure.elements(sort) for sort in pred.args))
        if structure.holds(name, args)
    )


type SortMap = Mapping[str, Mapping[Element, Element]]


def is_homomorphism(source: Structure, target: Structure, maps: SortMap) -> bool:
    """Whether sort-indexed functions commute with operations and preserve predicates.

    This is the morphism of models of Definition 2.18 for structures in sets. Both
    structures must be finite and share a signature.
    """
    signature = source.signature
    if signature != target.signature:
        raise StructureError("a homomorphism relates structures of one signature")
    for sort in signature.sorts:
        domain = source.elements(sort)
        if set(maps[sort]) != set(domain) or any(
            maps[sort][x] not in target.carriers[sort] for x in domain
        ):
            return False
    for op in signature.operations:
        for args in product(*(source.elements(sort) for sort in op.args)):
            image = tuple(maps[sort][arg] for sort, arg in zip(op.args, args, strict=True))
            if maps[op.result][source.apply(op.name, args)] != target.apply(op.name, image):
                return False
    for pred in signature.predicates:
        for args in product(*(source.elements(sort) for sort in pred.args)):
            image = tuple(maps[sort][arg] for sort, arg in zip(pred.args, args, strict=True))
            if source.holds(pred.name, args) and not target.holds(pred.name, image):
                return False
    return True


def homomorphisms(
    source: Structure, target: Structure, *, bijective: bool = False
) -> Iterator[dict[str, dict[Element, Element]]]:
    """Enumerate homomorphisms between finite structures by exhaustive search."""
    sorts = source.signature.sorts
    choices = []
    for sort in sorts:
        domain, codomain = source.elements(sort), target.elements(sort)
        if bijective and len(domain) != len(codomain):
            return
        images = product(codomain, repeat=len(domain))
        choices.append(
            [
                dict(zip(domain, image, strict=True))
                for image in images
                if not bijective or len(set(image)) == len(image)
            ]
        )
    for combination in product(*choices):
        maps = dict(zip(sorts, combination, strict=True))
        if is_homomorphism(source, target, maps):
            yield maps


def isomorphisms(
    source: Structure, target: Structure
) -> Iterator[dict[str, dict[Element, Element]]]:
    """Enumerate isomorphisms: bijective homomorphisms whose inverse is a homomorphism."""
    for maps in homomorphisms(source, target, bijective=True):
        inverse = {sort: {v: k for k, v in mapping.items()} for sort, mapping in maps.items()}
        if is_homomorphism(target, source, inverse):
            yield maps


def isomorphic(source: Structure, target: Structure) -> bool:
    """Whether two finite structures are isomorphic."""
    return next(isomorphisms(source, target), None) is not None


def enumerate_structures(
    signature: Signature, carriers: Mapping[str, tuple[Element, ...]]
) -> Iterator[Structure]:
    """Enumerate every structure on fixed finite carriers.

    The count is a product of ``|result| ** |arguments|`` over operations and of
    ``2 ** |arguments|`` over predicates, so this is for very small signatures only.
    """
    op_choices = []
    for op in signature.operations:
        domain = list(product(*(carriers[sort] for sort in op.args)))
        op_choices.append(
            [
                dict(zip(domain, image, strict=True))
                for image in product(carriers[op.result], repeat=len(domain))
            ]
        )
    pred_choices = []
    for pred in signature.predicates:
        domain = list(product(*(carriers[sort] for sort in pred.args)))
        pred_choices.append(
            [
                frozenset(t for t, keep in zip(domain, mask, strict=True) if keep)
                for mask in product((False, True), repeat=len(domain))
            ]
        )
    op_names = [op.name for op in signature.operations]
    pred_names = [pred.name for pred in signature.predicates]
    for tables in product(*op_choices):
        for extents in product(*pred_choices):
            yield table_structure(
                signature,
                carriers,
                dict(zip(op_names, tables, strict=True)),
                dict(zip(pred_names, extents, strict=True)),
            )


def enumerate_models(
    theory: Theory, carriers: Mapping[str, tuple[Element, ...]]
) -> Iterator[Structure]:
    """Enumerate the models of a theory on fixed finite carriers."""
    for structure in enumerate_structures(theory.signature, carriers):
        if structure.is_model(theory):
            yield structure


def isomorphism_classes(structures: list[Structure]) -> list[Structure]:
    """Keep one representative of each isomorphism class."""
    representatives: list[Structure] = []
    for structure in structures:
        if not any(isomorphic(structure, kept) for kept in representatives):
            representatives.append(structure)
    return representatives
