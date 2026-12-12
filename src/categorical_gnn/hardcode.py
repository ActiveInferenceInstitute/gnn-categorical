"""Hard coding: a theory whose models all contain a given finite structure.

Theorem 3.7 of arXiv:2604.15100 takes a functor ``F`` into a well-pointed coherent
category and produces a coherent category through which every coherent functor back
recovers ``F`` up to natural isomorphism. The paper obtains it as the smallest replete
coherent subcategory containing the image of ``F`` and its global elements.

This module gives a presentation with the same set-valued models. Each element of the
structure becomes a constant. Three families of sequents say that the constants
exhaust each sort, that distinct constants differ, and that operations and predicates
act on constants as they do in the structure. The first family needs one finite
disjunction per sort, which is why the carriers must be finite for a coherent theory.
A countable carrier needs a countable disjunction and gives a geometric theory
(Corollary 3.8).
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations, product

from .logic import (
    BOTTOM,
    TOP,
    App,
    Eq,
    Operation,
    Pred,
    Sequent,
    Theory,
    Var,
    constant,
    disjunction,
)
from .structures import Element, Structure, StructureError


def constant_name(sort: str, element: Element) -> str:
    """The name of the constant that denotes an element of a sort.

    A string that is an identifier is written bare, as in ``S:s0``. Any other string
    is quoted, and any other element is written by its ``repr``, with its type name
    in front when that text is itself an identifier. Within one sort, distinct
    elements therefore get distinct names.
    """
    if isinstance(element, str):
        text = element if element.isidentifier() else repr(element)
    else:
        text = repr(element)
        if text.isidentifier():
            text = f"{type(element).__name__}:{text}"
    return f"{sort}:{text}"


def check_constant_names(structure: Structure, sorts: tuple[str, ...] | None = None) -> None:
    """Refuse a structure in which two elements would share one constant name.

    Names are built from the sort and the element's text, so the integer one and the
    string ``"1"`` in one sort would collide, as would elements of two sorts whose
    names overlap around the separator. A collision would merge two constants and
    make the hard coding unsatisfiable, so it is an error.
    """
    chosen = structure.signature.sorts if sorts is None else sorts
    seen: dict[str, tuple[str, Element]] = {}
    declared = structure.signature.operation_table
    for sort in chosen:
        for element in structure.elements(sort):
            name = constant_name(sort, element)
            if name in seen or name in declared:
                raise StructureError(
                    f"the constant name {name} is not unique for {element!r} of sort {sort}"
                )
            seen[name] = (sort, element)


def hard_coding_sequents(
    structure: Structure, sorts: tuple[str, ...] | None = None
) -> list[Sequent]:
    """The sequents that pin a finite structure down, without the constant declarations.

    ``sorts`` restricts the closure and distinctness axioms, and the operation and
    predicate tables, to symbols whose sorts are all listed.
    """
    chosen = structure.signature.sorts if sorts is None else sorts
    check_constant_names(structure, chosen)
    sequents: list[Sequent] = []

    def name(sort: str, element: Element) -> App:
        return constant(constant_name(sort, element))

    for sort in chosen:
        elements = structure.elements(sort)
        x = Var("x", sort)
        sequents.append(
            Sequent(
                (x,), TOP, disjunction(Eq(x, name(sort, e)) for e in elements), f"closure:{sort}"
            )
        )
        for left, right in combinations(elements, 2):
            sequents.append(
                Sequent((), Eq(name(sort, left), name(sort, right)), BOTTOM, f"distinct:{sort}")
            )
    for op in structure.signature.operations:
        if not {*op.args, op.result} <= set(chosen):
            continue
        for args in product(*(structure.elements(sort) for sort in op.args)):
            term = App(op.name, tuple(name(s, a) for s, a in zip(op.args, args, strict=True)))
            value = name(op.result, structure.apply(op.name, args))
            sequents.append(Sequent((), TOP, Eq(term, value), f"table:{op.name}"))
    for pred in structure.signature.predicates:
        if not set(pred.args) <= set(chosen):
            continue
        for args in product(*(structure.elements(sort) for sort in pred.args)):
            atom = Pred(pred.name, tuple(name(s, a) for s, a in zip(pred.args, args, strict=True)))
            if structure.holds(pred.name, args):
                sequents.append(Sequent((), TOP, atom, f"holds:{pred.name}"))
            else:
                sequents.append(Sequent((), atom, BOTTOM, f"fails:{pred.name}"))
    return sequents


def constant_operations(
    structure: Structure, sorts: tuple[str, ...] | None = None
) -> list[Operation]:
    """One constant symbol for each element of each chosen finite sort."""
    chosen = structure.signature.sorts if sorts is None else sorts
    check_constant_names(structure, chosen)
    return [
        Operation(constant_name(sort, element), (), sort)
        for sort in chosen
        for element in structure.elements(sort)
    ]


def hard_code(structure: Structure, name: str) -> Theory:
    """The coherent theory whose set-models are the structures isomorphic to this one.

    The reduct of any model to the original signature is isomorphic to ``structure``,
    by the unique isomorphism that sends each element to the value of its constant.
    """
    base = Theory(name, structure.signature)
    return base.extend(
        name,
        operations=constant_operations(structure),
        sequents=hard_coding_sequents(structure),
    )


def with_constants(structure: Structure, sorts: tuple[str, ...] | None = None) -> Structure:
    """Expand a structure so that each element's constant denotes that element."""
    constants = constant_operations(structure, sorts)
    values = {
        constant_name(sort, element): element
        for sort in (structure.signature.sorts if sorts is None else sorts)
        for element in structure.elements(sort)
    }

    def denote(value: Element) -> Callable[[tuple[Element, ...]], Element]:
        return lambda _args: value

    return structure.expand(
        structure.signature.extend(operations=constants),
        operations={op.name: denote(values[op.name]) for op in constants},
    )
