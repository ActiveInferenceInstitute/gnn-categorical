"""Weight tying and structural fixing for generative models.

Theorem 4.14 of arXiv:2604.15100 (cited) obtains the presentation of a network with
tied or fixed weights from the presentation of the dense architecture by a coequalizer:
identifying two weights tightens the theory by one equation between closed terms, and
fixing a weight identifies it with a constant. :func:`morphisms.impose_equation` is that
step for presentations. This module applies it to the tensors of a discrete generative
model.

A *cell* is a tensor entry, written ``(parameter name, index tuple)``. Every entry has
the sort ``R``, so any two cells can be tied, whichever tensors they belong to.

Three families of constraint are provided.

* Equational constraints (:func:`tie`, :func:`fix_cells`, :func:`action_independent`,
  :func:`zero_pattern`, :func:`symmetric`) add unconditional equations between closed
  terms. Their effect on the parameter count is read off by union-find
  (:func:`dimension`).
* A constraint that is coherent but not equational (:func:`deterministic`) adds one
  finite disjunction per column. It is not counted by :func:`dimension`.
* :func:`satisfied_by` and :func:`count_models` decide satisfaction in a given tensor
  set and in every tensor set over a finite arithmetic.

The identity "the number of models of the tied and fixed architecture over an
arithmetic with ``n`` elements is ``n ** dimension``" is instance-checked by the test
suite on small shapes. It is the tensor analog of the paper's statement that the
models of the tied architecture are the networks that satisfy the constraints. It is
not a proof, and :func:`count_models` is an enumeration whose cost is
``|R| ** entry_count``.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterator, Mapping
from fractions import Fraction
from itertools import chain, product
from typing import NamedTuple

from .arithmetic import R
from .generative import (
    GenerativeTheories,
    Parameter,
    ShapeError,
    Tensor,
    dimensions,
    entry,
    exact,
)
from .hardcode import constant_name
from .logic import (
    TOP,
    And,
    App,
    Bottom,
    Eq,
    Exists,
    Formula,
    LogicError,
    Operation,
    Or,
    Pred,
    Sequent,
    Term,
    Theory,
    Top,
    Var,
    conjunction,
    constant,
    disjunction,
)
from .morphisms import impose_equation
from .structures import Element, Structure

type Cell = tuple[str, tuple[int, ...]]

_FRACTION = re.compile(r"Fraction\((-?[0-9]+), ([0-9]+)\)")


class TyingError(ValueError):
    """A cell, a mask or a constraint is not valid for the given shape."""


class CellClass(NamedTuple):
    """A set of cells that a theory forces to be equal, and the value it fixes them to.

    ``value`` is the name of the constant the class is fixed to, or ``None`` when the
    class is free.
    """

    cells: tuple[Cell, ...]
    value: str | None


# -- cells ----------------------------------------------------------------------


def all_cells(theories: GenerativeTheories) -> list[Cell]:
    """Every cell of the shape, tensor by tensor, in row-major order."""
    return [
        (parameter.name, cell)
        for parameter in theories.shape.parameters
        for cell in theories.cells(parameter)
    ]


def _parameter(theories: GenerativeTheories, name: str) -> Parameter:
    try:
        return theories.shape.parameter(name)
    except ShapeError:
        raise TyingError(f"the shape has no tensor {name}") from None


def _check_cell(theories: GenerativeTheories, cell: Cell) -> Parameter:
    if not (isinstance(cell, tuple) and len(cell) == 2 and isinstance(cell[1], tuple | list)):
        raise TyingError(f"{cell!r} is not a cell, a pair of a tensor name and an index tuple")
    name, index = cell
    parameter = _parameter(theories, name)
    if len(index) != len(parameter.axes):
        raise TyingError(
            f"{name} has {len(parameter.axes)} axes, the index {index} has {len(index)}"
        )
    for position, sort in zip(index, parameter.axes, strict=True):
        if (
            not isinstance(position, int)
            or isinstance(position, bool)
            or not 0 <= position < theories.shape.sizes[sort]
        ):
            raise TyingError(f"the index {index} is outside {name}")
    return parameter


def cell_term(theories: GenerativeTheories, cell: Cell) -> App:
    """The closed term for one tensor entry: the tensor applied to index constants."""
    parameter = _check_cell(theories, cell)
    return App(
        parameter.name,
        tuple(theories.index(s, i) for s, i in zip(parameter.axes, cell[1], strict=True)),
    )


# -- tying and fixing -----------------------------------------------------------


def tie(theory: Theory, theories: GenerativeTheories, cells: list[Cell]) -> Theory:
    """Identify tensor entries pairwise along a chain ``c0 = c1, c1 = c2, ...``.

    Each equation is added with :func:`morphisms.impose_equation` and named
    ``tie:<parameter>`` after the parameter of its left cell. A repeated cell counts
    once, and fewer than two distinct cells leave the theory unchanged. Cells of
    different tensors can be tied, since every entry has sort ``R``.
    """
    for cell in cells:
        _check_cell(theories, cell)
    distinct = list(dict.fromkeys((name, tuple(index)) for name, index in cells))
    for left, right in zip(distinct, distinct[1:], strict=False):
        theory = impose_equation(
            theory, cell_term(theories, left), cell_term(theories, right), f"tie:{left[0]}"
        )
    return theory


def fix_cells(
    theory: Theory, theories: GenerativeTheories, fixes: Mapping[Cell, Element]
) -> Theory:
    """Fix chosen entries to elements of the arithmetic (Theorem 4.14, fixing).

    Each fixed entry gets the equation ``cell = value`` named ``fix:<parameter>``.
    The value's constant is declared in the result when the theory lacks it, as
    :meth:`GenerativeTheories.fixed` does for an arithmetic that is not listed.
    """
    carrier = theories.base.carriers[R]
    sequents = []
    operations: dict[str, Operation] = {}
    for cell, value in fixes.items():
        _check_cell(theories, cell)
        if value not in carrier:
            raise TyingError(f"{value!r} is not an element of {theories.arithmetic.name}")
        if theories.arithmetic.finite:
            # Name the carrier's own element: ``1.0`` and ``True`` equal ``1`` in Z/2 but
            # would name constants that the hard coding of the arithmetic does not contain.
            value = next(e for e in theories.base.elements(R) if e == value)
        name = constant_name(R, value)
        operations[name] = Operation(name, (), R)
        sequents.append(
            Sequent((), TOP, Eq(cell_term(theories, cell), theories.value(value)), f"fix:{cell[0]}")
        )
    return theory.extend(theory.name, operations=list(operations.values()), sequents=sequents)


def _renamed(theory: Theory, name: str) -> Theory:
    return Theory(name, theory.signature, theory.sequents, theory.notes)


def _describe(theories: GenerativeTheories, theory: Theory, text: str) -> str:
    free = dimension(theories, theory)
    return f"{text}; {free} of {theories.shape.entry_count} entries are free"


def action_independent(
    theories: GenerativeTheories, *, base: Theory | None = None
) -> tuple[Theory, str]:
    """Tie ``B[s', s, u]`` across all actions ``u`` for each ``(s', s)``.

    The result is ``base`` (the architecture by default) with one chain of equations
    per pair of states. It needs a transition tensor with an action axis.
    """
    parameter = _parameter(theories, "B")
    if len(parameter.axes) != 3:
        raise TyingError("B has no action axis")
    theory = theories.architecture if base is None else base
    actions = theories.shape.sizes[parameter.axes[2]]
    pairs = theories.shape.sizes[parameter.axes[0]] * theories.shape.sizes[parameter.axes[1]]
    for next_state, previous in _pairs(theories, parameter):
        theory = tie(theory, theories, [("B", (next_state, previous, u)) for u in range(actions)])
    theory = _renamed(theory, f"ActionIndependent({theory.name})")
    text = f"B[s', s, u] is the same for all {actions} actions u at each of {pairs} pairs (s', s)"
    return theory, _describe(theories, theory, text)


def _pairs(theories: GenerativeTheories, parameter: Parameter) -> Iterator[tuple[int, int]]:
    for first in range(theories.shape.sizes[parameter.axes[0]]):
        for second in range(theories.shape.sizes[parameter.axes[1]]):
            yield first, second


def _mask_cells(theories: GenerativeTheories, parameter: Parameter, mask: Tensor) -> list[Cell]:
    want = tuple(theories.shape.sizes[sort] for sort in parameter.axes)
    try:
        actual = dimensions(mask)
    except ShapeError as error:
        raise TyingError(f"the mask for {parameter.name} is ragged") from error
    if actual != want:
        raise TyingError(f"the mask for {parameter.name} has dimensions {actual}, expected {want}")
    return [(parameter.name, cell) for cell in theories.cells(parameter) if entry(mask, cell)]


def zero_pattern(
    theories: GenerativeTheories, parameter: str, mask: Tensor, *, base: Theory | None = None
) -> tuple[Theory, str]:
    """Fix the entries of a tensor selected by ``mask`` to zero (sparsity).

    ``mask`` is a nested sequence with the dimensions of the tensor; an entry that is
    true is fixed to the arithmetic's zero.
    """
    chosen = _parameter(theories, parameter)
    cells = _mask_cells(theories, chosen, mask)
    zero = theories.arithmetic.zero
    theory = fix_cells(
        theories.architecture if base is None else base, theories, dict.fromkeys(cells, zero)
    )
    theory = _renamed(theory, f"ZeroPattern({parameter}, {theory.name})")
    text = f"{len(cells)} entries of {parameter} are zero"
    return theory, _describe(theories, theory, text)


def deterministic(
    theories: GenerativeTheories, parameter: str, *, base: Theory | None = None
) -> tuple[Theory, str]:
    """Require every column of a probability tensor to be a point mass.

    For the tensor ``P`` with law axis ``k`` the sequent ``point:P`` is, in the context
    of the other axes ``ctx``,

        ``⊤ ⊢_ctx ⋁_i ( P(c_i, ctx) = one ∧ ⋀_{j≠i} P(c_j, ctx) = zero )``

    where ``c_0, c_1, ...`` are the constants of the law axis. It is a finite
    disjunction of finite conjunctions of equations between terms, so it is coherent
    and needs no quantifier. Requiring the other entries to be zero, and not only one
    entry to be one, makes the sequent exact in every arithmetic: without the zeros,
    ``(1, 1, 2)`` over ``Z/3`` would pass as a column that sums to one. Over the
    rationals with the stochastic constraints the two readings agree.
    """
    chosen = _parameter(theories, parameter)
    if chosen.law_axis is None:
        raise TyingError(f"{parameter} has no law axis, so it has no columns to be point masses")
    axis = chosen.law_axis
    variables = tuple(Var(f"i{k}", sort) for k, sort in enumerate(chosen.axes))
    context = tuple(v for k, v in enumerate(variables) if k != axis)
    size = theories.shape.sizes[chosen.axes[axis]]

    def column(position: int) -> Term:
        args: list[Term] = list(variables)
        args[axis] = theories.index(chosen.axes[axis], position)
        return App(parameter, tuple(args))

    cases: list[Formula] = []
    for winner in range(size):
        parts: list[Formula] = [
            Eq(column(position), constant("one" if position == winner else "zero"))
            for position in range(size)
        ]
        cases.append(conjunction(parts))
    sequent = Sequent(context, TOP, disjunction(cases), f"point:{parameter}")
    theory = (theories.architecture if base is None else base).extend(
        f"Deterministic({parameter})", sequents=[sequent]
    )
    columns = 1
    for k, sort in enumerate(chosen.axes):
        if k != axis:
            columns *= theories.shape.sizes[sort]
    text = f"each of the {columns} columns of {parameter} is a point mass over {size} outcomes"
    return theory, text


def symmetric(
    theories: GenerativeTheories, parameter: str = "B", *, base: Theory | None = None
) -> tuple[Theory, str]:
    """Tie ``P[i, j, ...]`` with ``P[j, i, ...]`` for a tensor whose first two axes agree.

    Any further axis, such as the action axis of ``B``, is carried along, so the
    transposition is imposed for each action separately.
    """
    chosen = _parameter(theories, parameter)
    if len(chosen.axes) < 2 or chosen.axes[0] != chosen.axes[1]:
        raise TyingError(f"{parameter} does not have two leading axes of one sort")
    theory = theories.architecture if base is None else base
    size = theories.shape.sizes[chosen.axes[0]]
    rest = [range(theories.shape.sizes[sort]) for sort in chosen.axes[2:]]
    equations = 0
    for i in range(size):
        for j in range(i + 1, size):
            for tail in product(*rest):
                theory = tie(
                    theory, theories, [(parameter, (i, j, *tail)), (parameter, (j, i, *tail))]
                )
                equations += 1
    theory = _renamed(theory, f"Symmetric({parameter}, {theory.name})")
    return theory, _describe(
        theories,
        theory,
        f"{parameter} is unchanged by exchanging its first two indices ({equations} equations)",
    )


# -- counting free entries ------------------------------------------------------


def _as_cell(theories: GenerativeTheories, term: Term) -> Cell | None:
    """Read a closed application of a tensor to index constants as a cell."""
    if not isinstance(term, App) or not term.args:
        return None
    try:
        parameter = theories.shape.parameter(term.op)
    except ShapeError:
        return None
    index = []
    for arg, sort in zip(term.args, parameter.axes, strict=True):
        if not isinstance(arg, App) or arg.args:
            return None
        names = [theories.index(sort, i).op for i in range(theories.shape.sizes[sort])]
        if arg.op not in names:
            return None
        index.append(names.index(arg.op))
    return parameter.name, tuple(index)


def _as_value(theories: GenerativeTheories, term: Term) -> str | None:
    """Read a constant of sort ``R`` as the canonical name of an element of the arithmetic."""
    if not isinstance(term, App) or term.args:
        return None
    if term.op == "zero":
        return constant_name(R, theories.arithmetic.zero)
    if term.op == "one":
        return constant_name(R, theories.arithmetic.one)
    return term.op if term.op.startswith(f"{R}:") else None


def cell_classes(theories: GenerativeTheories, theory: Theory) -> list[CellClass]:
    """The classes of cells that the equational sequents of a theory identify.

    Only sequents of the form ``⊤ ⊢ cell = cell`` (a tie) and ``⊤ ⊢ cell = value`` (a
    fix), with an empty context, are read; either side may come first. Other sequents,
    such as the law sequents or ``point:`` sequents, are not equational in the cells
    and are ignored. Classes are listed in the order of their first cell. A class that
    two different constants fix is a contradiction and raises :class:`TyingError`.
    Two constants that decode to equal elements, such as ``0.0`` and ``-0.0``, fix a
    class consistently.
    """
    cells = all_cells(theories)
    parent = {cell: cell for cell in cells}

    def find(cell: Cell) -> Cell:
        while parent[cell] != cell:
            parent[cell] = parent[parent[cell]]
            cell = parent[cell]
        return cell

    fixes: list[tuple[Cell, str]] = []
    for sequent in theory.sequents:
        if sequent.context or not isinstance(sequent.premise, Top):
            continue
        if not isinstance(sequent.conclusion, Eq):
            continue
        left, right = sequent.conclusion.left, sequent.conclusion.right
        first, second = _as_cell(theories, left), _as_cell(theories, right)
        if first is not None and second is not None:
            root_a, root_b = find(first), find(second)
            if root_a != root_b:
                parent[root_b] = root_a
        elif first is not None and (value := _as_value(theories, right)) is not None:
            fixes.append((first, value))
        elif second is not None and (value := _as_value(theories, left)) is not None:
            fixes.append((second, value))
    values: dict[Cell, str] = {}
    for cell, value in fixes:
        root = find(cell)
        if values.setdefault(root, value) != value and not _same_value(
            theories, values[root], value
        ):
            raise TyingError(
                f"the theory fixes one class of cells, containing {root}, to both "
                f"{values[root]} and {value}"
            )
    members: dict[Cell, list[Cell]] = {}
    for cell in cells:
        members.setdefault(find(cell), []).append(cell)
    return [CellClass(tuple(group), values.get(root)) for root, group in members.items()]


def class_value(theories: GenerativeTheories, group: CellClass) -> Element | None:
    """The element a class of cells is fixed to, or ``None`` when the class is free."""
    return None if group.value is None else _decode_value(theories, group.value)


def _same_value(theories: GenerativeTheories, first: str, second: str) -> bool:
    """Whether two value constants denote equal elements, such as ``0.0`` and ``-0.0``."""
    try:
        return bool(_decode_value(theories, first) == _decode_value(theories, second))
    except TyingError:
        return False


def dimension(theories: GenerativeTheories, theory_ties: Theory) -> int:
    """The number of free entries of the tied and fixed architecture.

    Tied entries merge into one class and a class fixed to a constant stops being
    free (:func:`cell_classes`). This is the parameter count of the tied architecture.
    Over a finite arithmetic with ``n`` elements, the number of models of a theory
    whose only constraints are ties and fixes is ``n ** dimension``, which the test
    suite instance-checks. Constraints that are not equational in the cells, such as
    the stochastic laws or :func:`deterministic`, are not counted.
    """
    return sum(1 for group in cell_classes(theories, theory_ties) if group.value is None)


# -- deciding satisfaction ------------------------------------------------------


def _decode_value(theories: GenerativeTheories, name: str) -> Element:
    """Recover the element that a value constant ``R:...`` names, and check the round trip."""
    text = name.partition(":")[2]
    fraction = _FRACTION.fullmatch(text)
    candidate: Element
    if fraction:
        candidate = Fraction(int(fraction.group(1)), int(fraction.group(2)))
    else:
        try:
            candidate = ast.literal_eval(text)
        except ValueError, SyntaxError:
            candidate = text
    if constant_name(R, candidate) != name or candidate not in theories.base.carriers[R]:
        raise TyingError(
            f"the constant {name} does not name an element of {theories.arithmetic.name}"
        )
    return candidate


def _interpret(theories: GenerativeTheories, structure: Structure, theory: Theory) -> Structure:
    """Expand a model so that it interprets every symbol of a theory.

    The missing symbols must be value constants of the arithmetic, which are decoded
    from their names. Anything else is an error.
    """
    missing = [op for op in theory.signature.operations if op.name not in structure.operations]
    values: dict[str, Element] = {}
    for op in missing:
        if op.args or op.result != R:
            raise TyingError(f"the model does not interpret the symbol {op.name}")
        values[op.name] = _decode_value(theories, op.name)
    signature = structure.signature.extend(operations=missing)
    if not signature.includes(theory.signature):
        raise TyingError(f"the model does not interpret the signature of {theory.name}")
    return structure.expand(
        signature, operations={name: _constant_function(value) for name, value in values.items()}
    )


def _constant_function(value: Element) -> Callable[[tuple[Element, ...]], Element]:
    return lambda _args: value


def satisfied_by(
    theories: GenerativeTheories, theory: Theory, tensors: Mapping[str, Tensor]
) -> tuple[bool, list[str]]:
    """Whether the model defined by ``tensors`` satisfies ``theory``, and which sequents fail.

    The model is :meth:`GenerativeTheories.model` of the tensors, extended with the
    value constants that the theory mentions and the tensors do not (for an arithmetic
    that is not listed, a theory fixed to a value that no tensor holds). The second
    component lists the name of every failing sequent, in order and with repeats.
    """
    structure = _interpret(theories, theories.model(tensors), theory)
    failing = [sequent.name for sequent, _witness in structure.violations(theory)]
    return not failing, failing


def _operations(formula: Formula) -> set[str]:
    """The operation symbols a formula applies."""
    match formula:
        case Top() | Bottom():
            return set()
        case Eq(left, right):
            return _term_operations(left) | _term_operations(right)
        case Pred(_, args):
            return {op for arg in args for op in _term_operations(arg)}
        case And(parts) | Or(parts):
            return {op for part in parts for op in _operations(part)}
        case Exists(_, body):
            return _operations(body)
    raise LogicError(f"not a coherent formula: {formula!r}")


def _term_operations(term: Term) -> set[str]:
    if isinstance(term, Var):
        return set()
    return {term.op}.union(*(_term_operations(arg) for arg in term.args))


def _reader(
    parameter: Parameter, tensor: Tensor, position: Mapping[str, Mapping[str, int]]
) -> Callable[[tuple[Element, ...]], Element]:
    """The operation that reads one tensor, by index constant name."""

    def read(args: tuple[Element, ...]) -> Element:
        index = tuple(position[s][str(a)] for s, a in zip(parameter.axes, args, strict=True))
        return entry(tensor, index)  # type: ignore[no-any-return]

    return read


def count_models(theories: GenerativeTheories, theory: Theory) -> int:
    """Count the tensor assignments over a finite arithmetic that satisfy ``theory``.

    This is exhaustive enumeration of :meth:`GenerativeTheories.enumerate_architecture`,
    so the cost is ``|R| ** entry_count`` structures, each checked against the
    sequents that mention a tensor. Sequents that mention no tensor are decided once,
    in the base structure, because every assignment shares it. Use it for tiny shapes.
    The count is instance evidence for a claim about models, not a proof of it.
    """
    if not theories.arithmetic.finite:
        raise TyingError("counting models needs a finite arithmetic")
    names = {parameter.name for parameter in theories.shape.parameters}
    dependent = [
        s for s in theory.sequents if names & (_operations(s.premise) | _operations(s.conclusion))
    ]
    independent = [s for s in theory.sequents if s not in dependent]
    reading = GenerativeTheories(theories.shape, exact(theories.arithmetic))
    assignments = reading.enumerate_architecture()
    first = next(assignments)
    template = _interpret(reading, reading.model(first), theory)
    if not all(template.satisfies(s) for s in independent):
        return 0
    position = {
        sort: {name: i for i, name in enumerate(theories.shape.indices(sort))}
        for sort in theories.index_sorts
    }
    count = 0
    for tensors in chain([first], assignments):
        readers = {p.name: _reader(p, tensors[p.name], position) for p in theories.shape.parameters}
        model = template.expand(template.signature, operations=readers)
        if all(model.satisfies(s) for s in dependent):
            count += 1
    return count


__all__ = [
    "Cell",
    "CellClass",
    "TyingError",
    "action_independent",
    "all_cells",
    "cell_classes",
    "cell_term",
    "class_value",
    "count_models",
    "deterministic",
    "dimension",
    "fix_cells",
    "satisfied_by",
    "symmetric",
    "tie",
    "zero_pattern",
]
