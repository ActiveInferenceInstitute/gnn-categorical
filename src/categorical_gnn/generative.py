"""Discrete generative models as models of a coherent theory.

A model class is fixed by a shape: how many hidden states, outcomes and actions there
are, and which tensors the model carries. Following Section 4 of arXiv:2604.15100,
three theories are built over one arithmetic.

The architecture theory hard codes the index sets and the arithmetic and declares one
operation per tensor. Its set-models over the chosen arithmetic are all assignments of
values to the tensor entries, as the models of the paper's dense architecture are all
weight assignments.

The stochastic theory adds one sequent per probability tensor saying that each column
has non-negative entries whose sum is accepted by the arithmetic's ``unit`` predicate.
The paper's networks are deterministic and need nothing of the kind. These sequents are
this package's extension, and they are coherent because they are stated with the hard
coded arithmetic and a free variable for each conditioning index.

The fixed theory identifies each tensor entry with a constant, which is the weight
fixing of Theorem 4.14. Its only model over the chosen arithmetic is the authored one.

The evaluation interpretation sends the theory of outcome laws into the stochastic
theory by defining the predicted outcome probabilities as terms. Its reduct takes a
generative model to the outcome law it entails. This is prediction. It is not
variational or Bayesian inversion, which needs division and is not a reduct.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import product
from typing import Any

from .arithmetic import ARITHMETIC, Arithmetic, R
from .hardcode import constant_name, constant_operations, hard_coding_sequents
from .logic import (
    TOP,
    App,
    Eq,
    Operation,
    Pred,
    Sequent,
    Signature,
    Term,
    Theory,
    Var,
    constant,
)
from .morphisms import Interpretation
from .structures import Element, Structure

STATE, OUTCOME, ACTION = "S", "O", "U"

type Tensor = Sequence[Any]


class ShapeError(ValueError):
    """A set of tensors does not have the shape of a supported generative model."""


@dataclass(frozen=True, slots=True)
class Parameter:
    """A tensor of the model: its name, the index sort of each axis, and its law axis.

    ``law_axis`` is the axis along which entries form a probability distribution for
    each fixed value of the other axes, or ``None`` for an unconstrained tensor.
    """

    name: str
    axes: tuple[str, ...]
    law_axis: int | None


@dataclass(frozen=True)
class Shape:
    """Index-set sizes and the tensors a discrete generative model carries."""

    sizes: Mapping[str, int]
    parameters: tuple[Parameter, ...]

    def __post_init__(self) -> None:
        reserved = {op.name for op in ARITHMETIC.operations} | {R}
        if clash := set(self.sizes) & reserved:
            raise ShapeError(f"index sorts {sorted(clash)} clash with the arithmetic")
        if any(":" in sort for sort in self.sizes):
            raise ShapeError("an index sort name cannot contain a colon")
        names = [parameter.name for parameter in self.parameters]
        if len(set(names)) != len(names):
            raise ShapeError("a tensor is listed twice")
        for parameter in self.parameters:
            if missing := set(parameter.axes) - set(self.sizes):
                raise ShapeError(f"{parameter.name} is indexed by unknown sorts {sorted(missing)}")
            if parameter.name in reserved or ":" in parameter.name:
                raise ShapeError(f"the tensor name {parameter.name} clashes with the arithmetic")
            if parameter.law_axis is not None and not 0 <= parameter.law_axis < len(parameter.axes):
                raise ShapeError(f"{parameter.name} has no axis {parameter.law_axis}")

    def indices(self, sort: str) -> tuple[str, ...]:
        """The names of the elements of an index sort."""
        return tuple(f"{sort.lower()}{i}" for i in range(self.sizes[sort]))

    def parameter(self, name: str) -> Parameter:
        for parameter in self.parameters:
            if parameter.name == name:
                return parameter
        raise ShapeError(f"the shape has no tensor {name}")

    @property
    def entry_count(self) -> int:
        """The number of tensor entries, the dimension of the architecture."""
        total = 0
        for parameter in self.parameters:
            cells = 1
            for sort in parameter.axes:
                cells *= self.sizes[sort]
            total += cells
        return total


def dimensions(tensor: Tensor) -> tuple[int, ...]:
    """The dimensions of a rectangular nested sequence.

    A ragged sequence, where siblings differ in length or depth, is not a tensor and
    raises :class:`ShapeError`.
    """
    if not isinstance(tensor, (list, tuple)):
        return ()
    inner = {dimensions(item) for item in tensor}
    if len(inner) > 1:
        raise ShapeError("a tensor must be rectangular: its rows differ in length or depth")
    return (len(tensor), *(inner.pop() if inner else ()))


def entry(tensor: Tensor, index: Sequence[int]) -> Any:
    """Read one entry of a nested sequence."""
    value: Any = tensor
    for i in index:
        value = value[i]
    return value


def shape_of(tensors: Mapping[str, Tensor]) -> Shape:
    """Infer the shape of a single-factor discrete model from its tensors.

    The conventions are those of Generalized Notation Notation and of the FEP_Formal
    denotation: ``A[outcome, state]``, ``B[next, previous]`` or
    ``B[next, previous, action]``, ``C[outcome]``, ``D[state]`` and ``E[action]``.
    ``A``, ``B``, ``D`` and ``E`` are probability tensors along their first axis.
    ``C`` holds preferences on a scale the model chooses and is unconstrained.
    """
    dims = {name: dimensions(tensor) for name, tensor in tensors.items()}
    if "A" not in dims or len(dims["A"]) != 2:
        raise ShapeError("a likelihood tensor A[outcome, state] is required")
    sizes = {OUTCOME: dims["A"][0], STATE: dims["A"][1]}
    parameters = [Parameter("A", (OUTCOME, STATE), 0)]
    expected: dict[str, tuple[int, ...]] = {"A": dims["A"]}
    if "B" in dims:
        if len(dims["B"]) == 3:
            sizes[ACTION] = dims["B"][2]
            parameters.append(Parameter("B", (STATE, STATE, ACTION), 0))
            expected["B"] = (sizes[STATE], sizes[STATE], sizes[ACTION])
        else:
            parameters.append(Parameter("B", (STATE, STATE), 0))
            expected["B"] = (sizes[STATE], sizes[STATE])
    if "C" in dims:
        parameters.append(Parameter("C", (OUTCOME,), None))
        expected["C"] = (sizes[OUTCOME],)
    if "D" in dims:
        parameters.append(Parameter("D", (STATE,), 0))
        expected["D"] = (sizes[STATE],)
    if "E" in dims:
        if ACTION not in sizes:
            sizes[ACTION] = dims["E"][0]
        parameters.append(Parameter("E", (ACTION,), 0))
        expected["E"] = (sizes[ACTION],)
    if unknown := set(dims) - set(expected):
        raise ShapeError(f"unsupported tensors {sorted(unknown)}")
    for name, want in expected.items():
        if dims[name] != want:
            raise ShapeError(f"{name} has dimensions {dims[name]}, expected {want}")
    return Shape(sizes, tuple(parameters))


def fold_add(terms: Sequence[Term]) -> Term:
    """Sum terms from the left: ``add(add(t0, t1), t2)`` and so on.

    Floating point addition is not associative, so the order is part of the theory.
    """
    if not terms:
        return constant("zero")
    total = terms[0]
    for term in terms[1:]:
        total = App("add", (total, term))
    return total


@dataclass(frozen=True)
class GenerativeTheories:
    """The architecture, stochastic and fixed theories of one shape over one arithmetic."""

    shape: Shape
    arithmetic: Arithmetic

    @cached_property
    def index_sorts(self) -> tuple[str, ...]:
        return tuple(self.shape.sizes)

    @cached_property
    def base_signature(self) -> Signature:
        return ARITHMETIC.extend(sorts=self.index_sorts)

    @cached_property
    def base(self) -> Structure:
        """The index sets and the arithmetic, before any tensor is declared."""
        return self.arithmetic.structure().expand(
            self.base_signature,
            carriers={sort: self.shape.indices(sort) for sort in self.index_sorts},
        )

    @cached_property
    def hard_coded_sorts(self) -> tuple[str, ...]:
        """The sorts whose hard coding is written out in full."""
        return (*self.index_sorts, R) if self.arithmetic.finite else self.index_sorts

    def index(self, sort: str, position: int) -> App:
        """The constant that denotes an element of an index sort."""
        return constant(constant_name(sort, self.shape.indices(sort)[position]))

    def value(self, element: Element) -> App:
        """The constant that denotes an element of the arithmetic."""
        return constant(constant_name(R, element))

    @cached_property
    def architecture(self) -> Theory:
        """Hard coded index sets and arithmetic, with one free operation per tensor."""
        notes = []
        if not self.arithmetic.finite:
            notes.append(
                f"The hard coding of {self.arithmetic.name} ({self.arithmetic.cardinality}; "
                f"{self.arithmetic.logic} logic) is not written out. Models are taken over "
                "that arithmetic with each value constant denoting its value."
            )
        return Theory(f"Arch{dict(self.shape.sizes)}", self.base_signature).extend(
            f"Arch{dict(self.shape.sizes)}",
            operations=[
                *constant_operations(self.base, self.hard_coded_sorts),
                *(Operation(p.name, p.axes, R) for p in self.shape.parameters),
            ],
            sequents=hard_coding_sequents(self.base, self.hard_coded_sorts),
            notes=notes,
        )

    def law_sequents(self, parameter: Parameter) -> list[Sequent]:
        """Non-negativity and unit total for one probability tensor."""
        if parameter.law_axis is None:
            return []
        variables = tuple(Var(f"i{k}", sort) for k, sort in enumerate(parameter.axes))
        free = tuple(v for k, v in enumerate(variables) if k != parameter.law_axis)
        law_sort = parameter.axes[parameter.law_axis]
        summands = []
        for position in range(self.shape.sizes[law_sort]):
            args: list[Term] = list(variables)
            args[parameter.law_axis] = self.index(law_sort, position)
            summands.append(App(parameter.name, tuple(args)))
        return [
            Sequent(
                variables,
                TOP,
                Pred("nonneg", (App(parameter.name, variables),)),
                f"nonneg:{parameter.name}",
            ),
            Sequent(free, TOP, Pred("unit", (fold_add(summands),)), f"unit:{parameter.name}"),
        ]

    @cached_property
    def stochastic(self) -> Theory:
        """The architecture with every probability tensor constrained to be one."""
        return self.architecture.extend(
            f"Stoch{dict(self.shape.sizes)}",
            sequents=[s for p in self.shape.parameters for s in self.law_sequents(p)],
        )

    @cached_property
    def _theory_cache(self) -> dict[Any, Any]:
        """A per-instance memo for theories built on demand from this shape and arithmetic.

        Used by :func:`categorical_gnn.inversion._relation_theory`, which is a pure
        function of ``(self, name, sorts)`` but not cacheable with ``functools.cache``
        since ``Shape.sizes`` is typically an unhashable plain ``dict``.
        """
        return {}

    def cells(self, parameter: Parameter) -> Iterator[tuple[int, ...]]:
        """Every index of a tensor."""
        return product(*(range(self.shape.sizes[sort]) for sort in parameter.axes))

    def literals(self, tensors: Mapping[str, Tensor]) -> dict[str, dict[tuple[int, ...], Element]]:
        """Read tensors into the arithmetic, entry by entry."""
        self._require_shape(tensors)
        return {
            p.name: {
                cell: self.arithmetic.literal(entry(tensors[p.name], cell))
                for cell in self.cells(p)
            }
            for p in self.shape.parameters
        }

    def value_constants(self, tensors: Mapping[str, Tensor]) -> list[Operation]:
        """Constants for the values that appear in tensors and are not yet declared."""
        if self.arithmetic.finite:
            return []
        values: dict[str, Element] = {}
        for table in self.literals(tensors).values():
            for element in table.values():
                values.setdefault(constant_name(R, element), element)
        return [Operation(name, (), R) for name in values]

    def fixed(self, tensors: Mapping[str, Tensor], base: Theory | None = None) -> Theory:
        """Identify every tensor entry with its authored value (Theorem 4.14, fixing)."""
        theory = self.stochastic if base is None else base
        sequents = []
        for parameter in self.shape.parameters:
            table = self.literals(tensors)[parameter.name]
            for cell in self.cells(parameter):
                term = App(
                    parameter.name,
                    tuple(self.index(s, i) for s, i in zip(parameter.axes, cell, strict=True)),
                )
                sequents.append(
                    Sequent((), TOP, Eq(term, self.value(table[cell])), f"fix:{parameter.name}")
                )
        return theory.extend(
            f"Fixed({theory.name})", operations=self.value_constants(tensors), sequents=sequents
        )

    def model(
        self, tensors: Mapping[str, Tensor], *, also_naming: Mapping[str, Tensor] | None = None
    ) -> Structure:
        """The structure a set of tensors defines, over the signature of ``fixed``.

        Over an arithmetic that is not listed, the structure interprets a constant
        for each value in ``tensors``. Pass ``also_naming`` to add the constants of a
        second tensor set, so that the result can be tested against ``fixed`` of that
        set and the answer is a plain yes or no.
        """
        literals = self.literals(tensors)
        signature = self.fixed(tensors, self.architecture).signature
        extra = [] if also_naming is None else self.value_constants(also_naming)
        signature = signature.extend(operations=extra)
        named = {} if also_naming is None else self.literals(also_naming)
        position = {
            sort: {name: i for i, name in enumerate(self.shape.indices(sort))}
            for sort in self.index_sorts
        }
        operations: dict[str, Any] = {}
        for sort in self.hard_coded_sorts:
            for element in self.base.elements(sort):
                operations[constant_name(sort, element)] = lambda _a, v=element: v
        for table in (*literals.values(), *named.values()):
            for element in table.values():
                operations.setdefault(constant_name(R, element), lambda _a, v=element: v)
        for parameter in self.shape.parameters:
            operations[parameter.name] = lambda args, p=parameter, t=literals[parameter.name]: t[
                tuple(position[s][a] for s, a in zip(p.axes, args, strict=True))
            ]
        return self.base.expand(signature, operations=operations)

    def _require_shape(self, tensors: Mapping[str, Tensor]) -> None:
        for parameter in self.shape.parameters:
            want = tuple(self.shape.sizes[sort] for sort in parameter.axes)
            if parameter.name not in tensors or dimensions(tensors[parameter.name]) != want:
                raise ShapeError(f"{parameter.name} must have dimensions {want}")

    @cached_property
    def outcome_laws(self) -> Theory:
        """The theory of a probability law on outcomes: the dataset side of evaluation."""
        return self.outcome_laws_on(OUTCOME)

    def outcome_laws_on(self, sort: str) -> Theory:
        """The theory of a probability law ``p`` on one index sort of the shape.

        For a model with several outcome modalities there is one such theory for each
        modality. The theory is named ``OutcomeLaw`` for the sort ``O`` and
        ``OutcomeLaw(sort)`` otherwise.
        """
        if sort not in self.shape.sizes:
            raise ShapeError(f"the shape has no index sort {sort}")
        signature = ARITHMETIC.extend(sorts=(sort,))
        base = self.arithmetic.structure().expand(
            signature, carriers={sort: self.shape.indices(sort)}
        )
        sorts = (sort, R) if self.arithmetic.finite else (sort,)
        p = Parameter("p", (sort,), 0)
        name = "OutcomeLaw" if sort == OUTCOME else f"OutcomeLaw({sort})"
        return Theory(name, signature).extend(
            name,
            operations=[*constant_operations(base, sorts), Operation("p", (sort,), R)],
            sequents=[*hard_coding_sequents(base, sorts), *self.law_sequents(p)],
        )

    @cached_property
    def evaluation(self) -> Interpretation:
        """Interpret an outcome law as the prediction ``p(o) = Σ_s A(o, s) · D(s)``.

        This is a translation of symbols. It sends the law sequents of
        ``outcome_laws`` to consequences of ``stochastic`` when the arithmetic is a
        commutative semiring whose ``unit`` holds only of one, such as the rationals.
        Over floating point or the grid arithmetic it need not: use
        :meth:`~categorical_gnn.morphisms.Interpretation.unpreserved` to see which
        translated sequents fail in a given model.
        """
        self.shape.parameter("A")
        self.shape.parameter("D")
        return self.evaluation_of("A", {STATE: "D"})

    def prior_of(self, sort: str) -> Parameter:
        """The one probability vector of the shape indexed by ``sort`` alone."""
        found = [p for p in self.shape.parameters if p.axes == (sort,) and p.law_axis == 0]
        if len(found) != 1:
            raise ShapeError(
                f"the shape has {len(found)} probability vectors over {sort}; "
                "evaluation needs exactly one prior for each state axis of the likelihood"
            )
        return found[0]

    def evaluation_of(
        self, likelihood: str, priors: Mapping[str, str] | None = None
    ) -> Interpretation:
        """Interpret a law on one modality as the prediction through one likelihood tensor.

        The likelihood ``L[o, s_1, ..., s_k]`` must be a probability tensor along its
        first axis. The law symbol is sent to

            ``p(o) = Σ L(o, s_1, ..., s_k) · D_1(s_1) · ... · D_k(s_k)``

        where ``D_i`` is the prior of the ``i``-th state axis: the tensor named by
        ``priors`` for that sort, or else the only probability vector over it
        (:meth:`prior_of`). A named prior must be a probability vector over its sort,
        and ``priors`` may name only state sorts of the likelihood. The products are
        nested from the left,
        ``mul(mul(L, D_1), D_2)``, and the sum is folded from the left over the state
        indices in row-major order, the last axis varying fastest. Both orders are part
        of the translation. With one state axis this is the term of :attr:`evaluation`.

        The priors enter as a product, so the prediction is the one a model makes when
        its state factors are independent a priori, which is how GNN's factorized
        examples declare them.
        """
        tensor = self.shape.parameter(likelihood)
        if tensor.law_axis != 0 or len(tensor.axes) < 2:
            raise ShapeError(
                f"{likelihood} is not a likelihood: it needs an outcome axis first, "
                "as its law axis, and at least one state axis"
            )
        outcome, states = tensor.axes[0], tensor.axes[1:]
        chosen = dict(priors or {})
        if unused := sorted(set(chosen) - set(states)):
            raise ShapeError(f"{unused} are not state axes of {likelihood}, which has {states}")
        factors = []
        for sort in states:
            prior = self.shape.parameter(chosen[sort]) if sort in chosen else self.prior_of(sort)
            if prior.axes != (sort,) or prior.law_axis != 0:
                raise ShapeError(f"{prior.name} is not a probability vector over {sort}")
            factors.append(prior)
        o = Var("o", outcome)
        summands = []
        for cell in product(*(range(self.shape.sizes[sort]) for sort in states)):
            indices = [self.index(sort, i) for sort, i in zip(states, cell, strict=True)]
            term: Term = App(likelihood, (o, *indices))
            for prior, index in zip(factors, indices, strict=True):
                term = App("mul", (term, App(prior.name, (index,))))
            summands.append(term)
        return Interpretation(
            self.outcome_laws_on(outcome),
            self.stochastic,
            operations={"p": ((o,), fold_add(summands))},
        )

    def enumerate_architecture(self) -> Iterator[dict[str, Any]]:
        """Every tensor assignment over a finite arithmetic, as nested tuples of elements.

        The count is ``|R| ** entry_count``. Use only with a tiny arithmetic and shape.
        """
        carrier = self.base.elements(R)
        slots = [(p, cell) for p in self.shape.parameters for cell in self.cells(p)]
        for values in product(carrier, repeat=len(slots)):
            tables: dict[str, dict[tuple[int, ...], Element]] = {}
            for (parameter, cell), value in zip(slots, values, strict=True):
                tables.setdefault(parameter.name, {})[cell] = value
            yield {
                p.name: _nest(tables[p.name], tuple(self.shape.sizes[s] for s in p.axes))
                for p in self.shape.parameters
            }

    @cached_property
    def _law_columns(self) -> dict[int, tuple[tuple[Element, ...], ...]]:
        """Every law-respecting column of each length a law axis of the shape uses.

        A column is non-negative in every entry and ``unit`` under the arithmetic's own
        ``add`` folded over it. Caching by length lets every parameter and every free
        cell of a law axis reuse the same columns.
        """
        carrier = self.base.elements(R)
        lengths = {
            self.shape.sizes[p.axes[p.law_axis]]
            for p in self.shape.parameters
            if p.law_axis is not None
        }
        columns: dict[int, tuple[tuple[Element, ...], ...]] = {}
        for length in lengths:
            found = []
            for entries in product(carrier, repeat=length):
                if all(self.arithmetic.nonneg(e) for e in entries):
                    total = entries[0]
                    for entry in entries[1:]:
                        total = self.arithmetic.add(total, entry)
                    if self.arithmetic.unit(total):
                        found.append(entries)
            columns[length] = tuple(found)
        return columns

    def _law_respecting_tables(
        self, parameter: Parameter
    ) -> Iterator[dict[tuple[int, ...], Element]]:
        """Every table of one tensor that is a law, generated directly from its columns.

        For an unconstrained tensor this is every table over the carrier, as in
        :meth:`enumerate_architecture`. For a tensor with a law axis, only the free
        cells vary over the columns of :attr:`_law_columns`, instead of filtering the
        full cartesian product of entries, which is sparse once the law holds.
        """
        if parameter.law_axis is None:
            cells = list(self.cells(parameter))
            carrier = self.base.elements(R)
            for values in product(carrier, repeat=len(cells)):
                yield dict(zip(cells, values, strict=True))
            return
        law_sort = parameter.axes[parameter.law_axis]
        columns = self._law_columns[self.shape.sizes[law_sort]]
        free_axes = [sort for i, sort in enumerate(parameter.axes) if i != parameter.law_axis]
        free_cells = list(product(*(range(self.shape.sizes[s]) for s in free_axes)))
        for choice in product(columns, repeat=len(free_cells)):
            table: dict[tuple[int, ...], Element] = {}
            for free_cell, column in zip(free_cells, choice, strict=True):
                for law_index, value in enumerate(column):
                    cell = list(free_cell)
                    cell.insert(parameter.law_axis, law_index)
                    table[tuple(cell)] = value
            yield table

    def enumerate_stochastic_architecture(self) -> Iterator[dict[str, Any]]:
        """Every tensor assignment that is a model of the stochastic theory.

        Equivalent to filtering :meth:`enumerate_architecture` by
        ``self.model(tensors).is_model(self.stochastic)``, but generated directly from
        the law-respecting columns of each tensor instead of the full cartesian product
        of every entry, which is sparse once the law holds. Use only with a finite
        arithmetic.
        """
        per_parameter = [(p, list(self._law_respecting_tables(p))) for p in self.shape.parameters]
        for combo in product(*(tables for _, tables in per_parameter)):
            yield {
                p.name: _nest(table, tuple(self.shape.sizes[s] for s in p.axes))
                for (p, _), table in zip(per_parameter, combo, strict=True)
            }


def _nest(table: Mapping[tuple[int, ...], Element], dims: tuple[int, ...]) -> Any:
    def build(prefix: tuple[int, ...]) -> Any:
        if len(prefix) == len(dims):
            return table[prefix]
        return tuple(build((*prefix, i)) for i in range(dims[len(prefix)]))

    return build(())


def exact(arithmetic: Arithmetic) -> Arithmetic:
    """An arithmetic whose ``literal`` accepts elements of its own carrier unchanged.

    Enumerated tensors already hold carrier elements, not floats to be read.
    """
    from dataclasses import replace

    return replace(arithmetic, literal=lambda x: x)
