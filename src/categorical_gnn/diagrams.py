"""Diagram objects for generative models: schema graphs, string diagrams and theory counts.

Three kinds of object are built here.

* The schema graph of a presented category is a ``networkx`` multigraph with the objects
  as nodes and the generating arrows as keyed edges. When the graph is acyclic and the
  presentation has no equations, the category it presents is the free category on the
  graph, and its hom-set sizes are path counts that this module computes exactly.
* String diagrams in DisCoPy's Markov category (``discopy.markov``) draw one step of a
  discrete generative model: the prior ``D``, a copy of the state, the likelihood ``A``
  and, when the model has a transition tensor, ``B`` with the action ``E``.
* A theory summary is a plain dictionary of counts for tables.

Evaluation of a string diagram is an explicit recursive evaluator over the layers of the
diagram, not a ``discopy.Functor``. DisCoPy's tensor and matrix functors carry numeric
array entries and do not carry :class:`fractions.Fraction` values exactly, and the checks
here are claimed exact. Each layer ``left @ box @ right`` is interpreted as an exact
stochastic matrix applied to the middle block of wires. The evaluator covers the generators
``Box``, ``Copy``, ``Discard`` and ``Swap`` of the Markov category and is instance-checked
against direct computation, not proved.

Tensor index convention: a box named like a tensor reads ``tensor[cod..., dom...]``, the
codomain indices first. This is the GNN convention ``A[outcome, state]``,
``B[next, previous, action]``, ``D[state]`` and ``E[action]``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from fractions import Fraction
from itertools import product
from typing import Any

import networkx as nx
from discopy import markov

from .category import Presentation
from .generative import ACTION, OUTCOME, STATE, Shape, ShapeError, Tensor, entry
from .logic import Theory, fragment

type Law = dict[tuple[int, ...], Fraction]
type Kernel = dict[tuple[int, ...], Law]


class DiagramError(ValueError):
    """A diagram cannot be built or evaluated as requested."""


# ----------------------------------------------------------------------------------------
# Schema graphs


def schema_graph(presentation: Presentation) -> nx.MultiDiGraph[str]:
    """The graph of a presentation: objects as nodes, generating arrows as keyed edges.

    Each edge is keyed by the arrow name and carries the attribute ``name``. Equations
    are not part of the graph.
    """
    graph: nx.MultiDiGraph[str] = nx.MultiDiGraph(name=presentation.name)
    graph.add_nodes_from(presentation.objects)
    for arrow in presentation.arrows:
        graph.add_edge(arrow.source, arrow.target, key=arrow.name, name=arrow.name)
    return graph


def is_acyclic(presentation: Presentation) -> bool:
    """Whether the schema graph has no directed cycle. A loop arrow is a cycle."""
    return bool(nx.is_directed_acyclic_graph(schema_graph(presentation)))


def schema_counts(presentation: Presentation) -> dict[str, int]:
    """Counts of objects, generating arrows and equations, plus loops and parallel pairs."""
    graph = schema_graph(presentation)
    loops = sum(1 for _ in nx.selfloop_edges(graph))
    pairs: dict[tuple[str, str], int] = defaultdict(int)
    for arrow in presentation.arrows:
        pairs[arrow.source, arrow.target] += 1
    return {
        "objects": len(presentation.objects),
        "arrows": len(presentation.arrows),
        "equations": len(presentation.equations),
        "loops": loops,
        "parallel_extra": sum(count - 1 for count in pairs.values()),
    }


def free_hom_sizes(presentation: Presentation) -> dict[tuple[str, str], int]:
    """Hom-set sizes of the free category on an acyclic schema graph.

    ``result[a, b]`` is the number of paths from ``a`` to ``b``, counting the empty path
    at each object, so ``result[a, a] == 1``. Parallel arrows give distinct paths. The
    counts are exact integers, computed by dynamic programming over a topological order.
    This is the size of the presented category only when the presentation has no
    equations; with equations it is an upper bound for each hom-set.

    Raises :class:`DiagramError` when the graph has a cycle, where the free category is
    infinite.
    """
    graph = schema_graph(presentation)
    if not nx.is_directed_acyclic_graph(graph):
        raise DiagramError(f"{presentation.name} has a cycle: its free category is infinite")
    order = list(nx.topological_sort(graph))
    sizes: dict[tuple[str, str], int] = {}
    for source in presentation.objects:
        reach = dict.fromkeys(presentation.objects, 0)
        reach[source] = 1
        for node in order:
            if reach[node] == 0:
                continue
            for _, target in graph.out_edges(node):
                reach[target] += reach[node]
        for target, count in reach.items():
            sizes[source, target] = count
    return sizes


def free_category_size(presentation: Presentation) -> int:
    """The total number of arrows of the free category on an acyclic schema graph."""
    return sum(free_hom_sizes(presentation).values())


# ----------------------------------------------------------------------------------------
# String diagrams


def _wire_types(shape: Shape) -> tuple[Any, Any, Any]:
    state = markov.Ty(STATE)
    outcome = markov.Ty(OUTCOME)
    action = markov.Ty(ACTION)
    return state, outcome, action


def _has(shape: Shape, name: str) -> bool:
    return any(p.name == name for p in shape.parameters)


def _need(shape: Shape, *names: str) -> None:
    for name in names:
        if not _has(shape, name):
            raise ShapeError(f"the diagram needs the tensor {name}")


def generative_diagram(shape: Shape) -> Any:
    """One step of the discrete generative model as a DisCoPy Markov diagram.

    Boxes are ``D : I -> S`` and ``A : S -> O``, and with a transition tensor
    ``B : S @ U -> S``, or ``B : S -> S`` when ``B`` has no action axis, and
    ``E : I -> U`` when the shape has an action prior. The prior is copied: one copy goes
    through the likelihood and the other is the current state, or through ``B`` to the
    next state. The codomain is ``O @ S`` in every case. Without ``E`` but with an action
    axis on ``B``, the action ``U`` is an input wire and the domain is ``U``. When ``B``
    has no action axis the action prior ``E`` plays no part in one step and is not drawn.
    """
    _need(shape, "A", "D")
    state, outcome, action = _wire_types(shape)
    prior = markov.Box("D", markov.Ty(), state)
    likelihood = markov.Box("A", state, outcome)
    if not _has(shape, "B"):
        return prior >> markov.Copy(state) >> (likelihood @ markov.Id(state))
    axes = shape.parameter("B").axes
    if len(axes) == 2:
        transition = markov.Box("B", state, state)
        return prior >> markov.Copy(state) >> (likelihood @ transition)
    transition = markov.Box("B", state @ action, state)
    if _has(shape, "E"):
        start = prior @ markov.Box("E", markov.Ty(), action)
    else:
        start = prior @ markov.Id(action)
    return start >> (markov.Copy(state) @ markov.Id(action)) >> (likelihood @ transition)


def predictive_diagram(shape: Shape) -> Any:
    """The prediction ``D ; A : I -> O``, the diagram of the evaluation reduct."""
    _need(shape, "A", "D")
    state, outcome, _ = _wire_types(shape)
    return markov.Box("D", markov.Ty(), state) >> markov.Box("A", state, outcome)


def likelihood_diagram(shape: Shape, likelihood: str, priors: Sequence[str]) -> Any:
    """The prediction through one likelihood of a factorized model, as a Markov diagram.

    The priors are boxes side by side, one for each state axis of the likelihood, and
    the likelihood is one box from all of those wires to its outcome wire:
    ``(D_1 @ ... @ D_k) >> A``. Each wire is named after its index sort, so
    :func:`evaluate_law` takes ``shape.sizes`` as its sizes. With one state axis this is
    :func:`predictive_diagram` with other wire names.
    """
    tensor = shape.parameter(likelihood)
    if len(priors) != len(tensor.axes) - 1:
        raise DiagramError(f"{likelihood} has {len(tensor.axes) - 1} state axes, not {len(priors)}")
    start: Any = markov.Id(markov.Ty())
    domain: Any = markov.Ty()
    for name, sort in zip(priors, tensor.axes[1:], strict=True):
        if shape.parameter(name).axes != (sort,):
            raise DiagramError(f"{name} is not a vector over {sort}")
        start = start @ markov.Box(name, markov.Ty(), markov.Ty(sort))
        domain = domain @ markov.Ty(sort)
    return start >> markov.Box(likelihood, domain, markov.Ty(tensor.axes[0]))


def factorized_step_diagram(shape: Shape, roles: Mapping[str, str]) -> Any:
    """One step of a factorized generative model as a Markov diagram.

    Every state factor has its prior as a box. Each state wire is copied once for every
    likelihood that reads it and once more for the step itself. Each likelihood is one
    box from the copies of its state axes to its outcome wire. Each factor's copy for
    the step goes through its transition tensor, with the factor's control wire when the
    tensor has an action axis, or is passed on unchanged when the factor has no
    transition tensor. A control with a habit starts from the habit box. A control
    without one is an input wire of the diagram.

    The domain is the controls without a habit, in the order in which the transition
    tensors first name them. The codomain
    is the outcome wire of each likelihood in the order of the shape, then one wire for
    each state factor: the next state, or the current state where there is no
    transition. Wires are named after index sorts, so :func:`evaluate` takes
    ``shape.sizes``. A state factor needs exactly one prior, and a control read by two
    transitions is copied.
    """
    states = [sort for sort in shape.sizes if roles.get(sort) == "state"]
    likelihoods = [p for p in shape.parameters if p.name[0] == "A"]
    transitions = {p.axes[0]: p for p in shape.parameters if p.name[0] == "B"}
    habits = {p.axes[0]: p for p in shape.parameters if p.name[0] == "E"}
    priors: dict[str, str] = {}
    for sort in states:
        found = [p.name for p in shape.parameters if p.name[0] == "D" and p.axes == (sort,)]
        if len(found) != 1:
            raise DiagramError(f"the state factor {sort} has {len(found)} priors, not one")
        priors[sort] = found[0]
    controls = list(dict.fromkeys(p.axes[2] for p in transitions.values() if len(p.axes) == 3))
    uses = {sort: 1 + sum(p.axes[1:].count(sort) for p in likelihoods) for sort in states}
    uses.update(
        {
            c: sum(len(p.axes) == 3 and p.axes[2] == c for p in transitions.values())
            for c in controls
        }
    )

    start: Any = markov.Id(markov.Ty())
    copies: Any = markov.Id(markov.Ty())
    wires: list[str] = []
    for sort in (*states, *controls):
        ty = markov.Ty(sort)
        if sort in priors:
            start = start @ markov.Box(priors[sort], markov.Ty(), ty)
        elif sort in habits:
            start = start @ markov.Box(habits[sort].name, markov.Ty(), ty)
        else:
            start = start @ markov.Id(ty)
        copies = copies @ (markov.Copy(ty, uses[sort]) if uses[sort] > 1 else markov.Id(ty))
        wires += [sort] * uses[sort]

    free = {sort: [i for i, wire in enumerate(wires) if wire == sort] for sort in set(wires)}
    order: list[int] = []
    boxes: Any = markov.Id(markov.Ty())
    for tensor in likelihoods:
        domain: Any = markov.Ty()
        for sort in tensor.axes[1:]:
            if sort not in priors:
                raise DiagramError(f"{tensor.name} reads {sort}, which is not a state factor")
            order.append(free[sort].pop(0))
            domain = domain @ markov.Ty(sort)
        boxes = boxes @ markov.Box(tensor.name, domain, markov.Ty(tensor.axes[0]))
    for sort in states:
        order.append(free[sort].pop(0))
        ty = markov.Ty(sort)
        step = transitions.get(sort)
        if step is None:
            boxes = boxes @ markov.Id(ty)
        elif len(step.axes) == 2:
            boxes = boxes @ markov.Box(step.name, ty, ty)
        else:
            order.append(free[step.axes[2]].pop(0))
            boxes = boxes @ markov.Box(step.name, ty @ markov.Ty(step.axes[2]), ty)
    routed: Any = copies
    if order != sorted(order):
        routed = copies >> markov.Diagram.permutation(order, copies.cod)
    return start >> routed >> boxes


def _fraction(value: Any) -> Fraction:
    if isinstance(value, Fraction):
        return value
    if isinstance(value, float):
        return Fraction(repr(float(value)))
    return Fraction(value)


def _exact(tensor: Any) -> Any:
    if isinstance(tensor, (list, tuple)):
        return tuple(_exact(item) for item in tensor)
    return _fraction(tensor)


def exact_tensors(tensors: Mapping[str, Tensor]) -> dict[str, Any]:
    """Read tensors as exact rationals.

    A float is read as the decimal that ``repr`` prints, so an authored ``0.9`` becomes
    ``9/10`` and not the nearest binary fraction. Integers and fractions pass through.
    """
    return {name: _exact(tensor) for name, tensor in tensors.items()}


def _atoms(ty: Any) -> list[str]:
    return [ob.name for ob in ty.inside]


def _box_law(
    box: Any, tensors: Mapping[str, Any], sizes: Mapping[str, int], dom: tuple[int, ...]
) -> Law:
    """The exact output law of one generator on one input assignment."""
    if isinstance(box, markov.Discard):
        return {(): Fraction(1)}
    if isinstance(box, markov.Copy):
        width = len(box.dom)
        copies = len(box.cod) // width if width else 0
        return {dom * copies: Fraction(1)}
    if isinstance(box, markov.Swap):
        cut = len(box.left)
        return {dom[cut:] + dom[:cut]: Fraction(1)}
    if not isinstance(box, markov.Box):
        raise DiagramError(f"unsupported generator {box!r}")
    tensor = tensors.get(box.name)
    if tensor is None:
        raise DiagramError(f"no tensor for the box {box.name}")
    law: Law = {}
    for out in product(*(range(sizes[name]) for name in _atoms(box.cod))):
        value = entry(tensor, (*out, *dom))
        if value != 0:
            law[out] = value
    return law


def evaluate(diagram: Any, tensors: Mapping[str, Tensor], sizes: Mapping[str, int]) -> Kernel:
    """Interpret a Markov diagram as an exact stochastic matrix.

    ``sizes`` maps each wire type name (``"S"``, ``"O"``, ``"U"``) to its cardinality.
    The result sends each input assignment, a tuple of wire values, to the law over
    output assignments as a dictionary of exact fractions with zero entries dropped. A
    diagram with empty domain has the single input ``()``.

    The interpretation is the evaluator described in the module docstring. A box reads
    its tensor as ``tensor[cod..., dom...]``.
    """
    exact = exact_tensors(tensors)
    dom_sizes = [sizes[name] for name in _atoms(diagram.dom)]
    kernel: Kernel = {}
    for assignment in product(*(range(n) for n in dom_sizes)):
        state: Law = {assignment: Fraction(1)}
        for layer in diagram.inside:
            left, box = layer[0], layer[1]
            before, width = len(left), len(box.dom)
            step: Law = defaultdict(Fraction)
            for wires, weight in state.items():
                head = wires[:before]
                middle = wires[before : before + width]
                tail = wires[before + width :]
                for out, prob in _box_law(box, exact, sizes, middle).items():
                    step[head + out + tail] += weight * prob
            state = {wires: weight for wires, weight in step.items() if weight != 0}
        kernel[assignment] = state
    return kernel


def evaluate_law(diagram: Any, tensors: Mapping[str, Tensor], sizes: Mapping[str, int]) -> Law:
    """The output law of a diagram with empty domain."""
    if len(diagram.dom) != 0:
        raise DiagramError("a law needs a diagram with empty domain")
    return evaluate(diagram, tensors, sizes)[()]


def marginal(law: Law, wire: int) -> Law:
    """The marginal of a joint law on one output wire."""
    result: Law = defaultdict(Fraction)
    for wires, weight in law.items():
        result[(wires[wire],)] += weight
    return dict(result)


def predicted_outcome_law(tensors: Mapping[str, Tensor]) -> Law:
    """The law ``o -> sum_s A[o][s] D[s]`` computed directly, without any diagram."""
    exact = exact_tensors(tensors)
    likelihood, prior = exact["A"], exact["D"]
    law: Law = {}
    for o, row in enumerate(likelihood):
        total = sum((row[s] * prior[s] for s in range(len(prior))), Fraction(0))
        if total != 0:
            law[(o,)] = total
    return law


def diagram_summary(diagram: Any) -> dict[str, Any]:
    """Counts for a diagram: its boxes by name and its domain and codomain wire names."""
    names: dict[str, int] = defaultdict(int)
    for box in diagram.boxes:
        names[str(box.name)] += 1
    return {
        "layers": len(diagram.inside),
        "boxes": dict(sorted(names.items())),
        "dom": _atoms(diagram.dom),
        "cod": _atoms(diagram.cod),
    }


# ----------------------------------------------------------------------------------------
# Theory summary


def _arity_counts(theory: Theory) -> dict[int, int]:
    counts: dict[int, int] = defaultdict(int)
    for op in theory.signature.operations:
        counts[len(op.args)] += 1
    return dict(sorted(counts.items()))


def _family_counts(theory: Theory) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for sequent in theory.sequents:
        family = sequent.name.split(":", 1)[0] if sequent.name else "(unnamed)"
        counts[family] += 1
    return dict(sorted(counts.items()))


def theory_summary(theory: Theory) -> dict[str, Any]:
    """Plain counts for one theory, with deterministic key order.

    Keys: ``name``, ``fragment``, ``sorts``, ``operations``, ``operations_by_arity``
    (arity to count, ascending), ``predicates``, ``sequents`` and ``sequent_families``
    (name prefix before ``:`` to count, sorted by prefix; an unnamed sequent is counted
    under ``(unnamed)``).
    """
    return {
        "name": theory.name,
        "fragment": fragment(theory),
        "sorts": len(theory.signature.sorts),
        "operations": len(theory.signature.operations),
        "operations_by_arity": _arity_counts(theory),
        "predicates": len(theory.signature.predicates),
        "sequents": len(theory.sequents),
        "sequent_families": _family_counts(theory),
    }


def wire_names(diagram: Any) -> tuple[list[str], list[str]]:
    """The atomic wire type names of the domain and codomain."""
    return _atoms(diagram.dom), _atoms(diagram.cod)


def layers(diagram: Any) -> Sequence[tuple[int, Any, int]]:
    """Each layer as ``(wires to the left, box, wires to the right)``."""
    return [(len(layer[0]), layer[1], len(layer[2])) for layer in diagram.inside]
