"""Models with several state factors, outcome modalities and control factors.

GNN writes a factorized model with one tensor for each modality and each state factor:
``A_m0[o_m0, s_f0, s_f1]``, ``B_f0[s_f0', s_f0, u]``, ``D_f0[s_f0]``, ``C_m0[o_m0]``.
:class:`~categorical_gnn.generative.Shape` and
:class:`~categorical_gnn.generative.GenerativeTheories` already allow any number of
index sorts and any tensors over them. What a factorized file needs is a rule that says
which variable indexes which axis. :func:`bind` is that rule. It never chooses a state
factor or a modality by size: two factors of equal size would be indistinguishable.

The rule, for a tensor named ``X_suffix`` (or plain ``X``, with the empty suffix):

* ``A``: the first axis is the observation variable with the same suffix. The other
  axes are the state variables joined to the tensor in ``Connections``, in the order
  the file declares them. If none is joined, they are all the state factors. If more
  are joined than the tensor has axes, only the state factors among them count.
* ``B``: the first two axes are the state variable with the same suffix, next state
  first. A third axis is the one action variable joined to the tensor in
  ``Connections``, or else the action variable with the same suffix, when the size it
  declares is the size of the axis. GNN files often declare the action taken, ``u``,
  with size one beside a tensor that has one slice per action. Such a variable is a
  value and not an index set, and the axis then has an index sort of its own, named
  ``U_suffix``, or ``U`` for the plain tensor.
* Where no variable has the tensor's suffix, the one variable of the right role joined
  to the tensor in ``Connections`` is used, a variable named ``..._prime`` not counting
  when there is another. This covers files that write ``s_t`` and ``o_t``.
* ``C``: the observation variable with the same suffix. ``D``: the state variable with
  the same suffix. ``E``: the action variable with the same suffix when its declared
  size is the size of the vector, or the control sort of the transition tensor with
  that suffix, or the only control sort, or, when no transition tensor has a control,
  the one action variable joined to it whose declared size is the size of the vector.

A *state factor* is a state variable that indexes a ``B`` or ``D`` tensor. Each sort is
named after its variable with the first letter in upper case, so ``s_f0`` gives
``S_f0``. Two variables of one role that answer to the same suffix make the binding of
a tensor with that suffix ambiguous, and it is refused.

Every size is then checked against the literal, and a literal that does not fit is
refused with the dimensions on both sides.

A three-axis transition literal is read in the order the file declares in
``ModelParameters``, under ``b_tensor_order_<suffix>`` or else ``b_tensor_order``: a
literal declared with the action axis first is moved into ``[next][previous][action]``
and recorded as ``action-outer``, and a declaration that the dimensions contradict is
refused. Without a declared order, a literal ``[k][n][n]`` over a factor of size ``n``
with ``k`` different from ``n`` can only be one matrix per action and is moved the same
way, and a literal with ``k`` equal to ``n`` is kept as it stands. In every case
:func:`action_outer` gives the other reading of a cubic literal that was kept, and the
stochastic theory decides which of them is a model, as for a single-factor ``B``.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import product
from pathlib import Path
from typing import Any

from . import diagrams, gnn_document, gnn_io, gnn_tying, markov
from .analysis import render_element
from .arithmetic import Arithmetic, decimal_rationals, float64
from .generative import GenerativeTheories, Parameter, Shape, ShapeError, dimensions
from .generative import entry as entry_of
from .gnn_io import FactorizedGnn, Variable

DECLARED, ACTION_OUTER = "declared", "action-outer"
_ORDERS = (
    "next_state_previous_state_action",
    "action_next_state_previous_state",
    "action_previous_state_next_state",
)


class FactorizedError(ValueError):
    """The tensors of a file cannot be bound to its variables."""


@dataclass(frozen=True)
class Bound:
    """A factorized model with every tensor axis bound to an index sort.

    ``tensors`` are in the axis order of ``shape``. ``roles`` gives each index sort the
    role ``state``, ``outcome`` or ``action``. ``readings`` records, for each transition
    tensor with an action axis, whether its literal was kept as ``declared`` or moved
    from ``action-outer``.
    """

    source: FactorizedGnn
    shape: Shape
    tensors: dict[str, Any]
    roles: dict[str, str]
    readings: dict[str, str]

    @property
    def likelihoods(self) -> tuple[str, ...]:
        """The likelihood tensors, one per outcome modality, in file order."""
        return tuple(p.name for p in self.shape.parameters if p.name[0] == "A")

    def sorts(self, role: str) -> tuple[str, ...]:
        """The index sorts with one role, in the order they were bound."""
        return tuple(sort for sort, kind in self.roles.items() if kind == role)


def _suffix(name: str) -> str:
    return name.partition("_")[2]


def _key(variable: Variable) -> str:
    """The suffix a tensor must carry to be about a variable.

    ``s_f0`` answers to ``f0``. The plain variables ``s``, ``o`` and ``u`` answer to the
    empty suffix of the plain tensors. Any other variable without an underscore, such as
    a time index, answers to no tensor.
    """
    if "_" in variable.name:
        return _suffix(variable.name)
    return "" if variable.name in ("s", "o", "u") else f"\0{variable.name}"


def _sort(variable: str) -> str:
    return variable[0].upper() + variable[1:]


class _Binder:
    def __init__(self, source: FactorizedGnn) -> None:
        self.source = source
        self.by_role: dict[str, dict[str, list[Variable]]] = {
            "state": {},
            "outcome": {},
            "action": {},
        }
        for variable in source.variables:
            self.by_role[variable.role].setdefault(_key(variable), []).append(variable)
        self.sizes: dict[str, int] = {}
        self.roles: dict[str, str] = {}
        self.controls: dict[str, str] = {}
        indexed = []
        for name in source.tensors:
            if name[0] in "BD":
                try:
                    indexed.append(self.variable(name, "state").name)
                except FactorizedError:
                    continue
        self.factors = [v for v in source.variables if v.role == "state" and v.name in indexed]

    def fail(self, tensor: str, message: str) -> FactorizedError:
        return FactorizedError(f"{self.source.path.name}: {tensor}: {message}")

    def use(self, tensor: str, sort: str, role: str, size: int) -> str:
        if self.sizes.setdefault(sort, size) != size:
            raise self.fail(
                tensor, f"the index sort {sort} has size {self.sizes[sort]} and {size} at once"
            )
        self.roles.setdefault(sort, role)
        return sort

    def named(self, tensor: str, role: str) -> Variable | None:
        """The variable of a role that answers to a tensor's suffix, if there is one."""
        found = self.by_role[role].get(_suffix(tensor), [])
        if len(found) > 1:
            raise self.fail(
                tensor,
                f"the {role} variables {[v.name for v in found]} all answer to the suffix "
                f"{_suffix(tensor)!r}",
            )
        return found[0] if found else None

    def variable(self, tensor: str, role: str) -> Variable:
        found = self.named(tensor, role)
        if found is not None:
            return found
        joined = self.joined(tensor, role)
        if len(joined) > 1:
            joined = [v for v in joined if not v.name.endswith("_prime")]
        if len(joined) == 1:
            return joined[0]
        raise self.fail(
            tensor,
            f"no {role} variable has the suffix {_suffix(tensor)!r}, and Connections joins "
            f"the tensor to {[v.name for v in joined]}; the {role} variables are "
            f"{sorted(v.name for v in self.source.variables if v.role == role)}",
        )

    def joined(self, tensor: str, role: str) -> list[Variable]:
        """The variables of one role joined to a tensor in ``Connections``, in file order."""
        linked = {a for a, _k, b in self.source.connections if b == tensor}
        linked |= {b for a, _k, b in self.source.connections if a == tensor}
        return [v for v in self.source.variables if v.role == role and v.name in linked]

    def axis(self, tensor: str, variable: Variable) -> str:
        if not variable.dimensions:
            raise self.fail(tensor, f"{variable.name} is declared without a size")
        return self.use(tensor, _sort(variable.name), variable.role, variable.dimensions[0])

    def likelihood(self, name: str, dims: tuple[int, ...]) -> tuple[str, ...]:
        outcome = self.axis(name, self.variable(name, "outcome"))
        states = self.joined(name, "state") or self.factors
        if len(states) != len(dims) - 1:
            # A file may also join the tensor to later copies of a state, such as the
            # states of a planning horizon. Those are not factors.
            states = [v for v in states if v in self.factors]
        if len(states) != len(dims) - 1:
            raise self.fail(
                name,
                f"has {len(dims) - 1} state axes and {len(states)} state variables to index "
                f"them ({[v.name for v in states]}); join the right ones to it in Connections",
            )
        return (outcome, *(self.axis(name, v) for v in states))

    def control(self, name: str, size: int) -> str:
        joined = self.joined(name, "action")
        same = self.named(name, "action") if _suffix(name) else None
        if len(joined) == 1 and joined[0].dimensions[:1] == (size,):
            sort = self.axis(name, joined[0])
        elif same is not None and same.dimensions[:1] == (size,):
            sort = self.axis(name, same)
        else:
            own = f"U_{_suffix(name)}" if _suffix(name) else "U"
            sort = self.use(name, own, "action", size)
        self.controls[_suffix(name)] = sort
        return sort

    def habit(self, name: str, size: int) -> str:
        same = self.named(name, "action")
        if same is not None and same.dimensions[:1] == (size,):
            return self.axis(name, same)
        if _suffix(name) in self.controls:
            return self.use(name, self.controls[_suffix(name)], "action", size)
        controls = [sort for sort, role in self.roles.items() if role == "action"]
        if len(controls) == 1:
            return self.use(name, controls[0], "action", size)
        joined = self.joined(name, "action")
        if not controls and len(joined) == 1 and joined[0].dimensions[:1] == (size,):
            return self.axis(name, joined[0])
        raise self.fail(
            name, f"cannot tell which of the control sorts {controls} this habit is over"
        )


def _move_action_last(stored: Any) -> Any:
    """``stored[a][n][p]`` as ``moved[n][p][a]``."""
    actions, nexts, previous = len(stored), len(stored[0]), len(stored[0][0])
    return tuple(
        tuple(tuple(stored[a][n][p] for a in range(actions)) for p in range(previous))
        for n in range(nexts)
    )


def _squeeze(value: Any, rank: int) -> Any:
    """Drop leading axes of length one until the literal has at most ``rank`` axes."""
    while len(dimensions(value)) > rank and len(value) == 1:
        value = value[0]
    return value


def _declared(source: FactorizedGnn, name: str, rank: int) -> tuple[int, ...] | None:
    declared = source.declared.get(name)
    if declared is None:
        return None
    while len(declared) > rank and declared[-1] == 1:
        declared = declared[:-1]
    return declared


def bind(source: FactorizedGnn) -> Bound:
    """Bind every tensor axis of a parsed file to an index sort, and check every size.

    The tensors of the result are exactly the tensors of the file: none is dropped, and
    a tensor that cannot be bound raises :class:`FactorizedError`.
    """
    binder = _Binder(source)
    tensors: dict[str, Any] = {}
    parameters: list[Parameter] = []
    readings: dict[str, str] = {}
    # A habit may name the only control sort, so the habits are bound last.
    order = sorted(source.tensors, key=lambda name: name[0] == "E")
    for name in order:
        letter = name[0]
        try:
            raw_dims = dimensions(source.tensors[name])
        except ShapeError as error:
            raise binder.fail(name, str(error)) from error
        # A wrapper around the whole literal gives a leading axis of length one. For a
        # vector it is always dropped. For A and B it is dropped only when the file
        # declares the tensor with fewer axes than the literal has, every one a number.
        full = min(len(raw_dims), source.declared_ranks.get(name, len(raw_dims)))
        rank = {"A": full, "B": min(full, 3), "C": 1, "D": 1, "E": 1}[letter]
        literal = _squeeze(source.tensors[name], rank)
        dims = stored = dimensions(literal)
        # A declaration with a symbolic dimension gives no sizes to compare with.
        declared = _declared(source, name, len(dims)) if name in source.declared_ranks else None
        if letter == "A":
            if len(dims) < 2:
                raise binder.fail(name, f"a likelihood needs two axes or more, got {dims}")
            axes, law = binder.likelihood(name, dims), 0
        elif letter == "B":
            state = binder.axis(name, binder.variable(name, "state"))
            size = binder.sizes[state]
            if len(dims) == 2:
                axes = (state, state)
            elif len(dims) == 3:
                stated = source.orders.get(name)
                if stated is None:
                    moved = dims[1:] == (size, size) and dims[0] != size
                    if moved:
                        literal = _move_action_last(literal)
                elif stated not in _ORDERS:
                    raise binder.fail(name, f"declares the unknown order {stated!r}")
                else:
                    moved = stated != _ORDERS[0]
                    fits = dims[1:] == (size, size) if moved else dims[:2] == (size, size)
                    if not fits:
                        raise binder.fail(
                            name,
                            f"declares the order {stated}, and its literal has dimensions "
                            f"{dims} over a state factor of size {size}",
                        )
                    if stated == _ORDERS[1]:
                        literal = _move_action_last(literal)
                    elif stated == _ORDERS[2]:
                        literal = _move_action_last(
                            tuple(tuple(zip(*matrix, strict=True)) for matrix in literal)
                        )
                if moved:
                    dims = (size, size, dims[0])
                readings[name] = ACTION_OUTER if moved else DECLARED
                axes = (state, state, binder.control(name, dims[2]))
            else:
                raise binder.fail(name, f"a transition tensor has two or three axes, got {dims}")
            law = 0
        elif letter == "C":
            axes, law = (binder.axis(name, binder.variable(name, "outcome")),), None
        elif letter == "D":
            axes, law = (binder.axis(name, binder.variable(name, "state")),), 0
        else:
            if len(dims) != 1:
                raise binder.fail(name, f"a habit is a vector, got dimensions {dims}")
            axes, law = (binder.habit(name, dims[0]),), 0
        want = tuple(binder.sizes[sort] for sort in axes)
        if dims != want:
            raise binder.fail(
                name,
                f"the literal has dimensions {dims}, and the variables "
                f"{list(axes)} that index it have sizes {want}",
            )
        if declared is not None and declared not in (want, stored):
            raise binder.fail(
                name, f"is declared with dimensions {declared} and its literal has {stored}"
            )
        tensors[name] = literal
        parameters.append(Parameter(name, axes, law))
    # Index sorts in the order the file declares their variables, then the control sorts
    # that have no variable. The exporter declares variables in this order.
    order_of = [_sort(v.name) for v in source.variables]
    sizes = {sort: binder.sizes[sort] for sort in order_of if sort in binder.sizes}
    sizes.update(binder.sizes)
    roles = {sort: binder.roles[sort] for sort in sizes}
    try:
        shape = Shape(sizes, tuple(parameters))
    except ShapeError as error:
        raise FactorizedError(f"{source.path.name}: {error}") from error
    return Bound(source, shape, tensors, roles, readings)


def load(path: str | Path) -> Bound:
    """Read a GNN file in the factorized layout and bind its tensors."""
    return bind(gnn_io.load_factorized(path))


def action_outer(bound: Bound, name: str) -> Bound:
    """Re-read one cubic transition literal as one matrix per action.

    Only a literal that was kept as declared and whose three axes have one size has a
    second reading. Nothing chooses between the two here.
    """
    if bound.readings.get(name) != DECLARED:
        raise FactorizedError(f"{name} has no declared three-axis literal to re-read")
    dims = dimensions(bound.tensors[name])
    if len(set(dims)) != 1:
        raise FactorizedError(f"{name} has dimensions {dims}, so it has one reading")
    tensors = {**bound.tensors, name: _move_action_last(bound.tensors[name])}
    return replace(bound, tensors=tensors, readings={**bound.readings, name: ACTION_OUTER})


# -- checking a bound model -------------------------------------------------------------


ARITHMETICS: tuple[tuple[str, Arithmetic], ...] = (
    ("rationals", decimal_rationals()),
    ("float64", float64()),
)


def verdict(bound: Bound, arithmetic: Arithmetic) -> dict[str, Any]:
    """Check a bound model against its three theories over one arithmetic.

    ``failing`` lists the law sequents the tensors fail, by name, once each.
    ``fixing_holds`` says that the tensors satisfy every entry sequent of their own fixed
    theory, which they do whenever the arithmetic can read them. For each
    likelihood, ``predictions`` gives the evaluation reduct of
    :meth:`~categorical_gnn.generative.GenerativeTheories.evaluation_of`: the predicted
    law on that modality and whether it satisfies the law sequents. A likelihood whose
    state axes lack a prior has no prediction and is listed in ``unpredicted``.
    """
    theories = GenerativeTheories(bound.shape, arithmetic)
    authored = theories.model(bound.tensors)
    fixed_failures = authored.violations(theories.fixed(bound.tensors))
    failing = list(dict.fromkeys(s.name for s, _w in authored.violations(theories.stochastic)))
    predictions: dict[str, dict[str, Any]] = {}
    unpredicted: dict[str, str] = {}
    for name in bound.likelihoods:
        try:
            translation = theories.evaluation_of(name)
        except ShapeError as error:
            unpredicted[name] = str(error)
            continue
        outcome = bound.shape.parameter(name).axes[0]
        law = translation.reduct(authored)
        predictions[name] = {
            "sort": outcome,
            "law": [render_element(law.apply("p", (o,))) for o in bound.shape.indices(outcome)],
            "law_is_model": law.is_model(theories.outcome_laws_on(outcome)),
        }
    return {
        "arithmetic": arithmetic.name,
        "architecture_model": authored.is_model(theories.architecture),
        "stochastic_model": not failing,
        "failing": failing,
        "fixing_holds": not any(s.name.startswith("fix:") for s, _w in fixed_failures),
        "stochastic_sequents": len(theories.stochastic.sequents),
        "predictions": predictions,
        "unpredicted": unpredicted,
    }


def report_lines(item: Mapping[str, Any]) -> list[str]:
    """A record of :func:`record` as lines of text, with nothing it holds left out."""
    lines = [f"{item['file']}: {item['model']}", f"  index sorts: {sizes_text(item['sizes'])}"]
    for name, axes in item["tensors"].items():
        reading = item["readings"].get(name)
        lines.append(f"  {name}[{', '.join(axes)}]" + (f" read {reading}" if reading else ""))
    if item["other_parameters"]:
        lines.append(f"  parameters that are not tensors: {', '.join(item['other_parameters'])}")
    for key, result in item["verdicts"].items():
        outcome = "holds" if result["stochastic_model"] else "fails " + ", ".join(result["failing"])
        lines.append(f"  stochastic theory over {key}: {outcome}")
        for name, prediction in result["predictions"].items():
            kind = "a law" if prediction["law_is_model"] else "NOT a law"
            lines.append(f"    prediction through {name}: {', '.join(prediction['law'])} ({kind})")
        for name, reason in result["unpredicted"].items():
            lines.append(f"    no prediction through {name}: {reason}")
    for name, holds in item["action_outer_stochastic"].items():
        verdict_text = "holds" if holds else "fails"
        lines.append(f"  {name} read action-outer: stochastic theory {verdict_text}")
    for name, entry in item["mirror"].items():
        if entry["agree"]:
            lines.append(f"  {name}: reduct, Markov mirror and string diagram give the same law")
        else:
            lines.append(
                f"  {name}: reduct {', '.join(entry['reduct'])}; string diagram "
                f"{', '.join(entry['diagram'])}; Markov mirror "
                + (
                    entry["markov"]
                    if isinstance(entry["markov"], str)
                    else ", ".join(entry["markov"])
                )
            )
    one_step = item["step"]
    if "error" in one_step:
        lines.append(f"  no one-step diagram: {one_step['error']}")
    else:
        lines.append(
            f"  one-step diagram: {one_step['boxes']} boxes, inputs "
            f"{', '.join(one_step['inputs']) or 'none'}; marginals "
            + (
                "agree with the written sums"
                if one_step["agree"]
                else "DIFFER from the written sums"
            )
        )
    joint = item["joint"]
    described = []
    for name, field in joint["fields"].items():
        if not field["formed"]:
            described.append(f"{name} not formed ({field['reason']})")
        else:
            described.append(f"{name} {'holds' if field['holds'] else 'FAILS'}")
    lines.append(
        "  joint payload on "
        f"{joint['sizes']['state']} states, {joint['sizes']['outcome']} outcomes and "
        f"{joint['sizes']['policy']} policies: {'; '.join(described)}"
    )
    inverted = item["posteriors"]
    lines.append(
        f"  posteriors: {inverted['defined']} of {inverted['cases']} outcomes have evidence "
        f"that is not zero; {inverted['sound']} of those have a posterior that sums to one "
        "with marginals that sum to one; of the rest, "
        f"{inverted['single_fails']} have single-valuedness fail as the theory predicts "
        f"and {inverted['inconsistent']} are reported as an inconsistency"
    )
    conforms = item["conformance"]
    if "error" in conforms:
        lines.append(f"  no factorized conformance report: {conforms['error']}")
    mismatched = [
        f"{name} declared {entry['declared']}, "
        + (f"expected {entry['expected']}" if entry["parameterized"] else "not parameterized")
        for name, entry in conforms["tensors"].items()
        if not entry["declared_as_expected"]
    ]
    unannotated = [
        name for name, entry in conforms["tensors"].items() if not entry.get("annotated", True)
    ]
    if "error" not in conforms:
        lines.append(
            "  factorized conformance: "
            + ("holds" if conforms["holds"] else "does not hold")
            + (f"; {'; '.join(mismatched)}" if mismatched else "")
            + (f"; missing ontology annotation: {', '.join(unannotated)}" if unannotated else "")
            + (
                f"; not well formed: {'; '.join(conforms['well_formed_problems'])}"
                if conforms["well_formed_problems"]
                else ""
            )
        )
    if not item["ties_hold"]:
        lines.append("  the tensors do NOT satisfy the file's Tying section")
    return lines


def mirror(bound: Bound) -> dict[str, dict[str, Any]]:
    """Each prediction of a bound model computed three ways over the rationals.

    For each likelihood with a prior for every state axis, the predicted law is computed
    as the evaluation reduct of :func:`verdict`, as the predictive law of the Markov
    mirror (the product of the priors pushed through the likelihood read as a kernel on
    joint states), and as the value of the string diagram
    :func:`categorical_gnn.diagrams.likelihood_diagram`. ``agree`` says that the three
    are the same law. The Markov mirror holds laws and kernels only, so for a model that
    is not stochastic it has no value and ``markov`` holds the reason instead.
    """
    theories = GenerativeTheories(bound.shape, decimal_rationals())
    authored = theories.model(bound.tensors)
    result: dict[str, dict[str, Any]] = {}
    for name in bound.likelihoods:
        tensor = bound.shape.parameter(name)
        try:
            priors = [theories.prior_of(sort).name for sort in tensor.axes[1:]]
        except ShapeError:
            continue
        outcomes = bound.shape.indices(tensor.axes[0])
        reduct = theories.evaluation_of(name).reduct(authored)
        by_reduct = [reduct.apply("p", (o,)) for o in outcomes]
        diagram = diagrams.likelihood_diagram(bound.shape, name, priors)
        drawn = diagrams.evaluate_law(diagram, bound.tensors, bound.shape.sizes)
        by_diagram = [drawn.get((i,), Fraction(0)) for i in range(len(outcomes))]
        entry: dict[str, Any] = {
            "reduct": [render_element(v) for v in by_reduct],
            "diagram": [render_element(v) for v in by_diagram],
            "boxes": len(diagram.boxes),
        }
        try:
            by_markov = _markov_prediction(bound, name, priors)
        except markov.MarkovError as error:
            entry["markov"] = str(error)
            entry["agree"] = False
        else:
            entry["markov"] = [render_element(v) for v in by_markov]
            entry["agree"] = by_reduct == by_markov == by_diagram
        result[name] = entry
    return result


def step(bound: Bound) -> dict[str, Any]:
    """The one-step string diagram of a bound model, checked against sums written out.

    The diagram is :func:`categorical_gnn.diagrams.factorized_step_diagram`. For every
    assignment of its input wires, the controls without a habit, its value is a joint
    law on the outcome wires and the state wires. ``agree`` says that, for every such
    assignment, the marginal on each outcome wire is the sum of the likelihood over
    joint states weighted by the priors, and the marginal on each state wire is the
    prior pushed through that factor's transition at the given action, or averaged over
    the habit, or the prior itself where the factor has no transition. Those sums are
    computed here with plain loops over exact rationals. A model without a prior for
    some state factor has no such diagram, and ``error`` says why.
    """
    shape = bound.shape
    try:
        diagram = diagrams.factorized_step_diagram(shape, bound.roles)
    except diagrams.DiagramError as error:
        return {"error": str(error)}
    exact = diagrams.exact_tensors(bound.tensors)
    kernel = diagrams.evaluate(diagram, bound.tensors, shape.sizes)
    inputs = [ob.name for ob in diagram.dom.inside]
    likelihoods = [p for p in shape.parameters if p.name[0] == "A"]
    states = list(bound.sorts("state"))
    prior = {
        p.axes[0]: exact[p.name] for p in shape.parameters if p.name[0] == "D" and len(p.axes) == 1
    }
    transitions = {p.axes[0]: p for p in shape.parameters if p.name[0] == "B"}
    habits = {p.axes[0]: exact[p.name] for p in shape.parameters if p.name[0] == "E"}
    agree = True
    for assignment, law in kernel.items():
        chosen = dict(zip(inputs, assignment, strict=True))
        wanted: list[list[Fraction]] = []
        for tensor in likelihoods:
            axes = tensor.axes[1:]
            row = []
            for o in range(shape.sizes[tensor.axes[0]]):
                total = Fraction(0)
                for cell in product(*(range(shape.sizes[sort]) for sort in axes)):
                    weight = entry_of(exact[tensor.name], (o, *cell))
                    for sort, index in zip(axes, cell, strict=True):
                        weight *= prior[sort][index]
                    total += weight
                row.append(total)
            wanted.append(row)
        for sort in states:
            size = shape.sizes[sort]
            moved = transitions.get(sort)
            if moved is None:
                wanted.append(list(prior[sort]))
                continue
            table = exact[moved.name]
            if len(moved.axes) == 2:
                weights: list[tuple[int | None, Fraction]] = [(None, Fraction(1))]
            elif moved.axes[2] in chosen:
                weights = [(chosen[moved.axes[2]], Fraction(1))]
            else:
                weights = list(enumerate(habits[moved.axes[2]]))
            wanted.append(
                [
                    sum(
                        (
                            (table[n][s] if u is None else table[n][s][u]) * prior[sort][s] * w
                            for s in range(size)
                            for u, w in weights
                        ),
                        Fraction(0),
                    )
                    for n in range(size)
                ]
            )
        for wire, row in enumerate(wanted):
            marginal = diagrams.marginal(law, wire)
            agree = agree and [marginal.get((i,), Fraction(0)) for i in range(len(row))] == row
    return {
        "boxes": len(diagram.boxes),
        "inputs": inputs,
        "outputs": [ob.name for ob in diagram.cod.inside],
        "assignments": len(kernel),
        "agree": agree,
    }


def _markov_prediction(bound: Bound, name: str, priors: list[str]) -> list[Fraction]:
    """The predictive law of the Markov mirror through one likelihood."""
    tensor = bound.shape.parameter(name)
    states = [range(bound.shape.sizes[sort]) for sort in tensor.axes[1:]]
    outcomes = tuple(range(bound.shape.sizes[tensor.axes[0]]))
    laws = [
        markov.FiniteLaw.from_tensor(tuple(indices), bound.tensors[prior])
        for prior, indices in zip(priors, states, strict=True)
    ]
    joint = tuple(product(*states))
    mass: dict[Hashable, Fraction] = {}
    for cell in joint:
        weight = Fraction(1)
        for law, index in zip(laws, cell, strict=True):
            weight *= law.mass[index]
        mass[cell] = weight
    prior = markov.FiniteLaw(joint, mass)
    kernel = markov.FiniteKernel(
        joint,
        outcomes,
        {
            cell: {o: markov.decimal(entry_of(bound.tensors[name], (o, *cell))) for o in outcomes}
            for cell in joint
        },
    )
    predicted = markov.predictive(prior, kernel)
    return [predicted.mass[o] for o in outcomes]


JOINT_LIMIT = 200_000


def joint_conformance(bound: Bound, limit: int = JOINT_LIMIT) -> dict[str, Any]:
    """The joint payload of a bound model against FEP_Formal's payload conditions.

    ``FEP.GnnDenotation.DiscreteConforms`` is about one state space, one outcome space
    and one policy space. The joint payload of a factorized model lives on the products:
    a joint state is a state of every factor, a joint outcome an outcome of every
    modality, and a joint action an action of every control. Its entries are products of
    the entries of the factors: the likelihoods of the modalities at one joint state, the
    transitions of the factors, the priors, and the habits. FEP_Formal defines this
    payload over the reals as ``FEP.GnnFactorized.FactorizedPayload.joint``; the products
    are formed here over exact rationals, and ``toFactorized_joint`` in the Lean library
    proves the two agree after casting.

    ``fields`` reports the four payload conditions the stochastic theory speaks to. Each
    is ``formed`` when the file has the tensors the product needs (a transition and a
    prior for every state factor, a habit for every control; a state factor whose
    transition has no action axis has no control here, which the Lean layout reads as a
    control with one action and the habit that gives it mass one) and the product has at most
    ``limit`` entries; ``reason`` says why not otherwise. A formed field ``holds`` when
    every entry is non-negative and every column the Lean condition names sums to one,
    computed here entry by entry over exact rationals. ``implied`` says that every formed
    field holds whenever the model is stochastic over the rationals, which is the
    direction ``joint_payload_of_isStochastic`` proves in Lean, about FEP_Formal's joint
    payload of the assignment cast to the reals; ``toFactorized_joint`` proves that payload
    is the cast of the products formed here. The converse is false.

    The preference field of ``DiscreteConforms`` is not reported, since the stochastic
    theory leaves preferences free. Its declaration fields ask for variables named ``A`` to
    ``E`` with the dimensions of the carriers, where a factorized file declares one
    tensor for each modality and factor under other names; they are listed in
    ``not_applicable``. Well-formedness of the document and the parameterization and
    ontology bindings of ``A`` to ``E`` are not evaluated and are listed in
    ``not_reported``. The ``E`` field also carries ``declared``, the number of habit
    tensors in the file.
    """
    shape = bound.shape
    exact = diagrams.exact_tensors(bound.tensors)
    states, modalities = list(bound.sorts("state")), list(bound.sorts("outcome"))
    controls = list(bound.sorts("action"))
    by_letter: dict[str, list[Parameter]] = {letter: [] for letter in "ABDE"}
    for parameter in shape.parameters:
        if parameter.name[0] in by_letter:
            by_letter[parameter.name[0]].append(parameter)
    size = {sort: shape.sizes[sort] for sort in shape.sizes}

    def count(sorts: list[str]) -> int:
        total = 1
        for sort in sorts:
            total *= size[sort]
        return total

    def cells(sorts: list[str]) -> Any:
        return (
            dict(zip(sorts, cell, strict=True))
            for cell in product(*(range(size[sort]) for sort in sorts))
        )

    def column(
        tensors: list[Parameter], over: list[str], fixed: dict[str, int], rename: dict[str, str]
    ) -> tuple[bool, Fraction]:
        """Whether a column of a product is non-negative, and its total."""
        nonneg, total = True, Fraction(0)
        for cell in cells(over):
            weight = Fraction(1)
            for tensor in tensors:
                index = tuple(
                    cell[rename[axis]] if position == 0 else fixed[axis]
                    for position, axis in enumerate(tensor.axes)
                )
                weight *= entry_of(exact[tensor.name], index)
            nonneg = nonneg and weight >= 0
            total += weight
        return nonneg, total

    def check(
        tensors: list[Parameter], over: list[str], given: list[str], rename: dict[str, str]
    ) -> dict[str, Any]:
        entries = count(over) * count(given)
        if entries > limit:
            return {"formed": False, "reason": f"{entries} entries exceed the limit {limit}"}
        holds = True
        for fixed in cells(given):
            nonneg, total = column(tensors, over, fixed, rename)
            holds = holds and nonneg and total == 1
        return {"formed": True, "holds": holds, "entries": entries}

    def missing(found: list[Parameter], wanted: list[str], what: str) -> str | None:
        have = [p.axes[0] for p in found]
        lacking = [sort for sort in wanted if sort not in have]
        if lacking:
            return f"no {what} for {', '.join(lacking)}"
        if len(have) != len(set(have)):
            return f"more than one {what} for a sort"
        return None

    same = {sort: sort for sort in shape.sizes}
    fields: dict[str, dict[str, Any]] = {}
    if reason := missing(by_letter["A"], modalities, "likelihood"):
        fields["A"] = {"formed": False, "reason": reason}
    else:
        fields["A"] = check(by_letter["A"], modalities, states, same)
    if reason := missing(by_letter["B"], states, "transition tensor"):
        fields["B"] = {"formed": False, "reason": reason}
    else:
        # The first axis of a transition is the next state and the second the previous
        # one, both of the factor's sort, so the next states get names of their own.
        nexts = {sort: f"{sort}:next" for sort in states}
        size.update({later: size[sort] for sort, later in nexts.items()})
        fields["B"] = check(by_letter["B"], list(nexts.values()), [*states, *controls], nexts)
    if reason := missing(by_letter["D"], states, "prior"):
        fields["D"] = {"formed": False, "reason": reason}
    else:
        fields["D"] = check(by_letter["D"], states, [], same)
    if reason := missing(by_letter["E"], controls, "habit"):
        fields["E"] = {"formed": False, "reason": reason}
    else:
        fields["E"] = check(by_letter["E"], controls, [], same)
    fields["E"]["declared"] = len(by_letter["E"])
    stochastic = bool(verdict(bound, decimal_rationals())["stochastic_model"])
    formed = [field for field in fields.values() if field["formed"]]
    return {
        "sizes": {
            "state": count(states),
            "outcome": count(modalities),
            "policy": count(controls),
        },
        "fields": fields,
        "stochastic": stochastic,
        "formed": len(formed),
        "holding": sum(bool(field["holds"]) for field in formed),
        "implied": (not stochastic) or all(field["holds"] for field in formed),
        "not_applicable": ["declA", "declB", "declC", "declD", "declE"],
        "not_reported": ["cPayload", "docWellFormed", "paramFields", "ontologyFields"],
    }


def description(bound: Bound) -> dict[str, Any]:
    """What the binding produced, in the form of the Lean structure ``BoundDesc``.

    ``factors`` lists the state factors in binding order, each with its size, the name
    and size of the control of its transition tensor (size one and no name when the
    tensor has no action axis) and whether that control has a habit. ``likelihoods``
    lists the likelihood tensors in file order, each with the size of its outcome sort
    and, for every factor, whether the tensor reads it.

    ``lean/CategoricalGnn/Bound.lean`` proves that tensors in the slots of such a
    description, read in the Lean layout, are a model of the stochastic theory exactly
    when they are lawful tensor by tensor, provided every factor has a state.
    :func:`lawful` is that tensor-by-tensor condition computed from the description.

    A description needs one transition tensor and one prior for every state factor,
    likelihoods indexed by an outcome sort and distinct state factors, at most one habit
    for a control, and every habit on the control of some factor; a file without these
    raises :class:`FactorizedError`.
    """
    shape = bound.shape
    states = list(bound.sorts("state"))
    by_letter: dict[str, list[Parameter]] = {letter: [] for letter in "ABDE"}
    for parameter in shape.parameters:
        if parameter.name[0] in by_letter:
            by_letter[parameter.name[0]].append(parameter)

    def one(letter: str, sort: str, what: str) -> Parameter:
        found = [p for p in by_letter[letter] if p.axes[0] == sort]
        if len(found) != 1:
            raise FactorizedError(
                f"the description needs one {what} for {sort}, and the file has {len(found)}"
            )
        return found[0]

    habits: dict[str, str] = {}
    for parameter in by_letter["E"]:
        if parameter.axes[0] in habits:
            raise FactorizedError(
                f"the description needs one habit for {parameter.axes[0]}, and the file has more"
            )
        habits[parameter.axes[0]] = parameter.name
    factors, used = [], set()
    for sort in states:
        transition = one("B", sort, "transition tensor")
        prior = one("D", sort, "prior")
        control = transition.axes[2] if len(transition.axes) == 3 else None
        used.add(control)
        factors.append(
            {
                "sort": sort,
                "size": shape.sizes[sort],
                "transition": transition.name,
                "control": control,
                "action": control is not None,
                "control_size": shape.sizes[control] if control else 1,
                "habit": control in habits,
                "habit_tensor": habits.get(control) if control else None,
                "prior": prior.name,
            }
        )
    if stray := sorted(set(habits) - used):
        raise FactorizedError(f"a habit is on {', '.join(stray)}, which is no factor's control")
    likelihoods = []
    for parameter in by_letter["A"]:
        read = parameter.axes[1:]
        if len(set(read)) != len(read) or any(sort not in states for sort in read):
            raise FactorizedError(
                f"{parameter.name}: the description needs a likelihood over distinct state factors"
            )
        likelihoods.append(
            {
                "tensor": parameter.name,
                "outcome": parameter.axes[0],
                "size": shape.sizes[parameter.axes[0]],
                "reads": [sort in read for sort in states],
                "axes": list(read),
            }
        )
    return {
        "file": bound.source.path.stem,
        "model": bound.source.name,
        "factors": factors,
        "likelihoods": likelihoods,
    }


def lawful(bound: Bound) -> bool:
    """The condition ``Tensors.Lawful`` of ``Bound.lean`` for a bound file.

    Each likelihood is a law over outcomes for each state of the factors it reads, each
    transition a law over next states for each previous state and action, each prior a
    law, and the habit of each factor that has one a law. Preferences are not
    constrained. Computed from
    :func:`description` with plain loops over exact rationals, and not through the
    theories.
    """
    shape = bound.shape
    exact = diagrams.exact_tensors(bound.tensors)
    described = description(bound)

    def law(name: str, rest: tuple[int, ...]) -> bool:
        size = shape.sizes[shape.parameter(name).axes[0]]
        column = [entry_of(exact[name], (i, *rest)) for i in range(size)]
        return all(value >= 0 for value in column) and sum(column, Fraction(0)) == 1

    def every(name: str) -> bool:
        axes = shape.parameter(name).axes[1:]
        return all(law(name, rest) for rest in product(*(range(shape.sizes[a]) for a in axes)))

    return (
        all(every(item["tensor"]) for item in described["likelihoods"])
        and all(every(factor["transition"]) for factor in described["factors"])
        and all(every(factor["prior"]) for factor in described["factors"])
        and all(every(factor["habit_tensor"]) for factor in described["factors"] if factor["habit"])
    )


def conformance(bound: Bound) -> dict[str, Any]:
    """The conditions of the Lean predicate ``FactorizedConforms`` for a bound file.

    ``lean/CategoricalGnn/FactorizedConforms.lean`` states, for a description of a bound
    file, that the document declares each likelihood, transition tensor and prior, and
    each habit, with the dimensions the description gives, that it parameterizes them,
    and that the tensors are lawful. This reports those conditions for one file.

    ``tensors`` has one entry for each tensor the predicate names, with the dimensions
    the ``StateSpaceBlock`` declares for it, the dimensions the description expects
    (outcomes then the factors read, for a likelihood; next state, previous state and the
    action if there is one, for a transition; the size of the factor or of the control,
    for a prior or a habit), whether they are the same, whether the file gives the tensor
    a value, and the ontology term the file binds it to. Every
    tensor the predicate names must carry a non-empty ontology annotation, with no
    constraint on which term name is chosen.

    A likelihood, transition tensor, prior or habit that the ``StateSpaceBlock`` declares
    and the file gives no value is listed too, as not parameterized and with no expected
    dimensions, since the binding has nothing to bind. A file that lacks the transition
    tensor or the prior of a state factor has no description at all and raises.

    ``lawful`` is :func:`lawful`. ``well_formed`` is
    :func:`categorical_gnn.gnn_document.is_well_formed`, a Python mirror of
    ``FEP.GnnDocument.WellFormed``, over the file's own sections parsed by
    :func:`categorical_gnn.gnn_document.load_document`, independently of this module's
    own binding; ``well_formed_problems`` lists what fails when it does not. ``holds``
    says that the document is well formed, every declaration matches, every tensor is
    parameterized and carries a non-empty ontology annotation, and the tensors are lawful.
    The fields ``axesRead``, ``noAction`` and
    ``positive`` of the predicate hold by the way the description is built from the
    binding and are listed in ``by_construction``. The loader refuses a declaration
    whose dimensions are a different arrangement of the literal's, so the mismatches
    this report can show are extra axes of size one and transition literals stored one
    matrix for each action.
    """
    shape = bound.shape
    source = bound.source
    described = description(bound)
    sections = gnn_document.load_document(source.path)
    well_formed_problems = gnn_document.well_formed_problems(sections)
    expected: dict[str, list[int]] = {}
    for item in described["likelihoods"]:
        expected[item["tensor"]] = [item["size"], *(shape.sizes[sort] for sort in item["axes"])]
    for factor in described["factors"]:
        size = factor["size"]
        expected[factor["transition"]] = (
            [size, size, factor["control_size"]] if factor["action"] else [size, size]
        )
        expected[factor["prior"]] = [size]
        if factor["habit"]:
            expected[factor["habit_tensor"]] = [factor["control_size"]]
    tensors = {}
    for name, wanted in expected.items():
        declared = source.declared.get(name)
        term = source.ontology.get(name)
        tensors[name] = {
            "declared": None if declared is None else list(declared),
            "expected": wanted,
            "declared_as_expected": declared is not None and list(declared) == wanted,
            "parameterized": name in source.tensors,
            "ontology_term": term,
            "annotated": bool(term and term.strip()),
        }
    for name, declared in (source.unparameterized or {}).items():
        if name[0] in "ABDE":
            term = source.ontology.get(name)
            tensors[name] = {
                "declared": list(declared),
                "expected": None,
                "declared_as_expected": False,
                "parameterized": False,
                "ontology_term": term,
                "annotated": bool(term and term.strip()),
            }
    is_lawful = lawful(bound)
    is_well_formed = not well_formed_problems
    return {
        "tensors": tensors,
        "declared_as_expected": sum(bool(t["declared_as_expected"]) for t in tensors.values()),
        "parameterized": sum(bool(t["parameterized"]) for t in tensors.values()),
        "annotated": sum(bool(t["annotated"]) for t in tensors.values()),
        "lawful": is_lawful,
        "well_formed": is_well_formed,
        "well_formed_problems": list(well_formed_problems),
        "holds": is_well_formed
        and is_lawful
        and all(
            t["declared_as_expected"] and t["parameterized"] and t["annotated"]
            for t in tensors.values()
        ),
        "by_construction": ["axesRead", "noAction", "positive"],
    }


def posteriors(bound: Bound) -> dict[str, Any]:
    """The posterior of each outcome through each likelihood, over the exact rationals.

    For every likelihood whose state axes all have a prior, and every outcome of its
    modality, :func:`categorical_gnn.inversion.rational_joint_posterior` gives the
    posterior on joint states by division and its marginal on each state factor.
    ``cases`` counts the pairs of a likelihood and an outcome, ``defined`` those whose
    evidence is not zero, and ``sound`` those among them in which every posterior value
    satisfies the translated formula, the values are non-negative and sum to one, and
    every marginal value satisfies the translated formula of its marginal, whose mass is
    summed as a term of the theory. ``marginals`` gives the marginals of each defined
    case. Among the undefined cases, ``single_fails`` counts those whose translated
    ``post:single`` sequent fails, which non-negative masses force whenever the evidence
    is zero (the converse direction: every undefined case here has ``uniqueness ==
    "every"``, never the inconsistent ``"none"``), and ``inconsistent`` counts any that
    do not. A likelihood without a prior for some state axis is listed in ``skipped``.
    """
    from . import inversion

    theories = GenerativeTheories(bound.shape, decimal_rationals())
    cases = defined = sound = single_fails = inconsistent = 0
    marginals: dict[str, dict[str, Any]] = {}
    skipped: dict[str, str] = {}
    for name in bound.likelihoods:
        tensor = bound.shape.parameter(name)
        try:
            for sort in tensor.axes[1:]:
                theories.prior_of(sort)
        except ShapeError as error:
            skipped[name] = str(error)
            continue
        marginals[name] = {}
        for outcome in range(bound.shape.sizes[tensor.axes[0]]):
            cases += 1
            result = inversion.rational_joint_posterior(theories, bound.tensors, name, outcome)
            if not result["defined"]:
                single_fails += not result["sequents"]["post:single"]
                inconsistent += result["inconsistent"]
                continue
            defined += 1
            sound += all(
                result[key]
                for key in ("witnessed", "nonneg", "unit", "marginals_witnessed", "marginals_unit")
            )
            marginals[name][str(outcome)] = {
                sort: [render_element(value) for value in table.values()]
                for sort, table in result["marginals"].items()
            }
    return {
        "cases": cases,
        "defined": defined,
        "sound": sound,
        "single_fails": single_fails,
        "inconsistent": inconsistent,
        "marginals": marginals,
        "skipped": skipped,
    }


def _conformance_or_reason(bound: Bound) -> dict[str, Any]:
    """:func:`conformance`, or the reason a file has no description to conform to."""
    try:
        return conformance(bound)
    except FactorizedError as error:
        return {"error": str(error), "holds": False, "tensors": {}}


def record(path: str | Path) -> dict[str, Any]:
    """Everything this package reports about one factorized GNN file."""
    bound = load(path)
    shape = bound.shape
    alternatives: dict[str, bool] = {}
    for name, reading in bound.readings.items():
        if reading == DECLARED and len(set(dimensions(bound.tensors[name]))) == 1:
            other = action_outer(bound, name)
            alternatives[name] = bool(verdict(other, decimal_rationals())["stochastic_model"])
    rationals = GenerativeTheories(shape, decimal_rationals())
    return {
        "file": bound.source.path.name,
        "model": bound.source.name,
        "sha256": bound.source.sha256,
        "tensors": {p.name: list(p.axes) for p in shape.parameters},
        "sizes": dict(shape.sizes),
        "state_factors": list(bound.sorts("state")),
        "modalities": list(bound.sorts("outcome")),
        "controls": list(bound.sorts("action")),
        "entries": shape.entry_count,
        "readings": dict(bound.readings),
        "action_outer_stochastic": alternatives,
        "other_parameters": list(bound.source.other_parameters),
        "verdicts": {key: verdict(bound, arithmetic) for key, arithmetic in ARITHMETICS},
        "ties_hold": gnn_tying.satisfied(rationals, bound.source.tying, bound.tensors)[0],
        "mirror": mirror(bound),
        "step": step(bound),
        "joint": joint_conformance(bound),
        "conformance": _conformance_or_reason(bound),
        "posteriors": posteriors(bound),
    }


def sizes_text(sizes: Mapping[str, int]) -> str:
    """Index sorts with their sizes, as ``S_f0: 4, S_f1: 2``."""
    return ", ".join(f"{sort}: {size}" for sort, size in sizes.items())


__all__ = [
    "ACTION_OUTER",
    "ARITHMETICS",
    "DECLARED",
    "Bound",
    "FactorizedError",
    "action_outer",
    "bind",
    "conformance",
    "description",
    "joint_conformance",
    "lawful",
    "load",
    "mirror",
    "posteriors",
    "record",
    "report_lines",
    "sizes_text",
    "step",
    "verdict",
]
