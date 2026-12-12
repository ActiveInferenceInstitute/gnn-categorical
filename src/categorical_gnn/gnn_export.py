"""Write theories and tensor sets back out as Generalized Notation Notation files.

:func:`to_gnn` is the inverse of :func:`categorical_gnn.gnn_io.load` on the tensors: a
single-factor discrete model with tensors among ``A``, ``B``, ``C``, ``D`` and ``E`` is
written as a complete GNN Markdown document, and reading the file back gives the same
values. The conventions are those of GNN: ``A[outcome][state]``,
``B[next][previous][action]`` (or ``B[next][previous]`` without actions),
``C[outcome]``, ``D[state]`` and ``E[action]``. By default a three-axis ``B`` is written in that
order and the file declares ``b_tensor_order: next_state_previous_state_action``, so
GNN's own canonical reader does not have to guess.

A GNN literal is a decimal. A float is written by ``repr``, which reads back to the same
double. A :class:`fractions.Fraction` is written as the exact decimal it equals when its
denominator divides a power of ten, and is refused otherwise, as is a decimal with more
significant digits than a double carries. A Fraction therefore reads back as the same
rational through :func:`categorical_gnn.arithmetic.decimal_rationals` (the literal of
that arithmetic reads a float through its shortest decimal form). Comparing the read-back
float with the Fraction by ``==`` is not the right test: ``Fraction(1, 10) != 0.1``.

:func:`export_models` writes one file per tensor assignment, which turns the model class
of a theory into a folder of GNN files. :func:`theory_document` and :func:`from_document`
turn a coherent theory into a JSON-serializable dictionary and back.

This module imports only the standard library and the kernel. The files it writes are
checked against GNN's own validation by :func:`categorical_gnn.gnn_canonical.validate_gnn`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

from . import gnn_tying
from . import tying as tying_rules
from .arithmetic import OVERFLOW, decimal_rationals
from .generative import (
    ACTION,
    OUTCOME,
    STATE,
    GenerativeTheories,
    Shape,
    ShapeError,
    Tensor,
    dimensions,
    shape_of,
)
from .gnn_io import TransitionComments
from .logic import (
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
    Predicate,
    Sequent,
    Signature,
    Term,
    Theory,
    Top,
    Var,
    fragment,
)

_NO_TRANSITION_COMMENTS = TransitionComments()

B_ORDER = "next_state_previous_state_action"
"""The declared order of the three axes of a written transition tensor."""

B_ORDERS = (B_ORDER, "action_next_state_previous_state", "action_previous_state_next_state")
"""The orders of a three-axis ``B`` that :func:`to_gnn` can declare.

They are the three nestings GNN's canonical builder names. The first is the default; the
other two put the action axis outermost, as several example files do.
"""

PLACEHOLDER_SIGNATURE = "Cryptographic signature goes here"
"""The text the pinned GNN examples carry in their ``Signature`` section."""

DOCUMENT_FORMAT = "categorical_gnn.theory/1"
"""The ``format`` field of :func:`theory_document`."""

_NAME = r"[A-Za-z_π'][A-Za-z0-9_π'+]*"
_CONNECTION = re.compile(rf"^(?P<source>{_NAME})(?P<kind>[>\-])(?P<target>{_NAME})$")
_DECLARATION = re.compile(rf"^(?P<name>{_NAME})\[")
_NAME_ONLY = re.compile(rf"^{_NAME}$")

type Connection = tuple[str, str, str]


class ExportError(ValueError):
    """A model or theory cannot be written, or a document cannot be read back."""


# --------------------------------------------------------------------------- numbers


def format_number(value: object) -> str:
    """Write one tensor entry as a decimal literal that reads back to the same value.

    ``int`` and ``float`` entries are written by ``repr`` of the double. A ``Fraction``
    is written as its exact decimal expansion. Anything else, a non-finite float, an
    integer that a double cannot hold, a fraction whose denominator has a prime factor
    other than two or five, and a decimal longer than a double reads back, raises
    :class:`ExportError`.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        raise ExportError(f"cannot write {value!r} of type {type(value).__name__} as a decimal")
    if isinstance(value, Fraction):
        return _fraction_decimal(value)
    try:
        number = float(value)
    except OverflowError:
        raise ExportError(f"{value!r} is too large for a double") from None
    if number != number or number in (float("inf"), float("-inf")):
        raise ExportError(f"{value!r} is not a finite number")
    if isinstance(value, int) and number != value:
        raise ExportError(f"the integer {value} is not exactly representable as a double")
    return repr(number)


def _fraction_decimal(value: Fraction) -> str:
    """The exact decimal of a fraction, or an error that names why there is none."""
    twos = fives = 0
    rest = value.denominator
    while rest % 2 == 0:
        rest //= 2
        twos += 1
    while rest % 5 == 0:
        rest //= 5
        fives += 1
    if rest != 1:
        raise ExportError(
            f"{value} has no finite decimal expansion (denominator {value.denominator}); "
            "a GNN literal is a decimal, so a fraction is written only when its "
            "denominator divides a power of ten"
        )
    places = max(twos, fives)
    scaled = abs(value.numerator) * 10**places // value.denominator
    digits = str(scaled).zfill(places + 1)
    whole, fraction = (digits[:-places], digits[-places:]) if places else (digits, "0")
    text = f"{'-' if value < 0 else ''}{whole}.{fraction}"
    if Fraction(repr(float(text))) != value:
        raise ExportError(
            f"{value} needs more significant digits than a double reads back; "
            f"the file would hold {float(text)!r} instead"
        )
    return text


# -------------------------------------------------------------------------- literals


def render_tensor(tensor: Tensor) -> str:
    """The body of a ``{...}`` parameter literal for a nested sequence of numbers.

    A vector is one parenthesized row, as in ``D={(0.5, 0.5)}``. A matrix or tensor is a
    comma-separated list of parenthesized items, one per line. A single item is wrapped
    once more, without a trailing comma, so that GNN's extractor reads it as one row of a
    matrix and not as a vector, and GNN's dimension validator, which reads the braces as
    brackets, finds the same shape.
    """
    shape = dimensions(tensor)
    if len(shape) == 1:
        return _nested(tensor)
    if len(tensor) == 1:
        return f"({_nested(tensor[0])})"
    return ",\n  ".join(_nested(item) for item in tensor)


def _nested(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        inner = ", ".join(_nested(item) for item in value)
        return f"({inner},)" if len(value) == 1 else f"({inner})"
    return format_number(value)


# ------------------------------------------------------------------------- the model


def _require_sizes(shape: Shape) -> None:
    empty = [sort for sort, size in shape.sizes.items() if size < 1]
    if empty:
        raise ExportError(f"index sets {sorted(empty)} are empty")


def default_connections(tensors: Mapping[str, Tensor]) -> tuple[Connection, ...]:
    """The connection graph of the repository exemplars for the tensors given.

    ``D>s``, ``s-A`` and ``A-o`` are written whenever the tensors have them. ``B`` adds
    ``s>s_prime`` and ``s-B``, and ``B>s_prime`` without actions or ``B>u`` and
    ``u>s_prime`` with them. ``C>G``, ``E>π``, ``G>π`` and ``π>u`` follow the POMDP
    exemplar.
    """
    shape = _shape(tensors)
    actions = ACTION in shape.sizes
    names = {p.name for p in shape.parameters}
    edges: list[Connection] = []
    if "D" in names:
        edges.append(("D", ">", "s"))
    edges += [("s", "-", "A"), ("A", "-", "o")]
    if "B" in names:
        edges += [("s", ">", "s_prime"), ("s", "-", "B")]
        edges += [("B", ">", "u"), ("u", ">", "s_prime")] if actions else [("B", ">", "s_prime")]
    if "C" in names:
        edges.append(("C", ">", "G"))
    if actions and ("C" in names or "E" in names):
        if "E" in names:
            edges.append(("E", ">", "π"))
        if "C" in names:
            edges.append(("G", ">", "π"))
        edges.append(("π", ">", "u"))
    return tuple(edges)


def default_ontology(tensors: Mapping[str, Tensor]) -> dict[str, str]:
    """The Active Inference ontology terms of the repository exemplars."""
    shape = _shape(tensors)
    names = {p.name for p in shape.parameters}
    terms = {
        "A": "LikelihoodMatrix",
        "B": "TransitionMatrix",
        "C": "LogPreferenceVector",
        "D": "PriorOverHiddenStates",
        "E": "Habit",
    }
    ontology = {name: term for name, term in terms.items() if name in names}
    ontology.update({"s": "HiddenState", "o": "Observation", "t": "Time"})
    if "B" in names:
        ontology["s_prime"] = "NextHiddenState"
    if ACTION in shape.sizes:
        ontology["u"] = "Action"
        if "C" in names or "E" in names:
            ontology["π"] = "PolicyVector"
    if "C" in names:
        ontology["G"] = "ExpectedFreeEnergy"
    return ontology


def _shape(tensors: Mapping[str, Tensor]) -> Shape:
    try:
        return shape_of(tensors)
    except ShapeError as error:
        raise ExportError(str(error)) from error


def _declarations(
    shape: Shape, b_order: str | None, stored_b_dims: tuple[int, ...], comments: TransitionComments
) -> list[tuple[str, str]]:
    """The variable declarations of the default model, each with its comment."""
    o, s = shape.sizes[OUTCOME], shape.sizes[STATE]
    u = shape.sizes.get(ACTION)
    names = {p.name for p in shape.parameters}
    lines = [("A", f"A[{o},{s},type=float]   # Likelihood matrix: A[outcome, state]")]
    if "B" in names:
        if len(stored_b_dims) == 3 and b_order is None:
            extents = ",".join(str(size) for size in stored_b_dims)
            label = "Transition tensor"
            if comments.axes:
                if (
                    len(comments.axes) != 3
                    or set(comments.axes) != {"next_state", "previous_state", "action"}
                    or "_".join(comments.axes) not in B_ORDERS
                ):
                    raise ExportError(f"unsupported transition axis labels: {comments.axes}")
                label += f": B[{', '.join(comments.axes)}]"
            lines.append(("B", f"B[{extents},type=float]   # {label}"))
        elif len(stored_b_dims) == 2:
            lines.append(
                ("B", f"B[{s},{s},type=float]   # Transition matrix: B[next_state, previous_state]")
            )
        elif b_order == B_ORDER:
            lines.append(
                (
                    "B",
                    f"B[{s},{s},{u},type=float]   "
                    "# Transition matrix: B[next_state, previous_state, actions]",
                )
            )
        else:
            assert b_order is not None
            inner = (
                "next_state, previous_state"
                if "action_next" in b_order
                else ("previous_state, next_state")
            )
            lines.append(
                ("B", f"B[{u},{s},{s},type=float]   # Transition matrix: B[actions, {inner}]")
            )
    if "C" in names:
        lines.append(("C", f"C[{o},type=float]   # Preferences over outcomes"))
    if "D" in names:
        lines.append(("D", f"D[{s},type=float]   # Prior over hidden states"))
    if "E" in names:
        lines.append(("E", f"E[{u},type=float]   # Habit over actions"))
    lines.append(("s", f"s[{s},1,type=float]   # Hidden state"))
    if "B" in names:
        lines.append(("s_prime", f"s_prime[{s},1,type=float]   # Next hidden state"))
    lines.append(("o", f"o[{o},1,type=int]   # Observation"))
    if u is not None:
        lines.append(("u", "u[1,type=int]   # Action taken"))
        if "C" in names or "E" in names:
            lines.append(("π", f"π[{u},type=float]   # Distribution over actions"))
    if "C" in names:
        lines.append(
            ("G", f"G[{u},type=float]   # Expected free energy" if u else "G[1,type=float]")
        )
    lines.append(("t", "t[1,type=int]   # Discrete time step"))
    return lines


def _connection_lines(connections: Iterable[Connection | str]) -> list[tuple[str, str, str]]:
    parsed: list[Connection] = []
    for item in connections:
        if isinstance(item, str):
            match = _CONNECTION.match(item.strip())
            if match is None:
                raise ExportError(f"not a GNN connection: {item!r}")
            parsed.append((match["source"], match["kind"], match["target"]))
        else:
            source, kind, target = item
            if kind not in (">", "-") or not (
                _NAME_ONLY.match(source) and _NAME_ONLY.match(target)
            ):
                raise ExportError(f"not a GNN connection: {item!r}")
            parsed.append((source, kind, target))
    return parsed


def _single_line(label: str, text: str) -> str:
    if not text.strip() or len(text.splitlines()) != 1:
        raise ExportError(f"{label} must be one non-empty line, got {text!r}")
    if text.strip().startswith("##"):
        raise ExportError(f"{label} cannot start with ## (it would open a section): {text!r}")
    return text.strip()


def _declared_axes(tensors: Mapping[str, Tensor], b_order: str | None) -> Mapping[str, Tensor]:
    """The tensors with ``B`` moved into ``[next][previous][action]``, for checking shapes.

    ``B`` is stored as ``b_order`` says. The canonical order is returned unchanged.
    """
    if b_order is None:
        # Only the extents matter in this view. The original literal and its lack of
        # an order declaration are both preserved when writing the file.
        try:
            extents = dimensions(tensors["B"]) if "B" in tensors else ()
        except ShapeError as error:
            raise ExportError(str(error)) from error
        if len(extents) != 3 or extents[0] == extents[1] or extents[1] != extents[2]:
            return tensors
        b_order = "action_next_state_previous_state"
    if b_order not in B_ORDERS:
        raise ExportError(f"b_order must be one of {list(B_ORDERS)}, got {b_order!r}")
    if b_order == B_ORDER:
        return tensors
    stored = tensors.get("B")
    if stored is None:
        raise ExportError(f"b_order {b_order} needs a three-axis B tensor")
    try:
        dims = dimensions(stored)
    except ShapeError as error:
        raise ExportError(str(error)) from error
    if len(dims) != 3:
        raise ExportError(f"b_order {b_order} needs a three-axis B tensor")
    count, first, second = dims
    if b_order == "action_next_state_previous_state":  # stored[a][n][p]
        moved = tuple(
            tuple(tuple(stored[a][n][p] for a in range(count)) for p in range(second))
            for n in range(first)
        )
    else:  # stored[a][p][n]
        moved = tuple(
            tuple(tuple(stored[a][p][n] for a in range(count)) for p in range(first))
            for n in range(second)
        )
    return {**tensors, "B": moved}


def to_gnn(
    name: str,
    tensors: Mapping[str, Tensor],
    *,
    connections: Sequence[Connection | str] | None = None,
    ontology: Mapping[str, str] | None = None,
    annotation: str | None = None,
    section: str = "ActInfPOMDP",
    variables: Sequence[str] = (),
    num_timesteps: int = 10,
    b_order: str | None = B_ORDER,
    b_comments: TransitionComments = _NO_TRANSITION_COMMENTS,
    tying: str | None = None,
) -> str:
    """Write a single-factor discrete model as a complete GNN Markdown document.

    ``tensors`` maps ``A`` and any of ``B``, ``C``, ``D``, ``E`` to nested sequences of
    numbers, with the conventions of :func:`categorical_gnn.generative.shape_of`. The
    document has every section the exemplars have, in their order, from ``GNNSection``
    to ``Signature``. ``connections`` defaults to :func:`default_connections` and
    ``ontology`` to :func:`default_ontology`; a given ontology replaces the default.
    ``variables`` adds declaration lines for variables of custom connections. Every
    endpoint of a connection must be declared, which is what GNN's validation checks.
    A three-axis ``B`` with an explicit ``b_order`` has that declaration in
    ``ModelParameters``. The default is ``B[next][previous][action]``, the order
    :func:`categorical_gnn.gnn_io.load` calls declared. :func:`categorical_gnn.gnn_io.load`
    keeps a literal in whatever nesting the file used and records the order the file's
    ``ModelParameters`` declare as ``GnnModel.declared_b_order``. Pass that order to write
    the tensors of a loaded file back as the file had them: the pinned extractor refuses a
    declared order that contradicts the one order in which the masses of ``B`` give laws,
    when there is exactly one. Pass the order GNN's builder read
    (``CanonicalReport.b_source_order`` in :mod:`categorical_gnn.gnn_canonical`) to keep
    what the builder makes of the file; for a file that declared no order, the default
    can give a different canonical reading. The pinned strict type checker evaluates a declared
    transition tensor along its next-state axis, including action-first blocks
    in next/previous or previous/next order.

    ``tying`` is the text of a ``Tying`` section in the syntax of
    :mod:`categorical_gnn.gnn_tying`. It is written between ``ModelParameters`` and
    ``Footer``, where GNN keeps it and gives it no meaning. Its cells are indexed in the
    order ``B[next][previous][action]`` whatever ``b_order`` is. Before anything is
    written the section is checked against the shape, and its numerals are read as
    rationals, so that a section which fixes one class of entries to two values is
    refused. Whether a numeral belongs to some other arithmetic is not decided here,
    because a GNN file names no arithmetic. Without ``tying`` no such section is written.

    The output is deterministic text: the same arguments give the same bytes.
    """
    title = _single_line("the model name", name)
    kind = _single_line("the section", section)
    if "continuous" in kind.lower():
        raise ExportError("a discrete model cannot carry a continuous GNN section")
    if num_timesteps < 1:
        raise ExportError("num_timesteps must be positive")
    view = _declared_axes(tensors, b_order)
    shape = _shape(view)
    _require_sizes(shape)
    names = {p.name for p in shape.parameters}
    o, s = shape.sizes[OUTCOME], shape.sizes[STATE]
    u = shape.sizes.get(ACTION)
    three_axis = "B" in names and u is not None and len(shape.parameter("B").axes) == 3

    edges = _connection_lines(default_connections(view) if connections is None else connections)
    terms = dict(default_ontology(view) if ontology is None else ontology)
    stored_b_dims = dimensions(tensors["B"]) if "B" in names else ()
    declared = _declarations(shape, b_order, stored_b_dims, b_comments)
    declared_lines = [line for _, line in declared]
    declared_names = {n for n, _ in declared}
    for extra in variables:
        match = _DECLARATION.match(extra.strip())
        if match is None or len(extra.splitlines()) != 1:
            raise ExportError(f"not a GNN variable declaration: {extra!r}")
        declared_lines.append(extra.strip())
        declared_names.add(match["name"])
    undeclared = sorted({n for e in edges for n in (e[0], e[2])} - declared_names)
    if undeclared:
        raise ExportError(f"connections name undeclared variables {undeclared}")
    for term_name, term in terms.items():
        if not _NAME_ONLY.match(term_name) or not _NAME_ONLY.match(term):
            raise ExportError(f"not an ontology annotation: {term_name}={term}")

    text = annotation
    if text is None:
        parts = [f"- {o} outcomes and {s} hidden states."]
        parts.append(f"- {u} actions." if u is not None else "- No actions: passive dynamics.")
        parts.append("- Tensors: " + ", ".join(sorted(names)) + ".")
        if three_axis and b_order is not None:
            parts.append(f"- B is stored in the order {b_order}.")
        text = "Discrete generative model written by categorical_gnn:\n" + "\n".join(parts)
    for line in text.splitlines():
        if line.lstrip().startswith("##"):
            raise ExportError("an annotation line cannot start with ## (it would open a section)")
    if not text.strip():
        raise ExportError("the annotation is empty")

    blocks: list[str] = [
        f"# GNN Example: {title}",
        "# GNN Version: 1.0",
        "# Written by categorical_gnn.gnn_export; every number is a decimal that reads back "
        "exactly.",
        "",
        "## GNNSection",
        kind,
        "",
        "## GNNVersionAndFlags",
        "GNN v1",
        "",
        "## ModelName",
        title,
        "",
        "## ModelAnnotation",
        text.strip("\n"),
        "",
        "## StateSpaceBlock",
        *declared_lines,
        "",
        "## Connections",
        *(f"{a}{k}{b}" for a, k, b in edges),
        "",
        "## InitialParameterization",
    ]
    for parameter in shape.parameters:
        values = tensors[parameter.name]
        if parameter.name != "B":
            blocks.append(f"# {parameter.name}")
        elif not three_axis or b_order is not None:
            order = b_order if three_axis else "(next_state, previous_state)"
            blocks.append(f"# B: stored as {order}")
            if not three_axis or b_order == B_ORDER:
                blocks.append("# rows are next states, columns are previous states.")
        elif b_comments.slice_convention:
            descriptions = {
                "rows_next_columns_previous": "rows are next states, columns are previous states",
                "rows_previous_columns_next": "rows are previous states, columns are next states",
            }
            description = descriptions.get(b_comments.slice_convention)
            if description is None:
                raise ExportError(
                    f"unsupported transition slice convention: {b_comments.slice_convention}"
                )
            blocks.append(f"# B: {description}.")
        body = render_tensor(values)
        if len(dimensions(values)) == 1:
            blocks.append(f"{parameter.name}={{{body}}}")
        else:
            blocks += [f"{parameter.name}={{", f"  {body}", "}"]
        blocks.append("")
    blocks += [
        "## Equations",
        "# No equations are written: the tensors above are the whole specification.",
        "",
        "## Time",
    ]
    blocks += (
        ["Time=t", "Dynamic", "Discrete", "ModelTimeHorizon=Unbounded"]
        if "B" in names
        else ["Static"]
    )
    blocks += ["", "## ActInfOntologyAnnotation", *(f"{n}={t}" for n, t in terms.items()), ""]
    blocks += ["## ModelParameters", f"num_hidden_states: {s}", f"num_obs: {o}"]
    blocks.append(f"num_actions: {u if u is not None else 1}")
    blocks.append(f"num_timesteps: {num_timesteps}")
    if three_axis and b_order is not None:
        blocks.append(f"b_tensor_order: {b_order}")
    if tying is not None:
        blocks += ["", f"## {gnn_tying.SECTION}", *_tying_lines(shape, tying)]
    blocks += [
        "",
        "## Footer",
        f"{title} - GNN representation written by categorical_gnn.",
        "",
        "## Signature",
        PLACEHOLDER_SIGNATURE,
        "",
    ]
    return "\n".join(blocks)


def _tying_lines(shape: Shape, text: str) -> list[str]:
    """The lines of a ``Tying`` section, after checking them against the shape."""
    lines = text.strip("\n").splitlines()
    if any(line.lstrip().startswith("##") for line in lines):
        raise ExportError("a Tying line cannot start with ## (it would open a section)")
    try:
        gnn_tying.check(GenerativeTheories(shape, decimal_rationals()), text)
    except tying_rules.TyingError as error:
        raise ExportError(f"the Tying section does not fit the model: {error}") from error
    return lines


_ROLE_LETTER = {"state": "S", "outcome": "O", "action": "U"}
_TENSOR_NAME = re.compile(r"^[A-E](?:_[A-Za-z0-9_]+)?$")


def _variable(sort: str) -> str:
    return sort[0].lower() + sort[1:]


def _named(tensor: str, role: str, roles: Mapping[str, str]) -> list[str]:
    """The sorts of a role whose variable answers to a tensor's suffix, as the reader sees it.

    ``S_f0`` answers to ``f0`` and the plain ``S``, ``O`` and ``U`` to the empty suffix.
    """
    suffix = tensor.partition("_")[2]
    return [s for s, kind in roles.items() if kind == role and s.partition("_")[2] == suffix]


def _require_bound_by_name(tensor: str, role: str, sort: str, roles: Mapping[str, str]) -> None:
    """Refuse a tensor whose suffix would make the reader bind another variable.

    The reader looks for a variable with the tensor's suffix before it reads
    ``Connections``. If such a variable exists and is not the one that indexes the
    tensor, the written file would read back with a different axis and no error.
    """
    named = _named(tensor, role, roles)
    if named and named != [sort]:
        raise ExportError(
            f"{tensor} is indexed by {sort}, but its suffix names the {role} sort "
            f"{named[0]}; a reader would bind that one, so rename the tensor or the sort"
        )


def _require_habit_bound(tensor: str, sort: str, shape: Shape, roles: Mapping[str, str]) -> None:
    """Refuse a habit that the reader would bind to another control sort, or to none.

    The reader takes the action variable with the habit's suffix, then the control sort
    of the transition tensor with that suffix, then the only control sort.
    """
    named = _named(tensor, "action", roles)
    if named:
        if named != [sort]:
            _require_bound_by_name(tensor, "action", sort, roles)
        return
    suffix = tensor.partition("_")[2]
    transition = f"B_{suffix}" if suffix else "B"
    for parameter in shape.parameters:
        if parameter.name == transition and len(parameter.axes) == 3:
            if parameter.axes[2] != sort:
                raise ExportError(
                    f"{tensor} is indexed by {sort}, but a reader would give it the control "
                    f"sort {parameter.axes[2]} of {transition}"
                )
            return
    used = {p.axes[2] for p in shape.parameters if p.name[0] == "B" and len(p.axes) == 3}
    controls = [s for s, kind in roles.items() if kind == "action"]
    if controls != [sort] or (used and used != {sort}):
        raise ExportError(
            f"{tensor} is indexed by {sort}, and a reader could not tell which of the control "
            f"sorts {controls} it is over; name it after its sort"
        )


def to_gnn_factorized(
    name: str,
    shape: Shape,
    tensors: Mapping[str, Tensor],
    roles: Mapping[str, str],
    *,
    annotation: str | None = None,
    section: str = "ActInfFactorized",
    num_timesteps: int = 10,
    tying: str | None = None,
) -> str:
    """Write a model with several state factors, modalities or controls as a GNN document.

    ``shape``, ``tensors`` and ``roles`` are those of a
    :class:`categorical_gnn.factorized.Bound`: every tensor is named ``A`` to ``E`` with
    an optional suffix, and ``roles`` gives each index sort the role ``state``,
    ``outcome`` or ``action``. The document is written so that
    :func:`categorical_gnn.factorized.load` binds it to the same shape:

    * each index sort is declared as a variable named after it with the first letter in
      lower case, and a sort must begin with ``S``, ``O`` or ``U`` according to its role,
      because GNN tells the roles of variables apart by their first letter;
    * each tensor is declared with the sizes of its axes and joined in ``Connections``,
      one variable per line, to every variable that indexes it;
    * state variables are declared in the order of the shape, and a likelihood whose
      state axes are in another order, or repeat a sort, is refused, because the reader
      takes the state axes of a likelihood in the order of declaration;
    * the reader looks for a variable with a tensor's suffix before it reads
      ``Connections``, so a tensor whose suffix names another variable of the role it
      needs, such as ``D_b`` over ``S_a`` beside a sort ``S_b``, is refused;
    * a transition tensor is written ``[next][previous][action]``, which the reader
      keeps as it stands: it moves only a literal whose first size differs from the
      size of the state sort, and here the first size is that size. The order is also
      declared in ``ModelParameters`` under ``b_tensor_order_<suffix>``, the key GNN's
      own renderers read for a per-factor tensor, since they take a cube with no
      declared order to be one matrix per action. The declaration describes the tensor
      as given: a :class:`~categorical_gnn.factorized.Bound` has already been read in
      the order its source declared. This package does not run GNN's renderers, so
      what they make of the file is not checked here.

    ``tying`` is written as for :func:`to_gnn`. The output is deterministic text.
    """
    title = _single_line("the model name", name)
    kind = _single_line("the section", section)
    if num_timesteps < 1:
        raise ExportError("num_timesteps must be positive")
    _require_sizes(shape)
    if not shape.parameters:
        raise ExportError("the shape has no tensors, so there is nothing to write")
    names = [parameter.name for parameter in shape.parameters]
    if any(a[0] == "E" and b[0] != "E" for a, b in zip(names, names[1:], strict=False)):
        raise ExportError("habits are read last, so they must come after the other tensors")
    if set(roles) != set(shape.sizes):
        raise ExportError("every index sort needs a role, and only index sorts have one")
    for sort, role in roles.items():
        if role not in _ROLE_LETTER:
            raise ExportError(f"{sort} has the unknown role {role!r}")
        if not re.fullmatch(rf"{_ROLE_LETTER[role]}(?:_[A-Za-z0-9_]+)?", sort):
            raise ExportError(
                f"the {role} sort {sort} must be {_ROLE_LETTER[role]} or begin with "
                f"{_ROLE_LETTER[role]}_, since GNN reads the role of a variable from its name"
            )
    states = [sort for sort in shape.sizes if roles[sort] == "state"]
    declared: list[str] = []
    edges: list[Connection] = []
    body: list[str] = []
    for sort, size in shape.sizes.items():
        kind_of = "float" if roles[sort] == "state" else "int"
        declared.append(f"{_variable(sort)}[{size},1,type={kind_of}]   # {roles[sort]} index set")
    for parameter in shape.parameters:
        tensor, axes = parameter.name, parameter.axes
        if not _TENSOR_NAME.match(tensor):
            raise ExportError(f"{tensor} is not a tensor name: A to E with an optional suffix")
        want = tuple(shape.sizes[sort] for sort in axes)
        try:
            given = dimensions(tensors[tensor])
        except KeyError:
            raise ExportError(f"no values were given for {tensor}") from None
        except ShapeError as error:
            raise ExportError(f"{tensor}: {error}") from error
        if given != want:
            raise ExportError(f"{tensor} has dimensions {given}, and its axes have sizes {want}")
        kinds = tuple(roles[sort] for sort in axes)
        letter = tensor[0]
        if parameter.law_axis != (None if letter == "C" else 0):
            raise ExportError(
                f"{tensor} has law axis {parameter.law_axis}; a reader gives A, B, D and E "
                "the law axis 0 and C none"
            )
        expected: tuple[str, ...]
        if letter == "A":
            expected = ("outcome", *("state",) * (len(axes) - 1))
            if len(axes) < 2:
                raise ExportError(f"{tensor} needs an outcome axis and a state axis")
            if kinds != expected:
                raise ExportError(f"{tensor} has axes of roles {kinds}, expected {expected}")
            if "_" not in tensor and len(axes) > 2:
                raise ExportError(
                    f"{tensor} has {len(axes) - 1} state axes; GNN reads a plain A as a matrix, "
                    "so name a likelihood over several factors with a suffix"
                )
            if list(axes[1:]) != [sort for sort in states if sort in axes[1:]]:
                raise ExportError(
                    f"the state axes of {tensor} are {list(axes[1:])}, which is not the order "
                    f"of the state sorts {states} without repeats"
                )
            _require_bound_by_name(tensor, "outcome", axes[0], roles)
            edges += [(_variable(sort), ">", tensor) for sort in axes[1:]]
            edges.append((tensor, ">", _variable(axes[0])))
        elif letter == "B":
            expected = ("state", "state", "action")[: len(axes)]
            if len(axes) not in (2, 3) or axes[0] != axes[1]:
                raise ExportError(f"{tensor} needs two axes of one state sort, then an action")
            _require_bound_by_name(tensor, "state", axes[0], roles)
            edges.append((_variable(axes[0]), ">", tensor))
            if len(axes) == 3:
                edges.append((_variable(axes[2]), ">", tensor))
            edges.append((tensor, ">", _variable(axes[0])))
        elif letter == "C":
            expected = ("outcome",)
            if kinds == expected:
                _require_bound_by_name(tensor, "outcome", axes[0], roles)
            edges.append((tensor, "-", _variable(axes[0])))
        elif letter == "D":
            expected = ("state",)
            if kinds == expected:
                _require_bound_by_name(tensor, "state", axes[0], roles)
            edges.append((tensor, ">", _variable(axes[0])))
        else:
            expected = ("action",)
            if kinds == expected:
                _require_habit_bound(tensor, axes[0], shape, roles)
            edges.append((tensor, ">", _variable(axes[0])))
        if kinds != expected:
            raise ExportError(f"{tensor} has axes of roles {kinds}, expected {expected}")
        sizes = ",".join(str(size) for size in want)
        declared.append(f"{tensor}[{sizes},type=float]   # indexed by {', '.join(axes)}")
        try:
            values = render_tensor(tensors[tensor])
        except ExportError as error:
            raise ExportError(f"{tensor}: {error}") from error
        body.append(f"# {tensor}[{', '.join(axes)}]")
        if len(want) == 1:
            body.append(f"{tensor}={{{values}}}")
        else:
            body += [f"{tensor}={{", f"  {values}", "}"]
        body.append("")
    indexed = {sort for parameter in shape.parameters for sort in parameter.axes}
    if unused := sorted(set(shape.sizes) - indexed):
        raise ExportError(f"no tensor is indexed by {unused}; a reader would drop them")
    if unknown := sorted(set(tensors) - {p.name for p in shape.parameters}):
        raise ExportError(f"values were given for {unknown}, which the shape does not have")

    text = annotation
    if text is None:
        text = "Factorized discrete generative model written by categorical_gnn:\n" + "\n".join(
            f"- {role} sorts: "
            + (
                ", ".join(f"{s} ({shape.sizes[s]})" for s in shape.sizes if roles[s] == role)
                or "none"
            )
            for role in _ROLE_LETTER
        )
    for line in text.splitlines():
        if line.lstrip().startswith("##"):
            raise ExportError("an annotation line cannot start with ## (it would open a section)")
    if not text.strip():
        raise ExportError("the annotation is empty")

    def product_of(role: str) -> int:
        total = 1
        for sort, size in shape.sizes.items():
            if roles[sort] == role:
                total *= size
        return total

    dynamic = any(p.name[0] == "B" for p in shape.parameters)
    blocks = [
        f"# GNN Example: {title}",
        "# GNN Version: 1.0",
        "# Written by categorical_gnn.gnn_export; every number is a decimal that reads back "
        "exactly.",
        "",
        "## GNNSection",
        kind,
        "",
        "## GNNVersionAndFlags",
        "GNN v1",
        "",
        "## ModelName",
        title,
        "",
        "## ModelAnnotation",
        text.strip("\n"),
        "",
        "## StateSpaceBlock",
        *declared,
        "",
        "## Connections",
        *(f"{a}{k}{b}" for a, k, b in dict.fromkeys(edges)),
        "",
        "## InitialParameterization",
        *body,
        "## Equations",
        "# No equations are written: the tensors above are the whole specification.",
        "",
        "## Time",
        *(
            ["Time=t", "Dynamic", "Discrete", "ModelTimeHorizon=Unbounded"]
            if dynamic
            else ["Static"]
        ),
        "",
        "## ActInfOntologyAnnotation",
        *(f"{_variable(sort)}={roles[sort].capitalize()}Variable" for sort in shape.sizes),
        "",
        "## ModelParameters",
        f"num_hidden_states: {product_of('state')}",
        f"num_obs: {product_of('outcome')}",
        f"num_actions: {max([shape.sizes[s] for s in shape.sizes if roles[s] == 'action'] or [1])}",
        f"num_factors: {len(states)}",
        f"num_modalities: {sum(role == 'outcome' for role in roles.values())}",
        f"num_timesteps: {num_timesteps}",
    ]
    for parameter in shape.parameters:
        if parameter.name[0] == "B" and len(parameter.axes) == 3:
            suffix = parameter.name.partition("_")[2]
            key = f"b_tensor_order_{suffix}" if suffix else "b_tensor_order"
            blocks.append(f"{key}: {B_ORDER}")
    if tying is not None:
        blocks += ["", f"## {gnn_tying.SECTION}", *_tying_lines(shape, tying)]
    blocks += [
        "",
        "## Footer",
        f"{title} - GNN representation written by categorical_gnn.",
        "",
        "## Signature",
        PLACEHOLDER_SIGNATURE,
        "",
    ]
    return "\n".join(blocks)


def write_gnn(path: str | Path, name: str, tensors: Mapping[str, Tensor], **options: Any) -> Path:
    """Write :func:`to_gnn` output to ``path`` as UTF-8 and return the path.

    Parent directories are created. The bytes depend only on the arguments.
    """
    target = Path(path)
    document = to_gnn(name, tensors, **options)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(document.encode("utf-8"))
    return target


def export_models(
    theories: GenerativeTheories,
    tensor_sets: Iterable[Mapping[str, Tensor]],
    directory: str | Path,
    stem: str,
) -> list[Path]:
    """Write one GNN file per tensor assignment: a model class as a folder of files.

    ``tensor_sets`` are assignments over the arithmetic of ``theories``, for example
    from :meth:`~categorical_gnn.generative.GenerativeTheories.enumerate_architecture`.
    Their elements are written as exact decimals. The overflow element of the grid
    arithmetic is not a number and is refused, as is a rational with no finite decimal
    expansion. Files are named ``<stem>_0000.md``, ``<stem>_0001.md`` and so on, in the
    order given. Every assignment must have the shape of ``theories``. Every document is
    built before any file is written, so a refused assignment leaves the directory as it
    was.
    """
    folder = Path(directory)
    if not stem or Path(stem).name != stem or stem in (".", ".."):
        raise ExportError(f"the stem must be a plain file name, got {stem!r}")
    shape = theories.shape
    want = {p.name: tuple(shape.sizes[sort] for sort in p.axes) for p in shape.parameters}
    documents: list[tuple[Path, str]] = []
    for index, assignment in enumerate(tensor_sets):
        given = {name: dimensions(assignment[name]) for name in want if name in assignment}
        if given != want or set(assignment) != set(want):
            raise ExportError(f"assignment {index} does not have the shape {want}")
        decimals = _decimals(assignment, index)
        documents.append(
            (folder / f"{stem}_{index:04d}.md", to_gnn(f"{stem} {index:04d}", decimals))
        )
    written: list[Path] = []
    for path, document in documents:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(document.encode("utf-8"))
        written.append(path)
    return written


def _decimals(assignment: Mapping[str, Tensor], index: int) -> dict[str, Any]:
    def convert(value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            return tuple(convert(item) for item in value)
        if isinstance(value, str) and value == OVERFLOW:
            raise ExportError(
                f"assignment {index} holds the overflow element, which is not a number"
            )
        return value

    return {name: convert(tensor) for name, tensor in assignment.items()}


# ----------------------------------------------------------------------- theories


def _term_document(term: Term) -> dict[str, Any]:
    if isinstance(term, Var):
        return {"kind": "var", "name": term.name, "sort": term.sort}
    return {"kind": "app", "op": term.op, "args": [_term_document(arg) for arg in term.args]}


def _formula_document(formula: Formula) -> dict[str, Any]:
    match formula:
        case Top():
            return {"kind": "top"}
        case Bottom():
            return {"kind": "bottom"}
        case Eq(left, right):
            return {"kind": "eq", "left": _term_document(left), "right": _term_document(right)}
        case Pred(name, args):
            return {"kind": "pred", "name": name, "args": [_term_document(a) for a in args]}
        case And(parts):
            return {"kind": "and", "parts": [_formula_document(p) for p in parts]}
        case Or(parts):
            return {"kind": "or", "parts": [_formula_document(p) for p in parts]}
        case Exists(var, body):
            return {
                "kind": "exists",
                "var": {"name": var.name, "sort": var.sort},
                "body": _formula_document(body),
            }
    raise ExportError(f"not a coherent formula: {formula!r}")


def theory_document(theory: Theory) -> dict[str, Any]:
    """Describe a theory as nested dictionaries and lists that ``json`` can write.

    The document has the signature (sorts, operations, predicates), the sequents with
    their names, contexts and structured premises and conclusions, the notes, and the
    smallest standard fragment of coherent logic that holds the theory. Keys come in a
    fixed order, so :func:`theory_json` is deterministic. :func:`from_document` reads
    it back.
    """
    signature = theory.signature
    return {
        "format": DOCUMENT_FORMAT,
        "name": theory.name,
        "fragment": fragment(theory),
        "signature": {
            "sorts": list(signature.sorts),
            "operations": [
                {"name": op.name, "args": list(op.args), "result": op.result}
                for op in signature.operations
            ],
            "predicates": [
                {"name": pred.name, "args": list(pred.args)} for pred in signature.predicates
            ],
        },
        "sequents": [
            {
                "name": sequent.name,
                "context": [{"name": v.name, "sort": v.sort} for v in sequent.context],
                "premise": _formula_document(sequent.premise),
                "conclusion": _formula_document(sequent.conclusion),
            }
            for sequent in theory.sequents
        ],
        "notes": list(theory.notes),
    }


def theory_json(theory: Theory) -> str:
    """The theory document as indented JSON text with a trailing newline."""
    return json.dumps(theory_document(theory), indent=2, ensure_ascii=False) + "\n"


def _field(data: Mapping[str, Any], key: str) -> Any:
    try:
        return data[key]
    except KeyError, TypeError:
        raise ExportError(f"the document is missing {key!r}") from None


def _term_from(data: Mapping[str, Any]) -> Term:
    kind = _field(data, "kind")
    if kind == "var":
        return Var(_field(data, "name"), _field(data, "sort"))
    if kind == "app":
        return App(_field(data, "op"), tuple(_term_from(a) for a in _field(data, "args")))
    raise ExportError(f"unknown term kind {kind!r}")


def _formula_from(data: Mapping[str, Any]) -> Formula:
    kind = _field(data, "kind")
    if kind == "top":
        return Top()
    if kind == "bottom":
        return Bottom()
    if kind == "eq":
        return Eq(_term_from(_field(data, "left")), _term_from(_field(data, "right")))
    if kind == "pred":
        return Pred(_field(data, "name"), tuple(_term_from(a) for a in _field(data, "args")))
    if kind in ("and", "or"):
        parts = tuple(_formula_from(p) for p in _field(data, "parts"))
        return And(parts) if kind == "and" else Or(parts)
    if kind == "exists":
        var = _field(data, "var")
        return Exists(
            Var(_field(var, "name"), _field(var, "sort")), _formula_from(_field(data, "body"))
        )
    raise ExportError(f"unknown formula kind {kind!r}")


def from_document(document: Mapping[str, Any]) -> Theory:
    """Rebuild the theory that :func:`theory_document` described.

    The result equals the original theory, and carries its notes. A malformed document
    raises :class:`ExportError`; a document whose sequents are ill sorted raises it too,
    wrapping the :class:`~categorical_gnn.logic.LogicError` of the theory constructor.
    """
    if _field(document, "format") != DOCUMENT_FORMAT:
        raise ExportError(f"unsupported document format {document['format']!r}")
    data = _field(document, "signature")
    try:
        signature = Signature(
            tuple(_field(data, "sorts")),
            tuple(
                Operation(_field(op, "name"), tuple(_field(op, "args")), _field(op, "result"))
                for op in _field(data, "operations")
            ),
            tuple(
                Predicate(_field(p, "name"), tuple(_field(p, "args")))
                for p in _field(data, "predicates")
            ),
        )
        sequents = tuple(
            Sequent(
                tuple(Var(_field(v, "name"), _field(v, "sort")) for v in _field(s, "context")),
                _formula_from(_field(s, "premise")),
                _formula_from(_field(s, "conclusion")),
                _field(s, "name"),
            )
            for s in _field(document, "sequents")
        )
        return Theory(
            _field(document, "name"), signature, sequents, tuple(_field(document, "notes"))
        )
    except LogicError as error:
        raise ExportError(f"the document is not a well formed theory: {error}") from error
