"""Read Generalized Notation Notation files through the pinned GNN extraction API.

The GNN package parses the file. This module keeps the parts the categorical
constructions use: the connection graph, the tensors of the initial parameterization,
and the ontology annotations. It also turns the connection graph into a schema.
"""

from __future__ import annotations

import os
import re
from collections.abc import Collection
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from io import StringIO
from math import isfinite
from pathlib import Path
from tokenize import NUMBER, TokenError, generate_tokens
from typing import TYPE_CHECKING, Any

from .category import Arrow, Presentation

if TYPE_CHECKING:
    from gnn.extract.pomdp_extractor import POMDPStateSpace

MODELS = Path(__file__).resolve().parents[2] / "models"
MODELS_ENV = "CATEGORICAL_GNN_MODELS_DIR"


def default_models_dir() -> Path:
    """The default models directory: ``CATEGORICAL_GNN_MODELS_DIR`` if set, else ``MODELS``."""
    configured = os.environ.get(MODELS_ENV)
    return Path(configured) if configured else MODELS


TENSOR_NAMES = ("A", "B", "C", "D", "E")
VECTOR_NAMES = ("C", "D", "E")
CONTINUOUS_TENSOR_NAMES = frozenset({"F", "H", "Q", "R", "prior_mean", "prior_cov"})
TENSOR_KEY = re.compile(r"^[A-E](?:_[A-Za-z0-9_]+)?$")
"""The parameter names read as tensors of a factorized model: ``A_m0``, ``B_loc``, ``D``."""


class GnnError(ValueError):
    """A GNN file could not be read as a discrete generative model."""


@dataclass(frozen=True)
class TransitionComments:
    """Source axis labels and per-slice descriptions outside ModelParameters."""

    axes: tuple[str, ...] = ()
    slice_convention: str | None = None


@dataclass(frozen=True)
class GnnModel:
    """The parts of a parsed GNN file used by this package."""

    name: str
    section: str
    path: Path
    sha256: str
    connections: tuple[tuple[str, str, str], ...]
    tensors: dict[str, Any]
    ontology: dict[str, str]
    tying: str | None = None
    """The text of the file's ``Tying`` section, read by :mod:`categorical_gnn.gnn_tying`."""
    dropped_tensors: tuple[str, ...] = ()
    """Parameterized tensor names in ``InitialParameterization`` not kept by ``load``."""
    declared_b_order: str | None = None
    """The axis order ``ModelParameters`` declares for ``B``, or ``None`` when it declares none.

    It is GNN's own reading of ``b_tensor_order`` and its aliases, one of
    ``next_state_previous_state_action``, ``action_next_state_previous_state`` and
    ``action_previous_state_next_state``. :func:`load` keeps the ``B`` literal in the nesting
    the file wrote, so this is the nesting of ``tensors["B"]`` as the file declares it. A file
    written from these tensors must declare the same order: the pinned GNN extractor refuses
    a declaration that contradicts a ``B`` whose orientation it detects from the masses.
    """

    transition_comments: TransitionComments = TransitionComments()

    @property
    def variables(self) -> tuple[str, ...]:
        """Every variable named in the connections or the tensors, in first-use order."""
        names: dict[str, None] = {}
        for source, _kind, target in self.connections:
            names.setdefault(source)
            names.setdefault(target)
        for name in self.tensors:
            names.setdefault(name)
        return tuple(names)


@dataclass(frozen=True)
class Variable:
    """A state, observation or action variable declared in a ``StateSpaceBlock``."""

    name: str
    role: str
    dimensions: tuple[int, ...]


@dataclass(frozen=True)
class FactorizedGnn:
    """A parsed GNN file with every tensor it defines, before axes are bound to variables.

    ``tensors`` holds each parameter whose name matches :data:`TENSOR_KEY`, with the
    nesting the file used. ``declared`` holds the dimensions the ``StateSpaceBlock``
    declares for those names. ``variables`` lists the declared state, observation and
    action variables in file order. ``other_parameters`` names the parameters that are
    not tensors of the generative model, such as precisions; they are listed so that
    nothing the file defines is dropped without notice. ``connections`` has one entry
    for each pair of variables: a grouped end such as ``(s_f0, u)>B_f0`` is split.
    """

    name: str
    section: str
    path: Path
    sha256: str
    connections: tuple[tuple[str, str, str], ...]
    tensors: dict[str, Any]
    declared: dict[str, tuple[int, ...]]
    declared_ranks: dict[str, int]
    """The number of axes each tensor is declared with, where every one is a number."""
    orders: dict[str, str]
    """The axis order ``ModelParameters`` declares for a transition tensor, by tensor name."""
    variables: tuple[Variable, ...]
    other_parameters: tuple[str, ...]
    ontology: dict[str, str]
    tying: str | None = None
    unparameterized: dict[str, tuple[int, ...]] | None = None
    """The tensors the ``StateSpaceBlock`` declares and the file gives no value, with their
    declared dimensions."""


def _freeze(value: Any) -> Any:
    """A tensor literal as nested tuples of finite doubles.

    The extractor passes through whatever a literal holds. An entry that is not a real,
    finite number, such as a quoted numeral, ``None`` or a complex number, raises
    :class:`GnnError`: a quoted numeral would otherwise be rounded to a double without
    the check that the authored decimal survives.
    """
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise GnnError(f"the tensor entry {value!r} is not a finite number")
    return float(value)


def _frozen(source: Path, name: str, value: Any) -> Any:
    try:
        return _freeze(value)
    except (GnnError, OverflowError) as error:
        raise GnnError(f"{source.name}: {name}: {error}") from error


def _squeeze(value: Any) -> Any:
    """Drop a leading axis of length one, which GNN uses for row vectors."""
    while isinstance(value, tuple) and len(value) == 1 and isinstance(value[0], tuple):
        value = value[0]
    return value


_HEADING = re.compile(r"^##(?!#)\s*(.*?)\s*$")
_PARAMETER_ASSIGNMENT = re.compile(
    r"(?m)^[ \t]*(?P<name>[A-Za-z_][A-Za-z0-9_]*)[ \t]*=[ \t]*"
    r"(?P<value>\{[^}]*\}|[^\n]*)"
)

GNN_HEADINGS = frozenset(
    {
        "GNNSection",
        "GNNVersionAndFlags",
        "ModelName",
        "ModelAnnotation",
        "StateSpaceBlock",
        "Connections",
        "InitialParameterization",
        "Equations",
        "Time",
        "ActInfOntologyAnnotation",
        "ModelParameters",
        "Footer",
        "Signature",
    }
)
"""The section headings of a GNN file, as the pinned examples use them."""


def section_text(document: str, heading: str) -> str | None:
    """The body of one ``## heading`` section of a GNN Markdown document, or ``None``.

    The body runs to the next ``##`` heading. GNN's own parser keeps only the last of
    two sections with one heading, so a heading that occurs twice raises
    :class:`GnnError` and nothing is dropped without notice.
    """
    bodies: list[list[str]] = []
    current: list[str] | None = None
    for line in document.splitlines():
        match = _HEADING.match(line)
        if match is None:
            if current is not None:
                current.append(line)
            continue
        current = [] if match[1] == heading else None
        if current is not None:
            bodies.append(current)
    if len(bodies) > 1:
        raise GnnError(f"the section {heading} occurs {len(bodies)} times")
    return "\n".join(bodies[0]).strip("\n") if bodies else None


def _check_decimal_precision(document: str, tensors: Collection[str]) -> None:
    """Ensure the extractor's doubles preserve the exact authored tensor decimals."""
    section = section_text(document, "InitialParameterization") or ""
    source = "\n".join(line for line in section.splitlines() if not line.lstrip().startswith("#"))
    assignments = {m["name"]: m["value"] for m in _PARAMETER_ASSIGNMENT.finditer(source)}
    for name in tensors:
        if name not in assignments:
            raise GnnError(f"cannot verify the authored literals for {name}")
        try:
            for token in generate_tokens(StringIO(assignments[name]).readline):
                if token.type != NUMBER:
                    continue
                literal = token.string
                exact = (
                    Decimal(int(literal, 0))
                    if literal.lower().startswith(("0x", "0o", "0b"))
                    else Decimal(literal)
                )
                if Decimal(repr(float(exact))) != exact:
                    raise GnnError(
                        f"{name} literal {literal} loses precision when read as a double"
                    )
        except (InvalidOperation, TokenError) as error:
            raise GnnError(f"cannot verify the authored literals for {name}") from error


def extract_document(document: str, name: str, *, insert_default_c: bool) -> POMDPStateSpace:
    """Extract an authored document with the pinned core's typed strict reader."""
    from gnn.extract.pomdp_extractor import extract_pomdp_from_content

    space = extract_pomdp_from_content(
        document, strict_validation=True, on_error="raise", insert_default_c=insert_default_c
    )
    if space is None:
        raise GnnError(f"{name}: the GNN extractor returned no model")
    return space


def _read_source(source: Path) -> tuple[bytes, str, POMDPStateSpace]:
    if not source.is_file():
        raise GnnError(f"no GNN file at {source}")
    data = source.read_bytes()
    document = data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    try:
        parsed = extract_document(document, source.name, insert_default_c=False)
    except GnnError:
        raise
    except Exception as error:
        raise GnnError(f"{source.name}: {error}") from error
    return data, document, parsed


def load(path: str | Path) -> GnnModel:
    """Parse one GNN Markdown file with strict validation.

    A bare name such as ``"markov_chain"`` refers to this repository's ``models``.
    """
    from gnn.extract.pomdp_extractor import declared_b_order

    source = Path(path)
    if not source.suffix and not source.exists():
        models_dir = default_models_dir()
        if not models_dir.is_dir():
            raise GnnError(
                f"no model corpus directory at {models_dir}; the installed wheel ships "
                "Apache-2.0 code and its data. Pass "
                f"an explicit GNN file path, --models-dir DIR, or set {MODELS_ENV}"
            )
        source = models_dir / f"{source.name}.md"
    data, document, parsed = _read_source(source)
    authored = parsed.initial_parameterization or {}
    tensors = {
        name: _squeeze(_frozen(source, name, authored[name]))
        if name in VECTOR_NAMES
        else _frozen(source, name, authored[name])
        for name in TENSOR_NAMES
        if name in authored
    }
    if "A" not in tensors:
        factored = sorted(name for name in authored if TENSOR_KEY.match(name) and "_" in name)
        hint = (
            f"; it defines {factored}, which categorical_gnn.factorized.load reads"
            if factored
            else ""
        )
        raise GnnError(f"{source.name}: no likelihood tensor A in InitialParameterization{hint}")
    try:
        _check_decimal_precision(document, tensors.keys())
        tying = tying_text(document)
    except GnnError as error:
        raise GnnError(f"{source.name}: {error}") from error
    dropped = tuple(
        sorted(
            name
            for name in authored
            if name not in tensors and (TENSOR_KEY.match(name) or name in CONTINUOUS_TENSOR_NAMES)
        )
    )
    formal_order = declared_b_order(parsed.model_parameters or {}) or None
    provenance = (parsed.matrix_provenance or {}).get("B", {})
    # A formal declaration overrides state-space comments in the extractor. Record
    # comment axes only when it read them from the StateSpaceBlock itself.
    comment_axes = (
        tuple(provenance["declared_order"])
        if formal_order is None and provenance.get("declared_order_explicit")
        else ()
    )
    return GnnModel(
        name=parsed.model_name or source.stem,
        section=parsed.gnn_section or "",
        path=source,
        sha256=sha256(data).hexdigest(),
        connections=tuple(
            dict.fromkeys((str(a), str(k), str(b)) for a, k, b in parsed.connections or ())
        ),
        tensors=tensors,
        ontology=dict(parsed.ontology_mapping or {}),
        tying=tying,
        dropped_tensors=dropped,
        declared_b_order=formal_order,
        transition_comments=TransitionComments(
            axes=comment_axes, slice_convention=provenance.get("claimed_slice_convention")
        ),
    )


_DECLARED = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\[([^\]]*)\]")


def _declared_dimensions(
    document: str,
) -> tuple[dict[str, tuple[int, ...]], dict[str, int]]:
    """What each ``StateSpaceBlock`` line declares, by variable name.

    The first result holds the numeric dimensions. The second holds the number of
    declared axes, for the lines whose every dimension is a number: a line with a
    symbolic dimension, such as ``A[num_obs,3]``, states no rank here.
    """
    block = section_text(document, "StateSpaceBlock") or ""
    declared: dict[str, tuple[int, ...]] = {}
    ranks: dict[str, int] = {}
    for line in block.splitlines():
        match = _DECLARED.match(line.strip())
        if match is None:
            continue
        parts = [part.strip() for part in match[2].split(",")]
        axes = [part for part in parts if "=" not in part]
        sizes = tuple(int(part) for part in parts if part.isdigit())
        if match[1] in declared and declared[match[1]] != sizes:
            raise GnnError(f"{match[1]} is declared twice with different dimensions")
        declared[match[1]] = sizes
        if len(axes) == len(sizes):
            ranks[match[1]] = len(sizes)
    return declared, ranks


def _ends(text: str) -> list[str]:
    """The variables at one end of a connection: ``(a, b)`` names two."""
    inner = text.strip()
    if inner.startswith("(") and inner.endswith(")"):
        inner = inner[1:-1]
    return [name.strip() for name in inner.split(",") if name.strip()]


def load_factorized(path: str | Path) -> FactorizedGnn:
    """Parse a GNN file and keep every tensor it defines, whatever its name.

    :func:`load` reads the single-factor layout, with tensors named ``A`` to ``E``.
    This function reads the same files and also the factorized layout, where each
    modality and each state factor has its own tensor (``A_m0``, ``B_f1``, ``D_loc``).
    It does not decide which variable indexes which axis:
    :func:`categorical_gnn.factorized.bind` does. The extractor of the pinned GNN
    package checks very little about such files, so two things are checked here: a
    tensor literal must be a non-empty rectangular array, and a file with no tensor at
    all is refused.
    """
    source = Path(path)
    data, document, parsed = _read_source(source)
    authored = parsed.initial_parameterization or {}
    tensors = {
        name: _frozen(source, name, value)
        for name, value in authored.items()
        if TENSOR_KEY.match(name)
    }
    if not tensors:
        raise GnnError(f"{source.name}: no tensor named A to E in InitialParameterization")
    empty = sorted(name for name, value in tensors.items() if not _has_entries(value))
    if empty:
        raise GnnError(f"{source.name}: the literals of {empty} hold no numbers")
    variables = tuple(
        Variable(str(item["name"]), role, _sizes(item["dimensions"]))
        for role, items in (
            ("state", parsed.state_variables),
            ("outcome", parsed.observation_variables),
            ("action", parsed.action_variables),
        )
        for item in items or ()
    )
    connections = tuple(
        dict.fromkeys(
            (a, str(kind), b)
            for left, kind, right in parsed.connections or ()
            for a in _ends(str(left))
            for b in _ends(str(right))
        )
    )
    try:
        _check_decimal_precision(document, tensors.keys())
        declared, ranks = _declared_dimensions(document)
        tying = tying_text(document)
    except GnnError as error:
        raise GnnError(f"{source.name}: {error}") from error
    return FactorizedGnn(
        name=parsed.model_name or source.stem,
        section=parsed.gnn_section or "",
        path=source,
        sha256=sha256(data).hexdigest(),
        connections=connections,
        tensors=tensors,
        declared={name: declared[name] for name in tensors if name in declared},
        declared_ranks={name: ranks[name] for name in tensors if name in ranks},
        orders=_transition_orders(parsed.model_parameters or {}, tensors),
        variables=variables,
        other_parameters=tuple(name for name in authored if name not in tensors),
        ontology=dict(parsed.ontology_mapping or {}),
        tying=tying,
        unparameterized={
            name: sizes
            for name, sizes in declared.items()
            if TENSOR_KEY.match(name) and name not in tensors
        },
    )


def transition_order(parameters: Any, name: str) -> str:
    """Resolve a tensor's declaration using GNN's public axis contract.

    Factorized files retain an unknown authored token for the binding report to
    diagnose at the tensor it concerns.
    """
    from gnn.extract.pomdp_extractor import declared_b_order

    try:
        return declared_b_order(parameters, name=name)
    except ValueError:
        for suffix in dict.fromkeys((name[1:], "")):
            for key in ("b_tensor_order", "B_tensor_order", "transition_tensor_order"):
                if value := parameters.get(key + suffix):
                    return str(value)
        raise


def _transition_orders(parameters: Any, tensors: Collection[str]) -> dict[str, str]:
    return {
        name: order
        for name in tensors
        if name.startswith("B") and (order := transition_order(parameters, name))
    }


def _sizes(dimensions: Any) -> tuple[int, ...]:
    """The leading integer dimensions of a declaration; a symbolic one ends the list.

    Some GNN files declare a dimension by a name, such as the number of policies. A
    variable whose first dimension is symbolic has no size here, and a tensor it indexes
    is refused by :func:`categorical_gnn.factorized.bind` with the variable named.
    """
    sizes: list[int] = []
    for item in dimensions:
        if isinstance(item, bool) or not isinstance(item, int):
            break
        sizes.append(item)
    return tuple(sizes)


def _has_entries(value: Any) -> bool:
    if isinstance(value, tuple):
        return bool(value) and all(_has_entries(item) for item in value)
    return True


def tying_text(document: str) -> str | None:
    """The body of a document's ``Tying`` section, or ``None`` when it has none.

    A line that starts with ``##`` ends a section in GNN, so a comment written
    ``## note`` inside the section would cut it short and the declarations after it
    would be lost. To keep that from passing unnoticed, the section must be followed by
    one of GNN's own headings (:data:`GNN_HEADINGS`) or by the end of the file, and
    anything else raises :class:`GnnError`.
    """
    body = section_text(document, "Tying")
    if body is None:
        return None
    headings = [m[1] for line in document.splitlines() if (m := _HEADING.match(line))]
    after = headings[headings.index("Tying") + 1 :]
    if after and after[0] not in GNN_HEADINGS:
        raise GnnError(
            f"the Tying section is followed by the heading {after[0]!r}, which is not a GNN "
            "section; a line that starts with ## ends the section, so write comments with "
            "one #"
        )
    return body


def _action_outer_tensor(stored: Any) -> Any:
    """``stored[a][n][p]`` as ``moved[n][p][a]``."""
    actions, nexts, previous = len(stored), len(stored[0]), len(stored[0][0])
    return tuple(
        tuple(tuple(stored[a][n][p] for a in range(actions)) for p in range(previous))
        for n in range(nexts)
    )


def declared_reading(model: GnnModel) -> GnnModel:
    """Return the model whose three-axis ``B`` is nested ``[next][previous][action]``.

    When ``ModelParameters`` declares a ``b_tensor_order``, the stored literal is moved
    from that order into GNN's canonical order. When no order is declared, the literal
    is read in GNN's canonical order and the model is returned unchanged. A model without
    a three-axis ``B`` is unchanged. The result declares no further order
    (``declared_b_order`` is ``None``), because its ``B`` is already in canonical order.
    """
    stored = model.tensors.get("B")
    order = model.declared_b_order
    if order is None or stored is None or not isinstance(stored[0][0], tuple):
        return model
    if order == "next_state_previous_state_action":
        moved = stored
    elif order == "action_next_state_previous_state":
        moved = _action_outer_tensor(stored)
    elif order == "action_previous_state_next_state":
        actions, previous, nexts = len(stored), len(stored[0]), len(stored[0][0])
        moved = tuple(
            tuple(tuple(stored[a][p][n] for a in range(actions)) for p in range(previous))
            for n in range(nexts)
        )
    else:
        raise GnnError(f"{model.name}: declares the unknown B order {order!r}")
    return replace(model, tensors={**model.tensors, "B": moved}, declared_b_order=None)


def action_outer(model: GnnModel) -> GnnModel:
    """Re-read a three-axis ``B`` literal as ``[action][next][previous]``.

    GNN's canonical order is ``B[next, previous, action]``; :func:`load` keeps the literal
    as nested and records any order ``ModelParameters`` declares. Some files instead write
    one transition matrix per action, which puts the action axis first. This returns the
    model whose ``B`` is that reading moved into the canonical order. Nothing chooses
    between the two readings here: the stochastic theory decides which of them is a model.
    The moved ``B`` is nested ``[next][previous][action]``, so the result declares no other
    order (``declared_b_order`` is ``None``).
    """
    stored = model.tensors.get("B")
    if stored is None or not isinstance(stored[0][0], tuple):
        raise GnnError(f"{model.name} has no three-axis B tensor")
    moved = _action_outer_tensor(stored)
    return GnnModel(
        name=model.name,
        section=model.section,
        path=model.path,
        sha256=model.sha256,
        connections=model.connections,
        tensors={**model.tensors, "B": moved},
        ontology=model.ontology,
        tying=model.tying,
        dropped_tensors=model.dropped_tensors,
    )


def connection_schema(model: GnnModel) -> Presentation:
    """The connection graph of a GNN model as a functorial schema.

    Each variable is an object. A directed connection ``x>y`` is an arrow from ``x`` to
    ``y``. An undirected connection ``x-y`` is a relation between the two variables,
    presented as a span: a new object ``x-y`` with one arrow to each end. A connection
    listed twice counts once. No path
    equations are imposed, so the schema presents the free category on this graph.
    """
    objects: dict[str, None] = dict.fromkeys(model.variables)
    arrows: list[Arrow] = []
    for source, kind, target in dict.fromkeys(model.connections):
        if kind == ">":
            arrows.append(Arrow(f"{source}>{target}", source, target))
        elif kind == "-":
            apex = f"{source}-{target}"
            objects.setdefault(apex)
            arrows.append(Arrow(f"{apex}.left", apex, source))
            arrows.append(Arrow(f"{apex}.right", apex, target))
        else:
            raise GnnError(f"unsupported connection {source}{kind}{target}")
    return Presentation(model.name, tuple(objects), tuple(arrows))
