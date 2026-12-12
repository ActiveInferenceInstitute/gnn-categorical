"""Compare this package's reading of a GNN file with GNN's own canonical reading.

GNN reads a file in two stages. The extractor (``gnn.extract.pomdp_extractor``) keeps the
authored numbers. The renderer's canonical builder (``gnn.render.pomdp_contract``) then
puts ``B`` in the order ``B[next][previous][action]`` and divides every probability
column by its total, after checking that the total is within
``DECLARED_PROBABILITY_MASS_ATOL`` of one. This module reports what that second stage
does to a file, and what the stochastic theory of :mod:`categorical_gnn.generative` says
about the tensors before and after.

The stochastic theory is exact. Over the decimal rationals a column either sums to one
or it does not. A pipeline that renormalizes on load accepts every column whose total is
within the tolerance, so it cannot tell a column that sums to one from the same column
scaled by a factor inside the tolerance. :func:`collision` computes such a pair from two
loaded files.

Findings in this module are instance-checked: they hold for the files and tensors passed
in. Nothing here is a theorem about GNN.

This is the one module besides :mod:`categorical_gnn.gnn_io` that imports ``gnn``, and it
does so inside functions, so importing it needs nothing beyond the standard library.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .arithmetic import decimal_rationals
from .generative import (
    ACTION,
    OUTCOME,
    STATE,
    GenerativeTheories,
    Parameter,
    Shape,
    ShapeError,
    Tensor,
    dimensions,
)
from .gnn_io import GnnError, GnnModel, action_outer, extract_document, transition_order

if TYPE_CHECKING:
    from gnn.extract.pomdp_extractor import POMDPStateSpace

PROBABILITY_TENSORS = ("A", "B", "D", "E")
"""The tensors GNN normalizes and the stochastic theory constrains."""


# ------------------------------------------------------------------------ validation


@dataclass(frozen=True)
class GnnValidation:
    """The outcome of GNN's own validation chain on one document.

    ``parse_errors`` are the findings of ``gnn validate``: required sections,
    variable declarations, connections against declarations, and parameter shapes
    against declared dimensions, each as ``"CODE: message"``. The semantic fields are
    the semantic validator's receipt. The type fields are the strict type checker's.
    """

    parse_errors: tuple[str, ...]
    semantic_valid: bool
    semantic_errors: tuple[str, ...]
    semantic_warnings: tuple[str, ...]
    type_valid: bool
    type_errors: tuple[str, ...]
    type_warnings: tuple[str, ...]

    @property
    def valid(self) -> bool:
        """Whether ``gnn validate --strict`` and the strict type check both pass."""
        return (
            not self.parse_errors
            and self.semantic_valid
            and not self.semantic_errors
            and self.type_valid
            and not self.type_errors
        )


def validate_gnn(content: str, name: str = "<content>") -> GnnValidation:
    """Run the checks behind ``gnn validate --strict`` and the strict type checker.

    ``gnn validate`` calls ``gnn.cli.commands.run_validation_checks``, which chains the
    section, state-space, connection and matrix-dimension checks with semantic
    validation; ``--strict`` turns any finding into a failure. The type check is
    ``GNNTypeChecker(strict_mode=True).validate_content``.
    """
    from gnn.cli.commands import run_validation_checks
    from gnn.type_checker import GNNTypeChecker

    outcome = run_validation_checks(content, name)
    typed = GNNTypeChecker(strict_mode=True).validate_content(content, source_name=name)
    return GnnValidation(
        parse_errors=tuple(f"{e.code}: {e.message}" for e in outcome.errors),
        semantic_valid=bool(outcome.semantic.get("valid")),
        semantic_errors=tuple(str(m) for m in outcome.semantic.get("errors", ())),
        semantic_warnings=tuple(str(m) for m in outcome.semantic.get("warnings", ())),
        type_valid=bool(typed.get("valid")),
        type_errors=tuple(str(m) for m in typed.get("errors", ())),
        type_warnings=tuple(str(m) for m in typed.get("warnings", ())),
    )


def validate_gnn_file(path: str | Path) -> GnnValidation:
    """:func:`validate_gnn` on the text of a file."""
    source = Path(path)
    return validate_gnn(source.read_text(encoding="utf-8"), str(source))


# ------------------------------------------------------------------- the stochastic law


def _single_shape(name: str, tensor: Tensor) -> Shape:
    """The shape of a model that carries one tensor, for a per-tensor verdict."""
    dims = dimensions(tensor)
    layouts: dict[str, tuple[tuple[str, ...], int | None]] = {
        "A": ((OUTCOME, STATE), 0),
        "B": ((STATE, STATE, ACTION) if len(dims) == 3 else (STATE, STATE), 0),
        "C": ((OUTCOME,), None),
        "D": ((STATE,), 0),
        "E": ((ACTION,), 0),
    }
    if name not in layouts:
        raise ShapeError(f"{name} is not a GNN tensor")
    axes, law = layouts[name]
    if len(dims) != len(axes):
        raise ShapeError(f"{name} has {len(dims)} axes, expected {len(axes)}")
    sizes: dict[str, int] = {}
    for sort, size in zip(axes, dims, strict=True):
        if sizes.setdefault(sort, size) != size:
            raise ShapeError(f"{name} is not square in its state axes")
    return Shape(sizes, (Parameter(name, axes, law),))


def law_verdict(name: str, tensor: Tensor) -> tuple[bool, bool]:
    """Whether a tensor satisfies the ``unit`` and ``nonneg`` sequents of its theory.

    The check is exact: the tensor is read over the decimal rationals, each float
    through its shortest decimal form, and the stochastic theory of the tensor alone is
    decided by enumeration. A tensor with no law axis (``C``) satisfies both. Raises
    :class:`~categorical_gnn.generative.ShapeError` for a tensor of the wrong rank or a
    ``B`` that is not square. The result is instance-checked.
    """
    shape = _single_shape(name, tensor)
    theories = GenerativeTheories(shape, decimal_rationals())
    failed = {s.name for s, _ in theories.model({name: tensor}).violations(theories.stochastic)}
    return f"unit:{name}" not in failed, f"nonneg:{name}" not in failed


# ------------------------------------------------------------------------ nested data


def _freeze(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return float(value)


def _leaves(value: Any) -> list[float]:
    if isinstance(value, (list, tuple)):
        return [leaf for item in value for leaf in _leaves(item)]
    return [float(value)]


def _max_difference(left: Any, right: Any) -> float:
    a, b = _leaves(left), _leaves(right)
    return max((abs(x - y) for x, y in zip(a, b, strict=True)), default=0.0)


def reorder_b(raw: Any, source_order: str) -> Any:
    """Move a stored ``B`` into ``(next, previous, action)`` order without changing values.

    ``source_order`` is the name in the ``source_order`` field of GNN's canonical
    builder provenance, which says how the stored literal is nested.
    """
    if source_order == "next_state_previous_state":
        return tuple(tuple((x,) for x in row) for row in raw)
    if source_order == "next_state_previous_state_action":
        return _freeze(raw)
    d0, d1, d2 = len(raw), len(raw[0]), len(raw[0][0])
    if source_order in (
        "action_previous_state_next_state",
        "single_action_previous_state_next_state",
    ):
        return tuple(
            tuple(tuple(float(raw[a][p][n]) for a in range(d0)) for p in range(d1))
            for n in range(d2)
        )
    if source_order == "action_next_state_previous_state":
        return tuple(
            tuple(tuple(float(raw[a][n][p]) for a in range(d0)) for p in range(d2))
            for n in range(d1)
        )
    raise ValueError(f"unknown B source order {source_order!r}")


# ------------------------------------------------------------------ canonical reports


@dataclass(frozen=True)
class TensorComparison:
    """What GNN's canonicalization does to one tensor, and what the theory says.

    ``max_change`` is the largest absolute change to an entry, measured against the
    authored tensor moved into the canonical axis order, so that a transposition is not
    counted as a numerical change. It is ``0.0`` when GNN leaves every entry alone, and
    ``None`` when GNN's helper raised, in which case ``error`` holds the exception type
    and message. ``authored_*`` and ``canonical_*`` are the exact verdicts of the unit
    and non-negativity sequents over the decimal rationals.
    """

    name: str
    max_change: float | None
    changed_entries: int | None
    error: str | None
    authored_unit: bool | None
    authored_nonneg: bool | None
    canonical_unit: bool | None
    canonical_nonneg: bool | None


@dataclass(frozen=True)
class CanonicalReport:
    """GNN's canonical reading of one model next to the authored tensors.

    ``builder_error`` is the exception ``build_canonical_pomdp_spec`` raised on the
    extracted model, as ``"Type: message"``, or ``None``. The tensor-level fields do not
    depend on it: each tensor is run through the same public helpers the builder calls
    (``normalise_matrix_columns``, ``normalise_vector``, ``canonicalise_b_matrix``) with
    the dimensions the extractor resolved and, for ``B``, the extractor's orientation
    provenance, which the builder passes as well. ``canonical_tensors`` holds the results that
    did not raise. When the builder succeeds its tensors equal these exactly.
    ``mass_tolerance`` is ``DECLARED_PROBABILITY_MASS_ATOL``: a probability column whose
    total is farther than that from one raises, and any other column is divided by its
    total. ``b_source_order`` is the nesting GNN assumed or read for ``B``.
    """

    model: str
    kind: str
    mass_tolerance: float
    stochasticity_tolerance: float
    builder_error: str | None
    provenance_source: str
    provenance: dict[str, dict[str, Any]]
    declared_b_order: str | None
    b_source_order: str | None
    b_orientation_transformed: bool | None
    extractor_b_transposed: bool
    extractor_matches_builder_b: bool | None
    canonical_tensors: dict[str, Any]
    tensors: dict[str, TensorComparison]
    renormalized: tuple[str, ...] = field(default=())

    def as_dict(self) -> dict[str, Any]:
        """A plain dictionary of the report, for JSON or the ledger."""
        return asdict(self)


def _error(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


def _canonical_tensor(
    name: str, raw: Any, space: POMDPStateSpace, helpers: Any, b_provenance: Any = None
) -> tuple[Any, Any, dict[str, Any] | None]:
    """The canonical tensor, the authored tensor in canonical order, and B provenance.

    ``b_provenance`` is the extractor's ``matrix_provenance["B"]``. The pinned builder
    passes it to ``canonicalise_b_matrix``, where an axis order the extractor read from
    the file, such as a ``B[next_state, previous_state, actions]`` comment in the
    ``StateSpaceBlock``, decides between orders the masses leave open.
    """
    if name == "A":
        return (
            _freeze(helpers.normalise_matrix_columns(raw, name="A")),
            _freeze(raw),
            None,
        )
    if name == "B":
        canonical, provenance = helpers.canonicalise_b_matrix(
            raw,
            num_states=space.num_states,
            num_actions=space.num_actions,
            model_parameters=dict(space.model_parameters or {}),
            b_provenance=b_provenance,
        )
        return (
            _freeze(canonical),
            reorder_b(raw, provenance["source_order"]),
            dict(provenance),
        )
    if name == "C":
        values = _leaves(raw)
        if not all(math.isfinite(v) for v in values):
            raise ValueError("C must contain finite preferences")
        return tuple(values), tuple(values), None
    return _freeze(helpers.normalise_vector(raw, name=name)), _freeze(raw), None


def factorized_transition_readings(path: str | Path) -> dict[str, dict[str, Any]]:
    """How GNN's own renderer reads each three-axis transition tensor of a factorized file.

    For each tensor ``B_<suffix>`` the call is the one GNN's factored POMDP processor
    makes: ``canonicalise_b_matrix`` with the factor's sizes, and with ``b_tensor_order``
    taken from ``b_tensor_order_<suffix>`` when the file declares it. A tensor named
    ``B_agent...`` with no declared order is read with the action axis first, as GNN
    does. ``reading`` is the stored literal moved into the order ``[next][previous]
    [action]`` that GNN names in ``source_order``, with no entry changed. ``error`` holds
    GNN's refusal when it has one. The result says what GNN reads. It does not say what
    this package reads, which :mod:`categorical_gnn.factorized` decides.
    """
    from gnn.render import pomdp_contract as helpers

    source = Path(path)
    document = source.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
    space = extract_document(document, source.name, insert_default_c=False)
    parameters = dict(space.model_parameters or {})
    readings: dict[str, dict[str, Any]] = {}
    for name, raw in (space.initial_parameterization or {}).items():
        stored = _freeze(raw)
        if not name.startswith("B") or len(dimensions(stored)) != 3:
            continue
        order = transition_order(parameters, name)
        chosen = {**parameters, "b_tensor_order": order}
        declared = bool(order)
        dims = dimensions(stored)
        # A cube has the same size on every axis; otherwise the two equal sizes are states.
        states = dims[1] if dims[1] == dims[2] else dims[0]
        actions = dims[0] if dims[1] == dims[2] else dims[2]
        if name.startswith("B_agent") and not declared and dims[1:] == (states, states):
            chosen["b_tensor_order"] = "action_next_state_previous_state"
        try:
            _canonical, provenance = helpers.canonicalise_b_matrix(
                raw, num_states=states, num_actions=actions, model_parameters=chosen
            )
        except Exception as error:
            readings[name] = {"declared": declared, "error": _error(error)}
            continue
        readings[name] = {
            "declared": declared,
            "source_order": str(provenance["source_order"]),
            "reading": reorder_b(stored, provenance["source_order"]),
        }
    return readings


def factorized_canonical_report(path: str | Path) -> dict[str, Any]:
    """Compare a factorized file as read by :mod:`categorical_gnn.factorized` against GNN's
    canonical builder and tensor-level normalization helpers.

    Records whether ``gnn.render.pomdp_contract.build_canonical_pomdp_spec`` accepts the
    factored layout at the pinned GNN revision, and compares each tensor (``A_*``,
    ``B_*``, ``D_*``, ``E_*``) with GNN's own public helpers.
    """
    from gnn.render import pomdp_contract as helpers

    from . import factorized

    source = Path(path)
    bound = factorized.load(source)
    document = source.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
    space = extract_document(document, source.name, insert_default_c=True)
    builder_error: str | None = None
    try:
        helpers.build_canonical_pomdp_spec(space.to_dict())
    except Exception as error:
        builder_error = _error(error)
    b_readings = factorized_transition_readings(source)
    tensors_out: dict[str, dict[str, Any]] = {}
    renormalized: list[str] = []
    for name, bound_tensor in bound.tensors.items():
        letter = name[0]
        if letter == "C":
            continue
        dims = dimensions(bound_tensor)
        if letter == "D" or letter == "E":
            canonical = _freeze(helpers.normalise_vector(bound_tensor, name=name))
            diff = _max_difference(canonical, bound_tensor)
            changed = sum(
                x != y for x, y in zip(_leaves(canonical), _leaves(bound_tensor), strict=True)
            )
            if changed:
                renormalized.append(name)
            tensors_out[name] = {
                "role": letter,
                "max_change": diff,
                "changed_entries": changed,
                "matches_bound": True,
                "canonical": canonical,
            }
        elif letter == "A":
            if len(dims) == 2:
                canonical = _freeze(helpers.normalise_matrix_columns(bound_tensor, name=name))
                diff = _max_difference(canonical, bound_tensor)
                changed = sum(
                    x != y for x, y in zip(_leaves(canonical), _leaves(bound_tensor), strict=True)
                )
                if changed:
                    renormalized.append(name)
                tensors_out[name] = {
                    "role": letter,
                    "max_change": diff,
                    "changed_entries": changed,
                    "matches_bound": True,
                    "canonical": canonical,
                }
            else:
                # Multi-factor A[o, s0, s1, ...]: GNN's normalise_matrix_columns is 2D only.
                tensors_out[name] = {
                    "role": letter,
                    "max_change": None,
                    "changed_entries": None,
                    "matches_bound": None,
                    "note": "GNN normalise_matrix_columns handles 2D matrices only",
                }
        elif letter == "B":
            if len(dims) == 3:
                entry = b_readings.get(name, {})
                reading = entry.get("reading")
                tensors_out[name] = {
                    "role": letter,
                    "declared": bool(entry.get("declared", False)),
                    "source_order": entry.get("source_order"),
                    "error": entry.get("error"),
                    "matches_bound": reading == bound_tensor if reading is not None else False,
                }
            else:
                canonical = _freeze(helpers.normalise_matrix_columns(bound_tensor, name=name))
                diff = _max_difference(canonical, bound_tensor)
                changed = sum(
                    x != y for x, y in zip(_leaves(canonical), _leaves(bound_tensor), strict=True)
                )
                if changed:
                    renormalized.append(name)
                tensors_out[name] = {
                    "role": letter,
                    "max_change": diff,
                    "changed_entries": changed,
                    "matches_bound": True,
                    "canonical": canonical,
                }
    return {
        "file": source.name,
        "model": bound.source.name,
        "builder_function": "gnn.render.pomdp_contract.build_canonical_pomdp_spec",
        "builder_accepts_factorized": builder_error is None,
        "builder_error": builder_error,
        "mass_tolerance": float(helpers.DECLARED_PROBABILITY_MASS_ATOL),
        "renormalized": sorted(renormalized),
        "tensors": tensors_out,
    }


def factorized_collision(left: str | Path, right: str | Path) -> dict[str, Any]:
    """Compare two factorized files under GNN normalization vs. exact lawfulness."""
    from . import factorized

    left_bound, right_bound = factorized.load(left), factorized.load(right)
    left_rep, right_rep = factorized_canonical_report(left), factorized_canonical_report(right)
    merged: list[str] = []
    canonical_gap: dict[str, float] = {}
    for name in sorted(set(left_rep["tensors"]) & set(right_rep["tensors"])):
        l_can = left_rep["tensors"][name].get("canonical")
        r_can = right_rep["tensors"][name].get("canonical")
        if l_can is None or r_can is None:
            continue
        gap = _max_difference(l_can, r_can)
        canonical_gap[name] = gap
        if left_bound.tensors[name] != right_bound.tensors[name] and l_can == r_can:
            merged.append(name)
    left_lawful = factorized.lawful(left_bound)
    right_lawful = factorized.lawful(right_bound)
    return {
        "left": Path(left).name,
        "right": Path(right).name,
        "left_lawful": left_lawful,
        "right_lawful": right_lawful,
        "merged": merged,
        "canonical_gap": canonical_gap,
        "indistinguishable": bool(merged) and (left_lawful != right_lawful),
    }


def canonical_report(model: GnnModel) -> CanonicalReport:
    """Compare the authored tensors of a model with GNN's canonical reading.

    The file at ``model.path`` is extracted again with GNN's defaults for the render
    pipeline (``insert_default_c=True``), its canonical spec is requested from
    ``build_canonical_pomdp_spec``, and each tensor is canonicalized on its own so that
    one failing tensor does not hide the rest. Raises :class:`GnnError` when the file
    no longer matches the digest of ``model``.
    """
    from gnn.extract.pomdp_extractor import canonicalize_pomdp
    from gnn.render import pomdp_contract as helpers
    from gnn.type_checker.checking import STOCHASTICITY_TOLERANCE

    data = model.path.read_bytes()
    if sha256(data).hexdigest() != model.sha256:
        raise GnnError(f"{model.path.name} changed since it was loaded")
    space = extract_document(data.decode("utf-8"), model.path.name, insert_default_c=True)
    spec = space.to_dict()
    extracted_provenance = dict(spec.get("matrix_provenance") or {})

    builder_error: str | None = None
    built: dict[str, Any] | None = None
    try:
        built = helpers.build_canonical_pomdp_spec(spec)
    except Exception as error:  # the type and message are the finding
        builder_error = _error(error)
    kind = helpers.detect_pomdp_space_model_kind(space).name

    comparisons: dict[str, TensorComparison] = {}
    canonical_tensors: dict[str, Any] = {}
    b_provenance: dict[str, Any] | None = None
    for name in ("A", "B", "C", "D", "E"):
        if name not in model.tensors:
            continue
        authored = model.tensors[name]
        try:
            canonical, reordered, extra = _canonical_tensor(
                name, authored, space, helpers, extracted_provenance.get("B")
            )
        except ValueError as error:
            comparisons[name] = TensorComparison(
                name, None, None, _error(error), *_verdicts(name, authored, None)
            )
            continue
        canonical_tensors[name] = canonical
        if extra is not None:
            b_provenance = extra
        changed = sum(x != y for x, y in zip(_leaves(canonical), _leaves(reordered), strict=True))
        comparisons[name] = TensorComparison(
            name,
            _max_difference(canonical, reordered),
            changed,
            None,
            *_verdicts(name, authored, canonical),
        )

    if built is not None:
        provenance_source, provenance = "builder", built["matrix_provenance"]
    else:
        provenance_source, provenance = "extractor", dict(space.matrix_provenance or {})

    extractor_b = canonicalize_pomdp(space).B_matrix
    transposed = (
        space.B_matrix is not None
        and extractor_b is not None
        and _freeze(extractor_b) != _freeze(space.B_matrix)
    )
    matches: bool | None = None
    if "B" in canonical_tensors and extractor_b is not None:
        matches = _max_difference(_with_action_axis(extractor_b), canonical_tensors["B"]) <= float(
            helpers.DECLARED_PROBABILITY_MASS_ATOL
        )
    return CanonicalReport(
        model=model.name,
        kind=kind,
        mass_tolerance=float(helpers.DECLARED_PROBABILITY_MASS_ATOL),
        stochasticity_tolerance=float(STOCHASTICITY_TOLERANCE),
        builder_error=builder_error,
        provenance_source=provenance_source,
        provenance=provenance,
        declared_b_order=transition_order(space.model_parameters or {}, "B") or None,
        b_source_order=None if b_provenance is None else b_provenance["source_order"],
        b_orientation_transformed=(
            None if b_provenance is None else bool(b_provenance["orientation_transformed"])
        ),
        extractor_b_transposed=bool(transposed),
        extractor_matches_builder_b=matches,
        canonical_tensors=canonical_tensors,
        tensors=comparisons,
        renormalized=tuple(
            name for name, c in comparisons.items() if c.changed_entries not in (None, 0)
        ),
    )


def _with_action_axis(tensor: Any) -> Any:
    """Add the trailing action axis a passive two-axis ``B`` lacks."""
    if tensor and not isinstance(tensor[0][0], (list, tuple)):
        return tuple(tuple((float(x),) for x in row) for row in tensor)
    return _freeze(tensor)


def _verdicts(
    name: str, authored: Tensor, canonical: Tensor | None
) -> tuple[bool | None, bool | None, bool | None, bool | None]:
    if name not in PROBABILITY_TENSORS:
        return None, None, None, None
    authored_unit, authored_nonneg = _safe_verdict(name, authored)
    if canonical is None:
        return authored_unit, authored_nonneg, None, None
    canonical_unit, canonical_nonneg = _safe_verdict(name, canonical)
    return authored_unit, authored_nonneg, canonical_unit, canonical_nonneg


def _safe_verdict(name: str, tensor: Tensor) -> tuple[bool | None, bool | None]:
    try:
        return law_verdict(name, tensor)
    except ShapeError:
        return None, None


# ------------------------------------------------------------------------ orientation


@dataclass(frozen=True)
class BReading:
    """One way of reading the axes of the stored ``B`` literal.

    ``applicable`` is false when the reading gives no tensor of the shape of ``B``: the
    action-outer reading of a passive two-axis ``B``, or any reading of a literal whose
    state axes are not square under it. ``unit_holds`` is then ``None``; otherwise it is
    the exact verdict of ``unit:B`` over the decimal rationals for the tensor the reading
    gives.
    """

    label: str
    description: str
    applicable: bool
    unit_holds: bool | None


@dataclass(frozen=True)
class OrientationReport:
    """GNN's orientation analysis of ``B`` next to this package's readings.

    ``gnn_orientation`` is ``gnn.validation.orientation.check_b_orientation``'s verdict
    for the file: ``canonical``, ``row_stochastic``, ``ambiguous`` or
    ``non_stochastic``. The extractor fields come from its ``matrix_provenance`` for
    ``B``. ``readings`` lists the declared order, the action-outer reading of
    :func:`~categorical_gnn.gnn_io.action_outer`, and the order GNN's canonical builder
    assumed, with the unit verdict of each.
    """

    model: str
    has_b: bool
    three_axis: bool
    gnn_orientation: str | None
    gnn_action_axis: str | None
    flipped_slices: tuple[int, ...]
    gnn_warnings: tuple[str, ...]
    gnn_notes: tuple[str, ...]
    declared_order: tuple[str, ...]
    declared_order_explicit: bool
    claimed_slice_convention: str | None
    detected_order: tuple[str, ...] | None
    contradiction: bool
    readings: tuple[BReading, ...]

    def reading(self, label: str) -> BReading:
        """The reading with this label, or ``KeyError``."""
        for item in self.readings:
            if item.label == label:
                return item
        raise KeyError(label)


def orientation_report(model: GnnModel) -> OrientationReport:
    """Report GNN's view of the orientation of ``B`` and the readings this package tries.

    The readings are the declared order ``B[next][previous][action]`` as
    :func:`~categorical_gnn.gnn_io.load` keeps it, the action-outer reading
    ``stored[action][next][previous]`` of :func:`~categorical_gnn.gnn_io.action_outer`,
    and ``gnn_assumed``: the authored literal moved into canonical order the way GNN's
    canonical builder nests it, before any normalization. Which of them satisfy
    ``unit:B`` is decided over the rationals. Nothing here picks a reading.
    """
    from gnn.validation.orientation import check_b_orientation

    report = check_b_orientation(model.path)
    canonical = canonical_report(model)
    stored = model.tensors.get("B")
    three = stored is not None and isinstance(stored[0][0], tuple)
    tensors = report.get("tensors") or []
    entry = tensors[0] if tensors else {}
    provenance = canonical.provenance.get("B", {})

    readings: list[BReading] = []
    if stored is not None:
        readings.append(
            _reading("declared", "B[next][previous][action] as the literal is nested", stored)
        )
        if three:
            readings.append(
                _reading(
                    "action_outer",
                    "the literal is one [next][previous] matrix per action, action outermost",
                    action_outer(model).tensors["B"],
                )
            )
        else:
            readings.append(BReading("action_outer", "no action axis in a two-axis B", False, None))
        if canonical.b_source_order is None:
            readings.append(
                BReading("gnn_assumed", "GNN's canonical builder did not read B", False, None)
            )
        else:
            assumed = reorder_b(stored, canonical.b_source_order)
            readings.append(
                _reading(
                    "gnn_assumed",
                    f"GNN's canonical builder reads the literal as {canonical.b_source_order}",
                    assumed if three else _squeeze_action(assumed),
                )
            )
    detected = provenance.get("detected_order")
    return OrientationReport(
        model=model.name,
        has_b=stored is not None,
        three_axis=bool(three),
        gnn_orientation=entry.get("orientation"),
        gnn_action_axis=entry.get("action_axis"),
        flipped_slices=tuple(entry.get("flipped_slices") or ()),
        gnn_warnings=tuple(str(w) for w in report.get("warnings", ())),
        gnn_notes=tuple(str(n) for n in report.get("notes", ())),
        declared_order=tuple(provenance.get("declared_order") or ()),
        declared_order_explicit=bool(provenance.get("declared_order_explicit", False)),
        claimed_slice_convention=provenance.get("claimed_slice_convention"),
        detected_order=None if detected is None else tuple(detected),
        contradiction=bool(provenance.get("contradiction", False)),
        readings=tuple(readings),
    )


def _squeeze_action(tensor: Any) -> Any:
    return tuple(tuple(cell[0] for cell in row) for row in tensor)


def _reading(label: str, description: str, tensor: Tensor) -> BReading:
    """A reading with its exact verdict; a tensor that is not square has none."""
    verdict = _safe_verdict("B", tensor)[0]
    return BReading(label, description, verdict is not None, verdict)


# ------------------------------------------------------------------------- collisions


@dataclass(frozen=True)
class CollisionReport:
    """Whether GNN's canonicalization merges two files that the theory separates.

    ``merged`` names the tensors whose authored values differ and whose canonical
    values are identical. ``separated`` names the tensors whose authored values differ
    in the exact unit verdict, one satisfying ``unit`` and the other not.
    ``indistinguishable`` is true when some tensor is both: the numerical pipeline
    returns the same tensor for two files of which exactly one is a model of the
    stochastic theory. Only tensors that both files carry are compared, and ``merged``
    and ``canonical_gap`` need both to canonicalize: a tensor whose mass GNN refuses is
    never merged. ``canonical_gap`` is the largest absolute difference between the two
    canonical tensors of each such name, ``inf`` when their sizes differ; it is ``0.0``
    exactly when they are equal.
    """

    left: str
    right: str
    merged: tuple[str, ...]
    separated: tuple[str, ...]
    left_unit: dict[str, bool | None]
    right_unit: dict[str, bool | None]
    canonical_gap: dict[str, float]

    @property
    def indistinguishable(self) -> bool:
        """Whether a tensor is merged by GNN and separated by the theory."""
        return bool(set(self.merged) & set(self.separated))


def collision(left: GnnModel, right: GnnModel) -> CollisionReport:
    """Compare two loaded files through GNN's canonicalization and through the theory.

    Both files are canonicalized by :func:`canonical_report`. A tensor is merged when
    its authored values differ and its canonical values are equal. It is separated when
    the exact unit verdicts of the two authored tensors differ.
    """
    a, b = canonical_report(left), canonical_report(right)
    merged: list[str] = []
    separated: list[str] = []
    gap: dict[str, float] = {}
    for name in PROBABILITY_TENSORS:
        if name not in left.tensors or name not in right.tensors:
            continue
        verdicts = (a.tensors[name].authored_unit, b.tensors[name].authored_unit)
        if None not in verdicts and verdicts[0] != verdicts[1]:
            separated.append(name)
        if name not in a.canonical_tensors or name not in b.canonical_tensors:
            continue
        one, two = a.canonical_tensors[name], b.canonical_tensors[name]
        gap[name] = (
            _max_difference(one, two) if len(_leaves(one)) == len(_leaves(two)) else math.inf
        )
        if left.tensors[name] != right.tensors[name] and one == two:
            merged.append(name)
    return CollisionReport(
        left=left.name,
        right=right.name,
        merged=tuple(merged),
        separated=tuple(separated),
        left_unit={n: c.authored_unit for n, c in a.tensors.items()},
        right_unit={n: c.authored_unit for n, c in b.tensors.items()},
        canonical_gap=gap,
    )


def scaled_column_pair(
    tensors: Mapping[str, Tensor], tensor: str, factor: float
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """The tensors and a copy whose first probability column is scaled by ``factor``.

    The scaled column is the first one along the law axis of ``tensor``: column zero of
    ``A``, ``D`` and ``E`` is scaled, and for ``B`` the column ``B[:, 0, 0]``. The
    original is returned unchanged. Used to build the pairs that :func:`collision`
    compares; ``factor`` must be finite and positive.
    """
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError("the scale factor must be finite and positive")
    if tensor not in PROBABILITY_TENSORS or tensor not in tensors:
        raise ValueError(f"{tensor} is not a probability tensor of the model")
    original = {name: value for name, value in tensors.items()}
    value = original[tensor]

    def walk(node: Any, index: tuple[int, ...]) -> Any:
        if isinstance(node, (list, tuple)):
            return tuple(walk(item, (*index, i)) for i, item in enumerate(node))
        fixed = index[1:]
        return float(node) * factor if all(i == 0 for i in fixed) else node

    scaled = walk(value, ())
    copy = dict(original)
    copy[tensor] = scaled
    return original, copy
