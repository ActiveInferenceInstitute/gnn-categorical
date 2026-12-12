"""Indexed transition families (``B_regime``, ``B_t``) as coherent theories.

Two authored discrete GNN examples carry 4-D transition tensors whose
leading axis indexes either an exogenous regime (``B_regime`` with
``b_regime_schedule``) or a time-varying phase (``B_t`` with hold-last semantics over
``num_timesteps``):

* ``models/indexed/lamp_modes.md`` (``B_regime[3, 2, 2, 2]``)
* ``models/indexed/sensor_warmup.md`` (``B_t[2, 2, 2, 2]``)

In ``gnn_io.load`` those tensors are reported in ``dropped_tensors`` because the
single-factor layout expects a plain ``B``. This module binds them in full with zero
dropped tensors:

1. **Indexed coherent theory.** Uses :class:`~categorical_gnn.generative.GenerativeTheories`
   directly with an index sort ``K`` (regimes or phases) and a 4-axis transition parameter
   ``B_regime`` or ``B_t`` on axes ``(K, S, S, U)`` with ``law_axis=1`` (column-stochastic
   over next state for every ``(index, prev_state, action)``).
2. **Exogenous currying equivalence.** Flattening ``(index, action)`` into a joint control
   sort ``K × U`` embeds any indexed-transition model into the ordinary single-factor
   stochastic theory (:func:`as_single_factor`), matching
   ``CategoricalGnn.IndexedTransitions.model_indexed_iff_curry`` in Lean.
3. **Finite-horizon non-stationary rollout.** Given a schedule ``[(k_0, u_0), ...]``,
   :func:`horizon_prediction_interpretation` defines the multi-step outcome prediction
   ``D ; B(k_0, u_0) ; ... ; B(k_{T-1}, u_{T-1}) ; A`` as a polynomial translation into
   the indexed stochastic theory, preserving the outcome law sequents over commutative
   semirings (Lean-checked in ``CategoricalGnn.IndexedTransitions.rollout_predict_isLaw``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from .arithmetic import Arithmetic, decimal_rationals
from .generative import (
    ACTION,
    OUTCOME,
    STATE,
    GenerativeTheories,
    Parameter,
    Shape,
    Tensor,
    dimensions,
    fold_add,
)
from .gnn_io import (
    CONTINUOUS_TENSOR_NAMES,
    TENSOR_KEY,
    VECTOR_NAMES,
    GnnError,
    GnnModel,
    _check_decimal_precision,
    _declared_dimensions,
    _frozen,
    _read_source,
    _squeeze,
    default_models_dir,
    tying_text,
)
from .logic import App, Term, Var
from .morphisms import Interpretation
from .structures import Element, Structure

INDEX = "K"
INDEXED_TRANSITION_NAMES = ("B_regime", "B_t")


class IndexedError(ValueError):
    """A GNN file or indexed-transition specification is invalid."""


@dataclass(frozen=True)
class IndexedGnnModel:
    """A parsed GNN file with an indexed 4-D transition family (``B_regime`` or ``B_t``)."""

    name: str
    section: str
    path: Path
    sha256: str
    kind: str
    """``"regime_switched"`` for ``B_regime`` or ``"time_varying"`` for ``B_t``."""
    transition_name: str
    n_indices: int
    n_states: int
    n_obs: int
    n_actions: int
    horizon: int
    schedule: tuple[int, ...]
    """Active index ``k(t)`` for each timestep ``t in range(horizon)``."""
    tensors: dict[str, Any]
    connections: tuple[tuple[str, str, str], ...]
    ontology: dict[str, str]
    declared: dict[str, tuple[int, ...]]
    dropped_tensors: tuple[str, ...] = ()
    tying: str | None = None

    @property
    def shape(self) -> Shape:
        """The indexed :class:`~categorical_gnn.generative.Shape` for this model."""
        sizes: dict[str, int] = {
            OUTCOME: self.n_obs,
            STATE: self.n_states,
            INDEX: self.n_indices,
            ACTION: self.n_actions,
        }
        params: list[Parameter] = [
            Parameter("A", (OUTCOME, STATE), 0),
            Parameter(self.transition_name, (INDEX, STATE, STATE, ACTION), 1),
        ]
        if "C" in self.tensors:
            params.append(Parameter("C", (OUTCOME,), None))
        if "D" in self.tensors:
            params.append(Parameter("D", (STATE,), 0))
        if "E" in self.tensors:
            params.append(Parameter("E", (ACTION,), 0))
        return Shape(sizes, tuple(params))


@dataclass(frozen=True)
class SliceDefect:
    """One column of an indexed transition tensor (or A/D) failing a stochastic sequent."""

    tensor: str
    index: int | None
    action: int | None
    prev_state: int | None
    entries: tuple[Element, ...]
    total: Element
    nonneg_ok: bool
    unit_ok: bool


def indexed_models_dir() -> Path:
    """Directory holding the authored indexed-transition GNN examples."""
    return default_models_dir() / "indexed"


def _parse_schedule(
    transition_name: str,
    n_indices: int,
    parameters: Mapping[str, Any],
) -> tuple[int, tuple[int, ...]]:
    """Parse horizon and per-step index schedule from ``ModelParameters``."""
    raw_horizon = parameters.get("num_timesteps")
    if transition_name == "B_regime":
        raw_sched = parameters.get("b_regime_schedule")
        if raw_sched is None:
            raise IndexedError("B_regime model is missing b_regime_schedule in ModelParameters")
        if isinstance(raw_sched, str):
            parts = [p.strip() for p in raw_sched.split(",") if p.strip()]
            try:
                schedule = tuple(int(p) for p in parts)
            except ValueError as error:
                raise IndexedError(f"invalid b_regime_schedule {raw_sched!r}") from error
        elif isinstance(raw_sched, (list, tuple)):
            try:
                schedule = tuple(int(p) for p in raw_sched)
            except (TypeError, ValueError) as error:
                raise IndexedError(f"invalid b_regime_schedule {raw_sched!r}") from error
        else:
            raise IndexedError(f"invalid b_regime_schedule {raw_sched!r}")
        if not schedule:
            raise IndexedError("b_regime_schedule must be non-empty")
        bad = [k for k in schedule if not 0 <= k < n_indices]
        if bad:
            raise IndexedError(
                f"b_regime_schedule contains out-of-range regime indices {bad} "
                f"(expected 0..{n_indices - 1})"
            )
        horizon = int(raw_horizon) if raw_horizon is not None else len(schedule)
        if horizon != len(schedule):
            raise IndexedError(
                f"num_timesteps={horizon} disagrees with len(b_regime_schedule)={len(schedule)}"
            )
        return horizon, schedule

    # Time-varying B_t: documented hold-last schedule over num_timesteps.
    horizon = int(raw_horizon) if raw_horizon is not None else n_indices
    if horizon < 1:
        raise IndexedError(f"num_timesteps must be positive, got {horizon}")
    schedule = tuple(min(t, n_indices - 1) for t in range(horizon))
    return horizon, schedule


def load_indexed(path: str | Path) -> IndexedGnnModel:
    """Parse a GNN file carrying an indexed 4-D transition tensor (``B_regime`` or ``B_t``).

    A bare name such as ``"lamp_modes"`` resolves under ``models/indexed/``.
    """
    source = Path(path)
    if not source.suffix and not source.exists():
        indexed_dir = indexed_models_dir()
        if not indexed_dir.is_dir():
            raise IndexedError(f"no indexed models directory at {indexed_dir}")
        source = indexed_dir / f"{source.name}.md"
    try:
        data, document, parsed = _read_source(source)
    except GnnError as error:
        raise IndexedError(str(error)) from error

    authored = parsed.initial_parameterization or {}
    found_b = [name for name in INDEXED_TRANSITION_NAMES if name in authored]
    if len(found_b) != 1:
        raise IndexedError(
            f"{source.name}: expected exactly one of {INDEXED_TRANSITION_NAMES}, found {found_b}"
        )
    transition_name = found_b[0]
    kind = "regime_switched" if transition_name == "B_regime" else "time_varying"

    if "A" not in authored:
        raise IndexedError(f"{source.name}: missing likelihood tensor A")

    keep = ("A", transition_name, "C", "D", "E")
    tensors: dict[str, Any] = {}
    for name in keep:
        if name in authored:
            frozen = _frozen(source, name, authored[name])
            tensors[name] = _squeeze(frozen) if name in VECTOR_NAMES else frozen

    try:
        _check_decimal_precision(document, tensors.keys())
        declared, _ranks = _declared_dimensions(document)
        tying = tying_text(document)
    except GnnError as error:
        raise IndexedError(f"{source.name}: {error}") from error

    a_dims = dimensions(tensors["A"])
    b_dims = dimensions(tensors[transition_name])
    if len(a_dims) != 2:
        raise IndexedError(f"{source.name}: A must be 2-D, got {a_dims}")
    if len(b_dims) != 4:
        raise IndexedError(
            f"{source.name}: {transition_name} must be 4-D (index, next, prev, action), "
            f"got {b_dims}"
        )
    n_obs, n_states = a_dims
    n_indices, b_next, b_prev, n_actions = b_dims
    if b_next != n_states or b_prev != n_states:
        raise IndexedError(
            f"{source.name}: {transition_name} state axes {(b_next, b_prev)} "
            f"do not match A state count {n_states}"
        )
    if transition_name in declared and declared[transition_name] != b_dims:
        raise IndexedError(
            f"{source.name}: declared {transition_name}{list(declared[transition_name])} "
            f"disagrees with literal shape {b_dims}"
        )

    horizon, schedule = _parse_schedule(transition_name, n_indices, parsed.model_parameters or {})
    dropped = tuple(
        sorted(
            name
            for name in authored
            if name not in tensors and (TENSOR_KEY.match(name) or name in CONTINUOUS_TENSOR_NAMES)
        )
    )
    return IndexedGnnModel(
        name=parsed.model_name or source.stem,
        section=parsed.gnn_section or "",
        path=source,
        sha256=sha256(data).hexdigest(),
        kind=kind,
        transition_name=transition_name,
        n_indices=n_indices,
        n_states=n_states,
        n_obs=n_obs,
        n_actions=n_actions,
        horizon=horizon,
        schedule=schedule,
        tensors=tensors,
        connections=tuple(
            dict.fromkeys((str(a), str(k), str(b)) for a, k, b in parsed.connections or ())
        ),
        ontology=dict(parsed.ontology_mapping or {}),
        declared={name: declared[name] for name in tensors if name in declared},
        dropped_tensors=dropped,
        tying=tying,
    )


def as_single_factor(model: IndexedGnnModel) -> GnnModel:
    """Curry exogenous ``(index, action)`` into one control axis ``K × U`` of a plain ``GnnModel``.

    Maps ``B_curried[next][prev][k * n_actions + u] = B_indexed[k][next][prev][u]``.
    An indexed transition model is stochastic in :func:`indexed_theories` iff its curried
    single-factor model is stochastic in :class:`~categorical_gnn.generative.GenerativeTheories`.
    """
    b_idx = model.tensors[model.transition_name]
    b_flat = tuple(
        tuple(
            tuple(
                b_idx[k][nxt][prev][u]
                for k in range(model.n_indices)
                for u in range(model.n_actions)
            )
            for prev in range(model.n_states)
        )
        for nxt in range(model.n_states)
    )
    flat_tensors = {k: v for k, v in model.tensors.items() if k != model.transition_name}
    flat_tensors["B"] = b_flat
    if "E" in flat_tensors:
        # Plain single-factor E must match the curried control axis length; omit E when currying
        # an indexed transition family unless E is already sized to n_indices * n_actions.
        flat_tensors.pop("E")
    return GnnModel(
        name=f"{model.name} (curried {model.transition_name})",
        section=model.section,
        path=model.path,
        sha256=model.sha256,
        connections=model.connections,
        tensors=flat_tensors,
        ontology=model.ontology,
        tying=model.tying,
        dropped_tensors=model.dropped_tensors,
    )


def indexed_theories(model: IndexedGnnModel, arithmetic: Arithmetic) -> GenerativeTheories:
    """Build the indexed architecture, stochastic and fixed theories for ``model``."""
    return GenerativeTheories(model.shape, arithmetic)


def indexed_structure(model: IndexedGnnModel, arithmetic: Arithmetic) -> Structure:
    """The structure defined by ``model`` over ``arithmetic`` in its indexed signature."""
    return indexed_theories(model, arithmetic).model(model.tensors)


def _arith_sum(arithmetic: Arithmetic, values: Sequence[Element]) -> Element:
    acc = values[0]
    for value in values[1:]:
        acc = arithmetic.add(acc, value)
    return acc


def slice_defects(model: IndexedGnnModel, arithmetic: Arithmetic) -> tuple[SliceDefect, ...]:
    """Check every probability column of ``A``, ``D``, ``B_regime``/``B_t`` and return defects."""
    defects: list[SliceDefect] = []

    a_lit = [[arithmetic.literal(x) for x in row] for row in model.tensors["A"]]
    for s in range(model.n_states):
        col = tuple(a_lit[o][s] for o in range(model.n_obs))
        total = _arith_sum(arithmetic, col)
        nn = all(arithmetic.nonneg(x) for x in col)
        un = arithmetic.unit(total)
        if not (nn and un):
            defects.append(SliceDefect("A", None, None, s, col, total, nn, un))

    if "D" in model.tensors:
        d_col = tuple(arithmetic.literal(x) for x in model.tensors["D"])
        total = _arith_sum(arithmetic, d_col)
        nn = all(arithmetic.nonneg(x) for x in d_col)
        un = arithmetic.unit(total)
        if not (nn and un):
            defects.append(SliceDefect("D", None, None, None, d_col, total, nn, un))

    b_raw = model.tensors[model.transition_name]
    for k in range(model.n_indices):
        for u in range(model.n_actions):
            for prev in range(model.n_states):
                col = tuple(
                    arithmetic.literal(b_raw[k][nxt][prev][u]) for nxt in range(model.n_states)
                )
                total = _arith_sum(arithmetic, col)
                nn = all(arithmetic.nonneg(x) for x in col)
                un = arithmetic.unit(total)
                if not (nn and un):
                    defects.append(
                        SliceDefect(model.transition_name, k, u, prev, col, total, nn, un)
                    )
    return tuple(defects)


def rollout(
    model: IndexedGnnModel,
    actions: Sequence[int],
    arithmetic: Arithmetic,
    *,
    schedule: Sequence[int] | None = None,
) -> tuple[tuple[Element, ...], ...]:
    """Push ``D`` through ``B[k_t, :, :, u_t]`` for each step, returning ``[D_0, ..., D_T]``."""
    if "D" not in model.tensors:
        raise IndexedError(f"{model.name}: rollout requires a prior D")
    active = tuple(model.schedule[: len(actions)]) if schedule is None else tuple(schedule)
    if len(active) != len(actions):
        raise IndexedError(f"action count {len(actions)} exceeds schedule length {len(active)}")
    for k in active:
        if not 0 <= k < model.n_indices:
            raise IndexedError(f"schedule index {k} out of range 0..{model.n_indices - 1}")
    for u in actions:
        if not 0 <= u < model.n_actions:
            raise IndexedError(f"action {u} out of range 0..{model.n_actions - 1}")

    b_raw = model.tensors[model.transition_name]
    state: tuple[Element, ...] = tuple(arithmetic.literal(x) for x in model.tensors["D"])
    states: list[tuple[Element, ...]] = [state]
    for k, u in zip(active, actions, strict=True):
        nxt_state = tuple(
            _arith_sum(
                arithmetic,
                [
                    arithmetic.mul(arithmetic.literal(b_raw[k][nxt][prev][u]), state[prev])
                    for prev in range(model.n_states)
                ],
            )
            for nxt in range(model.n_states)
        )
        state = nxt_state
        states.append(state)
    return tuple(states)


def rollout_predictions(
    model: IndexedGnnModel,
    actions: Sequence[int],
    arithmetic: Arithmetic,
    *,
    schedule: Sequence[int] | None = None,
) -> tuple[tuple[Element, ...], ...]:
    """Predicted outcome distributions ``A · D_t`` for ``t = 0, ..., len(actions)``."""
    a_lit = [[arithmetic.literal(x) for x in row] for row in model.tensors["A"]]
    states = rollout(model, actions, arithmetic, schedule=schedule)
    return tuple(
        tuple(
            _arith_sum(
                arithmetic,
                [arithmetic.mul(a_lit[o][s], st[s]) for s in range(model.n_states)],
            )
            for o in range(model.n_obs)
        )
        for st in states
    )


def horizon_prediction_interpretation(
    theories: GenerativeTheories,
    transition_name: str,
    steps: Sequence[tuple[int, int]],
) -> Interpretation:
    """Polynomial translation from ``outcome_laws`` into the indexed stochastic theory.

    For ``steps = [(k_0, u_0), ..., (k_{T-1}, u_{T-1})]``, defines
    ``p(o) = Σ_s A(o, s) · D_T(s)`` where ``D_0(s) = D(s)`` and
    ``D_{t+1}(s') = Σ_s B(k_t, s', s, u_t) · D_t(s)``.
    """
    n_states = theories.shape.sizes[STATE]
    n_indices = theories.shape.sizes[INDEX]
    n_actions = theories.shape.sizes[ACTION]
    for k, u in steps:
        if not 0 <= k < n_indices or not 0 <= u < n_actions:
            raise IndexedError(f"step {(k, u)} out of bounds for K={n_indices}, U={n_actions}")

    # Build symbolic state distribution terms D_t(s_i) for i = 0..n_states-1.
    state_terms: list[Term] = [App("D", (theories.index(STATE, s),)) for s in range(n_states)]
    for k, u in steps:
        k_term = theories.index(INDEX, k)
        u_term = theories.index(ACTION, u)
        state_terms = [
            fold_add(
                [
                    App(
                        "mul",
                        (
                            App(
                                transition_name,
                                (
                                    k_term,
                                    theories.index(STATE, nxt),
                                    theories.index(STATE, prev),
                                    u_term,
                                ),
                            ),
                            state_terms[prev],
                        ),
                    )
                    for prev in range(n_states)
                ]
            )
            for nxt in range(n_states)
        ]

    o = Var("o", OUTCOME)
    outcome_sum = fold_add(
        [
            App("mul", (App("A", (o, theories.index(STATE, s))), state_terms[s]))
            for s in range(n_states)
        ]
    )
    return Interpretation(
        theories.outcome_laws,
        theories.stochastic,
        operations={"p": ((o,), outcome_sum)},
    )


def indexed_records(directory: Path | None = None) -> list[dict[str, Any]]:
    """Summarize all authored indexed-transition GNN models under ``models/indexed/``."""
    root = indexed_models_dir() if directory is None else directory
    paths = sorted(p for p in root.glob("*.md") if p.name not in {"README.md", "AGENTS.md"})
    rat = decimal_rationals()
    records: list[dict[str, Any]] = []
    for path in paths:
        model = load_indexed(path)
        theories = indexed_theories(model, rat)
        struct = theories.model(model.tensors)
        flat = as_single_factor(model)
        from .generative import shape_of

        flat_theories = GenerativeTheories(shape_of(flat.tensors), rat)
        flat_struct = flat_theories.model(flat.tensors)
        defects = slice_defects(model, rat)
        is_stoch = struct.is_model(theories.stochastic)
        flat_stoch = flat_struct.is_model(flat_theories.stochastic)
        records.append(
            {
                "file": path.name,
                "sha256": model.sha256,
                "kind": model.kind,
                "transition": model.transition_name,
                "shape": {
                    "indices": model.n_indices,
                    "states": model.n_states,
                    "outcomes": model.n_obs,
                    "actions": model.n_actions,
                },
                "horizon": model.horizon,
                "schedule": list(model.schedule),
                "dropped_tensors": list(model.dropped_tensors),
                "stochastic_q": is_stoch,
                "curried_agrees": is_stoch == flat_stoch,
                "defect_count": len(defects),
                "defects": [
                    {
                        "tensor": d.tensor,
                        "index": d.index,
                        "action": d.action,
                        "prev_state": d.prev_state,
                        "total": str(d.total),
                        "nonneg_ok": d.nonneg_ok,
                        "unit_ok": d.unit_ok,
                    }
                    for d in defects
                ],
            }
        )
    return records


def make_indexed_model(
    *,
    name: str,
    kind: str,
    a: Tensor,
    b_indexed: Tensor,
    d: Tensor,
    schedule: Sequence[int],
) -> IndexedGnnModel:
    """Construct an in-memory :class:`IndexedGnnModel` for algebraic tests and checks."""
    transition_name = "B_regime" if kind == "regime_switched" else "B_t"
    a_dims = dimensions(a)
    b_dims = dimensions(b_indexed)
    n_obs, n_states = a_dims
    n_indices, _b_next, _b_prev, n_actions = b_dims
    return IndexedGnnModel(
        name=name,
        section="ActInfPOMDP",
        path=Path(f"{name}.md"),
        sha256="",
        kind=kind,
        transition_name=transition_name,
        n_indices=n_indices,
        n_states=n_states,
        n_obs=n_obs,
        n_actions=n_actions,
        horizon=len(schedule),
        schedule=tuple(schedule),
        tensors={"A": a, transition_name: b_indexed, "D": d},
        connections=(),
        ontology={},
        declared={},
    )


__all__ = [
    "INDEX",
    "INDEXED_TRANSITION_NAMES",
    "IndexedError",
    "IndexedGnnModel",
    "SliceDefect",
    "as_single_factor",
    "horizon_prediction_interpretation",
    "indexed_models_dir",
    "indexed_records",
    "indexed_structure",
    "indexed_theories",
    "load_indexed",
    "make_indexed_model",
    "rollout",
    "rollout_predictions",
    "slice_defects",
]
