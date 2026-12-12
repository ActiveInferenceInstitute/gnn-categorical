"""Tests for indexed transition families (B_regime, B_t)."""

from __future__ import annotations

from fractions import Fraction

import pytest

from categorical_gnn.arithmetic import decimal_rationals, grid, modular
from categorical_gnn.generative import GenerativeTheories, exact, shape_of
from categorical_gnn.indexed import (
    IndexedError,
    _parse_schedule,
    as_single_factor,
    horizon_prediction_interpretation,
    indexed_records,
    indexed_structure,
    indexed_theories,
    load_indexed,
    make_indexed_model,
    rollout,
    rollout_predictions,
    slice_defects,
)

EXPECTED_DIGESTS = {
    "lamp_modes.md": ("186f3a655d451b137815b079d1001baf0d168f1237d00b921dcc118ce50b9842"),
    "sensor_warmup.md": ("0fec72142dd5c141a84d73f6c5c152a1e702651e72d979bf61f8b168ee179838"),
}


def test_authored_indexed_models_match_recorded_digests_and_bind_completely():
    records = indexed_records()
    assert len(records) == 2
    by_file = {r["file"]: r for r in records}
    assert set(by_file) == set(EXPECTED_DIGESTS)
    for fname, digest in EXPECTED_DIGESTS.items():
        rec = by_file[fname]
        assert rec["sha256"] == digest
        assert rec["dropped_tensors"] == []
        assert rec["curried_agrees"] is True

    reg = by_file["lamp_modes.md"]
    assert reg["kind"] == "regime_switched"
    assert reg["transition"] == "B_regime"
    assert reg["shape"] == {"indices": 3, "states": 2, "outcomes": 2, "actions": 2}
    assert reg["horizon"] == 5
    assert reg["schedule"] == [2, 0, 1, 2, 1]
    assert reg["stochastic_q"] is True
    assert reg["defect_count"] == 0

    tv = by_file["sensor_warmup.md"]
    assert tv["kind"] == "time_varying"
    assert tv["transition"] == "B_t"
    assert tv["shape"] == {"indices": 2, "states": 2, "outcomes": 3, "actions": 2}
    assert tv["horizon"] == 4
    assert tv["schedule"] == [0, 1, 1, 1]
    assert tv["stochastic_q"] is False
    assert tv["defect_count"] == 1


def test_bare_name_load_and_exact_defect_values():
    rat = decimal_rationals()
    assert slice_defects(load_indexed("lamp_modes"), rat) == ()
    (defect,) = slice_defects(load_indexed("sensor_warmup"), rat)
    assert defect.tensor == "B_t"
    assert (defect.index, defect.action, defect.prev_state) == (1, 1, 0)
    assert defect.total == Fraction(7, 8)
    assert defect.nonneg_ok and not defect.unit_ok


def _lawful_two_regime_model():
    """2 regimes, 2 states, 2 outcomes, 2 actions, exact rational stochastic."""
    a = ((0.8, 0.2), (0.2, 0.8))
    b = (
        # Regime 0
        (
            ((0.9, 0.3), (0.2, 0.7)),
            ((0.1, 0.7), (0.8, 0.3)),
        ),
        # Regime 1
        (
            ((0.5, 0.1), (0.6, 0.4)),
            ((0.5, 0.9), (0.4, 0.6)),
        ),
    )
    d = (0.6, 0.4)
    return make_indexed_model(
        name="lawful_regime",
        kind="regime_switched",
        a=a,
        b_indexed=b,
        d=d,
        schedule=(0, 1, 0),
    )


def test_lawful_indexed_model_currying_and_horizon_reduct_over_q():
    rat = decimal_rationals()
    model = _lawful_two_regime_model()
    assert slice_defects(model, rat) == ()

    theories = indexed_theories(model, rat)
    struct = indexed_structure(model, rat)
    assert struct.is_model(theories.stochastic)

    flat = as_single_factor(model)
    flat_theories = GenerativeTheories(shape_of(flat.tensors), rat)
    assert flat_theories.model(flat.tensors).is_model(flat_theories.stochastic)

    actions = (0, 1, 0)
    states = rollout(model, actions, rat)
    preds = rollout_predictions(model, actions, rat)
    assert len(states) == 4
    assert len(preds) == 4
    for st in states:
        assert sum(st) == Fraction(1)
        assert all(x >= 0 for x in st)
    for pr in preds:
        assert sum(pr) == Fraction(1)
        assert all(x >= 0 for x in pr)

    steps = list(zip(model.schedule, actions, strict=True))
    interp = horizon_prediction_interpretation(theories, model.transition_name, steps)
    reduct = interp.reduct(struct)
    assert reduct.is_model(interp.source)
    assert interp.unpreserved(struct) == []
    reduct_pred = tuple(reduct.apply("p", (f"o{o}",)) for o in range(model.n_obs))
    assert reduct_pred == preds[-1]


@pytest.mark.parametrize("modulus", [2, 3])
def test_horizon_reduct_preserves_laws_over_finite_rings(modulus):
    arith = exact(modular(modulus))
    a = ((1, 0), (0, 1))
    b = (
        (((1, 0), (0, 1)), ((0, 1), (1, 0))),
        (((0, 1), (1, 0)), ((1, 0), (0, 1))),
    )
    d = (1, 0)
    model = make_indexed_model(
        name=f"z{modulus}_tv", kind="time_varying", a=a, b_indexed=b, d=d, schedule=(0, 1)
    )
    theories = indexed_theories(model, arith)
    struct = theories.model(model.tensors)
    assert struct.is_model(theories.stochastic)
    interp = horizon_prediction_interpretation(theories, "B_t", [(0, 0), (1, 1)])
    reduct = interp.reduct(struct)
    assert reduct.is_model(interp.source)
    assert rollout_predictions(model, (0, 1), arith)[-1] == tuple(
        reduct.apply("p", (f"o{o}",)) for o in range(2)
    )


def test_grid2_horizon_rollout_counterexample_fails_laws():
    arith = exact(grid(2))
    zero, half, one = Fraction(0), Fraction(1, 2), Fraction(1)
    a = ((one, zero), (zero, one))
    b = (
        (
            ((half, half), (half, half)),
            ((half, half), (half, half)),
        ),
    )
    d = (half, half)
    model = make_indexed_model(
        name="grid2_ovf", kind="time_varying", a=a, b_indexed=b, d=d, schedule=(0,)
    )
    theories = indexed_theories(model, arith)
    struct = theories.model(model.tensors)
    assert struct.is_model(theories.stochastic)
    interp = horizon_prediction_interpretation(theories, "B_t", [(0, 0)])
    # In grid(2), half * half overflows, so the evaluation reduct fails both nonneg:p and unit:p.
    assert [s.name for s in interp.unpreserved(struct)] == ["nonneg:p", "unit:p"]


def test_indexed_error_paths_and_schedule_parsing(tmp_path):
    with pytest.raises(IndexedError, match="no GNN file"):
        load_indexed(tmp_path / "missing.md")

    # Plain B model has neither B_regime nor B_t
    with pytest.raises(IndexedError, match="expected exactly one"):
        load_indexed("models/markov_chain.md")

    # Schedule parsing variants
    assert _parse_schedule("B_regime", 2, {"b_regime_schedule": [0, 1]}) == (2, (0, 1))
    with pytest.raises(IndexedError, match="invalid b_regime_schedule"):
        _parse_schedule("B_regime", 2, {"b_regime_schedule": "a,b"})
    with pytest.raises(IndexedError, match="invalid b_regime_schedule"):
        _parse_schedule("B_regime", 2, {"b_regime_schedule": ["x"]})
    with pytest.raises(IndexedError, match="invalid b_regime_schedule"):
        _parse_schedule("B_regime", 2, {"b_regime_schedule": 42})
    with pytest.raises(IndexedError, match="must be non-empty"):
        _parse_schedule("B_regime", 2, {"b_regime_schedule": ""})
    with pytest.raises(IndexedError, match="must be positive"):
        _parse_schedule("B_t", 2, {"num_timesteps": 0})

    # Construct a B_regime file missing b_regime_schedule
    reg_text = load_indexed("lamp_modes").path.read_text(encoding="utf-8")
    bad_reg = tmp_path / "bad_reg.md"
    bad_reg.write_text(reg_text.replace("b_regime_schedule: 2,0,1,2,1", ""), encoding="utf-8")
    with pytest.raises(IndexedError, match="missing b_regime_schedule"):
        load_indexed(bad_reg)

    # Out-of-range regime index in schedule
    bad_idx = tmp_path / "bad_idx.md"
    bad_idx.write_text(
        reg_text.replace("b_regime_schedule: 2,0,1,2,1", "b_regime_schedule: 2,0,1,2,9"),
        encoding="utf-8",
    )
    with pytest.raises(IndexedError, match="out-of-range regime indices"):
        load_indexed(bad_idx)

    # Horizon mismatch
    bad_hor = tmp_path / "bad_hor.md"
    bad_hor.write_text(reg_text.replace("num_timesteps: 5", "num_timesteps: 4"), encoding="utf-8")
    with pytest.raises(IndexedError, match="disagrees with len"):
        load_indexed(bad_hor)

    # Declared B_regime dimension mismatch
    bad_decl = tmp_path / "bad_decl.md"
    bad_decl.write_text(
        reg_text.replace("B_regime[3,2,2,2,type=float]", "B_regime[4,2,2,2,type=float]"),
        encoding="utf-8",
    )
    with pytest.raises(IndexedError, match="disagrees with literal shape"):
        load_indexed(bad_decl)

    # Rollout error bounds
    model = _lawful_two_regime_model()
    rat = decimal_rationals()
    with pytest.raises(IndexedError, match="exceeds schedule length"):
        rollout(model, (0, 0, 0, 0), rat)
    with pytest.raises(IndexedError, match="schedule index"):
        rollout(model, (0,), rat, schedule=(5,))
    with pytest.raises(IndexedError, match="action"):
        rollout(model, (9,), rat)

    theories = indexed_theories(model, rat)
    with pytest.raises(IndexedError, match="out of bounds"):
        horizon_prediction_interpretation(theories, "B_regime", [(9, 0)])

    # Slice defects on bad A and bad D
    bad_ad = make_indexed_model(
        name="bad_ad",
        kind="time_varying",
        a=((0.5, 0.5), (0.1, 0.5)),
        b_indexed=((((1.0,), (1.0,)), ((0.0,), (0.0,))),),
        d=(0.3, 0.3),
        schedule=(0,),
    )
    defects = slice_defects(bad_ad, rat)
    assert {d.tensor for d in defects} == {"A", "D"}
