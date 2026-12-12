"""GNN's canonical reading of a file, compared with this package's reading of it."""

import json
from dataclasses import replace
from fractions import Fraction as F
from functools import reduce
from operator import add

import pytest

from categorical_gnn.generative import ShapeError
from categorical_gnn.gnn_canonical import (
    BReading,
    GnnValidation,
    canonical_report,
    collision,
    law_verdict,
    orientation_report,
    scaled_column_pair,
    validate_gnn,
    validate_gnn_file,
)
from categorical_gnn.gnn_export import write_gnn
from categorical_gnn.gnn_io import MODELS, GnnError, action_outer, load

NAMES = sorted(path.stem for path in MODELS.glob("*.md") if path.stem not in {"README", "AGENTS"})
LOADED = {name: load(name) for name in NAMES}
REPORTS = {name: canonical_report(model) for name, model in LOADED.items()}
ORIENTATIONS = {name: orientation_report(model) for name, model in LOADED.items()}

DECLARED_ORDERS = {
    "next_state_previous_state_action",
    "action_next_state_previous_state",
    "action_previous_state_next_state",
}
MISSING_C = "ValueError: Missing required initialparameterization keys: ['C']"


# ------------------------------------------------------- independent exact arithmetic


def rational(tensor):
    """A nested float tensor as rationals, each float through its shortest decimal form."""
    if isinstance(tensor, (list, tuple)):
        return tuple(rational(item) for item in tensor)
    return F(repr(float(tensor)))


def sums_to_one(name, tensor):
    """Whether every probability column of a tensor sums to exactly one.

    The columns are fixed by the GNN conventions: ``A[o][s]`` sums over ``o``,
    ``B[n][p]`` and ``B[n][p][a]`` sum over ``n``, and ``D`` and ``E`` sum entirely.
    """
    q = rational(tensor)
    if name in ("D", "E"):
        return sum(q) == 1
    if name == "A":
        return all(sum(q[o][s] for o in range(len(q))) == 1 for s in range(len(q[0])))
    if isinstance(q[0][0], tuple):
        return all(
            sum(q[n][p][a] for n in range(len(q))) == 1
            for p in range(len(q[0]))
            for a in range(len(q[0][0]))
        )
    return all(sum(q[n][p] for n in range(len(q))) == 1 for p in range(len(q[0])))


ACTION_FIRST_DEFAULT = "action_previous_state_next_state"
AXIS_WORDS = (("next", "next_state"), ("prev", "previous_state"), ("action", "action"))


def lawful_orders(stored):
    """The orders of ``DECLARED_ORDERS`` that fit a three-axis literal and give it laws.

    An order fits when its two state axes have one size. It gives laws when every
    next-state column sums to one within ``1e-6``, the tolerance of GNN's orientation
    detection. Listed in GNN's order: canonical, then the two action-first nestings.
    """
    d0, d1, d2 = len(stored), len(stored[0]), len(stored[0][0])
    columns = {
        # stored[n][p][a]: for each (p, a) the next states run over the outer axis
        "next_state_previous_state_action": (
            d0 == d1,
            [[stored[n][p][a] for n in range(d0)] for p in range(d1) for a in range(d2)],
        ),
        # stored[a][n][p]: for each (a, p) the next states run over the middle axis
        "action_next_state_previous_state": (
            d1 == d2,
            [[stored[a][n][p] for n in range(d1)] for a in range(d0) for p in range(d2)],
        ),
        # stored[a][p][n]: for each (a, p) the next states run over the inner axis
        "action_previous_state_next_state": (
            d1 == d2,
            [[stored[a][p][n] for n in range(d2)] for a in range(d0) for p in range(d1)],
        ),
    }
    fitting = [order for order, (square, _) in columns.items() if square]
    lawful = [
        order
        for order in fitting
        if all(abs(sum(column) - 1.0) <= 1e-6 for column in columns[order][1])
    ]
    return fitting, lawful


def stated_order(model):
    """The order of ``B`` a ``StateSpaceBlock`` line states in words, such as a comment
    ``B[next_state, previous_state, actions]``, or ``None``. Read from the file text."""
    text = model.path.read_text(encoding="utf-8")
    block = text.split("## StateSpaceBlock", 1)[1].split("\n## ", 1)[0]
    for line in block.splitlines():
        for inside in (part.split("]", 1)[0] for part in line.split("B[")[1:]):
            axes = [axis.strip().lower() for axis in inside.split(",")]
            words = [full for axis in axes for start, full in AXIS_WORDS if axis.startswith(start)]
            if len(words) == 3 and len(set(words)) == 3:
                return "_".join(words)
    return None


def expected_source_order(model, report):
    """The nesting GNN's canonical builder reads, derived from the source file.

    A ``b_tensor_order`` in ``ModelParameters`` is read as declared. Otherwise the builder
    prefers the order a ``StateSpaceBlock`` line states and, failing that, the one order the
    masses give laws, if there is exactly one; it takes the preferred order when it gives
    laws, or when no order does and it fits. Failing both, it reads the cube action-first
    when that reading is possible, and the first possible order otherwise.
    """
    stored = model.tensors["B"]
    if not isinstance(stored[0][0], tuple):
        return "next_state_previous_state"
    if report.declared_b_order in DECLARED_ORDERS:
        return report.declared_b_order
    fitting, lawful = lawful_orders(stored)
    possible = lawful or fitting
    preferred = stated_order(model) or (lawful[0] if len(lawful) == 1 else None)
    if preferred in possible:
        return preferred
    return ACTION_FIRST_DEFAULT if ACTION_FIRST_DEFAULT in possible else possible[0]


def normalized_columns(raw, name):
    """Plain-Python column normalization, for comparison with GNN's numpy."""
    if name in ("D", "E"):
        total = reduce(add, raw)
        return tuple(x / total for x in raw)
    totals = [reduce(add, (row[s] for row in raw)) for s in range(len(raw[0]))]
    return tuple(tuple(x / totals[s] for s, x in enumerate(row)) for row in raw)


def leaves(value):
    if isinstance(value, (list, tuple)):
        return [leaf for item in value for leaf in leaves(item)]
    return [value]


# ----------------------------------------------------------------------- validation


# Keep exact findings on the pinned checkout. Its connection grammar accepts
# declared Unicode symbols, including the precision and curiosity models' Greek names.
KNOWN_FINDINGS = {
    "bnlearn_causal_model": [
        "GNN-W003: Parameterization for undeclared variable 'C'",
        "GNN-W003: Parameterization for undeclared variable 'D'",
    ],
}


@pytest.mark.parametrize("name", NAMES)
def test_gnns_own_validation_of_every_repository_model(name):
    result = validate_gnn_file(LOADED[name].path)
    assert list(result.parse_errors) == KNOWN_FINDINGS.get(name, [])
    assert result.semantic_errors == () and result.type_errors == ()
    assert result.semantic_valid and result.type_valid
    assert result.valid == (name not in KNOWN_FINDINGS)


def test_unicode_connection_still_requires_a_valid_endpoint():
    source = LOADED["curiosity_driven_agent"].path
    text = source.read_text(encoding="utf-8")
    assert "γ>G" in text
    result = validate_gnn(text.replace("γ>G", "γ@>G"), source.name)
    assert not result.valid
    assert "GNN-E005: Unparseable connection: 'γ@>G'" in result.parse_errors


def test_validation_reports_what_gnn_reports(tmp_path):
    broken = tmp_path / "broken.md"
    broken.write_text("# not a model\n\n## GNNSection\nActInfPOMDP\n", encoding="utf-8")
    result = validate_gnn_file(broken)
    assert not result.valid
    assert any(e.startswith("GNN-E001: Missing required section") for e in result.parse_errors)
    assert validate_gnn(broken.read_text(encoding="utf-8"), str(broken)) == result


def test_a_declared_shape_that_disagrees_with_the_literal_is_a_parse_error(tmp_path):
    good = write_gnn(tmp_path / "good.md", "Good", {"A": ((1.0, 0.0), (0.0, 1.0)), "D": (0.5, 0.5)})
    text = good.read_text(encoding="utf-8").replace("D[2,type=float]", "D[3,type=float]")
    result = validate_gnn(text, "bad.md")
    assert not result.valid
    assert any("GNN-E002" in e and "'D'" in e for e in result.parse_errors)


def test_validity_needs_every_part_to_pass():
    ok = validate_gnn_file(LOADED["markov_chain"].path)
    assert ok.valid
    assert not replace(ok, parse_errors=("GNN-E001: x",)).valid
    assert not replace(ok, semantic_valid=False).valid
    assert not replace(ok, semantic_errors=("x",)).valid
    assert not replace(ok, type_valid=False).valid
    assert not replace(ok, type_errors=("x",)).valid
    assert isinstance(ok, GnnValidation)


# ------------------------------------------------------------------------ the law


def test_the_law_verdict_is_exact_over_the_rationals():
    ones = (0.1,) * 10
    assert reduce(add, ones) != 1.0  # a left-to-right sum of doubles is 0.9999999999999999
    assert law_verdict("D", ones) == (True, True)  # as decimals the total is exactly 1
    assert law_verdict("D", (0.5, 0.4)) == (False, True)
    assert law_verdict("D", (1.5, -0.5)) == (True, False)
    assert law_verdict("C", (3.0, -7.0)) == (True, True)  # preferences are unconstrained
    assert law_verdict("A", ((0.1, 0.5), (0.9, 0.5))) == (True, True)
    assert law_verdict("A", ((0.1, 0.5), (0.9, 0.6))) == (False, True)
    assert law_verdict("B", ((0.5, 1.0), (0.5, 0.0))) == (True, True)
    assert law_verdict("B", (((0.5, 1.0), (1.0, 1.0)), ((0.5, 0.0), (0.0, 0.0)))) == (True, True)
    assert law_verdict("E", (0.25, 0.25, 0.25, 0.25)) == (True, True)


def test_the_law_verdict_refuses_tensors_it_cannot_shape():
    with pytest.raises(ShapeError, match="not a GNN tensor"):
        law_verdict("Z", (1.0,))
    with pytest.raises(ShapeError, match="axes"):
        law_verdict("D", ((1.0,),))
    with pytest.raises(ShapeError, match="not square"):
        law_verdict("B", ((0.5, 0.5, 0.0), (0.5, 0.5, 1.0)))


# -------------------------------------------------------------- canonical reports


@pytest.mark.parametrize("name", NAMES)
def test_the_report_agrees_with_independent_computation(name):
    model, report = LOADED[name], REPORTS[name]
    assert report.model == model.name and report.kind == "FLAT"
    assert set(report.tensors) == set(model.tensors)
    assert report.mass_tolerance == 1e-4 and report.stochasticity_tolerance == 1e-6
    for tensor_name, comparison in report.tensors.items():
        authored = model.tensors[tensor_name]
        assert comparison.error is None
        canonical = report.canonical_tensors[tensor_name]
        if tensor_name == "B":
            order = expected_source_order(model, report)
            assert report.b_source_order == order
            raw = authored
            if order == "next_state_previous_state":
                reordered = tuple(tuple((x,) for x in row) for row in raw)
            elif order == "next_state_previous_state_action":
                reordered = raw
            elif order == "action_next_state_previous_state":  # canonical[n][p][a] = raw[a][n][p]
                reordered = tuple(
                    tuple(
                        tuple(raw[a][n][p] for a in range(len(raw))) for p in range(len(raw[0][0]))
                    )
                    for n in range(len(raw[0]))
                )
            else:  # canonical[n][p][a] = raw[a][p][n]
                reordered = tuple(
                    tuple(tuple(raw[a][p][n] for a in range(len(raw))) for p in range(len(raw[0])))
                    for n in range(len(raw[0][0]))
                )
            lanes = [
                normalized_columns(
                    tuple(
                        tuple(reordered[n][p][a] for p in range(len(reordered[0])))
                        for n in range(len(reordered))
                    ),
                    "B",
                )
                for a in range(len(reordered[0][0]))
            ]
            expected = tuple(
                tuple(
                    tuple(lanes[a][n][p] for a in range(len(lanes)))
                    for p in range(len(lanes[0][0]))
                )
                for n in range(len(lanes[0]))
            )
            before = reordered
        elif tensor_name == "C":
            expected = before = authored
        else:
            expected, before = normalized_columns(authored, tensor_name), authored
        got, want = leaves(canonical), leaves(expected)
        assert got == pytest.approx(want, abs=1e-14, rel=0)
        change = max(abs(x - y) for x, y in zip(want, leaves(before), strict=True))
        assert comparison.max_change == pytest.approx(change, abs=1e-14, rel=0)
        assert comparison.max_change >= 0.0
        assert (comparison.changed_entries == 0) == (comparison.max_change == 0.0)
        if tensor_name in ("A", "B", "D", "E"):
            assert comparison.authored_unit == sums_to_one(tensor_name, authored)
            assert comparison.canonical_unit == sums_to_one(tensor_name, canonical)
            assert comparison.authored_nonneg and comparison.canonical_nonneg
        else:
            assert comparison.authored_unit is None and comparison.canonical_unit is None
    assert report.renormalized == tuple(n for n, c in report.tensors.items() if c.changed_entries)


@pytest.mark.parametrize("name", NAMES)
def test_the_builder_agrees_with_the_tensor_level_reading(name):
    from gnn.extract.pomdp_extractor import extract_pomdp_from_file
    from gnn.render.pomdp_contract import build_canonical_pomdp_spec

    model, report = LOADED[name], REPORTS[name]
    space = extract_pomdp_from_file(model.path, strict_validation=True, on_error="raise")
    try:
        built = build_canonical_pomdp_spec(space.to_dict())
    except ValueError as error:
        assert report.builder_error == f"ValueError: {error}"
        assert report.provenance_source == "extractor"
        return
    assert report.builder_error is None and report.provenance_source == "builder"
    initial = built["initialparameterization"]
    for tensor_name, canonical in report.canonical_tensors.items():
        assert json.loads(json.dumps(canonical)) == initial[tensor_name]
    assert report.provenance["B"]["source_order"] == report.b_source_order
    assert report.b_orientation_transformed == report.provenance["B"]["orientation_transformed"]


THREE_AXIS = [
    name
    for name in NAMES
    if "B" in LOADED[name].tensors and isinstance(LOADED[name].tensors["B"][0][0], tuple)
]
STATED_AND_LAWFUL = [
    name
    for name in THREE_AXIS
    if REPORTS[name].declared_b_order is None
    and stated_order(LOADED[name]) in lawful_orders(LOADED[name].tensors["B"])[1]
]


@pytest.mark.parametrize("name", STATED_AND_LAWFUL)
def test_an_order_stated_in_the_state_space_block_is_read_when_it_gives_laws(name):
    """The tensor-level reading passes the extractor's ``B`` provenance, as the builder does.

    A file that states the order of ``B`` only in a ``StateSpaceBlock`` line, such as the
    comment ``B[next_state, previous_state, actions]``, is read in that order when the
    masses give laws in it, even if they give laws in another order too. GNN 5.1.0's
    builder ignored the statement and read such a cube action-first.
    """
    model, report = LOADED[name], REPORTS[name]
    assert report.provenance["B"]["declared_order_explicit"] is True
    assert report.b_source_order == stated_order(model)
    assert report.tensors["B"].canonical_unit is True


@pytest.mark.parametrize("name", THREE_AXIS)
def test_gnn_refuses_a_declared_order_that_the_masses_of_b_decide_against(tmp_path, name):
    """The pinned extractor refuses a file whose declared order contradicts a decisive ``B``.

    GNN detects the order of a three-axis ``B`` when exactly one order gives laws, and
    refuses a file that declares another one with an orientation contradiction; when the
    masses give laws in several orders, or in none, every declared order loads. So a loaded
    model is written back under the order its source declared. Every order that fits the
    shape of the literal is written and read back.
    """
    source = LOADED[name]
    stored = source.tensors["B"]
    fitting, lawful = lawful_orders(stored)
    decisive = lawful[0] if len(lawful) == 1 else None
    for order in fitting:
        path = write_gnn(tmp_path / f"{order}.md", "Order", source.tensors, b_order=order)
        if decisive is not None and order != decisive:
            with pytest.raises(GnnError, match="orientation contradiction"):
                load(path)
        else:
            assert load(path).tensors["B"] == stored
    assert fitting


def test_the_pomdp_exemplar_is_renormalized_and_read_action_first():
    report = REPORTS["actinf_pomdp_agent"]
    assert report.builder_error is None and report.renormalized == ("D", "E")
    # 0.33333 / 0.99999 = 1/3, so each entry moves by 1/3 - 0.33333
    assert report.tensors["D"].max_change == pytest.approx(1 / 3 - 0.33333, abs=1e-12)
    assert report.tensors["E"].max_change == pytest.approx(1 / 3 - 0.33333, abs=1e-12)
    assert report.tensors["A"].max_change == 0.0 and report.tensors["B"].max_change == 0.0
    # the authored D sums to 99999/100000; the float thirds sum to 9999999999999999/10**16
    assert (
        report.tensors["D"].authored_unit is False and report.tensors["D"].canonical_unit is False
    )
    assert sum(rational(report.canonical_tensors["D"])) == F(9999999999999999, 10**16)
    assert report.declared_b_order is None
    assert report.b_source_order == "action_previous_state_next_state"
    assert report.b_orientation_transformed is True
    # the extractor's own canonicalizer leaves a cube alone; the render builder does not
    assert report.extractor_b_transposed is False
    assert report.extractor_matches_builder_b is False
    # in the declared order the authored B is not a law; GNN's reading of it is
    assert report.tensors["B"].authored_unit is False and report.tensors["B"].canonical_unit


def test_an_order_declared_in_the_file_is_honored():
    report = REPORTS["static_perception"]
    assert report.declared_b_order == "next_state_previous_state_action"
    assert report.b_source_order == "next_state_previous_state_action"
    assert report.b_orientation_transformed is False
    assert report.extractor_matches_builder_b is True


@pytest.mark.parametrize(
    "name", [n for n in NAMES if "B" in LOADED[n].tensors and "C" not in LOADED[n].tensors]
)
def test_a_missing_c_stops_the_builder_but_not_the_tensor_reading(name):
    report = REPORTS[name]
    assert report.builder_error == MISSING_C
    assert report.provenance_source == "extractor"
    assert "B" in report.canonical_tensors and report.b_source_order is not None


def test_renormalizing_exact_decimals_can_break_the_exact_law():
    """Dividing doubles by their total moves a column that already summed to one."""
    for name in ("markov_chain", "hmm_baseline"):
        model, report = LOADED[name], REPORTS[name]
        raw = model.tensors["B"]
        assert sums_to_one("B", raw)  # the authored columns sum to exactly one
        assert report.tensors["B"].authored_unit is True
        assert 0.0 < report.tensors["B"].max_change < 1e-15  # by at most an ulp
        assert report.tensors["B"].canonical_unit is False
        canonical = report.canonical_tensors["B"]
        failing = [
            p
            for p in range(len(canonical[0]))
            if sum(rational(canonical[n][p][0]) for n in range(len(canonical))) != 1
        ]
        assert failing  # some column of the renormalized B no longer sums to one


def test_a_mass_outside_the_tolerance_is_a_fact_not_a_failure(tmp_path):
    tensors = {
        "A": ((0.5, 0.5), (0.5, 0.5)),
        "B": ((1.0, 0.0), (0.0, 1.0)),
        "C": (0.0, 0.0),
        "D": (0.45, 0.45),  # sums to 0.9
    }
    path = write_gnn(tmp_path / "light.md", "Light", tensors)
    report = canonical_report(load(path))
    assert report.tensors["D"].error == "ValueError: D probability mass must be one, got 0.9"
    assert report.tensors["D"].max_change is None and report.tensors["D"].changed_entries is None
    assert report.tensors["D"].authored_unit is False and report.tensors["D"].canonical_unit is None
    assert "D" not in report.canonical_tensors and "A" in report.canonical_tensors
    assert report.builder_error is not None and "D" in report.builder_error


def test_an_unnormalizable_b_is_a_fact_too(tmp_path):
    tensors = {"A": ((0.5, 0.5), (0.5, 0.5)), "B": ((0.5, 0.5), (0.4, 0.5)), "D": (0.5, 0.5)}
    report = canonical_report(load(write_gnn(tmp_path / "b.md", "B", tensors)))
    assert report.tensors["B"].error == "ValueError: B probability mass must be one, got 0.9"
    assert report.b_source_order is None and report.b_orientation_transformed is None
    assert report.extractor_matches_builder_b is None
    assert report.tensors["B"].canonical_unit is None and report.tensors["B"].authored_unit is False


def test_a_nonfinite_preference_is_reported(tmp_path):
    path = write_gnn(
        tmp_path / "c.md", "C", {"A": ((1.0, 0.0), (0.0, 1.0)), "C": (0.0, 1.0), "D": (0.5, 0.5)}
    )
    model = load(path)
    nonfinite = replace(model, tensors={**model.tensors, "C": (0.0, float("inf"))})
    report = canonical_report(nonfinite)
    assert report.tensors["C"].error == "ValueError: C must contain finite preferences"


def test_a_file_that_changed_since_it_was_loaded_is_refused(tmp_path):
    path = write_gnn(tmp_path / "m.md", "M", {"A": ((1.0,),), "D": (1.0,)})
    model = load(path)
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(GnnError, match="changed since it was loaded"):
        canonical_report(model)


def test_the_report_is_plain_data():
    data = REPORTS["actinf_pomdp_agent"].as_dict()
    assert json.loads(json.dumps(data))["model"] == "Active Inference POMDP Agent"
    assert data["tensors"]["D"]["changed_entries"] == 3


# ------------------------------------------------------------------- orientation


def independent_readings(model, report):
    """Unit verdicts of the three readings of B, from plain sums over the right axis.

    A reading has no verdict (``None``) when the tensor it gives is not square in its
    state axes.
    """
    stored = rational(model.tensors["B"])
    if not isinstance(stored[0][0], tuple):
        columns = all(sum(row[p] for row in stored) == 1 for p in range(len(stored[0])))
        return {"declared": columns, "action_outer": None, "gnn_assumed": columns}
    d0, d1, d2 = len(stored), len(stored[0]), len(stored[0][0])
    declared = outer = by_last = None
    if d0 == d1:  # B[n][p][a]: sum over n
        declared = all(
            sum(stored[n][p][a] for n in range(d0)) == 1 for p in range(d1) for a in range(d2)
        )
    if d1 == d2:  # stored[a][n][p]: sum over n; and stored[a][p][n]: sum over n, the last axis
        outer = all(
            sum(stored[a][n][p] for n in range(d1)) == 1 for a in range(d0) for p in range(d2)
        )
        by_last = all(
            sum(stored[a][p][n] for n in range(d2)) == 1 for a in range(d0) for p in range(d1)
        )
    assumed = {
        "next_state_previous_state_action": declared,
        "action_next_state_previous_state": outer,
        "action_previous_state_next_state": by_last,
    }[report.b_source_order]
    return {"declared": declared, "action_outer": outer, "gnn_assumed": assumed}


@pytest.mark.parametrize("name", NAMES)
def test_the_three_readings_of_b_are_decided_exactly(name):
    model, orientation = LOADED[name], ORIENTATIONS[name]
    assert orientation.model == model.name
    if "B" not in model.tensors:
        assert not orientation.has_b and orientation.readings == ()
        assert orientation.gnn_orientation is None
        return
    assert orientation.has_b and [r.label for r in orientation.readings] == [
        "declared",
        "action_outer",
        "gnn_assumed",
    ]
    expected = independent_readings(model, REPORTS[name])
    for label, verdict in expected.items():
        reading = orientation.reading(label)
        assert reading.unit_holds == verdict
        assert reading.applicable == (verdict is not None)
    if orientation.three_axis:
        assert action_outer(model).tensors["B"] is not None
    assert orientation.gnn_orientation in {
        "canonical",
        "row_stochastic",
        "ambiguous",
        "non_stochastic",
    }
    assert orientation.contradiction is False
    assert isinstance(orientation.reading("declared"), BReading)


def test_gnns_verdicts_on_the_five_original_models():
    actinf = ORIENTATIONS["actinf_pomdp_agent"]
    assert actinf.gnn_orientation == "ambiguous" and actinf.gnn_action_axis == "outer"
    assert actinf.declared_order == ("next_state", "previous_state", "action")
    assert actinf.declared_order_explicit and actinf.detected_order is None
    assert actinf.claimed_slice_convention == "rows_next_columns_previous"
    assert actinf.gnn_warnings == () and len(actinf.gnn_notes) == 1
    assert actinf.reading("declared").unit_holds is False
    assert actinf.reading("action_outer").unit_holds is True
    assert actinf.reading("gnn_assumed").unit_holds is True
    # a stochastic column in the declared order: 0.7 + 0.2 + 0.1; its rows sum to 1.1, 0.9, 1.0
    chain = ORIENTATIONS["markov_chain"]
    assert chain.gnn_orientation == "canonical" and not chain.three_axis
    assert chain.reading("action_outer").applicable is False
    assert chain.reading("declared").unit_holds is True
    assert ORIENTATIONS["static_perception"].gnn_action_axis == "inner"


def test_a_row_stochastic_b_is_flagged_by_gnn_and_fails_the_declared_reading(tmp_path):
    tensors = {"A": ((0.5, 0.5), (0.5, 0.5)), "B": ((0.9, 0.1), (0.2, 0.8)), "D": (0.5, 0.5)}
    model = load(write_gnn(tmp_path / "rows.md", "Rows", tensors))
    report = orientation_report(model)
    assert report.gnn_orientation == "row_stochastic" and report.flipped_slices == (0,)
    assert len(report.gnn_warnings) == 1 and "row-stochastic" in report.gnn_warnings[0]
    assert report.reading("declared").unit_holds is False  # columns sum to 1.1 and 0.9
    assert report.reading("gnn_assumed").applicable is False  # GNN's builder refuses this B
    assert canonical_report(model).tensors["B"].error is not None


def test_an_orientation_report_needs_a_known_reading():
    with pytest.raises(KeyError):
        ORIENTATIONS["markov_chain"].reading("no such reading")


# --------------------------------------------------------------------- collisions


def test_scaling_a_column_inside_the_tolerance_merges_files_the_theory_separates(tmp_path):
    tensors = {"A": ((0.5, 0.5), (0.5, 0.5)), "D": (0.5, 0.5)}
    original, scaled = scaled_column_pair(tensors, "A", 1.00008)
    # 0.5 * 1.00008 = 0.50004 in both rows of column 0, so the column sums to 1.00008
    assert scaled["A"][0][0] == scaled["A"][1][0] == 0.50004 and scaled["A"][0][1] == 0.5
    left = load(write_gnn(tmp_path / "left.md", "Left", original))
    right = load(write_gnn(tmp_path / "right.md", "Right", scaled))
    result = collision(left, right)
    assert result.merged == ("A",) and result.separated == ("A",)
    assert result.indistinguishable
    assert result.canonical_gap["A"] == 0.0  # GNN returns one tensor for both files
    assert result.left_unit["A"] is True and result.right_unit["A"] is False
    assert sums_to_one("A", original["A"]) and not sums_to_one("A", scaled["A"])
    assert result.canonical_gap["D"] == 0.0 and "D" not in result.merged


def test_a_skewed_column_is_separated_by_the_theory_and_within_an_ulp_for_gnn(tmp_path):
    tensors = {"A": ((0.25, 0.5), (0.75, 0.5)), "D": (0.5, 0.5)}
    original, scaled = scaled_column_pair(tensors, "A", 1.00008)
    result = collision(
        load(write_gnn(tmp_path / "l.md", "L", original)),
        load(write_gnn(tmp_path / "r.md", "R", scaled)),
    )
    assert result.separated == ("A",)
    assert result.canonical_gap["A"] < 4.5e-16  # at most two ulp of a number below one


def test_scaling_beyond_the_tolerance_is_not_merged_because_gnn_refuses_it(tmp_path):
    tensors = {"A": ((0.5, 0.5), (0.5, 0.5)), "D": (0.5, 0.5)}
    original, scaled = scaled_column_pair(tensors, "A", 1.5)
    result = collision(
        load(write_gnn(tmp_path / "l.md", "L", original)),
        load(write_gnn(tmp_path / "r.md", "R", scaled)),
    )
    assert result.merged == () and result.separated == ("A",) and not result.indistinguishable
    assert "A" not in result.canonical_gap  # GNN raises on the scaled file: nothing to compare
    assert canonical_report(load(tmp_path / "r.md")).tensors["A"].error is not None


def test_every_probability_tensor_can_collide(tmp_path):
    tensors = {
        "A": ((0.5, 0.5), (0.5, 0.5)),
        "B": (((0.5, 0.5), (0.5, 0.5)), ((0.5, 0.5), (0.5, 0.5))),
        "D": (0.5, 0.5),
        "E": (0.5, 0.5),
    }
    for name in ("A", "B", "D", "E"):
        original, scaled = scaled_column_pair(tensors, name, 1.00008)
        result = collision(
            load(write_gnn(tmp_path / f"{name}l.md", "L", original)),
            load(write_gnn(tmp_path / f"{name}r.md", "R", scaled)),
        )
        assert result.merged == (name,) and result.separated == (name,), name


def test_a_passive_b_collides_too(tmp_path):
    tensors = {"A": ((0.5, 0.5), (0.5, 0.5)), "B": ((0.5, 0.5), (0.5, 0.5)), "D": (0.5, 0.5)}
    original, scaled = scaled_column_pair(tensors, "B", 1.00008)
    result = collision(
        load(write_gnn(tmp_path / "l.md", "L", original)),
        load(write_gnn(tmp_path / "r.md", "R", scaled)),
    )
    assert result.indistinguishable and result.merged == ("B",)


def test_collisions_compare_only_what_both_files_carry(tmp_path):
    small = load(write_gnn(tmp_path / "s.md", "S", {"A": ((1.0,),), "D": (1.0,)}))
    big = load(
        write_gnn(
            tmp_path / "b.md",
            "B",
            {"A": ((0.5, 0.5), (0.5, 0.5)), "B": ((0.5, 0.5), (0.5, 0.5)), "D": (0.5, 0.5)},
        )
    )
    result = collision(small, big)
    assert result.merged == () and result.canonical_gap == {"A": float("inf"), "D": float("inf")}
    assert "B" not in result.left_unit
    unreadable = load(
        write_gnn(tmp_path / "u.md", "U", {"A": ((0.5, 0.5), (0.5, 0.5)), "D": (0.45, 0.45)})
    )
    assert "D" not in collision(unreadable, big).canonical_gap


def test_scaled_column_pair_refuses_bad_requests():
    tensors = {"A": ((1.0,),), "C": (0.0,), "D": (1.0,)}
    with pytest.raises(ValueError, match="finite and positive"):
        scaled_column_pair(tensors, "A", 0.0)
    with pytest.raises(ValueError, match="finite and positive"):
        scaled_column_pair(tensors, "A", float("nan"))
    with pytest.raises(ValueError, match="not a probability tensor"):
        scaled_column_pair(tensors, "C", 1.0)
    with pytest.raises(ValueError, match="not a probability tensor"):
        scaled_column_pair(tensors, "E", 1.0)
    original, scaled = scaled_column_pair(tensors, "D", 2.0)
    assert original == tensors and scaled["D"] == (2.0,) and scaled["A"] == tensors["A"]


# ------------------------------------------------------------------ edge cases


def test_a_model_without_b_has_no_orientation_to_report(tmp_path):
    model = load(
        write_gnn(tmp_path / "nob.md", "No B", {"A": ((1.0, 0.0), (0.0, 1.0)), "D": (0.5, 0.5)})
    )
    report = orientation_report(model)
    assert not report.has_b and report.readings == () and report.gnn_orientation is None
    assert report.declared_order == () and report.detected_order is None
    assert "B" not in canonical_report(model).tensors


def test_a_declared_action_first_order_is_read_as_declared(tmp_path):
    """With ``b_tensor_order`` naming action, next, previous, GNN transposes ``(1, 2, 0)``."""
    stored = (  # one permutation matrix per action: stored[a][n][p]
        ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
        ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    )
    tensors = {
        "A": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        "B": stored,
        "D": (1.0, 0.0, 0.0),
    }
    text = write_gnn(tmp_path / "a.md", "Action first", tensors).read_text(encoding="utf-8")
    edited = tmp_path / "declared.md"
    edited.write_text(
        text.replace(
            "b_tensor_order: next_state_previous_state_action",
            "b_tensor_order: action_next_state_previous_state",
        ),
        encoding="utf-8",
    )
    model = load(edited)
    report = canonical_report(model)
    assert report.b_source_order == "action_next_state_previous_state"
    # canonical[n][p][a] = stored[a][n][p]
    for n in range(3):
        for p in range(3):
            for a in range(3):
                assert report.canonical_tensors["B"][n][p][a] == stored[a][n][p]
    assert report.tensors["B"].max_change == 0.0 and report.tensors["B"].canonical_unit is True
    assert orientation_report(model).reading("gnn_assumed").unit_holds is True


def test_an_unknown_source_order_is_refused():
    from categorical_gnn.gnn_canonical import reorder_b

    with pytest.raises(ValueError, match="unknown B source order 'sideways'"):
        reorder_b((((1.0,),),), "sideways")


def test_a_b_that_is_not_square_has_no_exact_verdict(tmp_path):
    good = write_gnn(
        tmp_path / "sq.md",
        "Square",
        {"A": ((1.0, 0.0), (0.0, 1.0)), "B": ((1.0, 0.0), (0.0, 1.0)), "D": (0.5, 0.5)},
    ).read_text(encoding="utf-8")
    skewed = tmp_path / "skew.md"
    skewed.write_text(
        good.replace(
            "(1.0, 0.0),\n  (0.0, 1.0)\n}\n\n# D", "(0.5, 0.5, 0.0),\n  (0.5, 0.5, 1.0)\n}\n\n# D"
        ),
        encoding="utf-8",
    )
    report = canonical_report(load(skewed))
    comparison = report.tensors["B"]
    assert comparison.error is not None
    assert comparison.authored_unit is None and comparison.authored_nonneg is None


def test_factorized_canonical_report_and_collision_demo():
    from categorical_gnn import findings
    from categorical_gnn.gnn_canonical import factorized_canonical_report

    comp = findings.factorized_canonical_comparison()
    assert comp["builder_function"] == "gnn.render.pomdp_contract.build_canonical_pomdp_spec"
    assert len(comp["models"]) == 3
    # The pinned build_canonical_pomdp_spec rejects factored layouts (no plain A/D), as at 5.1.0.
    assert comp["accepted_count"] == 0
    for row in comp["models"]:
        assert row["builder_accepts_factorized"] is False
        assert row["builder_error"] is not None
        assert row["tensors"]
    # tmaze_epistemic has both a 2D A_loc and a 3D multi-factor A_rew.
    tmaze = factorized_canonical_report(MODELS / "factorized" / "tmaze_epistemic.md")
    assert tmaze["tensors"]["A_loc"]["max_change"] == 0.0
    assert tmaze["tensors"]["A_rew"]["max_change"] is None
    assert "2D" in tmaze["tensors"]["A_rew"]["note"]
    # factorized_posterior has a 2D passive B_f1 and a 3D B_f0.
    post = factorized_canonical_report(MODELS / "factorized" / "factorized_posterior.md")
    assert post["tensors"]["B_f1"]["max_change"] == 0.0
    assert post["tensors"]["B_f0"]["matches_bound"] is True

    demo = findings.factorized_collision_demo()
    assert demo["indistinguishable"] is True
    assert demo["left_lawful"] is True and demo["right_lawful"] is False
    assert demo["merged"] == ["D_agent1"]
    assert demo["canonical_gap"]["D_agent1"] == 0.0
