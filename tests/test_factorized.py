"""Factorized GNN models: reading, binding axes to variables, theories and predictions."""

import hashlib
import json
from dataclasses import replace
from fractions import Fraction

import pytest

from categorical_gnn import (
    build,
    cli,
    diagrams,
    factorized,
    findings,
    gnn_canonical,
    gnn_export,
    gnn_io,
    gnn_tying,
    tying,
)
from categorical_gnn.arithmetic import decimal_rationals, float64, modular
from categorical_gnn.generative import (
    GenerativeTheories,
    Parameter,
    Shape,
    ShapeError,
    dimensions,
    exact,
    shape_of,
)
from categorical_gnn.logic import App, Var

POSTERIOR = findings.FACTORIZED / "factorized_posterior.md"
TMAZE = findings.FACTORIZED / "tmaze_epistemic.md"
DIGESTS = {
    "factorized_posterior.md": "a8fbf5926bb4b180551f2fb53665e3c679901bc9ea470fa311e7345d41c446ff",
    "multi_agent_coordination.md": (
        "38f914bb0a9c4337d2de6c425f76d879cf67af6646b3557d16508e91321c606c"
    ),
    "tmaze_epistemic.md": "78698084abe6018bd9a4a0cd5c878c15684c5c8abae3edddc50e56ae69ec9f7e",
}


def variant(tmp_path, old, new, source=POSTERIOR, name="variant.md"):
    """A copy of an upstream file with one passage replaced, written to a temporary folder."""
    text = source.read_text(encoding="utf-8")
    assert text.count(old) == 1, old
    path = tmp_path / name
    path.write_text(text.replace(old, new), encoding="utf-8")
    return path


# -- the files --------------------------------------------------------------------


def test_the_files_are_the_pinned_upstream_bytes():
    paths = findings.factorized_paths()
    assert [p.name for p in paths] == sorted(DIGESTS)
    for path in paths:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == DIGESTS[path.name]


def test_the_single_factor_loader_points_at_the_factorized_one():
    with pytest.raises(gnn_io.GnnError, match=r"it defines \['A_m0', 'A_m1'.*factorized\.load"):
        gnn_io.load(POSTERIOR)


# -- reading ----------------------------------------------------------------------


def test_load_factorized_keeps_every_tensor_and_splits_grouped_connections():
    raw = gnn_io.load_factorized(POSTERIOR)
    assert set(raw.tensors) == {"A_m0", "A_m1", "B_f0", "B_f1", "C_m0", "C_m1", "D_f0", "D_f1"}
    assert raw.declared["A_m0"] == (3, 4, 2)
    assert raw.declared["B_f0"] == (4, 4, 3)
    assert raw.declared["D_f0"] == (4,)
    assert [(v.name, v.role, v.dimensions[0]) for v in raw.variables] == [
        ("s_f0", "state", 4),
        ("s_f1", "state", 2),
        ("o_m0", "outcome", 3),
        ("o_m1", "outcome", 2),
        ("u", "action", 3),
    ]
    # The file writes (s_f0, u)>B_f0 and (s_f0, s_f1)>A_m0.
    assert ("s_f0", ">", "B_f0") in raw.connections
    assert ("u", ">", "B_f0") in raw.connections
    assert ("s_f1", ">", "A_m0") in raw.connections
    assert not any("(" in a or "(" in b for a, _k, b in raw.connections)
    assert raw.other_parameters == ()
    assert raw.tying is None


def test_parameters_that_are_not_tensors_are_listed_not_dropped():
    raw = gnn_io.load_factorized(gnn_io.MODELS / "precision_weighted.md")
    assert set(raw.tensors) == {"A", "B", "C", "D", "E"}
    assert set(raw.other_parameters) == {"ω", "γ", "β"}


def test_load_factorized_refuses_what_it_cannot_read(tmp_path):
    with pytest.raises(gnn_io.GnnError, match="no GNN file"):
        gnn_io.load_factorized(tmp_path / "missing.md")
    empty = tmp_path / "empty.md"
    empty.write_text("# nothing\n", encoding="utf-8")
    with pytest.raises(gnn_io.GnnError, match="no tensor named A to E"):
        gnn_io.load_factorized(empty)
    twice = variant(tmp_path, "D_f1[2,type=float]", "D_f1[2,type=float]\nD_f1[3,type=float]")
    with pytest.raises(gnn_io.GnnError, match="D_f1 is declared twice"):
        gnn_io.load_factorized(twice)
    hollow = variant(tmp_path, "D_f1={(0.6, 0.4)}", "D_f1={()}", name="hollow.md")
    with pytest.raises(
        gnn_io.GnnError, match=r"hollow.md: the literals of \['D_f1'\] hold no numbers"
    ):
        gnn_io.load_factorized(hollow)


# -- binding ----------------------------------------------------------------------


def test_binding_the_single_factor_models_agrees_with_shape_of():
    for path in findings.model_paths():
        model = gnn_io.load(path)
        bound = factorized.load(path)
        want = shape_of(model.tensors)
        # A transition literal is read in the order the file declares. The single-factor
        # loader keeps the literal and leaves the order to the reports.
        stated = bound.source.orders.get("B")
        want_tensors = dict(model.tensors)
        if stated is not None and len(dimensions(model.tensors["B"])) == 3:
            want_tensors["B"] = gnn_canonical.reorder_b(model.tensors["B"], stated)
        assert bound.tensors == want_tensors, path.name
        assert [(p.name, len(p.axes), p.law_axis) for p in bound.shape.parameters] == [
            (p.name, len(p.axes), p.law_axis) for p in want.parameters
        ], path.name
        # Sorts are named after the file's variables. Every file but one writes s, o
        # and u, which give the sorts S, O and U of shape_of.
        renamed = {"O": "O_t", "S": "S_t"} if path.name == "dynamic_perception.md" else {}
        assert dict(bound.shape.sizes) == {
            renamed.get(sort, sort): size for sort, size in want.sizes.items()
        }, path.name
        assert [p.axes for p in bound.shape.parameters] == [
            tuple(renamed.get(sort, sort) for sort in p.axes) for p in want.parameters
        ], path.name
        moved = stated is not None and stated.startswith("action_")
        assert set(bound.readings.values()) <= {
            factorized.ACTION_OUTER if moved else factorized.DECLARED
        }, path.name


def test_the_factorized_posterior_binds_by_name_and_connections():
    bound = factorized.load(POSTERIOR)
    assert {p.name: p.axes for p in bound.shape.parameters} == {
        "A_m0": ("O_m0", "S_f0", "S_f1"),
        "A_m1": ("O_m1", "S_f0"),
        "D_f0": ("S_f0",),
        "D_f1": ("S_f1",),
        "C_m0": ("O_m0",),
        "C_m1": ("O_m1",),
        "B_f0": ("S_f0", "S_f0", "U"),
        "B_f1": ("S_f1", "S_f1"),
    }
    assert bound.shape.sizes == {"O_m0": 3, "S_f0": 4, "S_f1": 2, "O_m1": 2, "U": 3}
    assert bound.sorts("state") == ("S_f0", "S_f1")
    assert bound.sorts("outcome") == ("O_m0", "O_m1")
    assert bound.sorts("action") == ("U",)
    assert bound.likelihoods == ("A_m0", "A_m1")
    # 3*4*2 + 2*4 + 4 + 2 + 3 + 2 + 4*4*3 + 2*2 = 95 entries.
    assert bound.shape.entry_count == 24 + 8 + 4 + 2 + 3 + 2 + 48 + 4 == 95
    assert {p.name for p in bound.shape.parameters if p.law_axis is None} == {"C_m0", "C_m1"}


def test_a_literal_whose_dimensions_leave_one_reading_is_moved_and_recorded():
    raw = gnn_io.load_factorized(POSTERIOR)
    bound = factorized.bind(raw)
    assert bound.readings == {"B_f0": factorized.ACTION_OUTER}
    stored = raw.tensors["B_f0"]  # three matrices of four by four
    moved = bound.tensors["B_f0"]
    assert (len(stored), len(stored[0]), len(stored[0][0])) == (3, 4, 4)
    assert (len(moved), len(moved[0]), len(moved[0][0])) == (4, 4, 3)
    assert all(
        moved[n][p][a] == stored[a][p][n] for a in range(3) for n in range(4) for p in range(4)
    )
    with pytest.raises(factorized.FactorizedError, match="no declared three-axis literal"):
        factorized.action_outer(bound, "B_f0")


def test_the_two_agent_file_binds_each_agent_to_its_own_sorts():
    bound = factorized.load(findings.FACTORIZED / "multi_agent_coordination.md")
    assert bound.source.other_parameters == ()
    assert bound.shape.sizes == {
        "O_agent1": 4,
        "S_agent1": 4,
        "O_agent2": 4,
        "S_agent2": 4,
        "U_agent1": 3,
        "U_agent2": 3,
    }
    assert bound.shape.parameter("B_agent2").axes == ("S_agent2", "S_agent2", "U_agent2")
    assert bound.readings == {
        "B_agent1": factorized.ACTION_OUTER,
        "B_agent2": factorized.ACTION_OUTER,
    }
    assert bound.shape.entry_count == 2 * (16 + 48 + 4 + 4)


def test_a_cubic_literal_is_kept_as_declared_and_has_a_second_reading():
    bound = factorized.load(TMAZE)
    assert bound.shape.sizes == {
        "O_loc": 4,
        "S_loc": 4,
        "O_rew": 3,
        "S_ctx": 2,
        "U_loc": 4,
        "U_ctx": 1,
    }
    assert bound.shape.parameter("A_rew").axes == ("O_rew", "S_loc", "S_ctx")
    assert bound.readings == {"B_loc": factorized.DECLARED, "B_ctx": factorized.DECLARED}
    other = factorized.action_outer(bound, "B_loc")
    assert other.readings["B_loc"] == factorized.ACTION_OUTER
    assert other.tensors["B_loc"][1][2][3] == bound.tensors["B_loc"][3][1][2]
    with pytest.raises(factorized.FactorizedError, match="so it has one reading"):
        factorized.action_outer(bound, "B_ctx")
    with pytest.raises(factorized.FactorizedError, match="no declared three-axis literal"):
        factorized.action_outer(bound, "A_loc")


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            "s_f1[2,1,type=float]",
            "s_f1[3,1,type=float]",
            r"A_m0: the literal has dimensions \(3, 4, 2\).*sizes \(3, 4, 3\)",
        ),
        (
            "A_m1[2,4,type=float]",
            "A_m1[2,5,type=float]",
            r"A_m1: is declared with dimensions \(2, 5\) and its literal has \(2, 4\)",
        ),
        (
            "o_m1[2,1,type=int]",
            "obs_x[2,1,type=int]",
            "A_m1: no outcome variable has the suffix 'm1'",
        ),
        ("s_f0>A_m1\n", "", "A_m1: has 1 state axes and 2 state variables"),
        ("D_f1={(0.6, 0.4)}", "D_f1={(0.6, 0.4)}\nE={(0.5, 0.5)}", "U has size 3 and 2 at once"),
        (
            "A_m1={\n  (0.9, 0.1, 0.1, 0.1),\n  (0.1, 0.9, 0.9, 0.9)\n}",
            "A_m1={(0.9, 0.1)}",
            "A_m1: a likelihood needs two axes or more",
        ),
    ],
)
def test_files_that_do_not_bind_are_refused_with_the_tensor_named(tmp_path, old, new, message):
    with pytest.raises(factorized.FactorizedError, match=message):
        factorized.load(variant(tmp_path, old, new))


def test_a_literal_stored_one_matrix_per_action_is_moved_whatever_is_declared(tmp_path):
    want = factorized.load(POSTERIOR).tensors["B_f0"]
    for declared in ("B_f0[3,4,4,type=float]", "B_f0[4,4,3,type=float]"):
        path = variant(tmp_path, "B_f0[4,4,3,type=float]", declared)
        bound = factorized.load(path)
        assert bound.readings == {"B_f0": factorized.ACTION_OUTER}
        assert bound.tensors["B_f0"] == want
        assert bound.shape.parameter("B_f0").axes == ("S_f0", "S_f0", "U")
    wrong = variant(tmp_path, "B_f0[4,4,3,type=float]", "B_f0[4,3,4,type=float]", name="w.md")
    with pytest.raises(
        factorized.FactorizedError,
        match=r"B_f0: is declared with dimensions \(4, 3, 4\) and its literal has \(3, 4, 4\)",
    ):
        factorized.load(wrong)


def test_a_declared_transition_order_is_honored_and_a_contradicted_one_is_refused(tmp_path):
    # The T-maze declares next state, previous state, action for its cubic B_loc.
    declared = factorized.load(TMAZE)
    assert declared.source.orders == {
        "B_loc": "next_state_previous_state_action",
        "B_ctx": "next_state_previous_state_action",
    }
    stored = gnn_io.load_factorized(TMAZE).tensors["B_loc"]
    assert declared.tensors["B_loc"] == stored
    # The same literal under a declaration that puts the action first is moved, and a
    # key for one tensor wins over the key for all.
    first = variant(
        tmp_path,
        "b_tensor_order: next_state_previous_state_action",
        "b_tensor_order: next_state_previous_state_action\n"
        "b_tensor_order_loc: action_next_state_previous_state",
        source=TMAZE,
    )
    bound = factorized.load(first)
    assert bound.readings == {"B_loc": factorized.ACTION_OUTER, "B_ctx": factorized.DECLARED}
    assert all(
        bound.tensors["B_loc"][n][p][a] == stored[a][n][p]
        for a in range(4)
        for n in range(4)
        for p in range(4)
    )
    transposed = variant(
        tmp_path,
        "b_tensor_order: next_state_previous_state_action",
        "b_tensor_order: next_state_previous_state_action\n"
        "b_tensor_order_loc: action_previous_state_next_state",
        source=TMAZE,
        name="t.md",
    )
    moved = factorized.load(transposed).tensors["B_loc"]
    assert all(
        moved[n][p][a] == stored[a][p][n] for a in range(4) for n in range(4) for p in range(4)
    )
    # Written back, the file declares the order of the tensor it holds and reads back so.
    path = tmp_path / "back.md"
    path.write_text(
        gnn_export.to_gnn_factorized("Back", bound.shape, bound.tensors, bound.roles), "utf-8"
    )
    back = factorized.load(path)
    assert back.tensors == bound.tensors
    assert back.source.orders["B_loc"] == "next_state_previous_state_action"
    # B_f0 of the factorized posterior is three matrices of four by four, declared with
    # the action axis outermost. A declaration that puts the action axis last instead
    # contradicts the literal.
    wrong = variant(
        tmp_path,
        "b_tensor_order_f0: action_previous_state_next_state",
        "b_tensor_order_f0: next_state_previous_state_action",
        name="wrong.md",
    )
    with pytest.raises(factorized.FactorizedError, match="B_f0: declares the order next_state"):
        factorized.load(wrong)
    unknown = variant(
        tmp_path,
        "b_tensor_order_f0: action_previous_state_next_state",
        "b_tensor_order_f0: sideways",
        name="u.md",
    )
    with pytest.raises(factorized.FactorizedError, match="declares the unknown order 'sideways'"):
        factorized.load(unknown)


def test_entries_that_are_not_finite_numbers_are_refused(tmp_path):
    # A quoted numeral would be rounded to a double without the precision check, and
    # None or a complex number would fail later with an error that names no tensor.
    for literal, shown in (
        ("'0.6'", "'0.6'"),
        ("None", "None"),
        ("'nan'", "'nan'"),
        ("1+2j", "(1+2j)"),
    ):
        path = variant(tmp_path, "D_f1={(0.6, 0.4)}", f"D_f1={{({literal}, 0.4)}}")
        message = f"variant.md: D_f1: the tensor entry {shown} is not a finite number"
        with pytest.raises(gnn_io.GnnError) as caught:
            gnn_io.load_factorized(path)
        assert str(caught.value) == message
    single = variant(
        tmp_path,
        "D={(0.5, 0.3, 0.2)}",
        "D={('0.5', 0.3, 0.2)}",
        source=gnn_io.MODELS / "markov_chain.md",
    )
    with pytest.raises(gnn_io.GnnError, match="D: the tensor entry '0.5' is not a finite number"):
        gnn_io.load(single)


def test_two_variables_answering_to_one_suffix_are_refused(tmp_path):
    path = variant(
        tmp_path, "s_f1[2,1,type=float]", "s_f1[2,1,type=float]\nstate_f1[2,1,type=float]"
    )
    with pytest.raises(
        factorized.FactorizedError,
        match=r"the state variables \['s_f1', 'state_f1'\] all answer to the suffix 'f1'",
    ):
        factorized.load(path)


def test_a_factor_found_through_connections_indexes_an_unjoined_likelihood(tmp_path):
    # With every variable renamed so that no suffix matches a tensor, the state and
    # observation variables are found through Connections alone. A likelihood joined to
    # no state is then indexed by the state factors, which are the variables that index
    # a B or a D tensor, and not by size.
    text = POSTERIOR.read_text(encoding="utf-8")
    for old, new in (("s_f0", "s_loc"), ("s_f1", "s_goal"), ("o_m0", "o_vis"), ("o_m1", "o_body")):
        text = text.replace(old, new)
    text = text.replace("(s_loc, s_goal)>A_m0\n", "")
    path = tmp_path / "renamed.md"
    path.write_text(text, encoding="utf-8")
    bound = factorized.load(path)
    assert bound.shape.parameter("A_m0").axes == ("O_vis", "S_loc", "S_goal")
    assert bound.shape.parameter("B_f1").axes == ("S_goal", "S_goal")
    assert bound.tensors == factorized.load(POSTERIOR).tensors


def test_a_habit_follows_the_control_sort_of_its_transition_tensor(tmp_path):
    # B_f0 takes the joined action variable u as its control sort. E_f0 has no action
    # variable of its suffix and follows B_f0.
    path = variant(tmp_path, "D_f1={(0.6, 0.4)}", "D_f1={(0.6, 0.4)}\nE_f0={(0.5, 0.25, 0.25)}")
    assert factorized.load(path).shape.parameter("E_f0").axes == ("U",)


def test_symbolic_dimensions_and_odd_ranks_are_refused_with_the_tensor_named(tmp_path):
    symbolic = variant(tmp_path, "s_f1[2,1,type=float]", "s_f1[n,1,type=float]", name="n.md")
    with pytest.raises(factorized.FactorizedError, match="s_f1 is declared without a size"):
        factorized.load(symbolic)
    four = variant(
        tmp_path,
        "B_f1={\n  ( (1.0, 0.0), (0.0, 1.0) )\n}",
        "B_f1={\n  ( ((1.0, 0.0), (0.0, 1.0)), ((1.0, 0.0), (0.0, 1.0)) ),\n"
        "  ( ((1.0, 0.0), (0.0, 1.0)), ((1.0, 0.0), (0.0, 1.0)) )\n}",
        name="four.md",
    )
    with pytest.raises(
        factorized.FactorizedError, match=r"B_f1: a transition tensor has two or three axes"
    ):
        factorized.load(four)
    matrix = variant(
        tmp_path,
        "D_f1={(0.6, 0.4)}",
        "D_f1={(0.6, 0.4)}\nE={\n  (0.5, 0.5, 0.0),\n  (0.5, 0.5, 0.0)\n}",
        name="e.md",
    )
    with pytest.raises(factorized.FactorizedError, match="E: a habit is a vector"):
        factorized.load(matrix)


def test_a_habit_binds_to_the_only_control_sort_or_to_the_one_of_its_suffix(tmp_path):
    one = variant(tmp_path, "D_f1={(0.6, 0.4)}", "D_f1={(0.6, 0.4)}\nE={(0.5, 0.25, 0.25)}")
    assert factorized.load(one).shape.parameter("E").axes == ("U",)
    named = variant(
        tmp_path,
        "D_ctx={(0.5, 0.5)}",
        "D_ctx={(0.5, 0.5)}\nE_loc={(0.25, 0.25, 0.25, 0.25)}",
        source=TMAZE,
        name="named.md",
    )
    assert factorized.load(named).shape.parameter("E_loc").axes == ("U_loc",)
    unclear = variant(
        tmp_path,
        "D_ctx={(0.5, 0.5)}",
        "D_ctx={(0.5, 0.5)}\nE={(0.5, 0.5)}",
        source=TMAZE,
        name="u.md",
    )
    with pytest.raises(factorized.FactorizedError, match="cannot tell which of the control sorts"):
        factorized.load(unclear)


# -- theories and predictions -----------------------------------------------------


def test_the_upstream_files_are_models_of_their_stochastic_theories():
    for path in findings.factorized_paths():
        bound = factorized.load(path)
        for _key, arithmetic in factorized.ARITHMETICS:
            result = factorized.verdict(bound, arithmetic)
            assert result["architecture_model"] and result["fixing_holds"], path.name
            assert result["stochastic_model"] and result["failing"] == [], path.name
            assert result["unpredicted"] == {}


def test_predictions_agree_with_sums_written_out_here():
    bound = factorized.load(POSTERIOR)
    a0, a1 = bound.tensors["A_m0"], bound.tensors["A_m1"]
    d0, d1 = bound.tensors["D_f0"], bound.tensors["D_f1"]
    q = lambda x: Fraction(repr(x))  # noqa: E731
    want0 = [
        sum(q(a0[o][s][t]) * q(d0[s]) * q(d1[t]) for s in range(4) for t in range(2))
        for o in range(3)
    ]
    want1 = [sum(q(a1[o][s]) * q(d0[s]) for s in range(4)) for o in range(2)]
    assert want0 == [Fraction(1, 4), Fraction(1, 4), Fraction(1, 2)]
    assert want1 == [Fraction(3, 10), Fraction(7, 10)]
    result = factorized.verdict(bound, decimal_rationals())
    assert result["predictions"]["A_m0"] == {
        "sort": "O_m0",
        "law": ["1/4", "1/4", "1/2"],
        "law_is_model": True,
    }
    assert result["predictions"]["A_m1"]["law"] == ["3/10", "7/10"]


def test_a_tensor_that_is_not_a_law_fails_its_named_sequent(tmp_path):
    path = variant(tmp_path, "D_f1={(0.6, 0.4)}", "D_f1={(0.6, 0.5)}")
    result = factorized.verdict(factorized.load(path), decimal_rationals())
    assert not result["stochastic_model"]
    assert result["failing"] == ["unit:D_f1"]
    assert result["architecture_model"] and result["fixing_holds"]
    # The prediction through A_m0 uses D_f1, so it is no longer a law; A_m1 does not.
    assert not result["predictions"]["A_m0"]["law_is_model"]
    assert result["predictions"]["A_m1"]["law_is_model"]


def test_a_likelihood_without_a_prior_has_no_prediction(tmp_path):
    path = variant(tmp_path, "D_f1={(0.6, 0.4)}", "")
    result = factorized.verdict(factorized.load(path), decimal_rationals())
    assert set(result["predictions"]) == {"A_m1"}
    assert "0 probability vectors over S_f1" in result["unpredicted"]["A_m0"]


def test_evaluation_of_states_its_requirements():
    bound = factorized.load(POSTERIOR)
    theories = GenerativeTheories(bound.shape, decimal_rationals())
    with pytest.raises(ShapeError, match="D_f0 is not a likelihood"):
        theories.evaluation_of("D_f0")
    with pytest.raises(ShapeError, match="C_m0 is not a likelihood"):
        theories.evaluation_of("C_m0")
    with pytest.raises(ShapeError, match="D_f1 is not a probability vector over S_f0"):
        theories.evaluation_of("A_m1", {"S_f0": "D_f1"})
    with pytest.raises(ShapeError, match="no index sort Q"):
        theories.outcome_laws_on("Q")
    with pytest.raises(ShapeError, match=r"\['S_f1'\] are not state axes of A_m1"):
        theories.evaluation_of("A_m1", {"S_f1": "D_f1"})
    with pytest.raises(ShapeError, match="the shape has no tensor Zzz"):
        theories.evaluation_of("A_m1", {"S_f0": "Zzz"})
    weights = Shape(
        {"O": 2, "S": 2},
        (Parameter("A", ("O", "S"), 0), Parameter("D", ("S",), 0), Parameter("W", ("S",), None)),
    )
    with pytest.raises(ShapeError, match="W is not a probability vector over S"):
        GenerativeTheories(weights, decimal_rationals()).evaluation_of("A", {"S": "W"})
    chosen = theories.evaluation_of("A_m1", {"S_f0": "D_f0"})
    assert chosen.operation("p") == theories.evaluation_of("A_m1").operation("p")
    assert theories.outcome_laws_on("O_m1").name == "OutcomeLaw(O_m1)"
    two = Shape(
        {"O": 2, "S": 2},
        (Parameter("A", ("O", "S"), 0), Parameter("D", ("S",), 0), Parameter("D2", ("S",), 0)),
    )
    with pytest.raises(ShapeError, match="2 probability vectors over S"):
        GenerativeTheories(two, decimal_rationals()).evaluation_of("A")


def test_the_single_factor_evaluation_is_the_term_written_out_here():
    theories = GenerativeTheories(shape_of(findings.COIN), decimal_rationals())
    o = Var("o", "O")
    s0, s1 = theories.index("S", 0), theories.index("S", 1)
    want = App(
        "add",
        (
            App("mul", (App("A", (o, s0)), App("D", (s0,)))),
            App("mul", (App("A", (o, s1)), App("D", (s1,)))),
        ),
    )
    assert theories.evaluation.operation("p") == ((o,), want)
    assert theories.outcome_laws.name == "OutcomeLaw"


def test_evaluation_names_the_tensor_d_even_beside_another_probability_vector():
    shape = Shape(
        {"O": 2, "S": 2},
        (Parameter("A", ("O", "S"), 0), Parameter("D", ("S",), 0), Parameter("P", ("S",), 0)),
    )
    _variables, term = GenerativeTheories(shape, decimal_rationals()).evaluation.operation("p")
    assert "op='D'" in str(term) and "op='P'" not in str(term)


def test_products_nest_from_the_left_and_the_sum_runs_in_row_major_order():
    shape = Shape(
        {"O": 1, "S_a": 2, "S_b": 3},
        (
            Parameter("A", ("O", "S_a", "S_b"), 0),
            Parameter("D_a", ("S_a",), 0),
            Parameter("D_b", ("S_b",), 0),
        ),
    )
    theories = GenerativeTheories(shape, float64())
    o = Var("o", "O")

    def summand(i, j):
        a, b = theories.index("S_a", i), theories.index("S_b", j)
        return App("mul", (App("mul", (App("A", (o, a, b)), App("D_a", (a,)))), App("D_b", (b,))))

    order = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]  # the last axis varies fastest
    want = summand(*order[0])
    for i, j in order[1:]:
        want = App("add", (want, summand(i, j)))
    assert theories.evaluation_of("A").operation("p") == ((o,), want)
    # Over floating point the order matters. These values make the left fold differ from
    # the fold in the opposite order, and the reduct must give the left fold.
    tensors = {
        "A": (((0.1, 0.2, 0.3), (0.4, 0.5, 0.6)),),
        "D_a": (0.3, 0.7),
        "D_b": (0.1, 0.2, 0.7),
    }
    products = [(tensors["A"][0][i][j] * tensors["D_a"][i]) * tensors["D_b"][j] for i, j in order]
    left = products[0]
    for value in products[1:]:
        left = left + value
    right = products[-1]
    for value in reversed(products[:-1]):
        right = value + right
    assert left != right
    law = theories.evaluation_of("A").reduct(theories.model(tensors))
    assert law.apply("p", (shape.indices("O")[0],)) == left


def test_ties_can_be_declared_on_factorized_tensors():
    bound = factorized.load(POSTERIOR)
    theories = GenerativeTheories(bound.shape, decimal_rationals())
    text = "B_f1[0,1] = B_f1[1,0] = 0.0\nD_f0[0] = D_f0[1] = D_f0[2] = D_f0[3]\npoint B_f1"
    theory = gnn_tying.model_theory(theories, text)
    # Two entries of B_f1 are fixed, and the four entries of D_f0 become one class.
    assert tying.dimension(theories, theory) == 95 - 2 - 3
    assert gnn_tying.satisfied(theories, text, bound.tensors) == (True, [])
    assert gnn_tying.satisfied(theories, "A_m1[0,0] = A_m1[1,0]", bound.tensors)[0] is False


def test_models_of_a_small_factorized_architecture_are_counted():
    shape = Shape(
        {"O": 2, "S_a": 2, "S_b": 1},
        (Parameter("A", ("O", "S_a", "S_b"), 0), Parameter("D_a", ("S_a",), 0)),
    )
    theories = GenerativeTheories(shape, exact(modular(2)))
    assignments = list(theories.enumerate_architecture())
    # 4 + 2 entries over two elements. A law on two points over Z/2 is (1, 0) or (0, 1).
    assert len(assignments) == 2**6
    assert sum(theories.model(t).is_model(theories.stochastic) for t in assignments) == 2**3


# -- the Markov mirror and the string diagram --------------------------------------


def test_reduct_markov_mirror_and_string_diagram_give_the_same_laws():
    total = 0
    for path in findings.factorized_paths():
        bound = factorized.load(path)
        mirrored = factorized.mirror(bound)
        assert set(mirrored) == set(bound.likelihoods)
        for entry in mirrored.values():
            assert entry["agree"] and entry["reduct"] == entry["markov"] == entry["diagram"]
            total += 1
    # Three files with two likelihoods each.
    assert total == 6
    posterior = factorized.mirror(factorized.load(POSTERIOR))
    # The diagram of A_m0 has a box for each of its two priors and one for the tensor.
    assert posterior["A_m0"]["boxes"] == 3 and posterior["A_m1"]["boxes"] == 2
    assert posterior["A_m0"]["markov"] == ["1/4", "1/4", "1/2"]


def test_the_diagram_value_agrees_with_sums_written_out_here():
    bound = factorized.load(TMAZE)
    diagram = diagrams.likelihood_diagram(bound.shape, "A_rew", ["D_loc", "D_ctx"])
    law = diagrams.evaluate_law(diagram, bound.tensors, bound.shape.sizes)
    q = lambda x: Fraction(repr(x))  # noqa: E731
    a, d_loc, d_ctx = bound.tensors["A_rew"], bound.tensors["D_loc"], bound.tensors["D_ctx"]
    want = [
        sum(q(a[o][s][c]) * q(d_loc[s]) * q(d_ctx[c]) for s in range(4) for c in range(2))
        for o in range(3)
    ]
    assert [law.get((o,), Fraction(0)) for o in range(3)] == want
    assert sum(want) == 1
    with pytest.raises(diagrams.DiagramError, match="A_rew has 2 state axes, not 1"):
        diagrams.likelihood_diagram(bound.shape, "A_rew", ["D_loc"])
    with pytest.raises(diagrams.DiagramError, match="D_ctx is not a vector over S_loc"):
        diagrams.likelihood_diagram(bound.shape, "A_rew", ["D_ctx", "D_loc"])


def test_a_model_that_is_not_stochastic_has_no_markov_mirror(tmp_path, capsys):
    path = variant(tmp_path, "D_f1={(0.6, 0.4)}", "D_f1={(0.6, 0.5)}")
    mirrored = factorized.mirror(factorized.load(path))
    # D_f1 sums to 11/10, so it is not a law and the mirror refuses it. The reduct and
    # the diagram still compute the same numbers, which are not a law either.
    assert isinstance(mirrored["A_m0"]["markov"], str) and not mirrored["A_m0"]["agree"]
    assert mirrored["A_m0"]["reduct"] == mirrored["A_m0"]["diagram"] == ["11/40", "11/40", "11/20"]
    assert mirrored["A_m1"]["agree"]
    assert cli.main(["factorized", str(path)]) == 0
    assert "A_m0: reduct 11/40, 11/40, 11/20; string diagram 11/40" in capsys.readouterr().out
    without = variant(tmp_path, "D_f1={(0.6, 0.4)}", "", name="without.md")
    assert set(factorized.mirror(factorized.load(without))) == {"A_m1"}


def test_the_one_step_diagram_has_the_marginals_written_out_here(tmp_path):
    for path in findings.factorized_paths():
        result = factorized.step(factorized.load(path))
        assert result["agree"], path.name
    bound = factorized.load(POSTERIOR)
    result = factorized.step(bound)
    # Two priors, two copies, two likelihoods and two transitions, plus the swaps that
    # route the copies; the action is an input because the file has no habit.
    assert result["inputs"] == ["U"] and result["assignments"] == 3
    assert result["outputs"] == ["O_m0", "O_m1", "S_f0", "S_f1"]
    diagram = diagrams.factorized_step_diagram(bound.shape, bound.roles)
    kernel = diagrams.evaluate(diagram, bound.tensors, bound.shape.sizes)
    q = lambda x: Fraction(repr(x))  # noqa: E731
    b, d = bound.tensors["B_f0"], bound.tensors["D_f0"]
    for action in range(3):
        want = [sum(q(b[n][s][action]) * q(d[s]) for s in range(4)) for n in range(4)]
        got = diagrams.marginal(kernel[(action,)], 2)
        assert [got.get((n,), Fraction(0)) for n in range(4)] == want
        assert sum(want) == 1
    # The goal factor has a two-axis identity transition, so its next state is its prior.
    goal = diagrams.marginal(kernel[(0,)], 3)
    assert [goal[(0,)], goal[(1,)]] == [Fraction(3, 5), Fraction(2, 5)]
    # With a habit the action wire starts from the habit and the diagram has no input.
    habit = variant(tmp_path, "D_f1={(0.6, 0.4)}", "D_f1={(0.6, 0.4)}\nE={(0.5, 0.25, 0.25)}")
    with_habit = factorized.step(factorized.load(habit))
    assert with_habit["inputs"] == [] and with_habit["assignments"] == 1 and with_habit["agree"]
    assert with_habit["boxes"] == result["boxes"] + 1
    # Without a prior for a state factor there is no diagram, and the record says why.
    without = variant(tmp_path, "D_f1={(0.6, 0.4)}", "", name="without.md")
    assert factorized.step(factorized.load(without)) == {
        "error": "the state factor S_f1 has 0 priors, not one"
    }
    lines = factorized.report_lines(factorized.record(without))
    assert "  no one-step diagram: the state factor S_f1 has 0 priors, not one" in lines


def test_a_state_factor_without_a_transition_is_passed_through():
    shape = Shape(
        {"O_a": 2, "S_a": 2, "S_b": 2},
        (
            Parameter("A_a", ("O_a", "S_a", "S_b"), 0),
            Parameter("D_a", ("S_a",), 0),
            Parameter("D_b", ("S_b",), 0),
        ),
    )
    roles = {"O_a": "outcome", "S_a": "state", "S_b": "state"}
    tensors = {
        "A_a": (((1.0, 0.5), (0.25, 0.0)), ((0.0, 0.5), (0.75, 1.0))),
        "D_a": (0.5, 0.5),
        "D_b": (0.25, 0.75),
    }
    diagram = diagrams.factorized_step_diagram(shape, roles)
    law = diagrams.evaluate_law(diagram, tensors, shape.sizes)
    # The joint law of the outcome and the two states: A(o, s, t) D_a(s) D_b(t).
    q = lambda x: Fraction(repr(x))  # noqa: E731
    for o in range(2):
        for s in range(2):
            for t in range(2):
                want = q(tensors["A_a"][o][s][t]) * q(tensors["D_a"][s]) * q(tensors["D_b"][t])
                assert law.get((o, s, t), Fraction(0)) == want
    reader = Shape(
        {"O_a": 2, "S_a": 2, "S_b": 2},
        (Parameter("A_a", ("O_a", "S_b", "S_a"), 0), *shape.parameters[1:]),
    )
    swapped = diagrams.factorized_step_diagram(reader, roles)
    # Read with its state axes exchanged, the likelihood needs the copies routed across.
    assert any(type(box).__name__ == "Swap" for box in swapped.boxes)
    crossed = diagrams.evaluate_law(swapped, tensors, shape.sizes)
    assert crossed[(0, 0, 1)] == q(tensors["A_a"][0][1][0]) * q(0.5) * q(0.75)
    extra = Shape({**shape.sizes, "U": 2}, (*shape.parameters, Parameter("A_x", ("O_a", "U"), 0)))
    with pytest.raises(diagrams.DiagramError, match="A_x reads U, which is not a state factor"):
        diagrams.factorized_step_diagram(extra, {**roles, "U": "action"})


def test_gnn_and_the_loader_read_the_same_tensors_for_every_declared_order():
    records = {(r["file"], r["tensor"]): r for r in findings.factorized_gnn_readings()}
    assert len(records) == 5 and not any(r["error"] for r in records.values())
    # Every transition tensor declares its axis order, and GNN reads the same tensor
    # the loader does.
    assert all(
        r["declared"] and r["same"] and r["gnn_stochastic"] is None for r in records.values()
    )
    # Written back, every tensor declares its order, and GNN reads what the loader read.
    assert all(r["exported_same"] for r in records.values())


# -- writing a factorized model back ----------------------------------------------


def test_every_factorized_model_is_written_validated_and_read_back():
    paths = findings.factorized_paths()
    assert findings.factorized_round_trip() == {
        "models": len(paths),
        "valid": len(paths),
        "equal": len(paths),
    }


def test_the_written_file_declares_what_the_reader_binds_by(tmp_path):
    bound = factorized.load(TMAZE)
    text = gnn_export.to_gnn_factorized("T Maze", bound.shape, bound.tensors, bound.roles)
    assert text == gnn_export.to_gnn_factorized("T Maze", bound.shape, bound.tensors, bound.roles)
    assert "s_loc[4,1,type=float]" in text and "u_ctx[1,1,type=int]" in text
    assert "A_rew[3,4,2,type=float]" in text and "B_ctx[2,2,1,type=float]" in text
    for line in ("s_loc>A_rew", "s_ctx>A_rew", "A_rew>o_rew", "u_loc>B_loc", "C_rew-o_rew"):
        assert f"\n{line}\n" in text
    # Two state sorts of sizes 4 and 2, two outcome sorts of sizes 4 and 3.
    assert "num_hidden_states: 8\n" in text and "num_obs: 12\n" in text
    # Each three-axis transition declares its order under the key of its suffix.
    assert "b_tensor_order_loc: next_state_previous_state_action\n" in text
    assert "b_tensor_order_ctx: next_state_previous_state_action\n" in text
    assert "## Tying" not in text
    path = tmp_path / "tmaze.md"
    path.write_text(text, encoding="utf-8")
    back = factorized.load(path)
    assert (back.shape, back.tensors, back.roles) == (bound.shape, bound.tensors, bound.roles)
    # The control sorts were index sorts of their own; written out, they are variables.
    assert {v.name for v in back.source.variables if v.role == "action"} == {"u_loc", "u_ctx"}


def test_a_moved_literal_is_written_action_last_and_reads_back_as_declared(tmp_path):
    bound = factorized.load(POSTERIOR)
    assert bound.readings == {"B_f0": factorized.ACTION_OUTER}
    path = tmp_path / "posterior.md"
    path.write_text(
        gnn_export.to_gnn_factorized(
            bound.source.name, bound.shape, bound.tensors, bound.roles, tying="point B_f1"
        ),
        encoding="utf-8",
    )
    back = factorized.load(path)
    assert back.readings == {"B_f0": factorized.DECLARED}
    assert back.tensors == bound.tensors
    assert back.source.tying == "point B_f1"


def test_the_factorized_exporter_refuses_what_would_not_read_back():
    bound = factorized.load(POSTERIOR)
    shape, tensors, roles = bound.shape, bound.tensors, bound.roles

    def export(shape=shape, tensors=tensors, roles=roles, **options):
        return gnn_export.to_gnn_factorized("M", shape, tensors, roles, **options)

    with pytest.raises(gnn_export.ExportError, match="every index sort needs a role"):
        export(roles={k: v for k, v in roles.items() if k != "U"})
    with pytest.raises(gnn_export.ExportError, match="unknown role 'time'"):
        export(roles={**roles, "U": "time"})
    with pytest.raises(gnn_export.ExportError, match="the state sort U must be S or begin with S_"):
        export(roles={**roles, "U": "state"})
    with pytest.raises(gnn_export.ExportError, match="no values were given for D_f1"):
        export(tensors={k: v for k, v in tensors.items() if k != "D_f1"})
    with pytest.raises(gnn_export.ExportError, match=r"D_f1 has dimensions \(3,\)"):
        export(tensors={**tensors, "D_f1": (0.5, 0.25, 0.25)})
    with pytest.raises(gnn_export.ExportError, match="D_f1: a tensor must be rectangular"):
        export(tensors={**tensors, "D_f1": ((0.5,), (0.25, 0.25))})
    with pytest.raises(gnn_export.ExportError, match=r"values were given for \['E_x'\]"):
        export(tensors={**tensors, "E_x": (1.0,)})
    with pytest.raises(gnn_export.ExportError, match="num_timesteps must be positive"):
        export(num_timesteps=0)
    with pytest.raises(gnn_export.ExportError, match="annotation line cannot start with ##"):
        export(annotation="## Footer")
    with pytest.raises(gnn_export.ExportError, match="the annotation is empty"):
        export(annotation="  ")
    with pytest.raises(gnn_export.ExportError, match="does not fit the model: the shape has no"):
        export(tying="Q[0] = Q[1]")

    def reshaped(*parameters):
        return Shape(dict(shape.sizes), parameters)

    swapped = reshaped(Parameter("A_m0", ("O_m0", "S_f1", "S_f0"), 0))
    with pytest.raises(gnn_export.ExportError, match="not the order of the state sorts"):
        export(shape=swapped, tensors={"A_m0": (((0.5,) * 4,) * 2,) * 3})
    cases = [
        (Parameter("W_x", ("S_f1",), 0), (0.5, 0.5), "W_x is not a tensor name"),
        (Parameter("A_x", ("O_m1",), 0), (0.5, 0.5), "A_x needs an outcome axis and a state axis"),
        (Parameter("B_x", ("S_f1", "O_m1"), 0), ((0.5,) * 2,) * 2, "two axes of one state sort"),
        (Parameter("C_x", ("S_f1",), None), (0.5, 0.5), "C_x has axes of roles"),
        (Parameter("D_x", ("O_m1",), 0), (0.5, 0.5), "D_x has axes of roles"),
        (Parameter("E_x", ("S_f1",), 0), (0.5, 0.5), "E_x has axes of roles"),
    ]
    for parameter, values, message in cases:
        with pytest.raises(gnn_export.ExportError, match=message):
            export(shape=reshaped(parameter), tensors={parameter.name: values})


def test_index_sorts_follow_the_order_of_declaration_and_such_a_file_is_written_back(tmp_path):
    assert list(factorized.load(POSTERIOR).shape.sizes) == ["S_f0", "S_f1", "O_m0", "O_m1", "U"]
    # A file that gives a prior before the likelihoods: the tensors are met in another
    # order than the variables are declared, and the sorts keep the declared order.
    text = POSTERIOR.read_text(encoding="utf-8")
    assert text.count("D_f1={(0.6, 0.4)}") == 1 and text.count("A_m0={") == 1
    text = text.replace("D_f1={(0.6, 0.4)}", "").replace("A_m0={", "D_f1={(0.6, 0.4)}\n\nA_m0={")
    path = tmp_path / "prior_first.md"
    path.write_text(text, encoding="utf-8")
    bound = factorized.load(path)
    assert [p.name for p in bound.shape.parameters][0] == "D_f1"
    assert list(bound.shape.sizes) == ["S_f0", "S_f1", "O_m0", "O_m1", "U"]
    assert findings.factorized_round_trip(tmp_path) == {"models": 1, "valid": 1, "equal": 1}


def test_axes_of_size_one_and_symbolic_declarations_keep_their_rank(tmp_path):
    # An outcome sort and a state sort of size one: the literal has leading and trailing
    # axes of length one, and none of them is a wrapper.
    shape = Shape(
        {"O_a": 1, "S_a": 2, "S_b": 1},
        (
            Parameter("A_a", ("O_a", "S_a", "S_b"), 0),
            Parameter("D_a", ("S_a",), 0),
            Parameter("D_b", ("S_b",), 0),
        ),
    )
    roles = {"O_a": "outcome", "S_a": "state", "S_b": "state"}
    tensors = {"A_a": (((1.0,), (1.0,)),), "D_a": (0.5, 0.5), "D_b": (1.0,)}
    text = gnn_export.to_gnn_factorized("Ones", shape, tensors, roles)
    assert "A_a[1,2,1,type=float]" in text
    path = tmp_path / "ones.md"
    path.write_text(text, encoding="utf-8")
    back = factorized.load(path)
    assert (back.shape, back.tensors, back.roles) == (shape, tensors, roles)
    # A declaration with a symbolic dimension states no rank, so nothing is unwrapped.
    symbolic = variant(tmp_path, "A_m1[2,4,type=float]", "A_m1[num_obs,4,type=float]")
    raw = gnn_io.load_factorized(symbolic)
    assert "A_m1" not in raw.declared_ranks and raw.declared_ranks["A_m0"] == 3
    assert factorized.bind(raw).tensors == factorized.load(POSTERIOR).tensors


def test_a_habit_over_a_control_no_transition_uses_is_written_and_read_back(tmp_path):
    shape = Shape(
        {"O_a": 2, "S_a": 2, "U_a": 3},
        (
            Parameter("A_a", ("O_a", "S_a"), 0),
            Parameter("D_a", ("S_a",), 0),
            Parameter("E_x", ("U_a",), 0),
        ),
    )
    roles = {"O_a": "outcome", "S_a": "state", "U_a": "action"}
    tensors = {"A_a": ((1.0, 0.5), (0.0, 0.5)), "D_a": (0.5, 0.5), "E_x": (0.5, 0.25, 0.25)}
    path = tmp_path / "habit_only.md"
    path.write_text(gnn_export.to_gnn_factorized("H", shape, tensors, roles), encoding="utf-8")
    back = factorized.load(path)
    assert (back.shape, back.tensors, back.roles) == (shape, tensors, roles)


def test_shapes_a_reader_would_change_are_refused():
    sizes = {"O_a": 2, "S_a": 2, "S_b": 2, "U_a": 2}
    roles = {"O_a": "outcome", "S_a": "state", "S_b": "state", "U_a": "action"}
    vector, matrix = (0.5, 0.5), ((0.5, 0.5), (0.5, 0.5))

    def export(sizes, roles, *parameters, values):
        return gnn_export.to_gnn_factorized("M", Shape(sizes, parameters), values, roles)

    used = {"S_a": 2}
    with pytest.raises(gnn_export.ExportError, match="the shape has no tensors"):
        export(used, {"S_a": "state"}, values={})
    with pytest.raises(gnn_export.ExportError, match=r"no tensor is indexed by \['S_b'\]"):
        export(
            {"S_a": 2, "S_b": 2},
            {"S_a": "state", "S_b": "state"},
            Parameter("D_a", ("S_a",), 0),
            values={"D_a": vector},
        )
    with pytest.raises(gnn_export.ExportError, match="D_a has law axis None"):
        export(used, {"S_a": "state"}, Parameter("D_a", ("S_a",), None), values={"D_a": vector})
    with pytest.raises(gnn_export.ExportError, match="C_a has law axis 0"):
        export(
            {"O_a": 2}, {"O_a": "outcome"}, Parameter("C_a", ("O_a",), 0), values={"C_a": vector}
        )
    with pytest.raises(gnn_export.ExportError, match="habits are read last"):
        export(
            {"S_a": 2, "U_a": 2},
            {"S_a": "state", "U_a": "action"},
            Parameter("E_a", ("U_a",), 0),
            Parameter("D_a", ("S_a",), 0),
            values={"E_a": vector, "D_a": vector},
        )
    with pytest.raises(
        gnn_export.ExportError, match=r"A_a has axes of roles \('outcome', 'action'\)"
    ):
        export(
            {"O_a": 2, "U_a": 2},
            {"O_a": "outcome", "U_a": "action"},
            Parameter("A_a", ("O_a", "U_a"), 0),
            values={"A_a": matrix},
        )
    plain = {"O": 2, "S_a": 2, "S": 2}
    with pytest.raises(gnn_export.ExportError, match="GNN reads a plain A as a matrix"):
        export(
            plain,
            {"O": "outcome", "S_a": "state", "S": "state"},
            Parameter("A", ("O", "S_a", "S"), 0),
            values={"A": (matrix, matrix)},
        )
    with pytest.raises(gnn_export.ExportError, match="D_a: cannot write True"):
        export(used, {"S_a": "state"}, Parameter("D_a", ("S_a",), 0), values={"D_a": (True, 0.5)})
    assert sizes and roles


def test_a_tensor_whose_suffix_names_another_variable_is_refused():
    # A reader binds D_b to the state variable s_b by its suffix. Written over S_a, the
    # file would read back with the two priors exchanged and no error.
    sizes = {"O_a": 2, "S_a": 2, "S_b": 2, "U_a": 2, "U_b": 2}
    roles = {"O_a": "outcome", "S_a": "state", "S_b": "state", "U_a": "action", "U_b": "action"}
    vector, matrix = (0.5, 0.5), ((0.5, 0.5), (0.5, 0.5))
    cube = (matrix, matrix)

    def export(*parameters, values):
        shape = Shape(sizes, parameters)
        return gnn_export.to_gnn_factorized("M", shape, values, roles)

    with pytest.raises(gnn_export.ExportError, match="D_b is indexed by S_a, but its suffix"):
        export(Parameter("D_b", ("S_a",), 0), values={"D_b": vector})
    with pytest.raises(gnn_export.ExportError, match="B_b is indexed by S_a, but its suffix"):
        export(Parameter("B_b", ("S_a", "S_a"), 0), values={"B_b": matrix})
    with pytest.raises(gnn_export.ExportError, match="E_b is indexed by U_a, but its suffix"):
        export(Parameter("E_b", ("U_a",), 0), values={"E_b": vector})
    with pytest.raises(gnn_export.ExportError, match="could not tell which of the control sorts"):
        export(Parameter("E", ("U_a",), 0), values={"E": vector})
    two = {"O_a": 2, "S_x": 2, "U_a": 2, "U_b": 2}
    two_roles = {"O_a": "outcome", "S_x": "state", "U_a": "action", "U_b": "action"}
    shape = Shape(two, (Parameter("B_x", ("S_x", "S_x", "U_a"), 0), Parameter("E_x", ("U_b",), 0)))
    with pytest.raises(gnn_export.ExportError, match="the control sort U_a of B_x"):
        gnn_export.to_gnn_factorized("M", shape, {"B_x": cube, "E_x": vector}, two_roles)


def test_a_habit_named_after_its_transition_is_written_and_read_back(tmp_path):
    sizes = {"O_a": 2, "S_x": 2, "U_a": 3, "U_b": 2}
    roles = {"O_a": "outcome", "S_x": "state", "U_a": "action", "U_b": "action"}
    shape = Shape(
        sizes,
        (
            Parameter("A_a", ("O_a", "S_x"), 0),
            Parameter("B_x", ("S_x", "S_x", "U_a"), 0),
            Parameter("D_x", ("S_x",), 0),
            Parameter("E_x", ("U_a",), 0),
            Parameter("E_b", ("U_b",), 0),
        ),
    )
    column = ((0.5, 0.25, 0.0), (0.5, 0.75, 1.0))
    tensors = {
        "A_a": ((1.0, 0.5), (0.0, 0.5)),
        "B_x": ((column[0], column[0]), (column[1], column[1])),
        "D_x": (0.5, 0.5),
        "E_x": (0.5, 0.25, 0.25),
        "E_b": (0.5, 0.5),
    }
    path = tmp_path / "habit.md"
    path.write_text(gnn_export.to_gnn_factorized("Habit", shape, tensors, roles), "utf-8")
    back = factorized.load(path)
    assert (back.shape, back.tensors, back.roles) == (shape, tensors, roles)


def test_a_static_model_with_a_habit_is_written_and_read_back(tmp_path):
    shape = Shape(
        {"O_a": 2, "S_a": 2, "S_b": 2, "U_a": 3},
        (
            Parameter("A_a", ("O_a", "S_a", "S_b"), 0),
            Parameter("D_a", ("S_a",), 0),
            Parameter("D_b", ("S_b",), 0),
            Parameter("E_a", ("U_a",), 0),
        ),
    )
    roles = {"O_a": "outcome", "S_a": "state", "S_b": "state", "U_a": "action"}
    tensors = {
        "A_a": (((1.0, 0.5), (0.25, 0.0)), ((0.0, 0.5), (0.75, 1.0))),
        "D_a": (0.5, 0.5),
        "D_b": (0.25, 0.75),
        "E_a": (0.5, 0.25, 0.25),
    }
    text = gnn_export.to_gnn_factorized("Static", shape, tensors, roles)
    assert "\nStatic\n" in text.split("## Time")[1] and "num_actions: 3" in text
    path = tmp_path / "static.md"
    path.write_text(text, encoding="utf-8")
    back = factorized.load(path)
    assert (back.shape, back.tensors, back.roles) == (shape, tensors, roles)
    # Two equal-sized state factors: the axes are told apart by name, not by size.
    assert back.shape.parameter("A_a").axes == ("O_a", "S_a", "S_b")


def test_a_wrapped_likelihood_literal_is_unwrapped_to_its_declared_rank(tmp_path):
    path = variant(
        tmp_path,
        "A_m1={\n  (0.9, 0.1, 0.1, 0.1),\n  (0.1, 0.9, 0.9, 0.9)\n}",
        "A_m1={\n  ( (0.9, 0.1, 0.1, 0.1), (0.1, 0.9, 0.9, 0.9) )\n}",
    )
    assert factorized.load(path).tensors["A_m1"] == factorized.load(POSTERIOR).tensors["A_m1"]


def test_the_export_command_writes_both_layouts(tmp_path, capsys):
    target = tmp_path / "out.md"
    assert cli.main(["export", str(TMAZE), "--output", str(target)]) == 0
    assert "shape and tensors read back equal" in capsys.readouterr().out
    assert factorized.load(target).tensors == factorized.load(TMAZE).tensors
    # A file with parameters that are not tensors: the command says they are not written.
    extra = variant(tmp_path, "C_m1={(0.5, 0.5)}", "C_m1={(0.5, 0.5)}\ngamma={(2.0)}")
    assert cli.main(["export", str(extra), "--output", str(tmp_path / "extra.md")]) == 0
    assert "not written, because they are not tensors of the model: gamma" in (
        capsys.readouterr().out
    )


# -- records, variables and the command line --------------------------------------


def test_records_report_shapes_readings_and_the_other_reading():
    records = {r["file"]: r for r in findings.factorized_records()}
    posterior, tmaze = records["factorized_posterior.md"], records["tmaze_epistemic.md"]
    assert posterior["state_factors"] == ["S_f0", "S_f1"]
    assert posterior["modalities"] == ["O_m0", "O_m1"]
    assert posterior["controls"] == ["U"]
    assert posterior["readings"] == {"B_f0": "action-outer"}
    assert posterior["action_outer_stochastic"] == {}
    assert posterior["entries"] == 95 and posterior["ties_hold"]
    assert tmaze["controls"] == ["U_loc", "U_ctx"]
    # Read one matrix per action, the cubic B_loc of the T-maze is not column-stochastic.
    assert tmaze["action_outer_stochastic"] == {"B_loc": False}
    assert json.dumps(records)  # every record is plain data
    assert factorized.sizes_text({"S_f0": 4, "S_f1": 2}) == "S_f0: 4, S_f1: 2"


def test_manuscript_variables_are_built_from_the_records():
    records = findings.factorized_records()
    values = build.factorized_variables(records)
    assert values["FACTORIZED_MIRROR_PREDICTIONS"] == values["FACTORIZED_MIRROR_AGREE"] == "6"
    assert values["FACTORIZED_STEP_DIAGRAMS"] == values["FACTORIZED_STEP_AGREE"] == "3"
    assert values["FACTORIZED_CONFORM_FILES"] == "2"
    # factorized_posterior groups two sources into one Connections edge, which
    # FEP_Formal's Connection cannot express, so only the other two files are well formed.
    assert values["FACTORIZED_WELLFORMED_FILES"] == "2"
    assert values["FACTORIZED_POSTERIOR_CASES"] == "20"
    assert values["FACTORIZED_POSTERIOR_DEFINED"] == "15"
    assert values["FACTORIZED_POSTERIOR_UNDEFINED"] == "5"
    assert values["FACTORIZED_CONFORM_TENSORS"] == values["FACTORIZED_CONFORM_PARAMETERIZED"]
    assert values["FACTORIZED_CONFORM_TENSORS"] == "18"
    assert values["FACTORIZED_CONFORM_DECLARED"] == "18"
    assert values["FACTORIZED_CONFORM_MISMATCHES"] == "none"
    assert values["FACTORIZED_JOINT_FIELDS"] == values["FACTORIZED_JOINT_HOLDING"] == "9"
    assert values["FACTORIZED_JOINT_HABITS"] == "0"
    assert values["FACTORIZED_JOINT_LARGEST"] == "2304"
    assert values["FACTORIZED_COUNT"] == "3"
    assert values["FACTORIZED_STOCHASTIC_COUNT"] == "3"
    assert values["FACTORIZED_ROWS"].count("\n") == 2
    # Two agents, each with A (4 by 4), B (4 by 4 by 3), C (4) and D (4): 2 * 72 entries.
    assert "| multi agent coordination | 2 | 2 | 8 | 144 |" in values["FACTORIZED_ROWS"]
    assert "| factorized posterior | 2 | 2 | 8 | 95 | 31 | yes | yes |" in values["FACTORIZED_ROWS"]
    assert (
        "| `factorized_posterior` | `A_m1` | $3/10$, $7/10$ | yes |"
        in values["FACTORIZED_LAW_ROWS"]
    )
    assert "$1$, $0$, $0$, $0$" in values["FACTORIZED_LAW_ROWS"]
    assert values["FACTORIZED_MOVED"] == (
        "`B_f0` of `factorized_posterior`, `B_agent1` of `multi_agent_coordination`, "
        "`B_agent2` of `multi_agent_coordination`"
    )
    assert values["FACTORIZED_REFUTED_READINGS"] == "`B_loc` of `tmaze_epistemic`"
    with pytest.raises(build.BuildError, match="no factorized model"):
        build.factorized_variables([])


def test_the_build_refuses_a_record_with_a_likelihood_it_cannot_predict(tmp_path):
    path = variant(tmp_path, "D_f1={(0.6, 0.4)}", "")
    with pytest.raises(build.BuildError, match=r"without a prediction \(\['A_m0'\]\)"):
        build.factorized_variables([factorized.record(path)])


def test_report_lines_leave_nothing_out(tmp_path):
    tied = variant(
        tmp_path,
        "## Footer",
        "## Tying\nD_f1[0] = D_f1[1]\n\n## Footer",
        source=gnn_io.MODELS / "precision_weighted.md",
    )
    # precision_weighted has only plain tensors and no D_f1, so the declaration is refused.
    with pytest.raises(tying.TyingError, match="no tensor D_f1"):
        factorized.record(tied)
    broken = variant(
        tmp_path,
        "## Footer",
        "## Tying\nD[0] = D[1] = 0.0\n\n## Footer",
        source=gnn_io.MODELS / "precision_weighted.md",
        name="broken.md",
    )
    lines = factorized.report_lines(factorized.record(broken))
    assert any("parameters that are not tensors: " in line for line in lines)
    assert lines[-1] == "  the tensors do NOT satisfy the file's Tying section"


def test_the_build_refuses_a_file_that_fails_its_own_entry_sequents():
    # Every literal an arithmetic can read satisfies its own entry sequents, so no file
    # produces this refusal. It is exercised on a record whose verdict is changed here.
    record = json.loads(json.dumps(findings.factorized_records()[0]))
    record["verdicts"]["rationals"]["fixing_holds"] = False
    with pytest.raises(build.BuildError, match="does not satisfy its own entry sequents"):
        build.factorized_variables([record])


def test_the_command_line_reports_factorized_models(tmp_path, capsys):
    assert cli.main(["factorized"]) == 0
    printed = capsys.readouterr().out
    assert "B_f0[S_f0, S_f0, U] read action-outer" in printed
    assert "prediction through A_m1: 3/10, 7/10 (a law)" in printed
    assert "B_loc read action-outer: stochastic theory fails" in printed
    assert cli.main(["factorized", str(POSTERIOR), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["entries"] == 95
    bad = variant(tmp_path, "D_f1={(0.6, 0.4)}", "D_f1={(0.6, 0.5)}")
    assert cli.main(["factorized", str(bad)]) == 0
    printed = capsys.readouterr().out
    assert "stochastic theory over rationals: fails unit:D_f1" in printed
    # 0.6 + 0.5 is not one, so the prediction that uses D_f1 is not a law.
    assert "prediction through A_m0: 11/40, 11/40, 11/20 (NOT a law)" in printed
    without = variant(tmp_path, "D_f1={(0.6, 0.4)}", "", name="without.md")
    assert cli.main(["factorized", str(without)]) == 0
    assert "no prediction through A_m0: the shape has 0 probability vectors" in (
        capsys.readouterr().out
    )
    unbound = variant(tmp_path, "s_f0>A_m1\n", "", name="unbound.md")
    assert cli.main(["factorized", str(unbound)]) == 2
    assert "A_m1: has 1 state axes" in capsys.readouterr().err


def test_the_theory_command_reads_both_layouts(capsys):
    assert cli.main(["theory", str(POSTERIOR), "--limit", "1"]) == 0
    assert "unit(A_m0(" in capsys.readouterr().out
    assert cli.main(["theory", str(POSTERIOR), "--level", "fixed", "--limit", "1"]) == 0
    assert "fix (95)" in capsys.readouterr().out
    assert cli.main(["theory", "markov_chain", "--limit", "1"]) == 0
    assert "Stoch{'O': 3, 'S': 3}" in capsys.readouterr().out


def test_the_joint_payload_of_each_file_meets_the_payload_fields_it_forms(tmp_path):
    for path in findings.factorized_paths():
        joint = factorized.joint_conformance(factorized.load(path))
        assert joint["stochastic"] and joint["implied"], path.name
        assert {k: v["formed"] for k, v in joint["fields"].items()} == {
            "A": True,
            "B": True,
            "D": True,
            "E": False,
        }
        assert all(joint["fields"][k]["holds"] for k in "ABD")
        assert joint["fields"]["E"]["reason"].startswith("no habit for ")
        assert joint["not_reported"][0] == "cPayload" and "docWellFormed" in joint["not_reported"]
        assert joint["not_applicable"] == ["declA", "declB", "declC", "declD", "declE"]
        assert joint["fields"]["E"]["declared"] == 0
    bound = factorized.load(POSTERIOR)
    joint = factorized.joint_conformance(bound)
    # Four locations and two goals, three and two outcomes, three actions.
    assert joint["sizes"] == {"state": 8, "outcome": 6, "policy": 3}
    assert joint["fields"]["A"]["entries"] == 48 and joint["fields"]["B"]["entries"] == 192
    # A column of the joint likelihood, written out: the product of the two likelihoods
    # at one joint state, summed over both outcomes.
    q = lambda x: Fraction(repr(x))  # noqa: E731
    a0, a1 = bound.tensors["A_m0"], bound.tensors["A_m1"]
    total = sum(q(a0[i][1][0]) * q(a1[j][1]) for i in range(3) for j in range(2))
    assert total == 1
    # With a habit for the only control the habit field is formed and holds.
    habit = variant(tmp_path, "D_f1={(0.6, 0.4)}", "D_f1={(0.6, 0.4)}\nE={(0.5, 0.25, 0.25)}")
    with_habit = factorized.joint_conformance(factorized.load(habit))
    assert with_habit["fields"]["E"] == {
        "formed": True,
        "holds": True,
        "entries": 3,
        "declared": 1,
    }
    assert with_habit["formed"] == with_habit["holding"] == 4
    # A habit that is not a law fails the field, and the model is then not stochastic.
    skewed = variant(
        tmp_path, "D_f1={(0.6, 0.4)}", "D_f1={(0.6, 0.4)}\nE={(0.5, 0.5, 0.5)}", name="skew.md"
    )
    failing = factorized.joint_conformance(factorized.load(skewed))
    assert failing["fields"]["E"]["holds"] is False and not failing["stochastic"]
    assert failing["implied"]


def test_a_joint_payload_can_hold_when_the_factors_are_not_laws():
    # The converse of the Lean statement fails: priors with totals two and one half have
    # a product that is a law, and neither is a law.
    bound = factorized.load(POSTERIOR)
    doubled = tuple(2 * x for x in bound.tensors["D_f0"])
    halved = tuple(x / 2 for x in bound.tensors["D_f1"])
    assert halved == (0.3, 0.2)
    scaled = replace(bound, tensors={**bound.tensors, "D_f0": doubled, "D_f1": halved})
    joint = factorized.joint_conformance(scaled)
    assert not joint["stochastic"]
    assert joint["fields"]["D"] == {"formed": True, "holds": True, "entries": 8}
    assert joint["implied"]
    # vectorLaw_pi_iff's converse: rescaling by constants whose product is 1 (here 1 / 2
    # and 2) recovers laws from factors that are not laws.
    rescaled_d_f0 = tuple(x / 2 for x in doubled)
    rescaled_d_f1 = tuple(x * 2 for x in halved)
    assert rescaled_d_f0 == bound.tensors["D_f0"]
    assert rescaled_d_f1 == bound.tensors["D_f1"]
    assert sum(rescaled_d_f0) == 1
    assert sum(rescaled_d_f1) == 1


def test_a_joint_payload_that_is_too_large_or_incomplete_is_not_formed(tmp_path):
    bound = factorized.load(POSTERIOR)
    small = factorized.joint_conformance(bound, limit=10)
    assert small["fields"]["A"] == {"formed": False, "reason": "48 entries exceed the limit 10"}
    assert small["fields"]["D"]["formed"] and small["formed"] == 1
    without = variant(tmp_path, "D_f1={(0.6, 0.4)}", "", name="without.md")
    joint = factorized.joint_conformance(factorized.load(without))
    assert joint["fields"]["D"] == {"formed": False, "reason": "no prior for S_f1"}


def test_the_description_of_a_bound_file_is_what_the_lean_structure_holds(tmp_path):
    described = factorized.description(factorized.load(POSTERIOR))
    assert described["file"] == "factorized_posterior"
    assert [
        (f["sort"], f["size"], f["control"], f["control_size"], f["habit"])
        for f in described["factors"]
    ] == [("S_f0", 4, "U", 3, False), ("S_f1", 2, None, 1, False)]
    assert [
        (a["tensor"], a["outcome"], a["size"], a["reads"]) for a in described["likelihoods"]
    ] == [
        ("A_m0", "O_m0", 3, [True, True]),
        ("A_m1", "O_m1", 2, [True, False]),
    ]
    habit = variant(tmp_path, "D_f1={(0.6, 0.4)}", "D_f1={(0.6, 0.4)}\nE={(0.5, 0.25, 0.25)}")
    with_habit = factorized.description(factorized.load(habit))
    assert [f["habit"] for f in with_habit["factors"]] == [True, False]
    without = variant(tmp_path, "D_f1={(0.6, 0.4)}", "", name="without.md")
    with pytest.raises(factorized.FactorizedError, match="one prior for S_f1, and the file has 0"):
        factorized.description(factorized.load(without))


def test_lawful_tensor_by_tensor_is_being_a_model_of_the_stochastic_theory(tmp_path):
    # The Lean theorem model_payload_iff says the two agree; here they are computed apart.
    def both(bound):
        stochastic = factorized.verdict(bound, decimal_rationals())["stochastic_model"]
        return factorized.lawful(bound), bool(stochastic)

    for path in findings.factorized_paths():
        assert both(factorized.load(path)) == (True, True), path.name
    bound = factorized.load(POSTERIOR)
    doubled = tuple(2 * x for x in bound.tensors["D_f0"])
    assert both(replace(bound, tensors={**bound.tensors, "D_f0": doubled})) == (False, False)
    skewed = variant(
        tmp_path, "D_f1={(0.6, 0.4)}", "D_f1={(0.6, 0.4)}\nE={(0.5, 0.5, 0.5)}", name="skew.md"
    )
    assert both(factorized.load(skewed)) == (False, False)
    habit = variant(tmp_path, "D_f1={(0.6, 0.4)}", "D_f1={(0.6, 0.4)}\nE={(0.5, 0.25, 0.25)}")
    assert both(factorized.load(habit)) == (True, True)
    # A likelihood column that is not a law, at one state of the factors the tensor reads.
    a1 = [list(row) for row in bound.tensors["A_m1"]]
    a1[0][2] = a1[0][2] + 0.5
    broken = replace(bound, tensors={**bound.tensors, "A_m1": tuple(tuple(r) for r in a1)})
    assert both(broken) == (False, False)


def test_two_habits_on_one_control_have_no_description(tmp_path):
    for first, second in (
        ("(0.5, 0.5, 0.5)", "(0.5, 0.25, 0.25)"),
        ("(0.5, 0.25, 0.25)", "(1, 1, 1)"),
    ):
        path = variant(
            tmp_path,
            "D_f1={(0.6, 0.4)}",
            f"D_f1={{(0.6, 0.4)}}\nE={{{first}}}\nE_x={{{second}}}",
            name=f"two{len(first)}.md",
        )
        bound = factorized.load(path)
        assert not factorized.verdict(bound, decimal_rationals())["stochastic_model"]
        with pytest.raises(factorized.FactorizedError, match="one habit for U, and the file has"):
            factorized.lawful(bound)


def test_the_conformance_report_compares_declarations_with_the_description(tmp_path):
    report = factorized.conformance(factorized.load(POSTERIOR))
    # Every tensor is declared with the dimensions the description expects.
    assert report["lawful"]
    assert report["tensors"]["D_f0"] == {
        "declared": [4],
        "expected": [4],
        "declared_as_expected": True,
        "parameterized": True,
        "ontology_term": report["tensors"]["D_f0"]["ontology_term"],
        "annotated": True,
    }
    assert report["tensors"]["A_m0"]["expected"] == [3, 4, 2]
    assert report["tensors"]["B_f0"]["expected"] == [4, 4, 3]
    assert report["tensors"]["B_f1"]["expected"] == [2, 2]
    assert report["declared_as_expected"] == 6 and report["parameterized"] == 6
    # Option C: factorized_posterior omits B_f0 and B_f1 ontology annotations.
    assert report["annotated"] == 4
    assert not report["tensors"]["B_f0"]["annotated"]
    assert not report["tensors"]["B_f1"]["annotated"]
    # The file's Connections section groups two sources into one edge, for A_m0 and
    # B_f0, which FEP_Formal's Connection has no concept of (its src is one String), so
    # the document is not well formed even though every tensor matches.
    assert not report["well_formed"] and not report["holds"]
    assert report["well_formed_problems"] == [
        "connection source '(s_f0, u)' is not a valid name",
        "connection source '(s_f0, s_f1)' is not a valid name",
        "connection endpoint '(s_f0, u)' is not a declared variable",
        "connection endpoint '(s_f0, s_f1)' is not a declared variable",
    ]
    for path in findings.factorized_paths():
        other = factorized.conformance(factorized.load(path))
        assert other["lawful"] and other["declared_as_expected"] == len(other["tensors"])
    # Declaring a prior as a column vector instead of a bare vector contradicts the
    # description.
    mismatched = variant(tmp_path, "D_f1[2,type=float]", "D_f1[2,1,type=float]")
    assert not factorized.conformance(factorized.load(mismatched))["holds"]
    # A habit is named by the predicate only when the file has one.
    habit = variant(
        tmp_path, "D_f1={(0.6, 0.4)}", "D_f1={(0.6, 0.4)}\nE={(0.5, 0.25, 0.25)}", name="h.md"
    )
    with_habit = factorized.conformance(factorized.load(habit))
    assert with_habit["tensors"]["E"]["expected"] == [3]
    assert with_habit["tensors"]["E"]["declared"] is None and not with_habit["holds"]
    lines = factorized.report_lines(factorized.record(POSTERIOR))
    assert any(
        line.startswith("  factorized conformance:") and "not well formed" in line for line in lines
    )


def test_a_file_without_a_description_is_recorded_with_the_reason(tmp_path):
    without = variant(tmp_path, "D_f1={(0.6, 0.4)}", "", name="without.md")
    item = factorized.record(without)
    assert item["conformance"] == {
        "error": "the description needs one prior for S_f1, and the file has 0",
        "holds": False,
        "tensors": {},
    }
    lines = factorized.report_lines(item)
    assert any(line.startswith("  no factorized conformance report: ") for line in lines)
    assert not any(line.startswith("  factorized conformance:") for line in lines)
    # The build stops on such a record. This file is refused earlier for its missing
    # prediction, so the guard is reached with the reason carried by a complete record.
    carried = {**factorized.record(POSTERIOR), "conformance": item["conformance"]}
    with pytest.raises(build.BuildError, match="has no description to conform to"):
        build.factorized_variables([carried])


def test_a_declared_tensor_without_a_value_is_reported_as_not_parameterized(tmp_path):
    source = POSTERIOR.read_text()
    start = source.index("A_m1={")
    end = source.index("\n\n", start)
    path = tmp_path / "unvalued.md"
    path.write_text(source[:start] + source[end + 2 :])
    bound = factorized.load(path)
    assert bound.source.unparameterized == {"A_m1": (2, 4)}
    report = factorized.conformance(bound)
    assert report["tensors"]["A_m1"] == {
        "declared": [2, 4],
        "expected": None,
        "declared_as_expected": False,
        "parameterized": False,
        "ontology_term": report["tensors"]["A_m1"]["ontology_term"],
        "annotated": True,
    }
    assert not report["holds"] and report["parameterized"] == len(report["tensors"]) - 1
    assert report["by_construction"] == ["axesRead", "noAction", "positive"]
    lines = factorized.report_lines(factorized.record(path))
    assert any("A_m1 declared [2, 4], not parameterized" in line for line in lines)
    assert factorized.load(POSTERIOR).source.unparameterized == {}


def test_the_posteriors_of_the_example_files_are_laws_with_lawful_marginals(tmp_path):
    report = factorized.posteriors(factorized.load(POSTERIOR))
    assert (report["cases"], report["defined"], report["sound"]) == (5, 5, 5)
    assert (report["single_fails"], report["inconsistent"]) == (0, 0)
    # The second likelihood reads the location only, so its posterior has one marginal.
    assert set(report["marginals"]["A_m1"]["0"]) == {"S_f0"}
    assert set(report["marginals"]["A_m0"]["0"]) == {"S_f0", "S_f1"}
    for name, by_outcome in report["marginals"].items():
        for marginals in by_outcome.values():
            for values in marginals.values():
                assert sum(Fraction(v) for v in values) == 1, name
    # In the T-maze the prior puts the agent at the center, so only the outcomes that
    # the center produces have evidence: one location and one reward observation.
    tmaze = next(p for p in findings.factorized_paths() if p.stem == "tmaze_epistemic")
    maze = factorized.posteriors(factorized.load(tmaze))
    assert (maze["cases"], maze["defined"], maze["sound"]) == (7, 2, 2)
    # Every one of the five undefined outcomes is the "every" case: non-negative masses
    # force single-valuedness to fail, never the inconsistent "none" case.
    assert (maze["single_fails"], maze["inconsistent"]) == (5, 0)
    assert maze["marginals"]["A_rew"]["0"]["S_ctx"] == ["1/2", "1/2"]
    # A likelihood without a prior for a state factor is skipped with the reason.
    without = variant(tmp_path, "D_f1={(0.6, 0.4)}", "", name="without.md")
    skipped = factorized.posteriors(factorized.load(without))
    assert list(skipped["skipped"]) == ["A_m0"] and "A_m1" in skipped["marginals"]
    lines = factorized.report_lines(factorized.record(POSTERIOR))
    assert any("posteriors: 5 of 5 outcomes" in line for line in lines)


def test_the_build_stops_when_a_file_posterior_fails_its_checks():
    item = factorized.record(POSTERIOR)
    assert build.factorized_variables([item])["FACTORIZED_POSTERIOR_DEFINED"] == "5"
    failing = {**item, "posteriors": {**item["posteriors"], "sound": 4}}
    with pytest.raises(build.BuildError, match="fails its checks"):
        build.factorized_variables([failing])


def test_missing_ontology_annotation_fails_factorized_conformance(tmp_path):
    multi = next(p for p in findings.factorized_paths() if p.name == "multi_agent_coordination.md")
    base_report = factorized.conformance(factorized.load(multi))
    assert base_report["holds"] and base_report["annotated"] == len(base_report["tensors"])

    source = multi.read_text(encoding="utf-8")
    target_line = "A_agent1=LikelihoodMatrix\n"
    assert target_line in source
    stripped = tmp_path / "missing_onto.md"
    stripped.write_text(source.replace(target_line, "", 1), encoding="utf-8")

    bound = factorized.load(stripped)
    report = factorized.conformance(bound)
    assert report["well_formed"] and report["lawful"]
    assert report["annotated"] == len(report["tensors"]) - 1
    assert not report["tensors"]["A_agent1"]["annotated"]
    assert not report["holds"]
    lines = factorized.report_lines(factorized.record(stripped))
    assert any("missing ontology annotation: A_agent1" in line for line in lines)


def test_reader_and_numerical_canonicalization_share_per_factor_axis_aliases(tmp_path):
    path = variant(
        tmp_path,
        "b_tensor_order_f0: action_previous_state_next_state",
        "b_tensor_order: next_state_previous_state_action\n"
        "transition_tensor_order_f0: actions_previous_next",
        name="axis-alias.md",
    )
    parsed = gnn_io.load_factorized(path)
    assert parsed.orders["B_f0"] == "action_previous_state_next_state"
    assert factorized.load(path).tensors == factorized.load(POSTERIOR).tensors
    from categorical_gnn.gnn_canonical import factorized_transition_readings

    assert factorized_transition_readings(path) == factorized_transition_readings(POSTERIOR)
