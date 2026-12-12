"""Writing tensors and theories back out as GNN files and JSON documents."""

import json
from fractions import Fraction as F
from itertools import product

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from categorical_gnn import gnn_export
from categorical_gnn.arithmetic import OVERFLOW, decimal_rationals, float64, grid
from categorical_gnn.generative import (
    GenerativeTheories,
    ShapeError,
    dimensions,
    exact,
    shape_of,
)
from categorical_gnn.gnn_canonical import canonical_report, validate_gnn
from categorical_gnn.gnn_export import (
    B_ORDER,
    B_ORDERS,
    ExportError,
    default_connections,
    default_ontology,
    export_models,
    format_number,
    from_document,
    render_tensor,
    theory_document,
    theory_json,
    to_gnn,
    write_gnn,
)
from categorical_gnn.gnn_io import MODELS, load
from categorical_gnn.hardcode import hard_code
from categorical_gnn.logic import (
    TOP,
    And,
    App,
    Bottom,
    Eq,
    Exists,
    Operation,
    Or,
    Pred,
    Predicate,
    Sequent,
    Signature,
    Theory,
    Var,
    fragment,
)
from categorical_gnn.schema import schema_theory

NAMES = sorted(path.stem for path in MODELS.glob("*.md") if path.stem not in {"README", "AGENTS"})
rationals = decimal_rationals()

FULL = {
    "A": ((0.9, 0.2), (0.1, 0.8)),
    "B": (((0.95, 0.05), (0.05, 0.95)), ((0.05, 0.95), (0.95, 0.05))),
    "C": (0.0, -0.5),
    "D": (0.5, 0.5),
    "E": (0.25, 0.75),
}


def read_back(tmp_path, tensors, **options):
    """Write a model and read it back through the pinned extractor."""
    path = write_gnn(tmp_path / "model.md", "Round trip", tensors, **options)
    return path, load(path)


def exact_values(tensor):
    """A tensor as the rationals read it: floats through their shortest decimal form."""
    if isinstance(tensor, (list, tuple)):
        return tuple(exact_values(item) for item in tensor)
    return rationals.literal(tensor)


# ------------------------------------------------------------------------------ numbers


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (0.5, "0.5"),
        (1, "1.0"),
        (-2, "-2.0"),
        (1e-07, "1e-07"),
        (0.1, "0.1"),
        (F(1, 4), "0.25"),  # 1/4 = 25/100
        (F(3, 2), "1.5"),
        (F(-1, 8), "-0.125"),  # 1/8 = 125/1000
        (F(7, 1), "7.0"),
        (F(0), "0.0"),
        (F(1, 10), "0.1"),
        (F(1, 20), "0.05"),
        (F(1, 5), "0.2"),
        (F(1, 10**15), "0.000000000000001"),
    ],
)
def test_numbers_are_written_as_decimals_that_read_back(value, text):
    assert format_number(value) == text
    wanted = value if isinstance(value, F) else F(repr(float(value)))
    assert F(repr(float(text))) == wanted


def test_a_fraction_without_a_finite_decimal_is_refused_with_the_reason():
    with pytest.raises(ExportError, match=r"1/3 has no finite decimal expansion.*power of ten"):
        format_number(F(1, 3))
    with pytest.raises(ExportError, match="denominator 7"):
        format_number(F(2, 7))


def test_a_decimal_longer_than_a_double_is_refused():
    longer = F(10**19 + 1, 10**19)  # 1.0000000000000000001
    with pytest.raises(ExportError, match="more significant digits than a double"):
        format_number(longer)


@pytest.mark.parametrize(
    "value", [True, "0.5", None, float("nan"), float("inf"), -float("inf"), 2**60 + 1, 10**400]
)
def test_values_that_are_not_finite_decimals_are_refused(value):
    with pytest.raises(ExportError):
        format_number(value)


def test_a_large_integer_that_a_double_holds_is_written():
    assert format_number(2**60) == repr(float(2**60))


# ---------------------------------------------------------------------------- literals


@pytest.mark.parametrize(
    "tensors",
    [
        {"A": ((1.0,),), "D": (1.0,)},  # one outcome, one state: a 1x1 matrix, a 1-vector
        {"A": ((0.5, 0.5),), "D": (0.5, 0.5)},  # one row
        {"A": ((1.0,), (0.0,)), "D": (1.0,)},  # one column
        {"A": ((1.0,),), "B": (((1.0,),),), "C": (0.0,), "D": (1.0,), "E": (1.0,)},
        {"A": ((1.0,),), "B": ((1.0,),), "D": (1.0,)},  # passive, one state
        {
            "A": ((0.5, 0.25), (0.5, 0.75)),
            "B": (((1.0,), (0.0,)), ((0.0,), (1.0,))),
            "D": (0.5, 0.5),
        },
        FULL,
    ],
)
def test_literals_keep_their_shape_in_the_extractor_and_the_validator(tmp_path, tensors):
    path, model = read_back(tmp_path, tensors)
    assert model.tensors == tensors
    result = validate_gnn(path.read_text(encoding="utf-8"), path.name)
    assert result.valid, result


def test_render_tensor_forms():
    assert render_tensor((0.5, 0.5)) == "(0.5, 0.5)"
    assert render_tensor((0.5,)) == "(0.5,)"
    assert render_tensor(((1.0, 0.0), (0.0, 1.0))) == "(1.0, 0.0),\n  (0.0, 1.0)"
    assert render_tensor(((1.0, 0.0),)) == "((1.0, 0.0))"  # a single row is wrapped, no comma
    assert render_tensor((((1.0,),),)) == "(((1.0,),))"


# ---------------------------------------------------------------------- the whole model


def test_the_document_has_every_section_in_exemplar_order(tmp_path):
    text = to_gnn("Round trip", FULL)
    headers = [line[3:] for line in text.splitlines() if line.startswith("## ")]
    assert headers == [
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
    ]
    assert "b_tensor_order: next_state_previous_state_action" in text
    assert "B[2,2,2,type=float]" in text and "E[2,type=float]" in text
    assert text.endswith("Cryptographic signature goes here\n")


def test_output_is_deterministic(tmp_path):
    assert to_gnn("Same", FULL) == to_gnn("Same", FULL)
    first = write_gnn(tmp_path / "one" / "m.md", "Same", FULL)
    second = write_gnn(tmp_path / "two" / "m.md", "Same", FULL)
    assert first.read_bytes() == second.read_bytes() == to_gnn("Same", FULL).encode("utf-8")


def test_the_file_is_read_back_with_its_metadata(tmp_path):
    path, model = read_back(
        tmp_path,
        FULL,
        section="HiddenMarkovModel",
        annotation="A custom annotation.\n- with a list item",
        ontology={"A": "LikelihoodMatrix", "s": "HiddenState"},
    )
    assert model.name == "Round trip" and model.section == "HiddenMarkovModel"
    assert model.ontology == {"A": "LikelihoodMatrix", "s": "HiddenState"}
    assert dict.fromkeys(model.connections) == dict.fromkeys(
        (a, k, b) for a, k, b in default_connections(FULL)
    )
    assert "A custom annotation." in path.read_text(encoding="utf-8")
    assert validate_gnn(path.read_text(encoding="utf-8")).valid


@pytest.mark.parametrize("name", NAMES)
def test_every_repository_model_survives_the_round_trip(tmp_path, name):
    """A loaded model written under the order of ``B`` its source declared reads back unchanged.

    ``load`` keeps the literal of ``B`` in the source's nesting and records the order the
    source declares, so the written file declares that order again.
    """
    source = load(name)
    order = source.declared_b_order
    path = write_gnn(
        tmp_path / f"{name}.md",
        source.name,
        source.tensors,
        b_order=order,
        b_comments=source.transition_comments,
    )
    again = load(path)
    assert again.tensors == source.tensors  # exact float equality, entry by entry
    assert again.name == source.name
    if "B" in source.tensors and len(dimensions(source.tensors["B"])) == 3:
        assert again.declared_b_order == order
        if order is None:
            assert again.transition_comments == source.transition_comments
        assert ("b_tensor_order:" in path.read_text(encoding="utf-8")) == (order is not None)
        before = canonical_report(source)
        after = canonical_report(again)
        assert after.canonical_tensors == before.canonical_tensors
        assert after.b_source_order == before.b_source_order
    result = validate_gnn(path.read_text(encoding="utf-8"), path.name)
    assert result.parse_errors == () and result.semantic_valid and result.type_valid, result


@pytest.mark.parametrize(
    "names",
    [
        ("A", "D"),
        ("A",),
        ("A", "B2", "D"),
        ("A", "B3", "D"),
        ("A", "B3", "C", "D", "E"),
        ("A", "E"),
        ("A", "C"),
        ("A", "B2", "C", "D"),
    ],
)
def test_default_connections_and_ontology_validate_for_every_tensor_subset(tmp_path, names):
    passive = {"A": FULL["A"], "B2": ((0.9, 0.2), (0.1, 0.8)), "D": FULL["D"], "C": FULL["C"]}
    pool = {**FULL, **passive, "B3": FULL["B"]}
    tensors = {("B" if n.startswith("B") else n): pool[n] for n in names}
    path, model = read_back(tmp_path, tensors)
    assert model.tensors == tensors
    declared = {
        line.split("[")[0]
        for line in path.read_text(encoding="utf-8")
        .split("## StateSpaceBlock")[1]
        .split("## Connections")[0]
        .splitlines()
        if "[" in line
    }
    assert {n for a, _, b in default_connections(tensors) for n in (a, b)} <= declared
    assert set(default_ontology(tensors)) <= declared | {"t"}
    assert validate_gnn(path.read_text(encoding="utf-8")).valid


# ------------------------------------------------------------------ generated tensors


def normalized(weights):
    total = sum(weights)
    return tuple(w / total for w in weights)


@st.composite
def tensor_sets(draw):
    outcomes = draw(st.integers(1, 3))
    states = draw(st.integers(1, 3))
    actions = draw(st.sampled_from([0, 1, 2, 3]))  # 0 means no actions and a passive B
    weight = st.integers(1, 9)

    def column(n):
        return normalized(draw(st.lists(weight, min_size=n, max_size=n)))

    a_columns = [column(outcomes) for _ in range(states)]
    tensors = {"A": tuple(tuple(a_columns[s][o] for s in range(states)) for o in range(outcomes))}
    if draw(st.booleans()):
        if actions == 0:
            b_columns = [column(states) for _ in range(states)]
            tensors["B"] = tuple(
                tuple(b_columns[p][n] for p in range(states)) for n in range(states)
            )
        else:
            b_columns = {(p, a): column(states) for p in range(states) for a in range(actions)}
            tensors["B"] = tuple(
                tuple(tuple(b_columns[(p, a)][n] for a in range(actions)) for p in range(states))
                for n in range(states)
            )
    if draw(st.booleans()):
        reals = st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False)
        tensors["C"] = tuple(draw(st.lists(reals, min_size=outcomes, max_size=outcomes)))
    if draw(st.booleans()):
        tensors["D"] = column(states)
    if actions and draw(st.booleans()):
        tensors["E"] = column(actions)
    return tensors


@settings(
    max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(tensors=tensor_sets())
def test_generated_models_round_trip_exactly_and_validate(tmp_path, tensors):
    path, model = read_back(tmp_path, tensors)
    assert model.tensors == tensors
    result = validate_gnn(path.read_text(encoding="utf-8"), path.name)
    assert result.valid, (tensors, result)


@settings(max_examples=40, deadline=None)
@given(
    st.lists(
        st.fractions(min_value=-100, max_value=100, max_denominator=40).filter(
            lambda f: all(p in (2, 5) for p in prime_factors(f.denominator))
        ),
        min_size=1,
        max_size=4,
    )
)
def test_decimal_fractions_read_back_as_the_same_rationals(values):
    for value in values:
        assert F(repr(float(format_number(value)))) == value


def prime_factors(n):
    factors, p = [], 2
    while p * p <= n:
        while n % p == 0:
            factors.append(p)
            n //= p
        p += 1
    return [*factors, n] if n > 1 else factors


def test_fractions_in_a_tensor_read_back_through_the_rational_arithmetic(tmp_path):
    tensors = {"A": ((F(9, 10), F(1, 4)), (F(1, 10), F(3, 4))), "D": (F(1, 2), F(1, 2))}
    _, model = read_back(tmp_path, tensors)
    assert exact_values(model.tensors["A"]) == tensors["A"]
    assert exact_values(model.tensors["D"]) == tensors["D"]
    assert model.tensors["A"][0][0] != tensors["A"][0][0]  # 0.9 as a float is not 9/10
    theories = GenerativeTheories(shape_of(model.tensors), rationals)
    assert theories.model(model.tensors).is_model(theories.stochastic)


# ---------------------------------------------------------------------- error paths


def test_invalid_inputs_are_refused(tmp_path):
    with pytest.raises(ExportError, match="likelihood tensor A"):
        to_gnn("No A", {"D": (1.0,)})
    with pytest.raises(ExportError, match="rectangular"):
        to_gnn("Ragged", {"A": ((1.0, 0.0), (1.0,)), "D": (0.5, 0.5)})
    with pytest.raises(ExportError, match="empty"):
        to_gnn("Empty", {"A": ((),)})
    with pytest.raises(ExportError, match="dimensions"):
        to_gnn("Mismatch", {"A": FULL["A"], "D": (1.0, 0.0, 0.0)})
    with pytest.raises(ExportError, match="unsupported tensors"):
        to_gnn("Extra", {"A": FULL["A"], "Z": (1.0,)})
    with pytest.raises(ExportError, match="one non-empty line"):
        to_gnn("two\nlines", FULL)
    with pytest.raises(ExportError, match="one non-empty line"):
        to_gnn("  ", FULL)
    with pytest.raises(ExportError, match="one non-empty line"):
        to_gnn("Ok", FULL, section="")
    with pytest.raises(ExportError, match="continuous"):
        to_gnn("Ok", FULL, section="ContinuousLGSSM")
    with pytest.raises(ExportError, match="num_timesteps"):
        to_gnn("Ok", FULL, num_timesteps=0)
    with pytest.raises(ExportError, match="annotation line"):
        to_gnn("Ok", FULL, annotation="fine\n## Connections\nnot fine")
    with pytest.raises(ExportError, match="annotation is empty"):
        to_gnn("Ok", FULL, annotation="  \n ")
    with pytest.raises(ExportError, match="not an ontology annotation"):
        to_gnn("Ok", FULL, ontology={"A": "has space"})
    with pytest.raises(ExportError, match="cannot write"):
        to_gnn("Ok", {"A": (("x",),)})
    assert not list(tmp_path.iterdir())  # nothing is written for a refused model


def test_custom_connections_must_be_declared(tmp_path):
    tensors = {"A": FULL["A"], "D": FULL["D"]}
    with pytest.raises(ExportError, match=r"undeclared variables \['x'\]"):
        to_gnn("Ok", tensors, connections=["D>s", "x>s"])
    with pytest.raises(ExportError, match="not a GNN connection"):
        to_gnn("Ok", tensors, connections=["D => s"])
    with pytest.raises(ExportError, match="not a GNN connection"):
        to_gnn("Ok", tensors, connections=[("D", "|", "s")])
    with pytest.raises(ExportError, match="not a GNN connection"):
        to_gnn("Ok", tensors, connections=[("D", ">", "has space")])
    with pytest.raises(ExportError, match="declaration"):
        to_gnn("Ok", tensors, variables=["not a declaration"])
    path, model = read_back(
        tmp_path,
        tensors,
        connections=["D>s", ("s", "-", "A"), "A-o", ("x", ">", "s")],
        variables=["x[2,1,type=float]   # an extra variable"],
    )
    assert ("x", ">", "s") in model.connections and ("s", "-", "A") in model.connections
    assert validate_gnn(path.read_text(encoding="utf-8")).valid


def test_a_ragged_tensor_is_a_shape_error_in_the_kernel_too():
    with pytest.raises(ShapeError):
        shape_of({"A": ((1.0, 0.0), (1.0,))})


# ---------------------------------------------------------------- a model class as files


def stochastic_models_by_loops():
    """Count the tensor assignments of A (2x2) and D (2) on the grid that are laws.

    Each column of A, and D, is a pair of grid points {0, 1/2, 1} that sums to one.
    By hand: (0, 1), (1/2, 1/2) and (1, 0), so 3 pairs; A has 2 columns and D is one
    pair, giving 3 ** 3 = 27. The loops below do not use the theory.
    """
    points = (F(0), F(1, 2), F(1))
    count = 0
    for a00, a10, a01, a11, d0, d1 in product(points, repeat=6):
        if a00 + a10 == 1 and a01 + a11 == 1 and d0 + d1 == 1:
            count += 1
    return count


def test_every_model_of_the_stochastic_theory_becomes_a_gnn_file(tmp_path):
    theories = GenerativeTheories(shape_of({"A": ((0, 0), (0, 0)), "D": (0, 0)}), exact(grid(2)))
    models = [
        tensors
        for tensors in theories.enumerate_architecture()
        if theories.model(tensors).is_model(theories.stochastic)
    ]
    assert len(models) == stochastic_models_by_loops() == 27
    paths = export_models(theories, models, tmp_path / "coins", "coin")
    assert [p.name for p in paths] == [f"coin_{i:04d}.md" for i in range(27)]
    assert len({p.read_bytes() for p in paths}) == 27

    reader = GenerativeTheories(theories.shape, rationals)
    for path, tensors in zip(paths, models, strict=True):
        loaded = load(path)
        assert loaded.name == f"coin {paths.index(path):04d}"
        assert exact_values(loaded.tensors["A"]) == tensors["A"]
        assert exact_values(loaded.tensors["D"]) == tensors["D"]
        assert reader.model(loaded.tensors).is_model(reader.stochastic)
        assert validate_gnn(path.read_text(encoding="utf-8"), path.name).valid


def test_a_non_model_is_still_a_file_and_the_theory_rejects_it(tmp_path):
    theories = GenerativeTheories(shape_of({"A": ((0, 0), (0, 0)), "D": (0, 0)}), exact(grid(2)))
    broken = {"A": ((F(0), F(1)), (F(0), F(0))), "D": (F(1), F(0))}  # column 0 of A sums to 0
    assert not theories.model(broken).is_model(theories.stochastic)
    (path,) = export_models(theories, [broken], tmp_path, "broken")
    loaded = load(path)
    reader = GenerativeTheories(theories.shape, rationals)
    failed = {s.name for s, _ in reader.model(loaded.tensors).violations(reader.stochastic)}
    assert failed == {"unit:A"}


def test_export_refuses_the_overflow_element_and_wrong_shapes(tmp_path):
    theories = GenerativeTheories(shape_of({"A": ((0, 0), (0, 0)), "D": (0, 0)}), exact(grid(2)))
    good = {"A": ((F(1), F(0)), (F(0), F(1))), "D": (F(1, 2), F(1, 2))}
    overflow = {"A": ((OVERFLOW, F(0)), (F(0), F(1))), "D": (F(1, 2), F(1, 2))}
    with pytest.raises(ExportError, match="overflow element"):
        export_models(theories, [good, overflow], tmp_path / "a", "m")
    assert not (tmp_path / "a").exists()  # every document is built before any file is written
    with pytest.raises(ExportError, match="does not have the shape"):
        export_models(theories, [{"A": good["A"]}], tmp_path / "b", "m")
    with pytest.raises(ExportError, match="does not have the shape"):
        export_models(theories, [{**good, "D": (F(1),)}], tmp_path / "c", "m")
    with pytest.raises(ExportError, match="does not have the shape"):
        export_models(theories, [{**good, "E": (F(1),)}], tmp_path / "d", "m")
    third = {"A": ((F(1, 3), F(0)), (F(2, 3), F(1))), "D": (F(1, 2), F(1, 2))}
    with pytest.raises(ExportError, match="no finite decimal expansion"):
        export_models(theories, [third], tmp_path / "e", "m")
    assert export_models(theories, [], tmp_path / "f", "m") == []
    for stem in ("", "..", ".", "sub/dir", "../up"):
        with pytest.raises(ExportError, match="plain file name"):
            export_models(theories, [good], tmp_path / "g", stem)
    assert not (tmp_path / "g").exists() and not (tmp_path / "up_0000.md").exists()


def test_export_accepts_floats_and_integers_over_other_arithmetics(tmp_path):
    theories = GenerativeTheories(shape_of({"A": ((0,), (0,)), "D": (0,)}), float64())
    paths = export_models(theories, [{"A": ((0.25,), (0.75,)), "D": (1,)}], tmp_path, "f")
    assert load(paths[0]).tensors == {"A": ((0.25,), (0.75,)), "D": (1.0,)}
    with pytest.raises(ExportError, match="cannot write"):
        export_models(theories, [{"A": ((object(),), (0.75,)), "D": (1,)}], tmp_path, "g")


# --------------------------------------------------------------------------- theories


def coherent_theory():
    """A theory with every connective, written by hand."""
    x, y = Var("x", "X"), Var("y", "X")
    signature = Signature(("X",), (Operation("f", ("X",), "X"),), (Predicate("P", ("X",)),))
    return Theory(
        "Coherent",
        signature,
        (
            Sequent(
                (x,), Pred("P", (x,)), Exists(y, And((Pred("P", (y,)), Eq(App("f", (x,)), y)))), "e"
            ),
            Sequent((x,), TOP, Or((Pred("P", (x,)), Bottom())), "o"),
            Sequent((), And(()), Or(()), "empty"),
        ),
        ("a note", "another"),
    )


def theories_under_test():
    pointed = Signature(("X",), (Operation("f", ("X",), "X"),), (Predicate("P", ("X",)),))
    from categorical_gnn.category import Arrow, Path, Presentation
    from categorical_gnn.structures import table_structure

    cycle = table_structure(
        pointed, {"X": (0, 1, 2)}, {"f": {(0,): 1, (1,): 2, (2,): 0}}, {"P": {(0,)}}
    )
    graph = Presentation("Graph", ("E", "V"), (Arrow("src", "E", "V"), Arrow("tgt", "E", "V")))
    involution = Presentation(
        "Involution", ("X",), (Arrow("t", "X", "X"),), ((Path("X", ("t", "t")), Path("X")),)
    )
    cases = {
        "schema graph": schema_theory(graph),
        "schema involution": schema_theory(involution),
        "hard coding": hard_code(cycle, "Cycle3"),
        "coherent": coherent_theory(),
    }
    small = GenerativeTheories(shape_of({"A": ((0, 0), (0, 0)), "D": (0, 0)}), exact(grid(2)))
    cases["grid architecture"] = small.architecture
    cases["grid stochastic"] = small.stochastic
    for name in NAMES:
        model = load(name)
        theories = GenerativeTheories(shape_of(model.tensors), rationals)
        cases[f"{name} architecture"] = theories.architecture
        cases[f"{name} stochastic"] = theories.stochastic
        if name in {"markov_chain", "static_perception"}:
            cases[f"{name} fixed"] = theories.fixed(model.tensors)
    return cases


THEORIES = theories_under_test()


@pytest.mark.parametrize("label", sorted(THEORIES))
def test_a_theory_survives_its_document(label):
    theory = THEORIES[label]
    document = theory_document(theory)
    rebuilt = from_document(json.loads(json.dumps(document)))
    assert rebuilt == theory
    assert rebuilt.notes == theory.notes  # notes are outside Theory equality
    assert document["fragment"] == fragment(theory)
    assert theory_json(theory) == theory_json(rebuilt)


def test_the_document_has_a_fixed_key_order_and_structured_formulae():
    document = theory_document(coherent_theory())
    assert list(document) == ["format", "name", "fragment", "signature", "sequents", "notes"]
    assert list(document["signature"]) == ["sorts", "operations", "predicates"]
    assert list(document["sequents"][0]) == ["name", "context", "premise", "conclusion"]
    assert document["fragment"] == "coherent"
    first = document["sequents"][0]
    assert first["premise"] == {
        "kind": "pred",
        "name": "P",
        "args": [{"kind": "var", "name": "x", "sort": "X"}],
    }
    assert first["conclusion"]["kind"] == "exists" and first["conclusion"]["var"] == {
        "name": "y",
        "sort": "X",
    }
    assert first["conclusion"]["body"]["parts"][1]["left"] == {
        "kind": "app",
        "op": "f",
        "args": [{"kind": "var", "name": "x", "sort": "X"}],
    }
    assert document["sequents"][2]["premise"] == {"kind": "and", "parts": []}
    assert document["notes"] == ["a note", "another"]
    assert theory_json(coherent_theory()).endswith("}\n")


def test_malformed_documents_are_refused():
    good = theory_document(coherent_theory())

    def edited(path, value):
        document = json.loads(json.dumps(good))
        target = document
        for key in path[:-1]:
            target = target[key]
        if value is KeyError:
            del target[path[-1]]
        else:
            target[path[-1]] = value
        return document

    with pytest.raises(ExportError, match="unsupported document format"):
        from_document(edited(["format"], "other/1"))
    with pytest.raises(ExportError, match="missing 'signature'"):
        from_document(edited(["signature"], KeyError))
    with pytest.raises(ExportError, match="missing 'format'"):
        from_document({})
    with pytest.raises(ExportError, match="unknown formula kind 'maybe'"):
        from_document(edited(["sequents", 0, "premise", "kind"], "maybe"))
    with pytest.raises(ExportError, match="unknown term kind 'lambda'"):
        from_document(edited(["sequents", 0, "premise", "args", 0, "kind"], "lambda"))
    with pytest.raises(ExportError, match="well formed theory"):
        from_document(edited(["sequents", 0, "premise", "name"], "Q"))
    with pytest.raises(ExportError, match="well formed theory"):
        from_document(edited(["signature", "operations", 0, "result"], "Y"))
    with pytest.raises(ExportError, match="not a coherent formula"):
        gnn_export._formula_document(object())  # type: ignore[arg-type]


# ------------------------------------------------------------- review regressions


@pytest.mark.parametrize("text", ["## Connections", "  ##x", "a\rb", "a\u2028b", "a\x0bb"])
def test_a_name_or_section_cannot_open_a_section_or_span_lines(text):
    """Before the fix a name ``## Connections`` wrote a file that validated and lost its name."""
    with pytest.raises(ExportError, match="one non-empty line|## "):
        to_gnn(text, FULL)
    with pytest.raises(ExportError, match="one non-empty line|## "):
        to_gnn("Ok", FULL, section=text)
    if len(text.splitlines()) > 1:
        with pytest.raises(ExportError, match="declaration"):
            to_gnn("Ok", FULL, variables=[f"x[1,type=float]{text}"])


def test_a_connection_label_is_refused_not_dropped():
    with pytest.raises(ExportError, match="not a GNN connection"):
        to_gnn("Ok", FULL, connections=["D>s:label", "s-A", "A-o"])


# Hand-written action-first literals with 3 states and 2 actions (not a cube), column
# stochastic along the next-state axis of each action's matrix.
ACTION_NEXT_PREVIOUS = (  # stored[a][n][p]
    ((0.5, 0.0, 0.25), (0.5, 1.0, 0.25), (0.0, 0.0, 0.5)),
    ((0.0, 0.75, 0.0), (1.0, 0.25, 0.5), (0.0, 0.0, 0.5)),
)
ACTION_PREVIOUS_NEXT = tuple(  # stored[a][p][n] = ACTION_NEXT_PREVIOUS[a][n][p]
    tuple(tuple(matrix[n][p] for n in range(3)) for p in range(3))
    for matrix in ACTION_NEXT_PREVIOUS
)


@pytest.mark.parametrize(
    ("order", "stored"),
    [
        ("action_next_state_previous_state", ACTION_NEXT_PREVIOUS),
        ("action_previous_state_next_state", ACTION_PREVIOUS_NEXT),
    ],
)
def test_an_action_first_b_is_declared_and_read_by_gnn_in_that_order(tmp_path, order, stored):
    tensors = {
        "A": ((1.0, 0.0, 0.0), (0.0, 1.0, 1.0)),
        "B": stored,
        "C": (0.0, -1.0),
        "D": (0.5, 0.25, 0.25),
    }
    path, model = read_back(tmp_path, tensors, b_order=order)
    text = path.read_text(encoding="utf-8")
    assert f"b_tensor_order: {order}" in text and "B[2,3,3,type=float]" in text
    assert model.tensors == tensors
    result = validate_gnn(text, path.name)
    assert result.parse_errors == () and result.semantic_valid
    # Both authored layouts are stochastic on their declared next-state axis.
    assert result.valid and result.type_errors == ()
    report = canonical_report(model)
    assert report.b_source_order == order and report.builder_error is None
    # canonical[n][p][a] is ACTION_NEXT_PREVIOUS[a][n][p]
    for n, p, a in product(range(3), range(3), range(2)):
        assert report.canonical_tensors["B"][n][p][a] == ACTION_NEXT_PREVIOUS[a][n][p]
    assert report.tensors["B"].canonical_unit is True


def test_an_undeclared_rectangular_b_retains_its_dimensions_and_raw_entries(tmp_path):
    # Neither orientation of the per-action identity matrix is forced by its mass.
    identity = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    tensors = {"A": ((1, 0, 0), (0, 1, 1)), "B": (identity, identity)}
    path, model = read_back(tmp_path, tensors, b_order=None)
    text = path.read_text(encoding="utf-8")
    assert model.declared_b_order is None and model.tensors == tensors
    assert "B[2,3,3,type=float]" in text and "b_tensor_order:" not in text
    assert "B[actions," not in text and "rows are next states" not in text
    # Without a formal declaration, the strict checker's state-size check assumes
    # the first extent counts states. Publishing its refusal preserves that uncertainty.
    result = validate_gnn(text, path.name)
    assert any("State dimension mismatch between A and B" in error for error in result.type_errors)
    formal = to_gnn("Declared rectangle", tensors, b_order="action_next_state_previous_state")
    assert validate_gnn(formal).valid


def test_b_order_is_checked():
    with pytest.raises(ExportError, match="b_order must be one of"):
        to_gnn("Ok", FULL, b_order="sideways")
    only_a = {"A": FULL["A"], "D": FULL["D"]}
    passive = {**only_a, "B": ((0.9, 0.2), (0.1, 0.8))}
    ragged = {**only_a, "B": (((1.0, 0.0),), ((1.0,),))}
    for order in B_ORDERS[1:]:
        for tensors in (only_a, passive):
            with pytest.raises(ExportError, match="needs a three-axis B"):
                to_gnn("Ok", tensors, b_order=order)
        with pytest.raises(ExportError, match="rectangular"):
            to_gnn("Ok", ragged, b_order=order)
    assert to_gnn("Ok", FULL, b_order=B_ORDER) == to_gnn("Ok", FULL)


@pytest.mark.parametrize("name", NAMES)
def test_writing_with_the_order_gnn_read_keeps_gnns_canonical_reading(tmp_path, name):
    """Declaring the order GNN's builder read keeps what the builder makes of every file.

    The tensors always read back exactly, and GNN's canonical reading survives when the
    order the builder read is declared again. The pinned builder and the extractor agree on
    that order, so no file is refused; at GNN 5.1.0 the builder read the undeclared cube
    of ``pymdp_scaling_N4_T100`` action-first while the extractor found it canonical, and
    declaring the builder's reading was refused.
    """
    source = load(name)
    before = canonical_report(source)
    three_axis = "B" in source.tensors and isinstance(source.tensors["B"][0][0], tuple)
    options = {"b_order": before.b_source_order} if three_axis else {}
    path = write_gnn(tmp_path / f"{name}.md", source.name, source.tensors, **options)
    again = load(path)
    after = canonical_report(again)
    assert validate_gnn(path.read_text(encoding="utf-8"), path.name).valid
    assert again.tensors == source.tensors
    assert after.canonical_tensors == before.canonical_tensors
    assert after.builder_error == before.builder_error
    assert after.b_source_order == before.b_source_order


def test_the_default_order_changes_what_gnn_makes_of_a_file_that_was_read_action_first(tmp_path):
    source = load("actinf_pomdp_agent")
    assert canonical_report(source).builder_error is None
    path = write_gnn(tmp_path / "default.md", source.name, source.tensors)
    after = canonical_report(load(path))
    assert after.b_source_order is None
    assert (
        after.builder_error is not None and "B probability mass must be one" in after.builder_error
    )
