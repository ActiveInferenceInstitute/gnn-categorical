"""Schema graphs, string diagrams and theory summaries, checked on real models."""

from fractions import Fraction as F

import networkx as nx
import pytest
from discopy import markov

from categorical_gnn import gnn_io
from categorical_gnn.arithmetic import decimal_rationals, grid
from categorical_gnn.category import Arrow, Path, Presentation
from categorical_gnn.diagrams import (
    DiagramError,
    diagram_summary,
    evaluate,
    evaluate_law,
    exact_tensors,
    free_category_size,
    free_hom_sizes,
    generative_diagram,
    is_acyclic,
    layers,
    marginal,
    predicted_outcome_law,
    predictive_diagram,
    schema_counts,
    schema_graph,
    theory_summary,
    wire_names,
)
from categorical_gnn.generative import GenerativeTheories, Parameter, Shape, ShapeError, shape_of
from categorical_gnn.logic import TOP, Eq, Operation, Sequent, Signature, Theory, Var, constant

MODELS = ("markov_chain", "simple_mdp", "static_perception", "hmm_baseline")


@pytest.fixture
def diamond() -> Presentation:
    """A diamond with a doubled edge: a to b twice, then b and c both to d."""
    return Presentation(
        "Diamond",
        ("a", "b", "c", "d"),
        (
            Arrow("f", "a", "b"),
            Arrow("f2", "a", "b"),
            Arrow("g", "a", "c"),
            Arrow("h", "b", "d"),
            Arrow("k", "c", "d"),
        ),
    )


def test_schema_graph_keeps_objects_and_keyed_arrows(diamond):
    graph = schema_graph(diamond)
    assert isinstance(graph, nx.MultiDiGraph)
    assert set(graph.nodes) == {"a", "b", "c", "d"}
    assert graph.number_of_edges() == 5
    assert graph.edges["a", "b", "f2"]["name"] == "f2"
    assert sorted(key for _, _, key in graph.edges(keys=True)) == ["f", "f2", "g", "h", "k"]


def test_free_category_path_counts_on_a_known_dag(diamond):
    sizes = free_hom_sizes(diamond)
    assert sizes["a", "a"] == sizes["b", "b"] == sizes["d", "d"] == 1
    assert sizes["a", "b"] == 2 and sizes["a", "c"] == 1
    assert sizes["b", "d"] == 1 and sizes["c", "d"] == 1
    assert sizes["a", "d"] == 3
    assert sizes["d", "a"] == 0 and sizes["b", "c"] == 0
    assert free_category_size(diamond) == 4 + 2 + 1 + 1 + 1 + 3


def test_cycles_are_detected_and_have_no_finite_free_category(involution_schema):
    assert not is_acyclic(involution_schema)
    with pytest.raises(DiagramError):
        free_hom_sizes(involution_schema)
    two_cycle = Presentation("Two", ("x", "y"), (Arrow("p", "x", "y"), Arrow("q", "y", "x")))
    assert not is_acyclic(two_cycle)


def test_acyclic_detection_and_counts(diamond, graph_schema):
    assert is_acyclic(diamond) and is_acyclic(graph_schema)
    assert schema_counts(diamond) == {
        "objects": 4,
        "arrows": 5,
        "equations": 0,
        "loops": 0,
        "parallel_extra": 1,
    }
    assert schema_counts(graph_schema)["parallel_extra"] == 1
    loop = Presentation(
        "Loop", ("X",), (Arrow("t", "X", "X"),), ((Path("X", ("t", "t")), Path("X")),)
    )
    counts = schema_counts(loop)
    assert counts["loops"] == 1 and counts["equations"] == 1
    assert free_category_size(Presentation("Pt", ("X",))) == 1


@pytest.mark.parametrize("name", MODELS)
def test_connection_schemas_are_acyclic_free_categories(name):
    schema = gnn_io.connection_schema(gnn_io.load(name))
    sizes = free_hom_sizes(schema)
    assert is_acyclic(schema)
    assert all(sizes[obj, obj] == 1 for obj in schema.objects)
    assert free_category_size(schema) == sum(sizes.values())
    assert free_category_size(schema) >= len(schema.objects) + len(schema.arrows)


def test_the_diagram_of_the_markov_chain_has_the_documented_shape():
    model = gnn_io.load("markov_chain")
    shape = shape_of(model.tensors)
    big = generative_diagram(shape)
    assert isinstance(big, markov.Diagram)
    assert wire_names(big) == ([], ["O", "S"])
    summary = diagram_summary(big)
    assert summary["layers"] == 4 and summary["boxes"]["D"] == 1
    assert sum(summary["boxes"].values()) == 4
    assert [type(box).__name__ for _, box, _ in layers(big)] == ["Box", "Copy", "Box", "Box"]
    small = predictive_diagram(shape)
    assert wire_names(small) == ([], ["O"])
    assert diagram_summary(small)["layers"] == 2


def test_action_models_take_the_action_as_input_or_prior():
    shape = shape_of(gnn_io.load("simple_mdp").tensors)
    assert shape.parameter("B").axes == ("S", "S", "U")
    assert wire_names(generative_diagram(shape)) == (["U"], ["O", "S"])
    full = shape_of(
        {
            "A": ((F(1), F(0)), (F(0), F(1))),
            "B": (((F(1), F(0)), (F(0), F(1))), ((F(0), F(1)), (F(1), F(0)))),
            "D": (F(1, 2), F(1, 2)),
            "E": (F(1, 4), F(3, 4)),
        }
    )
    assert wire_names(generative_diagram(full)) == ([], ["O", "S"])
    assert diagram_summary(generative_diagram(full))["boxes"]["E"] == 1


def test_diagrams_refuse_shapes_without_their_tensors():
    no_prior = Shape({"S": 1, "O": 1}, (Parameter("A", ("O", "S"), 0),))
    with pytest.raises(ShapeError):
        generative_diagram(no_prior)
    with pytest.raises(ShapeError):
        predictive_diagram(no_prior)


@pytest.mark.parametrize("name", MODELS)
def test_predictive_diagram_evaluates_to_the_direct_outcome_law(name):
    model = gnn_io.load(name)
    shape = shape_of(model.tensors)
    law = evaluate_law(predictive_diagram(shape), model.tensors, shape.sizes)
    direct = predicted_outcome_law(model.tensors)
    assert law == direct
    assert all(isinstance(weight, F) for weight in law.values())
    exact = exact_tensors(model.tensors)
    by_hand = {
        (o,): sum((exact["A"][o][s] * exact["D"][s] for s in range(shape.sizes["S"])), F(0))
        for o in range(shape.sizes["O"])
    }
    assert law == {k: v for k, v in by_hand.items() if v != 0}


@pytest.mark.parametrize("name", ["markov_chain", "hmm_baseline"])
def test_generative_diagram_marginals_and_total_mass(name):
    model = gnn_io.load(name)
    shape = shape_of(model.tensors)
    joint = evaluate_law(generative_diagram(shape), model.tensors, shape.sizes)
    assert sum(joint.values()) == 1
    assert marginal(joint, 0) == predicted_outcome_law(model.tensors)
    exact = exact_tensors(model.tensors)
    for s_next in range(shape.sizes["S"]):
        expect = sum((exact["B"][s_next][s] * exact["D"][s] for s in range(shape.sizes["S"])), F(0))
        assert marginal(joint, 1).get((s_next,), F(0)) == expect


def test_diagrams_with_an_action_input_give_one_law_per_action():
    model = gnn_io.load("static_perception")
    shape = shape_of(model.tensors)
    kernel = evaluate(generative_diagram(shape), model.tensors, shape.sizes)
    assert set(kernel) == {(0,), (1,)}
    exact = exact_tensors(model.tensors)
    for (action,), law in kernel.items():
        for s_next in range(shape.sizes["S"]):
            expect = sum(
                (exact["B"][s_next][s][action] * exact["D"][s] for s in range(shape.sizes["S"])),
                F(0),
            )
            assert marginal(law, 1).get((s_next,), F(0)) == expect
        assert marginal(law, 0) == predicted_outcome_law(model.tensors)


def test_generators_swap_copy_and_discard_evaluate_exactly():
    s, o = markov.Ty("S"), markov.Ty("O")
    tensors = {"D": (F(1, 3), F(2, 3)), "A": ((F(1, 2), F(0)), (F(1, 2), F(1)))}
    sizes = {"S": 2, "O": 2}
    prior = markov.Box("D", markov.Ty(), s)
    like = markov.Box("A", s, o)
    triple = prior >> markov.Copy(s, 3)
    assert evaluate_law(triple, tensors, sizes) == {(0, 0, 0): F(1, 3), (1, 1, 1): F(2, 3)}
    kept = prior >> markov.Copy(s) >> (like @ markov.Id(s)) >> markov.Swap(o, s)
    assert evaluate_law(kept, tensors, sizes) == {
        (0, 0): F(1, 6),
        (0, 1): F(1, 6),
        (1, 1): F(2, 3),
    }
    dropped = prior >> markov.Copy(s) >> (markov.Discard(s) @ like)
    assert evaluate_law(dropped, tensors, sizes) == evaluate_law(prior >> like, tensors, sizes)
    assert evaluate(markov.Id(s), tensors, sizes) == {(0,): {(0,): F(1)}, (1,): {(1,): F(1)}}


def test_evaluation_rejects_unsupported_or_missing_pieces():
    s = markov.Ty("S")
    sizes = {"S": 2}
    with pytest.raises(DiagramError):
        evaluate(markov.Box("Z", markov.Ty(), s), {}, sizes)
    with pytest.raises(DiagramError):
        evaluate(markov.Merge(s), {}, sizes)
    with pytest.raises(DiagramError):
        evaluate_law(markov.Id(s), {}, sizes)


def test_exact_tensors_read_floats_as_their_decimal_text():
    exact = exact_tensors({"X": (0.9, (1, F(1, 3)))})
    assert exact["X"] == (F(9, 10), (F(1), F(1, 3)))
    assert exact_tensors({"X": ()}) == {"X": ()}


def test_exact_tensors_read_numpy_floats_by_their_decimal_value():
    import numpy as np

    exact = exact_tensors({"X": (np.float64(0.9), np.float32(0.5))})
    assert exact["X"] == (F(9, 10), F(1, 2))


def test_free_path_counts_agree_with_explicit_path_enumeration(diamond):
    """Count paths by depth-first walks over arrows, independently of the dynamic program."""

    def walks(start: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        stack = [start]
        while stack:
            node = stack.pop()
            counts[node] = counts.get(node, 0) + 1
            stack.extend(a.target for a in diamond.arrows if a.source == node)
        return counts

    sizes = free_hom_sizes(diamond)
    for source in diamond.objects:
        walked = walks(source)
        for target in diamond.objects:
            assert sizes[source, target] == walked.get(target, 0)
    for name in MODELS:
        schema = gnn_io.connection_schema(gnn_io.load(name))
        sizes = free_hom_sizes(schema)
        for source in schema.objects:
            stack, counts = [source], {}
            while stack:
                node = stack.pop()
                counts[node] = counts.get(node, 0) + 1
                stack.extend(a.target for a in schema.arrows if a.source == node)
            assert all(sizes[source, t] == counts.get(t, 0) for t in schema.objects)


def test_index_convention_with_distinct_sizes_and_hand_numbers():
    """A[outcome][state] and B[next][previous][action] with S=2, O=3, U=3, checked by hand."""
    tensors = {
        "A": ((F(1, 2), F(0)), (F(1, 2), F(1, 4)), (F(0), F(3, 4))),
        "B": (
            ((F(1), F(0), F(1, 2)), (F(1, 3), F(0), F(0))),
            ((F(0), F(1), F(1, 2)), (F(2, 3), F(1), F(1))),
        ),
        "D": (F(1, 4), F(3, 4)),
    }
    shape = shape_of(tensors)
    assert dict(shape.sizes) == {"O": 3, "S": 2, "U": 3}
    kernel = evaluate(generative_diagram(shape), tensors, shape.sizes)
    # action 2, prior (1/4, 3/4): next state 0 w.p. 1/4 * 1/2 + 3/4 * 0, next 1 the rest
    law = kernel[(2,)]
    assert marginal(law, 1) == {(0,): F(1, 8), (1,): F(7, 8)}
    # joint weight of outcome 1, previous state 1, then next state 1 under action 2
    assert law[(1, 1)] == F(3, 4) * F(1, 4) * F(1) + F(1, 4) * F(1, 2) * F(1, 2)
    assert marginal(law, 0) == {(0,): F(1, 8), (1,): F(1, 2) * F(1, 4) + F(3, 16), (2,): F(9, 16)}


def test_theory_summary_of_schema_theories_is_exact(graph_schema, involution_schema):
    from categorical_gnn.schema import schema_theory

    plain = theory_summary(schema_theory(graph_schema))
    assert plain == {
        "name": "Sch(Graph)",
        "fragment": "schema",
        "sorts": 2,
        "operations": 2,
        "operations_by_arity": {1: 2},
        "predicates": 0,
        "sequents": 0,
        "sequent_families": {},
    }
    inv = theory_summary(schema_theory(involution_schema))
    assert inv["sequent_families"] == {"path-0": 1} and inv["sequents"] == 1


def test_theory_summary_counts_arities_and_unnamed_sequents():
    x = Var("x", "X")
    theory = Theory(
        "T",
        Signature(
            ("X",),
            (Operation("c", (), "X"), Operation("f", ("X",), "X"), Operation("m", ("X", "X"), "X")),
        ),
        (
            Sequent((x,), TOP, Eq(x, x)),
            Sequent((x,), TOP, Eq(x, x), "b:one"),
            Sequent((), TOP, Eq(constant("c"), constant("c")), "b:two"),
            Sequent((), TOP, Eq(constant("c"), constant("c")), "a"),
        ),
    )
    summary = theory_summary(theory)
    assert summary["operations_by_arity"] == {0: 1, 1: 1, 2: 1}
    assert summary["sequent_families"] == {"(unnamed)": 1, "a": 1, "b": 2}
    assert list(summary["sequent_families"]) == ["(unnamed)", "a", "b"]
    assert summary["fragment"] == "algebraic"


@pytest.mark.parametrize("arithmetic", [grid(2), decimal_rationals()])
def test_theory_summary_of_the_tower_grows_by_the_documented_sequents(arithmetic):
    coin = {"A": ((1.0, 0.5), (0.0, 0.5)), "D": (0.5, 0.5)}
    theories = GenerativeTheories(shape_of(coin), arithmetic)
    arch = theory_summary(theories.architecture)
    stoch = theory_summary(theories.stochastic)
    fixed = theory_summary(theories.fixed(coin))
    assert stoch["sequents"] - arch["sequents"] == 4
    assert {
        k: v for k, v in stoch["sequent_families"].items() if k not in arch["sequent_families"]
    } == {
        "nonneg": 2,
        "unit": 2,
    }
    assert fixed["sequent_families"]["fix"] == 6
    assert sum(fixed["sequent_families"].values()) == fixed["sequents"]
    assert sum(fixed["operations_by_arity"].values()) == fixed["operations"]
    assert arch["fragment"] != "schema" and stoch["predicates"] == arch["predicates"]
