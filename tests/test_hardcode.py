"""Instance checks of the hard-coding presentation (Theorem 3.7 for set-models)."""

from itertools import product

import pytest

from categorical_gnn.hardcode import constant_name, hard_code, hard_coding_sequents, with_constants
from categorical_gnn.logic import Operation, Predicate, Signature, fragment
from categorical_gnn.structures import enumerate_models, isomorphic, table_structure

SIG = Signature(("X",), (Operation("f", ("X",), "X"),), (Predicate("P", ("X",)),))


def structures_on_two_points():
    for image in product((0, 1), repeat=2):
        for marked in ((), (0,), (1,), (0, 1)):
            yield table_structure(
                SIG,
                {"X": (0, 1)},
                {"f": {(0,): image[0], (1,): image[1]}},
                {"P": {(m,) for m in marked}},
            )


def test_the_structure_models_its_own_hard_coding(cycle3):
    theory = hard_code(cycle3, "HC")
    assert with_constants(cycle3).is_model(theory)
    assert fragment(theory) == "coherent"
    assert constant_name("X", 0) == "X:0" and constant_name("X", "a") == "X:a"
    # One closure axiom, three distinctness axioms, three table rows, three predicate rows.
    assert len(theory.sequents) == 1 + 3 + 3 + 3


@pytest.mark.parametrize("structure", list(structures_on_two_points()))
def test_every_model_reduces_to_an_isomorphic_copy(structure):
    """Enumerate all models with one, two or three elements: each contains the structure."""
    theory = hard_code(structure, "HC")
    found = 0
    for size in (1, 2, 3):
        for model in enumerate_models(theory, {"X": tuple(range(10, 10 + size))}):
            assert isomorphic(model.reduct(SIG), structure)
            found += 1
    # The models on a two-element carrier differ only by naming: 2! of them.
    assert found == 2


def test_a_different_structure_is_not_a_model():
    first, second = list(structures_on_two_points())[:2]
    theory = hard_code(first, "HC")
    assert not with_constants(second).is_model(theory)


def test_partial_hard_coding_restricts_to_chosen_sorts():
    signature = Signature(("X", "Y"), (Operation("g", ("X",), "Y"),))
    structure = table_structure(
        signature, {"X": (0, 1), "Y": ("a",)}, {"g": {(0,): "a", (1,): "a"}}
    )
    only_x = hard_coding_sequents(structure, ("X",))
    assert {s.name for s in only_x} == {"closure:X", "distinct:X"}
    assert with_constants(structure, ("X",)).signature.operation("X:0").result == "X"
