"""Instance checks of Theorem 3.1: functors out of a schema are models of its theory."""

import pytest

from categorical_gnn.category import (
    Arrow,
    CategoryError,
    Instance,
    Path,
    Presentation,
    enumerate_instances,
    is_natural,
    natural_transformations,
)
from categorical_gnn.logic import fragment
from categorical_gnn.schema import instance_to_model, model_to_instance, schema_theory
from categorical_gnn.structures import enumerate_models, homomorphisms, operation_table


def test_presentations_are_validated():
    with pytest.raises(CategoryError):
        Presentation("D", ("X", "X"))
    with pytest.raises(CategoryError):
        Presentation("D", ("X",), (Arrow("f", "X", "Y"),))
    with pytest.raises(CategoryError):
        Presentation("D", ("X",), (Arrow("f", "X", "X"), Arrow("f", "X", "X")))
    with pytest.raises(CategoryError):
        Presentation("D", ("X", "Y"), (Arrow("f", "X", "Y"),), ((Path("X", ("f",)), Path("X")),))
    schema = Presentation("D", ("X", "Y"), (Arrow("f", "X", "Y"),))
    with pytest.raises(CategoryError):
        schema.end(Path("Z"))
    with pytest.raises(CategoryError):
        schema.end(Path("Y", ("f",)))


def test_schema_theory_is_in_the_schema_fragment(graph_schema, involution_schema):
    assert fragment(schema_theory(graph_schema)) == "schema"
    theory = schema_theory(involution_schema)
    assert theory.name == "Sch(Involution)" and len(theory.sequents) == 1
    assert fragment(theory) == "schema"


def test_instances_must_be_functions_that_respect_equations(involution_schema):
    with pytest.raises(CategoryError):
        Instance(involution_schema, {"X": (0, 1)}, {"t": {0: 1}})
    with pytest.raises(CategoryError):
        Instance(involution_schema, {"X": (0, 1)}, {"t": {0: 0, 1: 0}})
    with pytest.raises(CategoryError):
        Instance(involution_schema, {"X": (0, 1)}, {})


@pytest.mark.parametrize("size", [1, 2, 3])
def test_instances_and_models_are_in_bijection(involution_schema, size):
    sets = {"X": tuple(range(size))}
    theory = schema_theory(involution_schema)
    instances = list(enumerate_instances(involution_schema, sets))
    models = list(enumerate_models(theory, sets))
    as_tables = {
        tuple(sorted(operation_table(instance_to_model(i), "t").items())) for i in instances
    }
    assert as_tables == {tuple(sorted(operation_table(m, "t").items())) for m in models}
    assert len(instances) == len(models) == {1: 1, 2: 2, 3: 4}[size]
    for model in models:
        assert instance_to_model(model_to_instance(involution_schema, model)).is_model(theory)


def test_a_structure_that_is_not_a_model_is_not_an_instance(involution_schema):
    from categorical_gnn.structures import table_structure

    theory = schema_theory(involution_schema)
    constant = table_structure(theory.signature, {"X": (0, 1)}, {"t": {(0,): 0, (1,): 0}})
    assert not constant.is_model(theory)
    with pytest.raises(CategoryError):
        model_to_instance(involution_schema, constant)


def test_natural_transformations_are_model_homomorphisms(graph_schema):
    sets = {"E": ("e", "f"), "V": (0, 1)}
    instances = list(enumerate_instances(graph_schema, sets))
    assert len(instances) == 16
    for source in instances[:6]:
        for target in instances[5:11]:
            natural = list(natural_transformations(source, target))
            homs = list(homomorphisms(instance_to_model(source), instance_to_model(target)))
            assert sorted(map(repr, natural)) == sorted(map(repr, homs))


def test_naturality_checks_domains(graph_schema, involution_schema):
    loop = Instance(graph_schema, {"E": ("e",), "V": (0,)}, {"src": {"e": 0}, "tgt": {"e": 0}})
    assert is_natural(loop, loop, {"E": {"e": "e"}, "V": {0: 0}})
    assert not is_natural(loop, loop, {"E": {}, "V": {0: 0}})
    other = Instance(involution_schema, {"X": (0,)}, {"t": {0: 0}})
    with pytest.raises(CategoryError):
        is_natural(loop, other, {})
