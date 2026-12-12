"""The term category of a schema theory and its functors to finite sets."""

from itertools import product

import pytest

from categorical_gnn import syntactic
from categorical_gnn.category import Arrow, CategoryError, Path, Presentation

INVOLUTION = Presentation(
    "Involution", ("X",), (Arrow("t", "X", "X"),), ((Path("X", ("t", "t")), Path("X")),)
)
IDEMPOTENT = Presentation(
    "Idempotent", ("X",), (Arrow("e", "X", "X"),), ((Path("X", ("e", "e")), Path("X", ("e",))),)
)
SQUARE = Presentation(
    "Square",
    ("A", "B", "C", "D"),
    (Arrow("f", "A", "B"), Arrow("g", "B", "D"), Arrow("h", "A", "C"), Arrow("k", "C", "D")),
    ((Path("A", ("f", "g")), Path("A", ("h", "k"))),),
)
SPAN = Presentation("Span", ("E", "V"), (Arrow("src", "E", "V"), Arrow("tgt", "E", "V")))
LOOP = Presentation("Loop", ("X",), (Arrow("t", "X", "X"),))


def test_the_term_category_has_one_morphism_for_each_class_of_paths():
    involution = syntactic.term_category(INVOLUTION)
    assert involution.morphisms == (Path("X"), Path("X", ("t",)))
    assert involution.reduce(Path("X", ("t", "t", "t"))) == Path("X", ("t",))
    assert involution.compose(Path("X", ("t",)), Path("X", ("t",))) == involution.identity("X")
    idempotent = syntactic.term_category(IDEMPOTENT)
    assert idempotent.compose(Path("X", ("e",)), Path("X", ("e",))) == Path("X", ("e",))
    square = syntactic.term_category(SQUARE)
    # Four identities, four generators, and one diagonal that both composites denote.
    assert len(square.morphisms) == 9
    assert square.hom("A", "D") == (Path("A", ("f", "g")),)
    assert square.reduce(Path("A", ("h", "k"))) == Path("A", ("f", "g"))
    assert square.hom("D", "A") == ()
    # Without equations and without cycles the term category is the free category.
    span = syntactic.term_category(SPAN)
    assert [m.arrows for m in span.hom("E", "V")] == [("src",), ("tgt",)]
    assert len(span.morphisms) == 4


def test_composition_is_associative_and_unital():
    for presentation in (INVOLUTION, IDEMPOTENT, SQUARE, SPAN):
        category = syntactic.term_category(presentation)
        for first in category.morphisms:
            assert category.compose(category.identity(first.start), first) == first
            assert category.compose(first, category.identity(category.end(first))) == first
            for second in category.morphisms:
                if category.end(first) != second.start:
                    continue
                for third in category.morphisms:
                    if category.end(second) != third.start:
                        continue
                    assert category.compose(category.compose(first, second), third) == (
                        category.compose(first, category.compose(second, third))
                    )


def test_an_infinite_category_or_a_small_bound_is_refused():
    with pytest.raises(CategoryError, match="Loop: a path of 4 arrows is not identified"):
        syntactic.term_category(LOOP, 4)
    order_three = Presentation(
        "Order3", ("X",), (Arrow("t", "X", "X"),), ((Path("X", ("t", "t", "t")), Path("X")),)
    )
    # The equation has three arrows, so paths of at most two never meet it.
    with pytest.raises(CategoryError, match="Order3: a path of 2 arrows is not identified"):
        syntactic.term_category(order_three, 2)
    assert len(syntactic.term_category(order_three, 3).morphisms) == 3
    with pytest.raises(CategoryError, match="at least one"):
        syntactic.term_category(INVOLUTION, 0)
    with pytest.raises(CategoryError, match="do not compose"):
        syntactic.term_category(SQUARE).compose(Path("A", ("f",)), Path("C", ("k",)))


def test_functors_are_the_models_of_the_schema_theory():
    three = (0, 1, 2)
    maps = list(product(three, repeat=3))
    result = syntactic.match_models(INVOLUTION, {"X": three})
    assert result == {
        "morphisms": 2,
        "functors": sum(all(t[t[x]] == x for x in three) for t in maps),
        "models": 4,
        "same": True,
    }
    idempotents = sum(all(e[e[x]] == e[x] for x in three) for e in maps)
    assert syntactic.match_models(IDEMPOTENT, {"X": three}) == {
        "morphisms": 2,
        "functors": idempotents,
        "models": idempotents,
        "same": True,
    }
    assert idempotents == 10
    # A span has no equations: any two maps from 2 edges to 3 vertices.
    assert syntactic.match_models(SPAN, {"E": ("a", "b"), "V": three})["functors"] == 3**4


def test_a_functor_sends_each_morphism_to_the_composite_of_its_arrows():
    category = syntactic.term_category(SQUARE)
    sets = {name: (0, 1) for name in "ABCD"}
    listed = list(syntactic.functors(category, sets))
    assert listed
    diagonal = Path("A", ("f", "g"))
    for functor in listed:
        f, g = functor[Path("A", ("f",))], functor[Path("B", ("g",))]
        h, k = functor[Path("A", ("h",))], functor[Path("C", ("k",))]
        assert functor[diagonal] == {x: g[f[x]] for x in (0, 1)} == {x: k[h[x]] for x in (0, 1)}
        assert functor[Path("A")] == {0: 0, 1: 1}
