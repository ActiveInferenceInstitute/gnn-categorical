"""Tests for the bounded coherent syntactic category."""

import pytest

from categorical_gnn.cartesian import Cartesian, examples
from categorical_gnn.category import Arrow, Path, Presentation
from categorical_gnn.coherent_category import (
    CoherentCategory,
    CoherentCategoryError,
    make_involution_family,
    match_coherent_functors,
)
from categorical_gnn.logic import BOTTOM, TOP, And, Eq, Or, Var
from categorical_gnn.schema import path_term


def _involution() -> Presentation:
    return Presentation(
        "Involution",
        ("X",),
        (Arrow("t", "X", "X"),),
        ((Path("X", ("t", "t")), Path("X")),),
    )


def test_coherent_objects_morphisms_equality_and_category_laws():
    pres = _involution()
    cat = CoherentCategory(pres)
    objects, morphisms, _subs = make_involution_family(cat)
    plain, fixed, either, im_t = objects

    assert cat.equal_objects(plain, either)
    assert cat.equal_objects(plain, im_t)
    assert not cat.equal_objects(plain, fixed)

    # Different sort tuple length / sorts are not equal objects.
    x0, x1 = Var("x0", "X"), Var("x1", "X")
    pair = cat.obj((x0, x1), TOP, label="X2")
    assert not cat.equal_objects(plain, pair)

    # Category laws (left/right identity and associativity) on all composable triples.
    laws = cat.verify_category_laws(objects, morphisms)
    assert laws["passed"] is True
    assert laws["identity_cases"] == 2 * len(morphisms)
    assert laws["triples"] > 0

    # Parallel morphisms: t ∘ t = id_X, while t ≠ id_X with an explicit countermodel witness!
    id_x, m_t = morphisms[0], morphisms[1]
    assert cat.equal_morphisms(cat.compose(m_t, m_t), id_x)
    assert not cat.equal_morphisms(m_t, id_x)
    witness = cat.morphism_difference_witness(m_t, id_x)
    assert witness is not None
    struct, env = witness
    assert struct.is_model(cat.theory) and env

    # Embedding from cartesian objects and morphisms agrees with coherent constructions.
    cart = Cartesian(pres)
    c_plain = cart.obj(("X",), ())
    c_fixed = cart.obj(("X",), (((0, Path("X", ("t",))), (0, Path("X"))),))
    assert cat.equal_objects(cat.from_cartesian(c_plain), plain)
    assert cat.equal_objects(cat.from_cartesian(c_fixed), fixed)
    (c_incl,) = cart.homs(c_fixed, c_plain)
    emb_incl = cat.from_cartesian_morphism(c_incl)
    assert cat.equal_morphisms(emb_incl, morphisms[2])


def test_non_functional_and_invalid_constructions_are_refused():
    pres = _involution()
    cat = CoherentCategory(pres)
    x, y = Var("x", "X"), Var("y", "X")
    plain = cat.obj((x,), TOP, label="X")
    fixed = cat.obj((x,), Eq(path_term(Path("X", ("t",)), x), x), label="Fix")

    # Unknown sort refused.
    with pytest.raises(CoherentCategoryError):
        cat.obj((Var("z", "NoSuch"),), TOP)

    # Non-functional relations fail with specific failed conditions.
    with pytest.raises(CoherentCategoryError, match="single-valuedness"):
        cat.morphism(plain, plain, (x,), (y,), TOP)
    with pytest.raises(CoherentCategoryError, match="totality"):
        cat.morphism(plain, plain, (x,), (y,), BOTTOM)
    with pytest.raises(CoherentCategoryError, match="target"):
        cat.morphism(plain, fixed, (x,), (y,), Eq(x, y))

    # Variable validation errors.
    with pytest.raises(CoherentCategoryError, match="source variable sorts"):
        cat.morphism(plain, plain, (x, Var("x2", "X")), (y,), TOP)
    with pytest.raises(CoherentCategoryError, match="target variable sorts"):
        cat.morphism(plain, plain, (x,), (y, Var("y2", "X")), TOP)
    with pytest.raises(CoherentCategoryError, match="disjoint"):
        cat.morphism(plain, plain, (x,), (x,), Eq(x, x))

    # Mismatched composition and comparison refused.
    id_x = cat.identity(plain)
    id_fix = cat.identity(fixed)
    with pytest.raises(CoherentCategoryError, match="mismatched middle"):
        cat.compose(id_x, id_fix)
    with pytest.raises(CoherentCategoryError, match="do not share"):
        cat.equal_morphisms(id_x, id_fix)

    # Invalid subobject refused.
    with pytest.raises(CoherentCategoryError, match="does not entail"):
        cat.subobject(fixed, TOP)
    with pytest.raises(CoherentCategoryError):
        cat.subobject(fixed, Eq(Var("missing", "X"), x))
    sub_fix = cat.subobject_top(fixed)
    sub_plain = cat.subobject_top(plain)
    with pytest.raises(CoherentCategoryError, match="different ambient"):
        cat.subobject_le(sub_fix, sub_plain)
    with pytest.raises(CoherentCategoryError, match="different ambient"):
        cat.subobject_meet(sub_fix, sub_plain)
    with pytest.raises(CoherentCategoryError, match="different ambient"):
        cat.subobject_join(plain, (sub_fix,))
    with pytest.raises(CoherentCategoryError, match="does not match morphism target"):
        cat.pullback_subobject(id_x, sub_fix)
    with pytest.raises(CoherentCategoryError, match="do not share target"):
        cat.pullback_cover(id_x, id_fix)


def test_images_unions_distributive_lattice_and_pullback_stability():
    pres, _family, models = examples()[0]  # Involution with all 3-point models
    cat = CoherentCategory(pres)
    objects, morphisms, subobjects = make_involution_family(cat)

    # Check cover / mono classification directly.
    id_x, m_t, m_incl = morphisms[0], morphisms[1], morphisms[2]
    assert cat.is_cover(id_x) and cat.is_mono(id_x)
    assert cat.is_cover(m_t) and cat.is_mono(m_t)
    assert cat.is_mono(m_incl) and not cat.is_cover(m_incl)

    # Full coherent-category axioms check (image factorizations, distributive lattices,
    # pullback stability of empty/binary unions, pullback stability of covers, model agreement).
    report = cat.check_coherent_axioms(morphisms, subobjects, models)
    assert report["passed"] is True
    assert report["factorizations"] == len(morphisms)
    assert report["lattice_triples"] > 0
    assert report["union_pullback_cases"] > 0
    assert report["cover_pullback_cases"] > 0

    # Also test a non-mono projection out of a product object X x X -> X.
    x0, x1, y = Var("x0", "X"), Var("x1", "X"), Var("y", "X")
    pair = cat.obj((x0, x1), TOP, label="X2")
    plain = objects[0]
    proj1 = cat.morphism(pair, plain, (x0, x1), (y,), Eq(y, x0), label="pi1")
    assert cat.is_cover(proj1) and not cat.is_mono(proj1)
    # Disjoint union / join of empty list is bottom.
    assert cat.equal_subobjects(cat.subobject_join(plain, ()), cat.subobject_bottom(plain))
    assert cat.equal_subobjects(
        cat.subobject_meet(cat.subobject_bottom(plain), cat.subobject_top(plain)),
        cat.subobject_bottom(plain),
    )
    # Conjoining And / Or flattening branches covered cleanly.
    nested = cat.obj(
        (x0,),
        And((TOP, Or((BOTTOM, Eq(x0, x0), Or((Eq(x0, x0), BOTTOM)))), And((Eq(x0, x0), TOP)))),
    )
    assert cat.equal_objects(nested, plain)


def test_coherent_functors_and_natural_isomorphisms_match_models():
    pres = _involution()
    cat = CoherentCategory(pres)
    objects, morphisms, _subs = make_involution_family(cat)

    # Match on 2-point and 3-point carriers (2 involutions on 2 pts; 4 involutions on 3 pts).
    for size, expected_models in ((2, 2), (3, 4)):
        res = match_coherent_functors(pres, objects, morphisms, {"X": tuple(range(size))})
        assert res["passed"] is True
        assert res["models"] == expected_models
        assert res["functors"] == expected_models
        assert res["natural_isos_agree"] is True
        assert res["non_models_rejected"] == size**size - expected_models

    # Also test on a multi-sort schema (commuting square) on 2-point sets.
    sq = Presentation(
        "Square",
        ("A", "B", "C", "D"),
        (
            Arrow("f", "A", "B"),
            Arrow("g", "B", "D"),
            Arrow("h", "A", "C"),
            Arrow("k", "C", "D"),
        ),
        ((Path("A", ("f", "g")), Path("A", ("h", "k"))),),
    )
    sq_cat = CoherentCategory(sq)
    a_var, b_var, d_var = Var("a", "A"), Var("b", "B"), Var("d", "D")
    obj_a = sq_cat.obj((a_var,), TOP, label="A")
    obj_b = sq_cat.obj((b_var,), TOP, label="B")
    obj_d = sq_cat.obj((d_var,), TOP, label="D")
    m_f = sq_cat.morphism(
        obj_a, obj_b, (a_var,), (b_var,), Eq(b_var, path_term(Path("A", ("f",)), a_var)), label="f"
    )
    m_g = sq_cat.morphism(
        obj_b, obj_d, (b_var,), (d_var,), Eq(d_var, path_term(Path("B", ("g",)), b_var)), label="g"
    )
    m_gf = sq_cat.compose(m_f, m_g)
    m_kh = sq_cat.morphism(
        obj_a,
        obj_d,
        (a_var,),
        (d_var,),
        Eq(d_var, path_term(Path("A", ("h", "k")), a_var)),
        label="kh",
    )
    assert sq_cat.equal_morphisms(m_gf, m_kh)
    # Single-point carriers: 1 model, 1 functor, 1 natural iso
    sq_res = match_coherent_functors(
        sq, [obj_a, obj_b, obj_d], [m_f, m_g, m_gf], {s: (0,) for s in "ABCD"}
    )
    assert sq_res["passed"] is True and sq_res["models"] == 1
