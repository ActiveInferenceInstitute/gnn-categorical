"""Shared small structures for the test suite. Every fixture is real data."""

import pytest

from categorical_gnn.category import Arrow, Path, Presentation
from categorical_gnn.logic import Operation, Predicate, Signature
from categorical_gnn.structures import table_structure


@pytest.fixture(
    params=[
        # The matplotlibrc of the container in which the gate first failed: Inter ahead of
        # the generic family, no hinting, 200 dpi. Where Inter is not installed the family
        # falls through to DejaVu Sans, and the hinting still changes every glyph.
        {
            "font.family": ["Inter", "sans-serif", "DejaVu Sans"],
            "text.hinting": "no_hinting",
            "figure.dpi": 200,
        },
        # A narrower serif face at another size. Matplotlib ships STIXGeneral, so this
        # setting changes text metrics on every machine.
        {"font.family": "STIXGeneral", "font.size": 12, "text.hinting": "no_hinting"},
    ],
    ids=["container-inter", "stix"],
)
def foreign_rc(request: pytest.FixtureRequest) -> dict[str, object]:
    """Matplotlib settings a caller may have in force that the package's figures must ignore."""
    settings: dict[str, object] = request.param
    return settings


@pytest.fixture
def graph_schema() -> Presentation:
    """Two objects and two parallel arrows: the schema of directed graphs."""
    return Presentation("Graph", ("E", "V"), (Arrow("src", "E", "V"), Arrow("tgt", "E", "V")))


@pytest.fixture
def involution_schema() -> Presentation:
    """One object with an arrow that is its own inverse."""
    return Presentation(
        "Involution",
        ("X",),
        (Arrow("t", "X", "X"),),
        ((Path("X", ("t", "t")), Path("X")),),
    )


@pytest.fixture
def pointed_signature() -> Signature:
    return Signature(
        ("X",),
        (Operation("f", ("X",), "X"),),
        (Predicate("P", ("X",)),),
    )


@pytest.fixture
def cycle3(pointed_signature):
    """A three-cycle with one marked point."""
    return table_structure(
        pointed_signature,
        {"X": (0, 1, 2)},
        {"f": {(0,): 1, (1,): 2, (2,): 0}},
        {"P": {(0,)}},
    )
