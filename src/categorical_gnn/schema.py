"""Functorial schemas as coherent theories (Theorem 3.1 of arXiv:2604.15100).

For a small category ``D`` the paper builds a theory ``Sch(D)`` whose sorts are the
objects of ``D``, whose operations are its arrows, and whose sequents state each
commuting triangle. Models in a coherent category ``C`` then correspond to functors
``D → C``. This module builds the same theory from a finite presentation and gives
both directions of the correspondence for ``C`` the category of sets: instances are
models and natural transformations are model homomorphisms.
"""

from __future__ import annotations

from .category import Instance, Path, Presentation
from .logic import TOP, App, Eq, Operation, Sequent, Signature, Term, Theory, Var
from .structures import Structure, operation_table, table_structure


def path_term(path: Path, variable: Var) -> Term:
    """The term that applies the arrows of a path, in order, to a variable."""
    term: Term = variable
    for name in path.arrows:
        term = App(name, (term,))
    return term


def schema_theory(presentation: Presentation) -> Theory:
    """Build ``Sch(D)`` for a presented category ``D``.

    The paper states one sequent per commuting triangle of ``D``. A presentation
    states one per defining equation, which generates the same congruence.
    """
    signature = Signature(
        presentation.objects,
        tuple(Operation(a.name, (a.source,), a.target) for a in presentation.arrows),
    )
    sequents = []
    for index, (left, right) in enumerate(presentation.equations):
        x = Var("x", left.start)
        sequents.append(
            Sequent((x,), TOP, Eq(path_term(left, x), path_term(right, x)), f"path-{index}")
        )
    return Theory(f"Sch({presentation.name})", signature, tuple(sequents))


def instance_to_model(instance: Instance) -> Structure:
    """Read a set-valued functor as a structure for the schema theory."""
    theory = schema_theory(instance.presentation)
    return table_structure(
        theory.signature,
        dict(instance.sets),
        {name: {(x,): y for x, y in mapping.items()} for name, mapping in instance.maps.items()},
    )


def model_to_instance(presentation: Presentation, model: Structure) -> Instance:
    """Read a finite model of the schema theory as a set-valued functor.

    Building the instance checks the path equations, so this fails with
    :class:`~categorical_gnn.category.CategoryError` when the structure is not a model.
    """
    return Instance(
        presentation,
        {obj: model.elements(obj) for obj in presentation.objects},
        {
            arrow.name: {x: y for (x,), y in operation_table(model, arrow.name).items()}
            for arrow in presentation.arrows
        },
    )
