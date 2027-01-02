"""The crosswalk to FEP_Formal, the Lean declaration parser and the ontology report.

The guards are generic. Every entry of the real crosswalk is mutated in turn, and each
mutation must be reported, so a missing declaration or an unresolvable Python path fails
whichever entry carries it. Nothing here compiles Lean: declarations are read from the
packaged ``.lean`` sources as text.
"""

import hashlib
import sys
import textwrap
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path

import pytest
import yaml

from categorical_gnn import analysis, gnn_io
from categorical_gnn import fep_formal_bridge as bridge
from categorical_gnn.fep_formal_bridge import (
    BridgeError,
    Crosswalk,
    commit_from_direct_url,
    crosswalk_path,
    formal_root,
    installed_revision,
    lean_declarations,
    load_crosswalk,
    ontology_conformance,
    resolve_python,
    verify_crosswalk,
)
from categorical_gnn.markov import (
    FiniteKernel,
    FiniteLaw,
    GenerativeModel,
    predicted_outcome,
    predicted_state,
    predictive,
)

CROSSWALK = load_crosswalk()
PIN = "df800b541483e3fc8d9d65564679a32cfa5e8279"

REQUIRED_LEAN = {
    "FEP.FiniteLaw",
    "FEP.FiniteKernel",
    "FEP.FiniteKernel.comp",
    "FEP.FiniteKernel.identity",
    "FEP.FiniteKernel.predictive",
    "FEP.FiniteKernel.posterior",
    "FEP.FiniteKernel.comp_assoc",
    "FEPComposed.FiniteKernelCategory.finKernCat_id_comp",
    "FEPComposed.FiniteKernelCategory.finKernCat_comp_id",
    "FEPComposed.FiniteKernelCategory.finKernCat_assoc",
    "FEPComposed.FiniteKernelCategory.FinKernCat",
    "FEPComposed.FiniteKernelCategory.finiteKernelCategory",
    "FEPComposed.FiniteKernelCategory.predictiveFunctor",
    "FEP.ActiveInference.GenerativeModel",
    "FEP.ActiveInference.variationalFreeEnergy",
    "FEP.ActiveInference.expectedFreeEnergy",
    "FEP.ActiveInference.risk",
    "FEP.ActiveInference.ambiguity",
    "FEP.ActiveInference.outcomeSurprisal_le_variationalFreeEnergy",
    "FEP.ActiveInference.expectedFreeEnergy_eq_risk_add_ambiguity",
    "FEP.GnnDocument.GnnDocument",
    "FEP.GnnDenotation.DiscreteConforms",
    "FEP.GnnDenotation.denoteDiscrete",
}


def single(entry) -> Crosswalk:
    return Crosswalk(CROSSWALK.version, CROSSWALK.revision, (entry,))


# --- the crosswalk file --------------------------------------------------------------------


def test_the_crosswalk_pins_the_revision_and_covers_the_required_declarations():
    assert CROSSWALK.version == "2.2.0" and CROSSWALK.revision == PIN
    declared = {e.lean_declaration for e in CROSSWALK.entries if e.lean_declaration}
    assert declared >= REQUIRED_LEAN
    assert len({e.id for e in CROSSWALK.entries}) == len(CROSSWALK.entries)
    assert crosswalk_path().name == "crosswalk.yaml"


def test_the_gap_with_no_lean_counterpart_is_recorded():
    gaps = {e.id: e for e in CROSSWALK.entries if e.status == "no-lean-counterpart"}
    assert {"schema_theory", "hard_code", "impose_equation", "evaluation_reduct"} <= set(gaps)
    for entry in gaps.values():
        assert entry.lean_declaration is None and entry.lean_file is None
        assert entry.kind is None and entry.relation is None and entry.source
    assert "Theorem 3.1" in gaps["schema_theory"].source
    assert "Theorem 3.7" in gaps["hard_code"].source
    assert "Theorem 4.14" in gaps["impose_equation"].source


def test_every_lean_entry_carries_a_known_kind_relation_and_status():
    for entry in CROSSWALK.entries:
        if entry.lean_declaration is not None:
            assert entry.status == "lean-checked-upstream"
            assert entry.kind in bridge.KINDS and entry.relation in bridge.RELATIONS
            assert entry.note.endswith(".")


def test_verify_crosswalk_finds_no_problems():
    assert verify_crosswalk() == []


def test_same_name_with_a_stronger_hypothesis_needs_source_review(tmp_path):
    entries = {entry.id: entry for entry in CROSSWALK.entries}
    definition = entries["kernel_posterior"]
    theorem = entries["kernel_posterior_mul_predictive"]

    prior = FiniteLaw.from_tensor(("x0", "x1"), (F(1, 4), F(3, 4)))
    kernel = FiniteKernel.from_tensor(prior.support, ("y0", "y1"), ((1, 0), (0, 1)))
    # The instance passes at evidence below the newly required lower bound.
    assert predictive(prior, kernel)("y0") == F(1, 4)
    assert resolve_python(theorem.python)(prior, kernel, "y0")

    source = tmp_path / theorem.lean_file
    original = (formal_root() / theorem.lean_file).read_bytes()
    source.write_bytes(original)
    cache = {}
    for entry in (definition, theorem):
        assert bridge._check_lean(entry, tmp_path, cache) == []

    binder = b"(hy : 0 < predictive prior kernel y) (x :"
    stronger = b"(hy : 0 < predictive prior kernel y) (_tight : 1 / 2 < predictive prior kernel y)"
    changed = original.replace(binder, stronger + b" (x :", 1)
    assert changed != original
    source.write_bytes(changed)

    # The unchanged name and kind still resolve, but neither reviewed row accepts the file.
    cache = {}
    assert any(
        d.name == theorem.lean_declaration and d.kind == theorem.kind
        for d in lean_declarations(source)
    )
    for entry in (definition, theorem):
        assert any(
            f"{entry.lean_declaration} in {entry.lean_file} needs source review" in problem
            for problem in bridge._check_lean(entry, tmp_path, cache)
        )

    # Refreshing both fingerprints is not a review of the stronger hypothesis.
    digest = hashlib.sha256(changed).hexdigest()
    cache = {}
    refreshed_definition = replace(definition, reviewed_source_sha256=digest)
    assert bridge._check_lean(refreshed_definition, tmp_path, cache) == []
    refreshed = replace(theorem, reviewed_source_sha256=digest)
    assert any(
        "reviewed_statement does not match the declaration header" in problem
        for problem in bridge._check_lean(refreshed, tmp_path, cache)
    )
    assert theorem.reviewed_statement is not None
    reviewed = " ".join(theorem.reviewed_statement.split()).replace(
        binder.decode(), (stronger + b" (x :").decode()
    )
    assert (
        bridge._check_lean(replace(refreshed, reviewed_statement=reviewed), tmp_path, cache) == []
    )


# --- generic guards: every entry, mutated, is caught ---------------------------------------


@pytest.mark.parametrize(
    "entry", [e for e in CROSSWALK.entries if e.lean_declaration], ids=lambda e: e.id
)
def test_only_a_second_declaration_of_the_same_qualified_name_is_ambiguous(entry, tmp_path):
    source = tmp_path / entry.lean_file
    source.parent.mkdir(parents=True, exist_ok=True)
    original = (formal_root() / entry.lean_file).read_bytes()
    name = entry.lean_declaration
    declaration = f"def _root_.{name} : Nat := 0"
    other_scope = f"def _root_.Other.{name} : Nat := 0"
    # Neither text inside a string nor the same name in a different namespace counts.
    distinct = original + f'\ndef message : String := "\n{declaration}\n"\n{other_scope}\n'.encode()
    source.write_bytes(distinct)
    unreviewed = replace(entry, reviewed_statement=None, reviewed_source_sha256=None)
    assert bridge._check_lean(unreviewed, tmp_path, {}) == []
    source.write_bytes(distinct + f"{declaration}\n".encode())
    assert any("is ambiguous" in p for p in bridge._check_lean(entry, tmp_path, {}))


@pytest.mark.parametrize(
    "entry", [e for e in CROSSWALK.entries if e.reviewed_statement], ids=lambda e: e.id
)
def test_each_reviewed_header_needs_an_explicit_supported_type(entry, tmp_path):
    source = tmp_path / entry.lean_file
    source.parent.mkdir(parents=True, exist_ok=True)
    original = (formal_root() / entry.lean_file).read_bytes()
    # A type annotation containing an assignment is outside the reviewed grammar.
    prefix = f"{entry.kind} {entry.lean_declaration.rsplit('.', 1)[1]} ".encode()
    changed = original.replace(prefix, prefix + b"(extra : let T := Nat; T) ", 1)
    assert changed != original
    source.write_bytes(changed)
    refreshed = replace(entry, reviewed_source_sha256=hashlib.sha256(changed).hexdigest())
    for recorded in (entry.reviewed_statement, "malformed"):
        assert any(
            "cannot identify a supported declaration header" in p
            for p in bridge._check_lean(
                replace(refreshed, reviewed_statement=recorded), tmp_path, {}
            )
        )
    source.write_bytes(original + b"\xff")
    assert any("decode" in p for p in bridge._check_lean(entry, tmp_path, {}))


@pytest.mark.parametrize("entry", CROSSWALK.entries, ids=lambda e: e.id)
def test_an_unresolvable_python_path_fails_for_any_entry(entry):
    broken = replace(entry, python=entry.python + "_that_does_not_exist")
    problems = verify_crosswalk(single(broken))
    assert any(f"entry {entry.id}" in p and "does not resolve" in p for p in problems)
    elsewhere = replace(entry, python="categorical_gnn.no_such_module.thing")
    assert any("does not resolve" in p for p in verify_crosswalk(single(elsewhere)))


@pytest.mark.parametrize(
    "entry", [e for e in CROSSWALK.entries if e.lean_declaration], ids=lambda e: e.id
)
def test_a_missing_declaration_fails_for_any_entry(entry):
    missing = replace(entry, lean_declaration=entry.lean_declaration + "_that_is_not_declared")
    assert any("is not declared" in p for p in verify_crosswalk(single(missing)))
    wrong_file = replace(entry, lean_file="no_such_file.lean")
    assert any("not in the installed package" in p for p in verify_crosswalk(single(wrong_file)))
    other = (
        "finite_probability.lean"
        if entry.lean_file != "finite_probability.lean"
        else "active_inference.lean"
    )
    assert any(
        "is not declared" in p for p in verify_crosswalk(single(replace(entry, lean_file=other)))
    )
    kinds = bridge.KINDS - {entry.kind}
    assert all(
        any("is declared as" in p for p in verify_crosswalk(single(replace(entry, kind=k))))
        for k in kinds
    )


def test_a_lean_file_outside_the_package_is_refused():
    entry = next(e for e in CROSSWALK.entries if e.lean_declaration)
    escaped = replace(entry, lean_file="../__init__.py")
    assert any("not in the installed package" in p for p in verify_crosswalk(single(escaped)))


def test_field_consistency_is_checked():
    lean = next(e for e in CROSSWALK.entries if e.lean_declaration)
    gap = next(e for e in CROSSWALK.entries if e.status == "no-lean-counterpart")
    cases = [
        replace(lean, status="made-up"),
        replace(lean, kind="nonsense"),
        replace(lean, relation="nonsense"),
        replace(lean, lean_declaration=None),
        replace(lean, lean_file=None),
        replace(gap, lean_declaration="FEP.FiniteLaw"),
        replace(gap, lean_file="finite_probability.lean"),
        replace(lean, python="categorical_gnn.markov.ZERO"),
    ]
    for case in cases:
        assert verify_crosswalk(single(case)), case
    twice = Crosswalk(CROSSWALK.version, CROSSWALK.revision, (lean, lean))
    assert any("duplicate id" in p for p in verify_crosswalk(twice))


@pytest.mark.parametrize(
    "reviewed", [e for e in CROSSWALK.entries if e.reviewed_source_sha256], ids=lambda e: e.id
)
def test_source_review_fields_require_a_complete_fingerprint_on_a_lean_entry(reviewed):
    gap = next(e for e in CROSSWALK.entries if e.status == "no-lean-counterpart")
    cases = [
        (replace(reviewed, reviewed_statement=None), "requires both"),
        (replace(reviewed, reviewed_statement="   "), "requires both"),
        (replace(reviewed, reviewed_statement="malformed"), "reviewed_statement does not match"),
        (replace(reviewed, reviewed_source_sha256=None), "requires both"),
        (replace(reviewed, reviewed_source_sha256=""), "requires both"),
        (replace(reviewed, reviewed_source_sha256="0" * 63), "not a lowercase SHA-256 digest"),
        (
            replace(
                gap,
                reviewed_statement=reviewed.reviewed_statement,
                reviewed_source_sha256=reviewed.reviewed_source_sha256,
            ),
            "requires a lean-checked-upstream entry",
        ),
    ]
    for entry, message in cases:
        assert any(message in problem for problem in verify_crosswalk(single(entry)))


def test_mandatory_source_review_cannot_be_removed_from_any_mapping():
    names = {"FEP.FiniteKernel.posterior", "FEP.FiniteKernel.posterior_mul_predictive"}
    entries = [e for e in CROSSWALK.entries if e.lean_declaration in names]
    assert {e.lean_declaration for e in entries} == names
    for entry in entries:
        assert entry.reviewed_source_sha256 and entry.reviewed_statement
        stripped = replace(entry, reviewed_statement=None, reviewed_source_sha256=None)
        assert any("requires both" in p for p in verify_crosswalk(single(stripped)))


def test_the_pin_is_checked_against_the_installed_package():
    wrong_version = Crosswalk("0.0.1", CROSSWALK.revision, ())
    wrong_commit = Crosswalk(CROSSWALK.version, "0" * 40, ())
    short = Crosswalk(CROSSWALK.version, "2dfd560", ())
    assert any("is not the pin 0.0.1" in p for p in verify_crosswalk(wrong_version))
    assert any("commit" in p and "is not the pin" in p for p in verify_crosswalk(wrong_commit))
    assert any("full git commit" in p for p in verify_crosswalk(short))


# --- installed revision --------------------------------------------------------------------


def test_installed_revision_reports_version_and_commit():
    report = installed_revision()
    assert report.version == "2.2.0" and report.commit == PIN
    assert report.version_matches and report.commit_matches is True
    assert report.pinned_commit == PIN and report.pinned_version == "2.2.0"
    off = installed_revision(Crosswalk("2.2.0", "1" * 40, ()))
    assert off.commit_matches is False and off.version_matches


def test_a_distribution_without_a_git_record_has_no_commit_and_no_verdict():
    report = installed_revision(distribution="pytest")
    assert report.commit is None and report.commit_matches is None and not report.version_matches
    with pytest.raises(BridgeError, match="not installed"):
        installed_revision(distribution="no-such-distribution-anywhere")


def test_direct_url_parsing():
    assert commit_from_direct_url(None) is None
    assert commit_from_direct_url('{"url": "x", "vcs_info": {"commit_id": "abc"}}') == "abc"
    assert commit_from_direct_url('{"url": "x", "dir_info": {}}') is None
    assert commit_from_direct_url("[]") is None
    with pytest.raises(BridgeError, match="not JSON"):
        commit_from_direct_url("{")


# --- the packaged Lean sources and the declaration parser ----------------------------------


def test_the_formal_root_holds_the_lean_sources():
    root = formal_root()
    assert (root / "finite_probability.lean").is_file()
    assert (root / "compositions" / "finite_kernel_category.lean").is_file()


def names(path: Path) -> dict[str, str]:
    return {d.name: d.kind for d in lean_declarations(path)}


def test_declarations_of_the_real_files_carry_their_namespaces():
    root = formal_root()
    prob = names(root / "finite_probability.lean")
    assert prob["FEP.FiniteLaw"] == "structure" and prob["FEP.FiniteKernel"] == "structure"
    assert prob["FEP.FiniteKernel.comp"] == "def"
    assert prob["FEP.FiniteKernel.comp_assoc"] == "theorem"
    assert prob["FEP.FiniteLaw.pointMass"] == "def"
    category = names(root / "compositions" / "finite_kernel_category.lean")
    ns = "FEPComposed.FiniteKernelCategory."
    assert category[ns + "finiteKernelCategory"] == "instance"
    assert category[ns + "FinKernCat"] == "structure"
    assert category[ns + "predictiveFunctor"] == "def"
    denotation = names(root / "gnn_denotation.lean")
    assert denotation["FEP.GnnDenotation.denoteDiscrete"] == "def"
    assert denotation["FEP.GnnDenotation.DiscreteConforms"] == "structure"
    document = names(root / "gnn_document.lean")
    assert document["FEP.GnnDocument.GnnDocument"] == "structure"
    assert document["FEP.GnnDocument.WellFormed"] == "def"


def test_every_packaged_lean_file_parses_and_covers_the_upstream_theorem_roster():
    from fep_formal.formal.declarations import composed_theorem_declarations

    root = formal_root()
    files = [*root.glob("*.lean"), *root.glob("compositions/*.lean")]
    assert len(files) > 50
    found: set[str] = set()
    for file in files:
        found |= {d.name for d in lean_declarations(file) if d.kind == "theorem"}
    assert composed_theorem_declarations() <= found


def test_the_parser_on_a_lean_file_with_every_form(tmp_path):
    source = tmp_path / "sample.lean"
    source.write_text(
        textwrap.dedent(
            """\
            module
            @[expose] public section

            /-! A module doc mentioning theorem notThis and namespace Nope. -/

            namespace Outer.Inner

            /-- Doc with /- nested -/ comment and def alsoNot. -/
            structure Thing (α : Type*) where
              x : α

            -- def commented_out : Nat := 0
            noncomputable def usual : Nat := 0
            private theorem hidden : True := trivial
            @[simp]
            theorem tagged : True := trivial
            @[simp] protected theorem both : True := trivial
            public noncomputable def pub : Nat := 1
            abbrev Short := Nat
            instance : Inhabited Nat := ⟨0⟩
            instance named : Inhabited Bool := ⟨true⟩
            theorem _root_.Escaped.thing : True := trivial
            def withUniverse.{u} : Nat := 0
            def text : String := "a -- not a comment /- nor this"
            lemma older : True := trivial

            section Local
            def insideSection : Nat := 2
            end Local

            namespace Deeper
            theorem deepest : True := trivial
            end Deeper

            end Outer.Inner

            def afterward : Nat := 3
            """
        )
    )
    found = {d.name: d for d in lean_declarations(source)}
    assert set(found) == {
        "Outer.Inner.Thing",
        "Outer.Inner.usual",
        "Outer.Inner.hidden",
        "Outer.Inner.tagged",
        "Outer.Inner.both",
        "Outer.Inner.pub",
        "Outer.Inner.Short",
        "Outer.Inner.named",
        "Escaped.thing",
        "Outer.Inner.withUniverse",
        "Outer.Inner.text",
        "Outer.Inner.older",
        "Outer.Inner.insideSection",
        "Outer.Inner.Deeper.deepest",
        "afterward",
    }
    assert found["Outer.Inner.hidden"].private and not found["Outer.Inner.usual"].private
    assert found["Outer.Inner.older"].kind == "theorem" and found["Outer.Inner.Short"].kind == "def"
    assert found["Outer.Inner.Thing"].line == 9 and found["afterward"].line == 37


def test_a_private_declaration_cannot_be_the_target_of_an_entry():
    root = formal_root()
    private = [
        (file, d)
        for file in root.glob("*.lean")
        for d in lean_declarations(file)
        if d.private and d.kind == "theorem"
    ]
    assert private, "the packaged sources contain private theorems"
    file, declaration = private[0]
    entry = replace(
        CROSSWALK.entries[0],
        lean_declaration=declaration.name,
        lean_file=file.name,
        kind="theorem",
    )
    assert any("is private" in p for p in verify_crosswalk(single(entry)))


def test_scope_errors_are_reported(tmp_path):
    for body, message in [
        ("end\n", "without an open scope"),
        ("namespace A\nend B\n", "closes A"),
        ("section\nend X\n", "closes section"),
    ]:
        file = tmp_path / "bad.lean"
        file.write_text(body)
        with pytest.raises(BridgeError, match=message):
            lean_declarations(file)
    entry = next(e for e in CROSSWALK.entries if e.lean_declaration)
    (tmp_path / "bad_scope.lean").write_text("end\n")
    # A file that cannot be parsed is a reported problem, not an exception.
    assert bridge._check_lean(
        replace(entry, lean_file="bad_scope.lean", lean_declaration="X"),
        tmp_path,
        {},
    )[0].startswith("bad_scope.lean:1")


# --- resolving Python paths ----------------------------------------------------------------


def test_resolve_python_follows_attributes_after_the_longest_module():
    assert resolve_python("categorical_gnn.markov") is sys.modules["categorical_gnn.markov"]
    assert resolve_python("categorical_gnn.markov.FiniteLaw.point_mass") == FiniteLaw.point_mass
    with pytest.raises(ModuleNotFoundError):
        resolve_python("module_that_is_not_anywhere.thing")
    with pytest.raises(AttributeError):
        resolve_python("categorical_gnn.markov.FiniteLaw.nothing_here")


def test_resolve_python_does_not_hide_a_broken_import_inside_an_existing_module(tmp_path):
    (tmp_path / "bridge_probe_pkg.py").write_text("import a_dependency_that_is_not_installed\n")
    sys.path.insert(0, str(tmp_path))
    try:
        with pytest.raises(ModuleNotFoundError, match="a_dependency_that_is_not_installed"):
            resolve_python("bridge_probe_pkg.thing")
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("bridge_probe_pkg", None)


# --- loading ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("- a\n- b\n", "entries list"),
        ("entries: [1]\n", "not a mapping"),
        ("entries: [{id: x}]\n", "python"),
        ("entries: [{id: x, python: p, status: s}]\n", "note"),
        ("entries: [{id: x, python: p, status: s, note: n, kind: ''}]\n", "kind"),
        ("entries: [", "cannot read"),
    ],
)
def test_malformed_crosswalks_are_refused(tmp_path, text, message):
    path = tmp_path / "crosswalk.yaml"
    path.write_text(text)
    with pytest.raises(BridgeError, match=message):
        load_crosswalk(path)
    with pytest.raises(BridgeError, match="cannot read"):
        load_crosswalk(tmp_path / "absent.yaml")


def test_a_minimal_crosswalk_loads_and_verifies_clean(tmp_path):
    path = tmp_path / "crosswalk.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "fep_formal_version": "2.2.0",
                "fep_formal_revision": PIN,
                "entries": [
                    {
                        "id": "law",
                        "python": "categorical_gnn.markov.FiniteLaw",
                        "lean_declaration": "FEP.FiniteLaw",
                        "lean_file": "finite_probability.lean",
                        "kind": "structure",
                        "relation": "mirrors",
                        "status": "lean-checked-upstream",
                        "note": "A law.",
                    }
                ],
            }
        )
    )
    assert verify_crosswalk(load_crosswalk(path)) == []


# --- ontology conformance ------------------------------------------------------------------


def test_the_pomdp_exemplar_binds_c_to_log_preferences_and_is_not_normalized():
    report = ontology_conformance(gnn_io.load("actinf_pomdp_agent"))
    bound = {b.variable: (b.bound_term, b.satisfied) for b in report.bindings}
    assert bound["C"] == ("LogPreferenceVector", False)
    assert all(bound[v][1] for v in "ABDE")
    by_tensor = {t.variable: t for t in report.tensors}
    assert all(t.dims_match for t in by_tensor.values())
    assert by_tensor["A"].normalized is True
    assert [by_tensor[v].normalized for v in "BCDE"] == [False] * 4
    assert by_tensor["B"].normalized_action_first is True
    assert "sums to 6/5" in by_tensor["C"].detail and "99999/100000" in by_tensor["D"].detail
    assert not report.conforms_on_checked_terms
    facts = report.facts()
    assert any(
        f.startswith("C: DiscreteConforms requires Preferences; bound to LogPreferenceVector")
        for f in facts
    )
    assert any("Read action-first" in f for f in facts)


def test_models_without_the_discrete_family_tensors_report_what_is_absent():
    report = ontology_conformance(gnn_io.load("hmm_baseline"))
    by_tensor = {t.variable: t for t in report.tensors}
    assert not by_tensor["B"].dims_match and by_tensor["B"].dims == (4, 4)
    assert not by_tensor["C"].present and not by_tensor["E"].present
    assert by_tensor["C"].detail == "no tensor in the model"
    assert by_tensor["A"].normalized is True and by_tensor["D"].normalized is True
    assert {b.variable: b.bound_term for b in report.bindings}["A"] == "EmissionMatrix"
    assert {b.variable: b.bound_term for b in report.bindings}["C"] is None
    assert not report.conforms_on_checked_terms


@pytest.mark.parametrize("name", ["markov_chain", "simple_mdp", "static_perception"])
def test_repository_models_report_without_error(name):
    report = ontology_conformance(gnn_io.load(name))
    assert len(report.bindings) == 5 and len(report.tensors) == 5
    assert not report.conforms_on_checked_terms
    assert len(report.facts()) == 11


def test_well_formedness_is_evaluated_for_every_repository_model():
    by_name = {
        path.stem: ontology_conformance(gnn_io.load(path)).well_formed_problems
        for path in analysis.model_paths()
    }
    # Three real files are not well formed: InitialParameterization entries for tensors
    # the StateSpaceBlock never declares, an ActInfOntologyAnnotation binding for an
    # undeclared variable, and ActInfOntologyAnnotation placed after ModelParameters.
    assert by_name["bnlearn_causal_model"] == (
        "InitialParameterization variable 'C' is not declared",
        "InitialParameterization variable 'D' is not declared",
    )
    assert by_name["precision_weighted"] == (
        "ActInfOntologyAnnotation variable 't' is not declared",
    )
    assert by_name["categorical_smoothing"] == (
        "section 'actInfOntologyAnnotation' is out of canonical order or repeated",
    )
    not_well_formed = {"bnlearn_causal_model", "categorical_smoothing", "precision_weighted"}
    for name, problems in by_name.items():
        assert bool(problems) == (name in not_well_formed)


def lean_exemplar(tmp_path: Path) -> gnn_io.GnnModel:
    """The tensors and ontology bindings of ``symBoolDoc`` in ``gnn_denotation.lean``."""
    path = tmp_path / "symBool.md"
    path.write_text(
        textwrap.dedent("""\
            ## GNNSection
            symBool

            ## GNNVersionAndFlags
            GNN v1

            ## ModelName
            symBool

            ## StateSpaceBlock
            A[2,2]
            B[2,2,2]
            C[2]
            D[2]
            E[2]

            ## Connections
            D>A
            """),
        encoding="utf-8",
    )
    half = (0.5, 0.5)
    return gnn_io.GnnModel(
        name="symBool",
        section="FepLeanSymmetricBool",
        path=path,
        sha256="",
        connections=(),
        tensors={
            "A": (half, half),
            "B": ((half, half), (half, half)),
            "C": half,
            "D": half,
            "E": (0.25, 0.75),
        },
        ontology={
            "A": "LikelihoodMatrix",
            "B": "TransitionMatrix",
            "C": "Preferences",
            "D": "PriorOverHiddenStates  # prior",
            "E": "Habit",
        },
    )


def test_the_lean_exemplar_conforms_and_its_predictions_match_the_lean_corollaries(tmp_path):
    exemplar = lean_exemplar(tmp_path)
    report = ontology_conformance(exemplar)
    assert report.conforms_on_checked_terms
    assert {b.variable: b.bound_term for b in report.bindings}["D"] == "PriorOverHiddenStates"
    tensors = exemplar.tensors
    model = GenerativeModel.from_tensors(
        A=tensors["A"], B=tensors["B"], C=tensors["C"], D=tensors["D"], E=tensors["E"]
    )
    fair = FiniteLaw.uniform(model.states)
    fair_outcome = FiniteLaw.uniform(model.outcomes)
    for policy in model.policies:  # symBoolDoc_predictedState and symBoolDoc_predictedOutcome
        assert predicted_state(model, policy) == fair
        assert predicted_outcome(model, policy) == fair_outcome
    assert model.policy_prior.mass == {"u0": F(1, 4), "u1": F(3, 4)}


def test_unreadable_and_malformed_tensors_are_reported(tmp_path):
    base = lean_exemplar(tmp_path)
    text = replace(base, tensors={**base.tensors, "C": ("a", "b")})
    negative = replace(base, tensors={**base.tensors, "E": (1.5, -0.5)})
    wrong_size = replace(base, tensors={**base.tensors, "D": (1.0,)})
    assert {t.variable: t for t in ontology_conformance(text).tensors}["C"].detail.startswith(
        "unreadable"
    )
    assert "negative" in {t.variable: t for t in ontology_conformance(negative).tensors}["E"].detail
    sized = {t.variable: t for t in ontology_conformance(wrong_size).tensors}["D"]
    assert not sized.dims_match and sized.normalized is None
    no_a = replace(base, tensors={"D": (0.5, 0.5)})
    assert not {t.variable: t for t in ontology_conformance(no_a).tensors}["D"].dims_match
    assert not ontology_conformance(text).conforms_on_checked_terms


def test_an_empty_tensor_is_a_dimension_mismatch(tmp_path):
    base = lean_exemplar(tmp_path)
    empty = replace(base, tensors={**base.tensors, "A": ()})
    checked = {t.variable: t for t in ontology_conformance(empty).tensors}["A"]
    assert checked.present and checked.dims == (0,) and not checked.dims_match
