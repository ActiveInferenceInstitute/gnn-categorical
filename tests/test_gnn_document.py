"""The GNN markdown section parser and its Lean `GnnDocument` literal renderer."""

import pytest

from categorical_gnn import gnn_document as gd

SAMPLE = """\
## GNNSection
ExampleModel

## GNNVersionAndFlags
GNN v1 ActInfPOMDP

## ModelName
Example Model

## ModelAnnotation
A short annotation with a "quoted" word and a
second line.

## StateSpaceBlock
A[3,2,type=int]    # likelihood
s[3,1]
flag[2,type=bool]

## Connections
A>s
s-flag:feedback

## InitialParameterization
A={
  (0.5, 0.5)
}
D={(1.0)}

## Equations
t = t + 1

## Time
Static
ModelTimeHorizon=Unbounded

## ActInfOntologyAnnotation
A=LikelihoodMatrix
s=HiddenState

## ModelParameters
num_hidden_states: 3
num_obs: 3

## Footer
Example Model - GNN Representation

## Signature
Checksum: abc123
"""


def test_every_section_kind_parses_in_document_order():
    sections = gd.parse_document(SAMPLE)
    assert [s.kind for s in sections] == [
        "gnnSection",
        "gnnVersionAndFlags",
        "modelName",
        "modelAnnotation",
        "stateSpaceBlock",
        "connections",
        "initialParameterization",
        "equations",
        "time",
        "actInfOntologyAnnotation",
        "modelParameters",
        "footer",
        "signature",
    ]

    by_kind = {s.kind: s.payload for s in sections}
    assert by_kind["gnnSection"] == "ExampleModel"
    assert by_kind["gnnVersionAndFlags"] == ("v1", ("ActInfPOMDP",))
    assert by_kind["modelName"] == "Example Model"
    assert by_kind["modelAnnotation"] == (
        'A short annotation with a "quoted" word and a\nsecond line.'
    )

    decls = by_kind["stateSpaceBlock"]
    assert decls == (
        gd.Decl("A", (gd.Dim("lit", 3), gd.Dim("lit", 2)), "intT"),
        gd.Decl("s", (gd.Dim("lit", 3), gd.Dim("lit", 1)), "floatT"),
        gd.Decl("flag", (gd.Dim("lit", 2),), "boolT"),
    )

    conns = by_kind["connections"]
    assert conns == (
        gd.Connection("A", "directed", "s", None),
        gd.Connection("s", "undirected", "flag", "feedback"),
    )

    entries = by_kind["initialParameterization"]
    assert entries == (
        gd.ParamEntry("A", "{ (0.5, 0.5) }"),
        gd.ParamEntry("D", "{(1.0)}"),
    )

    assert by_kind["equations"] == "t = t + 1"

    times = by_kind["time"]
    assert times == (
        gd.TimeEntry("Static", None),
        gd.TimeEntry("ModelTimeHorizon", "Unbounded"),
    )

    bindings = by_kind["actInfOntologyAnnotation"]
    assert bindings == (
        gd.Binding("A", "LikelihoodMatrix"),
        gd.Binding("s", "HiddenState"),
    )

    parameters = by_kind["modelParameters"]
    assert parameters == (
        gd.Parameter("num_hidden_states", "3"),
        gd.Parameter("num_obs", "3"),
    )

    assert by_kind["footer"] == "Example Model - GNN Representation"
    assert by_kind["signature"] == "Checksum: abc123"


def test_a_dim_reference_a_float_declaration_and_an_empty_flag_list_parse():
    sections = gd.parse_document(
        "## GNNVersionAndFlags\nGNN v1.0\n\n## StateSpaceBlock\npi[n_actions,type=float]\n"
    )
    by_kind = {s.kind: s.payload for s in sections}
    assert by_kind["gnnVersionAndFlags"] == ("v1_0", ())
    assert by_kind["stateSpaceBlock"] == (gd.Decl("pi", (gd.Dim("ref", "n_actions"),), "floatT"),)


def test_an_unknown_section_header_is_rejected():
    with pytest.raises(ValueError, match="unknown GNN section header"):
        gd.parse_document("## NotASection\nbody\n")


def test_a_malformed_state_space_declaration_is_rejected():
    with pytest.raises(ValueError, match="cannot parse a StateSpaceBlock declaration"):
        gd.parse_document("## StateSpaceBlock\nnoBrackets\n")


def test_a_malformed_connections_edge_is_rejected():
    with pytest.raises(ValueError, match="cannot parse a Connections edge"):
        gd.parse_document("## Connections\njust a word\n")


def test_a_malformed_initial_parameterization_entry_is_rejected():
    with pytest.raises(ValueError, match="cannot parse an InitialParameterization entry"):
        gd.parse_document("## InitialParameterization\nnotAnEntry\n")


def test_a_tuple_parameterization_payload_is_accepted():
    sections = gd.parse_document(
        "## InitialParameterization\nA=((0.875, 0.125), (0.125, 0.875))\nD=(0.75, 0.25)\n"
    )
    (section,) = [s for s in sections if s.kind == "initialParameterization"]
    assert [(entry.var_name, entry.payload) for entry in section.payload] == [
        ("A", "((0.875, 0.125), (0.125, 0.875))"),
        ("D", "(0.75, 0.25)"),
    ]


def test_a_malformed_version_body_is_rejected():
    with pytest.raises(ValueError, match="cannot parse a GNNVersionAndFlags body"):
        gd.parse_document("## GNNVersionAndFlags\nv1\n")
    with pytest.raises(ValueError, match="cannot parse a GNNVersionAndFlags body"):
        gd.parse_document("## GNNVersionAndFlags\nGNN\n")


def test_load_document_reads_a_file(tmp_path):
    path = tmp_path / "model.md"
    path.write_text("## ModelName\nFrom Disk\n", encoding="utf-8")
    sections = gd.load_document(path)
    assert sections == (gd.Section("modelName", "From Disk"),)
    assert gd.load_document(str(path)) == sections


def test_render_document_produces_the_expected_lean_literal():
    sections = gd.parse_document(SAMPLE)
    text = gd.render_document(sections, "exampleDoc")
    assert text.startswith("def exampleDoc : GnnDocument where\n  sections :=\n    [ ")
    assert text.endswith(" ]")
    assert '.gnnSection "ExampleModel"' in text
    assert '.gnnVersionAndFlags .v1 ["ActInfPOMDP"]' in text
    assert (
        '.modelAnnotation "A short annotation with a \\"quoted\\" word and a\\nsecond line."'
        in text
    )
    assert '⟨"A", [.lit 3, .lit 2], .intT, none⟩' in text
    assert '⟨"s", [.lit 3, .lit 1], .floatT, none⟩' in text
    assert '⟨"A", .directed, "s", none⟩' in text
    assert '⟨"s", .undirected, "flag", some "feedback"⟩' in text
    assert '⟨"A", "{ (0.5, 0.5) }"⟩' in text
    assert '.equations "t = t + 1"' in text
    assert '⟨"Static", none⟩' in text
    assert '⟨"ModelTimeHorizon", some "Unbounded"⟩' in text
    assert '⟨"A", "LikelihoodMatrix"⟩' in text
    assert '⟨"num_hidden_states", "3"⟩' in text
    assert '.footer "Example Model - GNN Representation"' in text
    assert '.signature "Checksum: abc123"' in text


def test_render_document_escapes_backslashes_and_quotes():
    sections = (gd.Section("modelName", 'a "quoted" \\ backslash'),)
    text = gd.render_document(sections, "d")
    assert '.modelName "a \\"quoted\\" \\\\ backslash"' in text


def test_render_document_rejects_an_unrecognized_section_kind():
    with pytest.raises(ValueError, match="bogus"):
        gd.render_document((gd.Section("bogus", "x"),), "d")


def test_a_real_factorized_model_file_parses_and_renders():
    from categorical_gnn import findings

    path = next(p for p in findings.factorized_paths() if p.name == "multi_agent_coordination.md")
    sections = gd.load_document(path)
    assert any(s.kind == "stateSpaceBlock" for s in sections)
    text = gd.render_document(sections, "multiAgentCoordinationDoc")
    assert text.startswith("def multiAgentCoordinationDoc : GnnDocument where")


# --- a Python mirror of FEP.GnnDocument.WellFormed, one failing fixture per clause --------

#: Satisfies every clause of `documentWellFormed`: required sections present, in
#: canonical order, every declaration and connection well formed, no duplicate names,
#: and every reference resolved.
WELL_FORMED = """\
## GNNSection
ExampleModel

## GNNVersionAndFlags
GNN v1 ActInfPOMDP

## ModelName
Example Model

## StateSpaceBlock
A[3,2,type=int]
s[3,1]
flag[2,type=bool]

## Connections
A>s
s-flag:feedback

## InitialParameterization
A={
  (0.5, 0.5)
}
s={(1.0)}

## ActInfOntologyAnnotation
A=LikelihoodMatrix
s=HiddenState

## ModelParameters
num_hidden_states: 3

## Footer
Example Model - GNN Representation
"""


def test_the_well_formed_fixture_has_no_problems():
    assert gd.well_formed_problems(gd.parse_document(WELL_FORMED)) == ()
    assert gd.is_well_formed(gd.parse_document(WELL_FORMED))


def test_a_missing_required_section_is_a_problem():
    without_connections = WELL_FORMED.replace("## Connections\nA>s\ns-flag:feedback\n\n", "")
    sections = gd.parse_document(without_connections)
    assert gd.missing_required_sections(sections) == ("connections",)
    assert "required section 'connections' is missing" in gd.well_formed_problems(sections)


def test_an_out_of_order_section_is_a_problem():
    sections = gd.parse_document(WELL_FORMED)
    by_kind = {s.kind: s for s in sections}
    reordered = (
        by_kind["stateSpaceBlock"],
        by_kind["gnnSection"],
        *(s for s in sections if s.kind not in ("stateSpaceBlock", "gnnSection")),
    )
    assert gd.out_of_order_sections(reordered) == ("gnnSection",)
    assert any(
        "'gnnSection' is out of canonical order" in p for p in gd.well_formed_problems(reordered)
    )


def test_a_nonpositive_literal_dimension_is_a_problem():
    decl = gd.Decl("A", (gd.Dim("lit", 0),), "floatT")
    assert gd.declaration_problems(decl) == ("dimension 0 is not positive",)


def test_an_invalid_dimension_reference_is_a_problem():
    decl = gd.Decl("A", (gd.Dim("ref", "bad name"),), "floatT")
    assert gd.declaration_problems(decl) == ("dimension reference 'bad name' is not a valid name",)


def test_an_invalid_declaration_name_is_a_problem():
    decl = gd.Decl("bad name", (gd.Dim("lit", 2),), "floatT")
    assert gd.declaration_problems(decl) == ("declaration name 'bad name' is not a valid name",)


def test_a_duplicate_declaration_name_is_a_problem():
    duplicated = WELL_FORMED.replace("s[3,1]\n", "s[3,1]\ns[2]\n", 1)
    sections = gd.parse_document(duplicated)
    assert "declaration name 's' is declared more than once" in gd.well_formed_problems(sections)


def test_an_invalid_connection_endpoint_or_label_name_is_a_problem():
    assert gd.connection_problems(gd.Connection("bad name", "directed", "s", None)) == (
        "connection source 'bad name' is not a valid name",
    )
    assert gd.connection_problems(gd.Connection("A", "directed", "bad name", None)) == (
        "connection destination 'bad name' is not a valid name",
    )
    assert gd.connection_problems(gd.Connection("A", "undirected", "s", "bad name")) == (
        "connection label 'bad name' is not a valid name",
    )


def test_an_invalid_gnn_section_identifier_is_a_problem():
    sections = gd.parse_document(WELL_FORMED.replace("ExampleModel", "bad name", 1))
    assert "GNNSection identifier 'bad name' is not a valid name" in gd.well_formed_problems(
        sections
    )


def test_an_invalid_initial_parameterization_variable_name_is_a_problem():
    # `_PARAM_HEAD` only ever reads a non-whitespace token as a variable name, so an
    # invalid name here is exercised directly on the parsed-section function, not text.
    assert gd.section_content_problems(
        gd.Section("initialParameterization", (gd.ParamEntry("bad name", "{(1.0)}"),))
    ) == ("InitialParameterization variable 'bad name' is not a valid name",)


def test_an_invalid_ontology_annotation_variable_name_is_a_problem():
    assert gd.section_content_problems(
        gd.Section("actInfOntologyAnnotation", (gd.Binding("bad name", "LikelihoodMatrix"),))
    ) == ("ActInfOntologyAnnotation variable 'bad name' is not a valid name",)


def test_an_invalid_model_parameters_key_is_a_problem():
    assert gd.section_content_problems(
        gd.Section("modelParameters", (gd.Parameter("bad name", "3"),))
    ) == ("ModelParameters key 'bad name' is not a valid name",)


def test_an_unresolved_dimension_reference_is_a_problem():
    unresolved = WELL_FORMED.replace("A[3,2,type=int]\n", "A[3,2,type=int]\nq[not_declared]\n", 1)
    sections = gd.parse_document(unresolved)
    assert gd.unresolved_dim_refs(sections) == ("not_declared",)
    assert (
        "dimension reference 'not_declared' resolves to no declared variable or "
        "ModelParameters key" in gd.well_formed_problems(sections)
    )
    # A reference to a ModelParameters key, instead, resolves.
    resolved = WELL_FORMED.replace(
        "A[3,2,type=int]\n", "A[3,2,type=int]\nq[num_hidden_states]\n", 1
    )
    assert gd.unresolved_dim_refs(gd.parse_document(resolved)) == ()


def test_an_undeclared_connection_endpoint_is_a_problem():
    undeclared = WELL_FORMED.replace("A>s\n", "A>s\nA>ghost\n", 1)
    sections = gd.parse_document(undeclared)
    assert gd.undeclared_connection_vars(sections) == ("ghost",)
    assert "connection endpoint 'ghost' is not a declared variable" in gd.well_formed_problems(
        sections
    )


def test_an_undeclared_parameterization_variable_is_a_problem():
    undeclared = WELL_FORMED.replace("s={(1.0)}\n", "s={(1.0)}\nghost={(1.0)}\n", 1)
    sections = gd.parse_document(undeclared)
    assert gd.undeclared_parameterization_vars(sections) == ("ghost",)
    assert "InitialParameterization variable 'ghost' is not declared" in gd.well_formed_problems(
        sections
    )


def test_an_undeclared_ontology_variable_is_a_problem():
    undeclared = WELL_FORMED.replace("s=HiddenState\n", "s=HiddenState\nghost=Habit\n", 1)
    sections = gd.parse_document(undeclared)
    assert gd.undeclared_ontology_vars(sections) == ("ghost",)
    assert "ActInfOntologyAnnotation variable 'ghost' is not declared" in gd.well_formed_problems(
        sections
    )
