"""Parse a GNN markdown file's sections and render them as a Lean ``GnnDocument``.

FEP_Formal's vendored ``FEP.GnnDocument`` module (`lean/.lake/packages/FepSketches`)
fixes a typed AST for the sectioned GNN markdown surface and a decidable
well-formedness predicate over it. This project's other readers (`gnn_io`,
`factorized`) keep only the state-space/connection data a bound file needs; they
drop the verbatim text of free-text sections, the raw `InitialParameterization`
payload strings, and the exact `Time`/`ModelParameters` entries. This module
parses a GNN markdown file's own sections directly, independently of those
readers, and renders them as a literal ``FEP.GnnDocument.GnnDocument`` value in
Lean syntax that matches the vendored module's own worked examples
(`actinfPomdpExcerpt`, `simpleMdpExcerpt`).

The parser accepts the frozen section inventory (`GNNSection`,
`GNNVersionAndFlags`, `ModelName`, `ModelAnnotation`, `StateSpaceBlock`,
`Connections`, `InitialParameterization`, `Equations`, `Time`,
`ActInfOntologyAnnotation`, `ModelParameters`, `Footer`, `Signature`) in
whatever order the file presents them; it does not itself check canonical
order or require any particular section at parse time. This project's own
`Tying` section (`gnn_tying.SECTION`), outside that fixed inventory, is
skipped rather than rejected, and so takes no part in the parsed sections or
their well-formedness; any other unrecognized header is still rejected.

`well_formed_problems` and `is_well_formed`, below, are a Python mirror of
`FEP.GnnDocument.documentWellFormed`/`WellFormed` over the parsed sections,
one function per clause of the Lean definition, each returning the offending
items rather than a bare boolean; `FEP.GnnDocument.documentWellFormed` itself
still runs, separately, as `by decide` once a rendered value is built in Lean
(`BoundConforms.lean`), and a test checks the two verdicts agree on every
document the Lean generator emits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import cast

__all__ = [
    "Dim",
    "Decl",
    "Connection",
    "ParamEntry",
    "TimeEntry",
    "Binding",
    "Parameter",
    "Section",
    "parse_document",
    "render_document",
    "is_valid_name",
    "missing_required_sections",
    "out_of_order_sections",
    "declaration_problems",
    "connection_problems",
    "section_content_problems",
    "declared_names",
    "parameter_keys",
    "unresolved_dim_refs",
    "undeclared_connection_vars",
    "undeclared_parameterization_vars",
    "undeclared_ontology_vars",
    "well_formed_problems",
    "is_well_formed",
]

_SECTION_HEADER = re.compile(r"^##\s+(\S+)\s*$", re.MULTILINE)

_KIND_BY_HEADER = {
    "GNNSection": "gnnSection",
    "GNNVersionAndFlags": "gnnVersionAndFlags",
    "ModelName": "modelName",
    "ModelAnnotation": "modelAnnotation",
    "StateSpaceBlock": "stateSpaceBlock",
    "Connections": "connections",
    "InitialParameterization": "initialParameterization",
    "Equations": "equations",
    "Time": "time",
    "ActInfOntologyAnnotation": "actInfOntologyAnnotation",
    "ModelParameters": "modelParameters",
    "Footer": "footer",
    "Signature": "signature",
}

#: A project-specific extension section (`gnn_tying.SECTION`) outside FEP_Formal's own
#: fixed `GnnSectionKind` inventory; skipped rather than rejected as unknown, and left
#: out of the parsed sections, so a tied file's ties take no part in well-formedness.
_EXTENSION_HEADERS = {"Tying"}

_VALUE_TYPE_TOKEN = {"float": "floatT", "int": "intT", "bool": "boolT"}
_VERSION_TOKEN = {"v1": "v1", "v1.0": "v1_0", "v1.1": "v1_1"}

_DECL_HEAD = re.compile(r"^(\S+?)\[([^\]]*)\]")
_CONN_LINE = re.compile(r"^([^>\-]+)([>\-])([^>\-:]+)(?::(.+))?$")
_PARAM_HEAD = re.compile(r"^(\S+?)=([{(])")
_PARAM_CLOSER = {"{": "}", "(": ")"}


@dataclass(frozen=True)
class Dim:
    """One `GnnDim`: a positive literal or a name reference."""

    kind: str  # "lit" | "ref"
    value: int | str


@dataclass(frozen=True)
class Decl:
    """One `StateSpaceBlock` declaration."""

    name: str
    dims: tuple[Dim, ...]
    value_type: str  # "floatT" | "intT" | "boolT"


@dataclass(frozen=True)
class Connection:
    """One `Connections` edge."""

    src: str
    kind: str  # "directed" | "undirected"
    dst: str
    label: str | None


@dataclass(frozen=True)
class ParamEntry:
    """One `InitialParameterization` entry: a variable and its brace or tuple payload."""

    var_name: str
    payload: str


@dataclass(frozen=True)
class TimeEntry:
    """One `Time` line: `Key=Value` or a bare token."""

    key: str
    value: str | None


@dataclass(frozen=True)
class Binding:
    """One `ActInfOntologyAnnotation` binding."""

    var_name: str
    term: str


@dataclass(frozen=True)
class Parameter:
    """One `ModelParameters` line."""

    key: str
    value: str


@dataclass(frozen=True)
class Section:
    """A section: its kind tag and the parsed payload for that kind."""

    kind: str
    payload: object


def _split_sections(text: str) -> list[tuple[str, str]]:
    matches = list(_SECTION_HEADER.finditer(text))
    out: list[tuple[str, str]] = []
    for i, match in enumerate(matches):
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        out.append((match.group(1), text[start:end].strip("\n")))
    return out


def _parse_decls(body: str) -> tuple[Decl, ...]:
    decls = []
    for raw_line in body.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        head = _DECL_HEAD.match(line)
        if not head:
            raise ValueError(f"cannot parse a StateSpaceBlock declaration: {raw_line!r}")
        name, inside = head.group(1), head.group(2)
        value_type = "floatT"
        dims: list[Dim] = []
        for token in (t.strip() for t in inside.split(",")):
            if not token:
                continue
            if token.startswith("type="):
                value_type = _VALUE_TYPE_TOKEN[token.split("=", 1)[1].strip()]
            elif re.fullmatch(r"-?\d+", token):
                dims.append(Dim("lit", int(token)))
            else:
                dims.append(Dim("ref", token))
        decls.append(Decl(name, tuple(dims), value_type))
    return tuple(decls)


def _parse_connections(body: str) -> tuple[Connection, ...]:
    edges = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _CONN_LINE.match(line)
        if not match:
            raise ValueError(f"cannot parse a Connections edge: {raw_line!r}")
        src, token, dst, label = match.groups()
        kind = "directed" if token == ">" else "undirected"
        edges.append(Connection(src, kind, dst, label))
    return tuple(edges)


def _parse_param_entries(body: str) -> tuple[ParamEntry, ...]:
    lines = body.splitlines()
    entries = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line or line.startswith("#"):
            i += 1
            continue
        head = _PARAM_HEAD.match(line)
        if not head:
            raise ValueError(f"cannot parse an InitialParameterization entry: {lines[i]!r}")
        name, opener = head.group(1), head.group(2)
        closer = _PARAM_CLOSER[opener]
        chunk = [line]
        depth = line.count(opener) - line.count(closer)
        i += 1
        while depth > 0:
            chunk.append(lines[i])
            depth += lines[i].count(opener) - lines[i].count(closer)
            i += 1
        raw = " ".join(piece.strip() for piece in chunk)
        payload = re.sub(r"\s+", " ", raw[raw.index(opener) :]).strip()
        entries.append(ParamEntry(name, payload))
    return tuple(entries)


def _parse_time(body: str) -> tuple[TimeEntry, ...]:
    entries = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "=" in line:
            key, value = line.split("=", 1)
            entries.append(TimeEntry(key.strip(), value.strip()))
        else:
            entries.append(TimeEntry(line, None))
    return tuple(entries)


def _parse_bindings(body: str) -> tuple[Binding, ...]:
    bindings = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        var_name, term = line.split("=", 1)
        bindings.append(Binding(var_name.strip(), term.strip()))
    return tuple(bindings)


def _parse_parameters(body: str) -> tuple[Parameter, ...]:
    params = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, value = line.split(":", 1)
        params.append(Parameter(key.strip(), value.strip()))
    return tuple(params)


def _parse_version(body: str) -> tuple[str, tuple[str, ...]]:
    tokens = body.split()
    if len(tokens) < 2 or tokens[0] != "GNN":
        raise ValueError(f"cannot parse a GNNVersionAndFlags body: {body!r}")
    return _VERSION_TOKEN[tokens[1]], tuple(tokens[2:])


def parse_document(text: str) -> tuple[Section, ...]:
    """Parse a GNN markdown file's sections, in document order."""
    sections = []
    for header, body in _split_sections(text):
        if header in _EXTENSION_HEADERS:
            continue
        kind = _KIND_BY_HEADER.get(header)
        if kind is None:
            raise ValueError(f"unknown GNN section header: {header!r}")
        if kind == "gnnVersionAndFlags":
            payload: object = _parse_version(body)
        elif kind == "stateSpaceBlock":
            payload = _parse_decls(body)
        elif kind == "connections":
            payload = _parse_connections(body)
        elif kind == "initialParameterization":
            payload = _parse_param_entries(body)
        elif kind == "time":
            payload = _parse_time(body)
        elif kind == "actInfOntologyAnnotation":
            payload = _parse_bindings(body)
        elif kind == "modelParameters":
            payload = _parse_parameters(body)
        else:  # gnnSection, modelName, modelAnnotation, equations, footer, signature
            payload = body.strip()
        sections.append(Section(kind, payload))
    return tuple(sections)


def load_document(path: str | Path) -> tuple[Section, ...]:
    """Parse the GNN markdown file at `path`."""
    return parse_document(Path(path).read_text(encoding="utf-8"))


def _lean_str(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{escaped}"'


def _render_dim(dim: Dim) -> str:
    if dim.kind == "lit":
        return f".lit {dim.value}"
    return f".ref {_lean_str(str(dim.value))}"


def _render_decl(decl: Decl) -> str:
    dims = ", ".join(_render_dim(d) for d in decl.dims)
    return f"⟨{_lean_str(decl.name)}, [{dims}], .{decl.value_type}, none⟩"


def _render_connection(conn: Connection) -> str:
    token = ".directed" if conn.kind == "directed" else ".undirected"
    label = "none" if conn.label is None else f"some {_lean_str(conn.label)}"
    return f"⟨{_lean_str(conn.src)}, {token}, {_lean_str(conn.dst)}, {label}⟩"


def _render_param_entry(entry: ParamEntry) -> str:
    return f"⟨{_lean_str(entry.var_name)}, {_lean_str(entry.payload)}⟩"


def _render_time_entry(entry: TimeEntry) -> str:
    value = "none" if entry.value is None else f"some {_lean_str(entry.value)}"
    return f"⟨{_lean_str(entry.key)}, {value}⟩"


def _render_binding(binding: Binding) -> str:
    return f"⟨{_lean_str(binding.var_name)}, {_lean_str(binding.term)}⟩"


def _render_parameter(param: Parameter) -> str:
    return f"⟨{_lean_str(param.key)}, {_lean_str(param.value)}⟩"


def _render_list(items: list[str]) -> str:
    return "[ " + "\n        , ".join(items) + " ]"


def _render_section(section: Section) -> str:
    kind, payload = section.kind, section.payload
    if kind == "gnnSection":
        return f".gnnSection {_lean_str(cast(str, payload))}"
    if kind == "gnnVersionAndFlags":
        version, flags = cast("tuple[str, tuple[str, ...]]", payload)
        flags_list = ", ".join(_lean_str(f) for f in flags)
        return f".gnnVersionAndFlags .{version} [{flags_list}]"
    if kind == "modelName":
        return f".modelName {_lean_str(cast(str, payload))}"
    if kind == "modelAnnotation":
        return f".modelAnnotation {_lean_str(cast(str, payload))}"
    if kind == "stateSpaceBlock":
        decls = cast("tuple[Decl, ...]", payload)
        return ".stateSpaceBlock\n        " + _render_list([_render_decl(d) for d in decls])
    if kind == "connections":
        conns = cast("tuple[Connection, ...]", payload)
        return ".connections\n        " + _render_list([_render_connection(c) for c in conns])
    if kind == "initialParameterization":
        entries = cast("tuple[ParamEntry, ...]", payload)
        items = [_render_param_entry(e) for e in entries]
        return ".initialParameterization\n        " + _render_list(items)
    if kind == "equations":
        return f".equations {_lean_str(cast(str, payload))}"
    if kind == "time":
        times = cast("tuple[TimeEntry, ...]", payload)
        return ".time\n        " + _render_list([_render_time_entry(e) for e in times])
    if kind == "actInfOntologyAnnotation":
        bindings = cast("tuple[Binding, ...]", payload)
        items = [_render_binding(b) for b in bindings]
        return ".actInfOntologyAnnotation\n        " + _render_list(items)
    if kind == "modelParameters":
        parameters = cast("tuple[Parameter, ...]", payload)
        items = [_render_parameter(p) for p in parameters]
        return ".modelParameters\n        " + _render_list(items)
    if kind == "footer":
        return f".footer {_lean_str(cast(str, payload))}"
    if kind == "signature":
        return f".signature {_lean_str(cast(str, payload))}"
    raise ValueError(kind)


def render_document(sections: tuple[Section, ...], lean_name: str) -> str:
    """Render parsed sections as `def <lean_name> : GnnDocument where sections := [...]`."""
    body = "\n    , ".join(_render_section(s) for s in sections)
    return f"def {lean_name} : GnnDocument where\n  sections :=\n    [ {body} ]"


# -- a Python mirror of `FEP.GnnDocument.WellFormed` ------------------------------------
#
# Each function below mirrors one `def` of the vendored `gnn_document.lean`'s decidable
# well-formedness fragment, over this module's own parsed `Section` values rather than
# a rendered Lean literal. Every function returns the offending items rather than a bare
# `Bool`, so a caller can report what is wrong and not only that something is.

#: `FEP.GnnDocument.GnnSectionKind.rank`'s order, as section-kind strings.
SECTION_ORDER = (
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
)
_RANK = {kind: rank for rank, kind in enumerate(SECTION_ORDER)}

#: `FEP.GnnDocument.requiredSectionKinds`.
REQUIRED_SECTION_KINDS = (
    "gnnSection",
    "gnnVersionAndFlags",
    "modelName",
    "stateSpaceBlock",
    "connections",
)


def is_valid_name(name: str) -> bool:
    """Mirror `isValidGnnName`: nonempty, and every character alphanumeric, `_`, `π` or `'`."""
    return bool(name) and all(c.isalnum() or c in "_π'" for c in name)


def missing_required_sections(sections: tuple[Section, ...]) -> tuple[str, ...]:
    """Mirror `requiredSectionsPresent`: required kinds absent from `sections`."""
    present = {s.kind for s in sections}
    return tuple(kind for kind in REQUIRED_SECTION_KINDS if kind not in present)


def out_of_order_sections(sections: tuple[Section, ...]) -> tuple[str, ...]:
    """Mirror `sectionsInCanonicalOrder`: a kind whose rank does not exceed the one
    immediately before it, covering both a kind out of order and a repeated kind."""
    kinds = [s.kind for s in sections]
    pairs = zip(kinds, kinds[1:], strict=False)
    return tuple(curr for prev, curr in pairs if not _RANK[prev] < _RANK[curr])


def _dim_problems(dim: Dim) -> tuple[str, ...]:
    """Mirror `dimWellFormed`: a positive literal, or a reference that is a valid name."""
    if dim.kind == "lit":
        value = cast(int, dim.value)
        return () if value > 0 else (f"dimension {value} is not positive",)
    name = cast(str, dim.value)
    return () if is_valid_name(name) else (f"dimension reference {name!r} is not a valid name",)


def declaration_problems(decl: Decl) -> tuple[str, ...]:
    """Mirror `declWellFormed`: a valid name and every dimension well formed."""
    problems = (
        [] if is_valid_name(decl.name) else [f"declaration name {decl.name!r} is not a valid name"]
    )
    for dim in decl.dims:
        problems.extend(_dim_problems(dim))
    return tuple(problems)


def connection_problems(conn: Connection) -> tuple[str, ...]:
    """Mirror `connectionWellFormed`: valid endpoint names and, if present, a valid label."""
    problems = []
    if not is_valid_name(conn.src):
        problems.append(f"connection source {conn.src!r} is not a valid name")
    if not is_valid_name(conn.dst):
        problems.append(f"connection destination {conn.dst!r} is not a valid name")
    if conn.label is not None and not is_valid_name(conn.label):
        problems.append(f"connection label {conn.label!r} is not a valid name")
    return tuple(problems)


def _duplicate_names(names: tuple[str, ...]) -> tuple[str, ...]:
    """Mirror `noDuplicateNames`: each name occurring more than once, listed once."""
    seen: set[str] = set()
    dupes: list[str] = []
    for name in names:
        if name in seen and name not in dupes:
            dupes.append(name)
        seen.add(name)
    return tuple(dupes)


def section_content_problems(section: Section) -> tuple[str, ...]:
    """Mirror `sectionContentWellFormed`: the per-section token grammar.

    `gnnVersionAndFlags`, `modelName`, `modelAnnotation`, `equations`, `time`, `footer`
    and `signature` carry no constraint, as in Lean, and so are not matched below.
    """
    kind, payload = section.kind, section.payload
    if kind == "gnnSection":
        identifier = cast(str, payload)
        if is_valid_name(identifier):
            return ()
        return (f"GNNSection identifier {identifier!r} is not a valid name",)
    if kind == "stateSpaceBlock":
        decls = cast("tuple[Decl, ...]", payload)
        problems = [p for d in decls for p in declaration_problems(d)]
        problems += [
            f"declaration name {name!r} is declared more than once"
            for name in _duplicate_names(tuple(d.name for d in decls))
        ]
        return tuple(problems)
    if kind == "connections":
        edges = cast("tuple[Connection, ...]", payload)
        return tuple(p for e in edges for p in connection_problems(e))
    if kind == "initialParameterization":
        entries = cast("tuple[ParamEntry, ...]", payload)
        return tuple(
            f"InitialParameterization variable {e.var_name!r} is not a valid name"
            for e in entries
            if not is_valid_name(e.var_name)
        )
    if kind == "actInfOntologyAnnotation":
        bindings = cast("tuple[Binding, ...]", payload)
        return tuple(
            f"ActInfOntologyAnnotation variable {b.var_name!r} is not a valid name"
            for b in bindings
            if not is_valid_name(b.var_name)
        )
    if kind == "modelParameters":
        params = cast("tuple[Parameter, ...]", payload)
        return tuple(
            f"ModelParameters key {p.key!r} is not a valid name"
            for p in params
            if not is_valid_name(p.key)
        )
    return ()


def declared_names(sections: tuple[Section, ...]) -> tuple[str, ...]:
    """Mirror `declaredNames`: every `StateSpaceBlock` declaration's name, across the document."""
    return tuple(
        decl.name
        for section in sections
        if section.kind == "stateSpaceBlock"
        for decl in cast("tuple[Decl, ...]", section.payload)
    )


def parameter_keys(sections: tuple[Section, ...]) -> tuple[str, ...]:
    """Mirror `parameterKeys`: every `ModelParameters` key, across the document."""
    return tuple(
        param.key
        for section in sections
        if section.kind == "modelParameters"
        for param in cast("tuple[Parameter, ...]", section.payload)
    )


def unresolved_dim_refs(sections: tuple[Section, ...]) -> tuple[str, ...]:
    """Mirror `dimRefsResolve`: a dimension reference naming neither a declared
    variable nor a `ModelParameters` key."""
    names, keys = set(declared_names(sections)), set(parameter_keys(sections))
    offending = []
    for section in sections:
        if section.kind != "stateSpaceBlock":
            continue
        for decl in cast("tuple[Decl, ...]", section.payload):
            for dim in decl.dims:
                if dim.kind == "ref" and dim.value not in names and dim.value not in keys:
                    offending.append(cast(str, dim.value))
    return tuple(offending)


def undeclared_connection_vars(sections: tuple[Section, ...]) -> tuple[str, ...]:
    """Mirror `connectionsReferenceDecls`: a connection endpoint naming no declared variable."""
    names = set(declared_names(sections))
    offending = []
    for section in sections:
        if section.kind != "connections":
            continue
        for conn in cast("tuple[Connection, ...]", section.payload):
            if conn.src not in names:
                offending.append(conn.src)
            if conn.dst not in names:
                offending.append(conn.dst)
    return tuple(offending)


def undeclared_parameterization_vars(sections: tuple[Section, ...]) -> tuple[str, ...]:
    """Mirror `parameterizationVarsDeclared`: a parameterized variable that is not declared."""
    names = set(declared_names(sections))
    return tuple(
        e.var_name
        for section in sections
        if section.kind == "initialParameterization"
        for e in cast("tuple[ParamEntry, ...]", section.payload)
        if e.var_name not in names
    )


def undeclared_ontology_vars(sections: tuple[Section, ...]) -> tuple[str, ...]:
    """Mirror `ontologyVarsDeclared`: an ontology-bound variable that is not declared."""
    names = set(declared_names(sections))
    return tuple(
        b.var_name
        for section in sections
        if section.kind == "actInfOntologyAnnotation"
        for b in cast("tuple[Binding, ...]", section.payload)
        if b.var_name not in names
    )


def well_formed_problems(sections: tuple[Section, ...]) -> tuple[str, ...]:
    """Mirror `FEP.GnnDocument.documentWellFormed`'s clauses, each as a problem string.

    An empty result is exactly the condition `FEP.GnnDocument.WellFormed` decides. Every
    clause is checked and reported, unlike Lean's `&&` chain, which stops at the first
    `false`.
    """
    problems = [
        f"required section {kind!r} is missing" for kind in missing_required_sections(sections)
    ]
    problems += [
        f"section {kind!r} is out of canonical order or repeated"
        for kind in out_of_order_sections(sections)
    ]
    for section in sections:
        problems.extend(section_content_problems(section))
    problems += [
        f"dimension reference {name!r} resolves to no declared variable or ModelParameters key"
        for name in unresolved_dim_refs(sections)
    ]
    problems += [
        f"connection endpoint {name!r} is not a declared variable"
        for name in undeclared_connection_vars(sections)
    ]
    problems += [
        f"InitialParameterization variable {name!r} is not declared"
        for name in undeclared_parameterization_vars(sections)
    ]
    problems += [
        f"ActInfOntologyAnnotation variable {name!r} is not declared"
        for name in undeclared_ontology_vars(sections)
    ]
    return tuple(problems)


def is_well_formed(sections: tuple[Section, ...]) -> bool:
    """`FEP.GnnDocument.WellFormed`, decided in Python over the parsed sections."""
    return not well_formed_problems(sections)
