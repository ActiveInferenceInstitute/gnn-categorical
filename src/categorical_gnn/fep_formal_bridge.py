"""A checked crosswalk between this package and the FEP_Formal Lean sources.

``fep_formal`` ships its Lean 4 sources as package data. This module reads them as
text. It does not compile Lean and it does not check any Lean proof: a Lean
declaration is *lean-checked-upstream* at the pinned revision, and the only thing
verified here is that the declaration named in ``data/crosswalk.yaml`` is declared in
the packaged file and that the Python object named beside it exists.

Each crosswalk entry records one of three relations. ``mirrors``: the Python object
re-implements the Lean definition. ``instance-checks``: the Python object compares both
sides of a Lean theorem on given instances, which is a finite check and not a proof.
``corresponds``: the two concern the same subject at different scope. Entries for the
coherent-theory constructions that FEP_Formal does not contain carry
``status: no-lean-counterpart`` so that the gap is recorded.

:func:`ontology_conformance` reports, for a parsed GNN model, which of the conditions
of ``FEP.GnnDenotation.DiscreteConforms`` that can be read from the model hold.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.resources
import importlib.util
import json
import re
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import yaml

from . import gnn_document
from .gnn_io import GnnModel, action_outer, declared_reading
from .markov import MarkovError, decimal

KINDS = frozenset({"structure", "def", "theorem", "instance"})
RELATIONS = frozenset({"mirrors", "instance-checks", "corresponds"})
STATUSES = frozenset({"lean-checked-upstream", "no-lean-counterpart"})
DISTRIBUTION = "fep-formal"

# Lean keywords that introduce a named declaration, mapped to a crosswalk kind.
_KIND_OF = {
    "theorem": "theorem",
    "lemma": "theorem",
    "def": "def",
    "abbrev": "def",
    "opaque": "def",
    "structure": "structure",
    "class": "structure",
    "inductive": "structure",
    "instance": "instance",
    "axiom": "theorem",
}
_MODIFIERS = r"(?:(?:public|private|protected|noncomputable|partial|unsafe|nonrec)\s+)*"
_ATTRIBUTES = r"(?:@\[[^\]]*\]\s*)*"
_DECLARATION = re.compile(
    rf"^\s*{_ATTRIBUTES}(?P<mods>{_MODIFIERS})(?P<kw>theorem|lemma|def|abbrev|opaque|structure"
    r"|class|inductive|instance|axiom)\s+(?P<name>[^\s:(){}\[\]⦃⦄,]+)"
)
_SCOPE = re.compile(
    rf"^\s*{_ATTRIBUTES}{_MODIFIERS}(?P<kw>namespace|section|end)\b(?:\s+(?P<name>[^\s]+))?\s*$"
)


class BridgeError(RuntimeError):
    """The crosswalk or the packaged Lean sources could not be read."""


@dataclass(frozen=True)
class CrosswalkEntry:
    """One row of the crosswalk."""

    id: str
    python: str
    lean_declaration: str | None
    lean_file: str | None
    kind: str | None
    relation: str | None
    status: str
    note: str
    source: str | None = None


@dataclass(frozen=True)
class Crosswalk:
    """The pinned FEP_Formal revision and the entries recorded against it."""

    version: str
    revision: str
    entries: tuple[CrosswalkEntry, ...]


@dataclass(frozen=True)
class LeanDeclaration:
    """A named declaration found in a Lean file."""

    name: str
    keyword: str
    kind: str
    line: int
    private: bool


def crosswalk_path() -> Path:
    """The packaged ``crosswalk.yaml``."""
    return Path(str(importlib.resources.files("categorical_gnn.data") / "crosswalk.yaml"))


def load_crosswalk(path: Path | None = None) -> Crosswalk:
    """Read the crosswalk, checking that every field has the expected type."""
    source = path or crosswalk_path()
    try:
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise BridgeError(f"cannot read the crosswalk {source}: {error}") from error
    if not isinstance(raw, dict) or not isinstance(raw.get("entries"), list):
        raise BridgeError("the crosswalk needs a mapping with an entries list")
    entries = []
    for index, item in enumerate(raw["entries"]):
        if not isinstance(item, dict):
            raise BridgeError(f"entry {index} is not a mapping")
        entries.append(_entry(index, item))
    return Crosswalk(
        str(raw.get("fep_formal_version", "")),
        str(raw.get("fep_formal_revision", "")),
        tuple(entries),
    )


def _entry(index: int, item: dict[str, Any]) -> CrosswalkEntry:
    def text(key: str, *, optional: bool = False) -> str | None:
        value = item.get(key)
        if value is None and optional:
            return None
        if not isinstance(value, str) or not value:
            raise BridgeError(f"entry {index} has no string field {key!r}")
        return value

    return CrosswalkEntry(
        id=str(text("id")),
        python=str(text("python")),
        lean_declaration=text("lean_declaration", optional=True),
        lean_file=text("lean_file", optional=True),
        kind=text("kind", optional=True),
        relation=text("relation", optional=True),
        status=str(text("status")),
        note=str(text("note")),
        source=text("source", optional=True),
    )


def formal_root() -> Path:
    """The directory of packaged Lean sources, ``<fep_formal>/formal``."""
    spec = importlib.util.find_spec("fep_formal")
    if spec is None or not spec.submodule_search_locations:
        raise BridgeError("the fep_formal package is not installed")
    root = Path(next(iter(spec.submodule_search_locations))) / "formal"
    if not root.is_dir():
        raise BridgeError(f"no formal directory at {root}")
    return root


def _strip_comments(source: str) -> str:
    """Blank out comments, keeping newlines so that line numbers survive.

    Lean block comments nest. String literals are skipped so that ``--`` or ``/-``
    inside one does not start a comment.
    """
    out: list[str] = []
    depth = 0
    i, n = 0, len(source)
    while i < n:
        pair = source[i : i + 2]
        char = source[i]
        if depth:
            if pair == "/-":
                depth += 1
                out.append("  ")
                i += 2
            elif pair == "-/":
                depth -= 1
                out.append("  ")
                i += 2
            else:
                out.append("\n" if char == "\n" else " ")
                i += 1
        elif pair == "/-":
            depth = 1
            out.append("  ")
            i += 2
        elif pair == "--":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
        elif char == '"':
            j = i + 1
            while j < n and source[j] != '"':
                j += 2 if source[j] == "\\" else 1
            out.append(source[i : j + 1])
            i = j + 1
        else:
            out.append(char)
            i += 1
    return "".join(out)


def lean_declarations(path: Path) -> tuple[LeanDeclaration, ...]:
    """Every named declaration in a Lean file with its enclosing namespaces.

    ``namespace A.B`` opens two levels at once, ``section`` opens a scope with no
    name, and ``end`` closes the innermost scope. A declaration ``theorem foo`` inside
    ``namespace FEP`` and ``namespace FiniteKernel`` is ``FEP.FiniteKernel.foo``. A
    ``_root_`` prefix escapes the enclosing namespaces. Anonymous instances have no
    name and are skipped. As in Lean, a scope still open at the end of the file is
    closed there, and an ``end`` with nothing open is an error.
    """
    code = _strip_comments(path.read_text(encoding="utf-8"))
    stack: list[tuple[str, str | None]] = []
    found: list[LeanDeclaration] = []
    for number, line in enumerate(code.splitlines(), start=1):
        if scope := _SCOPE.match(line):
            keyword, name = scope["kw"], scope["name"]
            if keyword == "end":
                if not stack:
                    raise BridgeError(f"{path.name}:{number}: end without an open scope")
                opened, label = stack.pop()
                if name is not None and label != name:
                    raise BridgeError(f"{path.name}:{number}: end {name} closes {label or opened}")
            else:
                stack.append((keyword, name))
            continue
        if match := _DECLARATION.match(line):
            raw = match["name"].rstrip(".")
            if raw.startswith("_root_."):
                qualified = raw.removeprefix("_root_.")
            else:
                prefix = [label for kind, label in stack if kind == "namespace" and label]
                qualified = ".".join([*prefix, raw])
            found.append(
                LeanDeclaration(
                    qualified,
                    match["kw"],
                    _KIND_OF[match["kw"]],
                    number,
                    "private" in match["mods"].split(),
                )
            )
    return tuple(found)


@dataclass(frozen=True)
class InstalledRevision:
    """The installed ``fep_formal`` against the pin."""

    version: str
    commit: str | None
    pinned_version: str
    pinned_commit: str
    version_matches: bool
    commit_matches: bool | None


def commit_from_direct_url(text: str | None) -> str | None:
    """The git commit recorded in a ``direct_url.json`` document, if it records one."""
    if text is None:
        return None
    try:
        info = json.loads(text)
    except json.JSONDecodeError as error:
        raise BridgeError("direct_url.json is not JSON") from error
    vcs = info.get("vcs_info") if isinstance(info, dict) else None
    if isinstance(vcs, dict) and isinstance(vcs.get("commit_id"), str):
        return str(vcs["commit_id"])
    return None


def installed_revision(
    crosswalk: Crosswalk | None = None, distribution: str = DISTRIBUTION
) -> InstalledRevision:
    """Report the installed version and git commit and compare both with the pin.

    The commit is read from the distribution's ``direct_url.json``, which exists for
    installs from a git URL. When it is absent ``commit`` is ``None`` and
    ``commit_matches`` is ``None``, which is different from a mismatch.
    """
    pin = crosswalk or load_crosswalk()
    try:
        dist = importlib.metadata.distribution(distribution)
    except importlib.metadata.PackageNotFoundError as error:
        raise BridgeError(f"the distribution {distribution} is not installed") from error
    commit = commit_from_direct_url(dist.read_text("direct_url.json"))
    return InstalledRevision(
        version=dist.version,
        commit=commit,
        pinned_version=pin.version,
        pinned_commit=pin.revision,
        version_matches=dist.version == pin.version,
        commit_matches=None if commit is None else commit == pin.revision,
    )


def resolve_python(dotted: str) -> Any:
    """Import the longest module prefix of a dotted path and read the rest as attributes."""
    parts = dotted.split(".")
    for cut in range(len(parts), 0, -1):
        module_name = ".".join(parts[:cut])
        try:
            target: Any = importlib.import_module(module_name)
        except ModuleNotFoundError as error:
            if error.name is not None and not module_name.startswith(error.name):
                raise
            continue
        for attribute in parts[cut:]:
            target = getattr(target, attribute)
        return target
    raise ModuleNotFoundError(dotted)


def verify_crosswalk(crosswalk: Crosswalk | None = None) -> list[str]:
    """Check every entry and return the problems found, one string each.

    For every entry: the fields are well formed, the Lean file exists in the installed
    package, the declaration is declared there with the stated kind and is not private,
    and the Python path imports and is a class or callable. Entries with
    ``no-lean-counterpart`` must name no Lean declaration. The installed version and
    commit must equal the pin. An empty list means none of this found a fault.
    """
    pin = crosswalk or load_crosswalk()
    problems: list[str] = []
    try:
        revision = installed_revision(pin)
    except BridgeError as error:
        problems.append(str(error))
    else:
        if not revision.version_matches:
            problems.append(f"installed version {revision.version} is not the pin {pin.version}")
        if revision.commit_matches is False:
            problems.append(f"installed commit {revision.commit} is not the pin {pin.revision}")
    if not re.fullmatch(r"[0-9a-f]{40}", pin.revision):
        problems.append(f"the pinned revision {pin.revision!r} is not a full git commit")
    try:
        root = formal_root()
    except BridgeError as error:
        return [*problems, str(error)]
    cache: dict[str, dict[str, LeanDeclaration]] = {}
    seen: set[str] = set()
    for entry in pin.entries:
        label = f"entry {entry.id}"
        if entry.id in seen:
            problems.append(f"{label}: duplicate id")
        seen.add(entry.id)
        problems.extend(f"{label}: {issue}" for issue in _check_fields(entry))
        if entry.lean_declaration is not None and entry.lean_file is not None:
            problems.extend(f"{label}: {issue}" for issue in _check_lean(entry, root, cache))
        problems.extend(f"{label}: {issue}" for issue in _check_python(entry))
    return problems


def _check_fields(entry: CrosswalkEntry) -> list[str]:
    issues = []
    if entry.status not in STATUSES:
        issues.append(f"unknown status {entry.status!r}")
    has_lean = entry.lean_declaration is not None
    if entry.status == "no-lean-counterpart" and (has_lean or entry.lean_file is not None):
        issues.append("a no-lean-counterpart entry names a Lean declaration")
    if entry.status == "lean-checked-upstream":
        if not has_lean or entry.lean_file is None:
            issues.append("a lean-checked-upstream entry needs lean_declaration and lean_file")
        if entry.kind not in KINDS:
            issues.append(f"unknown kind {entry.kind!r}")
        if entry.relation not in RELATIONS:
            issues.append(f"unknown relation {entry.relation!r}")
    return issues


def _declared(
    path: Path, cache: dict[str, dict[str, LeanDeclaration]]
) -> dict[str, LeanDeclaration]:
    key = str(path)
    if key not in cache:
        cache[key] = {d.name: d for d in lean_declarations(path)}
    return cache[key]


def _check_lean(
    entry: CrosswalkEntry, root: Path, cache: dict[str, dict[str, LeanDeclaration]]
) -> list[str]:
    assert entry.lean_file is not None and entry.lean_declaration is not None
    path = (root / entry.lean_file).resolve()
    if root.resolve() not in path.parents or not path.is_file():
        return [f"the Lean file {entry.lean_file} is not in the installed package"]
    try:
        declared = _declared(path, cache)
    except BridgeError as error:
        return [str(error)]
    found = declared.get(entry.lean_declaration)
    if found is None:
        return [f"{entry.lean_declaration} is not declared in {entry.lean_file}"]
    issues = []
    if found.kind != entry.kind:
        issues.append(f"{entry.lean_declaration} is declared as {found.kind}, not {entry.kind}")
    if found.private:
        issues.append(f"{entry.lean_declaration} is private in {entry.lean_file}")
    return issues


def _check_python(entry: CrosswalkEntry) -> list[str]:
    try:
        target = resolve_python(entry.python)
    except (ImportError, AttributeError) as error:
        return [f"{entry.python} does not resolve: {error}"]
    if not callable(target):
        return [f"{entry.python} is not a class or callable"]
    return []


# --- conformance to Lean's DiscreteConforms ----------------------------------------------

FIELD_BINDINGS = (
    ("A", "LikelihoodMatrix"),
    ("B", "TransitionMatrix"),
    ("C", "Preferences"),
    ("D", "PriorOverHiddenStates"),
    ("E", "Habit"),
)


@dataclass(frozen=True)
class BindingCheck:
    """One ontology binding required by ``DiscreteConforms``."""

    variable: str
    required_term: str
    bound_term: str | None

    @property
    def satisfied(self) -> bool:
        """Whether the model binds the variable to exactly the required term."""
        return self.bound_term == self.required_term


@dataclass(frozen=True)
class TensorCheck:
    """The tensor of one variable against the shape and normalization Lean requires."""

    variable: str
    present: bool
    dims: tuple[int, ...] | None
    required_axes: str
    dims_match: bool
    normalized: bool | None
    detail: str
    normalized_action_first: bool | None = None


@dataclass(frozen=True)
class OntologyReport:
    """Facts about a GNN model against ``FEP.GnnDenotation.DiscreteConforms``.

    The Lean predicate also requires ``WellFormed doc``, declared dimensions in the
    ``StateSpaceBlock``, and the payload conditions. This report reads the ontology
    bindings, the ``InitialParameterization`` tensors, and, in ``well_formed``, a
    Python mirror of ``WellFormed`` over the file's own parsed sections
    (:func:`categorical_gnn.gnn_document.is_well_formed`). It does not evaluate the
    ``StateSpaceBlock`` declarations.
    """

    model: str
    bindings: tuple[BindingCheck, ...]
    tensors: tuple[TensorCheck, ...]
    well_formed: bool
    well_formed_problems: tuple[str, ...]

    @property
    def conforms_on_checked_terms(self) -> bool:
        """Whether every binding, shape, normalization and well-formedness condition
        read here holds."""
        return (
            self.well_formed
            and all(b.satisfied for b in self.bindings)
            and all(t.present and t.dims_match and t.normalized is True for t in self.tensors)
        )

    def facts(self) -> list[str]:
        """One plain statement per checked condition."""
        lines = [
            "WellFormed: " + ("holds" if self.well_formed else "; ".join(self.well_formed_problems))
        ]
        for b in self.bindings:
            bound = "not bound" if b.bound_term is None else f"bound to {b.bound_term}"
            lines.append(
                f"{b.variable}: DiscreteConforms requires {b.required_term}; {bound}; "
                f"{'satisfied' if b.satisfied else 'not satisfied'}"
            )
        for t in self.tensors:
            lines.append(f"{t.variable}: {t.detail}")
        return lines


def _term(raw: str | None) -> str | None:
    if raw is None:
        return None
    return raw.split("#", 1)[0].strip() or None


def _dims(tensor: Any) -> tuple[int, ...]:
    dims: list[int] = []
    level = tensor
    while isinstance(level, (list, tuple)):
        dims.append(len(level))
        if not level:
            break
        level = level[0]
    return tuple(dims)


def _law_defect(values: list[Fraction]) -> str | None:
    if any(v < 0 for v in values):
        return "has a negative entry"
    total = sum(values, Fraction(0))
    return None if total == 1 else f"sums to {total}"


def _check_tensor(variable: str, tensor: Any, sizes: dict[str, int]) -> TensorCheck:
    axes = {
        "A": ("outcome", "state"),
        "B": ("next state", "previous state", "policy"),
        "C": ("outcome",),
        "D": ("state",),
        "E": ("policy",),
    }[variable]
    required = f"[{', '.join(axes)}]"
    if tensor is None:
        return TensorCheck(variable, False, None, required, False, None, "no tensor in the model")
    dims = _dims(tensor)
    want = tuple(sizes.get(a) for a in axes)
    if None in want or dims != want:
        detail = (
            f"dimensions {list(dims)}; DiscreteConforms requires {required} with matching sizes"
        )
        return TensorCheck(variable, True, dims, required, False, None, detail)
    try:
        defects = _normalization(variable, tensor, dims)
    except MarkovError as error:
        return TensorCheck(variable, True, dims, required, True, None, f"unreadable: {error}")
    detail = f"dimensions {list(dims)} match {required}; " + (
        "every law is normalized" if not defects else "; ".join(defects)
    )
    return TensorCheck(variable, True, dims, required, True, not defects, detail)


def _normalization(variable: str, tensor: Any, dims: tuple[int, ...]) -> list[str]:
    """The normalization conditions of the payload that fail, read over decimals."""
    defects: list[str] = []

    def check(label: str, values: list[Any]) -> None:
        if (defect := _law_defect([decimal(v) for v in values])) is not None:
            defects.append(f"{label} {defect}")

    if variable == "A":
        for s in range(dims[1]):
            check(f"column of state {s}", [tensor[o][s] for o in range(dims[0])])
    elif variable == "B":
        for k in range(dims[2]):
            for prev in range(dims[1]):
                check(
                    f"next-state column of previous {prev}, policy {k}",
                    [tensor[nxt][prev][k] for nxt in range(dims[0])],
                )
    else:
        check("the vector", list(tensor))
    return defects


def ontology_conformance(model: GnnModel) -> OntologyReport:
    """Which conditions of ``DiscreteConforms`` a parsed GNN model satisfies.

    The ontology bindings must be ``A=LikelihoodMatrix``, ``B=TransitionMatrix``,
    ``C=Preferences``, ``D=PriorOverHiddenStates`` and ``E=Habit``. Tensors must be
    ``A[outcome, state]``, ``B[next, previous, policy]``, ``C[outcome]``, ``D[state]``
    and ``E[policy]`` with consistent sizes. ``A`` columns, ``B`` columns over the next
    state, and ``C``, ``D`` and ``E`` must each be non-negative and sum to exactly one
    over the decimal reading. A three-axis ``B`` is read in the order
    ``ModelParameters`` declares, moved into ``[next][previous][policy]``; when no order
    is declared it is read as nested. ``well_formed`` is
    :func:`categorical_gnn.gnn_document.is_well_formed` over the file's own sections,
    parsed independently of ``model`` by :func:`categorical_gnn.gnn_document.load_document`.
    """
    well_formed_problems = gnn_document.well_formed_problems(gnn_document.load_document(model.path))
    bindings = tuple(
        BindingCheck(v, term, _term(model.ontology.get(v))) for v, term in FIELD_BINDINGS
    )
    tensors_in = declared_reading(model).tensors
    a, b = tensors_in.get("A"), tensors_in.get("B")
    a_dims, b_dims = _dims(a) if a is not None else (), _dims(b) if b is not None else ()
    sizes: dict[str, int] = {}
    if len(a_dims) == 2:
        sizes["outcome"], sizes["state"] = a_dims
    if len(b_dims) == 3:
        sizes["policy"] = b_dims[2]
    for name in ("previous state", "next state"):
        if "state" in sizes:
            sizes[name] = sizes["state"]
    tensors = tuple(_check_tensor(v, tensors_in.get(v), sizes) for v, _ in FIELD_BINDINGS)
    return OntologyReport(
        model.name,
        bindings,
        tuple(_with_action_first(model, t) for t in tensors),
        not well_formed_problems,
        well_formed_problems,
    )


def _with_action_first(model: GnnModel, check: TensorCheck) -> TensorCheck:
    """Add the reading of a three-axis ``B`` as one matrix per action, as a separate fact."""
    if check.variable != "B" or not check.dims_match or check.normalized is not False:
        return check
    moved = action_outer(model).tensors["B"]
    defects = _normalization("B", moved, _dims(moved))
    outcome = "every law is normalized" if not defects else "; ".join(defects)
    return replace(
        check,
        normalized_action_first=not defects,
        detail=f"{check.detail}. Read action-first, as gnn_io.action_outer does: {outcome}",
    )
