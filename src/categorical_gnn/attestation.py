"""Reproducible local attestation binding commit, environment, gate, corpus and Lean evidence.

Qualification runs locally on Linux via ``scripts/gate.sh``. The fast gate checks the
committed ``lean/build-receipt.json`` against the Lean sources on disk without invoking
Lake; a fresh Lean build (``lake build`` + ``lake env lean Audit.lean``) is recorded
separately. This module emits and verifies a deterministic JSON attestation binding:

* the exact Git commit SHA, tree SHA, branch and working-tree cleanliness;
* the Python, platform and package versions and pinned dependency revisions;
* the local gate outcome (command, tier, exit code, optional log digest, test count,
  coverage percentage and enumeration summary);
* the Lean library verification and receipt digest, plus optional fresh-build evidence
  kept distinct from the fast-gate retained-receipt check;
* SHA-256 digests of the repository model corpora, manuscript sources and committed
  slow-tier checks, and optionally a build ledger and manuscript render report.

Verification compares the recorded worktree status, runtime environment and pins, corpus
and manuscript digests with the repository at ``root``. External log and artifact digests
are verified when their paths are supplied; a claimed digest with no verification path is
reported as a problem rather than assumed to match.

For a built workspace, ``scripts/gate.sh`` re-runs ``lake env lean Audit.lean`` and
diffs against ``lean/audit-output.txt`` whenever ``lake`` and ``lean/.lake/build`` are
present. The release attestation records the local evidence.
"""

from __future__ import annotations

import json
import platform
import re
import subprocess
import sys
from collections.abc import Mapping
from hashlib import sha256
from importlib import metadata
from pathlib import Path
from typing import Any

from . import analysis, lean_library

ATTESTATION_SCHEMA_VERSION = 1
ROOT = Path(__file__).resolve().parents[2]
_CORPUS_IGNORED = frozenset({"README.md", "AGENTS.md"})


class AttestationError(ValueError):
    """A local attestation cannot be constructed or verified."""


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and value == value.lower()
        and all(character in "0123456789abcdef" for character in value)
    )


def file_sha256(path: Path) -> str:
    """Hex SHA-256 digest of an existing file."""
    if not path.is_file():
        raise AttestationError(f"no file at {path}")
    return sha256(path.read_bytes()).hexdigest()


def directory_digests(
    directory: Path, *, ignore_names: frozenset[str] = frozenset()
) -> dict[str, str]:
    """Deterministic POSIX-path-to-SHA-256 mapping for direct regular files in ``directory``."""
    if not directory.is_dir():
        raise AttestationError(f"no directory at {directory}")
    return {
        path.name: sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.iterdir())
        if path.is_file() and path.name not in ignore_names
    }


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=30,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or f"exit {result.returncode}"
        raise AttestationError(f"git {' '.join(args)} failed in {root}: {detail}")
    return result.stdout.strip()


def git_state(root: Path = ROOT) -> dict[str, Any]:
    """Exact Git commit, tree, branch and working-tree cleanliness of ``root``."""
    commit = _git(root, "rev-parse", "HEAD")
    tree = _git(root, "rev-parse", "HEAD^{tree}")
    branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD")
    status = [line for line in _git(root, "status", "--porcelain").splitlines() if line]
    return {
        "commit": commit,
        "tree": tree,
        "branch": branch,
        "clean": not status,
        "status_lines": status,
    }


def _package_version(distribution: str = "categorical-gnn") -> str:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return "unknown"


def environment_info() -> dict[str, Any]:
    """Host/container runtime metadata and pinned Python dependency revisions."""
    return {
        "package_version": _package_version(),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "executable_version_info": list(sys.version_info[:3]),
        "pins": analysis.read_pins(),
    }


def corpus_digests(root: Path = ROOT) -> dict[str, Any]:
    """SHA-256 digests of the model corpora, manuscript sources and slow-tier checks."""
    models = root / "models"
    manuscript = root / "docs" / "manuscript"
    slow_path = root / "src" / "categorical_gnn" / "data" / "slow-checks.json"
    return {
        "models": directory_digests(models, ignore_names=_CORPUS_IGNORED),
        "factorized": directory_digests(models / "factorized", ignore_names=_CORPUS_IGNORED),
        "indexed": directory_digests(models / "indexed", ignore_names=_CORPUS_IGNORED),
        "tied": directory_digests(models / "tied", ignore_names=_CORPUS_IGNORED),
        "manuscript": directory_digests(manuscript, ignore_names=_CORPUS_IGNORED),
        "slow_checks_sha256": file_sha256(slow_path),
    }


def _build_status(log: bytes) -> dict[str, Any]:
    """Read the build status from the same bytes as the evidence digest."""
    lines = log.decode("utf-8").splitlines()
    output = [line.strip() for line in lines if line.strip()]
    success = r"Build completed successfully(?: \(\d+ jobs?\))?\."
    failure = re.compile(
        r"^(?:error:|failure:|build failed\b|some required targets logged failures)", re.I
    )
    return {
        "build_completed": bool(output)
        and re.fullmatch(success, output[-1]) is not None
        and not any(failure.match(line) for line in output),
        "build_had_warnings": any("warning" in line.lower() for line in lines),
        "build_final_lines": lines[-2:],
    }


def lean_evidence(
    root: Path = ROOT,
    *,
    fresh_build_log: Path | None = None,
    fresh_audit_output: Path | None = None,
) -> dict[str, Any]:
    """Lean receipt verification summary plus optional fresh-build evidence.

    The fast gate verifies ``lean/build-receipt.json`` against the sources on disk
    (``fast_gate_receipt_verified``). A fresh ``lake build`` and ``lake env lean
    Audit.lean`` run is recorded separately under ``fresh_lean_build``.
    """
    lean_root = root / "lean"
    problems = lean_library.verify(lean_root)
    receipt = lean_library.read_receipt(lean_root)
    receipt_path = lean_root / "build-receipt.json"
    audit_path = lean_root / "audit-output.txt"
    fresh: dict[str, Any] = {"recorded": False}
    if fresh_build_log is not None or fresh_audit_output is not None:
        fresh = {"recorded": True}
        if fresh_build_log is not None:
            log = fresh_build_log.read_bytes()
            fresh["build_log_sha256"] = sha256(log).hexdigest()
            fresh.update(_build_status(log))
        if fresh_audit_output is not None:
            fresh_digest = file_sha256(fresh_audit_output)
            fresh["audit_output_sha256"] = fresh_digest
            fresh["audit_matches_committed"] = fresh_digest == file_sha256(audit_path)
    return {
        "fast_gate_receipt_verified": not problems,
        "problems": problems,
        "receipt_sha256": file_sha256(receipt_path),
        "audit_output_sha256": file_sha256(audit_path),
        "lean_toolchain": receipt["lean_toolchain"],
        "mathlib_tag": receipt["mathlib_tag"],
        "mathlib_rev": receipt["mathlib_rev"],
        "fep_formal_rev": receipt["fep_formal_rev"],
        "declarations_audited": len(receipt["theorems"]),
        "forbidden_token_total": receipt["forbidden_token_total"],
        "build_had_warnings": bool(receipt["build_had_warnings"]),
        "lake_build_final_lines": list(receipt["lake_build_final_lines"]),
        "fresh_lean_build": fresh,
    }


def build_attestation(
    *,
    root: Path = ROOT,
    gate_command: str = "bash scripts/gate.sh",
    gate_exit_code: int | None = None,
    gate_tier: str = "standard",
    gate_log: Path | None = None,
    tests_passed: int | None = None,
    coverage_percent: float | None = None,
    lean_build_log: Path | None = None,
    lean_audit_output: Path | None = None,
    ledger_path: Path | None = None,
    render_report_path: Path | None = None,
) -> dict[str, Any]:
    """Assemble a complete, deterministic local attestation dictionary."""
    if gate_tier not in ("standard", "slow"):
        raise AttestationError(f"gate_tier must be 'standard' or 'slow', got {gate_tier!r}")
    if gate_exit_code is None:
        raise AttestationError(
            "gate_exit_code is required: report the exit code of the gate run you attest"
        )
    gate: dict[str, Any] = {
        "command": gate_command,
        "tier": gate_tier,
        "exit_code": gate_exit_code,
        "passed": gate_exit_code == 0,
    }
    if gate_log is not None:
        gate["log_sha256"] = file_sha256(gate_log)
    if tests_passed is not None:
        gate["tests_passed"] = tests_passed
    if coverage_percent is not None:
        gate["coverage_percent"] = round(coverage_percent, 2)

    artifacts: dict[str, Any] = {}
    if ledger_path is not None:
        artifacts["ledger_sha256"] = file_sha256(ledger_path)
    if render_report_path is not None:
        artifacts["render_report_sha256"] = file_sha256(render_report_path)

    return {
        "schema_version": ATTESTATION_SCHEMA_VERSION,
        "git": git_state(root),
        "environment": environment_info(),
        "gate": gate,
        "lean": lean_evidence(
            root, fresh_build_log=lean_build_log, fresh_audit_output=lean_audit_output
        ),
        "corpus": corpus_digests(root),
        "artifacts": artifacts,
    }


def serialize_attestation(record: Mapping[str, Any]) -> str:
    """Canonical sorted-key JSON with a trailing newline."""
    return json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write_attestation(record: Mapping[str, Any], path: str | Path) -> Path:
    """Write an attestation record to ``path`` as UTF-8 JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(serialize_attestation(record).encode("utf-8"))
    return target


def _verify_digest(
    problems: list[str],
    label: str,
    recorded: Any,
    path: Path | None,
    path_name: str,
) -> bytes | None:
    """Return the verified bytes so follow-up checks cannot read a different file."""
    if recorded is None:
        if path is not None:
            problems.append(f"{path_name} supplied but the attestation records no {label}")
        return None
    if not _is_sha256(recorded):
        problems.append(f"{label} is not a sha256 digest")
        return None
    if path is None:
        problems.append(f"{label} requires {path_name} to verify")
        return None
    if not path.is_file():
        problems.append(f"{label}: no file at {path}")
        return None
    try:
        data = path.read_bytes()
    except OSError as exc:
        problems.append(f"{label}: cannot read {path}: {exc}")
        return None
    if sha256(data).hexdigest() != recorded:
        problems.append(f"{label} differs from attested digest")
        return None
    return data


def _verify_build_log(problems: list[str], fresh: Mapping[str, Any], path: Path | None) -> None:
    log = _verify_digest(
        problems,
        "lean.fresh_lean_build.build_log_sha256",
        fresh.get("build_log_sha256"),
        path,
        "lean_build_log",
    )
    if log is None:
        return
    try:
        status = _build_status(log)
    except UnicodeDecodeError:
        problems.append("fresh Lean build log is not valid UTF-8")
        return
    for key, actual in status.items():
        if fresh.get(key) != actual:
            problems.append(f"lean.fresh_lean_build.{key} differs from the supplied build log")


def _section(value: object, name: str, problems: list[str]) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    problems.append(f"{name} is not a mapping")
    return {}


def verify_attestation(
    record: object,
    *,
    root: Path = ROOT,
    gate_log: Path | None = None,
    lean_build_log: Path | None = None,
    lean_audit_output: Path | None = None,
    ledger_path: Path | None = None,
    render_report_path: Path | None = None,
) -> list[str]:
    """Return every discrepancy between ``record`` and the repository at ``root``.

    External digest-only evidence is verified only against an explicit path: ``gate_log``,
    ``lean_build_log``, ``lean_audit_output``, ``ledger_path`` and ``render_report_path``.
    A digest claimed by the record without its path is reported as a problem.
    """
    if not isinstance(record, Mapping):
        return ["attestation is not a mapping"]
    problems: list[str] = []
    if record.get("schema_version") != ATTESTATION_SCHEMA_VERSION:
        problems.append(
            f"unsupported schema_version {record.get('schema_version')!r}, "
            f"expected {ATTESTATION_SCHEMA_VERSION}"
        )
    current_git = git_state(root)
    recorded_git = _section(record.get("git"), "git", problems)
    if recorded_git.get("commit") != current_git["commit"]:
        problems.append(
            f"commit mismatch: attested {recorded_git.get('commit')!r}, "
            f"HEAD is {current_git['commit']!r}"
        )
    if recorded_git.get("tree") != current_git["tree"]:
        problems.append(
            f"tree mismatch: attested {recorded_git.get('tree')!r}, "
            f"HEAD tree is {current_git['tree']!r}"
        )
    recorded_clean = recorded_git.get("clean")
    recorded_status = recorded_git.get("status_lines")
    if type(recorded_clean) is not bool:
        problems.append("git.clean is not a boolean")
    if not isinstance(recorded_status, list) or not all(
        isinstance(line, str) for line in recorded_status
    ):
        problems.append("git.status_lines is not a list of strings")
    else:
        if type(recorded_clean) is bool and recorded_clean != (not recorded_status):
            problems.append("git.clean disagrees with git.status_lines")
        if recorded_status != current_git["status_lines"]:
            problems.append("worktree status differs from attested record")
    if type(recorded_clean) is bool and recorded_clean != current_git["clean"]:
        problems.append("worktree cleanliness differs from attested record")
    current_environment = environment_info()
    recorded_environment = record.get("environment")
    if not isinstance(recorded_environment, Mapping):
        problems.append("environment is missing or not a mapping")
    else:
        if recorded_environment.get("pins") != current_environment["pins"]:
            problems.append("environment pins differ from current runtime pins")
        for key in (
            "package_version",
            "python_version",
            "python_implementation",
            "platform",
            "system",
            "machine",
            "executable_version_info",
        ):
            if recorded_environment.get(key) != current_environment[key]:
                problems.append(f"environment {key} mismatch")
    gate = _section(record.get("gate"), "gate", problems)
    if gate.get("exit_code") != 0 or not gate.get("passed"):
        problems.append(f"gate did not pass (exit_code={gate.get('exit_code')!r})")
    if type(gate.get("exit_code")) is not int:
        problems.append("gate.exit_code is not an integer")
    elif gate.get("passed") is not (gate.get("exit_code") == 0):
        problems.append("gate.passed does not agree with gate.exit_code")
    _verify_digest(problems, "gate.log_sha256", gate.get("log_sha256"), gate_log, "gate_log")
    if "tests_passed" in gate and (
        type(gate["tests_passed"]) is not int or gate["tests_passed"] < 0
    ):
        problems.append("gate.tests_passed is not a non-negative integer")
    if "coverage_percent" in gate and (
        type(gate["coverage_percent"]) not in (int, float)
        or not 0 <= gate["coverage_percent"] <= 100
    ):
        problems.append("gate.coverage_percent is not a percentage")
    lean = _section(record.get("lean"), "lean", problems)
    current_lean = lean_evidence(root)
    if not lean.get("fast_gate_receipt_verified") or not current_lean["fast_gate_receipt_verified"]:
        problems.append("Lean receipt verification failed")
    if lean.get("receipt_sha256") != current_lean["receipt_sha256"]:
        problems.append("lean/build-receipt.json digest differs from attested record")
    if lean.get("audit_output_sha256") != current_lean["audit_output_sha256"]:
        problems.append("lean/audit-output.txt digest differs from attested record")
    if lean.get("forbidden_token_total") != 0 or lean.get("build_had_warnings"):
        problems.append("Lean record reports forbidden tokens or build warnings")
    fresh = _section(lean.get("fresh_lean_build", {}), "lean.fresh_lean_build", problems)
    has_build = fresh.get("build_log_sha256") is not None
    has_audit = fresh.get("audit_output_sha256") is not None
    if fresh and fresh.get("recorded") is not (has_build or has_audit):
        problems.append("lean.fresh_lean_build.recorded disagrees with supplied evidence")
    if not has_build and any(
        field in fresh for field in ("build_completed", "build_had_warnings", "build_final_lines")
    ):
        problems.append("fresh Lean build status has no build log digest")
    if not has_audit and "audit_matches_committed" in fresh:
        problems.append("fresh Lean audit status has no audit output digest")
    if has_build and (
        fresh.get("build_completed") is not True or fresh.get("build_had_warnings") is not False
    ):
        problems.append("fresh Lean build did not complete cleanly without warnings")
    if has_audit and (
        fresh.get("audit_matches_committed") is not True
        or fresh.get("audit_output_sha256") != current_lean["audit_output_sha256"]
    ):
        problems.append("fresh Lean audit output differs from committed lean/audit-output.txt")
    _verify_build_log(problems, fresh, lean_build_log)
    _verify_digest(
        problems,
        "lean.fresh_lean_build.audit_output_sha256",
        fresh.get("audit_output_sha256"),
        lean_audit_output,
        "lean_audit_output",
    )
    artifacts = record.get("artifacts", {})
    if not isinstance(artifacts, Mapping):
        problems.append("artifacts is not a mapping")
    else:
        verified_keys = {"ledger_sha256", "render_report_sha256"}
        for key, path, path_name in (
            ("ledger_sha256", ledger_path, "ledger_path"),
            ("render_report_sha256", render_report_path, "render_report_path"),
        ):
            _verify_digest(problems, f"artifacts.{key}", artifacts.get(key), path, path_name)
        for key in sorted(set(artifacts) - verified_keys):
            problems.append(f"artifacts.{key} has no verification path")
    current_corpus = corpus_digests(root)
    if record.get("corpus") != current_corpus:
        problems.append(
            "model corpus, slow-checks or manuscript digests differ from attested record"
        )
    return problems
