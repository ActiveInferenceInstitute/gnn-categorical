"""Check the archive produced by the configured source build backend."""

import hashlib
import json
import shutil
import subprocess
import tarfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]


def build_sdist(root: Path, output: Path) -> Path:
    subprocess.run(
        ["uv", "build", "--sdist", "--no-sources", "--out-dir", str(output), str(root)],
        check=True,
    )
    (source_archive,) = output.glob("*.tar.gz")
    return source_archive


def test_sdist_excludes_lake_workspace(tmp_path):
    # Stage real project metadata and Lean inputs even on runners without Lake.
    project = tmp_path / "project"
    for name in (
        "pyproject.toml",
        "README.md",
        "LICENSE",
        "NOTICE",
        ".gitignore",
        "lean/.gitignore",
        "lean/lean-toolchain",
        "lean/lake-manifest.json",
    ):
        target = project / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    for location in ("build", "packages/dependency"):
        cache = project / "lean/.lake" / location
        cache.mkdir(parents=True)
        shutil.copyfile(ROOT / "lean/lake-manifest.json", cache / "lake-manifest.json")

    with tarfile.open(build_sdist(project, tmp_path / "dist")) as archive:
        names = [PurePosixPath(name) for name in archive.getnames()]
        assert any(path.parts[1:] == ("lean", "lake-manifest.json") for path in names)
        assert all(".lake" not in path.parts for path in names)


def test_source_distribution_carries_the_release_sources(tmp_path):
    source_archive = build_sdist(ROOT, tmp_path)
    required = {
        "LICENSE",
        "NOTICE",
        "README.md",
        "AGENTS.md",
        ".github/workflows/AGENTS.md",
        ".github/workflows/README.md",
        "CITATION.cff",
        "codemeta.json",
        "pyproject.toml",
        "uv.lock",
        "requirements-source-pins.txt",
        "requirements-dependency-wheels.txt",
        "lean/lean-toolchain",
        "lean/build-receipt.json",
        "models/sources.json",
    }
    for pattern in (
        "docs/manuscript/*",
        "lean/*.lean",
        "lean/CategoricalGnn/*.lean",
        "models/**/*.md",
        "scripts/*.py",
        "src/categorical_gnn/*.py",
        "tests/test_*.py",
    ):
        required.update(p.relative_to(ROOT).as_posix() for p in ROOT.glob(pattern) if p.is_file())

    with tarfile.open(source_archive) as archive:
        members = {}
        for member in archive.getmembers():
            path = PurePosixPath(member.name)
            assert not path.is_absolute() and ".." not in path.parts
            assert ".aii" not in path.parts
            assert ".lake" not in path.parts
            if member.isfile():
                members[PurePosixPath(*path.parts[1:]).as_posix()] = member
        assert ".github/workflows/ci.yml" not in members
        assert required <= members.keys()
        for name in required:
            file = archive.extractfile(members[name])
            assert file is not None and file.read() == (ROOT / name).read_bytes()
        manifest = json.loads((ROOT / "models/sources.json").read_text())
        for source in manifest["files"]:
            file = archive.extractfile(members[source["path"]])
            assert file is not None and hashlib.sha256(file.read()).hexdigest() == source["sha256"]
