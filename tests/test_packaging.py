"""Wheel metadata must carry the same source pins as the locked checkout."""

import re
import subprocess
import tomllib
import zipfile
from email.parser import Parser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DEPENDENCIES = ("fep-formal", "generalized-notation-notation")


def build_wheel(output: Path) -> Path:
    subprocess.run(
        ["uv", "build", "--wheel", "--no-sources", "--out-dir", str(output), str(ROOT)],
        check=True,
    )
    (wheel,) = output.glob("*.whl")
    return wheel


def test_pyproject_declares_direct_references_for_the_source_pins():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    sources = project["tool"]["uv"]["sources"]
    dependencies = project["project"]["dependencies"]
    for name in SOURCE_DEPENDENCIES:
        dependency = next(entry for entry in dependencies if entry.startswith(name + " @"))
        assert dependency.endswith(sources[name]["rev"])
        assert f"git+{sources[name]['git']}@{sources[name]['rev']}" in dependency
    assert project["tool"]["hatch"]["metadata"]["allow-direct-references"] is True


def test_distribution_guide_records_the_same_source_pins():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    sources = project["tool"]["uv"]["sources"]
    guide = (ROOT / "docs" / "distribution.md").read_text(encoding="utf-8")
    recorded = re.findall(r"^Requires-Dist: (\S+) @ (\S+)$", guide, flags=re.MULTILINE)
    assert len(recorded) == len(SOURCE_DEPENDENCIES)
    revisions = dict(recorded)
    pins = (ROOT / "requirements-source-pins.txt").read_text(encoding="utf-8").splitlines()
    for name in SOURCE_DEPENDENCIES:
        expected = f"git+{sources[name]['git']}@{sources[name]['rev']}"
        assert revisions[name] == expected
        assert f"{name} @ {expected}" in pins


def test_wheel_metadata_carries_the_source_pins(tmp_path):
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    sources = project["tool"]["uv"]["sources"]
    with zipfile.ZipFile(build_wheel(tmp_path)) as archive:
        metadata_name = next(
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        )
        metadata = Parser().parsestr(archive.read(metadata_name).decode("utf-8"))
    requirements = metadata.get_all("Requires-Dist", [])
    for name in SOURCE_DEPENDENCIES:
        matches = [
            requirement
            for requirement in requirements
            if requirement.split("@", 1)[0].strip().lower() == name
        ]
        assert len(matches) == 1, requirements
        assert f"git+{sources[name]['git']}@{sources[name]['rev']}" in matches[0]
