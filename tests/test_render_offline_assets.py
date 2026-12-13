"""The delivered bundle must resolve resources from its own files."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/render_manuscript.py"
spec = spec_from_file_location("render_manuscript", SCRIPT)
module = module_from_spec(spec)
spec.loader.exec_module(module)


def test_offline_bundle_retains_nested_loader_and_figures(tmp_path):
    src = tmp_path / "rendered"
    (src / "assets/font").mkdir(parents=True)
    (src / "assets/font/load.js").write_text("void(0);")
    bundle = tmp_path / "bundle"
    (bundle / "figures").mkdir(parents=True)
    (bundle / "figures/plot.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"/>')
    (src / "index.html").write_text(
        '<script src="assets/font/load.js"></script><img alt="test plot" src="../figures/plot.svg">'
    )
    emitted = module.copy_web_bundle(src, bundle, set(), {"plot.svg"})
    assert {str(p) for p in emitted} == {
        "figures/plot.svg",
        "web/index.html",
        "web/RENDERED-ASSET-NOTICES.txt",
        "web/assets/font/load.js",
    }
    assert (bundle / "web/RENDERED-ASSET-NOTICES.txt").read_bytes() == (
        module.MANUSCRIPT / "RENDERED-ASSET-NOTICES.txt"
    ).read_bytes()


@pytest.mark.parametrize(
    "resource", ["missing.js", "https://example.org/math.js", "../../external"]
)
def test_unavailable_script_in_section_is_an_error(tmp_path, resource):
    src = tmp_path / "rendered"
    src.mkdir()
    (src / "index.html").write_text("<h1>Overview</h1>")
    (src / "section.html").write_text(f'<script src="{resource}"></script>')
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    with pytest.raises(ValueError, match="unavailable offline resource"):
        module.copy_web_bundle(src, bundle, set(), set())


def test_mathjax_component_paths_resolve_against_the_page():
    literal = 'dynamicPrefix: "assets/mathjax-4.0.0/newcm/chtml/dynamic"'
    config = "<script data-template-mathjax-config>" + literal + "</script>"
    output = module.resolve_mathjax_paths(config + "<p>" + literal + "</p>")
    assert (
        'dynamicPrefix: new URL("assets/mathjax-4.0.0/newcm/chtml/dynamic", document.baseURI).href'
        in output
    )
    assert "<p>" + literal + "</p>" in output


def test_offline_cover_is_the_generated_image(tmp_path):
    source = tmp_path / "source"
    (source / "assets").mkdir(parents=True)
    (source / "index.html").write_text('<img alt="probability rings" src="assets/paper-cover.png">')
    bundle = tmp_path / "bundle"
    (bundle / "figures").mkdir(parents=True)
    name = "atlas-cover.png"
    (bundle / "figures" / name).write_bytes(b"generated")
    cover = source / "assets" / "paper-cover.png"
    cover.write_bytes(b"another edition")
    with pytest.raises(ValueError, match="offline cover differs"):
        module.copy_web_bundle(source, bundle, set(), {name})
    cover.write_bytes(b"generated")
    emitted = module.copy_web_bundle(source, bundle, set(), {name})
    assert Path("figures/atlas-cover.png") in emitted
    assert Path("web/assets/paper-cover.png") in emitted
