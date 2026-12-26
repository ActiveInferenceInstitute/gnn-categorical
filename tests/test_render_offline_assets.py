"""The delivered bundle must resolve resources from its own files."""

import re
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest
from PIL import Image

from categorical_gnn import build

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
        '<script src="assets/font/load.js"></script><a href="../figures/plot.svg">'
        '<img alt="test plot" src="../figures/plot.svg"></a>'
    )
    emitted = module.copy_web_bundle(src, bundle, set(), {"index.html": {"plot.svg"}})
    assert {str(p) for p in emitted} == {
        "figures/plot.svg",
        "web/index.html",
        "web/RENDERED-ASSET-NOTICES.txt",
        "web/assets/font/load.js",
    }
    assert (bundle / "web/RENDERED-ASSET-NOTICES.txt").read_bytes() == (
        module.MANUSCRIPT / "RENDERED-ASSET-NOTICES.txt"
    ).read_bytes()
    # The old destination copy still exists after the renderer drops a dependency.
    (src / "assets/font/load.js").unlink()
    with pytest.raises(ValueError, match="unavailable offline resource .*load.js"):
        module.copy_web_bundle(src, bundle, set(), {"index.html": {"plot.svg"}})
    (src / "assets/font/load.js").write_text("void(0);")
    assert module.copy_web_bundle(src, bundle, set(), {"index.html": {"plot.svg"}}) == emitted


def test_relative_links_need_a_delivered_file_on_every_page(tmp_path):
    source = tmp_path / "rendered"
    source.mkdir()
    bundle = tmp_path / "output/build"
    bundle.mkdir(parents=True)
    (tmp_path / "README.md").write_text("Outside the served bundle")
    pages = {"index.html": set(), "manuscript__01_results.html": set()}
    valid = (
        '<a href="./index%2Ehtml?from=notes#top">Index</a><a id="top" href="#top">Top</a>'
        '<a href="https://example.org/">External</a>'
    )
    for name in pages:
        (source / name).write_text(valid)
    module.copy_web_bundle(source, bundle, set(), pages)
    (bundle / "web/stale.html").write_text("From an earlier build")
    for name in pages:
        html = source / name
        for href in (
            "../../../README.md",
            "%2e%2e/%2e%2e/%2e%2e/README.md",
            "missing.html",
            "stale.html",
        ):
            html.write_text(f'<a href="{href}">Next</a>')
            with pytest.raises(ValueError, match="relative link"):
                module.copy_web_bundle(source, bundle, set(), pages)
        html.write_text(valid)
    (source / "index.html").write_text('<a href="#missing">Missing</a>')
    with pytest.raises(ValueError, match="broken section link"):
        module.copy_web_bundle(source, bundle, set(), pages)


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
        module.copy_web_bundle(src, bundle, set(), {"index.html": set()})


def test_renderer_uses_the_shared_placeholder_contract():
    from categorical_gnn import ledger

    assert module.TOKEN.pattern == ledger.PLACEHOLDER.pattern
    assert module.hydrate("{{MODEL_COUNT}}", {"MODEL_COUNT": "5"}, "section.md") == (
        "5",
        ["MODEL_COUNT"],
    )
    for bad in (
        "{{ MODEL_COUNT }}",
        "{{model_count}}",
        "{{MODEL_COUNT",
        "MODEL_COUNT}}",
        "{{}}",
    ):
        with pytest.raises(ValueError):
            module.hydrate(bad, {"MODEL_COUNT": "5"}, "section.md")
        with pytest.raises(ValueError):
            ledger.hydrate(bad, {"MODEL_COUNT": "5"})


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
        module.copy_web_bundle(source, bundle, set(), {"index.html": set()}, name)
    cover.write_bytes(b"generated")
    emitted = module.copy_web_bundle(source, bundle, set(), {"index.html": set()}, name)
    assert Path("figures/atlas-cover.png") in emitted
    assert Path("web/assets/paper-cover.png") in emitted


def test_authored_figure_needs_both_pages_and_its_target(tmp_path):
    manuscript = tmp_path / "manuscript"
    manuscript.mkdir()
    section = manuscript / "01_results.md"
    section.write_text("# Results")
    with pytest.raises(ValueError, match="no figure links"):
        module.figure_pages([section])
    section.write_text("![Result [@tbl:data]](../figures/result.png){#fig:result}")
    pages = module.figure_pages([section])
    assert pages == {"index.html": {"result.png"}, "manuscript__01_results.html": {"result.png"}}

    source = tmp_path / "rendered"
    source.mkdir()
    bundle = tmp_path / "bundle"
    (bundle / "figures").mkdir(parents=True)
    target = bundle / "figures/result.png"
    Image.new("RGB", (2, 2)).save(target)
    (source / "assets").mkdir()
    (source / "assets/result.png").write_bytes(target.read_bytes())
    image = '<img alt="Result" src="../figures/result.png">'
    linked = f'<a href="../figures/result.png">{image}</a>'
    for page in pages:
        (source / page).write_text(linked)

    def copy():
        module.copy_web_bundle(source, bundle, set(), pages)

    copy()
    target.rename(tmp_path / target.name)
    with pytest.raises(ValueError, match=r"unavailable offline resource .*result\.png"):
        copy()
    target.symlink_to(bundle / "web/assets/result.png")
    with pytest.raises(ValueError, match=r"redirected figure .*result\.png"):
        copy()
    target.unlink()
    (tmp_path / target.name).rename(target)
    for page in pages:
        html = source / page
        # A stale page in the destination must not hide a missing renderer output.
        html.unlink()
        with pytest.raises(ValueError, match="missing rendered page"):
            copy()
        for broken in (
            "",
            image,
            f'<a href="assets/result.png">{image}</a>',
            f'<a href="../figures/result.png">Open</a>{image}',
            linked.replace("../figures", "assets"),
        ):
            html.write_text(broken)
            with pytest.raises(ValueError, match=r"missing linked figure .*result\.png"):
                copy()
        html.write_text(linked)
    copy()


def test_real_manuscript_cross_references_and_citations_hold():
    inputs = build.manuscript_sections()
    assert inputs == sorted(module.MANUSCRIPT.glob("atlas_*.md")) + sorted(
        module.MANUSCRIPT.glob("[0-9][0-9]_*.md")
    )
    labels = module.cross_reference_labels(inputs, module.MANUSCRIPT / "references.bib")
    assert {"sec:introduction", "prop:hardcode", "eq:law"} <= labels


def test_cross_reference_gate_accepts_a_labelled_equation_and_citation(tmp_path):
    section = tmp_path / "01_section.md"
    section.write_text("# A {#sec:a}\n\n$$\nx\n$$ {#eq:x}\n\nSee [@used].\n", encoding="utf-8")
    bibliography = tmp_path / "references.bib"
    bibliography.write_text("@misc{used,\n  title = {Used}\n}\n", encoding="utf-8")
    assert module.cross_reference_labels([section], bibliography) == {"sec:a", "eq:x"}


@pytest.mark.parametrize(
    ("section_text", "message"),
    [
        ("# A {#sec:a}\n\n# B {#sec:a}\n", "duplicate cross-reference labels: sec:a"),
        ("# A {#sec:a}\n\nSee @sec:missing.\n", "unknown manuscript references: sec:missing"),
        ("# A {#sec:a}\n\nSee [@ghost2020].\n", "unknown citations: ghost2020"),
        ("# A {#eq:orphan}\n", "every equation label must belong to a numbered display"),
        ("# A {#sec:a}\n\n$$\nx\n$$\n", "every displayed equation needs a closing label"),
        ("# A {#sec:a}\n", "uncited bibliography entries: used"),
    ],
)
def test_cross_reference_gate_rejects_broken_manuscript_metadata(tmp_path, section_text, message):
    section = tmp_path / "01_section.md"
    section.write_text(section_text, encoding="utf-8")
    bibliography = tmp_path / "references.bib"
    bibliography.write_text("@misc{used,\n  title = {Used}\n}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(message)):
        module.cross_reference_labels([section], bibliography)
