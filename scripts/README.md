# Scripts

| Script | Purpose |
|:--|:--|
| `build.py` | write the bundle (ledger, manuscript variables, figures), then render unless `--no-render` |
| `gate.sh` | lint, types, tests with coverage, instance checks and a bundle without rendering |
| `render_manuscript.py` | hydrate the manuscript and render PDF and HTML with the pinned template renderer |

```sh
uv run --locked python scripts/build.py --output output/build
```

`render_manuscript.py` needs `TEMPLATE_ROOT` to name a prepared docxology/template checkout at the revision in its `TEMPLATE_REVISION` constant. It re-executes itself with that checkout's interpreter.
