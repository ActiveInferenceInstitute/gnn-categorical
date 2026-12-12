# scripts: agent guide

- Scripts are thin. They parse arguments and call `categorical_gnn.build`. Put logic in `src/`.
- `render_manuscript.py` runs under the template's interpreter, where `categorical_gnn` is not installed. It may import only the standard library, `yaml`, `pypdf` and the template's `infrastructure`. It reads values from the bundle's `manuscript-variables.json`.
- Changing `TEMPLATE_REVISION` requires a full render and a look at the PDF.
