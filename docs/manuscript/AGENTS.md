# manuscript: agent guide

- **No typed numbers.** Write `{{TOKEN}}`. Tokens come from `categorical_gnn.ledger.manuscript_variables` and `categorical_gnn.build.variables`. The build refuses a numeral typed into prose. Numerals inside math, code, cross-reference labels and bracketed citations with locators are exempt.
- **Statuses.** Each claim is cited, instance-checked, Lean-checked in this repository, Lean-checked upstream, a proposition proved by hand in the manuscript or an analogy. Say which.
- **Cross-references.** Labels are `{#sec:x}`, `{#eq:x}`, `{#fig:x}`, `{#tbl:x}`, `{#thm:x}`, `{#prop:x}`, `{#def:x}`. Every displayed equation closes with `$$ {#eq:label}`. Formal statements use fenced divs: `::: {.proposition #prop:x title="..."}`.
- **Citations.** Every key in `references.bib` must be cited and every cited key must exist. Resolve a DOI at its registry before adding an entry.
- **Figures** are produced by `categorical_gnn.build.make_figures` and referenced as `../figures/name.png` with alt text.
- Present tense, one story told once. No session history.
