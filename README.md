# Categorical GNN

Generative models written in [Generalized Notation Notation](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation) (GNN), presented as models of coherent theories.

The method follows Pugh, Grundy, Cirstea and Harris, [*Presenting Neural Networks via Coherent Functors*](https://arxiv.org/abs/2604.15100), who present a neural network architecture as a coherent category whose set-valued models are the networks of that architecture. This package applies the same idea to discrete Active Inference generative models, and ties the result by declaration name to the Lean formalization in [FEP_Formal](https://github.com/ActiveInferenceInstitute/fep_formal).

## What it does

For a GNN file with tensors `A`, `B`, `C`, `D`, `E`, the package builds:

| Object | Meaning | Module |
|:--|:--|:--|
| Connection schema | the GNN connection graph as a functorial schema, and its coherent theory `Sch(D)` | `gnn_io`, `schema` |
| Architecture theory | hard-coded index sets and arithmetic, one operation per tensor; models are all tensor assignments | `generative` |
| Stochastic theory | adds non-negativity and unit-column sequents for each probability tensor | `generative` |
| Fixed theory | identifies each entry with its authored value; one model | `generative` |
| Evaluation reduct | prediction `p(o) = Σ_s A(o,s)·D(s)` as the reduct of a model along an interpretation | `morphisms`, `generative` |
| Factorized models | several state factors, modalities and control factors: state and outcome axes bound to declared variables by name and by `Connections`, action axes to a joined action variable or an index sort of their own, the three theories, and one predicted law per modality | `factorized` |
| Tied architectures | ties, fixes and structural hypotheses such as an action-independent or deterministic transition tensor, with their parameter counts; declared in a GNN file by a `Tying` section | `tying`, `gnn_tying` |
| GNN export | a model, or every model of a theory, written back as GNN files that pass GNN's own validation | `gnn_export` |
| Canonical comparison | this package's exact verdicts beside what GNN's canonical builder does on load | `gnn_canonical` |
| Term category | for a schema whose category is finite, the part of the syntactic category on one-variable contexts and term-defined morphisms, with its functors to finite sets matched to models | `syntactic` |
| Coherent formulas | for the same schemas, entailment between formulas with disjunction and existential quantification, decided in all set-valued models through presented models, with countermodels, images and unions, and a bounded check that functional relations are term-defined | `coherent` |
| Finite limits | for the same schemas, contexts of several variables and objects given by equations, with term-defined morphisms written as formulas, products, equalizers and their denotation in models, checked on listed families | `cartesian` |
| Factorized inversion | the posterior on joint states and its marginal on each state factor, as translations into relations, decided over finite arithmetics and computed by division for the factorized files | `inversion`, `factorized` |
| Inversion | the posterior as a relation defined by Bayes' rule with the division cleared; its translated sequents hold in a model over a finite commutative ring, in which every element is non-negative and unit holds exactly of one, exactly when the model's evidence is invertible | `inversion` |
| Markov mirror | exact finite laws and kernels matching FEP_Formal's Lean definitions | `markov` |
| Crosswalk | Python object ↔ Lean declaration, verified against the Lean sources | `fep_formal_bridge` |

It then decides, sequent by sequent, whether an authored model is a model of each theory under three arithmetics: exact binary floating point, floating point with a tolerance, and exact rationals read from the authored decimals.
The GNN extractor uses doubles. Loading rejects a tensor literal when the double's shortest decimal representation has a different numerical value from the authored literal.

## Run it

Install [uv](https://docs.astral.sh/uv/). Start in a terminal with Git installed. For installing built wheels outside a checkout with exact dependency revisions and checking which commands need a checkout, see [docs/distribution.md](docs/distribution.md).

```sh
git clone https://github.com/ActiveInferenceInstitute/gnn-categorical.git
cd gnn-categorical
uv python install 3.14
uv sync --locked
uv run --locked pytest
uv run --locked categorical-gnn models
uv run --locked categorical-gnn analyze actinf_pomdp_agent
uv run --locked categorical-gnn check
```

More commands:

```sh
uv run --locked categorical-gnn theory markov_chain --level stochastic
uv run --locked categorical-gnn theory markov_chain --level fixed --format json
uv run --locked categorical-gnn export markov_chain --output output/chain.md
uv run --locked categorical-gnn canonical actinf_pomdp_agent
uv run --locked categorical-gnn lean
uv run --locked categorical-gnn attest --output output/attestation.json
```

`theory` prints the sequents of a model's architecture, stochastic or fixed theory by family. `export` writes a model as a GNN file and checks that GNN validates it and that it reads back unchanged. `canonical` shows what GNN's canonical builder changes. `lean` checks the record of the Lean library, and `lean --write-examples` writes the descriptions of the bound example files into it. `factorized` checks the models with several state factors and modalities in `models/factorized/`, or the files named. `theory --level tied` prints the theory a file's `Tying` section declares, and `export` writes that section back with the tensors, in the single-factor or the factorized layout.

`analyze` prints, for each arithmetic, which theories the authored model satisfies, each failing sequent with its counterexample, and the predicted outcome values. `check` runs the exhaustive instance checks and exits non-zero if one fails. A model that fails the stochastic theory is a reported result, not an error.

Use it as a library:

```python
from categorical_gnn import gnn_io
from categorical_gnn.arithmetic import decimal_rationals
from categorical_gnn.generative import GenerativeTheories, shape_of

model = gnn_io.load("markov_chain")
theories = GenerativeTheories(shape_of(model.tensors), decimal_rationals())
structure = theories.model(model.tensors)

structure.is_model(theories.stochastic)        # True
theories.evaluation.reduct(structure).apply("p", ("o0",))   # Fraction(1, 2)
```

## Claim statuses

Every statement in the code, the documentation and the manuscript carries one of five statuses.

| Status | Meaning |
|:--|:--|
| cited | a theorem of a cited source, used as stated |
| instance-checked | verified here by exhaustive enumeration or exact computation on specific finite cases |
| lean-checked | a theorem of the Lean library in `lean/`, proved against Mathlib with no `sorry` and no added axiom, in the scope stated beside it |
| lean-checked-upstream | a declaration of FEP_Formal at the pinned revision; this project reads the Lean sources and does not rebuild them |
| analogy | a structural correspondence that is argued and not formalized |

The package builds finite presentations and decides satisfaction in set-valued structures. It builds two parts of the syntactic category of a schema theory (the term category and the objects given by equations) and does not construct the syntactic category of a coherent theory, coherent functors, or the two-dimensional colimits of coherent categories. Those are cited. See [docs/claims.md](docs/claims.md) and the limits section of the manuscript.

## The Lean library

`lean/` proves, in Lean 4 against Mathlib: the satisfaction lemma, the hard-coding proposition, its categoricity, model transfer and the fiber statement for many-sorted coherent theories and translations into defined terms; the architecture, stochastic and fixed theories as coherent theories with their models over a fixed arithmetic and, with a finite arithmetic hard coded, on any carriers, including that any two models of the fixed theory are related by exactly one isomorphism; the stochastic and fixed theories for families of state factors and modalities, over a fixed arithmetic and, with a finite arithmetic hard coded, on any carriers, and their evaluation translation over a fixed arithmetic; homomorphisms of structures, with the reduct along a translation as a functor on them; the inversion translation and the four sequents of the theory of a posterior, whose translations hold exactly when the evidence is a unit, for finite commutative rings in which every element is non-negative, on any carriers with the hard coding included, and exactly when it is not zero for ordered fields with non-negative joint masses; that the tensors of a bound file's description, read in the factorized layout, are a model of the stochastic theory exactly when each likelihood, transition and prior is a law and each habit the file has is a law, preferences being unconstrained; a conformance predicate for the description of a bound factorized file, distinct from FEP_Formal's stricter one, whose conforming tensors are a model of the stochastic theory; that the joint payload of a rational factorized model that satisfies the law sequents meets the payload fields of FEP_Formal's `DiscreteConforms`; that the models of the stochastic theory over the rationals are the payloads meeting the stochasticity fields of FEP_Formal's `DiscreteConforms`; the evaluation translation, with the model-level part of the evaluation proposition over commutative semirings, including the hard-coding sequents of the theory of a law for a finite semiring; a counterexample in the four-element grid arithmetic; and the equation-free object-level part of the schema theorem. Each theorem's scope is in [lean/README.md](lean/README.md).

```sh
cd lean
lake exe cache get
lake build
lake env lean Audit.lean
```

A clean build fetches FEP_Formal's Lean package at the pinned commit, which needs read access to that repository, and compiles the part of it that `Bridge.lean` imports. The Python suite does not need Lean. It checks that every mapped declaration exists, that the sources hold no placeholder, and that the build receipt matches the files.

## Build the manuscript

The manuscript in [docs/manuscript/](docs/manuscript/) is rendered by the [docxology/template](https://github.com/docxology/template) pipeline at a pinned revision. Every number in it is a `{{TOKEN}}` resolved from a ledger computed at build time, and the build fails if a numeral is typed into the prose.

Prepare the renderer once. Use an absolute path. The revision is the value of `TEMPLATE_REVISION` in [scripts/render_manuscript.py](scripts/render_manuscript.py).

```sh
export TEMPLATE_REVISION="c8f4a979978f103d7ab4631b6fc8a38dee36a34f"
export TEMPLATE_ROOT="/absolute/path/to/prepared/template"
git init "$TEMPLATE_ROOT"
git -C "$TEMPLATE_ROOT" fetch --depth 1 https://github.com/docxology/template.git "$TEMPLATE_REVISION"
git -C "$TEMPLATE_ROOT" checkout --detach FETCH_HEAD
uv sync --project "$TEMPLATE_ROOT" --locked --no-default-groups
(cd "$TEMPLATE_ROOT" && npm ci --ignore-scripts --no-audit --no-fund)
```

The pinned npm lock supplies MathJax and its fonts for offline HTML. To read the exported site, serve the bundle locally with `python -m http.server --bind 127.0.0.1 --directory output/build` and open `/web/`. The template needs a writable temporary directory in its checkout for its confined asset exporter.

Then build. XeLaTeX with the TeX Gyre fonts, Pandoc and pandoc-crossref must be on the path.

```sh
uv run --locked python scripts/build.py --output output/build
```

The [illustrated reading guide](docs/visual-abstracts.md) traces the generated cover and four graphical abstracts to their evidence. The bundle holds `ledger.json`, `manuscript-variables.json`, `opening-rgb.json`, `figures/`, `pdf/categorical-gnn.pdf`, `web/index.html` and `render.json`, which records the digest of every input. Add `--no-render` to stop after the ledger and figures.

## Layout

| Path | Contents |
|:--|:--|
| `src/categorical_gnn/` | the package |
| `tests/` | the test suite: real structures and real GNN files, no mocks |
| `models/` | upstream GNN examples with a source manifest, plus original indexed and tied models |
| `docs/manuscript/` | manuscript sections, bibliography and render configuration |
| `scripts/` | thin entry points for the build and the render |
| `docs/` | architecture, claim statuses and the FEP_Formal bridge |
| `data/` | the claim ledger |
| `lean/` | a Lean 4 library proving the manuscript's propositions, each in a stated scope |

## Pinned sources

| Source | Pin |
|:--|:--|
| Generalized Notation Notation | `9c8c9a21732c0e705ae64fae0972fb0f836e4676` (typed extraction contract, following 6.0.0) |
| FEP_Formal | `df800b541483e3fc8d9d65564679a32cfa5e8279` (version 2.2.0) |
| Lean toolchain and Mathlib | `leanprover/lean4:v4.36.0`, Mathlib `fc4f59e577feb1a4956671bc04ac18aaaf8cd842` (the pins of FEP_Formal); `lean/` requires FEP_Formal's Lean package at the same commit as the Python dependency |
| docxology/template renderer | see `TEMPLATE_REVISION` in `scripts/render_manuscript.py` |

## License

The code, manuscript sources and distributed models in this revision use Apache-2.0. Eighteen examples are unmodified copies of the upstream GNN 6.0.0 Apache distribution. Their upstream paths, SHA-256 digests and attribution are in the [source manifest](models/sources.json) and [NOTICE](NOTICE). The indexed and tied examples were authored for this project.

## Checking composition across model files

Use `categorical-gnn compose-likelihoods MANIFEST` to check an explicitly labeled chain
of discrete GNN likelihoods. The JSON evidence binds each model to its source digest
and reports direct and staged predictions in exact arithmetic. Add a prior direction
to measure how much Fisher information each fixed likelihood preserves. [Method and worked example](docs/routed-composition.md)

## Active Inference Skills

See the [repository skill bundle](skills/README.md) for portable procedures, their source revisions, and installation instructions.
