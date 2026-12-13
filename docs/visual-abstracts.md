# Reading the opening figures

The [paper configuration](manuscript/config.yaml) selects a generated cover and an ordered sequence of captioned Markdown pages. The figures have a common convention. A label gives an exact value and an area, length or symbol encodes its role. Each claim below has the scope of the named example.

| Physical page | What to read | How to check it |
|---|---|---|
| Cover | The middle-gray arc gives the mass on the first label, in the order declared for that stage. The other label receives the remainder. | Follow the ordered labels in the [likelihood chain](examples/likelihood-chain.json). Only the first prior and the two likelihoods participate. |
| [2 · Coin](manuscript/atlas_a_coin.md) | Each of the two likelihood columns and the prior can take one of the three displayed normalized pairs. | The six entries admit four arithmetic values including overflow. The stochastic laws leave three independent choices of pairs, so the count falls from 4⁶ to 3³. See [the construction](manuscript/03_generative.md). |
| [3 · Stochastic laws](manuscript/atlas_b_laws.md) | Read across a row for the same authored model under exact floating-point equality, the configured tolerance and exact rational arithmetic. | The checks keep the original tensor axes and entries. A pass in the routed example applies to the selected likelihoods. A failure here can concern other tensors. See [the model results](manuscript/04_results.md). |
| [4 · Local sensitivity](manuscript/atlas_c_fisher.md) | The first slope describes motion of one label. The bar aggregates both labels through squared scores. | Reproduce the [exact information balance](routed-composition.md) for the fixed kernels and prior direction. This is an instance check. |
| [5 · Crosswalk](manuscript/atlas_d_bridge.md) | Each dot is a mapping entry. The rows separate restatements, finite checks, related subjects and missing counterparts. | Read the [crosswalk guide](fep_formal_bridge.md) before interpreting any declaration as a proof of a specific claim. |

## Generate the paper

Prepare the [pinned renderer and offline assets](../README.md#build-the-manuscript) and run from a source checkout.

```sh
uv run --locked python scripts/build.py --output output/reading
```

The [drawing code](../src/categorical_gnn/atlas.py) consumes the checked likelihood chain, enumeration, model results and verified crosswalk. It emits PNG and SVG versions into the bundle. The build stores hashes of the decoded RGB pixels in `opening-rgb.json`. The template lays out the complete PDF and HTML. The [renderer](../scripts/render_manuscript.py) compares each opening PDF image with its declared pixel hash, checks that the packaged web cover equals the generated PNG, and records the image order in `render.json`. A different order, a substituted PDF image or a changed cover fails validation.

Open `pdf/categorical-gnn.pdf` and `web/index.html` inside the bundle. Keep the figures, web assets and rendered asset notices alongside the documents. The source checkout contains the figures’ inputs and generation code.
