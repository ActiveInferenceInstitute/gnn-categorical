# Results {#sec:results}

All numbers in this section are read from a ledger that the package computes from the GNN files and the theories. None is typed into the text.

## Models and their schemas {#sec:models}

The repository carries {{MODEL_COUNT}} discrete models copied unchanged from the GNN example collection at the recorded source snapshot `{{SAMPLE_CORPUS_REVISION}}`. Table [-@tbl:models] lists them with the size of their connection schemas. Every schema theory falls in the fragment with sorts and unary operations only, as [@thm:schema] predicts. Figure [-@fig:schema] draws one schema in full and Figure [-@fig:gallery] shows six more.

| Model | File | Variables | Directed | Undirected | Entries | Fragment |
|:----------------------|:---------------------------------|-----------:|----------:|-------------:|--------:|:-----------|
{{MODEL_TABLE_ROWS}}

: GNN models and their connection schemas. Directed connections become arrows and undirected connections become spans. Entries is the number of tensor entries, the dimension of the architecture. {#tbl:models}

![The connection schema of the Active Inference POMDP agent. Boxes are GNN variables. Small pale nodes are the apex objects of spans, one for each undirected connection. The schema has {{ACTINF_POMDP_AGENT_SCHEMA_OBJECTS}} objects and {{ACTINF_POMDP_AGENT_SCHEMA_ARROWS}} generating arrows and no path equations.](../figures/schema-actinf-pomdp-agent.png){#fig:schema width=78% alt="A directed graph of the variables of the POMDP agent, with small intermediate nodes for undirected connections."}

![Connection schemas of six further models, drawn with the same conventions. The schema of a model is the shape of its dependencies and carries no numbers.](../figures/schema-gallery.png){#fig:gallery width=100% alt="Six small directed graphs, one for each of six GNN models, with boxes for variables and small dots for undirected connections."}

The three theories of [@def:theories] grow with the model. Figure [-@fig:families] counts their sequents by family for three models. The hard coding of the index sets contributes the closure and distinctness families, the stochastic theory adds one non-negativity and one unit sequent for each probability tensor, and the fixed theory adds one equation for each tensor entry.

![Sequents of the architecture, stochastic and fixed theories of three models over the rationals, by family. The hard coding of the arithmetic is not written out for this arithmetic and is not counted.](../figures/sequent-families.png){#fig:families width=92% alt="Stacked horizontal bars of sequent counts by family for the three theories of three models."}

## Which authored models are stochastic {#sec:lawchecks}

Each authored model is a model of its architecture theory by construction. Whether it is a model of the stochastic theory depends on the arithmetic. Table [-@tbl:laws] gives the result for three arithmetics: exact binary floating point, floating point with $\mathrm{unit}$ widened to a tolerance, and exact rationals read from the authored decimals. Figure [-@fig:laws] shows the same results as a matrix.

| Model | Float, exact | Float, tolerance | Rationals |
|:--------------------------|:---------------------|:---------------------|:---------------------|
{{LAW_DECLARED_ROWS}}

: Is the authored model a model of the stochastic theory, with tensors read in the order GNN declares? A failing sequent is named with the indices of its counterexample. {#tbl:laws}

![Satisfaction of the stochastic theory by each authored model, read in the declared order, under each arithmetic. A check is a model. A cross marks a failing law sequent.](../figures/law-checks.png){#fig:laws width=86% alt="A matrix of models by arithmetics marking which authored models satisfy the stochastic theory."}

Over the rationals {{CLASS_STOCHASTIC_COUNT}} of the {{MODEL_COUNT}} models satisfy the stochastic theory as declared. Under exact floating point {{TOTAL_STOCHASTIC_MODELS_FLOAT64}} do, and with the tolerance {{TOTAL_STOCHASTIC_MODELS_FLOAT64_TOL}} do. The models that fail fall into separate kinds, and the theory tells them apart.

**Rounding is visible to the theory.** {{CLASS_ROUNDING_COUNT}} models are stochastic over the rationals and are not models of the exact floating point theory: {{CLASS_ROUNDING_MODELS}}. Each has a column that is exactly normalized as written in decimal and whose left-folded binary sum differs from one in the last place. The source paper adopts floating point so that hard coding stays coherent. These cases show the price. Over floating point the exact unit sequent is the wrong axiom for a kernel, and the tolerance has to enter the theory as a predicate, as [@rem:unit] allows.

**Axis order is a hypothesis the theory can test.** GNN declares the transition tensor as $B[s', s, u]$. Some files write the literal as one matrix per action, which puts the action axis first. When there are as many actions as states both readings have the same shape, so no shape check distinguishes them. Table [-@tbl:lawsouter] re-reads every three-axis transition tensor with the action axis first. {{CLASS_ORIENTATION_COUNT}} models fail the unit sequent for $B$ as declared and satisfy the whole stochastic theory when re-read: {{CLASS_ORIENTATION_MODELS}}. The stochastic theory settles which reading the authored numbers support without assuming one.

| Model | Float, exact | Float, tolerance | Rationals |
|:--------------------------|:---------------------|:---------------------|:---------------------|
{{LAW_OUTER_ROWS}}

: The same question for the models whose three-axis transition tensor can be re-read with the action axis first. {#tbl:lawsouter}

**Truncated decimals are not laws.** {{CLASS_DEFICIT_COUNT}} models fail the stochastic theory over the rationals in every reading: {{CLASS_DEFICIT_MODELS}}. The POMDP agent writes a uniform prior over its states as `{{ACTINF_POMDP_AGENT_UNIFORM_LITERAL}}` in each entry. The entries do not sum to one, and the unit sequents for $D$ and $E$ fail in all three arithmetics. The file describes a uniform distribution and specifies a sub-normalized one.

**Floating point can accept what the rationals reject.** The converse also occurs. Models that satisfy the exact floating point theory in a reading in which they fail the rational one number {{CLASS_FLOAT_ONLY_COUNT}}: {{CLASS_FLOAT_ONLY_MODELS}}. There the prior is a third written to the precision of a double. The decimal is not a third, so the rational sum is not one, and the binary sum rounds to exactly one. Rounding hides a deficit here, where in the first kind it created one.

Figure [-@fig:columns] puts the three sizes of deviation on one axis. Columns that are exactly normalized in both arithmetics sit at zero. Rounding moves the floating point sum by about the spacing of doubles near one and leaves the rational sum at zero. Truncated decimals move both by the size of the truncation, several orders of magnitude above any rounding and on the far side of the tolerance.

![Distance of each law column from one, as a left-folded floating point sum and as an exact rational sum, for the tensors that have a column off one in either arithmetic. Each row is one tensor of one model with its number of columns. A three-axis transition tensor is taken in the reading the stochastic theory accepts. All other probability tensors of the repository's models are exactly one in both arithmetics.](../figures/column-sums.png){#fig:columns width=96% alt="A dot plot on a logarithmic axis with three clusters: exactly zero, around ten to the minus sixteen, and around ten to the minus five, with a tolerance line between the last two."}

## Prediction {#sec:prediction}

Table [-@tbl:prediction] gives the evaluation reduct of each authored model over the rationals: the outcome values $\sum_s A(o,s) D(s)$, with any law sequent of $\mathbb{T}_{\mathrm{law}}$ that the result fails over the rationals and over exact floating point. By [@prop:evaluation] no such failure can occur over the rationals for a model of the stochastic theory. A failure over the rationals therefore marks a model that is not stochastic, and its predicted values inherit the missing or surplus mass of its tensors.

| Model | Predicted outcome values (rationals) | Fails, rationals | Fails, float |
|:--------------------|:----------------------------------------------------|:--------------|:-----------|
{{PREDICTION_SUMMARY_ROWS}}

: Evaluation reducts of the authored models. {#tbl:prediction}

Where the last two columns differ, floating point rounding has changed whether the predicted values sum to exactly one. Over the rationals the reduct agrees exactly with composition of stochastic matrices, $D \mathbin{;} A$, for every model whose tensors are exact laws. Figure [-@fig:string] shows the generative step as a string diagram for three shapes.

![One step of a discrete generative model as a string diagram in the Markov category of finite stochastic matrices, for three model shapes. The prior $D$ prepares a state, which is copied. One copy passes through the likelihood $A$ to an outcome and the other through the transition $B$. In (b) the action is an open input, and in (c) it is prepared by the policy prior $E$.](../figures/string-diagrams.png){#fig:string width=92% alt="Three string diagrams with boxes D, A, B and E and a copy node on the state wire."}

## Composing predictions across named model interfaces {#sec:routedprediction}

Can the observation of one model serve as a state of the next? For the sensor and readout example, the interpretation assigns the sensor outcomes and the readout states the same ordered labels. The reader verifies the digest of each model and checks the dimensions, nonnegativity, and exact column sums of each likelihood. Equal dimensions alone would also admit a reversal of the state meanings. The qualification rejects a reversal of the declared labels before it multiplies the kernels.

The first prior is pushed through the sensor and then the readout. In the outcome order `{{CHAIN_LABELS}}`, this staged calculation returns `[{{CHAIN_STAGED}}]`. Applying the composite likelihood to the same prior returns `[{{CHAIN_DIRECT}}]`. These are exact rational masses. This instance checks the interpretation recorded by manifest `{{CHAIN_MANIFEST_DIGEST}}`; the general predictive-composition result has its own upstream Lean declaration in the crosswalk. An exchange of messages between running agents would require additional assumptions about time and state updates.

How much of a change in the prior reaches the readout? We perturb the prior in direction `[{{CHAIN_DIRECTION}}]` and keep both likelihoods fixed. For mass $p$ with slope $v$ we compute directional Fisher information as $\sum_{x:p(x)>0}v(x)^2/p(x)$. It falls from `{{CHAIN_PRIOR_INFORMATION}}` at the prior to `{{CHAIN_STAGE_1_INFORMATION}}` at the sensor and `{{CHAIN_STAGE_2_INFORMATION}}` at the readout. The direct and staged slopes agree. The sum of the weighted squared score changes equals the information loss of `{{CHAIN_TOTAL_LOSS}}` through the composite. This is an instance check for the stated direction.

## Instance checks by enumeration {#sec:enumeration}

The general statements of Section [-@sec:background] are cited or proved there, and [@prop:inversion] is proved in Section [-@sec:inversion]. The package also checks each one on small finite cases by listing every structure of a signature and filtering. Table [-@tbl:enumeration] gives the scope and the outcome of each check. These are instance checks, and their value is that they exercise the implementation against the statements on cases small enough to exhaust.

| Check | Statement | Observed | Result |
|:------------------------|:-------------------------------------|:------------------------|:--------|
{{ENUMERATION_ROWS}}

: Exhaustive instance checks. Every count is computed by enumeration. {#tbl:enumeration}

Figure [-@fig:tower] summarizes the nesting of the three theories for the smallest case, and Figure [-@fig:square] places them beside the theory of outcome laws for the coin of [@ex:coin].

![The three theories of the smallest shape over the integers modulo two, with the number of sequents in each and the number of models found by exhaustive enumeration. Each theory extends the one before it and has fewer models.](../figures/theory-tower.png){#fig:tower width=86% alt="Three boxes labeled architecture, stochastic and fixed, connected by arrows, each with a sequent count and a model count."}

![Theories above, model classes below, for the coin over the grid with halves. The evaluation translation $\iota$ runs from the theory of outcome laws into the stochastic theory, and its reduct $\iota^{*}$ runs back on models. The fixed theory extends the stochastic theory and has one model.](../figures/theory-square.png){#fig:square width=88% alt="Two rows of three boxes. The top row holds three theories joined by arrows to the right. The bottom row holds their model classes joined by arrows to the left."}

One check lists the fibers of the evaluation reduct. Figure [-@fig:fibers] shows them for the coin. Several models predict the same law, so a dataset of outcome frequencies determines a fiber and not a model, which is the logical form of non-identifiability ([@cor:fiber]). The fourth fiber collects the stochastic models whose predicted values leave the grid, the case of [@rem:semiring]: over this arithmetic the evaluation translation is not an interpretation, and these models are the witnesses.

One check concerns a shape with two state factors (Section [-@sec:factorized]). It lists every assignment over the integers modulo two, decides for each one from its entries alone whether every column sums to one, compares that with membership in the models of the stochastic theory, and compares each evaluation reduct with the sum over joint states written out.

One check builds a part of a syntactic category. For a schema whose category is finite it constructs the term category of the schema theory, whose objects are the sorts and whose morphisms are the terms in one variable up to provable equality, from the paths of the schema and its equations. It then lists the functors from that category to finite sets, each as a function for every morphism, and compares them with the models of the theory. This is [@thm:schema] on the contexts with one variable and the morphisms given by terms. The next check adds contexts of several variables. An object is a context with a conjunction of equations between terms, and since every operation of a schema theory takes one argument, a term is a variable followed by a path. The equations of an object generate a congruence on the terms over its context, and the quotient is a model of the schema theory, the model the object presents. A morphism from one object to another is a term over the context of the first for each variable of the second, up to equality in the presented model, such that the equations of the second hold, and it is written out as a formula. The product of two objects puts their contexts side by side, the equalizer of two morphisms adds the equations that they agree, a pullback is a product with such equations, and the empty context is terminal. The check runs over a family of objects for each of three schemas: for an involution and for a map of order three, the plain object, its fixed points, its square and the graph of the map, and for a commuting square its four sorts and the object of pairs that agree in the corner, which is the pullback. It confirms that each presented model is a model of the schema theory, that on one-variable objects without equations the morphisms and composites are those of the term category, that identities and associativity hold, and that the products, the equalizers, the terminal object and the pullbacks of maps between one-variable objects have their universal properties against every object of the family. In each listed model it confirms that the tuples an object denotes are as many as the homomorphisms out of its presented model, that identities go to identities and composites to composites, and that the formula of each morphism is a functional relation. The numbers of morphisms in Table [-@tbl:enumeration] are compared with counts made by hand. This is the part of the syntactic category on objects given by equations. Objects given by disjunctions or existential quantifiers are not built, that the term-defined morphisms are all the morphisms of the syntactic category between these objects is not checked here (the next check tests it over a bounded list of formulas), and the universal properties are checked on the family and not proved.

A further check concerns the formulas that objects of equations leave out: disjunctions and existential quantifiers. Every coherent formula of a schema theory is a disjunction of formulas that quantify existentially over a conjunction of equations, and each such disjunct presents a model, as an object of equations does. A premise entails a conclusion in every set-valued model exactly when the conclusion holds, in the model each disjunct of the premise presents, of the elements that the free variables name there: an assignment that satisfies a disjunct in any model extends to a homomorphism out of the presented model, and homomorphisms preserve coherent formulas. The package decides entailment this way and returns the presented model as a countermodel when it fails. That truth in all models is provability is the completeness theorem for coherent logic, which is cited [@makkai1977first]. The check runs over the families of the previous one, with every model on carriers of at most one element for each sort, the empty model among them, added to the listed models. It confirms that every entailment the decision accepts holds in every listed model, that every one it rejects has a countermodel that is a model of the schema theory and that the general sequent checker confirms, that the image of each morphism, written as a formula, denotes in each model the set of values of the function the morphism denotes, and that a disjunction entails a formula of the pool exactly when both of its parts do. It also takes a bounded list of candidate relations between one-variable objects (conjunctions of at most two equations, the same under one quantified variable, and disjunctions of two equations), keeps those that are functional in every set-valued model, and finds for each a term-defined morphism with an equivalent formula, and conversely the formula of each morphism between such objects is functional and matched to that morphism. This is an instance check over the stated candidates, and that every provably functional formula between objects of equations, in contexts of any number of variables, is term-defined is [@prop:termdefined], proved in Section [-@sec:termdefined] by evaluating the formula at the generic assignment of the presented model it is functional on. The proof does not extend to formulas between objects given by disjunctions, for the reason given there, and the syntactic category with these formulas as objects is not built.

The last two checks concern inversion (Section [-@sec:inversion]). The first treats one state factor. It lists every stochastic model of the shape with two states and two outcomes over the integers modulo three and modulo four. For each model and each outcome it decides from the entries whether the evidence is invertible, checks that the translated sequents of the posterior theory all hold in exactly those cases, and compares the posterior the translated relation gives with the joint mass times the inverse of the evidence. Over the integers modulo three the evidence that is not invertible is zero, and over the integers modulo four it is also a zero divisor.

The second treats a likelihood over two state factors with two states each, over the integers modulo two. It lists every stochastic model and each outcome, and confirms that the translated sequents of the theory of a posterior on joint states hold exactly when the evidence is invertible, that the same is true of the theory of the posterior marginal of each factor, and that each marginal value is then the sum of the joint posterior values over the other factor. The expected counts are made by hand: the two evidences of a model sum to one, so exactly one of them is invertible.

![The stochastic models of the coin over the grid with halves, grouped by the outcome values they predict. Three fibers lie over laws. The fourth holds the models whose predicted values overflow.](../figures/fibers.png){#fig:fibers width=84% alt="A lollipop chart of four fiber sizes."}
