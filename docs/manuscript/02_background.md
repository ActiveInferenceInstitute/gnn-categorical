# Coherent theories, schemas and hard coding {#sec:background}

This section fixes notation and recalls the three results of Pugh and colleagues that the rest of the paper uses. It then gives the finite presentations that the software implements.

## Coherent logic and its models {#sec:logic}

::: {.definition #def:theory title="Signature and coherent theory"}
A **signature** $\Sigma$ has sorts, operation symbols $f : X_1 \times \dots \times X_n \to Y$ and predicate symbols $P \subseteq X_1 \times \dots \times X_n$. Terms are built from sorted variables and operations. **Coherent formulae** are built from equations $s = t$, predicates, $\top$ and $\bot$ by finite conjunction, finite disjunction and existential quantification. A **sequent** $\varphi \vdash_{\vec{x}} \psi$ relates two coherent formulae in a context $\vec{x}$ of variables that contains their free variables. A **coherent theory** is a set of sequents over a signature.
:::

This is the vocabulary of the source paper and of the standard references [@pugh2026coherent, Definitions 2.5 to 2.13; @johnstone2002elephant].

::: {.definition #def:model title="Structure and model"}
A $\Sigma$-**structure** $M$ in sets assigns a set $M(X)$ to each sort, a function to each operation and a subset to each predicate. A formula $\varphi$ in context $\vec{x}$ has an extension $[\![\varphi]\!]_M \subseteq M(\vec{x})$, defined by recursion on $\varphi$. The structure **satisfies** the sequent $\varphi \vdash_{\vec{x}} \psi$ when

$$
[\![\varphi]\!]_M \subseteq [\![\psi]\!]_M .
$$ {#eq:validity}

A **model** of a theory $\mathbb{T}$ is a structure that satisfies every sequent of $\mathbb{T}$. A **homomorphism** of structures is a family of functions, one for each sort, that commutes with operations and preserves predicates.
:::

::: {.example #ex:involution title="A theory with two models on two points"}
Let $\Sigma$ have one sort $X$ and one operation $t : X \to X$, and let $\mathbb{T}$ have the single sequent $\top \vdash_x t(t(x)) = x$. A model is a set with an involution. On a two-element set there are two: the identity and the swap. This theory is the schema theory of the category with one object and one arrow that is its own inverse, and it is the first case enumerated in Table [-@tbl:enumeration].
:::

Structures make sense in any coherent category $\mathcal{C}$, which is a category with finite limits, pullback-stable image factorizations and pullback-stable finite unions of subobjects. Every coherent theory has a **syntactic category** $\mathrm{Syn}(\mathbb{T})$, and models correspond to coherent functors:

$$
\mathbb{T}\text{-}\mathrm{Mod}(\mathcal{C}) \;\simeq\; \mathbf{Coh}\big(\mathrm{Syn}(\mathbb{T}),\, \mathcal{C}\big) .
$$ {#eq:classifying}

This is the classical theorem of Makkai and Reyes in the form used by Pugh and colleagues [@makkai1977first; @pugh2026coherent, Theorem 2.30]. Its status here is *cited*. The software works on the left side of ([-@eq:classifying]) with $\mathcal{C}$ the category of sets, where a model is a concrete table of values and validity ([-@eq:validity]) can be decided by enumerating the context. Replacing finite disjunction with disjunction of size less than a regular cardinal $\kappa$ gives $\kappa$-coherent logic, and allowing all set-indexed disjunctions gives geometric logic [@maclane1994sheaves].

::: {.definition #def:interpretation title="Interpretation and reduct"}
A **translation** $\iota$ from a signature $\Sigma$ to a theory $\mathbb{T}$ sends each sort of $\Sigma$ to a sort of $\mathbb{T}$, each operation to a term and each predicate to a coherent formula, with matching sorts. It extends to terms, formulae and sequents by substitution. An **interpretation** $\iota : \mathbb{S} \to \mathbb{T}$ is a translation of the signature of $\mathbb{S}$ that sends every sequent of $\mathbb{S}$ to a consequence of $\mathbb{T}$. For a structure $M$ of the signature of $\mathbb{T}$, the **reduct** $\iota^{*}M$ interprets each sort $X$ by $M(\iota X)$ and each symbol by the meaning of its image:

$$
(\iota^{*}M)(f) = [\![\iota(f)]\!]_M , \qquad (\iota^{*}M)(P) = [\![\iota(P)]\!]_M .
$$ {#eq:reduct}
:::

An interpretation induces a coherent functor between syntactic categories, and the reduct is precomposition with it. On set-valued models it is a functor $\iota^{*} : \mathbb{T}\text{-}\mathrm{Mod}(\mathbf{Set}) \to \mathbb{S}\text{-}\mathrm{Mod}(\mathbf{Set})$.

::: {.lemma #lem:satisfaction title="Satisfaction condition"}
Let $\iota$ be a translation from $\Sigma$ to $\mathbb{T}$ and let $M$ be a structure of the signature of $\mathbb{T}$. For every sequent $\sigma$ over $\Sigma$, the reduct $\iota^{*}M$ satisfies $\sigma$ if and only if $M$ satisfies $\iota(\sigma)$.
:::

*Proof.* By induction on terms, the value of $\iota(t)$ in $M$ under an assignment equals the value of $t$ in $\iota^{*}M$ under the same assignment, because ([-@eq:reduct]) defines each operation of the reduct as the value of its image. By induction on formulae, with bound variables renamed where a substitution would capture them, $[\![\iota(\varphi)]\!]_M = [\![\varphi]\!]_{\iota^{*}M}$. The claim follows from ([-@eq:validity]). $\square$

This is the satisfaction condition of institution theory for the institution of coherent logic [@goguen1992institutions]. It has a consequence that the package relies on. Coherent logic is complete for set-valued models [@makkai1977first; @johnstone2002elephant], so a translation is an interpretation of $\mathbb{S}$ in $\mathbb{T}$ exactly when the reduct of every set-valued model of $\mathbb{T}$ is a model of $\mathbb{S}$. A model whose reduct fails a sequent of $\mathbb{S}$ is therefore a witness that the translation is not an interpretation. The implementation is tested against [@lem:satisfaction] on random signatures, structures and translations. [@lem:satisfaction] is Lean-checked for many-sorted coherent sequents and theories, and for translations that send an operation to a defined term and a predicate to a formula (Section [-@sec:lean]).

## Schemas are theories {#sec:schemas}

::: {.definition #def:schema title="Functorial schema and instance"}
A **functorial schema** is a small category $\mathcal{D}$. An **instance** of $\mathcal{D}$ is a functor $\mathcal{D} \to \mathbf{Set}$, and a morphism of instances is a natural transformation.
:::

This is Spivak's functorial data model [@spivak2012migration]. The first result recalled here says that it is a fragment of coherent logic.

::: {.theorem #thm:schema title="Schemas as theories, cited"}
For every small category $\mathcal{D}$ there is a coherent theory $\mathrm{Sch}(\mathcal{D})$ with one sort for each object, one unary operation for each arrow, and one sequent $\top \vdash_x f(g(x)) = h(x)$ for each commuting triangle $fg = h$, such that for every coherent category $\mathcal{C}$ the category of functors $\mathcal{D} \to \mathcal{C}$ is equivalent to $\mathbf{Coh}(\mathrm{Syn}\,\mathrm{Sch}(\mathcal{D}), \mathcal{C})$ [@pugh2026coherent, Theorem 3.1].
:::

The package builds $\mathrm{Sch}(\mathcal{D})$ from a finite presentation of $\mathcal{D}$ by generating arrows and path equations, with one sequent per defining equation. A functor out of a presented category is an assignment on generators that respects the equations, so the models are the same. The correspondence is instance-checked in both directions: instances are models, and natural transformations are model homomorphisms (Section [-@sec:enumeration]).

## Term-defined morphisms {#sec:termdefined}

Fix a schema $\mathcal{D}$ whose category is finite, with its theory $\mathrm{Sch}(\mathcal{D})$ ([-@thm:schema]).

::: {.definition #def:termobj title="Objects of equations, presented models and term-defined morphisms"}
Because every operation of $\mathrm{Sch}(\mathcal{D})$ is unary, a **term** over a context $\vec{x} = (x_1, \dots, x_n)$ is a variable $x_i$ followed by a path of $\mathcal{D}$ out of its sort. An **object of equations** is a context $\vec{x}$ with a finite conjunction $E(\vec{x})$ of equations between such terms. Closing the equations of $E$ under every arrow gives a congruence on the terms over $\vec{x}$, and the quotient is the **presented model** $M_E$: a model of $\mathrm{Sch}(\mathcal{D})$ in which every element is the class of some term, two terms being equal exactly when $E$, together with the sequents of $\mathrm{Sch}(\mathcal{D})$, forces them equal in every model. The **generic assignment** of $M_E$ sends each $x_i$ to its own class. A morphism from $E(\vec{x})$ to an object $E'(\vec{y})$ is a tuple of terms $\vec{t}(\vec{x})$, one for each variable of $\vec{y}$, such that $E(\vec{x})$ proves $E'(\vec{t}(\vec{x}))$; it is **term-defined** by the formula $E(\vec{x}) \wedge \vec{y} = \vec{t}(\vec{x})$.
:::

This is the construction of Section [-@sec:enumeration], stated here for the proof below.

::: {.definition #def:provfunc title="Provably functional formula"}
A coherent formula $\theta(\vec{x}, \vec{y})$ over $\mathrm{Sch}(\mathcal{D})$ is **provably functional** from $E(\vec{x})$ to $E'(\vec{y})$ when, for a disjoint copy $\vec{z}$ of $\vec{y}$,
$$
E(\vec{x}) \vdash \exists \vec{y}.\, \theta, \qquad
E(\vec{x}) \wedge \theta(\vec{x}, \vec{y}) \vdash E'(\vec{y}), \qquad
E(\vec{x}) \wedge \theta(\vec{x}, \vec{y}) \wedge \theta(\vec{x}, \vec{z}) \vdash \vec{y} = \vec{z} ,
$$ {#eq:provfunc}
that is, $\theta$ is total on $E$, lands in $E'$, and is single-valued.
:::

::: {.proposition #prop:termdefined title="A provably functional formula is term-defined"}
Let $E(\vec{x})$ and $E'(\vec{y})$ be objects of equations of $\mathrm{Sch}(\mathcal{D})$ and let $\theta(\vec{x}, \vec{y})$ be provably functional from the first to the second. Then there is a morphism $\vec{t}(\vec{x})$ from $E$ to $E'$ such that $E(\vec{x}) \wedge \theta(\vec{x}, \vec{y})$ and $E(\vec{x}) \wedge \vec{y} = \vec{t}(\vec{x})$ entail each other.
:::

*Proof.* Every coherent formula over a signature with no predicates is provably equivalent to a finite disjunction of conjunctions of equations, each existentially quantified over the variables it does not share with its context, by distributing conjunction over disjunction and moving each quantifier to the front of the disjunct that binds it. Write $\theta$, over the context $(\vec{x}, \vec{y})$, as $\bigvee_i \exists \vec{z}_i.\, \psi_i(\vec{x}, \vec{y}, \vec{z}_i)$, each disjunct an object of equations over $(\vec{x}, \vec{y}, \vec{z}_i)$, as in Section [-@sec:enumeration].

Consider the presented model $M_E$ at its generic assignment $\xi$. It is a model of $\mathrm{Sch}(\mathcal{D})$ at which $E(\vec{x})$ holds, so totality gives a tuple $b$ in $M_E$ with $\theta(\xi, b)$. Every element of $M_E$ is, by construction, the class of some term over $\vec{x}$, so $b$ is represented by a tuple of terms $\vec{t}(\vec{x})$, one for each variable of $\vec{y}$. Since $\theta(\xi, b)$ holds, some disjunct holds: $\psi_i(\xi, b, c)$ for a tuple $c$ in $M_E$, itself represented by terms $\vec{u}(\vec{x})$ for the quantified variables $\vec{z}_i$. Equality in $M_E$ is provable equality from $E(\vec{x})$, so every equation of $\psi_i(\xi, b, c)$, read back as an equation of terms in $\vec{x}$, is provable from $E(\vec{x})$; hence
$$
E(\vec{x}) \vdash \psi_i(\vec{x}, \vec{t}(\vec{x}), \vec{u}(\vec{x})), \quad\text{so}\quad
E(\vec{x}) \vdash \exists \vec{z}_i.\, \psi_i(\vec{x}, \vec{t}(\vec{x}), \vec{z}_i), \quad\text{so}\quad
E(\vec{x}) \vdash \theta(\vec{x}, \vec{t}(\vec{x})) .
$$ {#eq:termdefined_witness}

Landing, applied to ([-@eq:termdefined_witness]), gives $E(\vec{x}) \vdash E'(\vec{t}(\vec{x}))$, so $\vec{t}$ is a morphism from $E$ to $E'$. Substituting $\vec{y} = \vec{t}(\vec{x})$ into ([-@eq:termdefined_witness]) gives $E(\vec{x}) \wedge \vec{y} = \vec{t}(\vec{x}) \vdash E(\vec{x}) \wedge \theta(\vec{x}, \vec{y})$. For the converse, $E(\vec{x}) \wedge \theta(\vec{x}, \vec{y})$ entails $E(\vec{x})$, which by ([-@eq:termdefined_witness]) entails $\theta(\vec{x}, \vec{t}(\vec{x}))$; single-valuedness, instantiated at $\vec{z} := \vec{t}(\vec{x})$, then turns $\theta(\vec{x}, \vec{y}) \wedge \theta(\vec{x}, \vec{t}(\vec{x}))$ into $\vec{y} = \vec{t}(\vec{x})$, so $E(\vec{x}) \wedge \theta(\vec{x}, \vec{y}) \vdash E(\vec{x}) \wedge \vec{y} = \vec{t}(\vec{x})$. $\square$

Nothing in the proof assumes that $\vec{x}$ or $\vec{y}$ is a single variable; it uses the context only to carry the generic assignment and the terms it makes available, so [@prop:termdefined] covers objects of equations in contexts of any number of variables alike. It fails for an object given by a disjunction of conjunctions of equations rather than by one conjunction, because such an object presents one generic model for each disjunct and not one generic model overall: functionality applied disjunct by disjunct, as above, gives a term on each piece, but nothing forces the terms given by different pieces to agree as a single formula, since each piece's presented model has its own congruence on its own terms. [@prop:termdefined] says nothing about a formula between objects given by disjunctions or existential quantifiers, which are not built as objects here.

## Hard coding {#sec:hardcoding}

The second result lets a theory contain data. Given a functor $F$ into a well-pointed coherent category with small sets of global elements, there is a coherent category $\delta$ and a functor $\rho$ into it such that every coherent functor $\varrho$ out of $\delta$ satisfies $F \cong \varrho\rho$ [@pugh2026coherent, Theorem 3.7]. Every model of the resulting theory therefore contains the data of $F$. The paper obtains $\delta$ as the smallest replete coherent subcategory containing the image of $F$ and its global elements.

For set-valued models there is a direct presentation.

::: {.definition #def:hardcode title="Hard coding of a finite structure"}
Let $M$ be a finite $\Sigma$-structure. Its **hard coding** $\mathrm{HC}(M)$ extends $\Sigma$ with a constant $c_a$ for each element $a$ of each sort, and has the four families of sequents ([-@eq:hardcode]) below.
:::

$$
\begin{aligned}
&\top \vdash_x \textstyle\bigvee_{a \in M(X)} x = c_a && \text{for each sort } X && \text{(closure)}\\
&c_a = c_b \vdash \bot && \text{for } a \neq b \text{ in one sort} && \text{(distinctness)}\\
&\top \vdash f(c_{a_1}, \dots, c_{a_n}) = c_{f^M(\vec{a})} && \text{for each operation and argument tuple} && \text{(tables)}\\
&\top \vdash P(c_{\vec{a}}) \ \text{ or } \ P(c_{\vec{a}}) \vdash \bot && \text{as } \vec{a} \in P^M \text{ or not} && \text{(predicates)}
\end{aligned}
$$ {#eq:hardcode}

::: {.proposition #prop:hardcode title="Models of a hard coding"}
Let $M$ be a finite $\Sigma$-structure and let $N$ be a structure for the signature of $\mathrm{HC}(M)$. Then $N$ is a model of $\mathrm{HC}(M)$ if and only if the assignment $a \mapsto c_a^N$ is an isomorphism from $M$ to the reduct of $N$ to $\Sigma$.
:::

*Proof.* Write $h(a) = c_a^N$. Closure says that $h$ is surjective on each sort, and distinctness says that it is injective. The table sequents say that $h$ commutes with every operation. The predicate sequents say that $\vec{a} \in P^M$ exactly when $h(\vec{a}) \in P^N$, so $h$ preserves and reflects predicates. A bijective homomorphism that reflects predicates is an isomorphism. Conversely, if $h$ is an isomorphism then each sequent of ([-@eq:hardcode]) holds in $N$ by transport along $h$. $\square$

The equivalence of [@prop:hardcode] is Lean-checked for many-sorted signatures in two forms. The four families of ([-@eq:hardcode]), read as conditions on a constant assignment, hold exactly when its components form an isomorphism of structures. When every carrier of $M$ is finite, a structure for the signature with constants is a model of $\mathrm{HC}(M)$, written as a coherent theory, exactly when its constants are such an assignment (Section [-@sec:lean]).

::: {.corollary #cor:categorical title="Hard codings are categorical"}
Any two models of $\mathrm{HC}(M)$ are isomorphic, by a unique isomorphism.
:::

*Proof.* If $N$ and $N'$ are models with constant assignments $h$ and $h'$, then $h' h^{-1}$ is an isomorphism by [@prop:hardcode]. Any isomorphism of models preserves constants, so it agrees with $h' h^{-1}$ on the image of $h$, which is everything. $\square$

[@cor:categorical] is Lean-checked for many-sorted signatures: the reducts of any two models of $\mathrm{HC}(M)$ are related by exactly one isomorphism that preserves the constants (Section [-@sec:lean]).

::: {.remark #rem:finite title="Why finiteness matters"}
The closure sequent uses one disjunction per sort, indexed by the elements of that sort. It is a coherent formula only when the sort is finite. A countably infinite sort needs a countable disjunction, and its hard coding is a geometric theory, which is the infinitary case the source paper records separately [@pugh2026coherent, Corollary 3.8]. This distinction returns in Section [-@sec:arithmetic].
:::

## Gluing and identifying {#sec:colimits}

The third ingredient is the calculus of colimits. The paper builds architectures as two-dimensional colimits in the $(2,1)$-category of coherent categories, which is complete and cocomplete [@kanalas2021coherent; @johnson2021two; @pugh2026coherent, Theorem 2.24]. Two cases are used. A pushout glues two theories along a shared one. A coequalizer identifies two global elements $f, g : 1 \to R$, and its models are the models in which $f = g$ [@pugh2026coherent, Theorem 4.14].

On presentations both have a simple form. The pushout of $\mathbb{L}$ and $\mathbb{R}$ over a shared subtheory is the union of their symbols and sequents, and its set-valued models are the pairs of models that agree on the shared part. The coequalizer adds the sequent $\top \vdash f = g$ for two closed terms. The package implements these two operations on presentations. It does not construct the colimits of coherent categories that they present, and the statement that the syntactic category of the union is the pushout of syntactic categories is *cited*, not checked.
