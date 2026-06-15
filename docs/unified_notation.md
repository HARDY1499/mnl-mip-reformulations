# Step 1 — The Three MNL Reformulations in a Single, Unified Notation

> Markdown companion to `step1_unified_notation.tex` / `.pdf` (the authoritative math
> document). GitHub renders the `$...$` / `$$...$$` math below via MathJax.

This note rewrites the three linear/MIP reformulations of the multinomial logit (MNL)
choice model with **multiple customer segments** (latent classes) in one consistent
notation so they can be compared directly:

- **MD** — Méndez-Díaz, Miranda-Bront, Vulcano & Zabala (2014, *Discrete Applied Mathematics*)
- **Haase** — Haase & Müller (2014, *EJOR*), with tight bounds from Krohn, Müller & Haase (2021, *OR Spectrum*, Appendix 1)
- **Şen** — Şen, Atamtürk & Kaminsky (2018, *Operations Research*)

Two structural differences worth flagging up front: (i) the **segment weight $\omega_\ell$
is absent from Haase's original formulation** (it is single-segment), and (ii) Haase works
directly in probability space using the MNL's **constant-substitution pattern**, rather
than introducing a reciprocal variable.

## 1. The common ground: one choice model

A firm offers a subset (assortment / set of open facilities) of a product set $N$. A
customer belongs to one of several latent **segments** $\ell \in L$. Within a segment,
choice follows a plain MNL; across segments we mix. This "mixture of MNLs" is the
latent-class MNL (MD), the mixed MNL / MMNL (Şen), or "MNL demand with customer segments"
(Haase) — all three model the same object.

We use **$\ell$ for the latent class/segment** and **$j$ for the product/facility**.

### Translation dictionary

| Symbol | Meaning | MD | Şen | Haase |
|--------|---------|----|-----|-------|
| **Sets** | | | | |
| $L\ (\ell)$ | latent classes / segments | $L\ (l)$ | $M\ (i)$ | segments |
| $N\ (j)$ | products / candidate facilities | $N\ (j)$ | $N\ (j)$ | $J\ (j)$ |
| **Parameters** | | | | |
| $\omega_\ell$ | weight of segment $\ell$ | $\lambda_\ell$ | $\gamma_i$ | **absent** |
| $r_{\ell j}$ | reward / unit revenue of $j$ in class $\ell$ | $w_j$ | $\rho_{ij}$ | $1$ (capture) |
| $v_{\ell j}$ | preference (attractiveness) of $j$ for class $\ell$ | $v_{lj}$ | $\nu_{ij}$ | $e^{v_{ij}}$ |
| $v_{\ell 0}$ | no-purchase preference of class $\ell$ | $v_{l0}$ | $\nu_{i0}$ | $e^{v_{i0}}$ |
| $c$ / capacity | cardinality or resource limit | $c$ | $\kappa_k, \beta_{kj}$ | $r$ (open exactly $r$) |
| **Variables** | | | | |
| $y_j \in \{0,1\}$ | offer / open product $j$ | $y_j$ | $x_j$ | $y_j$ |
| $x_\ell \ge 0$ | reciprocal denominator $1/(v_{\ell 0}+\sum_i v_{\ell i} y_i)$ | $x_l$ | $y_i$ | — (n/a) |
| $z_{\ell j} \ge 0$ | linearized product $x_\ell y_j$ (= choice prob. mass) | $z_{li}$ | $z_{ij}$ | $x_{ij}$ |
| $s_\ell \ge 0$ | no-choice probability mass of class $\ell$ | — | — | $\tilde{x}_i$ |

Read the last three columns as a translation dictionary between the papers. The two empty
cells are the substantive notational differences: Haase has no segment weight
$\omega_\ell$ in its original single-segment form, and Haase does not use the reciprocal
variable $x_\ell$ at all.

### The choice probabilities

For a given offer vector $y$, the probability that a class-$\ell$ customer picks product
$j$ is the MNL expression

$$P_{\ell j}(y) = \frac{v_{\ell j}\, y_j}{v_{\ell 0} + \sum_{i \in N} v_{\ell i}\, y_i},
\qquad P_j(y) = \sum_{\ell \in L} \omega_\ell\, P_{\ell j}(y).$$

The firm maximizes expected reward,

$$\max_{y \in \{0,1\}^N}\ \sum_{\ell \in L} \omega_\ell \sum_{j \in N} r_{\ell j}\,
\frac{v_{\ell j}\, y_j}{v_{\ell 0} + \sum_{i \in N} v_{\ell i}\, y_i}.$$

This is a **fractional 0–1 program**, NP-hard once $|L| \ge 2$. The whole game in all three
papers: **how do you turn that ratio into something a MILP/conic solver can handle?**

## 2. The shared trick: reciprocal variable + McCormick linearization

MD and Şen use the *same* two-step reformulation; Haase uses a different one (§5).

**Step A — reciprocal variable.** Define, for each class,

$$x_\ell = \frac{1}{v_{\ell 0} + \sum_{i \in N} v_{\ell i}\, y_i}
\quad\Longleftrightarrow\quad
v_{\ell 0}\, x_\ell + \sum_{i \in N} v_{\ell i}\, x_\ell y_i = 1.$$

The right-hand identity is just "probabilities sum to one" for class $\ell$:
$v_{\ell 0} x_\ell$ is the no-purchase probability and $v_{\ell i} x_\ell y_i$ is the
probability of choosing $i$. The objective becomes **bilinear** in $x_\ell y_j$:

$$\max\ \sum_\ell \omega_\ell \sum_j r_{\ell j}\, v_{\ell j}\, (x_\ell y_j).$$

**Step B — linearize the product $z_{\ell j} = x_\ell y_j$** (the "IIA / linear
representation trick"). A product of a continuous $x_\ell \in [0, U]$ and a binary $y_j$ is
replaced by a new variable $z_{\ell j}$ plus the **McCormick inequalities** — which here
are exactly big-$M$ constraints with $M = U$:

$$z_{\ell j} \le x_\ell, \qquad z_{\ell j} \le U\, y_j, \qquad
z_{\ell j} \ge x_\ell - U\,(1 - y_j), \qquad z_{\ell j} \ge 0.$$

Reading them: if $y_j = 0$ then $z_{\ell j} = 0$; if $y_j = 1$ then $z_{\ell j} = x_\ell$.
Because $x_\ell \le 1/v_{\ell 0}$ always (drop every product), a valid bound is
$U = 1/v_{\ell 0}$. **This is the "McCormick = big-$M$" point:** McCormick envelopes of a
bilinear term, when one factor is binary, *are* big-$M$ constraints, and their tightness
(how good $U$ is) drives how fast the LP relaxation closes.

This gives the generic MILP backbone shared by MD and Şen:

$$\textbf{(BASE-MILP)} \quad \max\ \sum_{\ell \in L} \omega_\ell \sum_{j \in N}
r_{\ell j}\, v_{\ell j}\, z_{\ell j}$$

$$\text{s.t.}\quad v_{\ell 0}\, x_\ell + \sum_{i \in N} v_{\ell i}\, z_{\ell i} = 1
\quad \forall \ell; \qquad \text{McCormick}\ \forall \ell, j; \qquad
\textstyle\sum_j y_j \le c;$$

$$y_j \in \{0,1\},\ x_\ell \ge 0,\ z_{\ell j} \ge 0.$$

## 3. Formulation MD — Méndez-Díaz et al. (2014)

MD is **(BASE-MILP)** with the McCormick bounds *tightened* by exploiting
$U = 1/v_{\ell 0}$ analytically, plus families of valid inequalities for a branch-and-cut.
The tightened linking constraints (their eqs. (8)–(9)) are:

$$v_{\ell 0}\, x_\ell - v_{\ell 0}\, z_{\ell j} \le 1 - y_j \quad \forall \ell, j
\qquad (\text{= } z_{\ell j} \ge x_\ell - U(1 - y_j)\ \text{scaled}),$$

$$z_{\ell j} \le x_\ell \quad \forall \ell, j,$$

$$(v_{\ell 0} + v_{\ell j})\, z_{\ell j} \le y_j \quad \forall \ell, j
\qquad (\text{tighter than } z_{\ell j} \le U y_j).$$

On top of this, MD add five families of valid inequalities (cutting planes); the cleanest
is

$$\Big(v_{\ell 0} + \sum_{i \in N} v_{\ell i}\Big) z_{\ell j} \ge y_j,$$

which enforces $x_\ell \ge 1/(v_{\ell 0} + \sum_i v_{\ell i})$ whenever $j$ is offered.

**Take-away:** MD = the base MILP, made solvable by **cutting planes inside
branch-and-cut**. Here $\omega_\ell = \lambda_\ell$ (segment arrival rate) and
$r_{\ell j} = w_j$.

## 4. Formulation Şen — Şen, Atamtürk & Kaminsky (2018)

Şen starts from the *same* **(BASE-MILP)** (their (MILP), eqs. (12)–(20); their linking
constraints (15)–(17) are *identical* to MD's). Two contributions:

**(a) A conic (rotated-cone) reformulation, avoiding big-$M$ entirely.** Introduce
$w_\ell = v_{\ell 0} + \sum_i v_{\ell i} y_i$ (the MNL denominator). The reciprocal and
bilinear relations become rotated second-order cone constraints:

$$x_\ell\, w_\ell \ge 1, \qquad z_{\ell j}\, w_\ell \ge y_j^2\ (= y_j), \qquad
v_{\ell 0}\, x_\ell + \sum_j v_{\ell j} z_{\ell j} \ge 1.$$

A hyperbolic inequality $a^2 \le bc$ is conic-quadratic representable as
$\lVert (2a,\, b - c) \rVert_2 \le b + c$, so a modern solver handles these natively.
**No big-$M$ means no weak relaxation from a loose $U$** — exactly the MILP weakness Şen
fixes.

**(b) McCormick estimators from conditional capacity bounds.** With a cardinality limit
$\sum_j y_j \le c$, bound $x_\ell$ *conditionally* on $y_j$ by adding only the $c$ (or
$c-1$) most attractive other products in the denominator. With
$x^u_{\ell|y_j=1} = 1/(v_{\ell 0} + v_{\ell j})$, $x^l_{\ell|y_j=1}$, $x^l_{\ell|y_j=0}$,
$x^u_\ell = 1/v_{\ell 0}$ from the "pick the $c$ largest $v$" knapsack, the strengthened
cuts are

$$z_{\ell j} \le x^u_{\ell|y_j=1}\, y_j, \quad
z_{\ell j} \ge x^l_{\ell|y_j=1}\, y_j, \quad
z_{\ell j} \le x_\ell - x^l_{\ell|y_j=0}(1 - y_j), \quad
z_{\ell j} \ge x_\ell - x^u_\ell (1 - y_j).$$

These replace the generic $U = 1/v_{\ell 0}$ with much tighter, capacity-aware bounds.

**Take-away:** Şen = **(BASE-MILP) recast as a conic program + tighter (conditional)
McCormick big-$M$'s**. The four solvable variants are (MILP), (MILP+MC), (CONIC),
(CONIC+MC).

## 5. Formulation Haase — Haase & Müller (2014) + tight bounds (2021)

Haase is the odd one out: it **does not introduce $x_\ell$ and never forms the bilinear
$x_\ell y_j$**. Instead it exploits the MNL's **constant substitution pattern** — the ratio
of any two choice probabilities, $P_{\ell j}/P_{\ell k} = v_{\ell j}/v_{\ell k}$, does
*not* depend on the rest of the assortment (the IIA property). Working directly with the
probability-mass variable $z_{\ell j}$ (Haase's $x_{ij}$) and a no-choice mass $s_\ell$
(Haase's $\tilde{x}_i$):

$$\textbf{(HAASE)} \quad \max\ \sum_{\ell \in L} \omega_\ell \sum_{j \in N}
r_{\ell j}\, z_{\ell j} \qquad (\text{original: } r_{\ell j} = 1,\ \omega_\ell\ \text{absent})$$

$$\text{s.t.}\quad s_\ell + \sum_{j \in N} z_{\ell j} = 1 \quad \forall \ell
\qquad (\text{probabilities sum to 1}),$$

$$v_{\ell 0}\, z_{\ell j} \le v_{\ell j}\, s_\ell \quad \forall \ell, j
\qquad (\text{constant-ratio / substitution bound}),$$

$$z_{\ell j} \le \bar{p}_{\ell j}\, y_j \quad \forall \ell, j
\qquad (\text{link to the open/offer decision}),$$

$$s_\ell,\ z_{\ell j} \ge 0,\quad y_j \in \{0,1\}.$$

The constant-ratio constraint is the heart of it: it forces
$z_{\ell j}/s_\ell \le v_{\ell j}/v_{\ell 0}$, i.e. the MNL ratio, and at optimality these
hold with equality so the $z_{\ell j}$ reproduce the exact MNL probabilities. The link
constraint switches a product off when $y_j = 0$ (the original loose version is
$z_{\ell j} \le y_j$).

**Tight bounds (Krohn–Müller–Haase 2021, Appendix 1).** The loose coefficient
$\bar{p}_{\ell j}$ is improved exactly as Şen does it: instead of pretending $j$ is the
*only* open product, assume the $r-1$ (resp. $c-1$) *least attractive* other products are
also open, shrinking the bound:

$$z_{\ell j} \le \frac{v_{\ell j}}{v_{\ell 0} + v_{\ell j} +
\sum_{k \in J^{\min}_\ell} v_{\ell k}}\; y_j,$$

where $J^{\min}_\ell$ are the $r-1$ least attractive products for class $\ell$. This is the
direct analogue of Şen's conditional McCormick bound — *same idea, different algebra*.

**Take-away:** Haase = a **probability-space, constant-substitution** reformulation with no
bilinear term and no big-$M$; the 2021 paper adds the tight, capacity-aware coefficient.

## 6. Side-by-side comparison

| | **MD (2014)** | **Şen et al. (2018)** | **Haase (2014/2021)** |
|---|---|---|---|
| Core idea | reciprocal $x_\ell$ + McCormick | reciprocal $x_\ell$ + *conic* + McCormick | constant-ratio in probability space |
| Bilinear term? | yes, $z_{\ell j} = x_\ell y_j$ | yes (or removed via cone) | **no** |
| Big-$M$ present? | yes (tightened, $U = 1/v_{\ell 0}$) | avoidable (conic); else conditional | no (ratio bounds) |
| Segment weight $\omega_\ell$ | $\lambda_\ell$ | $\gamma_i$ | **absent (single-seg.)** |
| Reward $r_{\ell j}$ | $w_j$ | $\rho_{ij}$ | $1$ (market capture) |
| Solved by | branch-and-cut (valid ineqs.) | off-the-shelf conic MIP | off-the-shelf MILP |

## 7. What to carry into Steps 2–5

- **The missing $\omega_\ell$.** To compare fairly, put all three on the *same* segmented
  objective; for Haase this means *adding* a segment weight $\omega_\ell$ and a reward
  $r_{\ell j}$ that its original market-capture model omits.
- **IIA / linear representation (Step 2).** The 3-product check should verify that, at
  optimality, $z_{\ell j}$ from each model equals the closed-form MNL probability. MD/Şen
  get it through $v_{\ell 0} x_\ell + \sum v_{\ell i} z_{\ell i} = 1$; Haase through the
  constant-ratio constraint.
- **McCormick = big-$M$ (Step 3).** Compare the loose bound $U = 1/v_{\ell 0}$ against the
  capacity-aware bounds; this is where LP-relaxation strength (and solve time) comes from.
- **Steps 4–5.** Use Şen's "Numerical Study" design (random $v_{\ell j} \sim U[0,1]$,
  $v_{\ell 0} \in \{5,10\}$, prices $U[1,3]$, cardinality $c \in \{10,20,50,100,200\}$,
  $|N| = 200$, $|L| = 20$) to generate artificial data, then solve all three with GAMSPy
  and tabulate root gap, end gap, time, and nodes.
