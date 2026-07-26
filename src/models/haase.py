"""Haase & Müller (2014), EJOR 232:689-691, §2.2 — the Haase (2009) reformulation.
Tight bounds from Krohn, Müller & Haase (2021), OR Spectrum 43:59-87, Appendix 1.

The odd one out: no reciprocal variable, no bilinear term, no big-M. It works
directly in probability space and exploits the MNL's *constant substitution*
pattern, i.e. IIA: for any two alternatives the probability ratio is the
preference ratio and does not depend on the rest of the assortment. In particular
z_ℓj / s_ℓ = v_ℓj / v_ℓ0 for every offered j, which is linear in (z, s).

Original (their eqs (4),(5),(9),(10)-(14)), in unified notation:

    max  Σ_ℓ Σ_j z_ℓj                                                       (10)
    s.t. Σ_j y_j = r                                                         (4)
         s_ℓ + Σ_j z_ℓj ≤ 1                              ∀ℓ                 (11)
         z_ℓj ≤ u_ℓj y_j                                 ∀ℓ,j               (12)
         z_ℓj ≤ u_ℓj s_ℓ                                 ∀ℓ,j               (13)
         s_ℓ ≥ 0, z_ℓj ≥ 0, y_j ∈ {0,1}
    with u_ℓj = v_ℓj / v_ℓ0  (attractiveness of j relative to the outside options).

(13) is the constant-substitution constraint and (12) the offer link. Note (11) is
an INEQUALITY in the original — see the free-disposal remark below.

TWO THINGS THAT MUST BE ADDED FOR A FAIR COMPARISON (the "ω missing" point):
  * ω_ℓ. Haase's model is single-class (it sums over demand nodes i, not over
    latent classes with weights), so there is no segment weight. We add ω_ℓ.
  * r_ℓj. The original objective is *market capture*: every captured customer is
    worth 1. Şen and MD maximize revenue with product-specific rewards. We add
    r_ℓj — and this is not cosmetic, see below.

WHY ADDING r_ℓj IS NOT INNOCENT — FREE DISPOSAL IN PROBABILITY SPACE.
With (11) as "≤ 1" and (13) as "≤", the model may leave probability mass unused:
for a *fixed* y it is free to report a z that is smaller than the true MNL
probability. With the original all-ones rewards that never pays — the objective is
Σ_j z_ℓj, so the solver pushes s_ℓ down to its minimum v_ℓ0/(v_ℓ0 + Σ_{j∈S} v_ℓj),
at which point the caps (13) sum to exactly 1 − s_ℓ and each must bind, so the
z_ℓj equal the MNL probabilities exactly. With heterogeneous r_ℓj it *can* pay:
the solver may hold s_ℓ above its minimum and concentrate the slack on the
highest-reward product. Concretely, with v_ℓ0=1 and two products
(v=1, r=10) and (v=100, r=0), the MNL value of offering both is 10/102 ≈ 0.098,
but the Haase LP can report 10·1/(1+1) = 5 — the value of dropping the second
product. So the z_ℓj are no longer guaranteed to be MNL probabilities.

This does *not* break the optimization: dropping a product in z-space is the same
as not offering it, and under a "Σ_j y_j ≤ c" cardinality constraint that smaller
assortment is itself feasible, so the optimal objective is unchanged. Under
Haase's original *equality* constraint Σ_j y_j = r it is a genuine relaxation of
the equality-constrained problem. ``verify.py`` tests both claims by brute force.

LINK-COEFFICIENT LADDER (all three implemented, see src/bounds.py):
    "original"     z_ℓj ≤ (v_ℓj/v_ℓ0) y_j                       Haase (12); can exceed 1
    "asif_alone"   z_ℓj ≤ v_ℓj/(v_ℓ0+v_ℓj) y_j                  Krohn (25)
    "tight"        z_ℓj ≤ v_ℓj/(v_ℓ0+v_ℓj+Σ_{k∈Jmin} v_ℓk) y_j  Krohn (34)
The last one assumes exactly c products are open, so it is valid only with an
equality cardinality constraint — Krohn et al. say so explicitly after their
eq. (37). ``build`` enforces that pairing rather than trusting the caller.
"""

from __future__ import annotations

from pyscipopt import Model, quicksum

from .. import bounds as B
from .common import Built

LINKS = ("original", "asif_alone", "tight")


def build(inst, *, link: str = "asif_alone", nochoice_bounds: bool = False,
          equality_cardinality: bool = False) -> Built:
    if link not in LINKS:
        raise ValueError(f"link must be one of {LINKS}")
    if link == "tight" and not equality_cardinality:
        raise ValueError(
            "Krohn et al. eq. (34) is only valid with an equality cardinality "
            "constraint; pass equality_cardinality=True (see their remark after "
            "eq. (37))."
        )
    if nochoice_bounds and not equality_cardinality:
        raise ValueError("Krohn eq. (35) carries the same equality-cardinality caveat.")

    v, v0, r, om, c = inst.v, inst.v0, inst.r, inst.omega, inst.c
    L, N = range(inst.n_segments), range(inst.n_products)

    pbar = {"original": B.haase_link_original(v, v0),
            "asif_alone": B.haase_link_asif_alone(v, v0),
            "tight": B.haase_link_tight(v, v0, c) if link == "tight" else None}[link]
    ratio = B.haase_link_original(v, v0)          # u_ℓj = v_ℓj/v_ℓ0, used in (13)

    m = Model(f"haase_{link}")
    m.hideOutput()

    y = {j: m.addVar(vtype="B", name=f"y_{j}") for j in N}
    z = {(l, j): m.addVar(lb=0.0, name=f"z_{l}_{j}") for l in L for j in N}
    s = {l: m.addVar(lb=0.0, ub=1.0, name=f"s_{l}") for l in L}

    if equality_cardinality:
        m.addCons(quicksum(y[j] for j in N) == c)                            # (4)
    else:
        m.addCons(quicksum(y[j] for j in N) <= c)

    for l in L:
        m.addCons(s[l] + quicksum(z[l, j] for j in N) <= 1)                  # (11)
        for j in N:
            m.addCons(z[l, j] <= pbar[l, j] * y[j])                          # (12)
            m.addCons(z[l, j] <= ratio[l, j] * s[l])                         # (13)

    if nochoice_bounds:
        s_lb, s_ub = B.haase_nochoice_bounds(v, v0, c)                       # (35)-(36)
        for l in L:
            m.addCons(s[l] <= s_ub[l])
            m.addCons(s[l] >= s_lb[l])

    m.setObjective(
        quicksum(om[l] * r[l, j] * z[l, j] for l in L for j in N),
        "maximize",
    )

    def to_true(o: float) -> float:
        return o

    variant = link + ("+sbnd" if nochoice_bounds else "")
    return Built(model=m, y=y, to_true=to_true, name=f"Haase ({variant})",
                 meta={"model": "haase", "variant": variant})
