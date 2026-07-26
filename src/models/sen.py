"""Şen, Atamtürk & Kaminsky (2018), Operations Research — the INFORMS template.

Four formulations, all on the reciprocal variable x_ℓ = 1/(v_ℓ0 + Σ_i v_ℓi y_i):

  (MILP)      their eqs (12)-(20): the textbook big-M linearization with U = 1/v_ℓ0
  (MILP+MC)   (12)-(14) with (15)-(17) REPLACED by the conditional McCormick
              estimators (53)-(56) built on their Propositions 2 and 4
  (CONIC)     their eqs (33)-(41): the same problem restated with rotated-cone
              (hyperbolic) constraints, so no big-M appears at all
  (CONIC+MC)  (CONIC) plus (53)-(56)

WHY (CONIC) MUST BE A MINIMIZATION — the detail that is easy to get wrong.
The cone constraints x_ℓ w_ℓ ≥ 1 and z_ℓj w_ℓ ≥ y_j bound x_ℓ and z_ℓj only from
*below*. In the natural max form the solver wants z_ℓj large, so lower bounds do
not constrain it at all. Şen therefore restate the objective as a minimization
(their eqs (21)/(33)) using r̄_ℓ = max_j r_ℓj:

    max Σ_ℓ ω_ℓ Σ_j r_ℓj v_ℓj z_ℓj
      = Σ_ℓ ω_ℓ r̄_ℓ  −  min [ Σ_ℓ ω_ℓ v_ℓ0 r̄_ℓ x_ℓ
                             + Σ_ℓ Σ_j ω_ℓ v_ℓj (r̄_ℓ − r_ℓj) z_ℓj ]

Every coefficient in the bracket is non-negative, so minimizing it needs only
lower bounds on x and z — exactly what the cones supply. ``to_true`` undoes the
transformation so all formulations report the same unified objective.
"""

from __future__ import annotations

from pyscipopt import Model, quicksum

from .. import bounds as B
from .common import Built

VARIANTS = ("MILP", "MILP+MC", "CONIC", "CONIC+MC")


def build(inst, *, variant: str = "CONIC+MC", equality_cardinality: bool = False) -> Built:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    conic = variant.startswith("CONIC")
    mc = variant.endswith("MC")

    v, v0, r, om, c = inst.v, inst.v0, inst.r, inst.omega, inst.c
    L, N = range(inst.n_segments), range(inst.n_products)

    m = Model(f"sen_{variant}")
    m.hideOutput()

    y = {j: m.addVar(vtype="B", name=f"y_{j}") for j in N}
    x = {l: m.addVar(lb=0.0, name=f"x_{l}") for l in L}
    z = {(l, j): m.addVar(lb=0.0, name=f"z_{l}_{j}") for l in L for j in N}

    # (13) capacity. Şen use "≤ κ". Equality is offered because Krohn's tight
    # Haase bound is only valid then, and a like-for-like run needs the same
    # feasible set across all formulations.
    if equality_cardinality:
        m.addCons(quicksum(y[j] for j in N) == c)
    else:
        m.addCons(quicksum(y[j] for j in N) <= c)

    # (14) normalization = "class-ℓ probabilities sum to one". In (CONIC) Şen state
    # it as the ≥ inequality (38); the equality is valid and tighter, and implies it.
    for l in L:
        m.addCons(v0[l] * x[l] + quicksum(v[l, j] * z[l, j] for j in N) == 1)

    if conic:
        w = {l: m.addVar(lb=float(v0[l]), name=f"w_{l}") for l in L}
        for l in L:
            m.addCons(w[l] == v0[l] + quicksum(v[l, j] * y[j] for j in N))   # (35)
            m.addCons(x[l] * w[l] >= 1)                                     # (37)
            for j in N:
                m.addCons(z[l, j] * w[l] >= y[j])                           # (36), y_j²=y_j
    else:
        for l in L:
            for j in N:
                m.addCons(z[l, j] <= x[l])                                  # (16)
                if not mc:
                    m.addCons(v0[l] * (x[l] - z[l, j]) <= 1 - y[j])          # (15)
                    m.addCons(v0[l] * z[l, j] <= y[j])                       # (17)

    if mc:
        # (53)-(56) on the conditional bounds of Propositions 2 and 4.
        xu = B.x_upper_global(v0)                 # (47)  1/v_ℓ0
        xu_on = B.x_upper_cond_on(v, v0)          # (49)  1/(v_ℓ0 + v_ℓj)
        xl_on = B.x_lower_cond_on(v, v0, c)       # (52)
        xl_off = B.x_lower_cond_off(v, v0, c)     # (51)
        for l in L:
            for j in N:
                m.addCons(z[l, j] <= xu_on[l, j] * y[j])                     # (53)
                m.addCons(z[l, j] >= xl_on[l, j] * y[j])                     # (54)
                m.addCons(z[l, j] <= x[l] - xl_off[l, j] * (1 - y[j]))        # (55)
                m.addCons(z[l, j] >= x[l] - xu[l] * (1 - y[j]))               # (56)

    if conic:
        rbar = r.max(axis=1)
        const = float((om * rbar).sum())
        m.setObjective(
            quicksum(om[l] * v0[l] * rbar[l] * x[l] for l in L)
            + quicksum(om[l] * v[l, j] * (rbar[l] - r[l, j]) * z[l, j]
                       for l in L for j in N),
            "minimize",
        )

        def to_true(o: float) -> float:
            return const - o
    else:
        m.setObjective(
            quicksum(om[l] * r[l, j] * v[l, j] * z[l, j] for l in L for j in N),
            "maximize",
        )

        def to_true(o: float) -> float:
            return o

    return Built(model=m, y=y, to_true=to_true, name=f"Sen ({variant})",
                 meta={"model": "sen", "variant": variant})
