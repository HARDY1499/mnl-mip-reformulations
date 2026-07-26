"""Méndez-Díaz, Miranda-Bront, Vulcano & Zabala (2014), Discrete Applied Math 164.

(LC-MNL), their eqs (7)-(9), plus the valid inequalities of their Propositions 1-3.
Same reciprocal-variable backbone as Şen's (MILP) — the difference is entirely in
which bounds are proved and added as cutting planes.

    max  Σ_ℓ λ_ℓ Σ_j w_j v_ℓj z_ℓj                                          (7)
    s.t. v_ℓ0 x_ℓ + Σ_i v_ℓi z_ℓi = 1                              ∀ℓ
         v_ℓ0 x_ℓ − v_ℓ0 z_ℓj ≤ 1 − y_j                            ∀ℓ,j     (8)
         z_ℓj ≤ x_ℓ                                                ∀ℓ,j
         (v_ℓ0 + v_ℓj) z_ℓj ≤ y_j                                  ∀ℓ,j     (9)
         Σ_j y_j ≤ c

Note (8) is Şen's (15), and (9) is Şen's (53) — Şen say so explicitly ("(53) is
also used in Méndez-Díaz et al. (2014)"). So MD already has *one* of the four
conditional McCormick inequalities; what MD lacks is the capacity-awareness of
the other three.

Valid inequalities (Şen report running only the three polynomial families):
    Prop. 1, eq (10):  (v_ℓ0 + Σ_i v_ℓi) z_ℓj ≥ y_j
        Enforces x_ℓ ≥ 1/(v_ℓ0 + Σ_i v_ℓi) when j is offered. This is exactly
        Şen's global lower bound (46) with the capacity constraint IGNORED
        (κ = |N|) — the precise sense in which MD's cut is weaker when c < |N|.
    Prop. 2, eq (11):  (v_ℓ0 + Σ_{j≠k} v_ℓj) z_ℓi − (v_ℓ0 + v_ℓk) z_ℓk ≥ y_i − y_k
        for all i ≠ k, valid when Σ_{j≠k} v_ℓj ≥ v_ℓk. O(|L||N|²) constraints.
    Prop. 3, eq (13):  Σ_{j≠k} v_ℓj(v_ℓ0+v_ℓj) z_ℓj − v_ℓk(v_ℓ0+v_ℓk) z_ℓk
                       ≤ Σ_{j≠k} v_ℓj y_j − v_ℓk y_k
Props 4-5 need an index permutation and are exponential; excluded, as in Şen.

MD solve theirs by branch-and-cut, separating cuts on the fly. We add the
polynomial families statically up front — the standard way to reproduce their
formulation strength without reimplementing their separation routines. So our
node counts for MD are not directly comparable to theirs, but the *root gap* is:
a statically added cut and a cut separated at the root give the same root bound.
"""

from __future__ import annotations

from pyscipopt import Model, quicksum

from .common import Built


def build(inst, *, valid_ineqs=("p1", "p2", "p3"),
          equality_cardinality: bool = False) -> Built:
    v, v0, r, om, c = inst.v, inst.v0, inst.r, inst.omega, inst.c
    L, N = range(inst.n_segments), range(inst.n_products)
    v_tot = v.sum(axis=1)                     # Σ_i v_ℓi

    m = Model("md")
    m.hideOutput()

    y = {j: m.addVar(vtype="B", name=f"y_{j}") for j in N}
    x = {l: m.addVar(lb=0.0, name=f"x_{l}") for l in L}
    z = {(l, j): m.addVar(lb=0.0, name=f"z_{l}_{j}") for l in L for j in N}

    if equality_cardinality:
        m.addCons(quicksum(y[j] for j in N) == c)
    else:
        m.addCons(quicksum(y[j] for j in N) <= c)

    for l in L:
        m.addCons(v0[l] * x[l] + quicksum(v[l, j] * z[l, j] for j in N) == 1)
        for j in N:
            m.addCons(v0[l] * x[l] - v0[l] * z[l, j] <= 1 - y[j])            # (8)
            m.addCons(z[l, j] <= x[l])
            m.addCons((v0[l] + v[l, j]) * z[l, j] <= y[j])                   # (9)

    if "p1" in valid_ineqs:
        for l in L:
            for j in N:
                m.addCons((v0[l] + v_tot[l]) * z[l, j] >= y[j])              # (10)

    if "p2" in valid_ineqs:
        for l in L:
            for k in N:
                rest = v_tot[l] - v[l, k]                 # Σ_{j≠k} v_ℓj
                if rest < v[l, k]:
                    continue                              # Prop. 2 hypothesis fails
                for i in N:
                    if i == k:
                        continue
                    m.addCons((v0[l] + rest) * z[l, i]
                              - (v0[l] + v[l, k]) * z[l, k] >= y[i] - y[k])  # (11)

    if "p3" in valid_ineqs:
        for l in L:
            coef = v[l] * (v0[l] + v[l])                  # v_ℓj (v_ℓ0 + v_ℓj)
            full = quicksum(coef[j] * z[l, j] for j in N)
            rhs_full = quicksum(v[l, j] * y[j] for j in N)
            for k in N:
                # "Σ over j≠k, minus the k term" = full − 2·(k term)
                m.addCons(full - 2.0 * coef[k] * z[l, k]
                          <= rhs_full - 2.0 * v[l, k] * y[k])                # (13)

    m.setObjective(
        quicksum(om[l] * r[l, j] * v[l, j] * z[l, j] for l in L for j in N),
        "maximize",
    )

    def to_true(o: float) -> float:
        return o

    return Built(model=m, y=y, to_true=to_true, name="Mendez-Diaz",
                 meta={"model": "md", "variant": "+".join(valid_ineqs) or "none"})
