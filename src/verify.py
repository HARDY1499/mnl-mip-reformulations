"""Verification: every formulation must agree with brute-force enumeration.

Three checks, in increasing strength:

A. STEP 2 CHECK (probabilities). Fix an offer vector y, solve each formulation
   with y pinned, and compare the recovered choice probabilities against the
   closed-form MNL. This is the "does the linear representation actually
   reproduce the MNL" test the assignment asks for in Step 2.

B. OPTIMAL-VALUE CHECK. On instances small enough to enumerate all assortments,
   every formulation's optimum must equal max over subsets of the true MNL value.

C. HAASE FREE-DISPOSAL CHECK. Under an *equality* cardinality constraint the
   true problem is max over subsets of size exactly c, and Haase's "≤ 1" mass
   constraint lets it drop mass for free. We test whether Haase then reports the
   ≤ c optimum instead of the = c optimum — i.e. whether it is a strict relaxation.

Run:  python -m src.verify
"""

from __future__ import annotations

import itertools

import numpy as np
from pyscipopt import Model

from . import data_generation as dg
from .models import FORMULATIONS, FORMULATIONS_EQ, common, haase, md, sen


# ---------------------------------------------------------------------------
def brute_force(inst, *, equality: bool = False):
    """(best_value, best_set) over all assortments with |S| ≤ c (or = c)."""
    N = range(inst.n_products)
    sizes = [inst.c] if equality else range(0, inst.c + 1)
    best, arg = -np.inf, None
    for k in sizes:
        for S in itertools.combinations(N, k):
            val = inst.true_value(S)
            if val > best:
                best, arg = val, S
    return best, arg


# ---------------------------------------------------------------------------
def check_probabilities(inst, offered, tol=1e-6):
    """A. With y fixed, does each formulation reproduce the MNL probabilities?"""
    P0, P = inst.probs(offered)
    rows = []

    for label, mod, kw in FORMULATIONS:
        built = _build(mod, inst, kw)
        m = built.model
        for j, yv in built.y.items():
            m.chgVarLb(yv, 1.0 if j in offered else 0.0)
            m.chgVarUb(yv, 1.0 if j in offered else 0.0)
        m.hideOutput()
        m.optimize()
        if not m.getSols():
            rows.append((label, float("nan"), "INFEASIBLE"))
            continue

        # recover probabilities in each model's own variable space
        got = np.zeros_like(inst.v)
        for var in m.getVars():
            name = var.name
            if not name.startswith("z_"):
                continue
            _, l, j = name.split("_")
            l, j = int(l), int(j)
            val = m.getVal(var)
            # MD/Sen: prob = v_lj * z_lj ; Haase: prob = z_lj
            got[l, j] = val if kw.get("link") or mod is haase else inst.v[l, j] * val

        err = float(np.abs(got - P).max())
        rows.append((label, err, "OK" if err < tol else "MISMATCH"))
    return rows


def _build(mod, inst, kw):
    return mod.build(inst, **kw)


# ---------------------------------------------------------------------------
def check_optimal_values(inst, time_limit=20.0, tol=1e-5, equality=False):
    """B/C. Compare every formulation's optimum against brute force."""
    bf_le, set_le = brute_force(inst, equality=False)
    bf_eq, set_eq = brute_force(inst, equality=True) if equality else (None, None)
    truth = bf_eq if equality else bf_le

    forms = FORMULATIONS_EQ if equality else FORMULATIONS
    rows = []
    for label, mod, kw in forms:
        built = mod.build(inst, equality_cardinality=equality, **kw)
        res = common.solve_mip(built, time_limit=time_limit)
        obj = res["obj"]
        # a formulation is *correct* if it matches the truth for its own constraint
        verdict = "OK" if abs(obj - truth) < tol * max(1.0, abs(truth)) else "DIFF"
        note = ""
        if verdict == "DIFF" and equality and abs(obj - bf_le) < tol * max(1.0, abs(bf_le)):
            verdict, note = "RELAXED", "matches the ≤c optimum, not the =c optimum"
        rows.append({"formulation": label, "obj": obj, "truth": truth,
                     "verdict": verdict, "note": note,
                     "assort": res["assort"], "offered": res["offered"]})
    return rows, {"bf_le": bf_le, "set_le": set_le, "bf_eq": bf_eq, "set_eq": set_eq}


# ---------------------------------------------------------------------------
def check_lp_equivalence(instances, tol=1e-9):
    """E. Haase's probability space IS Şen's reciprocal space, rescaled.

    Substituting  z^H_ℓj = v_ℓj · z^Şen_ℓj  and  s_ℓ = v_ℓ0 · x_ℓ  maps the
    formulations onto each other constraint by constraint:

        Şen (17)  v_ℓ0 z_ℓj ≤ y_j            <->  z^H_ℓj ≤ (v_ℓj/v_ℓ0) y_j   Haase (12)
        MD  (9)   (v_ℓ0+v_ℓj) z_ℓj ≤ y_j     <->  z^H_ℓj ≤ v_ℓj/(v_ℓ0+v_ℓj) y_j  Krohn (25)
        Şen (16)  z_ℓj ≤ x_ℓ                 <->  z^H_ℓj ≤ (v_ℓj/v_ℓ0) s_ℓ    Haase (13)
        Şen (14)  v_ℓ0 x_ℓ + Σ v_ℓi z_ℓi = 1 <->  s_ℓ + Σ_j z^H_ℓj = 1        Haase (11)

    So the two big-M "levels" must give *identical LP relaxation bounds*:
        Şen (MILP)          == Haase with the original u_ℓj = v_ℓj/v_ℓ0 link
        MD without its cuts == Haase with Krohn's (25) link
    The only structural differences left are that Haase's (11) is an inequality
    (free disposal) and that Haase has no analogue of Şen's (15).

    This is the sharpest single statement the comparison produces: of the "three
    reformulations", two are the same formulation in different coordinates, and
    only Şen's conic model is genuinely new.
    """
    rows = []
    for inst in instances:
        a = common.solve_root(sen.build(inst, variant="MILP"))
        b = common.solve_root(haase.build(inst, link="original"))
        c_ = common.solve_root(md.build(inst, valid_ineqs=()))
        d = common.solve_root(haase.build(inst, link="asif_alone"))
        rows.append({"instance": inst.label,
                     "sen_MILP": a, "haase_orig": b, "diff_loose": abs(a - b),
                     "md_eq9": c_, "haase_krohn25": d, "diff_tight": abs(c_ - d),
                     "ok": abs(a - b) < tol and abs(c_ - d) < tol})
    return rows


def adversarial_instance(n_good=3, n_cannibal=3, c=4):
    """An instance where the "= c" optimum is strictly worse than the "<= c" optimum.

    ``n_good`` cheap-but-profitable products plus ``n_cannibal`` products that are
    hugely attractive and almost worthless. With c > n_good an equality cardinality
    constraint forces a cannibaliser into the assortment, which collapses the
    objective. Random Şen-design instances never show this (v_ℓ0 ∈ {5,10} dwarfs
    v_ℓj ~ U[0,1], so every extra product helps and capacity always binds), which is
    exactly why the effect has to be constructed to be seen.
    """
    v = np.array([[0.5] * n_good + [50.0] * n_cannibal])
    r = np.array([[3.0] * n_good + [0.01] * n_cannibal])
    return dg.Instance(v=v, v0=np.array([1.0]), r=r, omega=np.array([1.0]), c=c,
                       meta={"seed": "adversarial", "reward": "per_product"})


def haase_reward_counterexample():
    """The hand counterexample from src/models/haase.py, checked numerically.

    v_ℓ0 = 1, two products: (v=1, r=10) and (v=100, r=0), c = 2, y fixed to
    offering BOTH. True MNL value = 10/102; Haase's LP can report 5.
    """
    inst = dg.Instance(
        v=np.array([[1.0, 100.0]]), v0=np.array([1.0]),
        r=np.array([[10.0, 0.0]]), omega=np.array([1.0]), c=2,
        meta={"seed": "counterexample"},
    )
    true_both = inst.true_value([0, 1])
    out = {"true_value_of_offering_both": true_both,
           "true_value_of_offering_product_0_only": inst.true_value([0])}
    for label, mod, kw in [("Haase (orig)", haase, {"link": "original"}),
                           ("Sen (MILP)", sen, {"variant": "MILP"}),
                           ("Mendez-Diaz", md, {})]:
        built = mod.build(inst, **kw)
        m = built.model
        for j, yv in built.y.items():        # pin BOTH products open
            m.chgVarLb(yv, 1.0)
            m.chgVarUb(yv, 1.0)
        m.hideOutput()
        m.optimize()
        out[label] = built.to_true(m.getObjVal()) if m.getSols() else float("nan")
    return out


# ---------------------------------------------------------------------------
def main():
    np.set_printoptions(precision=6, suppress=True)

    print("=" * 78)
    print("A. STEP 2 — 3 products, 2 segments, y fixed: MNL probabilities?")
    print("=" * 78)
    inst3 = dg.generate(n_products=3, n_segments=2, v0=5.0, c=3, seed=7)
    for offered in [(0, 1, 2), (0, 2)]:
        print(f"\n  offered = {offered}")
        P0, P = inst3.probs(offered)
        print(f"  closed-form MNL P_lj =\n{P}")
        for label, err, verdict in check_probabilities(inst3, offered):
            print(f"    {label:<20s} max|z - P| = {err:9.2e}   {verdict}")

    print()
    print("=" * 78)
    print("B. OPTIMAL VALUES vs BRUTE FORCE  (sum_j y_j <= c)")
    print("=" * 78)
    for inst in [dg.generate(n_products=8, n_segments=3, v0=5.0, c=3, seed=1),
                 dg.generate(n_products=10, n_segments=4, v0=10.0, c=4, seed=2),
                 dg.generate(n_products=8, n_segments=3, v0=5.0, c=3, seed=3,
                             unit_reward=True)]:
        rows, info = check_optimal_values(inst)
        print(f"\n  {inst.label}  reward={inst.meta['reward']}")
        print(f"  brute force: value = {info['bf_le']:.8f}  set = {info['set_le']}")
        for r in rows:
            print(f"    {r['formulation']:<20s} obj = {r['obj']:.8f}  "
                  f"{r['verdict']:<8s} |S|={r['assort']} {r['note']}")

    print()
    print("=" * 78)
    print("C. EQUALITY CARDINALITY  (sum_j y_j == c) — Krohn tight bounds legal here")
    print("=" * 78)
    for inst, tag in [(dg.generate(n_products=8, n_segments=3, v0=5.0, c=4, seed=11),
                       "random Şen-design instance (capacity binds, = c and <= c agree)"),
                      (adversarial_instance(3, 3, 4),
                       "adversarial: 3 profitable + 3 cannibalising products, c=4 < |N|=6")]:
        rows, info = check_optimal_values(inst, equality=True)
        print(f"\n  {tag}")
        print(f"  brute force  = c : value = {info['bf_eq']:.8f}  set = {info['set_eq']}")
        print(f"  brute force <= c : value = {info['bf_le']:.8f}  set = {info['set_le']}")
        for r in rows:
            print(f"    {r['formulation']:<20s} obj = {r['obj']:.8f}  "
                  f"{r['verdict']:<9s} |S|={r['assort']} {r['note']}")
    print("\n  READ THIS: with an equality cardinality constraint and heterogeneous")
    print("  rewards, Haase's loose link bounds are a STRICT RELAXATION (they report")
    print("  the <= c optimum, here 18.9x too high), because constraint (11) is an")
    print("  inequality and lets probability mass be discarded for free. Krohn et al.'s")
    print("  tight bound (34) removes the loophole and restores exactness. So (34) is")
    print("  not merely a speed-up -- under = c it is required for correctness.")

    print()
    print("=" * 78)
    print("D. HAASE + HETEROGENEOUS REWARDS — the hand counterexample")
    print("=" * 78)
    print("  Both products pinned open. True MNL value of that assortment is 0.098;")
    print("  Haase reports 5.0, the value of silently dropping product 1.")
    for k, val in haase_reward_counterexample().items():
        print(f"    {k:<40s} {val:.8f}")

    print()
    print("=" * 78)
    print("E. LP-RELAXATION EQUIVALENCE — Haase's space == Şen's space, rescaled")
    print("=" * 78)
    insts = [dg.generate(n_products=15, n_segments=4, v0=5.0, c=c, seed=s)
             for s in (1, 2, 3) for c in (4, 7, 15)]
    rows = check_lp_equivalence(insts)
    print(f"  {'instance':<20s} {'Sen(MILP)':>13s} {'Haase(orig)':>13s} "
          f"{'MD eq(9)':>13s} {'Krohn(25)':>13s}  ok")
    for r in rows:
        print(f"  {r['instance']:<20s} {r['sen_MILP']:13.9f} {r['haase_orig']:13.9f} "
              f"{r['md_eq9']:13.9f} {r['haase_krohn25']:13.9f}  "
              f"{'YES' if r['ok'] else 'NO'}")
    print(f"\n  all {len(rows)} instances agree to 1e-9: "
          f"{all(r['ok'] for r in rows)}")
    print("  => of the three 'reformulations', only Şen's conic model is genuinely")
    print("     new; MD and Haase are the same big-M family in different coordinates.")


if __name__ == "__main__":
    main()
