"""Step 5 — solve the artificial instances with every formulation and tabulate.

Reports, per (v_0, capacity level, formulation), the four quantities of Şen's
Table 1: root gap, end gap, solution time, search nodes — plus the assortment size
and how often the capacity binds.

Usage
-----
    python -m src.run_experiments --n 20 --L 5 --reps 3 --time-limit 20 \
        --out results/main.csv
    python -m src.run_experiments --summarize results/main.csv

Results are appended, and any (instance, formulation) pair already present is
skipped, so a long grid can be built up over several short runs.
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics as st

from . import data_generation as dg
from .models import FORMULATIONS, FORMULATIONS_EQ, common

FIELDS = ["instance", "n", "L", "v0", "c", "cfrac", "seed", "reward", "formulation",
          "variant", "obj", "root_bound", "root_gap", "end_gap", "time", "nodes",
          "status", "assort", "bind", "n_vars", "n_cons"]


def _done(path):
    """(instance, formulation) pairs already in the CSV, so runs can be resumed."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return set()
    with open(path, newline="") as f:
        rdr = csv.DictReader(f)
        if not rdr.fieldnames or "instance" not in rdr.fieldnames:
            return set()
        return {(row["instance"], row["formulation"]) for row in rdr}


def run_grid(instances, *, time_limit=20.0, out="results/main.csv",
             equality=False, only=None):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    seen = _done(out)
    new = not os.path.exists(out) or os.path.getsize(out) == 0

    forms = FORMULATIONS_EQ if equality else FORMULATIONS
    if only:
        forms = [f for f in forms if f[0] in only]

    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        for inst in instances:
            for label, mod, kw in forms:
                if (inst.label, label) in seen:
                    continue
                built = mod.build(inst, equality_cardinality=equality, **kw)
                row = common.run(built, time_limit=time_limit)
                row.update({
                    "instance": inst.label, "n": inst.n_products,
                    "L": inst.n_segments, "v0": inst.v0[0], "c": inst.c,
                    "cfrac": round(inst.c / inst.n_products, 3),
                    "seed": inst.meta.get("seed"), "reward": inst.meta.get("reward"),
                    "formulation": label,
                    "bind": int(row["assort"] >= inst.c),
                })
                w.writerow(row)
                f.flush()
                print(f"{inst.label:<24s} {label:<18s} "
                      f"rgap={row['root_gap']:8.2f}%  egap={row['end_gap']:6.2f}%  "
                      f"t={row['time']:7.2f}s  nodes={row['nodes']:<8d} {row['status']}",
                      flush=True)


# ---------------------------------------------------------------------------
def summarize(path, group=("v0", "cfrac")):
    """Averages over the replications, in the layout of Şen's Table 1."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("no results yet")
        return

    order = [lbl for lbl, _, _ in FORMULATIONS_EQ]
    present = [l for l in order if any(r["formulation"] == l for r in rows)]

    def num(r, k):
        try:
            return float(r[k])
        except (ValueError, TypeError):
            return float("nan")

    keys = sorted({tuple(r[g] for g in group) for r in rows},
                  key=lambda t: tuple(float(x) for x in t))

    head = f"{'v0':>5s} {'c/|N|':>6s} {'formulation':<18s} " \
           f"{'rgap%':>8s} {'egap%':>7s} {'time s':>8s} {'nodes':>9s} " \
           f"{'|S|':>5s} {'bind':>5s} {'opt':>4s}"
    print(head)
    print("-" * len(head))
    for k in keys:
        for lbl in present:
            sub = [r for r in rows
                   if tuple(r[g] for g in group) == k and r["formulation"] == lbl]
            if not sub:
                continue
            mean = lambda key: st.fmean(num(r, key) for r in sub)   # noqa: E731
            n_opt = sum(r["status"] == "optimal" for r in sub)
            print(f"{k[0]:>5s} {k[1]:>6s} {lbl:<18s} "
                  f"{mean('root_gap'):8.2f} {mean('end_gap'):7.2f} "
                  f"{mean('time'):8.2f} {mean('nodes'):9.0f} "
                  f"{mean('assort'):5.1f} {mean('bind'):5.2f} "
                  f"{n_opt:>2d}/{len(sub):<2d}")
        print()


def to_latex(path, out_tex, group=("v0", "cfrac")):
    """Emit the comparison table as a LaTeX tabular for the Step 5 write-up."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    order = [lbl for lbl, _, _ in FORMULATIONS_EQ]
    present = [l for l in order if any(r["formulation"] == l for r in rows)]
    keys = sorted({tuple(r[g] for g in group) for r in rows},
                  key=lambda t: tuple(float(x) for x in t))

    def mean(sub, key):
        vals = []
        for r in sub:
            try:
                vals.append(float(r[key]))
            except (ValueError, TypeError):
                pass
        return st.fmean(vals) if vals else float("nan")

    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"$v_0$ & $c/|N|$ & formulation & rgap\,\% & egap\,\% & "
             r"time\,(s) & nodes & solved \\", r"\midrule"]
    for k in keys:
        first = True
        for lbl in present:
            sub = [r for r in rows
                   if tuple(r[g] for g in group) == k and r["formulation"] == lbl]
            if not sub:
                continue
            n_opt = sum(r["status"] == "optimal" for r in sub)
            head = (f"{float(k[0]):g} & {float(k[1]):g}" if first else " & ")
            first = False
            lines.append(
                f"{head} & {lbl.replace('_', ' ')} & {mean(sub,'root_gap'):.2f} & "
                f"{mean(sub,'end_gap'):.2f} & {mean(sub,'time'):.2f} & "
                f"{mean(sub,'nodes'):.0f} & {n_opt}/{len(sub)} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    os.makedirs(os.path.dirname(out_tex) or ".", exist_ok=True)
    with open(out_tex, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {out_tex}")


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, nargs="+", default=[20])
    p.add_argument("--L", type=int, nargs="+", default=[5])
    p.add_argument("--v0", type=float, nargs="+", default=list(dg.V0_CHOICES))
    p.add_argument("--cfrac", type=float, nargs="+", default=[0.2, 0.5, 1.0])
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--time-limit", type=float, default=20.0)
    p.add_argument("--out", default="results/main.csv")
    p.add_argument("--equality", action="store_true")
    p.add_argument("--unit-reward", action="store_true")
    p.add_argument("--only", nargs="+")
    p.add_argument("--summarize")
    p.add_argument("--latex", nargs=2, metavar=("CSV", "TEX"))
    a = p.parse_args()

    if a.summarize:
        summarize(a.summarize)
        return
    if a.latex:
        to_latex(a.latex[0], a.latex[1])
        return

    insts = dg.grid(n_products=tuple(a.n), n_segments=tuple(a.L), v0s=tuple(a.v0),
                    cardinality_frac=tuple(a.cfrac), reps=a.reps,
                    unit_reward=a.unit_reward)
    run_grid(insts, time_limit=a.time_limit, out=a.out,
             equality=a.equality, only=a.only)


if __name__ == "__main__":
    main()
