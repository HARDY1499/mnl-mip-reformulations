"""Shared solve harness: build once, measure root gap / end gap / time / nodes.

Solver = SCIP via PySCIPOpt. Chosen because it is licence-free at any model size
and handles *both* the MILP formulations and the rotated-cone (hyperbolic)
constraints of Sen's (CONIC), so all five formulations are compared on the same
solver -- which is the only way the comparison is fair. Sen et al. used Gurobi
6.5.1; absolute times are therefore not comparable to their Table 1, but the
**root gaps are a property of the formulation, not of the solver**, so the root-gap
ordering is the part of their result we can genuinely reproduce.

Every formulation is expressed so that ``true_obj`` is the *same* unified
objective
        max  sum_l omega_l sum_j r_lj v_lj z_lj      (MD / Sen)
        max  sum_l omega_l sum_j r_lj z_lj           (Haase, probability space)
which lets us assert that all five agree on the optimal value (see verify.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from pyscipopt import Model


@dataclass
class Built:
    """A formulation instantiated for one instance, ready to solve."""

    model: Model
    y: dict                                  # j -> binary offer variable
    to_true: Callable[[float], float]        # SCIP obj value -> unified max objective
    name: str
    meta: dict = field(default_factory=dict)


def _quiet(m: Model) -> None:
    m.hideOutput()
    m.setParam("display/verblevel", 0)


def solve_root(built: Built) -> float:
    """Objective of the *continuous relaxation* before presolve and root cuts.

    Sen define the root gap against exactly this quantity, so we reproduce it
    literally: relax the integrality of y, switch presolve / cuts / heuristics
    off, and read the LP (or convex-conic) optimum. Because every formulation is
    a relaxation of the same integer problem, this value is an upper bound on the
    true optimum and the gap to it measures formulation strength.
    """
    m = Model(sourceModel=built.model, origcopy=True)
    _quiet(m)
    for v in m.getVars():
        if v.vtype() in ("BINARY", "INTEGER"):
            m.chgVarType(v, "CONTINUOUS")
    m.setPresolve(0)
    m.setSeparating(0)      # no cutting planes
    m.setHeuristics(0)
    m.setParam("limits/nodes", 1)
    m.optimize()
    if m.getStatus() in ("infeasible", "unbounded"):
        return float("nan")
    return built.to_true(m.getObjVal())


def solve_mip(built: Built, time_limit: float = 30.0) -> dict:
    """Solve to optimality (or the time limit) and return the comparison metrics."""
    m = built.model
    _quiet(m)
    m.setParam("limits/time", time_limit)
    m.optimize()

    status = m.getStatus()
    n_sols = len(m.getSols())
    primal = built.to_true(m.getObjVal()) if n_sols else float("nan")
    dual = built.to_true(m.getDualbound())

    # end gap in Sen's definition: 100 * |z_opt - z_bb| / |z_opt|, where z_bb is
    # the best bound still open when the solver stops. Zero iff proven optimal.
    if n_sols and abs(primal) > 1e-12:
        egap = 100.0 * abs(dual - primal) / abs(primal)
    else:
        egap = float("nan")

    assort = [j for j, var in built.y.items() if m.getVal(var) > 0.5] if n_sols else []

    return {
        "formulation": built.name,
        "status": status,
        "obj": primal,
        "bound": dual,
        "end_gap": 0.0 if status == "optimal" else egap,
        "time": m.getSolvingTime(),
        "nodes": m.getNNodes(),
        "assort": len(assort),
        "offered": assort,
        "n_vars": m.getNVars(),
        "n_cons": m.getNConss(),
    }


def run(built: Built, time_limit: float = 30.0, with_root: bool = True) -> dict:
    """Root relaxation + MIP solve, returning one flat row of results."""
    root = solve_root(built) if with_root else float("nan")
    row = solve_mip(built, time_limit=time_limit)
    row["root_bound"] = root
    if row["obj"] == row["obj"] and abs(row["obj"]) > 1e-12 and root == root:
        # root gap = 100 * (z_root - z_opt) / |z_opt|; non-negative for a max problem.
        # Clamped at 0: a relaxation cannot truly be worse than the optimum, so a
        # small negative value is solver tolerance, not information.
        row["root_gap"] = max(0.0, 100.0 * (root - row["obj"]) / abs(row["obj"]))
    else:
        row["root_gap"] = float("nan")
    row.update(built.meta)
    return row
