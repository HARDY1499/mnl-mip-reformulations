"""MD reformulation — Méndez-Díaz, Miranda-Bront, Vulcano & Zabala (2014).

(BASE-MILP) with analytically tightened McCormick bounds (U = 1/v_ℓ0) plus valid
inequalities, solved by branch-and-cut. See docs/unified_notation.md §2–3.

Objective
    max  Σ_ℓ ω_ℓ Σ_j r_ℓj v_ℓj z_ℓj

Constraints (unified notation)
    v_ℓ0 x_ℓ + Σ_i v_ℓi z_ℓi = 1                         ∀ℓ      (normalization)
    v_ℓ0 x_ℓ - v_ℓ0 z_ℓj ≤ 1 - y_j                       ∀ℓ,j    (eq. 8, scaled)
    z_ℓj ≤ x_ℓ                                           ∀ℓ,j
    (v_ℓ0 + v_ℓj) z_ℓj ≤ y_j                             ∀ℓ,j    (eq. 9, tightened M)
    (v_ℓ0 + Σ_i v_ℓi) z_ℓj ≥ y_j                         ∀ℓ,j    (valid inequality)
    Σ_j y_j ≤ c                                                  (cardinality)
    y_j ∈ {0,1},  x_ℓ ≥ 0,  z_ℓj ≥ 0

TODO (Step 5): build with gamspy, expose solve() returning
{objective, root_gap, end_gap, time, nodes}.
"""

from __future__ import annotations


def build_model(instance, *, with_valid_inequalities: bool = True):
    """Build the MD branch-and-cut MILP for a given instance. TODO: implement."""
    raise NotImplementedError("MD model — to be implemented in Step 5.")


def solve(instance, **opts) -> dict:
    """Solve and return comparison metrics. TODO: implement."""
    raise NotImplementedError("MD solve — to be implemented in Step 5.")
