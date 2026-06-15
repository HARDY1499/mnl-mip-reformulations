"""Şen reformulation — Şen, Atamtürk & Kaminsky (2018). The INFORMS template.

Same MILP backbone as MD, plus (a) a conic (rotated second-order cone) reformulation
that avoids big-M, and (b) conditional, capacity-aware McCormick bounds. Four solvable
variants: (MILP), (MILP+MC), (CONIC), (CONIC+MC). See docs/unified_notation.md §4.

Conic relations (with w_ℓ = v_ℓ0 + Σ_i v_ℓi y_i, the MNL denominator)
    x_ℓ w_ℓ ≥ 1,   z_ℓj w_ℓ ≥ y_j,   v_ℓ0 x_ℓ + Σ_j v_ℓj z_ℓj ≥ 1
    (hyperbolic a² ≤ bc  ↔  ||(2a, b-c)||₂ ≤ b+c)

Conditional McCormick (cardinality Σ_j y_j ≤ c)
    z_ℓj ≤ x^u_{ℓ|y_j=1} y_j,            z_ℓj ≥ x^l_{ℓ|y_j=1} y_j
    z_ℓj ≤ x_ℓ - x^l_{ℓ|y_j=0}(1-y_j),  z_ℓj ≥ x_ℓ - x^u_ℓ (1-y_j)

TODO (Step 5): build with gamspy; ``variant`` selects MILP / MILP+MC / CONIC / CONIC+MC.
"""

from __future__ import annotations

VARIANTS = ("MILP", "MILP+MC", "CONIC", "CONIC+MC")


def build_model(instance, *, variant: str = "CONIC+MC"):
    """Build the chosen Şen variant for a given instance. TODO: implement."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    raise NotImplementedError("Şen model — to be implemented in Step 5.")


def solve(instance, *, variant: str = "CONIC+MC", **opts) -> dict:
    """Solve and return comparison metrics. TODO: implement."""
    raise NotImplementedError("Şen solve — to be implemented in Step 5.")
