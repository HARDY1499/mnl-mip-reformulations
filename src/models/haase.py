"""Haase reformulation — Haase & Müller (2014) + tight bounds Krohn–Müller–Haase (2021).

Probability-space / constant-substitution (IIA) reformulation: no reciprocal variable,
no bilinear term, no big-M. Decision variables are the probability masses z_ℓj plus the
no-choice mass s_ℓ. See docs/unified_notation.md §5.

NOTE: Haase's original is single-segment, so ω_ℓ and r_ℓj are *added here* for a fair
comparison against MD and Şen (the "ω missing" point).

Objective
    max  Σ_ℓ ω_ℓ Σ_j r_ℓj z_ℓj

Constraints
    s_ℓ + Σ_j z_ℓj = 1                                   ∀ℓ      (probabilities sum to 1)
    v_ℓ0 z_ℓj ≤ v_ℓj s_ℓ                                 ∀ℓ,j    (constant-ratio / IIA)
    z_ℓj ≤ p̄_ℓj y_j                                      ∀ℓ,j    (offer link)
    s_ℓ, z_ℓj ≥ 0,  y_j ∈ {0,1}

Tight link coefficient (2021, Appendix 1), with J_min_ℓ = the r-1 least attractive
products for class ℓ:
    p̄_ℓj = v_ℓj / (v_ℓ0 + v_ℓj + Σ_{k∈J_min_ℓ} v_ℓk)

TODO (Step 5): build with gamspy; ``tight_bounds`` toggles loose (z_ℓj ≤ y_j) vs. the
capacity-aware coefficient above.
"""

from __future__ import annotations


def build_model(instance, *, tight_bounds: bool = True):
    """Build the Haase MILP for a given instance. TODO: implement."""
    raise NotImplementedError("Haase model — to be implemented in Step 5.")


def solve(instance, **opts) -> dict:
    """Solve and return comparison metrics. TODO: implement."""
    raise NotImplementedError("Haase solve — to be implemented in Step 5.")
