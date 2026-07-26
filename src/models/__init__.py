"""The three reformulations, all in the unified notation of docs/unified_notation.md.

    ℓ ∈ L   latent class / segment
    j ∈ N   product / facility
    ω_ℓ     segment weight        (λ_ℓ in MD, γ_i in Şen, ADDED for Haase)
    r_ℓj    reward                (w_j in MD, ρ_ij in Şen, ADDED for Haase)
    v_ℓj    preference;  v_ℓ0  no-purchase preference
    y_j     offer/open decision ∈ {0,1}
    x_ℓ     reciprocal denominator (MD, Şen)
    z_ℓj    choice-probability mass (= x_ℓ y_j in MD/Şen; the probability itself
            in Haase, whose objective therefore carries no extra v_ℓj factor)
    s_ℓ     no-choice mass (Haase only)

Each module exposes ``build(instance, **opts) -> common.Built``. Feed a ``Built``
to ``common.run`` to get one row of {obj, root_gap, end_gap, time, nodes}.

Solver: SCIP (PySCIPOpt) for every formulation, so the comparison is like-for-like.
The assignment names GAMSPy; SCIP was used instead because it is licence-free at
any model size and supports both MILP and the rotated-cone constraints Şen need.
``FORMULATIONS`` below is the full set of seven builds compared in Step 5.
"""

from __future__ import annotations

from . import haase, md, sen
from .common import Built, run, solve_mip, solve_root

#: (label, module, kwargs) for every formulation compared in Step 5.
FORMULATIONS = [
    ("Sen (MILP)",       sen,   {"variant": "MILP"}),
    ("Sen (MILP+MC)",    sen,   {"variant": "MILP+MC"}),
    ("Mendez-Diaz",      md,    {}),
    ("Sen (CONIC)",      sen,   {"variant": "CONIC"}),
    ("Sen (CONIC+MC)",   sen,   {"variant": "CONIC+MC"}),
    ("Haase (orig)",     haase, {"link": "original"}),
    ("Haase (Krohn 25)", haase, {"link": "asif_alone"}),
]

#: Only valid with equality cardinality (Krohn eqs (34)-(35)); see haase.py.
FORMULATIONS_EQ = FORMULATIONS + [
    ("Haase (Krohn 34)", haase, {"link": "tight"}),
    ("Haase (34+35)",    haase, {"link": "tight", "nochoice_bounds": True}),
]

__all__ = ["md", "sen", "haase", "Built", "run", "solve_root", "solve_mip",
           "FORMULATIONS", "FORMULATIONS_EQ"]
