"""Step 4 — artificial data following Şen et al. (2018) §4 "Numerical Study".

Their design, verbatim from the paper:
    |N| = 200 products, |M| = 20 customer classes
    prices ρ_ij ~ U[1,3] and IDENTICAL across classes (ρ_ij = ρ_j)
    preferences ν_ij ~ U[0,1]
    γ_i = 1/20 for all i                       (uniform class weights)
    no-purchase ν_i0 = ν_0 ∈ {5, 10}           (same for every class)
    cardinality κ ∈ {10, 20, 50, 100, 200}
    5 instances per (κ, ν_0) cell → 5 × 2 × 5 = 50 instances

Two deliberate deviations, both recorded in ``Instance.meta``:

1. SCALE. We run |N| ∈ {20, 30, 50} and |L| ∈ {5, 10} rather than 200 × 20. Şen
   solved 200 × 20 with Gurobi 6.5.1 and a 600 s limit; the licence-free SCIP build
   used here needs far longer on the conic variants, and the object of the study is
   the *relative* ordering of the formulations, which is already visible at this
   size. Root gaps in particular are a property of the formulation rather than of
   the solver, so that part of the comparison transfers directly.

2. r_ℓj IS CLASS-DEPENDENT IN THE INTERFACE. Şen's prices do not vary by class and
   we follow that by default (``price_per_class=False``), but the array is stored
   as (|L|, |N|) because a reward has to be *added* to Haase's model at all (its
   original objective is market capture, r ≡ 1) and we need to compare r ≡ 1
   against heterogeneous r — the difference decides whether Haase's z variables are
   genuine MNL probabilities (see src/models/haase.py).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

#: Şen's two no-purchase levels.
V0_CHOICES = (5.0, 10.0)
#: Şen's cardinality ladder (κ = |N| means "uncapacitated").
SEN_CARDINALITIES = (10, 20, 50, 100, 200)


@dataclass
class Instance:
    """One artificial problem instance in the unified notation."""

    v: np.ndarray            # preferences v_ℓj,          shape (|L|, |N|)
    v0: np.ndarray           # no-purchase v_ℓ0,          shape (|L|,)
    r: np.ndarray            # reward r_ℓj (prices),      shape (|L|, |N|)
    omega: np.ndarray        # segment weight ω_ℓ,        shape (|L|,)
    c: int                   # cardinality limit
    meta: dict = field(default_factory=dict)

    @property
    def n_segments(self) -> int:
        return self.v.shape[0]

    @property
    def n_products(self) -> int:
        return self.v.shape[1]

    @property
    def label(self) -> str:
        return (f"N{self.n_products}_L{self.n_segments}"
                f"_v0{self.v0[0]:g}_c{self.c}_s{self.meta.get('seed')}")

    def true_value(self, offered) -> float:
        """Exact MNL objective of an assortment — the ground truth for verification.

        Σ_ℓ ω_ℓ Σ_{j∈S} r_ℓj v_ℓj / (v_ℓ0 + Σ_{i∈S} v_ℓi)
        """
        S = list(offered)
        if not S:
            return 0.0
        denom = self.v0 + self.v[:, S].sum(axis=1)
        return float((self.omega
                      * (self.r[:, S] * self.v[:, S]).sum(axis=1) / denom).sum())

    def probs(self, offered):
        """(P0, P) exact MNL choice probabilities for an assortment. P is (|L|,|N|)."""
        S = list(offered)
        denom = self.v0 + (self.v[:, S].sum(axis=1) if S else 0.0)
        P = np.zeros_like(self.v)
        if S:
            P[:, S] = self.v[:, S] / denom[:, None]
        return self.v0 / denom, P


def generate(n_products: int = 200, n_segments: int = 20, v0: float = 5.0,
             c: int = 50, *, seed: int | None = None,
             price_per_class: bool = False,
             unit_reward: bool = False) -> Instance:
    """Generate one instance under the Şen Table 1 design.

    ``unit_reward=True`` gives r ≡ 1, i.e. Haase's original market-capture
    objective; use it to isolate the effect of heterogeneous rewards.
    """
    if v0 not in V0_CHOICES:
        raise ValueError(f"v0 should be one of {V0_CHOICES}")
    if not 1 <= c <= n_products:
        raise ValueError(f"c must lie in [1, {n_products}]")

    rng = np.random.default_rng(seed)
    v = rng.uniform(0.0, 1.0, size=(n_segments, n_products))

    if unit_reward:
        r = np.ones((n_segments, n_products))
    elif price_per_class:
        r = rng.uniform(1.0, 3.0, size=(n_segments, n_products))
    else:
        # Şen: prices identical across classes
        r = np.tile(rng.uniform(1.0, 3.0, size=n_products), (n_segments, 1))

    return Instance(
        v=v,
        v0=np.full(n_segments, float(v0)),
        r=r,
        omega=np.full(n_segments, 1.0 / n_segments),
        c=c,
        meta={"seed": seed, "design": "Sen2018-Table1", "n": n_products,
              "L": n_segments, "v0": v0, "c": c,
              "reward": "unit" if unit_reward else
                        ("per_class" if price_per_class else "per_product")},
    )


def grid(n_products=(20, 30), n_segments=(5,), v0s=V0_CHOICES,
         cardinality_frac=(0.2, 0.5, 1.0), reps=3, **kw):
    """The scaled-down replication grid used in Step 5.

    Cardinalities are given as *fractions* of |N| so the ladder means the same
    thing at every size: 0.2·|N| is a tight capacity, 1.0·|N| is uncapacitated
    (Şen's κ = 200 = |N| row). Şen report that a tight, binding capacity is exactly
    where (MILP) collapses, so this fraction is the axis that matters.
    """
    out = []
    for n, L, v0, frac, rep in itertools.product(
            n_products, n_segments, v0s, cardinality_frac, range(reps)):
        c = max(1, int(round(frac * n)))
        out.append(generate(n_products=n, n_segments=L, v0=v0, c=c,
                            seed=1000 * rep + n + 7 * L + int(v0), **kw))
    return out


if __name__ == "__main__":
    inst = generate(n_products=3, n_segments=2, v0=5.0, c=2, seed=0)
    print(f"demo: |N|={inst.n_products} |L|={inst.n_segments} c={inst.c}")
    print("value of offering {0,1}:", round(inst.true_value([0, 1]), 6))
    print(f"grid size: {len(grid())} instances")
