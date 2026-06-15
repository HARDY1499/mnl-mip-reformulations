"""Step 4 — artificial data following Şen et al. (2018) "Numerical Study" (Table 1).

Design parameters (defaults below):
    v_ℓj ~ U[0, 1]                 preferences
    v_ℓ0 ∈ {5, 10}                 no-purchase preference
    prices ~ U[1, 3]               used as reward r_ℓj
    cardinality c ∈ {10, 20, 50, 100, 200}
    |N| = 200 products,  |L| = 20 segments
    ω_ℓ = 1/|L|  (uniform segment weights, added for fair comparison)

An ``Instance`` bundles everything the three models in ``src/models`` consume.

TODO (Step 4): finalize Instance fields and wire to the model builders.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

V0_CHOICES = (5.0, 10.0)
CARDINALITIES = (10, 20, 50, 100, 200)


@dataclass
class Instance:
    """A single artificial problem instance in unified notation."""

    v: np.ndarray            # preferences v_ℓj, shape (|L|, |N|)
    v0: np.ndarray           # no-purchase preference v_ℓ0, shape (|L|,)
    r: np.ndarray            # reward r_ℓj (prices), shape (|L|, |N|)
    omega: np.ndarray        # segment weight ω_ℓ, shape (|L|,)
    c: int                   # cardinality limit
    meta: dict = field(default_factory=dict)

    @property
    def n_segments(self) -> int:
        return self.v.shape[0]

    @property
    def n_products(self) -> int:
        return self.v.shape[1]


def generate(
    n_products: int = 200,
    n_segments: int = 20,
    v0: float = 5.0,
    c: int = 50,
    *,
    seed: int | None = None,
) -> Instance:
    """Generate one instance under the Şen Table 1 design.

    TODO (Step 4): confirm price/reward semantics against the paper before running
    the full grid; this is the scaffold.
    """
    if v0 not in V0_CHOICES:
        raise ValueError(f"v0 should be one of {V0_CHOICES}")
    rng = np.random.default_rng(seed)
    v = rng.uniform(0.0, 1.0, size=(n_segments, n_products))
    r = rng.uniform(1.0, 3.0, size=(n_segments, n_products))
    omega = np.full(n_segments, 1.0 / n_segments)
    return Instance(
        v=v,
        v0=np.full(n_segments, v0),
        r=r,
        omega=omega,
        c=c,
        meta={"seed": seed, "design": "Sen2018-Table1"},
    )


if __name__ == "__main__":
    inst = generate(n_products=3, n_segments=2, v0=5.0, c=2, seed=0)
    print(f"Demo instance: |N|={inst.n_products}, |L|={inst.n_segments}, c={inst.c}")
