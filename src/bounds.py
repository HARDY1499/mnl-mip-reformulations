"""Step 3 — all bound families used by the three reformulations, in one place.

Every McCormick / big-M coefficient in the project is computed here so the three
models cannot silently disagree about a bound. Each function documents which
equation of which paper it implements and *under what condition it is valid*.

Notation (see docs/unified_notation.md):
    l in L  segment (latent class)      j in N  product
    v[l, j] preference,  v0[l] no-purchase preference
    c       cardinality limit  (sum_j y_j <= c, or == c where noted)
    x_l = 1 / (v0_l + sum_i v_li y_i)   reciprocal variable (MD / Sen)
    z_lj = x_l * y_j                    bilinear term      (MD / Sen)

THE CENTRAL POINT OF STEP 3
---------------------------
For a bilinear term z = x*y with y binary and 0 <= x <= U, the McCormick
envelope is

    z <= x,        z <= U y,        z >= x - U (1-y),        z >= 0.

Those four inequalities *are* big-M constraints with M = U: at y=0 they force
z=0, at y=1 they force z=x. They are exact at every integer y, so the MILP is a
correct reformulation for **any** valid U. U only affects the *relaxation*: the
larger U is, the more the LP relaxation can cheat by taking y fractional. So the
entire tractability story of MD vs Sen vs Haase is a story about how tight a
bound each paper can prove. Everything below is that competition.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Global bounds on the reciprocal variable x_l  (Sen Prop. 2, eqs (46)-(47))
# ---------------------------------------------------------------------------
def x_upper_global(v0: np.ndarray) -> np.ndarray:
    """x_l <= 1/v0_l   -- Sen eq. (47); also MD's choice of K = 1/v_l0.

    Attained when nothing is offered, so the denominator is at its smallest.
    Valid unconditionally. This is the *loose* bound that (MILP) and MD use.
    """
    return 1.0 / v0


def x_lower_global(v: np.ndarray, v0: np.ndarray, c: int) -> np.ndarray:
    """x_l >= 1/(v0_l + f_l) with f_l = max sum_j v_lj s.t. sum_j y_j <= c.

    Sen eqs (43)-(46): (BND) is a cardinality-constrained max, so its optimum is
    just "take the c largest preferences". Needs the capacity constraint --
    without it the denominator could contain all products and the bound
    degenerates to 1/(v0 + sum_j v_lj) (which is MD's Proposition 1).
    """
    kappa = min(c, v.shape[1])
    f = np.sort(v, axis=1)[:, ::-1][:, :kappa].sum(axis=1)
    return 1.0 / (v0 + f)


def x_lower_md(v: np.ndarray, v0: np.ndarray) -> np.ndarray:
    """x_l >= 1/(v0_l + sum_i v_li)  -- MD Proposition 1, eq. (10).

    The capacity-blind special case of :func:`x_lower_global` (c = |N|). This is
    why MD's valid inequality is weaker than Sen's conditional bound whenever
    c < |N|: MD puts *every* product in the denominator, Sen only the c largest.
    """
    return 1.0 / (v0 + v.sum(axis=1))


# ---------------------------------------------------------------------------
# Conditional bounds on x_l  (Sen Prop. 4, eqs (50)-(52))
# ---------------------------------------------------------------------------
def x_upper_cond_on(v: np.ndarray, v0: np.ndarray) -> np.ndarray:
    """x_l <= 1/(v0_l + v_lj) given y_j = 1  -- Sen eq. (49)/(53) coefficient.

    If j is offered, its own preference is certainly in the denominator. Shape
    (|L|, |N|). This single inequality is also MD's eq. (9), which is why Sen
    writes that "(53) is also used in Mendez-Diaz et al. (2014)".
    """
    return 1.0 / (v0[:, None] + v)


def x_lower_cond_on(v: np.ndarray, v0: np.ndarray, c: int) -> np.ndarray:
    """x_l >= 1/(v0_l + v_lj + sum of the c-1 largest v_lk, k != j)  -- Sen (52).

    Given y_j = 1 only c-1 further products can be offered, so the denominator
    is at most v0 + v_lj + (c-1 largest others). Shape (|L|, |N|).
    """
    return 1.0 / (v0[:, None] + v + _topk_excluding_j(v, min(c, v.shape[1]) - 1))


def x_lower_cond_off(v: np.ndarray, v0: np.ndarray, c: int) -> np.ndarray:
    """x_l >= 1/(v0_l + sum of the c largest v_lk, k != j)  -- Sen eq. (51).

    Given y_j = 0, the c offered products are drawn from N\\{j}. Shape (|L|,|N|).
    """
    return 1.0 / (v0[:, None] + _topk_excluding_j(v, min(c, v.shape[1] - 1)))


def _topk_excluding_j(v: np.ndarray, k: int) -> np.ndarray:
    """(|L|,|N|) array whose (l,j) entry is the sum of the k largest v_l. skipping j.

    Computed from the sorted row: the k largest excluding j are the k largest
    overall, unless j is itself among them, in which case the (k+1)-th slides in.
    """
    n_l, n_j = v.shape
    if k <= 0:
        return np.zeros((n_l, n_j))
    order = np.argsort(-v, axis=1)                       # descending
    srt = np.take_along_axis(v, order, axis=1)
    top_k = srt[:, :k].sum(axis=1, keepdims=True)        # k largest overall
    next_v = srt[:, k] if k < n_j else np.zeros(n_l)     # the (k+1)-th largest
    rank = np.empty_like(order)                          # rank[l, j] = position of j
    np.put_along_axis(rank, order, np.arange(n_j)[None, :].repeat(n_l, 0), axis=1)
    in_top = rank < k
    return np.where(in_top, top_k - v + next_v[:, None], top_k)


# ---------------------------------------------------------------------------
# Haase link coefficients  (probability space -- no reciprocal variable)
# ---------------------------------------------------------------------------
def haase_link_original(v: np.ndarray, v0: np.ndarray) -> np.ndarray:
    """z_lj <= (v_lj / v0_l) y_j  -- Haase & Muller (2014) eq. (12).

    Their u_ij = e^{v_ij} / sum_{k in M\\J} e^{v_ik}, i.e. j's attractiveness
    relative to the *outside* alternatives only. Note this can exceed 1, so it
    is the weakest of the three link bounds. Valid unconditionally.
    """
    return v / v0[:, None]


def haase_link_asif_alone(v: np.ndarray, v0: np.ndarray) -> np.ndarray:
    """z_lj <= v_lj/(v0_l + v_lj) y_j  -- Krohn et al. (2021) eq. (25).

    "As if j were the only open facility." Always <= 1 and always tighter than
    :func:`haase_link_original`. Valid unconditionally. This is the exact
    probability-space mirror of Sen's x^u_{l|y_j=1} = 1/(v0+v_lj).
    """
    return v / (v0[:, None] + v)


def haase_link_tight(v: np.ndarray, v0: np.ndarray, c: int) -> np.ndarray:
    """z_lj <= v_lj/(v0_l + v_lj + sum_{k in Jmin} v_lk) y_j -- Krohn (2021) eq. (34).

    Jmin_l = the c-1 *least* attractive other products. Rationale: if exactly c
    products are open, then besides j there are c-1 others, and the smallest
    possible denominator uses the least attractive ones.

    *** VALIDITY WARNING ***
    Krohn et al. state explicitly (just after their eq. (37)) that if the
    cardinality constraint is relaxed from "= r" to "<= r", eqs (34) and (35)
    are NO LONGER VALID -- with sum_j y_j <= c the assortment may contain fewer
    than c products, so the c-1 extra terms need not be in the denominator.
    Only pass this to a model built with an *equality* cardinality constraint.

    This is the exact probability-space mirror of Sen's x^l_{l|y_j=1}, eq. (52) --
    same idea, different algebra -- except that Sen's version stays valid under
    "<=" because it bounds x from *below* using the c-1 *most* attractive others.
    """
    return v / (v0[:, None] + v + _bottomk_excluding_j(v, min(c, v.shape[1]) - 1))


def haase_nochoice_bounds(v: np.ndarray, v0: np.ndarray, c: int):
    """(s_lower, s_upper) for the no-choice mass -- Krohn (2021) eqs (35)-(36).

    s_l^UB = v0/(v0 + sum of the c LEAST attractive)  -- worst case for the firm
    s_l^LB = v0/(v0 + sum of the c MOST  attractive)  -- best case for the firm

    Same equality-cardinality caveat as :func:`haase_link_tight` for the upper
    bound. The 2021 paper adds these purely to strengthen the LP relaxation;
    they are redundant for the integer problem.
    """
    kappa = min(c, v.shape[1])
    srt = np.sort(v, axis=1)
    worst = srt[:, :kappa].sum(axis=1)      # c least attractive
    best = srt[:, ::-1][:, :kappa].sum(axis=1)
    return v0 / (v0 + best), v0 / (v0 + worst)


def _bottomk_excluding_j(v: np.ndarray, k: int) -> np.ndarray:
    """Sum of the k SMALLEST v_l. excluding column j. Mirror of _topk_excluding_j."""
    if k <= 0:
        return np.zeros(v.shape)
    return _topk_excluding_j(-v, k) * -1.0
