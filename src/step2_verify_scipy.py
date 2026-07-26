"""
Step 2 verification -- standalone, scipy/HiGHS implementation.

Kept alongside ``src/verify.py`` deliberately: this file hard-codes the three
formulations by hand and solves them with scipy's HiGHS LP, i.e. an INDEPENDENT
solver and an independent transcription of the algebra. ``src/verify.py`` part A
performs the same check through the shared PySCIPOpt model builders. Agreement
between the two rules out a shared bug in the model-building code, which is the
one error a single implementation cannot detect.

Run:  python -m src.step2_verify_scipy

Step 2 question: do MD, Sen, and Haase reproduce the exact MNL choice
probabilities on a 3-product, 2-segment instance?

For a FIXED offer vector y, each reformulation is solved as an LP over its own
variables. The McCormick constraints are exact when y is binary-fixed, so the LP
optimum must coincide with the closed-form MNL. We check both a full assortment
and one with a product dropped, and we check the IIA constant-substitution ratio.

Notation follows step1_unified_notation.tex:
  l in L : segment (latent class)      j in N : product
  omega_l : segment weight             r_lj : reward
  v_lj : preference, v_l0 : no-purchase preference
  MD/Sen: x_l = 1/denominator, z_lj = x_l*y_j, prob_lj = v_lj * z_lj
  Haase : z_lj = prob directly, s_l = no-choice mass
"""
import numpy as np
from scipy.optimize import linprog

# ---------- instance ----------
omega = {1: 0.6, 2: 0.4}
# v[l] = [v_l0, v_l1, v_l2, v_l3]
v = {1: np.array([2., 3., 1., 2.]),
     2: np.array([1., 1., 4., 2.])}
r = {1: np.array([1., 1., 1.]),   # reward per product (r_l1,r_l2,r_l3); capture=1
     2: np.array([1., 1., 1.])}
L = [1, 2]
N = [1, 2, 3]

def mnl_probs(l, y):
    """Closed-form MNL. y is dict j->0/1. Returns (P_l0, [P_l1,P_l2,P_l3])."""
    denom = v[l][0] + sum(v[l][j] * y[j] for j in N)
    P = [v[l][j] * y[j] / denom for j in N]
    P0 = v[l][0] / denom
    return P0, P

# ================= MD / Sen backbone (BASE-MILP), y fixed =================
# variables per segment: x_l >= 0, z_l1,z_l2,z_l3 >= 0
# max sum_j r_lj v_lj z_lj
# s.t. v_l0 x_l + sum_i v_li z_li = 1                    (normalization)
#      z_lj <= x_l ; z_lj <= U y_j ; z_lj >= x_l - U(1-y_j) ; z_lj>=0  (McCormick)
def solve_md_sen(l, y):
    U = 1.0 / v[l][0]
    # order: [x, z1, z2, z3]
    c = np.zeros(4)
    for j in N:
        c[j] = -(r[l][j-1] * v[l][j])       # negate: linprog minimizes
    A_eq = np.zeros((1, 4)); b_eq = np.array([1.0])
    A_eq[0, 0] = v[l][0]
    for j in N: A_eq[0, j] = v[l][j]
    A_ub, b_ub = [], []
    for j in N:
        # z_j - x <= 0
        row = np.zeros(4); row[j] = 1; row[0] = -1; A_ub.append(row); b_ub.append(0)
        # z_j <= U y_j
        row = np.zeros(4); row[j] = 1; A_ub.append(row); b_ub.append(U * y[j])
        # x - z_j <= U(1-y_j)   <=>  z_j >= x - U(1-y_j)
        row = np.zeros(4); row[0] = 1; row[j] = -1; A_ub.append(row); b_ub.append(U * (1 - y[j]))
    res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                  A_eq=A_eq, b_eq=b_eq, bounds=[(0, None)] * 4, method="highs")
    x = res.x[0]; z = res.x[1:]
    probs = [v[l][j] * z[j-1] for j in N]   # actual choice prob = v_lj * z_lj
    return x, z, probs

# ===================== Haase, y fixed =====================
# variables per segment: s_l >= 0, z_l1,z_l2,z_l3 >= 0   (z = probability directly)
# max sum_j r_lj z_lj
# s.t. s_l + sum_j z_lj = 1                               (probs sum to 1)
#      v_l0 z_lj <= v_lj s_l                              (constant-ratio / IIA)
#      z_lj <= y_j                                        (link to offer)
def solve_haase(l, y):
    # order: [s, z1, z2, z3]
    c = np.zeros(4)
    for j in N: c[j] = -r[l][j-1]
    A_eq = np.zeros((1, 4)); b_eq = np.array([1.0])
    A_eq[0, 0] = 1
    for j in N: A_eq[0, j] = 1
    A_ub, b_ub = [], []
    for j in N:
        # v_l0 z_j - v_lj s <= 0
        row = np.zeros(4); row[j] = v[l][0]; row[0] = -v[l][j]; A_ub.append(row); b_ub.append(0)
        # z_j <= y_j
        row = np.zeros(4); row[j] = 1; A_ub.append(row); b_ub.append(float(y[j]))
    res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                  A_eq=A_eq, b_eq=b_eq, bounds=[(0, None)] * 4, method="highs")
    s = res.x[0]; z = res.x[1:]
    return s, z, list(z)   # Haase z IS the probability

# ===================== run checks =====================
assortments = {"full y=(1,1,1)": {1:1,2:1,3:1},
               "drop-2 y=(1,0,1)": {1:1,2:0,3:1}}

for name, y in assortments.items():
    print("="*70); print("ASSORTMENT:", name)
    for l in L:
        P0, P = mnl_probs(l, y)
        x_ms, z_ms, p_ms = solve_md_sen(l, y)
        s_h, z_h, p_h = solve_haase(l, y)
        print(f"  segment {l}: denom={v[l][0]+sum(v[l][j]*y[j] for j in N):.0f}")
        print(f"    MNL closed-form P_lj = {np.round(P,6)}  (P_l0={P0:.6f})")
        print(f"    MD/Sen  x_l={x_ms:.6f}  z_lj={np.round(z_ms,6)}  ->prob={np.round(p_ms,6)}")
        print(f"    Haase   s_l={s_h:.6f}  z_lj(=prob)={np.round(z_h,6)}")
        assert np.allclose(P, p_ms, atol=1e-6), "MD/Sen mismatch"
        assert np.allclose(P, p_h,  atol=1e-6), "Haase mismatch"
        assert abs(P0 - v[l][0]*x_ms) < 1e-6, "no-purchase mismatch"
        assert abs(P0 - s_h) < 1e-6, "Haase no-choice mismatch"

# aggregate probabilities (mixed over segments) for full assortment
print("="*70); print("AGGREGATE P_j = sum_l omega_l P_lj  (full assortment):")
yfull = {1:1,2:1,3:1}
for j in N:
    Pj = sum(omega[l]*mnl_probs(l, yfull)[1][j-1] for l in L)
    print(f"    product {j}: P_j = {Pj:.6f}")

# IIA constant-substitution check: P_l1/P_l3 must be identical across assortments
print("="*70); print("IIA constant-substitution ratio  P_l1 / P_l3 :")
for l in L:
    ratios = []
    for name, y in assortments.items():
        _, P = mnl_probs(l, y)
        ratios.append(P[0]/P[2])
    print(f"    segment {l}: {ratios[0]:.6f} (full) vs {ratios[1]:.6f} (drop-2)"
          f"  == v_l1/v_l3 = {v[l][1]/v[l][3]:.6f}")
    assert abs(ratios[0]-ratios[1]) < 1e-9 and abs(ratios[0]-v[l][1]/v[l][3]) < 1e-9

print("="*70); print("ALL CHECKS PASSED: three reformulations reproduce MNL; IIA holds.")
