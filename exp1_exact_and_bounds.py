"""Experiment 1: exact rational checks of the conflict quantities and bounds.

  1A. Two-predecessor ring sum (n = 4, 5, 6): B_2 = 1/2, B_3 = 1/3, A_2 = 0,
      A_3 = 1/15; third-loop error 1/4 for the rule of Proposition 2; A_K = 0
      under the initialization z^0 = 1/2.
  1B. Three-predecessor ring sum of Remark 1 (n = 5, 6): A_4 = 1/12 for
      z^0 in {0, 1/2, 3/7}, split into within-loop and cross-loop parts.
  1C. First-loop indicator of Subsection 5.1: Delta_K = 0 for all K <= 6.
  1D. Finite-depth constants alpha_K(G), beta_K(G) of Corollary 1, and the
      resulting bound A_3 / alpha_3(sqrt(2) L)^2 next to Phi(L) of Theorem 2.
  1E. Threshold L_* of the table of Eq. (18), a numerical minimization of
      Delta_3 under the pairwise secant constraints, and the Lipschitz constant
      of the McShane extension of Eq. (19) on R^2.

Results are written to exp1_exact_and_bounds_results.json.
"""
import json
import math
from fractions import Fraction as Q
from itertools import product, combinations
from collections import defaultdict
import numpy as np
from scipy.optimize import minimize


def signs(n):
    return list(product((-1, 1), repeat=n))


def qmean(vals):
    vals = list(vals)
    return sum(vals, Q(0)) / len(vals)


def compute_AK_decomposition(records):
    """
    records: equally weighted tuples (loop index, context, target).
    Returns (A_total, A_within, A_cross) as exact fractions, where the two
    parts are the within-loop and cross-loop contributions.
    """
    by_c = defaultdict(list)
    by_ct = defaultdict(list)
    for t, c, u in records:
        by_c[c].append(u)
        by_ct[(c, t)].append(u)
    m_c = {c: qmean(us) for c, us in by_c.items()}
    m_ct = {ct: qmean(us) for ct, us in by_ct.items()}
    total_n = len(records)
    a_tot = sum((u - m_c[c]) ** 2 for t, c, u in records) / total_n
    a_within = sum((u - m_ct[(c, t)]) ** 2 for t, c, u in records) / total_n
    a_cross = sum((m_ct[(c, t)] - m_c[c]) ** 2 for t, c, u in records) / total_n
    assert a_tot == a_within + a_cross
    return a_tot, a_within, a_cross


results = {}

# ==============================================================================
# 1A. Two-predecessor ring sum: Y_i = x_{i-1} + x_{i-2}
# ==============================================================================
res_1a = {}
for n in (4, 5, 6):
    cfgs = signs(n)
    # Reference states for z^0 = 0: u_i^0 = 0, u_i^1 = x_{i-1}, u_i^k = x_{i-1}+x_{i-2} (k>=2)
    b_laps = []
    recs_by_k = defaultdict(list)
    for X in cfgs:
        Y = [Q(X[(i - 1) % n] + X[(i - 2) % n]) for i in range(n)]
        u0 = [Q(0)] * n
        u1 = [Q(X[(i - 1) % n]) for i in range(n)]
        u2 = [Q(X[(i - 1) % n] + X[(i - 2) % n]) for i in range(n)]
        u_seq = [u0, u1, u2, u2, u2]
        for k in range(1, 5):
            for i in range(n):
                c = (X[i], X[(i - 1) % n], u_seq[k - 1][i], u_seq[k - 1][(i - 1) % n])
                recs_by_k[k].append((k, c, u_seq[k][i]))
    B1 = qmean((Q(X[(i - 1) % n] + X[(i - 2) % n]) - Q(X[(i - 1) % n])) ** 2 for X in cfgs for i in range(n))
    B2 = (B1 + Q(0)) / 2
    B3 = (B1 + Q(0) + Q(0)) / 3
    assert B1 == Q(1, 1) and B2 == Q(1, 2) and B3 == Q(1, 3)

    A2, A2_in, A2_cr = compute_AK_decomposition(recs_by_k[1] + recs_by_k[2])
    A3, A3_in, A3_cr = compute_AK_decomposition(recs_by_k[1] + recs_by_k[2] + recs_by_k[3])
    assert A2 == Q(0) and A3 == Q(1, 15) and A3_in == Q(0) and A3_cr == Q(1, 15)
    res_1a[f"n={n}"] = {
        "B1": str(B1), "B2": str(B2), "B3": str(B3),
        "A2": str(A2), "A3": str(A3), "A3_within": str(A3_in), "A3_cross": str(A3_cr),
    }

# Proposition 2: the third-loop error equals 1/4 once the first two loops attain B_2.
def prop2_rule(x, a, z_self, z_prev):
    if (z_self, z_prev) == (0, 0):
        return a
    if abs(z_self) == 1 and abs(z_prev) == 1:
        return a + z_prev
    return z_self

lap_mse = [Q(0), Q(0), Q(0)]
for X in signs(4):
    z = [Q(0)] * 4
    Y = [Q(X[(i - 1) % 4] + X[(i - 2) % 4]) for i in range(4)]
    u_ref = [
        [Q(X[(i - 1) % 4]) for i in range(4)],
        Y,
        Y,
    ]
    for k in range(3):
        z = [prop2_rule(X[i], X[(i - 1) % 4], z[i], z[(i - 1) % 4]) for i in range(4)]
        lap_mse[k] += qmean((z[i] - u_ref[k][i]) ** 2 for i in range(4))
lap_mse = [m / 16 for m in lap_mse]
assert lap_mse == [Q(0), Q(0), Q(1, 4)]
res_1a["prop2_attainability_excess_per_lap"] = [str(m) for m in lap_mse]

# With z^0 = 1/2 the two-predecessor sum has A_K = 0 for all K <= 6.
recs_half = []
for X in signs(4):
    u_seq = [[Q(1, 2)] * 4, [Q(X[(i - 1) % 4]) for i in range(4)]] + [
        [Q(X[(i - 1) % 4] + X[(i - 2) % 4]) for i in range(4)] for _ in range(5)
    ]
    for k in range(1, 7):
        for i in range(4):
            c = (X[i], X[(i - 1) % 4], u_seq[k - 1][i], u_seq[k - 1][(i - 1) % 4])
            recs_half.append((k, c, u_seq[k][i]))
A6_half, _, _ = compute_AK_decomposition(recs_half)
assert A6_half == Q(0)
res_1a["A6_two_sum_z0_half"] = str(A6_half)
results["1A_two_predecessor_sum"] = res_1a
print("1A passed:", res_1a)

# ==============================================================================
# 1B. Remark 1: Three-predecessor sum Y_i = x_{i-1} + x_{i-2} + x_{i-3}, n >= 5
# ==============================================================================
res_1b = {}
for n in (5, 6):
    cfgs = signs(n)
    for z0_label, z0_val in [("0", Q(0)), ("1/2", Q(1, 2)), ("3/7", Q(3, 7))]:
        recs_k = defaultdict(list)
        for X in cfgs:
            u0 = [z0_val] * n
            u1 = [Q(X[(i - 1) % n]) for i in range(n)]
            u2 = [Q(X[(i - 1) % n] + X[(i - 2) % n]) for i in range(n)]
            u3 = [Q(X[(i - 1) % n] + X[(i - 2) % n] + X[(i - 3) % n]) for i in range(n)]
            u_seq = [u0, u1, u2, u3, u3, u3]
            for k in range(1, 6):
                for i in range(n):
                    c = (X[i], X[(i - 1) % n], u_seq[k - 1][i], u_seq[k - 1][(i - 1) % n])
                    recs_k[k].append((k, c, u_seq[k][i]))
        ak_vals = {}
        for K in range(1, 6):
            pooled = [r for k in range(1, K + 1) for r in recs_k[k]]
            ak, ak_in, ak_cr = compute_AK_decomposition(pooled)
            ak_vals[f"K={K}"] = {"A_K": str(ak), "within": str(ak_in), "cross": str(ak_cr)}
            if K <= 3:
                assert ak == Q(0), f"Expected A_{K}=0, got {ak}"
            if K == 4:
                assert ak == Q(1, 12) and ak_in == Q(0) and ak_cr == Q(1, 12), f"Got {ak}"
        res_1b[f"n={n},z0={z0_label}"] = ak_vals
results["1B_three_predecessor_sum_remark1"] = res_1b
print("1B passed: A_1=A_2=A_3=0, A_4=1/12 independent of z0 in {0, 1/2, 3/7}")

# ==============================================================================
# 1C. Subsection 5.1: a first-loop indicator removes the conflict
# ==============================================================================
def clock_rule(x, a, z_self, z_prev, is_first_lap):
    if is_first_lap:
        return Q(a)
    if abs(z_self) == 1:
        return Q(a) + z_prev
    return z_self

for X in signs(5):
    z = [Q(0)] * 5
    for k in range(1, 7):
        z = [clock_rule(X[i], X[(i - 1) % 5], z[i], z[(i - 1) % 5], k == 1) for i in range(5)]
        u_expected = [Q(X[(i - 1) % 5]) if k == 1 else Q(X[(i - 1) % 5] + X[(i - 2) % 5]) for i in range(5)]
        assert z == u_expected
results["1C_first_lap_bit_resolution"] = {"verified_K_up_to": 6, "Delta_K": "0"}
print("1C passed: with the first-loop indicator, Delta_K = 0 for all K <= 6")

# ==============================================================================
# 1D. Finite-depth constants of Corollary 1 next to Phi(L) of Theorem 2
# ==============================================================================
def alpha_beta_K(K, G):
    S = np.zeros((K, K), dtype=np.float64)
    for k in range(1, K):
        S[k, k - 1] = 1.0
    I = np.eye(K)
    alpha = float(np.linalg.norm(I + G * S, ord=2))
    beta = float(np.linalg.norm(np.linalg.inv(I - G * S), ord=2))
    return alpha, beta

res_1d = []
for L in [1, 2, 4, 8, 16, 32, 64]:
    G = math.sqrt(2.0) * L
    a3, b3 = alpha_beta_K(3, G)
    cor1_tight_lb = (1.0 / 15.0) / (a3 ** 2)
    cor1_loose_lb = (1.0 / 15.0) / ((1.0 + G) ** 2)
    phi_L = 1.0 / (20.0 + 24.0 * L * L) + 1.0 / (60.0 + 24.0 * L * L)
    res_1d.append({
        "L": L,
        "G_sqrt2_L": G,
        "alpha_3": a3,
        "1_plus_G": 1.0 + G,
        "beta_3": b3,
        "cor1_alpha3_lb": cor1_tight_lb,
        "cor1_1plusG_lb": cor1_loose_lb,
        "thm2_exact_Phi_L": phi_L,
        "ratio_Phi_to_cor1_alpha3": phi_L / cor1_tight_lb,
        "L2_Phi_L": (L ** 2) * phi_L,
    })
results["1D_corollary1_vs_theorem2"] = res_1d
print("1D passed: ratio L^2*Phi(L) -> 1/12 = 0.083333, L^2*Cor1_alpha3 ->", res_1d[-1]["L"]**2 * res_1d[-1]["cor1_alpha3_lb"])

# ==============================================================================
# 1E. Threshold of the table of Eq. (18) and McShane extension (Eq. 19)
# ==============================================================================
def max_table_secant_ratio(L_q):
    """Largest secant of the table of Eq. (18) at rational L_q, and the largest
    secant among the pairs that do not attain L_q."""
    def eta(x, a):
        return Q(1, 5 + 2 * (1 if x == a == 1 else 3) * L_q ** 2)
    def first(x, a):
        return a * (1 - eta(x, a))
    def second(x, a, b):
        if b == a:
            return Q(2 * a)
        j = 0 if x == a else (3 if x == -1 else 1)
        return a * Q(2 * j * L_q, 5 + 2 * j * L_q ** 2)

    tab = defaultdict(dict)
    for x, a, b, c in signs(4):
        third = 4 * a * eta(x, a) if (b == -a and c == a) else Q(a + b)
        rows = [
            ((Q(0), Q(0)), first(x, a)),
            ((first(x, a), first(a, b)), second(x, a, b)),
            ((second(x, a, b), second(a, b, c)), third),
        ]
        for w, y in rows:
            if w in tab[x, a] and tab[x, a][w] != y:
                return Q(10**9), "collision"
            tab[x, a][w] = y

    max_sec = Q(0)
    max_other_sec = Q(0)
    for s, t in tab.items():
        for (u, f_u), (v, g_v) in combinations(t.items(), 2):
            dist = max(abs(u[0] - v[0]), abs(u[1] - v[1]))
            sec = abs(f_u - g_v) / dist
            if sec > max_sec:
                max_sec = sec
            if sec != L_q and sec > max_other_sec:
                max_other_sec = sec
    return max_sec, max_other_sec

# Bisection in rational arithmetic for the threshold L_* above which the
# table of Eq. (18) has maximal secant L.
lo, hi = Q(1, 1), Q(4, 1)
for _ in range(50):
    mid = (lo + hi) / 2
    ms, _ = max_table_secant_ratio(mid)
    if ms <= mid:
        hi = mid
    else:
        lo = mid
L_star_approx = float(hi)

# Numerical minimum of Delta_3 over free trajectory values under the pairwise
# secant constraints. Variables: z1(s) (4), z2(x,a,b) (8), z3(x,a,b,c) (16).
def solve_numerical_min_delta3(L_val):
    s_list = signs(2)
    s3_list = signs(3)
    s4_list = signs(4)
    idx_z1 = {s: i for i, s in enumerate(s_list)}
    idx_z2 = {t: 4 + i for i, t in enumerate(s3_list)}
    idx_z3 = {q: 12 + i for i, q in enumerate(s4_list)}

    def unpack_points_by_s(vec):
        pts = defaultdict(list)
        for x, a in s_list:
            pts[(x, a)].append((0.0, 0.0, vec[idx_z1[(x, a)]]))
        for x, a, b in s3_list:
            pts[(x, a)].append((vec[idx_z1[(x, a)]], vec[idx_z1[(a, b)]], vec[idx_z2[(x, a, b)]]))
        for x, a, b, c in s4_list:
            pts[(x, a)].append((vec[idx_z2[(x, a, b)]], vec[idx_z2[(a, b, c)]], vec[idx_z3[(x, a, b, c)]]))
        return pts

    def obj(vec):
        e1 = sum((vec[idx_z1[(x, a)]] - a) ** 2 for x, a in s_list) / 4.0
        e2 = sum((vec[idx_z2[(x, a, b)]] - (a + b)) ** 2 for x, a, b in s3_list) / 8.0
        e3 = sum((vec[idx_z3[(x, a, b, c)]] - (a + b)) ** 2 for x, a, b, c in s4_list) / 16.0
        return (e1 + e2 + e3) / 3.0

    cons = []
    # Seven points per static pair s give 21 secant constraints, 84 in total.
    def all_constraints(vec):
        pts = unpack_points_by_s(vec)
        margins = []
        for s in s_list:
            ps = pts[s]
            for i in range(len(ps)):
                for j in range(i + 1, len(ps)):
                    dist = max(abs(ps[i][0] - ps[j][0]), abs(ps[i][1] - ps[j][1]))
                    margins.append(L_val * dist - abs(ps[i][2] - ps[j][2]))
        return np.array(margins)

    # Start from the closed form of Eq. (18).
    x0 = np.zeros(28)
    for x, a in s_list:
        eta = 1.0 / (5.0 + 2.0 * (1.0 if x == a == 1 else 3.0) * L_val ** 2)
        x0[idx_z1[(x, a)]] = a * (1.0 - eta)
    for x, a, b in s3_list:
        if b == a:
            x0[idx_z2[(x, a, b)]] = 2.0 * a
        else:
            j = 0.0 if x == a else (3.0 if x == -1 else 1.0)
            x0[idx_z2[(x, a, b)]] = a * (2.0 * j * L_val) / (5.0 + 2.0 * j * L_val ** 2)
    for x, a, b, c in s4_list:
        eta = 1.0 / (5.0 + 2.0 * (1.0 if x == a == 1 else 3.0) * L_val ** 2)
        x0[idx_z3[(x, a, b, c)]] = 4.0 * a * eta if (b == -a and c == a) else float(a + b)

    best_val = float("inf")
    rng = np.random.default_rng(42)
    for trial in range(6):
        init = x0 if trial == 0 else x0 + rng.normal(0, 0.15, size=28)
        res = minimize(obj, init, method="SLSQP", constraints={"type": "ineq", "fun": all_constraints},
                       options={"ftol": 1e-13, "maxiter": 1000})
        if res.success and np.min(all_constraints(res.x)) >= -1e-8:
            best_val = min(best_val, float(res.fun))
    return best_val

scan_L = []
for L_test in [1.0, 1.5, 2.0, 2.5, 2.75, 3.0, 3.5, 4.0, 8.0]:
    phi_val = 1.0 / (20.0 + 24.0 * L_test ** 2) + 1.0 / (60.0 + 24.0 * L_test ** 2)
    num_val = solve_numerical_min_delta3(L_test)
    ms, mos = max_table_secant_ratio(Q(int(L_test * 100), 100))
    scan_L.append({
        "L": L_test,
        "Phi_L_formula": phi_val,
        "SLSQP_min_Delta3": num_val,
        "rel_diff": abs(num_val - phi_val) / phi_val if math.isfinite(num_val) else None,
        "eq18_table_max_secant": float(ms),
        "eq18_valid_at_L": ms <= Q(int(L_test * 100), 100),
    })

# McShane extension (Eq. 19): exact interpolation of the table and sampled
# secants on R^2 for L in {4, 8, 16, 32}.
rng = np.random.default_rng(2026)
mcshane_checks = {}
for L_int in [4, 8, 16, 32]:
    L_q = Q(L_int)
    def eta_m(x, a):
        return Q(1, 5 + 2 * (1 if x == a == 1 else 3) * L_q ** 2)
    def first_m(x, a):
        return a * (1 - eta_m(x, a))
    def second_m(x, a, b):
        if b == a:
            return Q(2 * a)
        j = 0 if x == a else (3 if x == -1 else 1)
        return a * Q(2 * j * L_q, 5 + 2 * j * L_q ** 2)
    tab_m = defaultdict(dict)
    for x, a, b, c in signs(4):
        third = 4 * a * eta_m(x, a) if (b == -a and c == a) else Q(a + b)
        for w, y in [
            ((0.0, 0.0), float(first_m(x, a))),
            ((float(first_m(x, a)), float(first_m(a, b))), float(second_m(x, a, b))),
            ((float(second_m(x, a, b)), float(second_m(a, b, c))), float(third)),
        ]:
            tab_m[(x, a)][w] = y
    max_emp_lip = 0.0
    table_exact_match = True
    for s, tdict in tab_m.items():
        v_arr = np.array(list(tdict.keys()))     # (7, 2)
        y_arr = np.array(list(tdict.values()))   # (7,)
        def eval_mcshane(W):
            # W: (M, 2)
            linf = np.max(np.abs(W[:, None, :] - v_arr[None, :, :]), axis=-1)  # (M, 7)
            return np.min(y_arr[None, :] + L_int * linf, axis=-1)
        if np.max(np.abs(eval_mcshane(v_arr) - y_arr)) > 1e-12:
            table_exact_match = False
        W1 = rng.uniform(-3.0, 3.0, size=(20000, 2))
        W2 = rng.uniform(-3.0, 3.0, size=(20000, 2))
        dW = np.max(np.abs(W1 - W2), axis=-1)
        mask_dw = dW > 1e-2
        df = np.abs(eval_mcshane(W1[mask_dw]) - eval_mcshane(W2[mask_dw]))
        max_emp_lip = max(max_emp_lip, float(np.max(df / dW[mask_dw])))
    assert table_exact_match and max_emp_lip <= L_int + 1e-10, (L_int, table_exact_match, max_emp_lip)
    mcshane_checks[f"L={L_int}"] = {
        "table_interpolation_exact": table_exact_match,
        "max_sampled_R2_secant": max_emp_lip,
    }

results["1E_threshold_and_mcshane"] = {
    "eq18_exact_critical_L_star": L_star_approx,
    "L_scan": scan_L,
    "mcshane_global_extension": mcshane_checks,
}
print(f"1E passed: threshold of Eq. (18) L_* = {L_star_approx:.6f}; sampled secants of the McShane extension stay below L")

with open("exp1_exact_and_bounds_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print("Saved exp1_exact_and_bounds_results.json")
