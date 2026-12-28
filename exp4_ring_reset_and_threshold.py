"""Experiment 4: threshold L_*, initial states, and the whole-ring reset perturbation.

  4A. The cubic 3 L (L - 1)^2 = 5 and its real root L_* = 1.92941823..., with
      exact rational checks of the table of Eq. (18) just below and just above
      the root, and at L = 2, where Delta_3 = 17/1131.
  4B. Remark 2: A_4(z^0) >= 1/12 for constant initial states. Exact values are
      1/12 for z^0 in {0, 1/2}, 41/252 for z^0 = +-1, and 11/60 for z^0 = +-2.
  4C. Remark 1: the reset perturbation supported on the coordinates {i, i-1}
      with E_i true. Its RMS norm stays below sqrt(Delta_3). The script
      measures the one-step response for L in {2, 4, 8, 16, 32, 64} on the
      width-32 block of Proposition 3 and on the McShane extension of
      Eq. (19), compares it with the lower bound that tends to 1/sqrt(12),
      and reports the 10%, 50% and 90% quantiles of the response to 256
      random directions of equal norm.

Results are written to exp4_ring_reset_and_threshold_results.json.
"""
import json
import math
from fractions import Fraction as Q
from itertools import product, combinations
from collections import defaultdict
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)


def signs(n):
    return list(product((-1, 1), repeat=n))


def qmean(vals):
    vals = list(vals)
    return sum(vals, Q(0)) / len(vals)


results = {}

# ==============================================================================
# 4A. Cubic threshold 3*L*(L-1)^2 = 5 and the case L = 2
# ==============================================================================
# Real root of 3*L^3 - 6*L^2 + 3*L - 5 = 0, refined by Newton steps.
roots = np.roots([3.0, -6.0, 3.0, -5.0])
real_roots = [float(r.real) for r in roots if abs(r.imag) < 1e-12]
assert len(real_roots) == 1
L_star = real_roots[0]
for _ in range(5):
    L_star -= (3.0 * L_star * (L_star - 1.0) ** 2 - 5.0) / (9.0 * L_star ** 2 - 12.0 * L_star + 3.0)
assert abs(3.0 * L_star * (L_star - 1.0) ** 2 - 5.0) < 1e-14

# Rational checks at L = 19294/10000 (below L_*), L = 19295/10000 and L = 2 (above).
def check_eq18_table(L_q):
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
        for w, y in [
            ((Q(0), Q(0)), first(x, a)),
            ((first(x, a), first(a, b)), second(x, a, b)),
            ((second(x, a, b), second(a, b, c)), third),
        ]:
            assert tab[x, a].setdefault(w, y) == y
    gain = max(
        abs(f - g) / max(abs(u[0] - v[0]), abs(u[1] - v[1]))
        for t in tab.values()
        for (u, f), (v, g) in combinations(t.items(), 2)
    )
    errors = []
    for X in signs(4):
        z = [Q(0)] * 4
        for _ in (1, 2, 3):
            z = [tab[X[i], X[i - 1]][z[i], z[i - 1]] for i in range(4)]
            errors.extend((z[i] - X[i - 1] - X[i - 2]) ** 2 for i in range(4))
    gap = qmean(errors) - Q(1, 3)
    phi = Q(1, 20 + 24 * L_q ** 2) + Q(1, 60 + 24 * L_q ** 2)
    assert gap == phi
    return gain, gap, tab

gain_below, _, _ = check_eq18_table(Q(19294, 10000))
gain_above, _, _ = check_eq18_table(Q(19295, 10000))
gain_L2, gap_L2, _ = check_eq18_table(Q(2, 1))
assert gain_below > Q(19294, 10000)
assert gain_above == Q(19295, 10000)
assert gain_L2 == Q(2, 1) and gap_L2 == Q(17, 1131)

results["4A_cubic_threshold"] = {
    "cubic_equation": "3 * L * (L - 1)^2 = 5",
    "L_star_exact_real_root": L_star,
    "below_1.9294_gain_exceeds_L": float(gain_below) > 1.9294,
    "above_1.9295_gain_equals_L": gain_above == Q(19295, 10000),
    "L2_exact_Delta3_fraction": f"{gap_L2.numerator}/{gap_L2.denominator}",
    "L2_exact_Delta3_float": float(gap_L2),
    "L2_scaled_L2_Delta3": float(4 * gap_L2),
}
print(f"4A passed: L_* = {L_star:.12f}, L=2 exact Delta_3 = {gap_L2} = {float(gap_L2):.8f}")

# ==============================================================================
# 4B. Remark 2: A_4 for constant initial states (three-predecessor sum, n = 5)
# ==============================================================================
expected_A4 = {
    "0": Q(1, 12),
    "1/2": Q(1, 12),
    "1": Q(41, 252),
    "-1": Q(41, 252),
    "2": Q(11, 60),
    "-2": Q(11, 60),
}
res_4b = {}
n5_cfgs = signs(5)
for label, h_val in [("0", Q(0)), ("1/2", Q(1, 2)), ("1", Q(1)), ("-1", Q(-1)), ("2", Q(2)), ("-2", Q(-2))]:
    by_c = defaultdict(list)
    recs = []
    for X in n5_cfgs:
        u0 = [h_val] * 5
        u1 = [Q(X[(i - 1) % 5]) for i in range(5)]
        u2 = [Q(X[(i - 1) % 5] + X[(i - 2) % 5]) for i in range(5)]
        u3 = [Q(X[(i - 1) % 5] + X[(i - 2) % 5] + X[(i - 3) % 5]) for i in range(5)]
        u_seq = [u0, u1, u2, u3, u3]
        for k in range(1, 5):
            for i in range(5):
                c = (X[i], X[(i - 1) % 5], u_seq[k - 1][i], u_seq[k - 1][(i - 1) % 5])
                by_c[c].append(u_seq[k][i])
                recs.append((c, u_seq[k][i]))
    mc = {c: qmean(us) for c, us in by_c.items()}
    a4 = sum((u - mc[c]) ** 2 for c, u in recs) / len(recs)
    assert a4 == expected_A4[label] and a4 >= Q(1, 12)
    res_4b[f"z0={label}"] = {"exact_fraction": f"{a4.numerator}/{a4.denominator}", "float": float(a4)}
results["4B_remark1_initial_states"] = res_4b
print("4B passed:", {k: v["exact_fraction"] for k, v in res_4b.items()})

# ==============================================================================
# 4C. Whole-ring reset perturbation and random directions of equal norm
# ==============================================================================
@torch.no_grad()
def build_net_and_mcshane(L):
    _, _, tab_by_s = check_eq18_table(Q(L))
    full_tab = {}
    for (sx, sa), d_s in tab_by_s.items():
        for (wz, wp), wy in d_s.items():
            full_tab[(sx, sa, wz, wp)] = wy

    dim = 32
    basis = (torch.eye(dim)[::2] - torch.eye(dim)[1::2]) / math.sqrt(2.0)
    A, B, E_vec = basis[:3], basis[3:6], basis[6]
    pre, mid, post = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
    attn = nn.MultiheadAttention(dim, 4, bias=False, batch_first=True).eval()
    attn.in_proj_weight.zero_()
    attn.out_proj.weight.zero_()
    for j, w in enumerate((-0.5, 1.5)):
        q = j * 8
        attn.in_proj_weight[2 * dim + q : 2 * dim + q + 3].copy_(A)
        attn.out_proj.weight[:, q : q + 3].copy_(w * B.T)
    ff = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim, bias=False))
    for t in ff.parameters():
        t.zero_()

    def embed(x, z):
        return torch.stack((x, z, 1.0 - z.abs()), -1) @ A

    x, a, z, p = torch.tensor([[float(w) for w in k] for k in full_tab]).T
    H = embed(x, z) + (pre(embed(a, p)) @ A.T) @ B
    Y = torch.tensor([float(w) for w in full_tab.values()])
    N = len(Y)
    W = Y * torch.sqrt((H.square().sum(dim=1) + dim * post.eps) / (dim - Y.square()))

    gen = torch.Generator().manual_seed(123)
    V = torch.randn((4096, 6), generator=gen)
    V = (V / V.norm(dim=1, keepdim=True)) @ basis[:6]
    R = (mid(H) @ V.T).sort(dim=0).values
    margin, idx = R.diff(dim=0).amin(dim=0).max(dim=0)
    v = V[idx]
    xi = R[:, idx]
    threshold = torch.cat((xi[:1] - margin, xi[:-1] + xi.diff() / 4.0))
    c = 32.0 / margin
    ff[0].weight[:N].copy_(c * v)
    ff[0].bias[:N].copy_(-c * threshold)
    M = ff[:2](mid(H))[:, :N] / c
    coeff = torch.linalg.solve(M, W)
    ff[2].weight[:, :N].copy_(E_vec[:, None] * (coeff / c))

    mask = torch.full((4, 4, 4), float("-inf"))
    ii = torch.arange(4)
    mask[:, ii, ii] = 0.0
    mask[:, ii, (ii - 1) % 4] = torch.tensor([-math.log(3.0), math.log(3.0), 0.0, 0.0])[:, None]
    mask16 = mask.repeat(16, 1, 1)

    def net_step(X_b, z_b):
        m_b = mask16 if len(X_b) == 16 else mask.repeat(len(X_b), 1, 1)
        raw = embed(X_b, z_b)
        g = pre(raw)
        h = raw + attn(g, g, g, attn_mask=m_b, need_weights=False)[0]
        return post(h + ff(mid(h))) @ E_vec

    mc_s = {s: [(float(wz), float(wp), float(wy)) for (wz, wp), wy in d_s.items()] for s, d_s in tab_by_s.items()}

    def mcshane_step(X_b, z_b):
        out = torch.empty_like(z_b)
        zp = z_b.roll(1, dims=1)
        xp = X_b.roll(1, dims=1)
        for bi in range(len(X_b)):
            for ni in range(X_b.shape[1]):
                sk = (int(X_b[bi, ni].item()), int(xp[bi, ni].item()))
                w0, w1 = float(z_b[bi, ni].item()), float(zp[bi, ni].item())
                out[bi, ni] = min(vy + L * max(abs(w0 - v0), abs(w1 - v1)) for v0, v1, vy in mc_s[sk])
        return out

    return net_step, mcshane_step, float(torch.linalg.cond(M).item())


X4 = torch.tensor(signs(4), dtype=torch.float64)
Y4 = X4.roll(1, dims=1) + X4.roll(2, dims=1)
a4_p, b4_p, c4_p = X4.roll(1, dims=1), X4.roll(2, dims=1), X4.roll(3, dims=1)
E_pos = (b4_p == -a4_p) & (c4_p == a4_p)  # (16, 4)
# J(X): union of the coordinates {i, i-1} over all i at which E_i holds.
J_union = E_pos | E_pos.roll(-1, dims=1)

res_4c = []
gen_sph = torch.Generator().manual_seed(202612)

for L in [2, 4, 8, 16, 32, 64]:
    net_step, mc_step, cond_M = build_net_and_mcshane(L)
    phi_f = 1.0 / (20.0 + 24.0 * L * L) + 1.0 / (60.0 + 24.0 * L * L)

    # Three-loop rollout and its largest deviation from the table of Eq. (18).
    z0 = torch.zeros_like(X4)
    z1 = net_step(X4, z0)
    z2 = net_step(X4, z1)
    z3 = net_step(X4, z2)
    _, _, tab_q = check_eq18_table(Q(L))
    cfgs4 = signs(4)
    ex_st = [[Q(0)] * 4 for _ in cfgs4]
    max_traj_dev = 0.0
    for z_num in (z1, z2, z3):
        ex_st = [[tab_q[X0[t], X0[t - 1]][w[t], w[t - 1]] for t in range(4)] for X0, w in zip(cfgs4, ex_st)]
        t_ex = torch.tensor([[float(b) for b in w] for w in ex_st], dtype=torch.float64)
        max_traj_dev = max(max_traj_dev, float((z_num - t_ex).abs().max().item()))
    R3_emp = float(((z1 - Y4).square().mean() + (z2 - Y4).square().mean() + (z3 - Y4).square().mean()).item() / 3.0)

    # Reset perturbation on J(X), applied before loop 3 only, so the RMS norm
    # over the three loops carries the factor 1/3.
    xi_reset_T3 = torch.where(J_union, -z2, torch.zeros_like(z2))
    xi_reset_rms = math.sqrt(float(xi_reset_T3.square().mean().item()) / 3.0)
    assert xi_reset_rms <= math.sqrt(phi_f) + 1e-12

    net_out_reset = net_step(X4, z2 + xi_reset_T3)
    mc_out_reset = mc_step(X4, z2 + xi_reset_T3)
    net_reset_resp_rms = math.sqrt(float((net_out_reset - z3).square().mean().item()) / 3.0)
    mc_reset_resp_rms = math.sqrt(float((mc_out_reset - z3).square().mean().item()) / 3.0)

    d1 = 2.0 * L / (5.0 + 2.0 * L * L)
    d3 = 6.0 * L / (5.0 + 6.0 * L * L)
    theory_reset_lb = L * math.sqrt((d1 ** 2 + 3.0 * d3 ** 2) / 48.0)

    # 256 random directions in R^{16 x 4}, applied before loop 3 and rescaled
    # to the Frobenius norm of the reset perturbation.
    target_t3_fro = float(xi_reset_T3.norm().item())
    rand_net_resps = []
    rand_mc_resps = []
    for _ in range(256):
        g_dir = torch.randn(z2.shape, dtype=z2.dtype, generator=gen_sph)
        g_dir = g_dir * (target_t3_fro / g_dir.norm())
        out_rn = net_step(X4, z2 + g_dir)
        rand_net_resps.append(math.sqrt(float((out_rn - z3).square().mean().item()) / 3.0))
        out_rm = mc_step(X4, z2 + g_dir)
        rand_mc_resps.append(math.sqrt(float((out_rm - z3).square().mean().item()) / 3.0))

    rand_net_resps.sort()
    rand_mc_resps.sort()

    rec = {
        "L": L,
        "cond_M": cond_M,
        "network_max_traj_dev": max_traj_dev,
        "R3_risk_err": abs(R3_emp - (1.0 / 3.0 + phi_f)),
        "sqrt_Delta3": math.sqrt(phi_f),
        "xi_reset_rms": xi_reset_rms,
        "theory_reset_lb": theory_reset_lb,
        "asymptotic_1_over_sqrt12": 1.0 / math.sqrt(12.0),
        "net_reset_resp_rms": net_reset_resp_rms,
        "mcshane_reset_resp_rms": mc_reset_resp_rms,
        "net_equal_norm_rand_q10_q50_q90": [
            rand_net_resps[int(0.10 * 256)],
            rand_net_resps[int(0.50 * 256)],
            rand_net_resps[int(0.90 * 256)],
        ],
        "mcshane_equal_norm_rand_q10_q50_q90": [
            rand_mc_resps[int(0.10 * 256)],
            rand_mc_resps[int(0.50 * 256)],
            rand_mc_resps[int(0.90 * 256)],
        ],
    }
    assert net_reset_resp_rms >= theory_reset_lb - 1e-9
    assert mc_reset_resp_rms >= theory_reset_lb - 1e-9
    res_4c.append(rec)
    print(
        f"4C L={L:2d} | xi_rms={xi_reset_rms:.5f} <= sqrt(Delta3)={math.sqrt(phi_f):.5f} | "
        f"reset_resp(net={net_reset_resp_rms:.5f}, mc={mc_reset_resp_rms:.5f}, LB={theory_reset_lb:.5f}) | "
        f"mc_rand_q50={rec['mcshane_equal_norm_rand_q10_q50_q90'][1]:.5f}"
    )

results["4C_whole_ring_reset_vs_random"] = res_4c

with open("exp4_ring_reset_and_threshold_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print("Saved exp4_ring_reset_and_threshold_results.json")
