"""Experiment 2: constructed looped Transformers and one-step state perturbations.

All computations use float64 PyTorch on one CPU thread; no parameter is trained.

  2A. Table 1 for L in {4, 8, 16, 32, 64} on the width-32 block of Eq. (20),
      and the same risk on rings of length n in {4, 6, 8, 10}.
  2B. One-step responses of the constructed block to three perturbations:
        - the reference pullback xi = u^{T-1} - z^{T-1} used in Theorem 1;
        - the zero-pair reset on the event E discussed in Subsection 3.4;
        - isotropic Gaussian noise rescaled to the RMS norm of the pullback.
      As L grows, the pullback shrinks like 1/L while its response stays above
      sqrt(1/15) - sqrt(Delta_3); Gaussian noise of equal norm produces a
      response of order 1/L.
  2C. Copying task of Theorem 3 for r = 1, ..., 5: the holding block f_+ and the
      sign-flipping block f_- of width 16(r+1), unrolled to depth 20 on a
      longer ring.

Results are written to exp2_perturbation_and_network_results.json.
"""
import json
import math
from fractions import Fraction as Q
from itertools import product
import torch
from torch import nn

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)


def signs(n):
    return list(product((-1, 1), repeat=n))


def construction(L):
    def eta(x, a):
        return Q(1, 5 + 2 * (1 if x == a == 1 else 3) * L ** 2)

    def first(x, a):
        return a * (1 - eta(x, a))

    def second(x, a, b):
        if b == a:
            return Q(2 * a)
        j = 0 if x == a else (3 if x == -1 else 1)
        return a * Q(2 * j * L, 5 + 2 * j * L ** 2)

    tab = {}
    for x, a, b, c in signs(4):
        third = 4 * a * eta(x, a) if (b == -a and c == a) else Q(a + b)
        for z, p, y in [
            (Q(0), Q(0), first(x, a)),
            (first(x, a), first(a, b), second(x, a, b)),
            (second(x, a, b), second(a, b, c), third),
        ]:
            assert tab.setdefault((x, a, z, p), y) == y
    return tab


@torch.no_grad()
def build_scalar_sum_transformer(L):
    tab = construction(L)
    dim = 32
    basis = (torch.eye(dim)[::2] - torch.eye(dim)[1::2]) / math.sqrt(2.0)
    A, B, E = basis[:3], basis[3:6], basis[6]
    pre = nn.LayerNorm(dim)
    mid = nn.LayerNorm(dim)
    post = nn.LayerNorm(dim)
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

    x, a, z, p = torch.tensor([[float(w) for w in k] for k in tab]).T
    H = embed(x, z) + (pre(embed(a, p)) @ A.T) @ B
    Y = torch.tensor([float(w) for w in tab.values()])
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
    ff[2].weight[:, :N].copy_(E[:, None] * (coeff / c))
    table_err = float(((post(H + ff(mid(H))) @ E) - Y).abs().max().item())
    cond_M = float(torch.linalg.cond(M).item())

    def make_mask(batch_size, n):
        mask = torch.full((4, n, n), float("-inf"))
        ii = torch.arange(n)
        mask[:, ii, ii] = 0.0
        mask[:, ii, (ii - 1) % n] = torch.tensor([-math.log(3.0), math.log(3.0), 0.0, 0.0])[:, None]
        return mask.repeat(batch_size, 1, 1)

    def forward_step(X_batch, z_batch, mask):
        raw = embed(X_batch, z_batch)
        g = pre(raw)
        h = raw + attn(g, g, g, attn_mask=mask, need_weights=False)[0]
        return post(h + ff(mid(h))) @ E

    meta = {
        "rows": N,
        "proj_idx": int(idx),
        "gap": float(margin),
        "scale_c": float(c),
        "cond_M": cond_M,
        "table_max_err": table_err,
    }
    return tab, forward_step, make_mask, meta


results = {"torch_version": torch.__version__}

# ==============================================================================
# 2A and 2B: Table 1, ring-length invariance, and perturbation responses
# ==============================================================================
table1_rows = []
perturbation_rows = []
ring_invariance = {}

sqrt_A3 = math.sqrt(1.0 / 15.0)
rng_gen = torch.Generator().manual_seed(20261227)

for L in [4, 8, 16, 32, 64]:
    tab, forward_step, make_mask, meta = build_scalar_sum_transformer(L)
    phi_q = Q(1, 20 + 24 * L ** 2) + Q(1, 60 + 24 * L ** 2)
    phi_f = float(phi_q)

    n = 4
    cfgs = signs(n)
    X = torch.tensor(cfgs, dtype=torch.float64)  # (16, 4)
    mask = make_mask(len(X), n)
    Y_final = X.roll(1, dims=1) + X.roll(2, dims=1)
    u_refs = [
        torch.zeros_like(X),               # u^0
        X.roll(1, dims=1),                 # u^1
        Y_final,                           # u^2
        Y_final,                           # u^3
    ]

    z_traj = [torch.zeros_like(X)]
    exact_state = [[Q(0)] * n for _ in cfgs]
    step_errs = []
    lap_losses = []

    for k in range(1, 4):
        z_next = forward_step(X, z_traj[-1], mask)
        z_traj.append(z_next)
        exact_state = [
            [tab[X0[t], X0[(t - 1) % n], w[t], w[(t - 1) % n]] for t in range(n)]
            for X0, w in zip(cfgs, exact_state)
        ]
        target_exact = torch.tensor([[float(b) for b in w] for w in exact_state], dtype=torch.float64)
        step_errs.append(float((z_next - target_exact).abs().max().item()))
        lap_losses.append(float((z_next - Y_final).square().mean().item()))

    R3_net = sum(lap_losses) / 3.0
    Delta3_net = R3_net - (1.0 / 3.0)
    risk_err = R3_net - float(phi_q + Q(1, 3))

    table1_rows.append({
        "L": L,
        "exact_Delta3_fraction": f"{phi_q.numerator}/{phi_q.denominator}",
        "exact_Delta3_float": phi_f,
        "L2_Delta3": float(L * L * phi_q),
        "network_max_traj_dev": max(step_errs),
        "step_max_devs": step_errs,
        "risk_error": risk_err,
        **meta,
    })

    # Ring lengths n in {4, 6, 8, 10} for L = 8 and L = 16.
    if L in (8, 16):
        inv_L = {}
        for n_ring in (4, 6, 8, 10):
            X_r = torch.tensor(signs(n_ring), dtype=torch.float64)
            m_r = make_mask(len(X_r), n_ring)
            Y_r = X_r.roll(1, dims=1) + X_r.roll(2, dims=1)
            z_r = torch.zeros_like(X_r)
            losses_r = []
            for _ in range(3):
                z_r = forward_step(X_r, z_r, m_r)
                losses_r.append(float((z_r - Y_r).square().mean().item()))
            R3_r = sum(losses_r) / 3.0
            inv_L[f"n={n_ring}"] = {
                "R3": R3_r,
                "Delta3": R3_r - 1.0 / 3.0,
                "abs_diff_from_theory": abs(R3_r - float(phi_q + Q(1, 3))),
            }
        ring_invariance[f"L={L}"] = inv_L

    # 2B. Perturbation responses on n = 4.
    # (1) Reference pullback of Theorem 1: xi_{T-1} = u^{T-1} - z^{T-1}, T = 1, 2, 3.
    xi_sq_laps = []
    resp_sq_laps = []
    dk_sq_laps = []
    for T in (1, 2, 3):
        xi_T = u_refs[T - 1] - z_traj[T - 1]
        z_perturbed_out = forward_step(X, z_traj[T - 1] + xi_T, mask)
        xi_sq_laps.append(float(xi_T.square().mean().item()))
        resp_sq_laps.append(float((z_perturbed_out - z_traj[T]).square().mean().item()))
        dk_sq_laps.append(float((z_perturbed_out - u_refs[T]).square().mean().item()))

    xi_ref_rms = math.sqrt(sum(xi_sq_laps) / 3.0)
    resp_ref_rms = math.sqrt(sum(resp_sq_laps) / 3.0)
    D3_rms = math.sqrt(sum(dk_sq_laps) / 3.0)
    thm1_rhs = math.sqrt(max(0.0, Delta3_net)) + resp_ref_rms
    thm1_lb_for_omega = sqrt_A3 - math.sqrt(max(0.0, Delta3_net))

    # (2) Zero-pair reset before loop 3 (Subsection 3.4). The event E holds at
    # position i when x_{i-2} = -x_{i-1} and x_{i-3} = x_{i-1}.
    a_pos = X.roll(1, dims=1)
    b_pos = X.roll(2, dims=1)
    c_pos = X.roll(3, dims=1)
    event_E_mask = (b_pos == -a_pos) & (c_pos == a_pos)  # (16, 4); one quarter of the entries are True
    assert float(event_E_mask.to(torch.float64).mean().item()) == 0.25

    # Set to zero the entries of z^2 that are cancellation residuals (|z^2| < 1).
    z2_reset = z_traj[2].clone()
    small_mask = z2_reset.abs() < 1.0
    reset_delta_linf = float((z2_reset[small_mask]).abs().max().item())
    z2_reset[small_mask] = 0.0
    z3_after_reset = forward_step(X, z2_reset, mask)
    jump_on_E = (z3_after_reset - z_traj[3]).abs()[event_E_mask]
    min_jump_on_E = float(jump_on_E.min().item())
    mean_jump_on_E = float(jump_on_E.mean().item())
    theory_min_jump_E = 1.0 - 5.0 / (5.0 + 2.0 * L * L)

    # (3) Isotropic Gaussian noise rescaled to the RMS norm xi_ref_rms.
    gauss_resps = []
    for _ in range(500):
        # One draw covers all loops, configurations and positions.
        raw_noise = torch.randn((3, len(X), n), generator=rng_gen)
        raw_rms = math.sqrt(float(raw_noise.square().mean().item()))
        scaled_noise = raw_noise * (xi_ref_rms / raw_rms)
        sq_acc = 0.0
        for T in (1, 2, 3):
            out_g = forward_step(X, z_traj[T - 1] + scaled_noise[T - 1], mask)
            sq_acc += float((out_g - z_traj[T]).square().mean().item())
        gauss_resps.append(math.sqrt(sq_acc / 3.0))
    gauss_resps_sorted = sorted(gauss_resps)

    # The same two perturbations applied to the McShane extension of Eq. (19),
    # whose global Lipschitz constant equals L.
    mc_tab_by_s = {(-1, -1): [], (-1, 1): [], (1, -1): [], (1, 1): []}
    for (sx, sa, sz, sp), sy in tab.items():
        mc_tab_by_s[(int(sx), int(sa))].append((float(sz), float(sp), float(sy)))

    def forward_mcshane(X_b, z_b):
        B_sz, n_sz = X_b.shape
        out = torch.empty_like(z_b)
        z_prev = z_b.roll(1, dims=1)
        X_prev = X_b.roll(1, dims=1)
        for bi in range(B_sz):
            for ni in range(n_sz):
                s_key = (int(X_b[bi, ni].item()), int(X_prev[bi, ni].item()))
                w0 = float(z_b[bi, ni].item())
                w1 = float(z_prev[bi, ni].item())
                best = float("inf")
                for v0, v1, vy in mc_tab_by_s[s_key]:
                    val = vy + L * max(abs(w0 - v0), abs(w1 - v1))
                    if val < best:
                        best = val
                out[bi, ni] = best
        return out

    mc_resp_sq = 0.0
    for T in (1, 2, 3):
        xi_T = u_refs[T - 1] - z_traj[T - 1]
        mc_out = forward_mcshane(X, z_traj[T - 1] + xi_T)
        mc_resp_sq += float((mc_out - z_traj[T]).square().mean().item())
    mc_pullback_rms = math.sqrt(mc_resp_sq / 3.0)

    mc_gauss_resps = []
    for _ in range(200):
        raw_noise = torch.randn((3, len(X), n), generator=rng_gen)
        raw_rms = math.sqrt(float(raw_noise.square().mean().item()))
        scaled_noise = raw_noise * (xi_ref_rms / raw_rms)
        sq_acc = 0.0
        for T in (1, 2, 3):
            out_g = forward_mcshane(X, z_traj[T - 1] + scaled_noise[T - 1])
            sq_acc += float((out_g - z_traj[T]).square().mean().item())
        mc_gauss_resps.append(math.sqrt(sq_acc / 3.0))

    perturbation_rows.append({
        "L": L,
        "sqrt_Delta3": math.sqrt(phi_f),
        "xi_ref_rms": xi_ref_rms,
        "sqrt_A3": sqrt_A3,
        "D3_rms": D3_rms,
        "thm1_omega_lower_bound": thm1_lb_for_omega,
        "directed_pullback_response_rms": resp_ref_rms,
        "directed_effective_gain": resp_ref_rms / xi_ref_rms,
        "matched_gaussian_mean_response_rms": sum(gauss_resps) / len(gauss_resps),
        "matched_gaussian_p99_response_rms": gauss_resps_sorted[int(0.99 * len(gauss_resps))],
        "mcshane_pullback_response_rms": mc_pullback_rms,
        "mcshane_gaussian_mean_response_rms": sum(mc_gauss_resps) / len(mc_gauss_resps),
        "event_E_reset_max_input_change": reset_delta_linf,
        "event_E_min_output_jump": min_jump_on_E,
        "event_E_mean_output_jump": mean_jump_on_E,
        "event_E_theory_min_jump": theory_min_jump_E,
    })
    print(
        f"L={L:2d} | sqrt(Delta3)={math.sqrt(phi_f):.5f} | pullback_resp={resp_ref_rms:.5f} "
        f"(LB={thm1_lb_for_omega:.5f}) | gauss_resp={sum(gauss_resps)/len(gauss_resps):.5f} "
        f"| E_jump_min={min_jump_on_E:.5f} (theory={theory_min_jump_E:.5f})"
    )

results["2A_table1_extended"] = table1_rows
results["2A_ring_length_invariance"] = ring_invariance
results["2B_perturbation_sensitivity"] = perturbation_rows

# ==============================================================================
# 2C: copying task of Theorem 3, depth 20 on a longer ring
# ==============================================================================
SIGNS = (-1, 1)


@torch.no_grad()
def verify_copying_extrapolation(r, bad, n_test, H_max):
    d, m = 16 * (r + 1), 2 * r + 1
    basis = (torch.eye(d)[::2] - torch.eye(d)[1::2]) / math.sqrt(2.0)
    a, b, out = basis[:m], basis[m : 2 * m], basis[2 * m : 2 * m + 2 * r]
    pre = nn.LayerNorm(d)
    attn = nn.MultiheadAttention(d, 4, bias=False, batch_first=True).eval()
    ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d, bias=False))
    post = nn.LayerNorm(d)
    attn.in_proj_weight.zero_()
    attn.out_proj.weight.zero_()
    for j, factor in enumerate((-0.5, 1.5)):
        ix = j * (d // 4)
        attn.in_proj_weight[2 * d + ix : 2 * d + ix + m].copy_(a * math.sqrt((r + 1) / d + pre.eps))
        attn.out_proj.weight[:, ix : ix + m].copy_(factor * b.T)
    ff[1].weight.zero_()
    ff[1].bias.zero_()
    ff[3].weight.zero_()
    h2 = 2.0 * math.erf(math.sqrt(2.0))
    channel = 0

    def add(vector, shift, dest, coeff):
        nonlocal channel
        ff[1].weight[channel].copy_(vector * math.sqrt(2.0 * (r + 1) / d + ff[0].eps))
        ff[1].bias[channel] = shift
        ff[3].weight[:, channel].copy_(coeff * dest)
        channel += 1

    def copy_linear(src, dest):
        add(src, 0.0, dest, 1.0)
        add(-src, 0.0, dest, -1.0)

    for j in range(r):
        copy_linear(b[j], out[j])
        if j:
            copy_linear(b[r + j], out[r + j])
        if bad:
            for s in SIGNS:
                for t in SIGNS:
                    add(t * (b[j] - s * b[-1]), t * s, out[j], -2.0 * s / h2)

    inputs = torch.tensor(list(product(SIGNS, repeat=n_test)), dtype=torch.float64)
    Y_target = torch.stack([inputs.roll(j, dims=1) for j in range(1, r + 1)], dim=-1)
    z = torch.zeros(len(inputs), n_test, r)
    mask = torch.full((4, n_test, n_test), float("-inf"))
    ij = torch.arange(n_test)
    mask[:, ij, ij] = 0.0
    mask[:, ij, (ij - 1) % n_test] = torch.tensor([-math.log(3.0), math.log(3.0), 0.0, 0.0])[:, None]
    mask = mask.repeat(len(inputs), 1, 1)

    mse_by_step = []
    max_dev_from_discrete_rule = 0.0
    z_disc = torch.zeros_like(z)
    for step in range(1, H_max + 1):
        h = torch.cat((inputs[..., None], z, 1.0 - z.abs()), dim=-1) @ a
        q = pre(h)
        h = h + attn(q, q, q, attn_mask=mask, need_weights=False)[0]
        h = h + ff(h)
        z = (post(h) @ out[:r].T) * math.sqrt((3.0 * r + 2.0) / d + post.eps)

        # Exact rule f_+ or f_- for comparison.
        psi = torch.cat((inputs.roll(1, dims=1)[..., None], z_disc.roll(1, dims=1)[..., :-1]), dim=-1)
        omega = z_disc.roll(1, dims=1)[..., -1:].abs()
        z_disc = psi if not bad else (1.0 - 2.0 * omega) * psi

        max_dev_from_discrete_rule = max(max_dev_from_discrete_rule, float((z - z_disc).abs().max().item()))
        mse_by_step.append(float((z - Y_target).square().mean().item()))
    return mse_by_step, max_dev_from_discrete_rule


copy_results = {}
for r in (1, 2, 3, 4, 5):
    n_te = max(r + 3, 9)  # at most 512 configurations, enumerated exhaustively
    mse_hold, dev_hold = verify_copying_extrapolation(r, False, n_te, 20)
    mse_flip, dev_flip = verify_copying_extrapolation(r, True, n_te, 20)
    assert dev_hold < 1e-12 and dev_flip < 1e-12
    assert max(mse_hold[r - 1 :]) < 1e-24  # zero error from loop r to loop 20
    assert abs(mse_flip[r] - 4.0) < 1e-12  # sign reversal at loop r+1 gives MSE = 4
    copy_results[f"r={r}"] = {
        "n_test": n_te,
        "H_max": 20,
        "hold_max_dev_from_rule": dev_hold,
        "flip_max_dev_from_rule": dev_flip,
        "hold_mse_laps_1_to_10": mse_hold[:10],
        "flip_mse_laps_1_to_10": mse_flip[:10],
        "hold_mse_lap_20": mse_hold[19],
    }
    print(f"Copy r={r} (n'={n_te}, H=20): hold_dev={dev_hold:.3e}, flip_dev={dev_flip:.3e}, flip MSE at loop {r+1}={mse_flip[r]:.4f}")

results["2C_copying_depth_extrapolation"] = copy_results

with open("exp2_perturbation_and_network_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print("Saved exp2_perturbation_and_network_results.json")
