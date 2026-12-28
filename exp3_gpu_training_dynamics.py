"""Experiment 3: training runs with AdamW from random initialization.

The runs use float64 and a GPU when one is available. They compare trained
models with the bounds of Theorems 1-3.

  3A. Scalar two-predecessor sum (K = 3, n = 4, width-32 block of Eq. (20)).
      Eight weight-decay values and six seeds give 48 runs. For the final
      models and for snapshots along selected runs, 84 records in total, the
      script measures Delta_3, the visited-point secant gain Lambda_vis, the
      response to the reference pullback, and the response to Gaussian noise
      of equal RMS norm. It asserts the inequality of Theorem 1,
      sqrt(Delta_3) + response >= sqrt(1/15), and the bound of Eq. (17),
      Delta_3 >= Phi(Lambda_vis), on every record. Two controls without
      conflict are trained as well: the first-loop indicator and the
      initialization z^0 = 1/2 (Subsection 4.1).

  3B. Copying task (r in {2, 3}, width-16(r+1) block). The supervised prefix K
      runs over 1, ..., r+2 with ten seeds each on rings of length n = r+2.
      Each model is then unrolled to depth 15 on a ring of length 9 to compare
      with the threshold K_min = r + 1 of Theorem 3.

Results are written to exp3_gpu_training_dynamics_results.json.
"""
import json
import math
import time
from itertools import product
import torch
from torch import nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_dtype(torch.float64)
print(f"Experiment 3 on device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}), torch {torch.__version__}")


def signs(n):
    return list(product((-1, 1), repeat=n))


class Eq20LoopedTransformer(nn.Module):
    """
    Shared block of Eq. (20).
      - Input features (x_i, z_i, 1 - |z_i|) in R^{2p+1}, optionally followed by
        a first-loop indicator.
      - Fixed orthonormal zero-mean embedding channels A.
      - Four-head self-attention restricted to positions i and i-1, with one
        trainable predecessor bias per head, so that the constructions of
        Proposition 3 and Theorem 3 belong to the parameter space.
      - LayerNorm without affine parameters (eps = 1e-5) before attention,
        before the feed-forward layer, and before the readout.
      - Two-layer feed-forward network with exact GELU and hidden width
        2 * d_model; only the first layer has a bias.
      - Linear readout W_out without bias.
    """
    def __init__(self, p=1, extra_static_dim=0):
        super().__init__()
        self.p = p
        self.extra_static_dim = extra_static_dim
        self.d_model = 16 * (p + 1)
        self.n_heads = 4
        self.head_dim = self.d_model // self.n_heads
        in_dim = 2 * p + 1 + extra_static_dim

        # Orthonormal zero-mean basis for the input embedding.
        basis = (torch.eye(self.d_model)[::2] - torch.eye(self.d_model)[1::2]) / math.sqrt(2.0)
        self.register_buffer("A_embed", basis[:in_dim].clone())

        self.pre_ln = nn.LayerNorm(self.d_model, eps=1e-5, elementwise_affine=False)
        self.mid_ln = nn.LayerNorm(self.d_model, eps=1e-5, elementwise_affine=False)
        self.post_ln = nn.LayerNorm(self.d_model, eps=1e-5, elementwise_affine=False)

        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.prev_bias = nn.Parameter(torch.tensor([-math.log(3.0), math.log(3.0), 0.0, 0.0]))

        self.ff1 = nn.Linear(self.d_model, 2 * self.d_model, bias=True)
        self.gelu = nn.GELU(approximate="none")
        self.ff2 = nn.Linear(2 * self.d_model, self.d_model, bias=False)
        self.w_out = nn.Linear(self.d_model, p, bias=False)

    def forward_step(self, x_static, z_state, extra_feat=None):
        """
        x_static: (B, n)
        z_state:  (B, n) if p==1 else (B, n, p)
        extra_feat: optional (B, n, extra_static_dim)
        """
        if self.p == 1 and z_state.dim() == 2:
            z_in = z_state.unsqueeze(-1)
            squeeze_out = True
        else:
            z_in = z_state
            squeeze_out = False

        feats = [x_static.unsqueeze(-1), z_in, 1.0 - z_in.abs()]
        if extra_feat is not None:
            feats.append(extra_feat)
        phi = torch.cat(feats, dim=-1)  # (B, n, in_dim)
        h0 = phi @ self.A_embed         # (B, n, d_model)

        g = self.pre_ln(h0)
        g_prev = g.roll(1, dims=1)      # predecessor i-1

        B, n, D = g.shape
        H = self.n_heads
        hd = self.head_dim

        q_self = self.q_proj(g).view(B, n, H, hd)
        k_self = self.k_proj(g).view(B, n, H, hd)
        k_prev = self.k_proj(g_prev).view(B, n, H, hd)
        v_self = self.v_proj(g).view(B, n, H, hd)
        v_prev = self.v_proj(g_prev).view(B, n, H, hd)

        scale = 1.0 / math.sqrt(hd)
        logit_self = (q_self * k_self).sum(dim=-1) * scale                      # (B, n, H)
        logit_prev = (q_self * k_prev).sum(dim=-1) * scale + self.prev_bias     # (B, n, H)
        logits = torch.stack([logit_self, logit_prev], dim=-1)                  # (B, n, H, 2)
        weights = torch.softmax(logits, dim=-1)                                 # (B, n, H, 2)

        attn_heads = weights[..., 0:1] * v_self + weights[..., 1:2] * v_prev    # (B, n, H, hd)
        attn_out = self.out_proj(attn_heads.reshape(B, n, D))

        h = h0 + attn_out
        h_tilde = h + self.ff2(self.gelu(self.ff1(self.mid_ln(h))))
        z_new = self.w_out(self.post_ln(h_tilde))
        return z_new.squeeze(-1) if squeeze_out else z_new


def phi_exact(L_val):
    return 1.0 / (20.0 + 24.0 * L_val ** 2) + 1.0 / (60.0 + 24.0 * L_val ** 2)


@torch.no_grad()
def evaluate_scalar_sum_model(model, X, u_refs, Y_final, z0_val=0.0, use_clock=False):
    B, n = X.shape
    z_traj = [torch.full_like(X, z0_val)]
    lap_se = []
    for k in range(1, 4):
        ef = torch.full((B, n, 1), 1.0 if k == 1 else 0.0, device=X.device) if use_clock else None
        z_next = model.forward_step(X, z_traj[-1], extra_feat=ef)
        z_traj.append(z_next)
        lap_se.append(float((z_next - Y_final).square().mean().item()))
    R3 = sum(lap_se) / 3.0
    Delta3 = max(0.0, R3 - 1.0 / 3.0)

    # Visited-point secant gain Lambda_vis. It is defined only when the update
    # does not depend on the loop index.
    X_cpu = X.cpu()
    X_prev_cpu = X_cpu.roll(1, dims=1)
    visited = {(-1, -1): [], (-1, 1): [], (1, -1): [], (1, 1): []}
    for k in range(1, 4):
        zc = z_traj[k - 1].cpu()
        zp = zc.roll(1, dims=1)
        yn = z_traj[k].cpu()
        for bi in range(B):
            for ni in range(n):
                s_key = (int(X_cpu[bi, ni].item()), int(X_prev_cpu[bi, ni].item()))
                w_pt = (float(zc[bi, ni].item()), float(zp[bi, ni].item()))
                y_val = float(yn[bi, ni].item())
                visited[s_key].append((w_pt, y_val))

    lambda_vis = 0.0
    for s_key, pts in visited.items():
        # Points closer than 1e-13 are treated as one.
        uniq = []
        for w_pt, y_val in pts:
            if not any(max(abs(w_pt[0] - uw[0]), abs(w_pt[1] - uw[1])) < 1e-13 for uw, _ in uniq):
                uniq.append((w_pt, y_val))
        for idx1 in range(len(uniq)):
            for idx2 in range(idx1 + 1, len(uniq)):
                (w1, y1), (w2, y2) = uniq[idx1], uniq[idx2]
                dist = max(abs(w1[0] - w2[0]), abs(w1[1] - w2[1]))
                if dist > 1e-13:
                    sec = abs(y1 - y2) / dist
                    if sec > lambda_vis:
                        lambda_vis = sec

    # Response to the reference pullback of Theorem 1, xi = u^{T-1} - z^{T-1}.
    xi_sq = 0.0
    resp_sq = 0.0
    for T in (1, 2, 3):
        ef = torch.full((B, n, 1), 1.0 if T == 1 else 0.0, device=X.device) if use_clock else None
        xi_T = u_refs[T - 1] - z_traj[T - 1]
        out_u = model.forward_step(X, z_traj[T - 1] + xi_T, extra_feat=ef)
        xi_sq += float(xi_T.square().mean().item())
        resp_sq += float((out_u - z_traj[T]).square().mean().item())
    xi_rms = math.sqrt(xi_sq / 3.0)
    pullback_resp_rms = math.sqrt(resp_sq / 3.0)

    # Response to isotropic Gaussian noise of equal RMS norm (100 draws).
    if xi_rms > 1e-14:
        g_noise = torch.randn((100, 3, B, n), device=X.device)
        g_rms = g_noise.square().mean(dim=(1, 2, 3), keepdim=True).sqrt()
        g_noise = g_noise * (xi_rms / g_rms)
        g_resp_acc = 0.0
        for T in (1, 2, 3):
            ef = torch.full((100 * B, n, 1), 1.0 if T == 1 else 0.0, device=X.device) if use_clock else None
            X_rep = X.unsqueeze(0).expand(100, B, n).reshape(100 * B, n)
            z_base = z_traj[T - 1].unsqueeze(0).expand(100, B, n).reshape(100 * B, n)
            z_targ = z_traj[T].unsqueeze(0).expand(100, B, n).reshape(100 * B, n)
            out_g = model.forward_step(X_rep, z_base + g_noise[:, T - 1].reshape(100 * B, n), extra_feat=ef)
            g_resp_acc += float((out_g - z_targ).square().mean().item())
        gauss_resp_rms = math.sqrt(g_resp_acc / 3.0)
    else:
        gauss_resp_rms = 0.0

    # Mean |z_i^2| at positions where the two predecessors cancel (b = -a).
    a_pos = X.roll(1, dims=1)
    b_pos = X.roll(2, dims=1)
    cancel_mask = (b_pos == -a_pos)
    mean_cancel_residual = float(z_traj[2][cancel_mask].abs().mean().item())

    return {
        "R3": R3,
        "Delta3": Delta3,
        "sqrt_Delta3": math.sqrt(Delta3),
        "Lambda_vis": lambda_vis,
        "xi_ref_rms": xi_rms,
        "pullback_resp_rms": pullback_resp_rms,
        "gauss_matched_resp_rms": gauss_resp_rms,
        "thm1_sum": math.sqrt(Delta3) + pullback_resp_rms,
        "mean_lap2_cancel_residual": mean_cancel_residual,
    }


t0 = time.time()
results = {"device": str(device), "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"}

# ==============================================================================
# 3A. Scalar two-predecessor sum: training runs and controls
# ==============================================================================
n = 4
X_sum = torch.tensor(signs(n), dtype=torch.float64, device=device)
Y_sum = X_sum.roll(1, dims=1) + X_sum.roll(2, dims=1)
u_refs_z0 = [torch.zeros_like(X_sum), X_sum.roll(1, dims=1), Y_sum, Y_sum]
u_refs_half = [torch.full_like(X_sum, 0.5), X_sum.roll(1, dims=1), Y_sum, Y_sum]

pareto_snapshots = []
final_models_3a = []
sqrt_A3 = math.sqrt(1.0 / 15.0)

# Weight decay is varied to cover a range of gains and excess risks.
wd_list = [5e-1, 2e-1, 8e-2, 2e-2, 5e-3, 1e-3, 1e-4, 0.0]
for wd in wd_list:
    for seed in range(6):
        torch.manual_seed(1000 + seed)
        model = Eq20LoopedTransformer(p=1, extra_static_dim=0).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2500, eta_min=1e-5)

        for step in range(1, 2501):
            opt.zero_grad()
            z = torch.zeros_like(X_sum)
            loss = 0.0
            for _ in range(3):
                z = model.forward_step(X_sum, z)
                loss = loss + (z - Y_sum).square().mean()
            loss = loss / 3.0
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()

            if wd in (0.0, 1e-3, 2e-2) and seed in (0, 1) and step in (30, 80, 200, 500, 1200, 2500):
                ev = evaluate_scalar_sum_model(model, X_sum, u_refs_z0, Y_sum, z0_val=0.0, use_clock=False)
                ev.update({"wd": wd, "seed": seed, "step": step})
                pareto_snapshots.append(ev)

        ev_final = evaluate_scalar_sum_model(model, X_sum, u_refs_z0, Y_sum, z0_val=0.0, use_clock=False)
        ev_final.update({"wd": wd, "seed": seed, "step": 2500})
        final_models_3a.append(ev_final)

# Theorem 1 and Eq. (17) on all 84 evaluation records.
thm1_violations = 0
thm2_violations = 0
for rec in pareto_snapshots + final_models_3a:
    if rec["thm1_sum"] < sqrt_A3 - 1e-9:
        thm1_violations += 1
    # The lower bound of Eq. (17) holds for every L >= 0, including L < L_*.
    if rec["Delta3"] < phi_exact(rec["Lambda_vis"]) - 1e-9:
        thm2_violations += 1

assert thm1_violations == 0 and thm2_violations == 0, (thm1_violations, thm2_violations)
best_trained = min(final_models_3a, key=lambda r: r["Delta3"])
print(
    f"3A (z0=0, no indicator): no violation among {len(pareto_snapshots)+len(final_models_3a)} records. "
    f"Best trained Delta3={best_trained['Delta3']:.6e}, Lambda_vis={best_trained['Lambda_vis']:.2f}, "
    f"pullback_resp={best_trained['pullback_resp_rms']:.4f}, gauss_resp={best_trained['gauss_matched_resp_rms']:.4f}"
)

# Controls: (i) first-loop indicator, (ii) z^0 = 0.5.
controls_3a = {"first_lap_clock": [], "z0_half": []}
for seed in range(6):
    # Control (i): first-loop indicator.
    torch.manual_seed(2000 + seed)
    m_clk = Eq20LoopedTransformer(p=1, extra_static_dim=1).to(device)
    opt = torch.optim.AdamW(m_clk.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2000, eta_min=1e-6)
    for _ in range(2000):
        opt.zero_grad()
        z = torch.zeros_like(X_sum)
        loss = 0.0
        for k in range(1, 4):
            ef = torch.full((len(X_sum), n, 1), 1.0 if k == 1 else 0.0, device=device)
            z = m_clk.forward_step(X_sum, z, extra_feat=ef)
            loss = loss + (z - Y_sum).square().mean()
        (loss / 3.0).backward()
        opt.step()
        sched.step()
    ev_clk = evaluate_scalar_sum_model(m_clk, X_sum, u_refs_z0, Y_sum, z0_val=0.0, use_clock=True)
    controls_3a["first_lap_clock"].append(ev_clk)

    # Control (ii): z^0 = 0.5.
    torch.manual_seed(3000 + seed)
    m_half = Eq20LoopedTransformer(p=1, extra_static_dim=0).to(device)
    opt = torch.optim.AdamW(m_half.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2000, eta_min=1e-6)
    for _ in range(2000):
        opt.zero_grad()
        z = torch.full_like(X_sum, 0.5)
        loss = 0.0
        for _ in range(3):
            z = m_half.forward_step(X_sum, z)
            loss = loss + (z - Y_sum).square().mean()
        (loss / 3.0).backward()
        opt.step()
        sched.step()
    ev_half = evaluate_scalar_sum_model(m_half, X_sum, u_refs_half, Y_sum, z0_val=0.5, use_clock=False)
    controls_3a["z0_half"].append(ev_half)

min_clk_d3 = min(r["Delta3"] for r in controls_3a["first_lap_clock"])
min_half_d3 = min(r["Delta3"] for r in controls_3a["z0_half"])
best_half = min(controls_3a["z0_half"], key=lambda r: r["Delta3"])
print(
    f"3A controls: first-loop indicator min Delta3={min_clk_d3:.3e}; "
    f"z0=0.5 min Delta3={min_half_d3:.3e} with Lambda_vis={best_half['Lambda_vis']:.2f}"
)

results["3A_scalar_sum_gpu_training"] = {
    "thm1_violations": thm1_violations,
    "thm2_violations": thm2_violations,
    "total_evaluated_models": len(pareto_snapshots) + len(final_models_3a),
    "final_models": final_models_3a,
    "trajectory_snapshots": pareto_snapshots,
    "controls": controls_3a,
}

# ==============================================================================
# 3B. Copying task (r in {2, 3}): supervised prefix K against K_min = r + 1
# ==============================================================================
copy_sweep_results = {}
for r in (2, 3):
    n_tr = r + 2
    n_te = 9  # test ring length; 512 configurations not seen in training
    H_eval = 15

    X_tr = torch.tensor(signs(n_tr), dtype=torch.float64, device=device)
    Y_tr = torch.stack([X_tr.roll(j, dims=1) for j in range(1, r + 1)], dim=-1)

    X_te = torch.tensor(signs(n_te), dtype=torch.float64, device=device)
    Y_te = torch.stack([X_te.roll(j, dims=1) for j in range(1, r + 1)], dim=-1)

    r_res = {}
    for K in range(1, r + 3):
        B_K = sum(max(0, r - k) for k in range(1, K + 1)) / (r * K)
        seed_records = []
        for seed in range(10):
            torch.manual_seed(5000 + 100 * r + 10 * K + seed)
            model = Eq20LoopedTransformer(p=r, extra_static_dim=0).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-5)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2000, eta_min=1e-6)

            for _ in range(2000):
                opt.zero_grad()
                z = torch.zeros((len(X_tr), n_tr, r), device=device)
                loss = 0.0
                for _ in range(K):
                    z = model.forward_step(X_tr, z)
                    loss = loss + (z - Y_tr).square().mean()
                loss = loss / K
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()

            with torch.no_grad():
                # Excess training risk Delta_K.
                z = torch.zeros((len(X_tr), n_tr, r), device=device)
                tr_loss = 0.0
                for _ in range(K):
                    z = model.forward_step(X_tr, z)
                    tr_loss += float((z - Y_tr).square().mean().item())
                R_K_emp = tr_loss / K
                Delta_K_emp = max(0.0, R_K_emp - B_K)

                # Free rollout to depth 15 on the ring of length 9.
                z_te = torch.zeros((len(X_te), n_te, r), device=device)
                te_mse_by_lap = []
                for t in range(1, H_eval + 1):
                    z_te = model.forward_step(X_te, z_te)
                    te_mse_by_lap.append(float((z_te - Y_te).square().mean().item()))

                seed_records.append({
                    "seed": seed,
                    "Delta_K_train": Delta_K_emp,
                    "test_mse_lap_r": te_mse_by_lap[r - 1],
                    "test_mse_lap_r_plus_1": te_mse_by_lap[r],
                    "test_mse_lap_15": te_mse_by_lap[H_eval - 1],
                    "test_max_mse_laps_r_to_15": max(te_mse_by_lap[r - 1 :]),
                    "test_mse_trajectory": te_mse_by_lap,
                })

        mean_dK = sum(s["Delta_K_train"] for s in seed_records) / len(seed_records)
        mean_lap_rp1 = sum(s["test_mse_lap_r_plus_1"] for s in seed_records) / len(seed_records)
        mean_lap_15 = sum(s["test_mse_lap_15"] for s in seed_records) / len(seed_records)
        max_lap_15 = max(s["test_mse_lap_15"] for s in seed_records)
        success_hold_rate = sum(1 for s in seed_records if s["test_max_mse_laps_r_to_15"] < 1e-3) / len(seed_records)

        r_res[f"K={K}"] = {
            "B_K": B_K,
            "mean_Delta_K_train": mean_dK,
            "mean_test_mse_lap_r_plus_1": mean_lap_rp1,
            "mean_test_mse_lap_15": mean_lap_15,
            "worst_seed_test_mse_lap_15": max_lap_15,
            "hold_success_rate_up_to_H15": success_hold_rate,
            "seeds": seed_records,
        }
        print(
            f"3B Copy r={r}, K={K} (K_min={r+1}): train_DeltaK={mean_dK:.2e} | "
            f"test(n'={n_te}) MSE at loop {r+1}={mean_lap_rp1:.4e}, at loop 15={mean_lap_15:.4e} "
            f"(hold_rate={success_hold_rate*100:.0f}%)"
        )
    copy_sweep_results[f"r={r}"] = r_res

results["3B_copying_prefix_phase_transition"] = copy_sweep_results
results["elapsed_seconds"] = time.time() - t0

with open("exp3_gpu_training_dynamics_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"Saved exp3_gpu_training_dynamics_results.json in {results['elapsed_seconds']:.1f}s.")
