"""Experiment 5: conflict-free variants of the sum task and a same-length copying test.

  5A. Scalar two-predecessor sum (K = 3, n = 4, width 32). Four variants are
      trained with one protocol, the one of Experiment 3A: AdamW, 2500 steps,
      cosine schedule, gradient clipping at 5, eight weight-decay values and
      six seeds (48 runs per variant).
        baseline        context (11), z^0 = 0                      A_3 = 1/15
        indicator       first-loop indicator added to the context   A_3 = 0
        z0_half         constant initialization z^0 = 1/2           A_3 = 0
        hidden_channel  one unsupervised state coordinate passed
                        between loops next to the supervised one
      For each run the script records the excess risk Delta_3 and the
      visited-point secant gain of the supervised output with respect to the
      state passed between loops.

  5B. Copying task (r in {2, 3}). The runs of Experiment 3B are repeated with
      the same seeds, and each trained model is unrolled to depth 15 on the
      training ring (n' = n = r + 2) and on the longer ring (n' = 9). The
      first test changes the depth only; the second changes depth and length.

Results are written to exp5_controls_and_same_length_results.json.
"""
import json
import math
import time
from itertools import product
import torch
from torch import nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_dtype(torch.float64)
print(f"Experiment 5 on device: {device}, torch {torch.__version__}")


def signs(n):
    return list(product((-1, 1), repeat=n))


class LoopedBlock(nn.Module):
    """Shared block of Eq. (20) with an optional unsupervised state coordinate.

    The state passed between loops has p_sup supervised coordinates followed by
    n_hidden unsupervised ones. With n_hidden = 0 this is the block used in
    Experiment 3. The width is 16 * (p_sup + 1) in both cases.
    """
    def __init__(self, p_sup=1, n_hidden=0, extra_static_dim=0):
        super().__init__()
        self.p_sup = p_sup
        self.p = p_sup + n_hidden
        self.d_model = 16 * (p_sup + 1)
        self.n_heads = 4
        self.head_dim = self.d_model // self.n_heads
        in_dim = 2 * self.p + 1 + extra_static_dim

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
        self.w_out = nn.Linear(self.d_model, self.p, bias=False)

    def forward_step(self, x_static, z_state, extra_feat=None):
        """x_static: (B, n); z_state: (B, n, p); extra_feat: optional (B, n, e)."""
        feats = [x_static.unsqueeze(-1), z_state, 1.0 - z_state.abs()]
        if extra_feat is not None:
            feats.append(extra_feat)
        h0 = torch.cat(feats, dim=-1) @ self.A_embed

        g = self.pre_ln(h0)
        g_prev = g.roll(1, dims=1)
        B, n, D = g.shape
        H, hd = self.n_heads, self.head_dim

        q_self = self.q_proj(g).view(B, n, H, hd)
        k_self = self.k_proj(g).view(B, n, H, hd)
        k_prev = self.k_proj(g_prev).view(B, n, H, hd)
        v_self = self.v_proj(g).view(B, n, H, hd)
        v_prev = self.v_proj(g_prev).view(B, n, H, hd)

        scale = 1.0 / math.sqrt(hd)
        logit_self = (q_self * k_self).sum(dim=-1) * scale
        logit_prev = (q_self * k_prev).sum(dim=-1) * scale + self.prev_bias
        weights = torch.softmax(torch.stack([logit_self, logit_prev], dim=-1), dim=-1)

        attn_heads = weights[..., 0:1] * v_self + weights[..., 1:2] * v_prev
        h = h0 + self.out_proj(attn_heads.reshape(B, n, D))
        h_tilde = h + self.ff2(self.gelu(self.ff1(self.mid_ln(h))))
        return self.w_out(self.post_ln(h_tilde))


t0 = time.time()
results = {"device": str(device), "torch": torch.__version__}

# ==============================================================================
# 5A. Scalar sum: four variants under one training protocol
# ==============================================================================
n = 4
X_sum = torch.tensor(signs(n), dtype=torch.float64, device=device)
Y_sum = X_sum.roll(1, dims=1) + X_sum.roll(2, dims=1)
B_3 = 1.0 / 3.0

VARIANTS = {
    "baseline":       {"n_hidden": 0, "indicator": False, "z0": 0.0},
    "indicator":      {"n_hidden": 0, "indicator": True,  "z0": 0.0},
    "z0_half":        {"n_hidden": 0, "indicator": False, "z0": 0.5},
    "hidden_channel": {"n_hidden": 1, "indicator": False, "z0": 0.0},
}


def rollout_sum(model, cfg):
    """Three loops from the initial state; returns the list of states z^0, ..., z^3."""
    B = len(X_sum)
    z = torch.zeros((B, n, model.p), device=device)
    z[..., 0] = cfg["z0"]
    traj = [z]
    for k in range(1, 4):
        ef = torch.full((B, n, 1), 1.0 if k == 1 else 0.0, device=device) if cfg["indicator"] else None
        z = model.forward_step(X_sum, z, extra_feat=ef)
        traj.append(z)
    return traj


@torch.no_grad()
def evaluate_sum(model, cfg):
    traj = rollout_sum(model, cfg)
    R3 = sum(float((traj[k][..., 0] - Y_sum).square().mean()) for k in (1, 2, 3)) / 3.0

    # Secant gain of the supervised output over visited inputs. Inputs are
    # compared within one class of static features (x_i, x_{i-1}, indicator),
    # and the distance is the max-norm on the states of positions i and i-1.
    x_prev = X_sum.roll(1, dims=1)
    keys, pts, outs = [], [], []
    for k in (1, 2, 3):
        flag = 1.0 if (cfg["indicator"] and k == 1) else 0.0
        zc = traj[k - 1]
        keys.append(((X_sum + 1) + (x_prev + 1) * 2 + flag * 8).reshape(-1))
        pts.append(torch.cat([zc, zc.roll(1, dims=1)], dim=-1).reshape(-1, 2 * model.p))
        outs.append(traj[k][..., 0].reshape(-1))
    keys, pts, outs = torch.cat(keys), torch.cat(pts), torch.cat(outs)
    gain = 0.0
    for key in keys.unique():
        m = keys == key
        dist = (pts[m][:, None, :] - pts[m][None, :, :]).abs().amax(dim=-1)
        diff = (outs[m][:, None] - outs[m][None, :]).abs()
        ok = dist > 1e-13
        if ok.any():
            gain = max(gain, float((diff[ok] / dist[ok]).max()))

    rec = {"R3": R3, "Delta3": max(0.0, R3 - B_3), "Lambda_vis": gain}
    if model.p > model.p_sup:
        # Mean and spread of the unsupervised coordinate after each loop.
        rec["hidden_mean_by_loop"] = [float(traj[k][..., 1].mean()) for k in (1, 2, 3)]
        rec["hidden_std_by_loop"] = [float(traj[k][..., 1].std()) for k in (1, 2, 3)]
    return rec


wd_list = [5e-1, 2e-1, 8e-2, 2e-2, 5e-3, 1e-3, 1e-4, 0.0]
sum_results = {}
for name, cfg in VARIANTS.items():
    runs = []
    for wd in wd_list:
        for seed in range(6):
            torch.manual_seed(1000 + seed)
            model = LoopedBlock(p_sup=1, n_hidden=cfg["n_hidden"],
                                extra_static_dim=1 if cfg["indicator"] else 0).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2500, eta_min=1e-5)
            for _ in range(2500):
                opt.zero_grad()
                traj = rollout_sum(model, cfg)
                loss = sum((traj[k][..., 0] - Y_sum).square().mean() for k in (1, 2, 3)) / 3.0
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()
            rec = evaluate_sum(model, cfg)
            rec.update({"wd": wd, "seed": seed})
            runs.append(rec)
    d3 = sorted(r["Delta3"] for r in runs)
    gains = sorted(r["Lambda_vis"] for r in runs)
    sum_results[name] = {
        "Delta3_min": d3[0], "Delta3_median": (d3[23] + d3[24]) / 2, "Delta3_max": d3[-1],
        "Lambda_vis_min": gains[0], "Lambda_vis_median": (gains[23] + gains[24]) / 2, "Lambda_vis_max": gains[-1],
        "runs": runs,
    }
    print(f"5A {name:15s} Delta3 min/median/max = {d3[0]:.3e} / {(d3[23]+d3[24])/2:.3e} / {d3[-1]:.3e} | "
          f"gain min/median/max = {gains[0]:.2f} / {(gains[23]+gains[24])/2:.2f} / {gains[-1]:.2f} "
          f"[{time.time()-t0:.0f}s]", flush=True)
results["5A_sum_variants"] = sum_results

# ==============================================================================
# 5B. Copying: depth-15 rollout on the training ring and on the ring of length 9
# ==============================================================================
H_eval = 15
copy_results = {}
for r in (2, 3):
    n_tr = r + 2
    rings = {}
    for n_ring in (n_tr, 9):
        X = torch.tensor(signs(n_ring), dtype=torch.float64, device=device)
        rings[n_ring] = (X, torch.stack([X.roll(j, dims=1) for j in range(1, r + 1)], dim=-1))
    X_tr, Y_tr = rings[n_tr]

    r_res = {}
    for K in range(1, r + 3):
        B_K = sum(max(0, r - k) for k in range(1, K + 1)) / (r * K)
        seed_records = []
        for seed in range(10):
            torch.manual_seed(5000 + 100 * r + 10 * K + seed)
            model = LoopedBlock(p_sup=r).to(device)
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
                z = torch.zeros((len(X_tr), n_tr, r), device=device)
                risk = 0.0
                for _ in range(K):
                    z = model.forward_step(X_tr, z)
                    risk += float((z - Y_tr).square().mean())
                rec = {"seed": seed, "Delta_K_train": max(0.0, risk / K - B_K)}
                for n_ring, (X, Y) in rings.items():
                    z = torch.zeros((len(X), n_ring, r), device=device)
                    mse = []
                    for _ in range(H_eval):
                        z = model.forward_step(X, z)
                        mse.append(float((z - Y).square().mean()))
                    tag = "same_length" if n_ring == n_tr else "length_9"
                    rec[f"{tag}_mse_by_loop"] = mse
                    rec[f"{tag}_max_mse_loops_r_to_15"] = max(mse[r - 1:])
                seed_records.append(rec)

        summary = {"B_K": B_K, "seeds": seed_records,
                   "mean_Delta_K_train": sum(s["Delta_K_train"] for s in seed_records) / 10}
        for tag in ("same_length", "length_9"):
            summary[f"{tag}_mean_mse_loop_15"] = sum(s[f"{tag}_mse_by_loop"][-1] for s in seed_records) / 10
            summary[f"{tag}_retention_rate"] = sum(
                1 for s in seed_records if s[f"{tag}_max_mse_loops_r_to_15"] < 1e-3) / 10
        r_res[f"K={K}"] = summary
        print(f"5B r={r}, K={K}: Delta_K={summary['mean_Delta_K_train']:.2e} | loop-15 MSE "
              f"same length {summary['same_length_mean_mse_loop_15']:.3e} "
              f"(retained {summary['same_length_retention_rate']*100:.0f}%), "
              f"length 9 {summary['length_9_mean_mse_loop_15']:.3e} "
              f"(retained {summary['length_9_retention_rate']*100:.0f}%) [{time.time()-t0:.0f}s]", flush=True)
    copy_results[f"r={r}"] = r_res
results["5B_copying_same_length"] = copy_results
results["elapsed_seconds"] = time.time() - t0

with open("exp5_controls_and_same_length_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
print(f"Saved exp5_controls_and_same_length_results.json in {results['elapsed_seconds']:.1f}s.")
