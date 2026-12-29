"""Experiment 6: the sum task beyond the supervised depth, and near-collisions.

Scalar two-predecessor sum, n = 4, width 32, K = 3 supervised loops unless
stated otherwise, with the training protocol of Experiment 3A: AdamW, 2500 full-batch steps over the 16
sign configurations, learning rate 3e-3 with cosine decay to 1e-5, gradient
clipping at 5, eight weight-decay values and six seeds (48 runs per setting).

Settings
    z0_0            context (11), z^0 = 0                         A_3 = 1/15
    z0_0.01, z0_0.05, z0_0.2, z0_0.5, z0_0.95
                    constant initial state z^0 = h                A_3 = 0
    indicator       first-loop indicator added to the context     A_3 = 0
    hidden_channel  one unsupervised state coordinate             A_3 = 0
    z0_0_zero_bias  as z0_0, with the predecessor biases of the
                    attention heads initialized at zero
    z0_0_K4         as z0_0, with K = 4 supervised loops
    hidden_channel_K4, hidden_channel_K6
                    as hidden_channel, with K = 4 and K = 6

In all settings except z0_0_zero_bias, the predecessor biases start at
(-log 3, log 3, 0, 0), the values used by the construction of Proposition 3.

For a small shift h the contexts of loops 1 and 3 no longer coincide, so
A_3 = 0, but they lie at distance h. By Proposition 4 an update with
visited-point gain L then has Delta_3 >= (1 - L h)_+^2 Phi(L), and a zero
excess risk requires L >= 1/h.

Each trained model is unrolled for 15 loops on the training ring. The script
records the excess risk Delta_K, the visited-point secant gain over the K
supervised loops, and the mean squared error of every loop. A run is counted
as retaining the target if the error of loops 2 to 15 stays below 1e-3.

Usage
    python exp6_sum_initial_state_and_depth.py              all settings
    python exp6_sum_initial_state_and_depth.py z0_0.2 ...   selected settings

Results are written to exp6_sum_initial_state_and_depth_results.json; when
settings are selected, their names are appended to the file name.
"""
import json
import math
import sys
import time
from itertools import product
import torch
from torch import nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_dtype(torch.float64)
print(f"Experiment 6 on device: {device}, torch {torch.__version__}", flush=True)


def signs(n):
    return list(product((-1, 1), repeat=n))


class LoopedBlock(nn.Module):
    """Shared block of Eq. (20) with an optional unsupervised state coordinate.

    The state passed between loops has p_sup supervised coordinates followed by
    n_hidden unsupervised ones. The width is 16 * (p_sup + 1).
    """
    def __init__(self, p_sup=1, n_hidden=0, extra_static_dim=0, zero_bias_init=False):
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
        init_bias = [0.0] * 4 if zero_bias_init else [-math.log(3.0), math.log(3.0), 0.0, 0.0]
        self.prev_bias = nn.Parameter(torch.tensor(init_bias))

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


n = 4
H_EVAL = 15
X_sum = torch.tensor(signs(n), dtype=torch.float64, device=device)
Y_sum = X_sum.roll(1, dims=1) + X_sum.roll(2, dims=1)

def setting(n_hidden=0, indicator=False, z0=0.0, zero_bias_init=False, K=3):
    return {"n_hidden": n_hidden, "indicator": indicator, "z0": z0,
            "zero_bias_init": zero_bias_init, "K": K}


SETTINGS = {
    "z0_0":              setting(),
    "z0_0.01":           setting(z0=0.01),
    "z0_0.05":           setting(z0=0.05),
    "z0_0.2":            setting(z0=0.2),
    "z0_0.5":            setting(z0=0.5),
    "z0_0.95":           setting(z0=0.95),
    "indicator":         setting(indicator=True),
    "hidden_channel":    setting(n_hidden=1),
    "z0_0_zero_bias":    setting(zero_bias_init=True),
    "z0_0_K4":           setting(K=4),
    "hidden_channel_K4": setting(n_hidden=1, K=4),
    "hidden_channel_K6": setting(n_hidden=1, K=6),
}


def rollout(model, cfg, depth):
    """Returns the list of states z^0, ..., z^depth."""
    B = len(X_sum)
    z = torch.zeros((B, n, model.p), device=device)
    z[..., 0] = cfg["z0"]
    traj = [z]
    for k in range(1, depth + 1):
        ef = torch.full((B, n, 1), 1.0 if k == 1 else 0.0, device=device) if cfg["indicator"] else None
        z = model.forward_step(X_sum, z, extra_feat=ef)
        traj.append(z)
    return traj


@torch.no_grad()
def evaluate(model, cfg):
    traj = rollout(model, cfg, H_EVAL)
    mse = [float((traj[k][..., 0] - Y_sum).square().mean()) for k in range(1, H_EVAL + 1)]
    K = cfg["K"]
    # Only the first loop lacks information: B_K = 1/K.
    excess = max(0.0, sum(mse[:K]) / K - 1.0 / K)

    # Secant gain of the supervised output over the inputs visited in the K
    # supervised loops. Inputs are compared within one class of static features
    # (x_i, x_{i-1}, indicator), and the distance is the max-norm on the states
    # of positions i and i-1.
    x_prev = X_sum.roll(1, dims=1)
    keys, pts, outs = [], [], []
    for k in range(1, K + 1):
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

    return {"Delta_K": excess, "Lambda_vis": gain,
            "mse_by_loop": mse, "retained": max(mse[1:]) < 1e-3}


def median(values):
    v = sorted(values)
    m = len(v) // 2
    return v[m] if len(v) % 2 else (v[m - 1] + v[m]) / 2


selected = sys.argv[1:] or list(SETTINGS)
wd_list = [5e-1, 2e-1, 8e-2, 2e-2, 5e-3, 1e-3, 1e-4, 0.0]
t0 = time.time()
results = {"device": str(device), "torch": torch.__version__, "settings": {}}
for name in selected:
    cfg = SETTINGS[name]
    runs = []
    for wd in wd_list:
        for seed in range(6):
            torch.manual_seed(1000 + seed)
            model = LoopedBlock(p_sup=1, n_hidden=cfg["n_hidden"],
                                extra_static_dim=1 if cfg["indicator"] else 0,
                                zero_bias_init=cfg["zero_bias_init"]).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2500, eta_min=1e-5)
            for _ in range(2500):
                opt.zero_grad()
                traj = rollout(model, cfg, cfg["K"])
                loss = sum((traj[k][..., 0] - Y_sum).square().mean() for k in range(1, cfg["K"] + 1)) / cfg["K"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()
            rec = evaluate(model, cfg)
            rec.update({"wd": wd, "seed": seed})
            runs.append(rec)

    summary = {
        "K": cfg["K"],
        "Delta_K_min": min(r["Delta_K"] for r in runs),
        "Delta_K_median": median(r["Delta_K"] for r in runs),
        "Delta_K_max": max(r["Delta_K"] for r in runs),
        "Lambda_vis_min": min(r["Lambda_vis"] for r in runs),
        "Lambda_vis_median": median(r["Lambda_vis"] for r in runs),
        "Lambda_vis_max": max(r["Lambda_vis"] for r in runs),
        "median_mse_by_loop": [median(r["mse_by_loop"][k] for r in runs) for k in range(H_EVAL)],
        "retained": sum(r["retained"] for r in runs),
        "Delta_K_median_by_wd": {str(wd): median(r["Delta_K"] for r in runs if r["wd"] == wd) for wd in wd_list},
        "retained_by_wd": {str(wd): sum(r["retained"] for r in runs if r["wd"] == wd) for wd in wd_list},
        "runs": runs,
    }
    results["settings"][name] = summary
    print(f"{name:18s} Delta_K median {summary['Delta_K_median']:.3e} | gain median "
          f"{summary['Lambda_vis_median']:.2f} | loop-4 MSE median {summary['median_mse_by_loop'][3]:.3e} | "
          f"retained {summary['retained']}/48 [{time.time()-t0:.0f}s]", flush=True)

results["elapsed_seconds"] = time.time() - t0
suffix = "" if not sys.argv[1:] else "_" + "_".join(selected)
out = f"exp6_sum_initial_state_and_depth_results{suffix}.json"
with open(out, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
print(f"Saved {out} in {results['elapsed_seconds']:.1f}s.")
