"""Draw Figures 1 to 3 from the JSON files written by exp1-exp4 and exp6.

Each figure is saved as a vector PDF and a 600-dpi PNG in ./figures, once with
English labels and once with Chinese labels (suffix _zh).
"""
import json
import math
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

exp_dir = pathlib.Path(__file__).resolve().parent
fig_dir = exp_dir / "figures"
fig_dir.mkdir(exist_ok=True)

exp1 = json.loads((exp_dir / "exp1_exact_and_bounds_results.json").read_text(encoding="utf-8"))
exp2 = json.loads((exp_dir / "exp2_perturbation_and_network_results.json").read_text(encoding="utf-8"))
exp3 = json.loads((exp_dir / "exp3_gpu_training_dynamics_results.json").read_text(encoding="utf-8"))
exp4 = json.loads((exp_dir / "exp4_ring_reset_and_threshold_results.json").read_text(encoding="utf-8"))
exp6 = json.loads((exp_dir / "exp6_sum_initial_state_and_depth_results.json").read_text(encoding="utf-8"))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.labelsize": 10.5,
    "axes.titlesize": 10.8,
    "legend.fontsize": 9.0,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "axes.linewidth": 0.9,
    "lines.linewidth": 1.6,
})


def phi_curve(L_arr):
    return 1.0 / (20.0 + 24.0 * L_arr ** 2) + 1.0 / (60.0 + 24.0 * L_arr ** 2)


def alpha3_val(G):
    S = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    return float(np.linalg.norm(np.eye(3) + G * S, ord=2))


L_star = exp4["4A_cubic_threshold"]["L_star_exact_real_root"]
L_grid_hi = np.logspace(math.log10(L_star), math.log10(80.0), 300)
L_grid_lo = np.logspace(math.log10(0.8), math.log10(L_star), 100)
L_grid_all = np.logspace(math.log10(0.8), math.log10(80.0), 350)

phi_hi = phi_curve(L_grid_hi)
phi_lo = phi_curve(L_grid_lo)
cor1_tight = np.array([(1.0 / 15.0) / (alpha3_val(math.sqrt(2.0) * lv) ** 2) for lv in L_grid_all])
cor1_coarse = (1.0 / 15.0) / ((1.0 + np.sqrt(2.0) * L_grid_all) ** 2)

L_const = [r["L"] for r in exp4["4C_whole_ring_reset_vs_random"]]
d3_const = [phi_curve(float(lv)) for lv in L_const]

# The snapshot taken at the last step coincides with the final model of the
# same run, so only the earlier snapshots are added to the final models.
gpu_final = exp3["3A_scalar_sum_gpu_training"]["final_models"]
gpu_ckpt = [r for r in exp3["3A_scalar_sum_gpu_training"]["trajectory_snapshots"] if r["step"] < 2500]
gpu_all = gpu_final + gpu_ckpt
gpu_L = [r["Lambda_vis"] for r in gpu_all if 0.8 <= r["Lambda_vis"] <= 80.0 and r["Delta3"] > 1e-6]
gpu_D3 = [r["Delta3"] for r in gpu_all if 0.8 <= r["Lambda_vis"] <= 80.0 and r["Delta3"] > 1e-6]

rho_grid = np.logspace(-2.5, math.log10(0.16), 250)
sqrt_A3 = math.sqrt(1.0 / 15.0)
thm1_lb_curve = np.maximum(0.0, sqrt_A3 - rho_grid)

c_rho = [r["sqrt_Delta3"] for r in exp4["4C_whole_ring_reset_vs_random"]]
c_reset_net = [r["net_reset_resp_rms"] for r in exp4["4C_whole_ring_reset_vs_random"]]
c_reset_lb = [r["theory_reset_lb"] for r in exp4["4C_whole_ring_reset_vs_random"]]

finals_sorted = sorted(
    [r for r in exp3["3A_scalar_sum_gpu_training"]["final_models"] if 3e-3 <= r["sqrt_Delta3"] <= 0.16],
    key=lambda r: r["sqrt_Delta3"]
)
g_rho = [r["sqrt_Delta3"] for r in finals_sorted]
g_pull = [r["pullback_resp_rms"] for r in finals_sorted]
g_gauss = [r["gauss_matched_resp_rms"] for r in finals_sorted]


def plot_fig1(lang="en"):
    is_zh = (lang == "zh")
    if is_zh:
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["axes.unicode_minus"] = False
    else:
        plt.rcParams["font.family"] = "serif"
        plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.45), dpi=600)
    below = dict(loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=True, edgecolor="#cccccc", fontsize=9.0)
    fig.subplots_adjust(wspace=0.24, left=0.07, right=0.98, top=0.90, bottom=0.14)

    # Panel (a)
    ax1.fill_between(
        L_grid_all, 1e-6, phi_curve(L_grid_all), color="#f2dede", alpha=0.45,
        label="理论不可达区域 (式 17)" if is_zh else "Infeasible region (Eq. 17)"
    )
    ax1.plot(
        L_grid_hi, phi_hi, color="#b2182b", lw=2.0,
        label=r"精确最小超额风险 $\Phi(L)$ ($L \geq L_*$)" if is_zh else r"Exact minimum $\Phi(L)$ ($L \geq L_*$, Thm. 2)"
    )
    ax1.plot(
        L_grid_lo, phi_lo, color="#b2182b", lw=1.4, ls="--",
        label=r"计数放松下界 $\Phi(L)$ ($L < L_*$)" if is_zh else r"Relaxed bound $\Phi(L)$ ($L < L_*$)"
    )
    ax1.plot(
        L_grid_all, cor1_tight, color="#2166ac", lw=1.4, ls="-.",
        label=r"全域增益有限深度界 $A_3/\alpha_3(\sqrt{2}L)^2$" if is_zh else r"Cor. 1 global-gain bound ($\Lambda_{\mathrm{all}}=L$)"
    )
    ax1.plot(
        L_grid_all, cor1_coarse, color="#67a9cf", lw=1.1, ls=":",
        label=r"全域增益粗界 $A_3/(1+\sqrt{2}L)^2$" if is_zh else r"Coarse global bound $A_3/(1+\sqrt{2}L)^2$"
    )
    ax1.axvline(L_star, color="#555555", lw=1.0, ls=":")
    ax1.text(L_star * 1.05, 1.8e-5, rf"$L_*\approx {L_star:.2f}$", fontsize=9.0, color="#333333")

    ax1.scatter(
        L_const, d3_const, marker="*", s=105, facecolor="#ffd92f", edgecolor="#7f0000",
        linewidth=0.9, zorder=6,
        label="构造的宽度 32 循环块 (命题 3)" if is_zh else "Constructed width-32 Transformer (Prop. 3)"
    )
    ax1.scatter(
        gpu_L, gpu_D3, marker="o", s=20, facecolor="#4d4d4d", edgecolor="none", alpha=0.65,
        zorder=5,
        label=f"AdamW 训练：{len(gpu_final)} 个最终模型与 {len(gpu_ckpt)} 个检查点" if is_zh else f"AdamW training: {len(gpu_final)} final models, {len(gpu_ckpt)} checkpoints"
    )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(0.8, 80.0)
    ax1.set_ylim(1.2e-5, 0.25)
    ax1.set_xlabel(r"访问点割线增益 $\Lambda_{\mathrm{vis}}$（或增益预算 $L$）" if is_zh else r"Visited-point secant gain $\Lambda_{\mathrm{vis}}$ (or budget $L$)")
    ax1.set_ylabel(r"超额训练风险 $\Delta_3 = R_3 - B_3$" if is_zh else r"Excess training risk $\Delta_3 = R_3 - B_3$")
    ax1.set_title(r"(a) 三圈监督超额风险下界与可达性 ($K=3$)" if is_zh else r"(a) Excess risk lower bounds and attainability ($K=3$)")
    ax1.grid(True, which="major", ls=":", lw=0.5, alpha=0.6)
    ax1.legend(ncol=2, columnspacing=1.0, handlelength=1.8, **below)

    # Panel (b)
    ax2.axhline(
        1.0 / math.sqrt(12.0), color="#7f0000", lw=1.0, ls=":",
        label=r"整环重置渐近极限 $1/\sqrt{12}\approx 0.289$" if is_zh else r"Asymptotic reset limit $1/\sqrt{12}\approx 0.289$"
    )
    ax2.plot(
        rho_grid, thm1_lb_curve, color="#b2182b", lw=1.8, ls="--",
        label=r"定理 1 一般下界 $(\sqrt{A_3}-\sqrt{\Delta_3})_+$" if is_zh else r"Theorem 1 lower bound $(\sqrt{A_3}-\sqrt{\Delta_3})_+$"
    )
    ax2.plot(
        c_rho, c_reset_lb, color="#d6604d", lw=1.5, ls="-",
        label=r"整环重置下界 (注 1)" if is_zh else r"Whole-ring reset bound (Remark 1)"
    )
    ax2.scatter(
        c_rho, c_reset_net, marker="*", s=100, facecolor="#ffd92f", edgecolor="#7f0000",
        linewidth=0.9, zorder=6,
        label=r"构造循环块实测事件 $E$ 重置响应" if is_zh else r"Constructed Transformer (Event-$E$ reset)"
    )
    ax2.scatter(
        g_rho, g_pull, marker="o", s=24, facecolor="#d95f02", edgecolor="#7f2704", linewidth=0.5,
        alpha=0.82, zorder=5,
        label=r"训练模型：移回扰动 $\xi = u^{T-1}-z^{T-1}$" if is_zh else r"Trained models: pullback $\xi = u^{T-1}-z^{T-1}$"
    )
    ax2.scatter(
        g_rho, g_gauss, marker="^", s=24, facecolor="#1f78b4", edgecolor="#08306b", linewidth=0.5,
        alpha=0.75, zorder=4,
        label="训练模型：等幅各向同性高斯噪声" if is_zh else "Trained models: matched-RMS Gaussian noise"
    )

    ax2.set_xscale("log")
    ax2.set_xlim(3.2e-3, 0.15)
    ax2.set_ylim(0.0, 0.43)
    ax2.invert_xaxis()
    ax2.set_xlabel(r"均方根超额风险 $\sqrt{\Delta_3}$（向右误差减小 $\rightarrow$）" if is_zh else r"Root excess risk $\sqrt{\Delta_3}$ (decreasing error $\rightarrow$)")
    ax2.set_ylabel("一步状态扰动响应 RMS" if is_zh else "One-step perturbation response RMS")
    ax2.set_title("(b) 超额风险缩小时的一步状态扰动敏感性" if is_zh else "(b) State sensitivity as excess training error shrinks")
    ax2.grid(True, which="major", ls=":", lw=0.5, alpha=0.6)
    ax2.legend(ncol=2, columnspacing=1.0, handlelength=1.8, **below)

    suffix = "_zh" if is_zh else ""
    fig.savefig(fig_dir / f"fig1_tradeoff_and_sensitivity{suffix}.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / f"fig1_tradeoff_and_sensitivity{suffix}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_fig2(lang="en"):
    is_zh = (lang == "zh")
    if is_zh:
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["axes.unicode_minus"] = False
    else:
        plt.rcParams["font.family"] = "serif"
        plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.35), dpi=600)
    fig.subplots_adjust(wspace=0.24, left=0.07, right=0.98, top=0.90, bottom=0.14)

    r3_copy = exp2["2C_copying_depth_extrapolation"]["r=3"]
    laps_10 = np.arange(1, 11)
    hold_mse = np.maximum(1e-16, np.array(r3_copy["hold_mse_laps_1_to_10"]))
    flip_mse = np.maximum(1e-16, np.array(r3_copy["flip_mse_laps_1_to_10"]))

    ax1.plot(
        laps_10, flip_mse, marker="s", markersize=5.5, color="#b2182b", lw=1.8, ls="--",
        label=r"反号最优构造 $f_-$ ($K\leq 3$ 时 $\Delta_K=0$)" if is_zh else r"Sign-flipping optimum $f_-$ ($\Delta_K=0$ for $K\leq 3$)"
    )
    ax1.plot(
        laps_10, hold_mse, marker="o", markersize=5.5, color="#1b7837", lw=2.0,
        label=r"保持最优构造 $f_+$ (任意 $K\geq 1$ 均 $\Delta_K=0$)" if is_zh else r"Holding optimum $f_+$ ($\Delta_K=0$ for all $K\geq 1$)"
    )
    ax1.axvspan(0.8, 3.2, color="#e0ecf4", alpha=0.45, label=r"前 $r=3$ 圈填充阶段" if is_zh else r"First $r=3$ fill-in loops")
    ax1.axvline(4.0, color="#555555", lw=1.1, ls=":")
    ax1.text(
        4.14, 1.5e-5,
        r"首个保持圈 $K_{\min}=r+1=4$" if is_zh else r"First retention loop $K_{\min}=r+1=4$",
        fontsize=9.0, color="#333333"
    )

    ax1.set_yscale("log")
    ax1.set_xlim(0.8, 10.3)
    ax1.set_ylim(1e-16, 10.0)
    ax1.set_xticks(range(1, 11))
    ax1.set_xlabel(r"测试展开推理圈数 $t$（长环 $n'=9$）" if is_zh else r"Unrolled inference depth $t$ (on ring length $n'=9$)")
    ax1.set_ylabel("单圈测试均方误差（对数坐标）" if is_zh else "Per-loop test mean-squared error (log scale)")
    ax1.set_title(r"(a) 两组总体最优构造在第 $r+1$ 圈分叉 ($r=3$)" if is_zh else r"(a) Constructive optima split at loop $r+1$ ($r=3$, Thm. 3)")
    ax1.grid(True, which="major", ls=":", lw=0.5, alpha=0.6)
    ax1.legend(loc="center right", frameon=True, framealpha=0.93, edgecolor="#cccccc", fontsize=9.0)

    for r_val, color, marker, offset in [(2, "#2166ac", "o", -0.04), (3, "#d95f02", "s", 0.04)]:
        r_dict = exp3["3B_copying_prefix_phase_transition"][f"r={r_val}"]
        Ks = sorted([int(k.split("=")[1]) for k in r_dict.keys()])
        q10s, q90s, means = [], [], []
        for kv in Ks:
            vals = sorted([max(1e-17, s["test_mse_lap_15"]) for s in r_dict[f"K={kv}"]["seeds"]])
            means.append(max(1e-17, r_dict[f"K={kv}"]["mean_test_mse_lap_15"]))
            q10s.append(vals[1])
            q90s.append(vals[-2])
        x_pos = np.array(Ks, dtype=float) + offset
        lbl = (
            rf"训练宽度 {16*(r_val+1)} 模型 ($r={r_val},\ K_{{\min}}={r_val+1}$)"
            if is_zh else
            rf"Trained width-{16*(r_val+1)} ($r={r_val}$, $K_{{\min}}={r_val+1}$)"
        )
        ax2.plot(x_pos, means, marker=marker, markersize=6, color=color, lw=1.9, label=lbl)
        ax2.fill_between(x_pos, q10s, q90s, color=color, alpha=0.16)

    ax2.axvline(2.5, color="#2166ac", lw=1.0, ls=":")
    ax2.axvline(3.5, color="#d95f02", lw=1.0, ls="--")
    ax2.text(
        0.95, 2.5e-7,
        r"$r=2$: $K=3$ 处" + "\n" + r"保持率 $0\%\rightarrow 100\%$" if is_zh else r"$r=2$: 0% $\rightarrow$ 100%" + "\n" + r"hold at $K=3$",
        fontsize=9.0, color="#2166ac"
    )
    ax2.text(
        3.58, 5e-9,
        r"$r=3$: $K=4$ 处" + "\n" + r"保持率 $0\%\rightarrow 100\%$" if is_zh else r"$r=3$: 0% $\rightarrow$ 100%" + "\n" + r"hold at $K=4$",
        fontsize=9.0, color="#b34700"
    )

    ax2.set_yscale("log")
    ax2.set_xlim(0.8, 5.25)
    ax2.set_ylim(1e-16, 4.0)
    ax2.set_xticks([1, 2, 3, 4, 5])
    ax2.set_xlabel(r"受监督连续前缀圈数 $K$（训练环长 $n=r+2$）" if is_zh else r"Supervised training prefix depth $K$ (trained on $n=r+2$)")
    ax2.set_ylabel(r"未见长环 $n'=9$ 第 $H=15$ 圈测试 MSE" if is_zh else r"Test MSE at depth $H=15$ on longer ring $n'=9$")
    ax2.set_title(r"(b) 不同监督前缀 $K$ 下的深度与环长外推转变" if is_zh else r"(b) Empirical depth/length extrapolation transition across $K$")
    ax2.grid(True, which="major", ls=":", lw=0.5, alpha=0.6)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.93, edgecolor="#cccccc", fontsize=9.0)

    suffix = "_zh" if is_zh else ""
    fig.savefig(fig_dir / f"fig2_copying_extrapolation{suffix}.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / f"fig2_copying_extrapolation{suffix}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_fig3(lang="en"):
    is_zh = (lang == "zh")
    if is_zh:
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["axes.unicode_minus"] = False
    else:
        plt.rcParams["font.family"] = "serif"
        plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]

    series = [
        ("z0_0",           r"$z^0=0$",    "#4d4d4d", "o", "-"),
        ("z0_0.01",        r"$z^0=0.01$", "#b2182b", "v", "-"),
        ("z0_0.05",        r"$z^0=0.05$", "#ef8a62", "^", "-"),
        ("z0_0.2",         r"$z^0=0.2$",  "#67a9cf", "D", "-"),
        ("z0_0.5",         r"$z^0=0.5$",  "#2166ac", "s", "-"),
        ("z0_0.95",        r"$z^0=0.95$", "#01665e", "h", "-"),
        ("indicator",      "首圈指示" if is_zh else "First-loop indicator", "#1b7837", "P", "--"),
        ("hidden_channel", "一个无监督坐标" if is_zh else "One unsupervised coordinate", "#762a83", "X", "--"),
    ]
    loops = np.arange(1, 16)
    fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=600)
    ax.axvspan(0.6, 3.5, color="#e0ecf4", alpha=0.45, label="受监督的圈" if is_zh else "Supervised loops")
    for key, label, color, marker, ls in series:
        med = np.maximum(1e-11, np.array(exp6["settings"][key]["median_mse_by_loop"]))
        ax.plot(loops, med, marker=marker, markersize=5, color=color, lw=1.5, ls=ls, label=label)
    ax.axhline(1e-3, color="#555555", lw=1.0, ls=":")
    ax.text(10.6, 1.5e-3, r"保持判据 $10^{-3}$" if is_zh else r"retention threshold $10^{-3}$", fontsize=9.0, color="#333333", va="bottom")
    ax.set_yscale("log")
    ax.set_xlim(0.6, 15.4)
    ax.set_ylim(1e-11, 10.0)
    ax.set_xticks(range(1, 16))
    ax.set_xlabel(r"圈数 $t$（训练环 $n=4$）" if is_zh else r"Loop $t$ (training ring, $n=4$)")
    ax.set_ylabel("各圈均方误差的中位数（48 个模型）" if is_zh else "Median mean squared error (48 models)")
    ax.grid(True, which="major", ls=":", lw=0.5, alpha=0.6)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=True, edgecolor="#cccccc", fontsize=9.0)

    suffix = "_zh" if is_zh else ""
    fig.savefig(fig_dir / f"fig3_sum_depth{suffix}.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / f"fig3_sum_depth{suffix}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


for lang in ("en", "zh"):
    plot_fig1(lang)
    plot_fig2(lang)
    plot_fig3(lang)
print("Figures written to", fig_dir)
