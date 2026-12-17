#!/usr/bin/env python3
"""Generate pure CPU 300 DPI Chinese Stage 3 anti-shake & four-tier comparison plots."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s3_config as cfg


plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "WenQuanYi Micro Hei",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


def plot_tail_antishake(stack_data: dict, out_path: Path) -> None:
    """Plot P99 / Max / Top-1% / Top-10% force tail suppression percentages."""
    red = stack_data["tail_antishake_reduction_pct"]
    labels = ["锂离子均方根误差", "前10%高力区", "前1%极端高力区", "99分位误差(P99)", "最大力尖峰"]
    keys = ["rmse_li", "rmse_li_top10", "rmse_li_top1", "p99_err", "max_err"]
    vals = [red.get(k, 0.0) for k in keys]

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    colors = ["#10b981" if v >= 0 else "#ef4444" for v in vals]
    bars = ax.bar(labels, vals, color=colors, width=0.55, alpha=0.88)
    ax.axhline(0.0, color="#374151", linewidth=1.0)
    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + (0.3 if v >= 0 else -0.8),
            f"{v:+.1f}%",
            ha="center",
            va="bottom" if v >= 0 else "top",
            fontsize=9.5,
        )
    ax.set_ylabel("相对最强单模型误差降幅 (%)")
    ax.set_title("微观动力学防抖：微调均衡委员会高力尖峰削峰幅度")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_nve_conservation(anti_data: dict, out_path: Path) -> None:
    """Plot 1300 K 10 ps NVE total energy drift comparison."""
    nve = anti_data["nve_1300k"]
    s2 = nve["single_2fs"]
    c2 = nve["committee_2fs"]

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.plot(
        s2["times_ps"], s2["etot_rel_mev_atom"],
        color="#2563eb", linewidth=1.6,
        label=f"最强微调单模型 (漂移={s2['drift_mev_atom_ps']:.3f} meV/atom/ps, 温差={s2['mean_abs_t_li_host_k']:.1f}K)",
    )
    ax.plot(
        c2["times_ps"], c2["etot_rel_mev_atom"],
        color="#dc2626", linewidth=1.6,
        label=f"微调均衡委员会 (漂移={c2['drift_mev_atom_ps']:.3f} meV/atom/ps, 温差={c2['mean_abs_t_li_host_k']:.1f}K)",
    )
    ax.set_xlabel("微正则系综 (NVE) 演化时间 (ps)")
    ax.set_ylabel("单原子总能相对初态偏移 (meV/atom)")
    ax.set_title("守恒防抖：1300 K 下 10 ps NVE 总能量漂移对比 (2.0 fs)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_structure_rmin(anti_data: dict, out_path: Path) -> None:
    """Plot 1300 K minimum interatomic distance envelope against collision threshold."""
    s_r = anti_data["antishake"]["s3_ft_single"]["r_min_1300k_series"]
    c_r = anti_data["antishake"]["s3_ft_committee"]["r_min_1300k_series"]
    x_s = np.linspace(0, 100, len(s_r))
    x_c = np.linspace(0, 100, len(c_r))

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.plot(x_s, s_r, color="#2563eb", alpha=0.75, linewidth=1.2, label=f"微调单模型 (下界={min(s_r):.2f} Å)")
    ax.plot(x_c, c_r, color="#16a34a", alpha=0.85, linewidth=1.4, label=f"微调委员会 (下界={min(c_r):.2f} Å)")
    ax.axhline(1.0, color="#ef4444", linestyle="--", linewidth=1.4, label="原子碰撞散架警戒线 (1.00 Å)")
    ax.set_xlabel("1300 K 模拟进程 (%)")
    ax.set_ylabel("体系最小原子间距 $r_{\\min}$ (Å)")
    ax.set_title("结构防抖：1300 K 高温轨迹最小原子间距下界监控")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_four_tier_ladder(anti_data: dict, out_path: Path) -> None:
    """Plot 900-1300 K sub-window CV_D (with 700 K marked finite-sampling) & Ea ladder."""
    a_s = anti_data["antishake"]["s3_ft_single"]
    a_c = anti_data["antishake"]["s3_ft_committee"]

    temps = sorted(int(k) for k in a_s["subwindow_cv_d"])
    x = np.arange(len(temps))
    cv_s = [a_s["subwindow_cv_d"][str(t)]["cv_d_pct"] if str(t) in a_s["subwindow_cv_d"] else a_s["subwindow_cv_d"][t]["cv_d_pct"] for t in temps]
    cv_c = [a_c["subwindow_cv_d"][str(t)]["cv_d_pct"] if str(t) in a_c["subwindow_cv_d"] else a_c["subwindow_cv_d"][t]["cv_d_pct"] for t in temps]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5))
    w = 0.35
    ax1.bar(x - w / 2, cv_s, width=w, color="#3b82f6", label="微调单模型")
    ax1.bar(x + w / 2, cv_c, width=w, color="#10b981", label="微调均衡委员会")
    x_labels = [f"{t} K\n(有限采样参考)" if t == 700 else f"{t} K\n(主证据)" for t in temps]
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=8.5)
    ax1.set_ylabel("子时间窗扩散系数变异系数 $CV_D$ (%)")
    ax1.set_title("宏观防抖：各温度扩散系数时间稳定性")
    ax1.legend(fontsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    tiers = ["V1零样本\n跨代委员会", "V1零样本\n#7单模型", "S3微调\n单模型", "S3微调\n均衡委员会"]
    ea_s = a_s["arrhenius"]["Ea_eV"]
    ea_c = a_c["arrhenius"]["Ea_eV"]
    eas = [0.1545, 0.2112, ea_s, ea_c]
    ax2.axhspan(0.19, 0.22, color="#c8e6c9", alpha=0.65, label="PBE-AIMD文献基准 (0.19-0.22 eV)")
    ax2.bar(tiers, eas, color=["#ef4444", "#60a5fa", "#3b82f6", "#10b981"], width=0.5)
    for i, v in enumerate(eas):
        ax2.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=9)
    ax2.set_ylabel("迁移激活能 $E_a$ (eV)")
    ax2.set_title("四级精度阶梯激活能对比")
    ax2.legend(fontsize=8.5, loc="lower right")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 Chinese anti-shake plotting on CPU.")
    parser.parse_args()
    cfg.ensure_s3_dirs()

    generated, skipped = [], []
    stack_json = cfg.S3_RUNS_DIR / "stacking" / "s3_stacking_summary.json"
    if stack_json.exists():
        p1 = cfg.S3_FIG_DIR / "fig_s3_1_tail_antishake.png"
        plot_tail_antishake(json.loads(stack_json.read_text(encoding="utf-8")), p1)
        generated.append(p1.name)
    else:
        skipped.append("fig_s3_1_tail_antishake.png")

    anti_json = cfg.S3_RUNS_DIR / "antishake" / "antishake_summary.json"
    if anti_json.exists():
        anti_data = json.loads(anti_json.read_text(encoding="utf-8"))
        for fname, fn in (
            ("fig_s3_2_nve_conservation.png", plot_nve_conservation),
            ("fig_s3_3_structure_rdf.png", plot_structure_rmin),
            ("fig_s3_4_four_tier_ladder.png", plot_four_tier_ladder),
        ):
            out_p = cfg.S3_FIG_DIR / fname
            fn(anti_data, out_p)
            generated.append(fname)
    else:
        skipped.extend(["fig_s3_2_nve_conservation.png", "fig_s3_3_structure_rdf.png", "fig_s3_4_four_tier_ladder.png"])

    print(f"[S3-PLOT-VERDICT] generated={len(generated)} -> {generated}")
    if skipped:
        print(f"[S3-PLOT-SKIP   ] waiting_for_data -> {skipped}")


if __name__ == "__main__":
    main()
