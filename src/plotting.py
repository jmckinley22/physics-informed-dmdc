"""Comparison plots across the four modeling approaches and three environments."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_COLORS = {
    "DMD (no control)": "#7f7f7f",
    "DMDc": "#1f77b4",
    "Nonlinear Features": "#ff7f0e",
    "Physics-Informed DMDc": "#2ca02c",
}


def plot_environment_dashboard(
    env_key: str,
    env_label: str,
    clean_pred_df: pd.DataFrame,
    rollout_example: dict[str, np.ndarray],
    control_trajs: dict[str, np.ndarray],
    noise_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Create a 2x2 comparison figure for one environment."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(f"{env_label}: 4-Model Comparison", fontsize=14, fontweight="bold")

    # Panel A: Clean 1-step vs 20-step RMSE
    ax = axes[0, 0]
    models = clean_pred_df["model"].tolist()
    x_pos = np.arange(len(models))
    width = 0.36
    ax.bar(x_pos - width / 2, clean_pred_df["one_step_rmse"], width, label="1-Step RMSE", color="#4c72b0")
    ax.bar(x_pos + width / 2, clean_pred_df["multistep_rmse"], width, label="20-Step Rollout RMSE", color="#dd8452")
    ax.set_yscale("log")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(models, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("RMSE (log scale)")
    ax.set_title("A. Clean Open-Loop Prediction Error")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Sample 20-step open-loop angle rollout
    ax = axes[0, 1]
    true_traj = rollout_example["True"]
    steps = np.arange(len(true_traj))
    ax.plot(steps, true_traj, "k-", lw=2.2, label="True")
    for name, traj in rollout_example.items():
        if name == "True":
            continue
        ax.plot(steps[: len(traj)], traj, lw=1.6, linestyle="--", color=MODEL_COLORS.get(name), label=name)
    ax.set_xlabel("Step")
    ax.set_ylabel("Primary Angle (rad)")
    ax.set_title("B. 20-Step Open-Loop Angle Rollout")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel C: Closed-loop control angle trajectory
    ax = axes[1, 0]
    for name, angles in control_trajs.items():
        t = np.arange(len(angles))
        lw = 2.0 if name == "Physics-Informed DMDc" else 1.4
        ax.plot(t, angles, lw=lw, color=MODEL_COLORS.get(name), label=name)
    ax.set_xlabel("Step")
    ax.set_ylabel("Primary Angle (rad)")
    ax.set_title("C. Closed-Loop Control Stabilization")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel D: Gaussian observation noise robustness
    ax = axes[1, 1]
    for name, grp in noise_df.groupby("model", sort=False):
        ax.plot(
            grp["noise_level"] * 100.0,
            grp["one_step_rmse"],
            marker="o",
            lw=1.8,
            color=MODEL_COLORS.get(name),
            label=name,
        )
    ax.set_yscale("log")
    ax.set_xlabel("Gaussian Observation Noise (% of Coord RMS)")
    ax.set_ylabel("Clean Test 1-Step RMSE (log)")
    ax.set_title("D. Robustness to Gaussian Observation Noise")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_cross_env_summary(
    noise_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Create a 1x3 summary of prediction RMSE under Gaussian observation noise."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    envs = ["pendulum", "cartpole", "double_pendulum"]
    env_titles = {"pendulum": "Pendulum", "cartpole": "CartPole", "double_pendulum": "Double Pendulum"}

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    fig.suptitle("Robustness to Gaussian Observation Noise Across Environments", fontsize=13, fontweight="bold")

    for col, env_key in enumerate(envs):
        ax = axes[col]
        sub_n = noise_df[noise_df["env"] == env_key]
        for name, grp in sub_n.groupby("model", sort=False):
            ax.plot(
                grp["noise_level"] * 100.0,
                grp["one_step_rmse"],
                marker="o",
                lw=1.7,
                color=MODEL_COLORS.get(name),
                label=name,
            )
        ax.set_yscale("log")
        ax.set_xlabel("Gaussian Noise (% RMS)")
        if col == 0:
            ax.set_ylabel("Clean Test 1-Step RMSE (log)")
        ax.set_title(env_titles[env_key])
        ax.grid(alpha=0.3)
        if col == 2:
            ax.legend(fontsize=8, loc="lower right")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
