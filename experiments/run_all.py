"""Unified experiment runner: 4 modeling approaches x 3 environments (clean + Gaussian noise + control)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from control import controller_from_model, evaluate_controller
from envs import (
    ENV_SPECS,
    add_gaussian_noise,
    collect_episodes,
    stack_snapshots,
)
from models import BaseModel, build_all_models, wrap_angle
from plotting import plot_cross_env_summary, plot_environment_dashboard


NOISE_LEVELS = (0.0, 0.01, 0.02, 0.05, 0.07)
ROLLOUT_RMSE_CAP = 100.0


def _one_step_rmse(model: BaseModel, X_test: np.ndarray, Y_test: np.ndarray, U_test: np.ndarray) -> float:
    preds = np.column_stack([model.predict_step(X_test[:, i], U_test[:, i]) for i in range(X_test.shape[1])])
    diff = preds - Y_test
    for idx in model.angle_idx:
        diff[idx] = wrap_angle(diff[idx])
    return float(np.sqrt(np.mean(diff ** 2)))


def _rollout_metrics(
    model: BaseModel,
    test_episodes: list[dict[str, np.ndarray]],
    horizon: int = 20,
) -> tuple[float, float]:
    sq_errs = []
    divergent_count = 0
    max_mse = ROLLOUT_RMSE_CAP ** 2
    for ep in test_episodes:
        states, actions = ep["states"], ep["actions"]
        h = min(horizon, len(actions))
        if h < 1:
            continue
        pred = model.rollout(states[0], actions[:h])
        target = states[: h + 1]
        if not np.all(np.isfinite(pred)):
            divergent_count += 1
            sq_errs.append(max_mse)
            continue
        diff = pred - target
        for idx in model.angle_idx:
            diff[:, idx] = wrap_angle(diff[:, idx])
        sq_errs.append(min(float(np.mean(diff ** 2)), max_mse))
    if not sq_errs:
        return float("nan"), float("nan")
    return float(np.sqrt(np.mean(sq_errs))), divergent_count / len(sq_errs)


def run_environment(
    env_key: str,
    train_episodes: int = 30,
    test_episodes: int = 15,
    ep_horizon: int = 80,
    ctrl_horizon: int = 200,
    out_dir: Path = Path("results"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    spec = ENV_SPECS[env_key]
    print(f"\n=== Running {spec.label} ===")
    train_eps = collect_episodes(env_key, n_episodes=train_episodes, horizon=ep_horizon, seed=100)
    test_eps = collect_episodes(env_key, n_episodes=test_episodes, horizon=ep_horizon, seed=500)

    X_train_clean, _, _ = stack_snapshots(train_eps)
    X_test, Y_test, U_test = stack_snapshots(test_eps)
    coord_rms = np.maximum(np.sqrt(np.mean(X_train_clean ** 2, axis=1)), 1e-3)

    pred_rows = []
    ctrl_rows = []
    rollout_example: dict[str, np.ndarray] = {}
    control_trajs: dict[str, np.ndarray] = {}

    ex_ep = test_eps[0]
    h_ex = min(20, len(ex_ep["actions"]))
    ang_col = 0 if env_key == "pendulum" else 1
    rollout_example["True"] = ex_ep["states"][: h_ex + 1, ang_col]

    for noise_level in NOISE_LEVELS:
        noisy_train = add_gaussian_noise(train_eps, noise_level, coord_rms, seed=900 + int(noise_level * 1000))
        X_tr, Y_tr, U_tr = stack_snapshots(noisy_train)

        for model in build_all_models(env_key, spec.dt):
            if hasattr(model, "fit_episodes"):
                model.fit_episodes(noisy_train, window=4)
            else:
                model.fit(X_tr, Y_tr, U_tr)
            one_rmse = _one_step_rmse(model, X_test, Y_test, U_test)
            multi_rmse, divergence_rate = _rollout_metrics(model, test_eps)
            pred_rows.append({
                "env": env_key,
                "noise_level": noise_level,
                "model": model.name,
                "one_step_rmse": one_rmse,
                "multistep_rmse": multi_rmse,
                "rollout_divergence_rate": divergence_rate,
            })

            if noise_level == 0.0:
                pred_traj = model.rollout(ex_ep["states"][0], ex_ep["actions"][:h_ex])
                rollout_example[model.name] = pred_traj[:, ang_col]

            K = controller_from_model(model)
            ctrl_res = evaluate_controller(
                env_key,
                K,
                n_episodes=10,
                horizon=ctrl_horizon,
                seed=700,
                obs_noise_level=noise_level,
                coord_rms=coord_rms,
            )
            ctrl_rows.append({
                "env": env_key,
                "noise_level": noise_level,
                "model": model.name,
                "survival_rate": ctrl_res["survival_rate"],
                "stabilization_rate": ctrl_res["stabilization_rate"],
                "mean_steps": ctrl_res["mean_steps"],
                "mean_cost": ctrl_res["mean_cost"],
            })
            if noise_level == 0.0:
                control_trajs[model.name] = ctrl_res["sample_angles"]

    pred_df = pd.DataFrame(pred_rows)
    ctrl_df = pd.DataFrame(ctrl_rows)

    clean_pred_df = pred_df[pred_df["noise_level"] == 0.0]
    plot_environment_dashboard(
        env_key=env_key,
        env_label=spec.label,
        clean_pred_df=clean_pred_df,
        rollout_example=rollout_example,
        control_trajs=control_trajs,
        noise_df=pred_df,
        out_path=out_dir / "figures" / f"{env_key}_comparison.png",
    )
    print(clean_pred_df[["model", "one_step_rmse", "multistep_rmse"]].to_string(index=False))
    control_columns = ["model", "survival_rate", "stabilization_rate", "mean_steps", "mean_cost"]
    print(ctrl_df[ctrl_df["noise_level"] == 0.0][control_columns].to_string(index=False))
    return pred_df, ctrl_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run consolidated 4-model x 3-environment experiments.")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--train-episodes", type=int, default=30)
    parser.add_argument("--test-episodes", type=int, default=15)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "tables").mkdir(parents=True, exist_ok=True)
    (args.output / "figures").mkdir(parents=True, exist_ok=True)

    all_preds = []
    all_ctrls = []
    for env_key in ("pendulum", "cartpole", "double_pendulum"):
        p_df, c_df = run_environment(
            env_key,
            train_episodes=args.train_episodes,
            test_episodes=args.test_episodes,
            out_dir=args.output,
        )
        all_preds.append(p_df)
        all_ctrls.append(c_df)

    pred_all = pd.concat(all_preds, ignore_index=True)
    ctrl_all = pd.concat(all_ctrls, ignore_index=True)
    pred_all.to_csv(args.output / "tables" / "prediction_metrics.csv", index=False)
    ctrl_all.to_csv(args.output / "tables" / "control_metrics.csv", index=False)

    plot_cross_env_summary(pred_all, args.output / "figures" / "all_environments_summary.png")
    print(f"\nSaved tables and figures to {args.output.resolve()}")


if __name__ == "__main__":
    main()
