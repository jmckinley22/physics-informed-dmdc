"""Metrics shared by model-validation and closed-loop experiments."""
import numpy as np

def prediction_metrics(truth, prediction, scale=None):
    truth, prediction = np.asarray(truth, float), np.asarray(prediction, float)
    if truth.shape != prediction.shape or truth.ndim < 1:
        raise ValueError("truth and prediction must have equal shapes")
    err = prediction - truth
    per_state = np.sqrt(np.mean(err**2, axis=0)) if err.ndim > 1 else np.array([np.sqrt(np.mean(err**2))])
    rmse = float(np.sqrt(np.mean(err**2)))
    if scale is None:
        scale = np.sqrt(np.mean(truth**2, axis=0))
    scale = np.asarray(scale, float)
    normalized = float(np.sqrt(np.mean((err / np.maximum(scale, np.finfo(float).eps))**2)))
    return {"rmse": rmse, "per_state_rmse": per_state, "normalized_rmse": normalized}

def closed_loop_cost(states, actions, Q, R):
    states, actions = np.asarray(states), np.asarray(actions)
    return float(sum(x @ Q @ x + u @ R @ u for x, u in zip(states, actions)))
