"""Export the first archived test episode of the first refit at maximum drag."""
import csv
import json
from pathlib import Path

import numpy as np

from dmdc import OriginalDMDcModel
from structural_mismatch import ExpandedNonlinearModel, StructuredDragModel, evaluate, predict_batch, wrap_angle

root = Path("results/structural_mismatch/study")
archive = root / "trajectories/drag_2_repeat_0.npz"
table = root / "tables/model_metrics.csv"
config = json.loads((root / "config.json").read_text())
with np.load(archive) as arrays:
    train = arrays["train_states"]
    actions = arrays["train_actions"]
    test = arrays["test_states"]
    test_actions = arrays["test_actions"]

previous = train[:, :-1].reshape(-1, 2)
successor = train[:, 1:].reshape(-1, 2)
valid = (abs(previous[:, 1]) < 8 - 1e-6) & (abs(successor[:, 1]) < 8 - 1e-6)
rows = {}
with table.open() as stream:
    for row in csv.DictReader(stream):
        if row["repeat"] == "0" and float(row["drag"]) == 2 and row["protocol"] == "refit":
            rows[row["model"]] = row

models = {
    "DMDc": OriginalDMDcModel(),
    "Nonlinear features": ExpandedNonlinearModel(),
    "Incomplete physics": StructuredDragModel(),
    "Corrected physics": StructuredDragModel(include_drag=True),
}
models["Nonlinear features"].scales = np.maximum(np.sqrt(np.mean(
    models["Nonlinear features"].features(previous[valid], actions.reshape(-1, 1)[valid]) ** 2, axis=0
)), 1e-12)

paths = {}
diagnostics = {}
for label, model in models.items():
    row = rows[label]
    coefficients = np.array(json.loads(row["fitted_coefficients"]))
    assert int(row["fit_transitions"]) == int(valid.sum())
    if label == "DMDc":
        model.A, model.B = coefficients[:, :2], coefficients[:, 2:]
    else:
        model.coefficients = coefficients
    scales = json.loads(row["state_rms"])
    saved = evaluate(model, test, test_actions, scales, config["epsilon_radians"], config["coverage"])
    assert saved["reliable_horizon"] == int(row["test_reliable_horizon"]), label
    np.testing.assert_allclose(saved["penalized_rollout_rmse"], float(row["test_penalized_rollout_rmse"]), rtol=1e-10)
    path = [test[0, 0]]
    for action in test_actions[0]:
        path.append(predict_batch(model, path[-1][None], action[None])[0])
    path = np.array(path)
    error = path[1:] - test[0, 1:]
    error[:, 0] = wrap_angle(error[:, 0])
    crossings = np.flatnonzero(abs(error[:, 0]) > config["epsilon_radians"])
    name = "Expanded nonlinear" if label == "Nonlinear features" else label
    paths[name] = path.tolist()
    diagnostics[name] = {
        "first_violation": int(crossings[0]+1) if len(crossings) else None,
        "normalized_rollout_rmse": float(np.sqrt(np.mean((error / scales) ** 2))),
    }
    print(label, f'saved horizon={saved["reliable_horizon"]}', "replayed first violation=", diagnostics[name]["first_violation"])

replay = {
    "source": {"archive": str(archive), "coefficient_table": str(table), "repeat": 0, "test_episode": 0, "protocol": "refit"},
    "fit_transitions": int(valid.sum()),
    "forecast_horizon": test_actions.shape[1],
    "training_drag": 2,
    "evaluation_drag": 2,
    "truth": test[0].tolist(),
    "actions": test_actions[0].tolist(),
    "trajectories": paths,
    "metrics": diagnostics,
}
Path("web/src/savedPendulumReplay.json").write_text(json.dumps(replay, separators=(",", ":")) + "\n")
