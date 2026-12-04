"""Shared-feature comparison for the omitted-drag benchmark."""
import numpy as np

from physics_informed import wrap_angle
from structural_mismatch import ExpandedNonlinearModel


class MatchedDragModel(ExpandedNonlinearModel):
    """Fit velocity increments in both variants, with optional free angle increments."""

    def __init__(self, constrained, dt=0.05):
        self.constrained = constrained
        self.dt = dt

    def fit(self, X, Xn, U):
        features = self.features(X.T, U.T)
        self.scales = np.maximum(np.sqrt(np.mean(features**2, axis=0)), 1e-12)
        design = features / self.scales
        velocity_delta = Xn[1] - X[1]
        target = velocity_delta[:, None]
        if not self.constrained:
            # Fit the residual after the exact semi-implicit update in both variants.
            angle_residual = wrap_angle(Xn[0] - X[0] - self.dt * Xn[1])
            target = np.column_stack((velocity_delta, angle_residual))
        self.coefficients, _, self.feature_rank, singular_values = np.linalg.lstsq(
            design, target, rcond=1e-10
        )
        self.condition_number = float(singular_values[0] / singular_values[-1])
        self.n_parameters = self.coefficients.size
        return self

    def predict_batch(self, x, u):
        increments = (self.features(x, u) / self.scales) @ self.coefficients
        velocity = np.clip(x[:, 1] + increments[:, 0], -8, 8)
        angle = x[:, 0] + self.dt * velocity
        if not self.constrained:
            angle += increments[:, 1]
        return np.column_stack((wrap_angle(angle), velocity))
