"""SVD-based Dynamic Mode Decomposition."""
from dataclasses import dataclass
import numpy as np

@dataclass
class DMDResult:
    A: np.ndarray
    eigenvalues: np.ndarray
    modes: np.ndarray
    singular_values: np.ndarray
    rank: int
    condition_number: float
    prediction_rmse: float

def fit_dmd(X: np.ndarray, X_next: np.ndarray, rank: int | None = None,
            rcond: float | None = None) -> DMDResult:
    """Fit x[k+1]=A x[k] from column snapshots using a truncated SVD."""
    X, X_next = np.asarray(X, float), np.asarray(X_next, float)
    if X.ndim != 2 or X_next.shape != X.shape or X.shape[1] == 0:
        raise ValueError("X and X_next must be nonempty matrices with equal shapes")
    U, s, Vh = np.linalg.svd(X, full_matrices=False)
    tol = np.finfo(float).eps * max(X.shape) * s[0] if rcond is None else rcond * s[0]
    numerical = int(np.sum(s > tol))
    r = numerical if rank is None else rank
    if not isinstance(r, (int, np.integer)) or r < 1 or r > numerical:
        raise ValueError(f"rank must be between 1 and numerical rank {numerical}")
    A = (X_next @ Vh[:r].T / s[:r]) @ U[:, :r].T
    vals, vecs = np.linalg.eig(A)
    rmse = float(np.sqrt(np.mean((X_next - A @ X) ** 2)))
    return DMDResult(A, vals, vecs, s, r, float(s[0] / s[r - 1]), rmse)
