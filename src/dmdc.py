"""DMD with control, including known-B and joint A/B estimation."""
from dataclasses import dataclass
import time
import numpy as np

@dataclass
class DMDcResult:
    A: np.ndarray
    B: np.ndarray
    A_reduced: np.ndarray | None
    B_reduced: np.ndarray | None
    basis: np.ndarray | None
    singular_values: np.ndarray
    output_singular_values: np.ndarray | None
    eigenvalues: np.ndarray
    modes: np.ndarray
    p: int
    r: int
    condition_number: float
    reconstruction_rmse: float
    prediction_rmse: float
    fit_seconds: float
    affine_offset: np.ndarray | None = None

def _snapshots(X, X_next, U):
    X, X_next, U = np.asarray(X, float), np.asarray(X_next, float), np.asarray(U, float)
    if X.ndim != 2 or X_next.shape != X.shape or U.ndim != 2 or U.shape[1] != X.shape[1] or X.shape[1] == 0:
        raise ValueError("X, X_next, U must be matrices sharing a nonzero snapshot count")
    return X, X_next, U

def _rank(s, shape, rank):
    tol = np.finfo(float).eps * max(shape) * s[0]
    numerical = int(np.sum(s > tol)) if len(s) else 0
    rr = numerical if rank is None else rank
    if not isinstance(rr, (int, np.integer)) or rr < 1 or rr > numerical:
        raise ValueError(f"requested rank {rr} outside numerical range 1..{numerical}")
    return int(rr)

def _validate_rank(rank, maximum, name):
    if rank is not None and (not isinstance(rank, (int, np.integer)) or rank < 1 or rank > maximum):
        raise ValueError(f"{name} must be an integer in 1..{maximum}")

def fit_dmdc(X, X_next, U, p=None, r=None, affine=False) -> DMDcResult:
    """Estimate [A B] jointly from Omega=[X; U], paper Eqs. 25-30."""
    t0 = time.perf_counter()
    X, X_next, U = _snapshots(X, X_next, U)
    Omega = np.vstack((X, U, np.ones((1, X.shape[1]))) if affine else (X, U))
    _validate_rank(p, min(Omega.shape), "p")
    u, s, vh = np.linalg.svd(Omega, full_matrices=False)
    p = _rank(s, Omega.shape, p)
    G = (X_next @ vh[:p].T / s[:p]) @ u[:, :p].T
    n = X.shape[0]
    A, B = G[:, :n], G[:, n:n + U.shape[0]]
    offset = G[:, -1] if affine else None
    uo, so, _ = np.linalg.svd(X_next, full_matrices=False)
    _validate_rank(r, min(X_next.shape), "r")
    r = _rank(so, X_next.shape, r)
    basis = uo[:, :r]
    Ar, Br = basis.T @ A @ basis, basis.T @ B
    vals, vecs = np.linalg.eig(Ar)
    err = X_next - A @ X - B @ U - (offset[:, None] if affine else 0.0)
    rmse = float(np.sqrt(np.mean(err**2)))
    return DMDcResult(A, B, Ar, Br, basis, s, so, vals, basis @ vecs, p, r,
                      float(s[0] / s[p - 1]), rmse, rmse, time.perf_counter() - t0, offset)

def fit_dmdc_known_B(X, X_next, U, B, rank=None):
    X, X_next, U = _snapshots(X, X_next, U)
    B = np.asarray(B, float)
    if B.shape != (X.shape[0], U.shape[0]):
        raise ValueError("B shape must be (state dimension, input dimension)")
    adjusted = X_next - B @ U
    u, s, vh = np.linalg.svd(X, full_matrices=False)
    rr = _rank(s, X.shape, rank)
    return (adjusted @ vh[:rr].T / s[:rr]) @ u[:, :rr].T

def reduced_prediction(result: DMDcResult, x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Project full x, evolve reduced coordinates, and lift to full state."""
    return result.basis @ (result.A_reduced @ (result.basis.T @ x) + result.B_reduced @ u)


class OriginalDMDcModel:
    """Named stateful interface to the original joint SVD DMDc estimator."""
    def __init__(self, p=None, r=None, affine=False):
        self.p, self.r, self.affine = p, r, affine
        self.result = None

    def fit(self, X, X_next, U):
        self.result = fit_dmdc(X, X_next, U, p=self.p, r=self.r, affine=self.affine)
        self.A, self.B = self.result.A, self.result.B
        self.fit_seconds = self.result.fit_seconds
        self.condition_number = self.result.condition_number
        self.n_parameters = int(self.A.size + self.B.size + (0 if self.result.affine_offset is None else self.result.affine_offset.size))
        return self

    def predict_step(self, x, u):
        if self.result is None:
            raise RuntimeError("model must be fit before prediction")
        y = self.A @ np.asarray(x, float) + self.B @ np.asarray(u, float)
        if self.result.affine_offset is not None:
            y = y + self.result.affine_offset
        return y

    def linearize(self, x0=None, u0=None):
        if self.result is None:
            raise RuntimeError("model must be fit before linearization")
        # Affine terms shift the equilibrium but do not alter local Jacobians.
        return self.A.copy(), self.B.copy()
