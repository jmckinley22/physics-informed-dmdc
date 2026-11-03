"""Discrete-time LQR with controllability and solver diagnostics."""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_discrete_are

@dataclass
class LQRResult:
    K: np.ndarray
    riccati: np.ndarray
    closed_loop_eigenvalues: np.ndarray
    controllability_rank: int
    stable: bool

def controllability_matrix(A, B):
    n = A.shape[0]
    return np.hstack([np.linalg.matrix_power(A, k) @ B for k in range(n)])

def design_lqr(A, B, Q, R, require_stable=False):
    A, B, Q, R = map(lambda x: np.asarray(x, float), (A, B, Q, R))
    n, m = A.shape[0], B.shape[1]
    if A.shape != (n, n) or B.shape[0] != n or Q.shape != (n, n) or R.shape != (m, m):
        raise ValueError("incompatible LQR matrix dimensions")
    rank = int(np.linalg.matrix_rank(controllability_matrix(A, B)))
    P = solve_discrete_are(A, B, Q, R)
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    eig = np.linalg.eigvals(A - B @ K)
    stable = bool(np.max(np.abs(eig)) < 1.0)
    if require_stable and (rank < n or not stable):
        raise ValueError(f"LQR unsuitable: controllability rank {rank}/{n}, closed-loop stable={stable}")
    return LQRResult(K, P, eig, rank, stable)

def lqr_action(result, state, low, high, reference=None):
    delta = np.asarray(state, float) if reference is None else np.asarray(state, float) - np.asarray(reference, float)
    return np.clip(-result.K @ delta, low, high)
