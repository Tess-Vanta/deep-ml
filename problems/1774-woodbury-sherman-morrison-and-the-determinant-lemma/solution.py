import numpy as np


def woodbury_solve(sigma_diag, X, B):
    """Solve (diag(sigma_diag) + X X^T) Z = B without forming the n x n matrix.

    sigma_diag: (n,) positive, X: (n, k), B: (n,) or (n, m). Cost O(nk^2 + k^3 + nkm).
    """
    d = np.asarray(sigma_diag, dtype=float)
    if not np.all(d > 0):
        raise ValueError("sigma_diag must be strictly positive")
    Dinv_X = X / d[:, None]
    Dinv_B = B / (d if B.ndim == 1 else d[:, None])

    # Capacitance matrix: I_k + X^T D^-1 X (SPD, so Cholesky is safe)
    C = np.eye(X.shape[1]) + X.T @ Dinv_X
    L = np.linalg.cholesky(C)
    W = np.linalg.solve(L.T, np.linalg.solve(L, X.T @ Dinv_B))
    return Dinv_B - Dinv_X @ W


def _rank_one_denom(Ainv_u, v):
    """1 + v^T A^-1 u, raising if it is zero up to rounding."""
    s = v @ Ainv_u
    denom = 1.0 + s
    if abs(denom) <= 1e-12 * max(1.0, abs(s)):
        raise ValueError("A + u v^T is singular")
    return denom


def sherman_morrison(A_inv, u, v):
    """Return (A + u v^T)^-1 given A^-1. Cost O(n^2)."""
    Ainv_u = A_inv @ u
    vT_Ainv = v @ A_inv
    return A_inv - np.outer(Ainv_u, vT_Ainv) / _rank_one_denom(Ainv_u, v)


def logdet_rank_one_update(logdet_A, A_inv, u, v):
    """Return log det(A + u v^T) given log det A and A^-1. Cost O(n^2)."""
    denom = _rank_one_denom(A_inv @ u, v)
    if denom <= 0:
        raise ValueError("det(A + u v^T) is not positive; log det is undefined")
    return logdet_A + np.log(denom)