from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

import numpy as np

Rotation = Literal[0, 90, 180, 270]

def reflect_to_corner(u: np.ndarray, rotation: Rotation = 0) -> np.ndarray:
    """
    Reflect the chosen corner to the lower-left corner.

    rotation:
      0   -> lower-left
      90  -> lower-right
      180 -> upper-right
      270 -> upper-left
    """
    u = np.asarray(u, dtype=float)
    if u.ndim != 2 or u.shape[1] != 2:
        raise ValueError("u must have shape (n, 2)")

    if rotation == 0:
        return u
    if rotation == 90:
        return np.column_stack([1.0 - u[:, 0], u[:, 1]])
    if rotation == 180:
        return 1.0 - u
    if rotation == 270:
        return np.column_stack([u[:, 0], 1.0 - u[:, 1]])
    raise ValueError("rotation must be one of {0, 90, 180, 270}")

@dataclass(frozen=True)
class EtaPathResult:
    alpha_path: np.ndarray
    eta_path: np.ndarray
    p_grid: np.ndarray
    thresholds_t: np.ndarray
    implied_q: np.ndarray
    exceedance_counts: np.ndarray
    rotation: Rotation


@dataclass(frozen=True)
class PlateauResult:
    found: bool
    start_idx: int | None
    end_idx: int | None
    q_selected: float | None
    eta_selected: float | None
    alpha_selected: float | None


def hill_eta_path(
    u: np.ndarray,
    *,
    p_grid: Iterable[float] | None = None,
    rotation: Rotation = 0,
    min_exceedances: int = 20,
    eps: float = 1e-12,
) -> EtaPathResult:
    """
    Hill-type Ledford-Tawn path estimator.

    Steps:
      1) input pseudo-observations
      2) reflect chosen corner to lower-left
      3) transform to unit Pareto: X* = -1/log(U)
      4) T = min(X*, Y*)
      5) for each threshold quantile p in p_grid:
           u_p = quantile(T, p)
           alpha_hat(p) = mean(log(T_i / u_p) over T_i > u_p)
           eta_hat(p) = 1 / alpha_hat(p)

    Notes:
      - alpha is the tail index of T
      - eta = 1/alpha
      - implied_q = 1 / u_p  (roughly the copula cutoff corresponding to u_p)

    The path is indexed by p, so implied_q decreases as p increases.
    """
    u = np.asarray(u, dtype=float)
    if u.ndim != 2 or u.shape[1] != 2:
        raise ValueError("u must have shape (n, 2)")

    u = np.clip(u, eps, 1.0 - eps)
    corner = reflect_to_corner(u, rotation=rotation)
    
    # Lower-tail unit Pareto transform
    x_star = 1.0 / np.clip(corner[:, 0], eps, 1.0)
    y_star = 1.0 / np.clip(corner[:, 1], eps, 1.0)
    t = np.minimum(x_star, y_star)

    if p_grid is None:
        p_grid = np.arange(0.80, 0.99, 0.01)

    p_grid = np.asarray(list(p_grid), dtype=float)
    if np.any((p_grid <= 0.0) | (p_grid >= 1.0)):
        raise ValueError("p_grid values must lie in (0, 1)")
    if np.any(np.diff(p_grid) <= 0):
        raise ValueError("p_grid must be strictly increasing")

    p_used = []
    alpha_path = []
    eta_path = []
    thresholds_t = []
    implied_q = []
    exceedance_counts = []

    for p in p_grid:
        u0 = np.quantile(t, p)
        tex = t[t > u0]
        k = tex.size
        if k < min_exceedances:
            continue

        alpha_hat = float(np.mean(np.log(tex / u0)))
        if not np.isfinite(alpha_hat) or alpha_hat <= 0:
            continue

        eta_hat = 1.0 / alpha_hat

        p_used.append(p)
        alpha_path.append(alpha_hat)
        eta_path.append(eta_hat)
        thresholds_t.append(u0)
        implied_q.append(1.0 / u0)
        exceedance_counts.append(k)

    if len(alpha_path) == 0:
        raise ValueError("No valid thresholds produced enough exceedances.")

    return EtaPathResult(
        alpha_path=np.asarray(alpha_path, dtype=float),
        eta_path=np.asarray(eta_path, dtype=float),
        p_grid=np.asarray(p_used, dtype=float),
        thresholds_t=np.asarray(thresholds_t, dtype=float),
        implied_q=np.asarray(implied_q, dtype=float),
        exceedance_counts=np.asarray(exceedance_counts, dtype=int),
        rotation=rotation,
    )


def find_plateau(
    eta_path: EtaPathResult,
    *,
    tol: float = 0.05,
    min_run: int = 3,
    max_std: float | None = None,
) -> PlateauResult:
    """
    Find the first stable run in eta(p) near 1.

    Stability criterion for a window of length min_run:
      - all values within +/- tol of 1
      - optionally, window std <= max_std

    Returns the *largest q* in the first qualifying run.
    Since implied_q decreases as p increases, that is the first q in the run.
    """
    eta = eta_path.eta_path
    alpha = eta_path.alpha_path
    q = eta_path.implied_q

    if min_run < 1:
        raise ValueError("min_run must be at least 1")
    if len(eta) < min_run:
        return PlateauResult(False, None, None, None, None, None)

    for start in range(0, len(eta) - min_run + 1):
        window = eta[start : start + min_run]
        ok = np.all(np.abs(window - 1.0) <= tol)
        if max_std is not None:
            ok = ok and (np.std(window, ddof=1) <= max_std)

        if ok:
            end = start + min_run - 1
            return PlateauResult(
                found=True,
                start_idx=start,
                end_idx=end,
                q_selected=float(q[start]),
                eta_selected=float(eta[start]),
                alpha_selected=float(alpha[start]),
            )

    return PlateauResult(False, None, None, None, None, None)


def select_corner_q(
    u: np.ndarray,
    *,
    rotation: Rotation = 0,
    p_grid: Iterable[float] | None = None,
    tol: float = 0.05,
    min_run: int = 3,
    min_exceedances: int = 20,
    eps: float = 1e-12,
) -> tuple[EtaPathResult, PlateauResult]:
    """
    Convenience wrapper: estimate the eta-path and then locate the plateau.
    """
    path = hill_eta_path(
        u,
        p_grid=p_grid,
        rotation=rotation,
        min_exceedances=min_exceedances,
        eps=eps,
    )
    plateau = find_plateau(path, tol=tol, min_run=min_run)
    return path, plateau