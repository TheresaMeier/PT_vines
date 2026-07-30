from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.signal import savgol_filter
from scipy.stats import rankdata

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

def estimate_eta_at_q(
  u: np.ndarray,
  *,
  q: float,
  rotation: Rotation = 0,
  min_exceedances: int = 20,
  eps: float = 1e-12,
) -> tuple[int, float]:
  """
  Ledford-Tawn eta estimate at selected q.

  After reflection to the lower-left corner, transform with reciprocal margins
  (unit-Pareto on the lower tail), set
      T_i = min(1/U_i, 1/V_i),
  and estimate the Hill tail index above threshold 1/q.
  """
  if not (0.0 < q < 1.0):
    raise ValueError("q must lie in (0, 1)")

  corner = reflect_to_corner(np.clip(u, eps, 1.0 - eps), rotation=rotation)

  x_star = 1.0 / np.clip(corner[:, 0], eps, 1.0)
  y_star = 1.0 / np.clip(corner[:, 1], eps, 1.0)
  t = np.minimum(x_star, y_star)

  threshold = 1.0 / q
  tex = t[t > threshold]
  k = int(tex.size)

  if k < min_exceedances:
    # return f"Too few exceedances above threshold 1/q for q={q}: {k} < {min_exceedances}"
    raise ValueError(
      f"Too few exceedances above threshold 1/q for q={q}: {k} < {min_exceedances}"
    )

  eta_hat = float(np.mean(np.log(tex / threshold)))
  if not np.isfinite(eta_hat) or eta_hat <= 0:
    raise ValueError("Nonpositive or nonfinite eta_hat")

  return k, eta_hat


def bootstrap_eta(
  u: np.ndarray,
  q: float,
  n_boot: int = 500,
  rotation: Rotation = 0,
  min_exceedances: int = 20,
  rng: np.random.Generator | None = None,
) -> tuple[float, np.ndarray]:
  """
  Bootstrap the eta for chosen q
  """

  if n_boot < 1:
    raise ValueError("n_boot must be at least 1")

  if rng is None:
    rng = np.random.default_rng()

  n = u.shape[0]

  eta = np.full(n_boot, np.nan, dtype=float)

  for b in range(n_boot):
    idx = rng.integers(0, n, size=n)
    u_boot = u[idx, :]

    try:
      eta_b = estimate_eta_at_q(
        u_boot,
        q=q,
        rotation=rotation,
        min_exceedances=min_exceedances,
      )
      eta[b] = eta_b[1]
    except ValueError:
      continue

  return (np.nanmedian(eta), np.nanpercentile(eta, [2.5, 97.5]))


@dataclass(frozen=True)
class ChiPathResult:
  chi_path: np.ndarray
  q_grid: np.ndarray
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
  chi_selected: float | None

def hill_chi_path(
  u: np.ndarray,
  *,
  q_grid: Iterable[float] = np.arange(0.01, 0.2, 0.01),
  rotation: Rotation = 0,
  min_exceedances: int = 1,
  eps: float = 1e-12,
) -> ChiPathResult:
  """
  Empirical tail-copula / chi path estimator (Schmidt-Stadtmüller style).

  For each threshold k = ceil(p * n), this computes

      chi_hat(k) = #{R1 <= k and R2 <= k} / k,

  where R1, R2 are the marginal ranks of the reflected corner data.

  Notes
  -----
  - This is a chi / tail-copula path, not a Ledford-Tawn eta estimator.
  - In the returned ChiPathResult:
      * chi_path stores chi_hat values
      * implied_q is the corresponding copula threshold k / n
  """
  u = np.asarray(u, dtype=float)
  if u.ndim != 2 or u.shape[1] != 2:
    raise ValueError("u must have shape (n, 2)")

  u = np.clip(u, eps, 1.0 - eps)
  corner = reflect_to_corner(u, rotation=rotation)

  n = corner.shape[0]

  # Actual marginal ranks, not argsort indices.
  r1 = rankdata(corner[:, 0], method="average")
  r2 = rankdata(corner[:, 1], method="average")

  if q_grid is None:
    # Small-threshold regime: k/n should be small.
    # q_max = min(0.10, 100.0 / n)
    # q_grid = np.arange(1.0 / n, q_max + 1e-12, 1.0 / n)
    q_grid = np.arange(0.001, 0.5, 0.001)
    # q_grid = np.arange(0.2, 0.01, -0.01)

  q_grid = np.asarray(list(q_grid), dtype=float)
  if np.any((q_grid <= 0.0) | (q_grid >= 1.0)):
    raise ValueError("q_grid values must lie in (0, 1)")
  # if np.any(np.diff(q_grid) <= 0):
  #     raise ValueError("q_grid must be strictly increasing")

  q_used = []
  chi_path = []
  thresholds_t = []
  implied_q = []
  exceedance_counts = []

  for q in q_grid:
    k = int(np.ceil(q * n))
    k = max(1, min(k, n))

    exceedances = int(np.sum((r1 <= k) & (r2 <= k)))
    if exceedances < min_exceedances:
      continue

    chi_hat = exceedances / k

    q_used.append(q)
    chi_path.append(chi_hat)
    thresholds_t.append(k)
    implied_q.append(k / n)
    exceedance_counts.append(exceedances)

  if len(chi_path) == 0:
    return ChiPathResult(None, None, None, None, None, rotation)
    # raise ValueError("No valid thresholds produced enough exceedances.")

  return ChiPathResult(
    chi_path=np.asarray(chi_path, dtype=float),
    q_grid=np.asarray(q_used, dtype=float),
    thresholds_t=np.asarray(thresholds_t, dtype=float),
    implied_q=np.asarray(implied_q, dtype=float),
    exceedance_counts=np.asarray(exceedance_counts, dtype=int),
    rotation=rotation,
  )


def find_plateau(
  chi_path: ChiPathResult,
  *,
  smooth: bool = False,
  smooth_window: int = 5,
  smooth_polyorder: int = 2,
  target: float | None = None,  # None for chi path
  tol: float = 0.02,
  min_run: int = 50,
  min_tail_count: int = 20,
  max_std: float = 0.01,  # flatness criterion
  min_level: float | None = None,  # optional, e.g. 0.02 for chi
) -> PlateauResult:

  chi = chi_path.chi_path
  q = chi_path.implied_q
  counts = chi_path.exceedance_counts

  if smooth:
    smooth_window = min(smooth_window, len(chi))
    chi = savgol_filter(chi, smooth_window, smooth_polyorder)

  if min_run < 1:
    raise ValueError("min_run must be at least 1")
  if len(chi) < min_run:
    return PlateauResult(False, None, None, None, None, None)

  for start in range(len(chi) - min_run + 1):
    end = start + min_run
    window = chi[start:end]
    count_window = counts[start:end]

    ok = np.all(count_window >= min_tail_count)
    ok = ok and (np.std(window, ddof=1) <= max_std)

    if target is not None:
      ok = ok and np.all(np.abs(window - target) <= tol)

    if min_level is not None:
      ok = ok and (np.nanmedian(window) >= min_level)

    if ok:
      plateau_value = float(np.nanmedian(window))
      return PlateauResult(
        found=True,
        start_idx=start,
        end_idx=end - 1,
        q_selected=float(q[end - 1]),
        chi_selected=plateau_value,
      )

  return PlateauResult(False, None, None, None, None)

def select_corner_q(
  u: np.ndarray,
  *,
  rotation: Rotation = 0,
  smooth: bool = False,
  smooth_window: int = 5,
  smooth_polyorder: int = 2,
  q_grid: Iterable[float] = np.arange(0.001, 0.5, 0.001),
  tol: float = 0.02,
  min_run: int = 50,
  min_exceedances_select: int = 1,
  min_exceedances_eta: int = 20,
  eps: float = 1e-12,
) -> tuple[ChiPathResult, PlateauResult, tuple[float, np.ndarray]]:
  """
  Convenience wrapper: estimate the eta-path and then locate the plateau.
  """
  path = hill_chi_path(
    u,
    q_grid=q_grid,
    rotation=rotation,
    min_exceedances=min_exceedances_select,
    eps=eps,
  )

  if path.chi_path is None or len(path.chi_path) < min_run:
    return path, PlateauResult(False, None, None, None, None), (None, None)

  plateau = find_plateau(
    path,
    tol=tol,
    min_run=min_run,
    smooth=smooth,
    smooth_window=smooth_window,
    smooth_polyorder=smooth_polyorder,
  )

  if plateau.found:
    eta = bootstrap_eta(
      u,
      q=plateau.q_selected,
      rotation=rotation,
      min_exceedances=min_exceedances_eta,
    )
    return path, plateau, eta
  return path, plateau, (None, None)