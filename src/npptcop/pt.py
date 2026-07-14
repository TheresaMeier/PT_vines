from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pyvinecopulib as pv
import torch
from torch import Tensor

from npptcop.kde import ProbitTLL
from npptcop.parametric import ParametricTailCopula
from npptcop.tail import _ROTATIONS, TailCopula

BodyKind = Literal["tll", "parametric"]
TailKind = Literal["tll", "neg_logistic", "logistic", "husler_reiss", "dirichlet"]


def _as_2d_tensor(u: Tensor | np.ndarray) -> tuple[Tensor, bool]:
  """Convert input to float64 tensor with shape (n, 2)."""
  x = torch.as_tensor(u, dtype=torch.float64)
  single_point = False

  if x.ndim == 1:
    if x.shape[0] != 2:
      raise ValueError(f"expected shape (2,) or (n, 2), got {tuple(x.shape)}")
    x = x.unsqueeze(0)
    single_point = True
  elif x.ndim == 2:
    if x.shape[1] != 2:
      raise ValueError(f"expected shape (n, 2), got {tuple(x.shape)}")
  else:
    raise ValueError(f"expected 1D or 2D input, got ndim={x.ndim}")

  return x, single_point


def _reflect(u: Tensor, rotation: int) -> Tensor:
  """Map the chosen corner onto the lower-left corner."""
  if rotation == 90:
    return torch.stack((1.0 - u[:, 0], u[:, 1]), dim=1)
  if rotation == 180:
    return 1.0 - u
  if rotation == 270:
    return torch.stack((u[:, 0], 1.0 - u[:, 1]), dim=1)
  return u


def _lower_left_alpha(u_corner: Tensor, q: float, eps: float) -> Tensor:
  """Linear blend weight in the transition band q-eps < max(u,v) < q."""
  if eps <= 0.0:
    raise ValueError("eps must be positive for a smooth transition")

  r = torch.maximum(u_corner[:, 0], u_corner[:, 1])
  alpha = torch.zeros_like(r)

  inner = r <= (q - eps)
  band = (r > (q - eps)) & (r < q)

  alpha[inner] = 1.0
  alpha[band] = (q - r[band]) / eps
  return alpha


def _fit_parametric_body(u: Tensor) -> pv.Bicop:
  """Fit the best parametric body copula, excluding TLL."""
  family_set = [
    fam
    for fam in pv.BicopFamily.__members__.values()
    if fam != pv.BicopFamily.tll
  ]
  controls = pv.FitControlsBicop(family_set=family_set)
  return pv.Bicop.from_data(data=np.asfortranarray(u.numpy()), controls=controls)


@dataclass(frozen=True)
class PTFit:
  """Small summary of a fitted PT model."""

  q: float
  p: float
  k: int
  n: int
  body_kind: str
  tail_family: str
  rotation: int
  smooth_eps: float


class PiecewiseTailCopula:
  """Piecewise copula model with a body estimator and a tail estimator.

  The model is fit once and then evaluated on any new dataset or grid.

  Args:
    q: tail cutoff in (0, 1).
    body_kind: "tll" or "parametric".
    tail_family: "tll" or one of the four parametric tail families:
      "neg_logistic", "logistic", "husler_reiss", "dirichlet".
    rotation: corner selector in {0, 90, 180, 270}.
    smooth_eps: 0.0 for hard stitching; positive for linear smoothing.
    ridge: ridge regularization for TLL fits.
  """

  def __init__(
    self,
    q: float,
    body_kind: BodyKind,
    tail_family: TailKind,
    rotation: int = 0,
    smooth_eps: float = 0.0,
    ridge: float = 0.0,
  ) -> None:
    if not 0.0 < q < 1.0:
      raise ValueError(f"q must lie in (0, 1), got {q}")
    if rotation not in _ROTATIONS:
      raise ValueError(f"rotation must be one of {_ROTATIONS}, got {rotation}")
    if smooth_eps < 0.0:
      raise ValueError(f"smooth_eps must be non-negative, got {smooth_eps}")
    if body_kind not in ("tll", "parametric"):
      raise ValueError(f"body_kind must be 'tll' or 'parametric', got {body_kind!r}")
    if tail_family not in ("tll", "neg_logistic", "logistic", "husler_reiss", "dirichlet"):
      raise ValueError(
        "tail_family must be 'tll' or one of "
        "('neg_logistic', 'logistic', 'husler_reiss', 'dirichlet')"
      )

    self.q = float(q)
    self.body_kind = body_kind
    self.tail_family = tail_family
    self.rotation = rotation
    self.smooth_eps = float(smooth_eps)
    self.ridge = float(ridge)

    self._body: ProbitTLL | pv.Bicop | None = None
    self._tail: TailCopula | ParametricTailCopula | None = None
    self._n: int | None = None
    self._k: int | None = None
    self._p: float | None = None

  def fit(self, u: Tensor | np.ndarray) -> PiecewiseTailCopula:
    """Fit body and tail estimators on the same training sample."""
    u_t, _ = _as_2d_tensor(u)

    if self.body_kind == "tll":
      self._body = ProbitTLL(ridge=self.ridge).fit(u_t)
    else:
      self._body = _fit_parametric_body(u_t)

    if self.tail_family == "tll":
      self._tail = TailCopula(
        self.q,
        rotation=self.rotation,
        ridge=self.ridge,
      ).fit(u_t)
    else:
      self._tail = ParametricTailCopula(
        self.tail_family,
        self.q,
        rotation=self.rotation,
      ).fit(u_t)

    tail_fit = self._tail.fit_
    self._n = tail_fit.n
    self._k = tail_fit.k
    self._p = tail_fit.p
    return self

  def _body_density(self, u: Tensor) -> Tensor:
    if self._body is None:
      raise RuntimeError("model is not fit yet")

    if self.body_kind == "tll":
      return self._body.evaluate(u)  # type: ignore[union-attr]

    u_np = u.detach().cpu().numpy()
    return torch.as_tensor(self._body.pdf(u_np), dtype=torch.float64)  # type: ignore[union-attr]

  def _tail_density_on_eval_points(self, u_corner: Tensor) -> Tensor:
    if self._tail is None:
      raise RuntimeError("model is not fit yet")

    s = u_corner / self.q
    return self._tail.c(s)  # type: ignore[union-attr]

  def evaluate(self, u: Tensor | np.ndarray) -> Tensor:
    """Evaluate the stitched copula density on new points."""
    u_t, single_point = _as_2d_tensor(u)
    body = self._body_density(u_t)

    u_corner = _reflect(u_t, self.rotation)

    if self.smooth_eps == 0.0:
      tail_mask = (u_corner[:, 0] <= self.q) & (u_corner[:, 1] <= self.q)
      out = body.clone()
      if int(tail_mask.sum()) > 0:
        out[tail_mask] = self._tail_density_on_eval_points(u_corner[tail_mask])
    else:
      alpha = _lower_left_alpha(u_corner, self.q, self.smooth_eps)
      band_mask = alpha > 0
      out = body.clone()
      if int(band_mask.sum()) > 0:
        tail_vals = body.clone()
        tail_vals[band_mask] = self._tail_density_on_eval_points(u_corner[band_mask])
        out = alpha * tail_vals + (1.0 - alpha) * body

    return out[0] if single_point else out

  def c(self, u: Tensor | np.ndarray) -> Tensor:
    """Alias for evaluate(u)."""
    return self.evaluate(u)

  def density_grid(
    self,
    grid: Tensor,
  ) -> Tensor:
    """
    Evaluate the raw PT density on a Cartesian grid.
    """

    vals = self.evaluate(grid)

    grid_size = np.sqrt(grid.shape[0])

    return vals.reshape((int(grid_size), int(grid_size)))

  @property
  def fit_(self) -> PTFit:
    if self._p is None or self._k is None or self._n is None:
      raise RuntimeError("model is not fit yet")
    return PTFit(
      q=self.q,
      p=self._p,
      k=self._k,
      n=self._n,
      body_kind=self.body_kind,
      tail_family=self.tail_family,
      rotation=self.rotation,
      smooth_eps=self.smooth_eps,
    )


def PT_TLL_TLL(
  q: float,
  rotation: int = 0,
  smooth_eps: float = 0.0,
  ridge: float = 0.0,
) -> PiecewiseTailCopula:
  return PiecewiseTailCopula(
    q=q,
    body_kind="tll",
    tail_family="tll",
    rotation=rotation,
    smooth_eps=smooth_eps,
    ridge=ridge,
  )


def PT_TLL_NegLog(
  q: float,
  rotation: int = 0,
  smooth_eps: float = 0.0,
  ridge: float = 0.0,
) -> PiecewiseTailCopula:
  return PiecewiseTailCopula(
    q=q,
    body_kind="tll",
    tail_family="neg_logistic",
    rotation=rotation,
    smooth_eps=smooth_eps,
    ridge=ridge,
  )


def PT_TLL_Logistic(
  q: float,
  rotation: int = 0,
  smooth_eps: float = 0.0,
  ridge: float = 0.0,
) -> PiecewiseTailCopula:
  return PiecewiseTailCopula(
    q=q,
    body_kind="tll",
    tail_family="logistic",
    rotation=rotation,
    smooth_eps=smooth_eps,
    ridge=ridge,
  )


def PT_TLL_HuslerReiss(
  q: float,
  rotation: int = 0,
  smooth_eps: float = 0.0,
  ridge: float = 0.0,
) -> PiecewiseTailCopula:
  return PiecewiseTailCopula(
    q=q,
    body_kind="tll",
    tail_family="husler_reiss",
    rotation=rotation,
    smooth_eps=smooth_eps,
    ridge=ridge,
  )


def PT_TLL_Dirichlet(
  q: float,
  rotation: int = 0,
  smooth_eps: float = 0.0,
  ridge: float = 0.0,
) -> PiecewiseTailCopula:
  return PiecewiseTailCopula(
    q=q,
    body_kind="tll",
    tail_family="dirichlet",
    rotation=rotation,
    smooth_eps=smooth_eps,
    ridge=ridge,
  )


def PT_Param_TLL(
  q: float,
  rotation: int = 0,
  smooth_eps: float = 0.0,
  ridge: float = 0.0,
) -> PiecewiseTailCopula:
  return PiecewiseTailCopula(
    q=q,
    body_kind="parametric",
    tail_family="tll",
    rotation=rotation,
    smooth_eps=smooth_eps,
    ridge=ridge,
  )


def PT_Param_NegLog(
  q: float,
  rotation: int = 0,
  smooth_eps: float = 0.0,
  ridge: float = 0.0,
) -> PiecewiseTailCopula:
  return PiecewiseTailCopula(
    q=q,
    body_kind="parametric",
    tail_family="neg_logistic",
    rotation=rotation,
    smooth_eps=smooth_eps,
    ridge=ridge,
  )


def PT_Param_Logistic(
  q: float,
  rotation: int = 0,
  smooth_eps: float = 0.0,
  ridge: float = 0.0,
) -> PiecewiseTailCopula:
  return PiecewiseTailCopula(
    q=q,
    body_kind="parametric",
    tail_family="logistic",
    rotation=rotation,
    smooth_eps=smooth_eps,
    ridge=ridge,
  )


def PT_Param_HuslerReiss(
  q: float,
  rotation: int = 0,
  smooth_eps: float = 0.0,
  ridge: float = 0.0,
) -> PiecewiseTailCopula:
  return PiecewiseTailCopula(
    q=q,
    body_kind="parametric",
    tail_family="husler_reiss",
    rotation=rotation,
    smooth_eps=smooth_eps,
    ridge=ridge,
  )


def PT_Param_Dirichlet(
  q: float,
  rotation: int = 0,
  smooth_eps: float = 0.0,
  ridge: float = 0.0,
) -> PiecewiseTailCopula:
  return PiecewiseTailCopula(
    q=q,
    body_kind="parametric",
    tail_family="dirichlet",
    rotation=rotation,
    smooth_eps=smooth_eps,
    ridge=ridge,
  )