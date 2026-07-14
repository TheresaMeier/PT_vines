"""Probit-transform local-likelihood Gaussian KDE (Geenens TLL, constant method).

Fitting probit-transforms copula-scale data, estimates the density there with a
bivariate Gaussian kernel and a ``(2, 2)`` bandwidth matrix, and back-transforms
to ``[0, 1]^2``. This is the paper's bulk estimator ``c_B`` and the building
block reused by the tail estimator.
"""

import torch
from torch import Tensor

from npptcop.bandwidth import select_bandwidth_constant
from npptcop.transforms import SQRT_2PI_INV, dnorm, qnorm

_CLAMP_EPS = 1e-6


class ProbitTLL:
  """Geenens (2017) probit-transform local-likelihood Gaussian KDE.

  ``density`` returns the raw probit-scale estimate ``f_hat`` (used by the tail
  estimator, which divides by its own ``phi`` factors); ``evaluate`` returns the
  back-transformed bulk copula density ``c_B(u) = f_hat(Phi^{-1} u) / (phi phi)``.
  """

  def __init__(
    self, bandwidth: Tensor | None = None, ridge: float = 0.0
  ) -> None:
    """Optionally fix the ``(2, 2)`` bandwidth; if ``None`` select it at fit.

    ``ridge`` is the non-negative diagonal regularization added to a *selected*
    bandwidth (ignored when an explicit ``bandwidth`` is given); see
    :func:`npptcop.bandwidth.select_bandwidth_constant`.
    """
    self.bandwidth = (
      None
      if bandwidth is None
      else torch.as_tensor(bandwidth, dtype=torch.float64)
    )
    self.ridge = ridge

  def fit(self, u: Tensor) -> "ProbitTLL":
    """Probit-transform ``u`` (shape ``(n, 2)`` in ``(0, 1)``), select/store the
    bandwidth, and cache the whitening factors used by ``density``.
    """
    u = torch.as_tensor(u, dtype=torch.float64)
    z_data = qnorm(u.clamp(_CLAMP_EPS, 1.0 - _CLAMP_EPS))
    bandwidth = (
      select_bandwidth_constant(z_data, ridge=self.ridge)
      if self.bandwidth is None
      else self.bandwidth.to(z_data)
    )
    chol = torch.linalg.cholesky(bandwidth)
    inv_chol = torch.linalg.inv(chol)
    self.bandwidth_ = bandwidth
    self._inv_chol = inv_chol
    self._det_inv_chol = torch.linalg.det(inv_chol)
    self._z_data_std = (inv_chol @ z_data.T).T
    return self

  def density(self, z: Tensor) -> Tensor:
    """Estimated probit-scale density ``f_hat`` at points ``z`` (``(m, 2)``)."""
    z = torch.as_tensor(z, dtype=torch.float64)
    z_eval_std = (self._inv_chol @ z.T).T
    diff = self._z_data_std.unsqueeze(0) - z_eval_std.unsqueeze(1)
    kernel = (
      torch.exp(-0.5 * (diff[..., 0] ** 2 + diff[..., 1] ** 2))
      * SQRT_2PI_INV
      * SQRT_2PI_INV
      * self._det_inv_chol
    )
    return kernel.mean(dim=1)

  def evaluate(self, u: Tensor) -> Tensor:
    """Bulk copula density ``c_B`` at copula points ``u`` (``(m, 2)``)."""
    u = torch.as_tensor(u, dtype=torch.float64)
    z = qnorm(u.clamp(_CLAMP_EPS, 1.0 - _CLAMP_EPS))
    return self.density(z) / (dnorm(z[:, 0]) * dnorm(z[:, 1]))

  def _plot_grid(
    self,
    margin_type: str,
    grid_size: int,
    margin_limits: tuple[float, float],
  ):
    import torch
    from scipy.stats import norm

    if margin_type == "norm":
      lo, hi = margin_limits
      z = torch.linspace(lo, hi, grid_size, dtype=torch.float64)
      z1, z2 = torch.meshgrid(z, z, indexing="xy")
      X = z1.detach().cpu().numpy()
      Y = z2.detach().cpu().numpy()

      u1 = torch.as_tensor(norm.cdf(X), dtype=torch.float64)
      u2 = torch.as_tensor(norm.cdf(Y), dtype=torch.float64)
      u_grid = torch.stack((u1.reshape(-1), u2.reshape(-1)), dim=1)
      return X, Y, u_grid, (lo, hi)

    x = torch.linspace(
      _CLAMP_EPS, 1.0 - _CLAMP_EPS, grid_size, dtype=torch.float64
    )
    u1, u2 = torch.meshgrid(x, x, indexing="xy")
    X = u1.detach().cpu().numpy()
    Y = u2.detach().cpu().numpy()
    u_grid = torch.stack((u1.reshape(-1), u2.reshape(-1)), dim=1)
    return X, Y, u_grid, (0.0, 1.0)

  def _plot_surface(self, margin_type: str, u_grid, X, Y):
    import numpy as np
    from scipy.stats import norm

    if margin_type == "norm":
      cop = self.evaluate(u_grid).reshape(X.shape).detach().cpu().numpy()
      adj = norm.pdf(X) * norm.pdf(Y)
      Z = cop * adj
      zlim = (0.0, max(0.4, 1.1 * float(np.max(Z))))
    else:
      Z = self.evaluate(u_grid).reshape(X.shape).detach().cpu().numpy()
      zlim = (0.0, max(3.0, 1.1 * float(np.max(Z))))

    if np.unique(Z).size == 1:
      Z = Z.copy()
      Z.flat[0] = 1.000001 * Z.flat[0]

    return Z, zlim

  def plot(
    self,
    type: str = "contour",
    margin_type: str = "norm",
    grid_size: int = 100,
    levels: int = 12,
    margin_limits: tuple[float, float] = (-3.0, 3.0),
    ax=None,
    filled: bool = False,
    show_data: bool = False,
    u: Tensor | None = None,
    **kwargs,
  ):
    if type != "contour":
      raise ValueError(f"Unsupported plot type: {type!r}")
    if margin_type not in {"norm", "copula"}:
      raise ValueError(f"Unsupported margin_type: {margin_type!r}")
    if not hasattr(self, "bandwidth_"):
      raise RuntimeError("ProbitTLL must be fit before plotting.")

    import matplotlib.pyplot as plt
    import numpy as np

    if ax is None:
      fig, ax = plt.subplots(figsize=(6, 5))
    else:
      fig = ax.figure

    X, Y, u_grid, lims = self._plot_grid(margin_type, grid_size, margin_limits)
    Z, zlim = self._plot_surface(margin_type, u_grid, X, Y)

    level_values = np.linspace(zlim[0], zlim[1], levels)

    if filled:
      ax.contourf(X, Y, Z, levels=level_values, **kwargs)
    else:
      ax.contour(X, Y, Z, levels=level_values, **kwargs)

    if show_data and u is not None:
      u = torch.as_tensor(u, dtype=torch.float64)
      if margin_type == "norm":
        z_data = qnorm(u.clamp(_CLAMP_EPS, 1.0 - _CLAMP_EPS))
        ax.scatter(
          z_data[:, 0].detach().cpu().numpy(),
          z_data[:, 1].detach().cpu().numpy(),
          s=8,
          alpha=0.25,
          linewidths=0.0,
        )
      else:
        ax.scatter(
          u[:, 0].detach().cpu().numpy(),
          u[:, 1].detach().cpu().numpy(),
          s=8,
          alpha=0.25,
          linewidths=0.0,
        )

    if margin_type == "norm":
      ax.set_xlabel(r"$z_1 = \Phi^{-1}(u_1)$")
      ax.set_ylabel(r"$z_2 = \Phi^{-1}(u_2)$")
      ax.set_xlim(*margin_limits)
      ax.set_ylim(*margin_limits)
    else:
      ax.set_xlabel(r"$u_1$")
      ax.set_ylabel(r"$u_2$")
      ax.set_xlim(0.0, 1.0)
      ax.set_ylim(0.0, 1.0)

    ax.set_title("ProbitTLL density contour")
    return fig, ax