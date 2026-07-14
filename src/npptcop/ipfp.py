from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class CopulaProjector:
  """
  Log-domain Iterative Proportional Fitting (IPFP) projection.

  Projects a positive density defined on a rectangular grid onto the
  space of valid copula densities by enforcing uniform marginals.

  Parameters
  ----------
  row_widths
      Width of each row (u-direction).

  col_widths
      Width of each column (v-direction).

  iters
      Maximum number of IPFP iterations.

  tol
      Convergence tolerance.

  eps
      Numerical floor to avoid log(0).

  max_log_value
      Clamp value in log-space for numerical stability.
  """

  row_widths: Tensor
  col_widths: Tensor

  iters: int = 50
  tol: float = 1e-12
  eps: float = 1e-12
  max_log_value: float = 20.0

  def __post_init__(self):

    self.row_widths = torch.as_tensor(
      self.row_widths,
      dtype=torch.float64,
    ).clone()

    self.col_widths = torch.as_tensor(
      self.col_widths,
      dtype=torch.float64,
    ).clone()

    if self.row_widths.ndim != 1:
      raise ValueError("row_widths must be one-dimensional.")

    if self.col_widths.ndim != 1:
      raise ValueError("col_widths must be one-dimensional.")

    if len(self.row_widths) == 0:
      raise ValueError("row_widths cannot be empty.")

    if len(self.col_widths) == 0:
      raise ValueError("col_widths cannot be empty.")

    self.row_widths = self.row_widths.clamp_min(self.eps)
    self.col_widths = self.col_widths.clamp_min(self.eps)

    self.log_row_target = self.row_widths.log()
    self.log_col_target = self.col_widths.log()

  # ------------------------------------------------------------------
  # Constructors
  # ------------------------------------------------------------------

  @classmethod
  def uniform(
    cls,
    grid_size: int,
    **kwargs,
  ) -> "CopulaProjector":
    """
    Create a projector for a uniform grid.
    """

    delta = 1.0 / grid_size

    return cls(
      row_widths=torch.full(
        (grid_size,),
        delta,
        dtype=torch.float64,
      ),
      col_widths=torch.full(
        (grid_size,),
        delta,
        dtype=torch.float64,
      ),
      **kwargs,
    )

  @classmethod
  def from_widths(
    cls,
    row_widths,
    col_widths,
    **kwargs,
  ) -> "CopulaProjector":
    """
    Create a projector from arbitrary row and column widths.
    """

    return cls(
      row_widths=row_widths,
      col_widths=col_widths,
      **kwargs,
    )

  # ------------------------------------------------------------------
  # Projection
  # ------------------------------------------------------------------

  def project(
    self,
    density: Tensor,
  ) -> Tensor:
    """
    Project a positive density to a valid copula density.

    Parameters
    ----------
    density
        Density matrix of shape (m,n).

    Returns
    -------
    Tensor
        Projected density with uniform marginals.
    """

    density = torch.as_tensor(
      density,
      dtype=torch.float64,
    )

    if density.ndim != 2:
      raise ValueError("density must have shape (m,n).")

    m, n = density.shape

    if m != len(self.row_widths):
      raise ValueError("density rows do not match row_widths.")

    if n != len(self.col_widths):
      raise ValueError("density columns do not match col_widths.")

    # ----------------------------------------------------------
    # Convert density to cell masses
    # ----------------------------------------------------------

    mass0 = (
      density.clamp_min(self.eps)
      * self.row_widths[:, None]
      * self.col_widths[None, :]
    )

    logM0 = mass0.log().clamp(
      -self.max_log_value,
      self.max_log_value,
    )

    # dual potentials
    a = torch.zeros_like(self.row_widths)
    b = torch.zeros_like(self.col_widths)

    for _ in range(self.iters):
      # row update
      log_rows = torch.logsumexp(
        logM0 + a[:, None] + b[None, :],
        dim=1,
      )

      a = (a + self.log_row_target - log_rows).clamp(
        -self.max_log_value,
        self.max_log_value,
      )

      # column update
      log_cols = torch.logsumexp(
        logM0 + a[:, None] + b[None, :],
        dim=0,
      )

      b = (b + self.log_col_target - log_cols).clamp(
        -self.max_log_value,
        self.max_log_value,
      )

      # convergence check
      M = (logM0 + a[:, None] + b[None, :]).exp()

      err = torch.maximum(
        (M.sum(dim=1) - self.row_widths).abs().max(),
        (M.sum(dim=0) - self.col_widths).abs().max(),
      )

      if err < self.tol:
        break

    density = M / (self.row_widths[:, None] * self.col_widths[None, :])

    return density

  # ------------------------------------------------------------------
  # Diagnostics
  # ------------------------------------------------------------------

  def marginal_error(
    self,
    density: Tensor,
  ) -> tuple[float, float]:
    """
    Maximum absolute row and column marginal errors.
    """

    density = torch.as_tensor(
      density,
      dtype=torch.float64,
    )

    rows = (density * self.col_widths[None, :]).sum(dim=1)

    cols = (density * self.row_widths[:, None]).sum(dim=0)

    row_err = (rows - 1.0).abs().max().item()

    col_err = (cols - 1.0).abs().max().item()

    return row_err, col_err

  def __call__(self, density: Tensor) -> Tensor:
    return self.project(density)


@dataclass
class PointwiseMarginalNormalizer:
  """
  Alternating pointwise marginal normalization.

  This normalizes the numerical row and column integrals of a
  pointwise density evaluation.

  Unlike CopulaProjector, this does NOT interpret the grid values
  as cell masses.
  """

  row_widths: Tensor
  col_widths: Tensor

  iters: int = 50
  tol: float = 1e-12
  eps: float = 1e-12

  def __post_init__(self):

    self.row_widths = torch.as_tensor(
      self.row_widths,
      dtype=torch.float64,
    ).clone()

    self.col_widths = torch.as_tensor(
      self.col_widths,
      dtype=torch.float64,
    ).clone()

  # ----------------------------------------------------------
  # Constructors
  # ----------------------------------------------------------

  @classmethod
  def uniform(
    cls,
    grid_size: int,
    **kwargs,
  ):
    delta = 1.0 / grid_size

    return cls(
      row_widths=torch.full(
        (grid_size,),
        delta,
        dtype=torch.float64,
      ),
      col_widths=torch.full(
        (grid_size,),
        delta,
        dtype=torch.float64,
      ),
      **kwargs,
    )

  @classmethod
  def from_widths(
    cls,
    row_widths,
    col_widths,
    **kwargs,
  ):
    return cls(
      row_widths=row_widths,
      col_widths=col_widths,
      **kwargs,
    )

  # ----------------------------------------------------------
  # Normalization
  # ----------------------------------------------------------

  def normalize(
    self,
    density: Tensor,
  ) -> Tensor:

    C = torch.as_tensor(
      density,
      dtype=torch.float64,
    ).clone()

    if C.ndim != 2:
      raise ValueError("density must have shape (m,m)")

    history = []

    for _ in range(self.iters):
      #
      # normalize rows
      #

      row_mass = (C * self.col_widths[None, :]).sum(dim=1)

      C /= row_mass.clamp_min(self.eps)[:, None]

      #
      # normalize columns
      #

      col_mass = (C * self.row_widths[None, :]).sum(dim=0)

      C /= col_mass.clamp_min(self.eps)[None, :]

      #
      # convergence
      #

      row_err = (C * self.col_widths[None, :]).sum(dim=1).sub(1.0).abs().max()

      col_err = (C * self.row_widths[None, :]).sum(dim=0).sub(1.0).abs().max()

      err = torch.maximum(
        row_err,
        col_err,
      )

      history.append(err.item())

      if err < self.tol:
        break

    return C

  # ----------------------------------------------------------
  # Diagnostics
  # ----------------------------------------------------------

  def marginal_error(
    self,
    density: Tensor,
  ):

    density = torch.as_tensor(
      density,
      dtype=torch.float64,
    )

    rows = density.sum(dim=1) * self.col_widths.mean()

    cols = density.sum(dim=0) * self.row_widths.mean()

    return (
      (rows - 1).abs().max().item(),
      (cols - 1).abs().max().item(),
    )

  def __call__(self, density: Tensor) -> Tensor:
    return self.normalize(density)
