import torch
from pyvinecopulib.torch.bicop import TorchBicop
from stats import norm_cdf

from npptcop.pt import PiecewiseTailCopula
from npptcop.pt_all_corners import AdaptivePiecewiseTailCopula


def unit_grid_1d(size: int = 50, eps: float = 1e-4):
    u_1d = torch.linspace(eps, 1.0 - eps, size, dtype=torch.float64)
    grid = torch.cartesian_prod(u_1d, u_1d)
    cell_area = float((u_1d[1] - u_1d[0]) ** 2)
    return u_1d, grid, cell_area

def normal_grid_1d(size: int = 100, zlim: tuple[float, float] = (-4, 4)):
    z_1d = torch.linspace(zlim[0], zlim[1], size, dtype=torch.float64)
    u_1d = torch.as_tensor(norm_cdf(z_1d.numpy()), dtype=torch.float64)
    grid = torch.cartesian_prod(u_1d, u_1d)
    return z_1d, u_1d, grid


class TorchPTBicop(TorchBicop):
  def __init__(
    self,
    *,
    body_kind="tll",
    tail_family="neg_logistic",
    q_grid=None,
    tol=0.05,
    min_run=3,
    min_exceedances=20,
    smooth_eps=0.0,
    ridge=0.0,
    **kwargs,
  ):
    self.body_kind = body_kind
    self.tail_family = tail_family
    self.q_grid = q_grid
    self.tol = tol
    self.min_run = min_run
    self.min_exceedances = min_exceedances
    self.smooth_eps = smooth_eps
    self.ridge = ridge
    super().__init__(**kwargs)

  @classmethod
  def from_data(
    cls,
    u,
    *,
    grid_size: int = 100,
    eps: float = 1e-4,
    norm_times: int = 3,
    body_kind: str = "tll",
    tail_family: str = "neg_logistic",
    q_grid=None,
    tol: float = 0.05,
    min_run: int = 3,
    min_exceedances: int = 20,
    smooth_eps: float = 0.0,
    ridge: float = 0.0,
  ):
    pt = AdaptivePiecewiseTailCopula(
      body_kind=body_kind,
      tail_family=tail_family,
      q_grid=q_grid,
      tol=tol,
      min_run=min_run,
      min_exceedances=min_exceedances,
      smooth_eps=smooth_eps,
      ridge=ridge,
    ).fit(u)

    # u_1d, grid, _ = unit_grid_1d(size=grid_size, eps=eps)

    z_1d, u_1d, grid = normal_grid_1d(size=grid_size)

    values = pt.evaluate(grid).reshape(grid_size, grid_size)
    obj = cls(
      grid_points=u_1d,
      values=values,
      norm_times=norm_times,
      body_kind=body_kind,
      tail_family=tail_family,
      q_grid=q_grid,
      tol=tol,
      min_run=min_run,
      min_exceedances=min_exceedances,
      smooth_eps=smooth_eps,
      ridge=ridge,
      is_linear=False,
    )

    obj.values = values
    obj.pt_ = pt
    obj.pt_fit_ = pt.fit_
    return obj

  @classmethod
  def fit_one_corner_only(
    cls,
    u,
    *,
    rotation: int = 0,
    grid_size: int = 100,
    eps: float = 1e-4,
    norm_times: int = 3,
    body_kind: str = "tll",
    tail_family: str = "neg_logistic",
    smooth_eps: float = 0.0,
    ridge: float = 0.0,
  ):
    q = u.shape[0] ** (-0.5)

    pt = PiecewiseTailCopula(
      q=q,
      body_kind=body_kind,  # type: ignore[arg-type]
      tail_family=tail_family,  # type: ignore[arg-type]
      rotation=rotation,
      smooth_eps=smooth_eps,
      ridge=ridge,
    ).fit(u)

    # u_1d, grid, _ = unit_grid_1d(size=grid_size, eps=eps)

    z_1d, u_1d, grid = normal_grid_1d(size=grid_size)

    values = pt.evaluate(grid).reshape(grid_size, grid_size)
    obj = cls(
      grid_points=u_1d,
      values=values,
      norm_times=norm_times,
      body_kind=body_kind,
      tail_family=tail_family,
      smooth_eps=smooth_eps,
      ridge=ridge,
      is_linear=False,
    )

    obj.values = values
    obj.pt_ = pt
    obj.pt_fit_ = pt.fit_
    return obj