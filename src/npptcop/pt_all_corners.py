from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyvinecopulib as pv
import torch
from torch import Tensor

from npptcop.corner_selector import (
  ChiPathResult,
  PlateauResult,
  select_corner_q,
)
from npptcop.kde import ProbitTLL
from npptcop.parametric import ParametricTailCopula
from npptcop.pt import (
    BodyKind,
    TailKind,
    _as_2d_tensor,
    _fit_parametric_body,
    _lower_left_alpha,
    _reflect,
)
from npptcop.tail import TailCopula


@dataclass(frozen=True)
class CornerSelection:
  rotation: int
  path: ChiPathResult
  plateau: PlateauResult


@dataclass(frozen=True)
class ActiveTailCorner:
    rotation: int
    q: float
    selection: CornerSelection
    model: TailCopula | ParametricTailCopula


@dataclass(frozen=True)
class AdaptivePTFit:
    n: int
    body_kind: str
    tail_family: str
    smooth_eps: float
    selections: dict[int, CornerSelection]
    active_q: dict[int, float]
    active_k: dict[int, int]
    active_p: dict[int, float]


class AdaptivePiecewiseTailCopula:
    """
    Multi-corner PT copula:
      1) select active corners via corner_selector.py
      2) fit a tail copula for each active corner
      3) stitch bulk + active tails with hard or smooth transitions

    Input is assumed to be copula-scale data in [0, 1]^2.
    """

    def __init__(
      self,
      *,
      body_kind: BodyKind = "tll",
      tail_family: TailKind = "tll",
      q_grid: np.ndarray | None = None,
      tol: float = 0.05,
      min_run: int = 50,
      min_exceedances: int = 20,
      smooth_eps: float | None = None,
      ridge: float = 0.0,
    ) -> None:
      if body_kind not in ("tll", "parametric"):
        raise ValueError(
          f"body_kind must be 'tll' or 'parametric', got {body_kind!r}"
        )
      if tail_family not in (
        "tll",
        "neg_logistic",
        "logistic",
        "husler_reiss",
        "dirichlet",
      ):
        raise ValueError(
          "tail_family must be 'tll' or one of "
          "('neg_logistic', 'logistic', 'husler_reiss', 'dirichlet')"
        )
      if smooth_eps is not None and smooth_eps < 0.0:
        raise ValueError(f"smooth_eps must be non-negative, got {smooth_eps}")

      if min_run < 1:
        raise ValueError("min_run must be at least 1")
      if min_exceedances < 1:
        raise ValueError("min_exceedances must be at least 1")

      self.body_kind = body_kind
      self.tail_family = tail_family
      self.q_grid = q_grid
      self.tol = float(tol)
      self.min_run = int(min_run)
      self.min_exceedances = int(min_exceedances)
      self.smooth_eps = float(smooth_eps) if smooth_eps is not None else None
      self.ridge = float(ridge)

      self._body: ProbitTLL | pv.Bicop | None = None
      self._tails: dict[int, ActiveTailCorner] = {}
      self._selections: dict[int, CornerSelection] = {}
      self._n: int | None = None

    def fit(self, u: Tensor | np.ndarray) -> "AdaptivePiecewiseTailCopula":
      """
      Fit the bulk estimator, run corner selection for all four corners,
      confirm each selected corner with eta, and fit tail estimators only
      for the corners that pass the confirmation rule.

      Confirmation rule:
          keep the corner only if the bootstrap CI for eta contains 1.
      """
      u_t, _ = _as_2d_tensor(u)
      u_np = u_t.detach().cpu().numpy()

      # ----------------------------------------------------------
      # Fit bulk estimator
      # ----------------------------------------------------------
      if self.body_kind == "tll":
        self._body = ProbitTLL(ridge=self.ridge).fit(u_t)
      else:
        self._body = _fit_parametric_body(u_t)

      # ----------------------------------------------------------
      # Corner selection + eta confirmation + tail fit
      # ----------------------------------------------------------
      self._tails = {}
      self._selections = {}
      self._n = int(u_t.shape[0])

      for rotation in (0, 90, 180, 270):
        # 1) Select q via chi path
        path, plateau, eta = select_corner_q(
          u_np,
          rotation=rotation,
          smooth=True,
          smooth_window=5,
          smooth_polyorder=2,
          q_grid=self.q_grid,
          tol=self.tol,
          min_run=self.min_run,
          min_exceedances_select=1,
          min_exceedances_eta=self.min_exceedances,
        )

        selection = CornerSelection(
          rotation=rotation, path=path, plateau=plateau
        )
        self._selections[rotation] = selection

        if not plateau.found or plateau.q_selected is None:
          continue

        q = float(plateau.q_selected)

        # 2) Confirm with eta: only keep if CI contains 1
        eta_hat = eta[0]
        eta_ci = eta[1]
        # try:
        #     eta_hat, eta_ci = bootstrap_eta(
        #         u_np,
        #         q=q,
        #         rotation=rotation,
        #         min_exceedances=self.min_exceedances,
        #     )
        # except ValueError:
        #     continue

        eta_ci = np.asarray(eta_ci, dtype=float)
        if eta_ci.shape != (2,) or not np.all(np.isfinite(eta_ci)):
          continue

        if not (eta_ci[0] <= 1.0 <= eta_ci[1]):
          continue

        # 3) Fit tail model only if eta confirmation passed
        if self.tail_family == "tll":
          model = TailCopula(
            q=q,
            rotation=rotation,
            ridge=self.ridge,
          ).fit(u_t)
        else:
          model = ParametricTailCopula(
            family=self.tail_family,
            q=q,
            rotation=rotation,
          ).fit(u_t)

        self._tails[rotation] = ActiveTailCorner(
          rotation=rotation,
          q=q,
          selection=selection,
          model=model,
        )

      return self

    def _body_density(self, u: Tensor) -> Tensor:
        if self._body is None:
            raise RuntimeError("model is not fit yet")

        if self.body_kind == "tll":
            return self._body.evaluate(u)  # type: ignore[union-attr]

        u_np = u.detach().cpu().numpy()
        return torch.as_tensor(self._body.pdf(u_np), dtype=torch.float64)  # type: ignore[union-attr]

    def evaluate(self, u: Tensor | np.ndarray) -> Tensor:
        """
        Evaluate the stitched copula density at arbitrary points in [0, 1]^2.
        """
        u_t, single_point = _as_2d_tensor(u)
        body = self._body_density(u_t)
        out = body.clone()

        for rotation, corner in self._tails.items():
            q = corner.q
            tail_model = corner.model

            u_corner = _reflect(u_t, rotation)
            if self.smooth_eps is None:
                self.smooth_eps = 0.5 * q
            if self.smooth_eps == 0.0:
                tail_mask = (u_corner[:, 0] <= q) & (u_corner[:, 1] <= q)
                if int(tail_mask.sum()) > 0:
                    s = (u_corner[tail_mask] / q).clamp(1e-6, 1.0 - 1e-6)
                    out[tail_mask] = tail_model.c(s)  # type: ignore[union-attr]
            else:
                alpha = _lower_left_alpha(u_corner, q, self.smooth_eps)
                band_mask = alpha > 0
                if int(band_mask.sum()) > 0:
                    s = (u_corner[band_mask] / q).clamp(1e-6, 1.0 - 1e-6)
                    tail_vals = tail_model.c(s)  # type: ignore[union-attr]
                    out[band_mask] = alpha[band_mask] * tail_vals + (1.0 - alpha[band_mask]) * body[band_mask]

        return out[0] if single_point else out

    def c(self, u: Tensor | np.ndarray) -> Tensor:
        return self.evaluate(u)

    def active_corners(self) -> dict[int, float]:
        """
        Return detected corners and their selected q values.
        """
        return {rot: corner.q for rot, corner in self._tails.items()}

    @property
    def fit_(self) -> AdaptivePTFit:
        if self._n is None:
            raise RuntimeError("model is not fit yet")

        active_q: dict[int, float] = {}
        active_k: dict[int, int] = {}
        active_p: dict[int, float] = {}

        for rot, corner in self._tails.items():
            fit = corner.model.fit_
            active_q[rot] = float(fit.q)
            active_k[rot] = int(fit.k)
            active_p[rot] = float(fit.p)

        return AdaptivePTFit(
            n=self._n,
            body_kind=self.body_kind,
            tail_family=self.tail_family,
            smooth_eps=self.smooth_eps,
            selections=self._selections,
            active_q=active_q,
            active_k=active_k,
            active_p=active_p,
        )