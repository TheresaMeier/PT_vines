"""Parallel piecewise-copula simulation study for npptcop.

This script:
- fits the baseline models once per simulation cell,
- fits each hard PT model once per simulation cell,
- fits each smooth PT model once per smooth-power value,
- evaluates on:
    1. the full square [0,1]^2,
    2. a denser lower-tail block [0,q]^2,
    3. a transition band for each smooth-power value,
- and records full-grid validity integrals for the true copula and the
  full-grid models.

The smooth transition widths are eps = q**power.
"""

from __future__ import annotations

import argparse
import logging
import math
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pyvinecopulib as pv
import torch
from torch import Tensor

from npptcop import ProbitTLL, grid_metrics_density, unit_grid
from npptcop.pt import PiecewiseTailCopula

LOG = logging.getLogger("sim_study_piecewise_pt")

FAMILIES: tuple[str, ...] = ("clayton", "gumbel", "student", "gaussian", "tawn")
DEFAULT_FAMILIES: tuple[str, ...] = ("clayton", "gumbel", "student", "tawn")

FAMILY_ROTATION: dict[str, int] = {
  "clayton": 0,
  "gumbel": 180,
  "student": 0,
  "gaussian": 0,
  "tawn": 180,
}

TAIL_PARAM_FAMILIES: tuple[str, ...] = (
  "neg_logistic",
  "logistic",
  "husler_reiss",
  "dirichlet",
)

BODY_KINDS: tuple[str, ...] = ("tll", "parametric")
DEFAULT_SMOOTH_POWERS: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0)

MODEL_ORDER: tuple[str, ...] = (
  "True",
  "Parametric",
  "TLL",
  "PT_TLL_TLL",
  "PT_TLL_NegLog",
  "PT_TLL_Logistic",
  "PT_TLL_HuslerReiss",
  "PT_TLL_Dirichlet",
  "PT_Param_TLL",
  "PT_Param_NegLog",
  "PT_Param_Logistic",
  "PT_Param_HuslerReiss",
  "PT_Param_Dirichlet",
  "PT_TLL_TLL_Smooth",
  "PT_TLL_NegLog_Smooth",
  "PT_TLL_Logistic_Smooth",
  "PT_TLL_HuslerReiss_Smooth",
  "PT_TLL_Dirichlet_Smooth",
  "PT_Param_TLL_Smooth",
  "PT_Param_NegLog_Smooth",
  "PT_Param_Logistic_Smooth",
  "PT_Param_HuslerReiss_Smooth",
  "PT_Param_Dirichlet_Smooth",
)

COLUMNS: tuple[str, ...] = (
  "seed",
  "family",
  "tau",
  "n",
  "q",
  "smooth_power",
  "smooth_eps",
  "full_grid_size",
  "tail_grid_size",
  "transition_grid_size",
  "grid_eps",
  "rotation",
  "k_obs",
  "tail_family",
  "model",
  "region",
  "target",
  "ISE",
  "IAE",
  "KL",
  "p_hat",
  "p_true",
  "AE",
  "RE",
  "mass_hat",
  "mass_err",
  "marg_u_min",
  "marg_u_mean",
  "marg_u_max",
  "marg_v_min",
  "marg_v_mean",
  "marg_v_max",
)


@dataclass(frozen=True)
class ComboSpec:
  seed: int
  family: str
  tau: float
  n: int
  nu: int
  full_grid_size: int
  tail_grid_size: int
  transition_grid_size: int
  grid_eps: float
  smooth_powers: tuple[float, ...]
  rotation: int
  min_tail_count: int
  ridge: float


@dataclass(frozen=True)
class ComboResult:
  spec: ComboSpec
  status: str
  k_obs: int | None
  rows: list[dict[str, object]]


def _init_worker() -> None:
  torch.set_default_dtype(torch.float64)
  torch.set_num_threads(1)


def _reflect(u: Tensor, rotation: int) -> Tensor:
  if rotation == 90:
    return torch.stack((1.0 - u[:, 0], u[:, 1]), dim=1)
  if rotation == 180:
    return 1.0 - u
  if rotation == 270:
    return torch.stack((u[:, 0], 1.0 - u[:, 1]), dim=1)
  return u


def _corner_count(u: Tensor, q: float, rotation: int) -> int:
  corner = _reflect(u, rotation)
  return int(((corner[:, 0] <= q) & (corner[:, 1] <= q)).sum())


def _corner_mass(bicop: pv.Bicop, q: float, rotation: int) -> float:
  def cdf(a: float, b: float) -> float:
    return float(np.asarray(bicop.cdf(np.array([[a, b]])))[0])

  if rotation == 90:
    return q - cdf(1.0 - q, q)
  if rotation == 180:
    return 2.0 * q - 1.0 + cdf(1.0 - q, 1.0 - q)
  if rotation == 270:
    return q - cdf(q, 1.0 - q)
  return cdf(q, q)


def copula_params(family: str, tau: float, nu: int = 4) -> dict[str, float]:
  if family == "clayton":
    return {"theta": 2.0 * tau / (1.0 - tau)}
  if family in {"gumbel", "tawn"}:
    params = {"theta": 1.0 / (1.0 - tau)}
    if family == "tawn":
      params["delta1"] = 0.8
      params["delta2"] = 0.5
    return params
  if family in {"gaussian", "student"}:
    params = {"rho": math.sin(math.pi * tau / 2.0)}
    if family == "student":
      params["nu"] = float(nu)
    return params
  raise ValueError(f"Unknown family: {family}")


def set_bicop(family: str, params: dict[str, float]) -> pv.Bicop:
  if family == "clayton":
    return pv.Bicop(
      family=pv.BicopFamily.clayton,  # ty: ignore[unresolved-attribute]
      rotation=0,
      parameters=np.array([[params["theta"]]], dtype=float),
    )
  if family == "gumbel":
    return pv.Bicop(
      family=pv.BicopFamily.gumbel,  # ty: ignore[unresolved-attribute]
      rotation=0,
      parameters=np.array([[params["theta"]]], dtype=float),
    )
  if family == "gaussian":
    return pv.Bicop(
      family=pv.BicopFamily.gaussian,  # ty: ignore[unresolved-attribute]
      parameters=np.array([[params["rho"]]], dtype=float),
    )
  if family == "student":
    return pv.Bicop(
      family=pv.BicopFamily.student,  # ty: ignore[unresolved-attribute]
      parameters=np.array([[params["rho"]], [params["nu"]]], dtype=float),
    )
  if family == "tawn":
    return pv.Bicop(
      family=pv.BicopFamily.tawn,  # ty: ignore[unresolved-attribute]
      rotation=0,
      parameters=np.array(
        [[params["delta1"]], [params["delta2"]], [params["theta"]]],
        dtype=float,
      ),
    )
  raise ValueError(f"Unknown family: {family}")


def _fit_parametric_body(u_data: Tensor) -> pv.Bicop:
  family_set = [
    fam
    for fam in pv.BicopFamily.__members__.values()
    if fam != pv.BicopFamily.tll
  ]
  controls = pv.FitControlsBicop(family_set=family_set)
  return pv.Bicop.from_data(
    data=np.asfortranarray(u_data.numpy()), controls=controls
  )


def _fit_tll_body(u_data: Tensor, ridge: float) -> ProbitTLL:
  return ProbitTLL(ridge=ridge).fit(u_data)


def _smooth_eps(q: float, power: float) -> float:
  return float(q**power)


def lower_left_linear_alpha(u_eval: Tensor, q: float, eps: float) -> Tensor:
  r = torch.maximum(u_eval[:, 0], u_eval[:, 1])
  alpha = torch.zeros_like(r)
  if eps <= 0.0:
    return alpha
  inner = r <= (q - eps)
  band = (r > (q - eps)) & (r < q)
  alpha[inner] = 1.0
  alpha[band] = (q - r[band]) / eps
  return alpha


def _validity_stats(
  c_full: Tensor, grid_size: int, cell_area: float
) -> dict[str, float]:
  C = c_full.reshape(grid_size, grid_size)
  h = math.sqrt(cell_area)
  mass = float(C.sum() * cell_area)
  marg_u = C.sum(dim=1) * h
  marg_v = C.sum(dim=0) * h
  return {
    "mass_hat": mass,
    "mass_err": mass - 1.0,
    "marg_u_min": float(marg_u.min()),
    "marg_u_mean": float(marg_u.mean()),
    "marg_u_max": float(marg_u.max()),
    "marg_v_min": float(marg_v.min()),
    "marg_v_mean": float(marg_v.mean()),
    "marg_v_max": float(marg_v.max()),
  }


def _pretty_tail_name(name: str) -> str:
  return {
    "tll": "TLL",
    "neg_logistic": "NegLog",
    "logistic": "Logistic",
    "husler_reiss": "HuslerReiss",
    "dirichlet": "Dirichlet",
  }[name]


def _pt_model_name(body_kind: str, tail_family: str, smooth: bool) -> str:
  base = f"PT_{'TLL' if body_kind == 'tll' else 'Param'}_{_pretty_tail_name(tail_family)}"
  return f"{base}_Smooth" if smooth else base


def _fit_pt(
  u_data: Tensor,
  q: float,
  rotation: int,
  body_kind: str,
  tail_family: str,
  smooth_eps: float,
  ridge: float,
) -> PiecewiseTailCopula:
  return PiecewiseTailCopula(
    q=q,
    body_kind=body_kind,  # type: ignore[arg-type]
    tail_family=tail_family,  # type: ignore[arg-type]
    rotation=rotation,
    smooth_eps=smooth_eps,
    ridge=ridge,
  ).fit(u_data)


def _base_row(
  spec: ComboSpec,
  q: float,
  model: str,
  region: str,
  tail_family: str | None,
  smooth_power: float | None,
  smooth_eps: float,
) -> dict[str, object]:
  return {
    "seed": spec.seed,
    "family": spec.family,
    "tau": spec.tau,
    "n": spec.n,
    "q": q,
    "smooth_power": np.nan if smooth_power is None else smooth_power,
    "smooth_eps": smooth_eps,
    "full_grid_size": spec.full_grid_size,
    "tail_grid_size": spec.tail_grid_size,
    "transition_grid_size": spec.transition_grid_size,
    "grid_eps": spec.grid_eps,
    "rotation": spec.rotation,
    "k_obs": None,
    "tail_family": tail_family,
    "model": model,
    "region": region,
  }


def _rows_for_density(
  spec: ComboSpec,
  q: float,
  model: str,
  region: str,
  tail_family: str | None,
  est: Tensor,
  truth: Tensor,
  mask: Tensor,
  cell_area: float,
  smooth_power: float | None,
  smooth_eps: float,
  validity: dict[str, float] | None = None,
  p_hat: float | None = None,
  p_true: float | None = None,
) -> list[dict[str, object]]:
  if mask.numel() == 0 or int(mask.sum()) == 0:
    return []
  if torch.isnan(est[mask]).any():
    return []

  base = _base_row(
    spec, q, model, region, tail_family, smooth_power, smooth_eps
  )
  metrics = grid_metrics_density(est[mask], truth[mask], cell_area)
  row = {**base, "target": "c", **metrics}
  if validity is not None:
    row.update(validity)

  rows = [row]
  if p_hat is not None and p_true is not None:
    rows.append(
      {
        **base,
        "target": "p",
        "ISE": np.nan,
        "IAE": np.nan,
        "KL": np.nan,
        "p_hat": p_hat,
        "p_true": p_true,
        "AE": abs(p_hat - p_true),
        "RE": abs(p_hat - p_true) / p_true,
        "mass_hat": np.nan,
        "mass_err": np.nan,
        "marg_u_min": np.nan,
        "marg_u_mean": np.nan,
        "marg_u_max": np.nan,
        "marg_v_min": np.nan,
        "marg_v_mean": np.nan,
        "marg_v_max": np.nan,
      }
    )
  return rows


def _build_hard_models(
  spec: ComboSpec, q: float, u_data: Tensor
) -> list[tuple[str, object, str | None]]:
  models: list[tuple[str, object, str | None]] = []
  models.append(("Parametric", _fit_parametric_body(u_data), None))
  models.append(("TLL", _fit_tll_body(u_data, spec.ridge), None))

  for body_kind in BODY_KINDS:
    for tail_family in ("tll",) + TAIL_PARAM_FAMILIES:
      models.append(
        (
          _pt_model_name(body_kind, tail_family, smooth=False),
          _fit_pt(
            u_data=u_data,
            q=q,
            rotation=spec.rotation,
            body_kind=body_kind,
            tail_family=tail_family,
            smooth_eps=0.0,
            ridge=spec.ridge,
          ),
          tail_family,
        )
      )
  return models


def _build_smooth_models(
  spec: ComboSpec, q: float, u_data: Tensor, power: float
) -> list[tuple[str, object, str | None]]:
  eps = _smooth_eps(q, power)
  models: list[tuple[str, object, str | None]] = []
  for body_kind in BODY_KINDS:
    for tail_family in ("tll",) + TAIL_PARAM_FAMILIES:
      models.append(
        (
          _pt_model_name(body_kind, tail_family, smooth=True),
          _fit_pt(
            u_data=u_data,
            q=q,
            rotation=spec.rotation,
            body_kind=body_kind,
            tail_family=tail_family,
            smooth_eps=eps,
            ridge=spec.ridge,
          ),
          tail_family,
        )
      )
  return models


def _evaluate_model(
  spec: ComboSpec,
  q: float,
  model_name: str,
  model: object,
  tail_family: str | None,
  full_ref: Tensor,
  full_eval: Tensor,
  c_true_full: Tensor,
  full_cell_area: float,
  tail_ref: Tensor,
  tail_eval: Tensor,
  c_true_tail: Tensor,
  tail_cell_area: float,
  trans_ref: Tensor,
  trans_eval: Tensor,
  c_true_trans: Tensor,
  trans_cell_area: float,
  p_true: float,
  smooth_power: float | None,
  smooth_eps: float,
  include_full_validity: bool,
) -> list[dict[str, object]]:
  if hasattr(model, "evaluate"):
    c_full = model.evaluate(full_eval)
    c_tail = model.evaluate(tail_eval)
    c_trans = model.evaluate(trans_eval)
  elif hasattr(model, "pdf"):
    c_full = torch.as_tensor(model.pdf(full_eval.numpy()), dtype=torch.float64)
    c_tail = torch.as_tensor(model.pdf(tail_eval.numpy()), dtype=torch.float64)
    c_trans = torch.as_tensor(
      model.pdf(trans_eval.numpy()), dtype=torch.float64
    )
  else:
    c_full = model.c(full_eval)
    c_tail = model.c(tail_eval)
    c_trans = model.c(trans_eval)

  rows: list[dict[str, object]] = []

  if include_full_validity:
    tail_mask_full = (full_ref[:, 0] <= q) & (full_ref[:, 1] <= q)
    validity = _validity_stats(c_full, spec.full_grid_size, full_cell_area)
    p_hat_full = float(c_full[tail_mask_full].sum() * full_cell_area)
    rows.extend(
      _rows_for_density(
        spec=spec,
        q=q,
        model=model_name,
        region="full",
        tail_family=tail_family,
        est=c_full,
        truth=c_true_full,
        mask=torch.ones_like(tail_mask_full, dtype=torch.bool),
        cell_area=full_cell_area,
        smooth_power=smooth_power,
        smooth_eps=smooth_eps,
        validity=validity,
        p_hat=p_hat_full,
        p_true=p_true,
      )
    )

  tail_mask = (tail_ref[:, 0] <= q) & (tail_ref[:, 1] <= q)
  p_hat_tail = float(c_tail[tail_mask].sum() * tail_cell_area)
  rows.extend(
    _rows_for_density(
      spec=spec,
      q=q,
      model=model_name,
      region="lower_tail",
      tail_family=tail_family,
      est=c_tail,
      truth=c_true_tail,
      mask=tail_mask,
      cell_area=tail_cell_area,
      smooth_power=smooth_power,
      smooth_eps=smooth_eps,
      validity=None,
      p_hat=p_hat_tail,
      p_true=p_true,
    )
  )

  trans_mask = lower_left_linear_alpha(trans_ref, q=q, eps=smooth_eps)
  trans_mask = (trans_mask > 0) & (trans_mask < 1)
  if int(trans_mask.sum()) > 0:
    rows.extend(
      _rows_for_density(
        spec=spec,
        q=q,
        model=model_name,
        region="transition",
        tail_family=tail_family,
        est=c_trans,
        truth=c_true_trans,
        mask=trans_mask,
        cell_area=trans_cell_area,
        smooth_power=smooth_power,
        smooth_eps=smooth_eps,
        validity=None,
      )
    )

  return rows


def run_combo(spec: ComboSpec) -> ComboResult:
  try:
    params = copula_params(spec.family, spec.tau, spec.nu)
    bicop = set_bicop(spec.family, params)
    u_data = torch.as_tensor(
      bicop.simulate(spec.n, seeds=[spec.seed]), dtype=torch.float64
    )

    q = u_data.shape[0] ** (-0.5)
    k_obs = _corner_count(u_data, q, spec.rotation)
    if k_obs < spec.min_tail_count:
      return ComboResult(
        spec=spec,
        status=f"skipped (k={k_obs} < {spec.min_tail_count})",
        k_obs=k_obs,
        rows=[],
      )

    full_ref, full_cell_area = unit_grid(spec.full_grid_size, spec.grid_eps)
    tail_ref_unit, tail_cell_area_unit = unit_grid(
      spec.tail_grid_size, spec.grid_eps
    )
    trans_ref_unit, trans_cell_area_unit = unit_grid(
      spec.transition_grid_size, spec.grid_eps
    )

    full_eval = _reflect(full_ref, spec.rotation)
    tail_ref = q * tail_ref_unit
    tail_eval = _reflect(tail_ref, spec.rotation)

    tail_mask_full = (full_ref[:, 0] <= q) & (full_ref[:, 1] <= q)
    tail_mask_tail = (tail_ref[:, 0] <= q) & (tail_ref[:, 1] <= q)

    c_true_full = torch.as_tensor(
      bicop.pdf(full_eval.numpy()), dtype=torch.float64
    )
    c_true_tail = torch.as_tensor(
      bicop.pdf(tail_eval.numpy()), dtype=torch.float64
    )
    p_true = float(_corner_mass(bicop, q, spec.rotation))

    body_param = _fit_parametric_body(u_data)
    body_tll = _fit_tll_body(u_data, spec.ridge)
    hard_models = _build_hard_models(spec, q, u_data)

    fixed_models: list[tuple[str, object, str | None]] = [
      ("True", bicop, None),
      ("Parametric", body_param, None),
      ("TLL", body_tll, None),
      *hard_models,
    ]

    rows: list[dict[str, object]] = []

    def _predict(model: object, grid: Tensor) -> Tensor:
      if hasattr(model, "evaluate"):
        return model.evaluate(grid)
      if hasattr(model, "pdf"):
        return torch.as_tensor(model.pdf(grid.numpy()), dtype=torch.float64)
      return model.c(grid)  # type: ignore[attr-defined]

    def _append_full_and_tail_rows(
      model_name: str,
      model: object,
      tail_family: str | None,
      smooth_power: float | None,
      smooth_eps: float,
    ) -> None:
      c_full = (
        c_true_full if model_name == "True" else _predict(model, full_eval)
      )
      c_tail = (
        c_true_tail if model_name == "True" else _predict(model, tail_eval)
      )

      validity = _validity_stats(c_full, spec.full_grid_size, full_cell_area)
      p_hat_full = float(c_full[tail_mask_full].sum() * full_cell_area)
      rows.extend(
        _rows_for_density(
          spec=spec,
          q=q,
          model=model_name,
          region="full",
          tail_family=tail_family,
          est=c_full,
          truth=c_true_full,
          mask=torch.ones_like(tail_mask_full, dtype=torch.bool),
          cell_area=full_cell_area,
          smooth_power=smooth_power,
          smooth_eps=smooth_eps,
          validity=validity,
          p_hat=p_hat_full,
          p_true=p_true,
        )
      )

      p_hat_tail = float(c_tail[tail_mask_tail].sum() * tail_cell_area_unit)
      rows.extend(
        _rows_for_density(
          spec=spec,
          q=q,
          model=model_name,
          region="lower_tail",
          tail_family=tail_family,
          est=c_tail,
          truth=c_true_tail,
          mask=tail_mask_tail,
          cell_area=tail_cell_area_unit,
          smooth_power=smooth_power,
          smooth_eps=smooth_eps,
          validity=None,
          p_hat=p_hat_tail,
          p_true=p_true,
        )
      )

    def _append_transition_rows(
      model_name: str,
      model: object,
      tail_family: str | None,
      trans_ref: Tensor,
      trans_eval: Tensor,
      c_true_trans: Tensor,
      trans_cell_area: float,
      smooth_power: float,
      smooth_eps: float,
    ) -> None:
      trans_mask = lower_left_linear_alpha(trans_ref, q=q, eps=smooth_eps)
      trans_mask = (trans_mask > 0) & (trans_mask < 1)
      if int(trans_mask.sum()) == 0:
        return

      c_trans = (
        c_true_trans if model_name == "True" else _predict(model, trans_eval)
      )
      rows.extend(
        _rows_for_density(
          spec=spec,
          q=q,
          model=model_name,
          region="transition",
          tail_family=tail_family,
          est=c_trans,
          truth=c_true_trans,
          mask=trans_mask,
          cell_area=trans_cell_area,
          smooth_power=smooth_power,
          smooth_eps=smooth_eps,
          validity=None,
        )
      )

    # Hard models: full + lower-tail once, then transition once per eps.
    for model_name, model, tail_family in fixed_models:
      _append_full_and_tail_rows(
        model_name=model_name,
        model=model,
        tail_family=tail_family,
        smooth_power=np.nan,
        smooth_eps=0.0,
      )

    # Transition rows for fixed models, evaluated separately for each eps.
    for power in spec.smooth_powers:
      eps = _smooth_eps(q, power)
      transition_width = min(eps, q)
      trans_lo = max(0.0, q - transition_width)
      trans_ref = trans_lo + (q - trans_lo) * trans_ref_unit
      trans_cell_area = ((q - trans_lo) * (q - trans_lo)) * trans_cell_area_unit
      trans_eval = _reflect(trans_ref, spec.rotation)
      c_true_trans = torch.as_tensor(
        bicop.pdf(trans_eval.numpy()), dtype=torch.float64
      )

      for model_name, model, tail_family in fixed_models:
        _append_transition_rows(
          model_name=model_name,
          model=model,
          tail_family=tail_family,
          trans_ref=trans_ref,
          trans_eval=trans_eval,
          c_true_trans=c_true_trans,
          trans_cell_area=trans_cell_area,
          smooth_power=power,
          smooth_eps=eps,
        )

    # Smooth PT models: fit once per eps, then evaluate all regions.
    for power in spec.smooth_powers:
      eps = _smooth_eps(q, power)
      transition_width = min(eps, q)
      trans_lo = max(0.0, q - transition_width)
      trans_ref = trans_lo + (q - trans_lo) * trans_ref_unit
      trans_cell_area = ((q - trans_lo) * (q - trans_lo)) * trans_cell_area_unit
      trans_eval = _reflect(trans_ref, spec.rotation)
      c_true_trans = torch.as_tensor(
        bicop.pdf(trans_eval.numpy()), dtype=torch.float64
      )

      smooth_models = _build_smooth_models(spec, q, u_data, power)
      for model_name, model, tail_family in smooth_models:
        _append_full_and_tail_rows(
          model_name=model_name,
          model=model,
          tail_family=tail_family,
          smooth_power=power,
          smooth_eps=eps,
        )
        _append_transition_rows(
          model_name=model_name,
          model=model,
          tail_family=tail_family,
          trans_ref=trans_ref,
          trans_eval=trans_eval,
          c_true_trans=c_true_trans,
          trans_cell_area=trans_cell_area,
          smooth_power=power,
          smooth_eps=eps,
        )

    return ComboResult(spec=spec, status="ok", k_obs=k_obs, rows=rows)

  except torch.linalg.LinAlgError:
    return ComboResult(spec, "skipped (singular bandwidth)", None, [])
  except Exception as exc:
    return ComboResult(spec, f"error: {exc!r}", None, [])


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    description="Parallel piecewise-copula simulation study for npptcop."
  )
  parser.add_argument(
    "--families", nargs="+", choices=FAMILIES, default=list(DEFAULT_FAMILIES)
  )
  parser.add_argument("--taus", nargs="+", type=float, default=[0.4, 0.8])
  parser.add_argument(
    "--ns", nargs="+", type=int, default=[500, 1000, 2000, 5000, 10000, 20000]
  )
  parser.add_argument("--seeds", nargs="+", type=int, default=list(range(30)))
  parser.add_argument("--nu", type=int, default=4)
  parser.add_argument("--full-grid-size", type=int, default=100)
  parser.add_argument("--tail-grid-size", type=int, default=240)
  parser.add_argument("--transition-grid-size", type=int, default=240)
  parser.add_argument("--grid-eps", type=float, default=1e-4)
  parser.add_argument(
    "--smooth-powers",
    nargs="+",
    type=float,
    default=list(DEFAULT_SMOOTH_POWERS),
  )
  parser.add_argument("--min-tail-count", type=int, default=5)
  parser.add_argument("--ridge", type=float, default=1e-6)
  parser.add_argument(
    "--output", type=Path, default=Path("results/sim_study_pt.csv")
  )
  parser.add_argument("--workers", type=int, default=None)
  parser.add_argument(
    "--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO"
  )
  parser.add_argument("--dry-run", action="store_true")
  return parser


def enumerate_combos(args: argparse.Namespace) -> list[ComboSpec]:
  return [
    ComboSpec(
      seed=seed,
      family=family,
      tau=tau,
      n=n,
      nu=args.nu,
      full_grid_size=args.full_grid_size,
      tail_grid_size=args.tail_grid_size,
      transition_grid_size=args.transition_grid_size,
      grid_eps=args.grid_eps,
      smooth_powers=tuple(args.smooth_powers),
      rotation=FAMILY_ROTATION[family],
      min_tail_count=args.min_tail_count,
      ridge=args.ridge,
    )
    for seed, family, tau, n in product(
      args.seeds, args.families, args.taus, args.ns
    )
  ]


def run_study(specs: list[ComboSpec], workers: int) -> list[ComboResult]:
  ctx = mp.get_context("spawn")
  results: list[ComboResult] = []
  total = len(specs)
  with ProcessPoolExecutor(
    max_workers=workers, mp_context=ctx, initializer=_init_worker
  ) as executor:
    futures = {executor.submit(run_combo, spec): spec for spec in specs}
    for i, future in enumerate(as_completed(futures), start=1):
      result = future.result()
      spec = result.spec
      k_str = "-" if result.k_obs is None else str(result.k_obs)
      LOG.info(
        "[%d/%d] %-8s | tau=%.2f | n=%5d | seed=%d -> k_obs=%s, %s",
        i,
        total,
        spec.family,
        spec.tau,
        spec.n,
        spec.seed,
        k_str,
        result.status,
      )
      results.append(result)
  return results


def results_to_frame(results: list[ComboResult]) -> pd.DataFrame:
  rows = [row for result in results for row in result.rows]
  frame = pd.DataFrame(rows, columns=list(COLUMNS))
  if frame.empty:
    return frame

  frame["model"] = pd.Categorical(
    frame["model"], categories=MODEL_ORDER, ordered=True
  )
  frame["region"] = pd.Categorical(
    frame["region"],
    categories=["full", "lower_tail", "transition"],
    ordered=True,
  )
  frame["family"] = pd.Categorical(
    frame["family"].str.capitalize(),
    categories=["Clayton", "Gumbel", "Student", "Gaussian", "Tawn"],
    ordered=True,
  )
  return frame.sort_values(
    ["family", "tau", "n", "smooth_power", "model", "region", "target"]
  ).reset_index(drop=True)


def main() -> None:
  args = build_parser().parse_args()
  logging.basicConfig(
    level=args.log_level,
    format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
    datefmt="%H:%M:%S",
  )
  os.environ.setdefault("OMP_NUM_THREADS", "1")
  os.environ.setdefault("MKL_NUM_THREADS", "1")

  specs = enumerate_combos(args)
  workers = args.workers or min(os.cpu_count() or 1, 8)
  LOG.info("%d combos | %d workers -> %s", len(specs), workers, args.output)
  if args.dry_run:
    LOG.info("dry run: no computation or output")
    return

  results = run_study(specs, workers)
  n_ok = sum(1 for r in results if r.status == "ok")
  LOG.info("done: %d/%d combos produced rows", n_ok, len(results))

  frame = results_to_frame(results)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  frame.to_csv(args.output, index=False)
  LOG.info("wrote %d rows -> %s", len(frame), args.output)


if __name__ == "__main__":
  main()