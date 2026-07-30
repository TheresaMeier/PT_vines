#!/usr/bin/env python3
"""Transition-zone simulation study for selecting the smoothing width lambda.

This is an adaptation of the earlier transition study, updated to use:

  - TorchBicop for the TLL baseline,
  - TorchPTBicop for the PT estimators,
  - a Gaussian-mapped unit grid for evaluation/integration.

It keeps only the transition-band evaluation and compares:
  - True copula
  - Parametric body
  - Torch TLL (normalized)
  - PT TLL TLL   (hard and smooth)
  - PT TLL NegLog (hard and smooth)
  - PT Param TLL   (hard and smooth)
  - PT Param NegLog (hard and smooth)

The smooth models use eps = lambda * q, where q = n**(-1/2).

The PT fits use ``TorchPTBicop.fit_one_corner_only(...)`` so the corner is fixed
to the lower-left (or the rotation-equivalent corner) with q determined by n.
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
from pyvinecopulib.torch.bicop import TorchBicop
from torch import Tensor

from npptcop.metrics import grid_metrics_density, unit_grid
from npptcop.torch_pt_bicop import TorchPTBicop

LOG = logging.getLogger("sim_study_torch_pt_transition")

FAMILIES: tuple[str, ...] = ("clayton", "gumbel", "student")
DEFAULT_FAMILIES: tuple[str, ...] = ("clayton", "gumbel", "student")
FAMILY_ROTATION: dict[str, int] = {
  "clayton": 0,
  "gumbel": 180,
  "student": 0,
}

BODY_KINDS: tuple[str, ...] = ("tll", "parametric")
TAIL_FAMILIES: tuple[str, ...] = ("tll", "neg_logistic")

DEFAULT_LAMBDAS: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
DEFAULT_BAND_FACTOR: float = 0.75

MODEL_ORDER: tuple[str, ...] = (
  "True",
  "Parametric",
  "TLL",
  "PT_TLL_TLL_Hard",
  "PT_TLL_TLL_Smooth",
  "PT_TLL_NegLog_Hard",
  "PT_TLL_NegLog_Smooth",
  "PT_Param_TLL_Hard",
  "PT_Param_TLL_Smooth",
  "PT_Param_NegLog_Hard",
  "PT_Param_NegLog_Smooth",
)

COLUMNS: tuple[str, ...] = (
  "seed",
  "family",
  "tau",
  "n",
  "q",
  "band_h",
  "transition_grid_size",
  "grid_eps",
  "rotation",
  "model",
  "body_kind",
  "tail_family",
  "variant",
  "smooth_lambda",
  "smooth_eps",
  "target",
  "ISE",
  "IAE",
)


@dataclass(frozen=True)
class ComboSpec:
  seed: int
  family: str
  tau: float
  n: int
  nu: int
  transition_grid_size: int
  grid_eps: float
  smooth_lambdas: tuple[float, ...]
  band_factor: float
  rotation: int
  ridge: float
  pt_grid_size: int
  pt_norm_times: int


@dataclass(frozen=True)
class ComboResult:
  spec: ComboSpec
  status: str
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


def copula_params(family: str, tau: float, nu: int = 4) -> dict[str, float]:
  if family == "clayton":
    return {"theta": 2.0 * tau / (1.0 - tau)}
  if family == "gumbel":
    return {"theta": 1.0 / (1.0 - tau)}
  if family in {"gaussian", "student"}:
    params = {"rho": math.sin(math.pi * tau / 2.0)}
    if family == "student":
      params["nu"] = float(nu)
    return params
  raise ValueError(f"Unknown family: {family}")


def set_bicop(family: str, params: dict[str, float]) -> pv.Bicop:
  if family == "clayton":
    return pv.Bicop(
      family=pv.BicopFamily.clayton,  # pyright: ignore[reportAttributeAccessIssue]
      rotation=0,
      parameters=np.array([[params["theta"]]], dtype=float),
    )
  if family == "gumbel":
    return pv.Bicop(
      family=pv.BicopFamily.gumbel,  # pyright: ignore[reportAttributeAccessIssue]
      rotation=0,
      parameters=np.array([[params["theta"]]], dtype=float),
    )
  if family == "student":
    return pv.Bicop(
      family=pv.BicopFamily.student,  # pyright: ignore[reportAttributeAccessIssue]
      parameters=np.array([[params["rho"]], [params["nu"]]], dtype=float),
    )
  raise ValueError(f"Unknown family: {family}")


def _smooth_eps(q: float, lam: float) -> float:
  return float(lam * q)


def _fit_parametric_body(u_data: Tensor) -> pv.Bicop:
  family_set = [
    fam
    for fam in pv.BicopFamily.__members__.values()
    if fam != pv.BicopFamily.tll
  ]
  controls = pv.FitControlsBicop(family_set=family_set)
  return pv.Bicop.from_data(
    data=np.asfortranarray(u_data.numpy()),
    controls=controls,
  )


def _fit_tll_body(u_data: Tensor) -> TorchBicop:
  return TorchBicop.from_data(u_data)


def _fit_pt_body(
  u_data: Tensor,
  *,
  body_kind: str,
  tail_family: str,
  smooth_eps: float,
  grid_size: int,
  norm_times: int,
  ridge: float,
  rotation: int,
) -> TorchPTBicop:
  return TorchPTBicop.fit_one_corner_only(
    u_data,
    rotation=rotation,
    grid_size=grid_size,
    norm_times=norm_times,
    body_kind=body_kind,
    tail_family=tail_family,
    smooth_eps=smooth_eps,
    ridge=ridge,
  )


def _predict(model: object, grid: Tensor) -> Tensor:
  if isinstance(model, pv.Bicop):
    return torch.as_tensor(model.pdf(grid.numpy()), dtype=torch.float64)
  return model.pdf(grid)  # TorchBicop / TorchPTBicop


def _evaluation_grid(size: int, eps: float) -> tuple[Tensor, float]:
  return unit_grid(size=size, eps=eps)


def _transition_rows(
  spec: ComboSpec,
  q: float,
  lam: float | None,
  variant: str,
  model_name: str,
  model: object,
  body_kind: str | None,
  tail_family: str | None,
  eval_grid: Tensor,
  c_true_eval: Tensor,
  band_mask: Tensor,
  cell_area: float,
) -> list[dict[str, object]]:
  c_est = c_true_eval if model_name == "True" else _predict(model, eval_grid)

  metrics = grid_metrics_density(
    c_est[band_mask],
    c_true_eval[band_mask],
    cell_area,
  )

  return [
    {
      "seed": spec.seed,
      "family": spec.family,
      "tau": spec.tau,
      "n": spec.n,
      "q": q,
      "band_h": spec.band_factor * q,
      "transition_grid_size": spec.transition_grid_size,
      "grid_eps": spec.grid_eps,
      "rotation": spec.rotation,
      "model": model_name,
      "body_kind": body_kind,
      "tail_family": tail_family,
      "variant": variant,
      "smooth_lambda": lam,
      "smooth_eps": np.nan if lam is None else _smooth_eps(q, lam),
      "target": "c",
      **metrics,
    }
  ]


def run_combo(spec: ComboSpec) -> ComboResult:
  try:
    params = copula_params(spec.family, spec.tau, spec.nu)
    bicop = set_bicop(spec.family, params)
    u_data = torch.as_tensor(
      bicop.simulate(spec.n, seeds=[spec.seed]), dtype=torch.float64
    )

    q = u_data.shape[0] ** (-0.5)
    band_h = spec.band_factor * q

    eval_grid, cell_area = _evaluation_grid(
      size=spec.transition_grid_size,
      eps=spec.grid_eps,
    )
    eval_grid = _reflect(eval_grid, spec.rotation)
    c_true_eval = torch.as_tensor(
      bicop.pdf(eval_grid.numpy()),
      dtype=torch.float64,
    )

    max_uv = torch.maximum(eval_grid[:, 0], eval_grid[:, 1])
    band_mask = (max_uv > (q - band_h)) & (max_uv < (q + band_h))
    if int(band_mask.sum()) == 0:
      return ComboResult(
        spec=spec,
        status="skipped (empty evaluation band)",
        rows=[],
      )

    rows: list[dict[str, object]] = []

    # Baselines and Torch TLL are evaluated once.
    param_model = _fit_parametric_body(u_data)
    tll_model = _fit_tll_body(u_data)

    rows.extend(
      _transition_rows(
        spec=spec,
        q=q,
        lam=None,
        variant="baseline",
        model_name="True",
        model=bicop,
        body_kind=None,
        tail_family=None,
        eval_grid=eval_grid,
        c_true_eval=c_true_eval,
        band_mask=band_mask,
        cell_area=cell_area,
      )
    )
    rows.extend(
      _transition_rows(
        spec=spec,
        q=q,
        lam=None,
        variant="baseline",
        model_name="Parametric",
        model=param_model,
        body_kind=None,
        tail_family=None,
        eval_grid=eval_grid,
        c_true_eval=c_true_eval,
        band_mask=band_mask,
        cell_area=cell_area,
      )
    )
    rows.extend(
      _transition_rows(
        spec=spec,
        q=q,
        lam=None,
        variant="baseline",
        model_name="TLL",
        model=tll_model,
        body_kind="tll",
        tail_family=None,
        eval_grid=eval_grid,
        c_true_eval=c_true_eval,
        band_mask=band_mask,
        cell_area=cell_area,
      )
    )

    # Hard PT fits (once per model).
    hard_models: list[tuple[str, object, str, str]] = [
      (
        "PT_TLL_TLL_Hard",
        _fit_pt_body(
          u_data,
          body_kind="tll",
          tail_family="tll",
          smooth_eps=0.0,
          grid_size=spec.pt_grid_size,
          norm_times=spec.pt_norm_times,
          ridge=spec.ridge,
          rotation=spec.rotation,
        ),
        "tll",
        "tll",
      ),
      (
        "PT_TLL_NegLog_Hard",
        _fit_pt_body(
          u_data,
          body_kind="tll",
          tail_family="neg_logistic",
          smooth_eps=0.0,
          grid_size=spec.pt_grid_size,
          norm_times=spec.pt_norm_times,
          ridge=spec.ridge,
          rotation=spec.rotation,
        ),
        "tll",
        "neg_logistic",
      ),
      (
        "PT_Param_TLL_Hard",
        _fit_pt_body(
          u_data,
          body_kind="parametric",
          tail_family="tll",
          smooth_eps=0.0,
          grid_size=spec.pt_grid_size,
          norm_times=spec.pt_norm_times,
          ridge=spec.ridge,
          rotation=spec.rotation,
        ),
        "parametric",
        "tll",
      ),
      (
        "PT_Param_NegLog_Hard",
        _fit_pt_body(
          u_data,
          body_kind="parametric",
          tail_family="neg_logistic",
          smooth_eps=0.0,
          grid_size=spec.pt_grid_size,
          norm_times=spec.pt_norm_times,
          ridge=spec.ridge,
          rotation=spec.rotation,
        ),
        "parametric",
        "neg_logistic",
      ),
    ]

    for model_name, model, body_kind, tail_family in hard_models:
      rows.extend(
        _transition_rows(
          spec=spec,
          q=q,
          lam=0.0,
          variant="hard",
          model_name=model_name,
          model=model,
          body_kind=body_kind,
          tail_family=tail_family,
          eval_grid=eval_grid,
          c_true_eval=c_true_eval,
          band_mask=band_mask,
          cell_area=cell_area,
        )
      )

    # Smooth PT fits vary with lambda.
    for lam in spec.smooth_lambdas:
      eps = _smooth_eps(q, lam)
      smooth_models: list[tuple[str, object, str, str]] = [
        (
          "PT_TLL_TLL_Smooth",
          _fit_pt_body(
            u_data,
            body_kind="tll",
            tail_family="tll",
            smooth_eps=eps,
            grid_size=spec.pt_grid_size,
            norm_times=spec.pt_norm_times,
            ridge=spec.ridge,
            rotation=spec.rotation,
          ),
          "tll",
          "tll",
        ),
        (
          "PT_TLL_NegLog_Smooth",
          _fit_pt_body(
            u_data,
            body_kind="tll",
            tail_family="neg_logistic",
            smooth_eps=eps,
            grid_size=spec.pt_grid_size,
            norm_times=spec.pt_norm_times,
            ridge=spec.ridge,
            rotation=spec.rotation,
          ),
          "tll",
          "neg_logistic",
        ),
        (
          "PT_Param_TLL_Smooth",
          _fit_pt_body(
            u_data,
            body_kind="parametric",
            tail_family="tll",
            smooth_eps=eps,
            grid_size=spec.pt_grid_size,
            norm_times=spec.pt_norm_times,
            ridge=spec.ridge,
            rotation=spec.rotation,
          ),
          "parametric",
          "tll",
        ),
        (
          "PT_Param_NegLog_Smooth",
          _fit_pt_body(
            u_data,
            body_kind="parametric",
            tail_family="neg_logistic",
            smooth_eps=eps,
            grid_size=spec.pt_grid_size,
            norm_times=spec.pt_norm_times,
            ridge=spec.ridge,
            rotation=spec.rotation,
          ),
          "parametric",
          "neg_logistic",
        ),
      ]

      for model_name, model, body_kind, tail_family in smooth_models:
        rows.extend(
          _transition_rows(
            spec=spec,
            q=q,
            lam=lam,
            variant="smooth",
            model_name=model_name,
            model=model,
            body_kind=body_kind,
            tail_family=tail_family,
            eval_grid=eval_grid,
            c_true_eval=c_true_eval,
            band_mask=band_mask,
            cell_area=cell_area,
          )
        )

    return ComboResult(spec=spec, status="ok", rows=rows)

  except torch.linalg.LinAlgError:
    return ComboResult(spec, "skipped (singular bandwidth)", [])
  # except Exception as exc:
  #   return ComboResult(spec, f"error: {exc!r}", [])

  except Exception:
    import traceback

    traceback.print_exc()
    raise


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    description="Transition-zone simulation study for lambda selection with TorchPTBicop."
  )
  parser.add_argument(
    "--families",
    nargs="+",
    choices=FAMILIES,
    default=list(DEFAULT_FAMILIES),
  )
  parser.add_argument("--taus", nargs="+", type=float, default=[0.3, 0.6])
  parser.add_argument(
    "--ns",
    nargs="+",
    type=int,
    default=[500, 1000, 2000, 5000, 10000, 20000],
  )
  parser.add_argument("--seeds", nargs="+", type=int, default=list(range(15)))
  parser.add_argument("--nu", type=int, default=3)
  parser.add_argument("--transition-grid-size", type=int, default=120)
  parser.add_argument("--grid-eps", type=float, default=1e-4)
  parser.add_argument("--pt-grid-size", type=int, default=100)
  parser.add_argument("--pt-norm-times", type=int, default=0)
  parser.add_argument(
    "--lambdas",
    nargs="+",
    type=float,
    default=list(DEFAULT_LAMBDAS),
    help="Candidate smoothing scalings lambda in eps = lambda * q.",
  )
  parser.add_argument(
    "--band-factor",
    type=float,
    default=DEFAULT_BAND_FACTOR,
    help="Half-width factor h/q for the fixed evaluation band around q.",
  )
  parser.add_argument("--ridge", type=float, default=1e-6)
  parser.add_argument(
    "--output",
    type=Path,
    default=Path("results/sim_study_torch_pt_transition_lambdas.csv"),
  )
  parser.add_argument(
    "--summary-output",
    type=Path,
    default=Path("results/sim_study_torch_pt_transition_lambdas_summary.csv"),
  )
  parser.add_argument("--workers", type=int, default=None)
  parser.add_argument(
    "--log-level",
    choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    default="INFO",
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
      transition_grid_size=args.transition_grid_size,
      grid_eps=args.grid_eps,
      smooth_lambdas=tuple(args.lambdas),
      band_factor=args.band_factor,
      rotation=FAMILY_ROTATION[family],
      ridge=args.ridge,
      pt_grid_size=args.pt_grid_size,
      pt_norm_times=args.pt_norm_times,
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
      LOG.info(
        "[%d/%d] %-8s | tau=%.2f | n=%5d | seed=%d -> %s",
        i,
        total,
        spec.family,
        spec.tau,
        spec.n,
        spec.seed,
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
    frame["model"], categories=list(MODEL_ORDER), ordered=True
  )
  frame["family"] = pd.Categorical(
    frame["family"].str.capitalize(),
    categories=["Clayton", "Gumbel", "Student"],
    ordered=True,
  )
  frame["variant"] = pd.Categorical(
    frame["variant"],
    categories=["baseline", "hard", "smooth"],
    ordered=True,
  )
  return frame.sort_values(
    ["family", "tau", "n", "model", "variant", "smooth_lambda"]
  ).reset_index(drop=True)


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
  if frame.empty:
    return frame
  cols = [
    c
    for c in [
      "family",
      "tau",
      "n",
      "variant",
      "model",
      "body_kind",
      "tail_family",
      "smooth_lambda",
    ]
    if c in frame.columns
  ]
  agg = frame.groupby(cols, dropna=False)[["ISE", "IAE"]].median().reset_index()
  return agg.sort_values(cols).reset_index(drop=True)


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
  frame = results_to_frame(results)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  frame.to_csv(args.output, index=False)
  LOG.info("wrote %d rows -> %s", len(frame), args.output)

  summary = summarize(frame)
  summary.to_csv(args.summary_output, index=False)
  LOG.info("wrote %d summary rows -> %s", len(summary), args.summary_output)


if __name__ == "__main__":
  main()
