#!/usr/bin/env python3
"""Stage-1 simulation study for selecting the smoothing width epsilon.

This script focuses only on the transition region, so it is much faster than the full study.

For each (seed, family, tau, n) cell it:
  - simulates pseudo-observations,
  - fits the parametric body and TLL body once per candidate smoothing width,
  - for each smooth fraction c, sets eps = c * q with q = n**(-1/2),
  - evaluates the true copula, parametric body, TLL body, and the smooth PT
    models on a fixed symmetric band around q,
  - records ISE / IAE.

No hard PT models are fitted in this stage.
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

from npptcop import grid_metrics_density, unit_grid
from npptcop.pt import PiecewiseTailCopula

LOG = logging.getLogger("sim_study_pt_select_eps")

FAMILIES: tuple[str, ...] = ("clayton", "gumbel", "student", "gaussian")
DEFAULT_FAMILIES: tuple[str, ...] = ("clayton", "gumbel", "student")
FAMILY_ROTATION: dict[str, int] = {
  "clayton": 0,
  "gumbel": 180,
  "student": 0,
  "gaussian": 0,
}

TAIL_PARAM_FAMILIES: tuple[str, ...] = (
  "neg_logistic",
  "logistic",
  "husler_reiss",
  "dirichlet",
)

BODY_KINDS: tuple[str, ...] = ("tll", "parametric")
DEFAULT_SMOOTH_CS: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
DEFAULT_BAND_FACTOR: float = 0.75

MODEL_ORDER: tuple[str, ...] = (
  "True",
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
  "smooth_c",
  "smooth_eps",
  "band_h",
  "transition_grid_size",
  "grid_eps",
  "rotation",
  "model",
  "tail_family",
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
  smooth_cs: tuple[float, ...]
  band_factor: float
  rotation: int
  ridge: float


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
  raise ValueError(f"Unknown family: {family}")


def _smooth_eps(q: float, c: float) -> float:
  return float(c * q)


def _pt_model_name(body_kind: str, tail_family: str) -> str:
  body = "TLL" if body_kind == "tll" else "Param"
  tail = {
    "tll": "TLL",
    "neg_logistic": "NegLog",
    "logistic": "Logistic",
    "husler_reiss": "HuslerReiss",
    "dirichlet": "Dirichlet",
  }[tail_family]
  return f"PT_{body}_{tail}_Smooth"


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


def _predict(model: object, grid: Tensor) -> Tensor:
  if hasattr(model, "evaluate"):
    return model.evaluate(grid)
  if hasattr(model, "pdf"):
    return torch.as_tensor(model.pdf(grid.numpy()), dtype=torch.float64)
  return model.c(grid)  # type: ignore[attr-defined]


def _evaluation_grid(
  q: float, band_h: float, size: int, grid_eps: float
) -> tuple[Tensor, float]:
  """Square grid around q inside [q-band_h, q+band_h]^2, clipped to [0,1]^2."""
  grid_unit, cell_area_unit = unit_grid(size, grid_eps)
  lo = max(0.0, q - band_h)
  hi = min(1.0, q + band_h)
  grid = lo + (hi - lo) * grid_unit
  cell_area = (hi - lo) * (hi - lo) * cell_area_unit
  return grid, cell_area


def _transition_rows(
  spec: ComboSpec,
  q: float,
  smooth_c: float,
  band_mask: Tensor,
  model_name: str,
  model: object,
  tail_family: str | None,
  eval_grid: Tensor,
  c_true_eval: Tensor,
  cell_area: float,
) -> list[dict[str, object]]:
  eps = _smooth_eps(q, smooth_c)

  c_est = c_true_eval if model_name == "True" else _predict(model, eval_grid)
  metrics = grid_metrics_density(
    c_est[band_mask], c_true_eval[band_mask], cell_area
  )

  return [
    {
      "seed": spec.seed,
      "family": spec.family,
      "tau": spec.tau,
      "n": spec.n,
      "q": q,
      "smooth_c": smooth_c,
      "smooth_eps": eps,
      "band_h": spec.band_factor * q,
      "transition_grid_size": spec.transition_grid_size,
      "grid_eps": spec.grid_eps,
      "rotation": spec.rotation,
      "model": model_name,
      "tail_family": tail_family,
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

    eval_ref, cell_area = _evaluation_grid(
      q=q, band_h=band_h, size=spec.transition_grid_size, grid_eps=spec.grid_eps
    )
    eval_grid = _reflect(eval_ref, spec.rotation)
    c_true_eval = torch.as_tensor(
      bicop.pdf(eval_grid.numpy()), dtype=torch.float64
    )

    max_uv = torch.maximum(eval_ref[:, 0], eval_ref[:, 1])
    band_mask = (max_uv > (q - band_h)) & (max_uv < (q + band_h))
    if int(band_mask.sum()) == 0:
      return ComboResult(
        spec=spec, status="skipped (empty evaluation band)", rows=[]
      )

    rows: list[dict[str, object]] = []

    for smooth_c in spec.smooth_cs:
      eps = _smooth_eps(q, smooth_c)

      rows.extend(
        _transition_rows(
          spec=spec,
          q=q,
          smooth_c=smooth_c,
          band_mask=band_mask,
          model_name="True",
          model=bicop,
          tail_family=None,
          eval_grid=eval_grid,
          c_true_eval=c_true_eval,
          cell_area=cell_area,
        )
      )

      for body_kind in BODY_KINDS:
        for tail_family in ("tll",) + TAIL_PARAM_FAMILIES:
          model_name = _pt_model_name(body_kind, tail_family)
          model = _fit_pt(
            u_data=u_data,
            q=q,
            rotation=spec.rotation,
            body_kind=body_kind,
            tail_family=tail_family,
            smooth_eps=eps,
            ridge=spec.ridge,
          )
          rows.extend(
            _transition_rows(
              spec=spec,
              q=q,
              smooth_c=smooth_c,
              band_mask=band_mask,
              model_name=model_name,
              model=model,
              tail_family=tail_family,
              eval_grid=eval_grid,
              c_true_eval=c_true_eval,
              cell_area=cell_area,
            )
          )

    return ComboResult(spec=spec, status="ok", rows=rows)

  except torch.linalg.LinAlgError:
    return ComboResult(spec, "skipped (singular bandwidth)", [])
  except Exception as exc:
    return ComboResult(spec, f"error: {exc!r}", [])


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    description="Stage-1 transition-only simulation study for epsilon selection."
  )
  parser.add_argument(
    "--families", nargs="+", choices=FAMILIES, default=list(DEFAULT_FAMILIES)
  )
  parser.add_argument("--taus", nargs="+", type=float, default=[0.4, 0.8])
  parser.add_argument(
    "--ns", nargs="+", type=int, default=[500, 1000, 2000, 5000, 10000, 20000]
  )
  parser.add_argument("--seeds", nargs="+", type=int, default=list(range(15)))
  parser.add_argument("--nu", type=int, default=4)
  parser.add_argument("--transition-grid-size", type=int, default=120)
  parser.add_argument("--grid-eps", type=float, default=1e-4)
  parser.add_argument(
    "--smooth-cs",
    nargs="+",
    type=float,
    default=list(DEFAULT_SMOOTH_CS),
    help="Candidate relative smoothing widths c in eps = c*q.",
  )
  parser.add_argument(
    "--band-factor",
    type=float,
    default=DEFAULT_BAND_FACTOR,
    help="Half-width factor h/q for the fixed evaluation band around q.",
  )
  parser.add_argument("--ridge", type=float, default=1e-6)
  parser.add_argument(
    "--output", type=Path, default=Path("results/sim_study_pt_select_eps.csv")
  )
  parser.add_argument(
    "--summary-output",
    type=Path,
    default=Path("results/sim_study_pt_select_eps_summary.csv"),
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
      smooth_cs=tuple(args.smooth_cs),
      band_factor=args.band_factor,
      rotation=FAMILY_ROTATION[family],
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
    frame["model"], categories=MODEL_ORDER, ordered=True
  )
  frame["family"] = pd.Categorical(
    frame["family"].str.capitalize(),
    categories=["Clayton", "Gumbel", "Student", "Gaussian"],
    ordered=True,
  )
  return frame.sort_values(
    ["family", "tau", "n", "smooth_c", "model", "target"]
  ).reset_index(drop=True)


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
  if frame.empty:
    return frame
  cols = [
    c
    for c in ["family", "tau", "n", "smooth_c", "model", "tail_family"]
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
