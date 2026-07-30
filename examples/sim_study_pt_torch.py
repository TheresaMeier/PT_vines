#!/usr/bin/env python3
"""Full-domain sanity-check simulation study for the Torch PT estimator.

This is a trimmed version of the previous full study. It keeps the same
benchmark setup, uses nu = 3, and compares only the full-grid performance of:

  - True copula
  - Parametric body
  - Torch TLL baseline
  - TorchPTBicop smooth PT models with
      * body_kind in {tll, parametric}
      * tail_family in {tll, neg_logistic}

Only full-grid ISE / IAE / KL are reported.
"""

from __future__ import annotations

import argparse
import csv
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

from npptcop.torch_pt_bicop import TorchPTBicop

LOG = logging.getLogger("sim_study_torch_pt_full")

FAMILIES: tuple[str, ...] = ("clayton", "gumbel", "student", "gaussian")
DEFAULT_FAMILIES: tuple[str, ...] = ("clayton", "gumbel", "student", "gaussian")

FAMILY_ROTATION: dict[str, int] = {
  "clayton": 0,
  "gumbel": 180,
  "student": 0,
  "gaussian": 0,
}

BODY_KINDS: tuple[str, ...] = ("tll", "parametric")
TAIL_FAMILIES: tuple[str, ...] = ("tll", "neg_logistic")

MODEL_ORDER: tuple[str, ...] = (
  "True",
  "Parametric",
  "TLL",
  "PT_TLL_TLL_Smooth",
  "PT_TLL_NegLog_Smooth",
  "PT_Param_TLL_Smooth",
  "PT_Param_NegLog_Smooth",
)

COLUMNS: tuple[str, ...] = (
  "seed",
  "family",
  "tau",
  "n",
  "smooth_c",
  "grid_size",
  "grid_eps",
  "rotation",
  "model",
  "body_kind",
  "tail_family",
  "variant",
  "target",
  "ISE",
  "IAE",
  "KL",
)


def unit_grid(size: int = 50, eps: float = 1e-4) -> tuple[Tensor, float]:
  """Cartesian grid on [eps, 1-eps]^2 and its cell area."""
  u_1d = torch.linspace(eps, 1.0 - eps, size, dtype=torch.float64)
  grid = torch.cartesian_prod(u_1d, u_1d)
  cell_area = float((u_1d[1] - u_1d[0]) ** 2)
  return grid, cell_area


def grid_metrics_density(
  est: Tensor,
  truth: Tensor,
  cell_area: float,
  eps: float = 1e-12,
) -> dict[str, float]:
  """Integrated density errors of est against truth on a regular grid."""
  est = torch.as_tensor(est, dtype=torch.float64)
  truth = torch.as_tensor(truth, dtype=torch.float64)
  est_pos = est.clamp_min(eps)
  truth_pos = truth.clamp_min(eps)

  ise = ((est - truth) ** 2).sum() * cell_area
  iae = (est - truth).abs().sum() * cell_area
  kl = (truth_pos * (truth_pos / est_pos).log() - truth + est).sum() * cell_area
  return {"ISE": float(ise), "IAE": float(iae), "KL": float(kl)}


@dataclass(frozen=True)
class ComboSpec:
  seed: int
  family: str
  tau: float
  n: int
  nu: int
  grid_size: int
  grid_eps: float
  smooth_c: float
  rotation: int
  ridge: float
  pt_grid_size: int
  pt_eps: float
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


def copula_params(family: str, tau: float, nu: int = 3) -> dict[str, float]:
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
  if family == "gaussian":
    return pv.Bicop(
      family=pv.BicopFamily.gaussian,  # pyright: ignore[reportAttributeAccessIssue]
      parameters=np.array([[params["rho"]]], dtype=float),
    )
  if family == "student":
    return pv.Bicop(
      family=pv.BicopFamily.student,  # pyright: ignore[reportAttributeAccessIssue]
      parameters=np.array([[params["rho"]], [params["nu"]]], dtype=float),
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
  grid_size: int,
  grid_eps: float,
  norm_times: int,
  ridge: float,
) -> TorchPTBicop:
  return TorchPTBicop.from_data(
    u_data,
    grid_size=grid_size,
    eps=grid_eps,
    norm_times=norm_times,
    body_kind=body_kind,
    tail_family=tail_family,
    ridge=ridge,
  )


def _predict(model: object, grid: Tensor) -> Tensor:
  if isinstance(model, pv.Bicop):
    return torch.as_tensor(model.pdf(grid.numpy()), dtype=torch.float64)
  return model.pdf(grid)  # TorchBicop / TorchPTBicop


def _base_row(
  spec: ComboSpec,
  model: str,
  body_kind: str | None,
  tail_family: str | None,
  variant: str,
) -> dict[str, object]:
  return {
    "seed": spec.seed,
    "family": spec.family,
    "tau": spec.tau,
    "n": spec.n,
    "smooth_c": spec.smooth_c,
    "grid_size": spec.grid_size,
    "grid_eps": spec.grid_eps,
    "rotation": spec.rotation,
    "model": model,
    "body_kind": body_kind,
    "tail_family": tail_family,
    "variant": variant,
    "target": "c",
  }


def _rows_for_density(
  spec: ComboSpec,
  model: str,
  body_kind: str | None,
  tail_family: str | None,
  variant: str,
  est: Tensor,
  truth: Tensor,
  cell_area: float,
) -> list[dict[str, object]]:
  metrics = grid_metrics_density(est, truth, cell_area)
  return [
    {**_base_row(spec, model, body_kind, tail_family, variant), **metrics}
  ]


def run_combo(spec: ComboSpec) -> ComboResult:
  try:
    params = copula_params(spec.family, spec.tau, spec.nu)
    bicop = set_bicop(spec.family, params)

    u_data = torch.as_tensor(
      bicop.simulate(spec.n, seeds=[spec.seed]), dtype=torch.float64
    )

    grid, cell_area = unit_grid(spec.grid_size, spec.grid_eps)
    eval_grid = _reflect(grid, spec.rotation)
    c_true = torch.as_tensor(bicop.pdf(eval_grid.numpy()), dtype=torch.float64)

    rows: list[dict[str, object]] = []

    param_model = _fit_parametric_body(u_data)
    tll_model = _fit_tll_body(u_data)

    rows.extend(
      _rows_for_density(
        spec=spec,
        model="True",
        body_kind=None,
        tail_family=None,
        variant="baseline",
        est=c_true,
        truth=c_true,
        cell_area=cell_area,
      )
    )
    rows.extend(
      _rows_for_density(
        spec=spec,
        model="Parametric",
        body_kind=None,
        tail_family=None,
        variant="baseline",
        est=torch.as_tensor(
          param_model.pdf(eval_grid.numpy()), dtype=torch.float64
        ),
        truth=c_true,
        cell_area=cell_area,
      )
    )
    rows.extend(
      _rows_for_density(
        spec=spec,
        model="TLL",
        body_kind="tll",
        tail_family=None,
        variant="baseline",
        est=tll_model.pdf(eval_grid),
        truth=c_true,
        cell_area=cell_area,
      )
    )

    for body_kind in BODY_KINDS:
      for tail_family in TAIL_FAMILIES:
        pt_model = _fit_pt_body(
          u_data,
          body_kind=body_kind,
          tail_family=tail_family,
          grid_size=spec.pt_grid_size,
          grid_eps=spec.pt_eps,
          norm_times=spec.pt_norm_times,
          ridge=spec.ridge,
        )
        rows.extend(
          _rows_for_density(
            spec=spec,
            model=_pt_model_name(body_kind, tail_family, smooth=True),
            body_kind=body_kind,
            tail_family=tail_family,
            variant="smooth",
            est=pt_model.pdf(eval_grid),
            truth=c_true,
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


def _pt_model_name(body_kind: str, tail_family: str, smooth: bool) -> str:
  body = "TLL" if body_kind == "tll" else "Param"
  tail = "TLL" if tail_family == "tll" else "NegLog"
  return f"PT_{body}_{tail}" + ("_Smooth" if smooth else "")


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    description="Full-domain TorchPTBicop sanity-check study."
  )
  parser.add_argument(
    "--families", nargs="+", choices=FAMILIES, default=list(DEFAULT_FAMILIES)
  )
  parser.add_argument("--taus", nargs="+", type=float, default=[0.3, 0.6])
  parser.add_argument(
    "--ns", nargs="+", type=int, default=[500, 1000, 2000, 5000, 10000, 20000]
  )
  parser.add_argument("--seeds", nargs="+", type=int, default=list(range(30)))
  parser.add_argument("--nu", type=int, default=3)
  parser.add_argument("--grid-size", type=int, default=500)
  parser.add_argument("--grid-eps", type=float, default=1e-4)
  parser.add_argument("--smooth-c", type=float, default=0.5)
  parser.add_argument("--ridge", type=float, default=1e-6)
  parser.add_argument("--pt-grid-size", type=int, default=100)
  parser.add_argument("--pt-eps", type=float, default=1e-4)
  parser.add_argument("--pt-norm-times", type=int, default=3)
  parser.add_argument(
    "--output",
    type=Path,
    default=Path("results/sim_study_torch_pt_full.csv"),
  )
  parser.add_argument(
    "--summary-output",
    type=Path,
    default=Path("results/sim_study_torch_pt_full_summary.csv"),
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
      grid_size=args.grid_size,
      grid_eps=args.grid_eps,
      smooth_c=args.smooth_c,
      rotation=FAMILY_ROTATION[family],
      ridge=args.ridge,
      pt_grid_size=args.pt_grid_size,
      pt_eps=args.pt_eps,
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
    categories=["Clayton", "Gumbel", "Student", "Gaussian"],
    ordered=True,
  )
  frame["variant"] = pd.Categorical(
    frame["variant"], categories=["baseline", "smooth"], ordered=True
  )
  return frame.sort_values(
    ["family", "tau", "n", "model", "variant"]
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
      "model",
      "body_kind",
      "tail_family",
      "variant",
    ]
    if c in frame.columns
  ]
  agg = (
    frame.groupby(cols, dropna=False)[["ISE", "IAE", "KL"]]
    .median()
    .reset_index()
  )
  return agg.sort_values(cols).reset_index(drop=True)


def append_rows_to_csv(
  path: Path,
  rows: list[dict[str, object]],
  *,
  write_header: bool,
) -> None:
  mode = "w" if write_header else "a"
  with path.open(mode, newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(COLUMNS))
    if write_header:
      writer.writeheader()
    for row in rows:
      writer.writerow({col: row.get(col) for col in COLUMNS})


def run_study_streaming(
  specs: list[ComboSpec], workers: int, output: Path
) -> None:
  ctx = mp.get_context("spawn")
  total = len(specs)

  output.parent.mkdir(parents=True, exist_ok=True)
  if output.exists():
    output.unlink()

  first_write = True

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
      if result.rows:
        append_rows_to_csv(output, result.rows, write_header=first_write)
        first_write = False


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

  run_study_streaming(specs, workers, args.output)
  LOG.info("wrote streamed rows -> %s", args.output)


if __name__ == "__main__":
  main()
