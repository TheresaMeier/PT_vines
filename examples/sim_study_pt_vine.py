"""Simulation study for the Torch PT vine estimator.

Goal
----
Check that moving the PT pair-copula construction from 2D to a fixed
multivariate vine does not break anything.

Design
------
- fixed D-vine structure (default order 1,2,...,d)
- homogeneous DGPs: all pair-copulas in the true vine share the same family
- compare:
    * True
    * Parametric vinecop (pyvinecopulib)
    * TLL vinecop (pyvinecopulib)
    * Torch PT vinecop with
        - body_kind in {tll, parametric}
        - tail_family in {tll, neg_logistic}

Metrics
-------
Approximate the full-domain errors on a Monte Carlo uniform grid:
  - ISE
  - IAE
  - KL

Notes
-----
- The PT vine uses the user's TorchPTVinecop implementation.
- The pyvinecopulib baselines use a fixed D-vine structure.
- The parametric vine uses the default family search unless you narrow it
  with --parametric-family-set.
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
import pyvinecopulib as pv
import torch

from npptcop.torch_pt_vinecop import TorchPTVinecop

LOG = logging.getLogger("sim_study_torch_pt_vine")

FAMILIES: tuple[str, ...] = ("clayton", "gumbel", "student", "gaussian")
DEFAULT_FAMILIES: tuple[str, ...] = ("clayton", "gumbel", "student", "gaussian")
DEFAULT_DIMS: tuple[int, ...] = (3, 5, 10)
DEFAULT_TAUS: tuple[float, ...] = (0.3, 0.6)
DEFAULT_NS: tuple[int, ...] = (500, 1000, 2000, 5000)
DEFAULT_SEEDS: tuple[int, ...] = tuple(range(10))

MODEL_ORDER: tuple[str, ...] = (
    "True",
    "Parametric",
    "TLL",
    "PT_TLL_TLL",
    "PT_TLL_NegLog",
    "PT_Param_TLL",
    "PT_Param_NegLog",
)

COLUMNS: tuple[str, ...] = (
    "seed",
    "dim",
    "family",
    "tau",
    "n",
    "eval_size",
    "structure",
    "model",
    "body_kind",
    "tail_family",
    "ISE",
    "IAE",
    "KL",
)


@dataclass(frozen=True)
class ComboSpec:
    seed: int
    dim: int
    family: str
    tau: float
    n: int
    eval_size: int
    nu: int
    smooth_eps: float
    pt_grid_size: int
    pt_eps: float
    pt_norm_times: int
    rotation: int
    parametric_family_set: str


@dataclass(frozen=True)
class ComboResult:
    spec: ComboSpec
    status: str
    rows: list[dict[str, object]]


def _init_worker() -> None:
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)


def copula_params(family: str, tau: float, nu: int = 3) -> dict[str, float]:
    """Map Kendall's tau to the family parameters used in the DGP."""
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


def _make_bicop(family: str, params: dict[str, float]) -> pv.Bicop:
    """Create a pyvinecopulib Bicop for the DGP."""
    if family == "clayton":
        return pv.Bicop(
            family=pv.BicopFamily.clayton,
            rotation=0,
            parameters=np.array([[params["theta"]]], dtype=float),
        )
    if family == "gumbel":
        return pv.Bicop(
            family=pv.BicopFamily.gumbel,
            rotation=0,
            parameters=np.array([[params["theta"]]], dtype=float),
        )
    if family == "gaussian":
        return pv.Bicop(
            family=pv.BicopFamily.gaussian,
            parameters=np.array([[params["rho"]]], dtype=float),
        )
    if family == "student":
        return pv.Bicop(
            family=pv.BicopFamily.student,
            parameters=np.array([[params["rho"]], [params["nu"]]], dtype=float),
        )
    raise ValueError(f"Unknown family: {family}")


def _true_pair_copulas(dim: int, family: str, tau: float, nu: int) -> list[list[pv.Bicop]]:
    """Homogeneous D-vine: same pair-copula family on every edge."""
    params = copula_params(family, tau, nu)
    pair_copulas: list[list[pv.Bicop]] = []
    for tree in range(dim - 1):
        row = [_make_bicop(family, params) for _ in range(dim - tree - 1)]
        pair_copulas.append(row)
    return pair_copulas


def _structure(dim: int) -> pv.RVineStructure:
    """Fixed D-vine structure with natural order 1,2,...,d."""
    return pv.DVineStructure.from_order(list(range(1, dim + 1)))


def _parametric_family_set_from_name(name: str) -> list[pv.BicopFamily]:
    """
    Controls for the parametric baseline.

    'all' is the default fit search in pyvinecopulib.
    'simple' keeps the search smaller and faster.
    """
    if name == "all":
        return []
    if name == "simple":
        return [
            pv.BicopFamily.indep,
            pv.BicopFamily.gaussian,
            pv.BicopFamily.student,
            pv.BicopFamily.clayton,
            pv.BicopFamily.gumbel,
            pv.BicopFamily.frank,
        ]
    raise ValueError(f"Unknown parametric_family_set: {name}")


def _fit_parametric_vine(u: np.ndarray, structure: pv.RVineStructure, family_set: str) -> pv.Vinecop:
    controls = pv.FitControlsVinecop(
        family_set=_parametric_family_set_from_name(family_set),
        num_threads=1,
    )
    return pv.Vinecop.from_data(data=np.asfortranarray(u), structure=structure, controls=controls)


def _fit_tll_vine(u: np.ndarray, structure: pv.RVineStructure) -> pv.Vinecop:
    controls = pv.FitControlsVinecop(
        family_set=[pv.BicopFamily.tll],
        num_threads=1,
    )
    return pv.Vinecop.from_data(data=np.asfortranarray(u), structure=structure, controls=controls)


def _fit_pt_vine(
    u: np.ndarray,
    structure: pv.RVineStructure,
    *,
    body_kind: str,
    tail_family: str,
    smooth_eps: float,
    pt_grid_size: int,
    pt_eps: float,
    pt_norm_times: int,
) -> TorchPTVinecop:
    u_t = torch.as_tensor(u, dtype=torch.float64)
    return TorchPTVinecop.from_data(
        u_t,
        structure=structure,
        pt_bicop_kwargs={
            "grid_size": pt_grid_size,
            "eps": pt_eps,
            "norm_times": pt_norm_times,
            "body_kind": body_kind,
            "tail_family": tail_family,
            "smooth_eps": smooth_eps,
        },
    )


def _monte_carlo_metrics(true_pdf: np.ndarray, est_pdf: np.ndarray) -> dict[str, float]:
    """Uniform Monte Carlo approximation of full-domain integrals over [0,1]^d."""
    eps = 1e-300
    true_pos = np.clip(true_pdf, eps, None)
    est_pos = np.clip(est_pdf, eps, None)

    diff = est_pdf - true_pdf
    ise = float(np.mean(diff**2))
    iae = float(np.mean(np.abs(diff)))
    kl = float(np.mean(true_pos * np.log(true_pos / est_pos)))
    return {"ISE": ise, "IAE": iae, "KL": kl}


def _predict_pdf(model, u_eval: np.ndarray) -> np.ndarray:
    """Return density evaluations as a 1D numpy array."""
    if isinstance(model, pv.Vinecop):
        return np.asarray(model.pdf(np.asfortranarray(u_eval)), dtype=float).reshape(-1)
    u_t = torch.as_tensor(u_eval, dtype=torch.float64)
    out = model.pdf(u_t)
    if isinstance(out, torch.Tensor):
        return out.detach().cpu().numpy().reshape(-1)
    return np.asarray(out, dtype=float).reshape(-1)


def _base_row(
    spec: ComboSpec,
    model: str,
    body_kind: str | None,
    tail_family: str | None,
) -> dict[str, object]:
    return {
        "seed": spec.seed,
        "dim": spec.dim,
        "family": spec.family,
        "tau": spec.tau,
        "n": spec.n,
        "eval_size": spec.eval_size,
        "structure": "dvine",
        "model": model,
        "body_kind": body_kind,
        "tail_family": tail_family,
    }


def run_combo(spec: ComboSpec) -> ComboResult:
    try:
        structure = _structure(spec.dim)
        true_vine = pv.Vinecop.from_structure(
            structure=structure,
            pair_copulas=_true_pair_copulas(spec.dim, spec.family, spec.tau, spec.nu),
        )

        train = np.asarray(true_vine.simulate(n=spec.n, seeds=[spec.seed]), dtype=float)

        rng = np.random.default_rng(spec.seed + 20260729)
        u_eval = rng.uniform(size=(spec.eval_size, spec.dim)).astype(float)

        true_pdf = np.asarray(true_vine.pdf(np.asfortranarray(u_eval)), dtype=float).reshape(-1)

        param_vine = _fit_parametric_vine(train, structure, spec.parametric_family_set)
        tll_vine = _fit_tll_vine(train, structure)

        pt_models: list[tuple[str, object, str | None, str | None]] = [
            (
                "PT_TLL_TLL",
                _fit_pt_vine(
                    train,
                    structure,
                    body_kind="tll",
                    tail_family="tll",
                    smooth_eps=spec.smooth_eps,
                    pt_grid_size=spec.pt_grid_size,
                    pt_eps=spec.pt_eps,
                    pt_norm_times=spec.pt_norm_times,
                ),
                "tll",
                "tll",
            ),
            (
                "PT_TLL_NegLog",
                _fit_pt_vine(
                    train,
                    structure,
                    body_kind="tll",
                    tail_family="neg_logistic",
                    smooth_eps=spec.smooth_eps,
                    pt_grid_size=spec.pt_grid_size,
                    pt_eps=spec.pt_eps,
                    pt_norm_times=spec.pt_norm_times,
                ),
                "tll",
                "neg_logistic",
            ),
            (
                "PT_Param_TLL",
                _fit_pt_vine(
                    train,
                    structure,
                    body_kind="parametric",
                    tail_family="tll",
                    smooth_eps=spec.smooth_eps,
                    pt_grid_size=spec.pt_grid_size,
                    pt_eps=spec.pt_eps,
                    pt_norm_times=spec.pt_norm_times,
                ),
                "parametric",
                "tll",
            ),
            (
                "PT_Param_NegLog",
                _fit_pt_vine(
                    train,
                    structure,
                    body_kind="parametric",
                    tail_family="neg_logistic",
                    smooth_eps=spec.smooth_eps,
                    pt_grid_size=spec.pt_grid_size,
                    pt_eps=spec.pt_eps,
                    pt_norm_times=spec.pt_norm_times,
                ),
                "parametric",
                "neg_logistic",
            ),
        ]

        rows: list[dict[str, object]] = []

        for model_name, model, body_kind, tail_family in [
            ("True", true_vine, None, None),
            ("Parametric", param_vine, None, None),
            ("TLL", tll_vine, "tll", None),
        ]:
            est_pdf = _predict_pdf(model, u_eval)
            metrics = _monte_carlo_metrics(true_pdf, est_pdf)
            rows.append({**_base_row(spec, model_name, body_kind, tail_family), **metrics})

        for model_name, model, body_kind, tail_family in pt_models:
            est_pdf = _predict_pdf(model, u_eval)
            metrics = _monte_carlo_metrics(true_pdf, est_pdf)
            rows.append({**_base_row(spec, model_name, body_kind, tail_family), **metrics})

        return ComboResult(spec=spec, status="ok", rows=rows)

    except Exception as exc:
        return ComboResult(spec, f"error: {exc!r}", [])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dims", nargs="+", type=int, default=list(DEFAULT_DIMS))
    p.add_argument("--families", nargs="+", choices=FAMILIES, default=list(DEFAULT_FAMILIES))
    p.add_argument("--taus", nargs="+", type=float, default=list(DEFAULT_TAUS))
    p.add_argument("--ns", nargs="+", type=int, default=list(DEFAULT_NS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    p.add_argument("--nu", type=int, default=3)
    p.add_argument("--eval-size", type=int, default=2000)
    p.add_argument("--smooth-eps", type=float, default=0.5)
    p.add_argument("--pt-grid-size", type=int, default=100)
    p.add_argument("--pt-eps", type=float, default=1e-4)
    p.add_argument("--pt-norm-times", type=int, default=3)
    p.add_argument(
        "--parametric-family-set",
        choices=["all", "simple"],
        default="all",
        help="Family set used for the parametric vine baseline.",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("results/sim_study_torch_pt_vine.csv"),
    )
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    p.add_argument("--dry-run", action="store_true")
    return p


def enumerate_combos(args: argparse.Namespace) -> list[ComboSpec]:
    combos = []
    for seed, dim, family, tau, n in product(args.seeds, args.dims, args.families, args.taus, args.ns):
        combos.append(
            ComboSpec(
                seed=seed,
                dim=dim,
                family=family,
                tau=tau,
                n=n,
                eval_size=args.eval_size,
                nu=args.nu,
                smooth_eps=args.smooth_eps,
                pt_grid_size=args.pt_grid_size,
                pt_eps=args.pt_eps,
                pt_norm_times=args.pt_norm_times,
                rotation=0,
                parametric_family_set=args.parametric_family_set,
            )
        )
    return combos


def append_rows_to_csv(path: Path, rows: list[dict[str, object]], *, write_header: bool) -> None:
    mode = "w" if write_header else "a"
    with path.open(mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(COLUMNS))
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col) for col in COLUMNS})


def run_study_streaming(specs: list[ComboSpec], workers: int, output: Path) -> None:
    ctx = mp.get_context("spawn")
    total = len(specs)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()

    first_write = True
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_worker) as executor:
        futures = {executor.submit(run_combo, spec): spec for spec in specs}
        for i, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            spec = result.spec
            LOG.info(
                "[%d/%d] d=%d | %-8s | tau=%.2f | n=%5d | seed=%d -> %s",
                i,
                total,
                spec.dim,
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