"""Run the corner-detection simulation study.

This is the notebook logic turned into a standalone script so it can run
cleanly on a cluster job.

The script writes a CSV with one row per
    iteration x min_run x tau x family x sample size.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyvinecopulib as pv
import torch

from npptcop.corner_selector import select_corner_q


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Corner-detection simulation study for Gaussian / Student / Clayton / Gumbel copulas."
  )
  parser.add_argument(
    "--output-csv",
    type=Path,
    default=Path("results") / "sim_study_corner_selection.csv",
    help="Where to write the simulation results CSV.",
  )
  parser.add_argument(
    "--num-it", type=int, default=100, help="Number of Monte Carlo iterations."
  )
  parser.add_argument(
    "--n-list",
    type=int,
    nargs="+",
    default=[500, 1000, 2000, 5000, 10000, 20000],
    help="Sample sizes to simulate.",
  )
  parser.add_argument(
    "--taus",
    type=float,
    nargs="+",
    default=[0.3, 0.6],
    help="Target Kendall's tau values.",
  )
  parser.add_argument(
    "--min-runs",
    type=int,
    nargs="+",
    default=[20, 50, 100],
    help="min_run values passed to select_corner_q.",
  )
  parser.add_argument(
    "--q-min",
    type=float,
    default=0.001,
    help="Lower bound of the q grid.",
  )
  parser.add_argument(
    "--q-max",
    type=float,
    default=0.5,
    help="Upper bound of the q grid (exclusive).",
  )
  parser.add_argument(
    "--q-step",
    type=float,
    default=0.001,
    help="Step size for the q grid.",
  )
  parser.add_argument(
    "--seed-offset",
    type=int,
    default=0,
    help="Optional offset added to the simulation seed.",
  )
  return parser.parse_args()


def make_families() -> dict[str, callable]:
  return {
    "Gaussian": lambda tau: pv.Bicop(
      family=pv.BicopFamily.gaussian,
      parameters=np.array([[math.sin(math.pi * tau / 2.0)]], dtype=float),
    ),
    "Student": lambda tau: pv.Bicop(
      family=pv.BicopFamily.student,
      parameters=np.array([[math.sin(math.pi * tau / 2.0)], [3]], dtype=float),
    ),
    "Clayton": lambda tau: pv.Bicop(
      family=pv.BicopFamily.clayton,
      rotation=180,
      parameters=np.array([[2.0 * tau / (1.0 - tau)]], dtype=float),
    ),
    "Gumbel": lambda tau: pv.Bicop(
      family=pv.BicopFamily.gumbel,
      rotation=90,
      parameters=np.array([[1.0 / (1.0 - tau)]], dtype=float),
    ),
  }


def run_simulation(args: argparse.Namespace) -> pd.DataFrame:
  q_grid = np.arange(args.q_min, args.q_max, args.q_step)
  families = make_families()
  results: list[dict[str, object]] = []

  for i in range(args.num_it):
    for min_run in args.min_runs:
      for tau in args.taus:
        for fam_name, bicop_fun in families.items():
          bicop = bicop_fun(tau)

          for n in args.n_list:
            u = torch.as_tensor(
              bicop.simulate(n, seeds=[int(args.seed_offset + i * n)]),
              dtype=torch.float64,
            )

            active_corners = 0
            q_vals: list[float] = []
            eta_vals: list[float] = []

            for rot in [0, 90, 180, 270]:
              path, plateau, eta = select_corner_q(
                u,
                rotation=rot,
                min_run=min_run,
                q_grid=q_grid,
              )

              if not plateau.found or plateau.q_selected is None:
                continue

              eta_hat = eta[0]
              eta_ci = np.asarray(eta[1], dtype=float)

              if not (eta_ci[0] <= 1.0 <= eta_ci[1]):
                continue

              q_vals.append(float(plateau.q_selected))
              eta_vals.append(float(eta_hat))
              active_corners += 1

            results.append(
              {
                "iteration": i,
                "family": fam_name,
                "tau": tau,
                "min_run": min_run,
                "n": n,
                "q": np.mean(q_vals) if q_vals else None,
                "eta_hat": np.mean(eta_vals) if eta_vals else None,
                "active_corners": active_corners,
              }
            )

    print(f"Iteration {i} completed.")

  return pd.DataFrame(results)


def main() -> None:
  args = parse_args()
  args.output_csv.parent.mkdir(parents=True, exist_ok=True)

  results_df = run_simulation(args)
  results_df.to_csv(args.output_csv, index=False)
  print(f"Saved {len(results_df):,} rows to {args.output_csv}")


if __name__ == "__main__":
  main()
