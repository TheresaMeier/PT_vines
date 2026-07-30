#!/usr/bin/env python3
"""Plot lambda-smoothing simulation results.

Creates one figure per PT base model. Each figure contains:
  - TLL baseline
  - Parametric baseline
  - smooth PT curves for different lambda values

Expected input columns:
  family, tau, n, model, ISE
Optional:
  variant, smooth_lambda, smooth_eps, target

Legend labels use "lambda = ...".
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_FAMILIES = ["Clayton", "Gumbel", "Student"]


def parse_args() -> argparse.Namespace:
  p = argparse.ArgumentParser(description="Plot lambda-smoothing results.")
  p.add_argument(
    "--input",
    type=Path,
    default=Path("results/sim_study_torch_pt_transition_lambdas.csv"),
  )
  p.add_argument(
    "--output-dir",
    type=Path,
    default=Path("latex/figures/lambda_smoothing"),
  )
  p.add_argument(
    "--families",
    nargs="+",
    default=DEFAULT_FAMILIES,
    help="Families to include.",
  )
  p.add_argument(
    "--models",
    nargs="+",
    default=None,
    help="Optional list of PT base models to plot. If omitted, all PT base models are used.",
  )
  p.add_argument(
    "--log-y",
    action="store_true",
    help="Use log scale on the y-axis.",
  )
  p.add_argument(
    "--min-n",
    type=int,
    default=0,
    help="Drop rows with n smaller than this value.",
  )
  return p.parse_args()


def normalize(df: pd.DataFrame) -> pd.DataFrame:
  df = df.copy()

  fam_map = {
    "clayton": "Clayton",
    "gumbel": "Gumbel",
    "student": "Student",
    "gaussian": "Gaussian",
  }
  if "family" in df.columns:
    df["family"] = df["family"].astype(str).str.strip().replace(fam_map)

  for col in [
    "tau",
    "n",
    "smooth_c",
    "smooth_lambda",
    "smooth_eps",
    "band_h",
    "ISE",
    "IAE",
    "KL",
  ]:
    if col in df.columns:
      df[col] = pd.to_numeric(df[col], errors="coerce")

  # Prefer smooth_lambda, but keep smooth_c compatibility.
  if "smooth_lambda" not in df.columns and "smooth_c" in df.columns:
    df["smooth_lambda"] = pd.to_numeric(df["smooth_c"], errors="coerce")

  for col in ["model", "tail_family", "target", "variant"]:
    if col in df.columns:
      df[col] = df[col].astype(str).str.strip()

  # Infer variant if needed.
  if "variant" not in df.columns and "model" in df.columns:
    model_str = df["model"].astype(str)
    df["variant"] = np.where(
      model_str.str.contains("Smooth", case=False, na=False),
      "smooth",
      np.where(
        model_str.str.contains("Hard", case=False, na=False), "hard", "baseline"
      ),
    )

  # Base model = model name without _Hard / _Smooth suffix.
  if "base_model" not in df.columns and "model" in df.columns:
    base = df["model"].astype(str)
    base = base.str.replace(r"_(Hard|Smooth)$", "", regex=True)
    base = base.str.replace(r"_(hard|smooth)$", "", regex=True)
    df["base_model"] = base

  # A nice plotting label for lambda
  if "lambda" not in df.columns and "smooth_lambda" in df.columns:
    df["lambda"] = df["smooth_lambda"]

  return df


def get_lambdas(df: pd.DataFrame) -> list[float]:
  if "lambda" not in df.columns:
    return []
  vals = pd.unique(df["lambda"].dropna())
  return sorted(float(v) for v in vals)


def default_models(df: pd.DataFrame) -> list[str]:
  if "base_model" not in df.columns:
    return []
  models = [
    m for m in pd.unique(df["base_model"].dropna()) if isinstance(m, str)
  ]
  models = sorted([m for m in models if m.startswith("PT_")])
  return models


def _plot_family_panel(
  ax,
  fam_df: pd.DataFrame,
  base_model: str,
  log_y: bool,
) -> None:
  """
  Plot one family panel:
    - TLL baseline
    - Parametric baseline
    - smooth PT curves for the chosen base model
  """
  fam_df = fam_df.copy()

  # Baselines
  baseline_styles = {
    "TLL": dict(color="black", linestyle="-", linewidth=1.8),
    "Parametric": dict(color="dimgray", linestyle="--", linewidth=1.8),
  }

  for base in ["TLL", "Parametric"]:
    sub = fam_df[fam_df["model"] == base].copy()
    if sub.empty:
      continue
    gp = sub.groupby("n", as_index=False)["ISE"].median().sort_values("n")
    ax.plot(
      gp["n"],
      gp["ISE"],
      label=base,
      **baseline_styles[base],
      markersize=4,
    )

  # PT smooth curves for one base model
  sub = fam_df[fam_df["base_model"] == base_model].copy()
  if not sub.empty:
    sub = sub[sub["variant"].astype(str).str.lower() == "smooth"].copy()
    if not sub.empty and "lambda" in sub.columns:
      lambdas = get_lambdas(sub)
      cmap = plt.get_cmap("tab10")
      for i, lam in enumerate(lambdas):
        gp = (
          sub[sub["lambda"] == lam]
          .groupby("n", as_index=False)["ISE"]
          .median()
          .sort_values("n")
        )
        if gp.empty:
          continue
        ax.plot(
          gp["n"],
          gp["ISE"],
          color=cmap(i % 10),
          linestyle="-",
          linewidth=1.6,
          label=rf"{base_model}, $\lambda$={lam:g}",
        )

  ax.set_xscale("log")
  if log_y:
    ax.set_yscale("log")
  ax.grid(True, which="major", alpha=0.35)
  ax.grid(True, which="minor", alpha=0.15)
  ax.set_ylabel("median ISE")


def plot_model_figure(
  df: pd.DataFrame,
  base_model: str,
  families: list[str],
  outpath: Path,
  log_y: bool,
) -> None:
  sub = df[
    (df["family"].isin(families)) & (df["ISE"].notna()) & (df["n"] >= 0)
  ].copy()

  if "target" in sub.columns:
    sub = sub[sub["target"].astype(str).eq("c")].copy()

  if sub.empty:
    print(f"[skip] no usable rows for {base_model}")
    return

  fig, axes = plt.subplots(
    nrows=len(families),
    ncols=1,
    figsize=(11, 2.9 * len(families)),
    sharex=True,
    constrained_layout=True,
  )
  if len(families) == 1:
    axes = [axes]

  for ax, fam in zip(axes, families):
    fam_df = sub[sub["family"] == fam].copy()
    if fam_df.empty:
      ax.set_axis_off()
      continue

    _plot_family_panel(ax, fam_df, base_model=base_model, log_y=log_y)
    ax.set_title(fam)

  axes[-1].set_xlabel("n")

  handles, labels = axes[0].get_legend_handles_labels()
  fig.legend(
    handles,
    labels,
    loc="center left",
    bbox_to_anchor=(1.01, 0.5),
    frameon=False,
    title="model / lambda",
  )
  fig.suptitle(f"{base_model}", y=1.01)
  fig.savefig(outpath, dpi=220, bbox_inches="tight")
  plt.close(fig)


def main() -> None:
  args = parse_args()
  args.output_dir.mkdir(parents=True, exist_ok=True)

  df = pd.read_csv(args.input)
  df = normalize(df)

  families = [f for f in args.families if f in set(df["family"].dropna())]
  if not families:
    raise ValueError("None of the requested families are present in the CSV.")

  df = df[df["n"] >= args.min_n].copy()

  if args.models is None:
    models = default_models(df)
  else:
    models = args.models

  if not models:
    raise ValueError("No PT base models found.")

  for model in models:
    outpath = args.output_dir / f"{model}.pdf"
    plot_model_figure(df, model, families, outpath, log_y=args.log_y)
    print(f"[ok] wrote {outpath.name}")

  print(f"[done] plots saved to {args.output_dir}")


if __name__ == "__main__":
  main()
