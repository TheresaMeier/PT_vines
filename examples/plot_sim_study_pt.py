#!/usr/bin/env python3
"""Plotting script for the full-domain TorchPTBicop sanity-check study.

This script reads the long-format CSV produced by the full simulation study and
creates PDF figures in a compact multi-panel style.

Outputs:
  - one figure per metric: ISE / IAE / KL
  - each figure has rows = families, x = sample size n, y = median error
  - colors distinguish models, linetypes distinguish Kendall's tau

Notes:
  - the True-copula rows are omitted from the log-scale plots because the
    corresponding errors are exactly zero.
  - the study is full-grid only, so there are no region or validity panels.

Run:
  uv run --extra interactive python plot_sim_study_torch_pt_full.py \
    --input results/sim_study_torch_pt_full.csv \
    --output-dir latex/figures
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
from plotnine import (
  aes,
  element_text,
  facet_grid,
  geom_line,
  geom_point,
  ggplot,
  labs,
  scale_color_manual,
  scale_x_log10,
  scale_y_log10,
  theme,
  theme_bw,
)

N_BREAKS: tuple[int, ...] = (500, 1000, 2000, 5000, 10000, 20000)

FAMILY_ORDER: tuple[str, ...] = (
  "Clayton",
  "Gumbel",
  "Student",
  # "Gaussian",
)

METRICS: tuple[str, ...] = ("ISE", "IAE", "KL")

# Model names in the CSV -> display labels used in plots.
MODEL_LABELS = {
  "Parametric": "parametric",
  "TLL": "TLL",
  "PT_TLL_TLL_Smooth": "PT-TLL/TLL",
  "PT_TLL_NegLog_Smooth": "PT-TLL/neg-logistic",
  "PT_Param_TLL_Smooth": "PT-param/TLL",
  "PT_Param_NegLog_Smooth": "PT-param/neg-logistic",
}

PLOTTED_MODEL_ORDER = (
  "parametric",
  "TLL",
  "PT-TLL/TLL",
  "PT-TLL/neg-logistic",
  "PT-param/TLL",
  "PT-param/neg-logistic",
)

MODEL_COLORS: dict[str, str] = {
  "parametric": "#4D4D4D",
  "TLL": "#0072B2",
  "PT-TLL/TLL": "#D55E00",
  "PT-TLL/neg-logistic": "#009E73",
  "PT-param/TLL": "#CC79A7",
  "PT-param/neg-logistic": "#C7AA64",
}

LINE_TYPES: dict[str, str] = {"0.4": "solid", "0.8": "dashed"}


def _as_family_categories(frame: pd.DataFrame) -> pd.DataFrame:
  frame = frame.copy()
  frame["family"] = pd.Categorical(
    frame["family"].astype(str).str.capitalize(),
    categories=FAMILY_ORDER,
    ordered=True,
  )
  return frame


def load_results(path: Path) -> pd.DataFrame:
  df = pd.read_csv(path)
  if df.empty:
    return df

  df = _as_family_categories(df)

  # Drop true-copula rows for this plotting script
  df = df[df["model"].astype(str) != "True"].copy()

  df["model_label"] = df["model"].astype(str).map(MODEL_LABELS)
  df = df.dropna(subset=["model_label"])

  # Keep as plain strings; do not make it categorical here
  df["model_label"] = df["model_label"].astype(str)

  df["tau_label"] = df["tau"].map(lambda t: f"{t:g}")
  df["n"] = pd.to_numeric(df["n"], errors="coerce")
  return df.dropna(subset=["n"]).copy()


def filter_models(frame: pd.DataFrame) -> pd.DataFrame:
  frame = frame.copy()
  frame = frame[frame["model_label"].isin(PLOTTED_MODEL_ORDER)]
  frame["model_label"] = pd.Categorical(
    frame["model_label"], categories=PLOTTED_MODEL_ORDER, ordered=True
  )
  return frame


def _median_series(
  frame: pd.DataFrame, group_cols: Iterable[str], value_col: str
) -> pd.DataFrame:
  return (
    frame.groupby(list(group_cols), dropna=False, observed=True)[value_col]
    .median()
    .reset_index()
  )


def _base_theme() -> theme:
  return theme_bw() + theme(
    figure_size=(11, 8),
    axis_text_x=element_text(rotation=45, size=7),
    legend_title=element_text(size=9),
    legend_text=element_text(size=8),
  )


def make_metric_plot(frame: pd.DataFrame, metric: str, tau: float) -> ggplot:
  data = frame[
    (frame["tau"] == tau) & frame[metric].notna() & (frame[metric] > 0)
  ].copy()

  med = _median_series(
    data,
    ["family", "n", "model_label"],
    metric,
  )

  med["model_label"] = pd.Categorical(
    med["model_label"],
    categories=PLOTTED_MODEL_ORDER,
    ordered=True,
  )
  return (
    ggplot(
      med,
      aes(
        x="n",
        y=metric,
        color="model_label",
        group="model_label",
      ),
    )
    + geom_line()
    + geom_point(size=1.2)
    + facet_grid("family ~ .")
    + scale_x_log10(breaks=N_BREAKS)
    + scale_y_log10()
    + scale_color_manual(
      values=MODEL_COLORS,
      limits=PLOTTED_MODEL_ORDER,  # optional, but also fixes the legend order
    )
    + labs(
      title=f"{metric}, τ = {tau}",
      x="Sample size",
      y=f"Median {metric}",
      color="Model",
    )
    + _base_theme()
  )


def save_plot(plot: ggplot, path: Path) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  plot.save(path, verbose=False)
  print(f"wrote {path}")


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--input",
    type=Path,
    default=Path("results/sim_study_torch_pt_full.csv"),
    help="Long-format CSV created by the simulation study.",
  )
  parser.add_argument(
    "--output-dir",
    type=Path,
    default=Path("latex/figures/pt"),
    help="Directory where PDF figures will be written.",
  )
  parser.add_argument(
    "--families",
    nargs="+",
    default=list(FAMILY_ORDER),
    help="Families to include.",
  )
  parser.add_argument(
    "--log-y",
    action="store_true",
    help="Use log scale on the y-axis (recommended).",
  )
  return parser.parse_args()


def main() -> None:
  args = build_parser()
  args.output_dir.mkdir(parents=True, exist_ok=True)

  df = load_results(args.input)
  if df.empty:
    raise SystemExit(f"No rows loaded from {args.input}")

  families = [f for f in args.families if f in set(df["family"].dropna())]
  if not families:
    raise ValueError("None of the requested families are present in the CSV.")

  df = df[df["family"].isin(families)].copy()
  df = df[df["n"] >= 0].copy()

  if args.log_y:
    # The plots are already drawn on a log y-scale. This flag is kept for
    # backwards compatibility with older run commands.
    pass

  for tau in sorted(df["tau"].unique()):
    for metric in METRICS:
      outpath = args.output_dir / f"sim_study_full_{metric.lower()}_{tau}.pdf"
      save_plot(make_metric_plot(df, metric, tau), outpath)

  print(f"[done] plots saved to {args.output_dir}")


if __name__ == "__main__":
  main()
