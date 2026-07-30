"""
Create corner-detection simulation plots with plotnine.

Expected input columns:
  family, tau, n, min_run (or plateau_length), active_corners, q, eta_hat

Outputs:
  - one PDF per requested plot (active-corners, q, eta)
  - rows = Plateau length ...
  - columns = family
  - colors = distinct colors for the two tau values
  - bootstrap 95% confidence intervals shown as ribbons
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from plotnine import (
  aes,
  element_blank,
  element_line,
  element_text,
  facet_grid,
  geom_hline,
  geom_line,
  geom_point,
  geom_ribbon,
  ggplot,
  labs,
  scale_color_manual,
  scale_fill_manual,
  scale_x_log10,
  theme,
  theme_bw,
)

# Distinct colors for the two tau values.
# Change these if you want different shades.
TAU_COLORS = [
  "#4C72B0",  # blue
  "#DD8452",  # orange
]


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Create plots for the corner-detection simulation study."
  )
  parser.add_argument(
    "--input-csv",
    type=Path,
    default=Path("results") / "sim_study_corner_selection.csv",
    help="CSV created by the simulation script.",
  )
  parser.add_argument(
    "--output-dir",
    type=Path,
    default=Path("latex/figures/corner_detection/"),
    help="Directory where the figures will be saved.",
  )
  parser.add_argument(
    "--plot",
    choices=["active-corners", "q", "eta", "all"],
    default="all",
    help="Which plot(s) to generate.",
  )
  parser.add_argument(
    "--title-suffix",
    type=str,
    default="nu = 3",
    help="Extra text appended to the main active-corners title.",
  )
  parser.add_argument(
    "--n-boot",
    type=int,
    default=1000,
    help="Number of bootstrap resamples for confidence intervals.",
  )
  parser.add_argument(
    "--seed",
    type=int,
    default=12345,
    help="Random seed for bootstrap confidence intervals.",
  )
  return parser.parse_args()


def set_common_style() -> None:
  from plotnine import theme_set

  theme_set(
    theme_bw(base_size=11)
    + theme(
      panel_grid_major=element_line(color="#D9D9D9", size=0.4),
      panel_grid_minor=element_blank(),
      strip_background=element_blank(),
      strip_text=element_text(weight="bold"),
      legend_title=element_text(weight="bold"),
      figure_size=(12, 9),
    )
  )


def _bootstrap_ci(
  values: np.ndarray,
  rng: np.random.Generator,
  n_boot: int = 1000,
  alpha: float = 0.05,
) -> tuple[float, float, float]:
  values = np.asarray(values, dtype=float)
  values = values[~np.isnan(values)]

  if values.size == 0:
    return np.nan, np.nan, np.nan

  mean = float(np.mean(values))

  if values.size == 1:
    return mean, mean, mean

  boot_means = np.empty(n_boot, dtype=float)
  for b in range(n_boot):
    sample = rng.choice(values, size=values.size, replace=True)
    boot_means[b] = np.mean(sample)

  lower = float(np.quantile(boot_means, alpha / 2))
  upper = float(np.quantile(boot_means, 1 - alpha / 2))
  return mean, lower, upper


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
  """
  Standardize plateau labels and tau labels for plotting.
  """
  work = df.copy()

  if "min_run" not in work.columns:
    if "plateau_length" in work.columns:
      work["min_run"] = work["plateau_length"]
    else:
      raise ValueError(
        "Need either 'min_run' or 'plateau_length' in the input CSV."
      )

  plateau_levels = sorted(work["min_run"].dropna().unique().tolist())
  plateau_labels = [f"Plateau length {int(x)}" for x in plateau_levels]
  plateau_map = dict(zip(plateau_levels, plateau_labels))

  work["plateau_label"] = work["min_run"].map(plateau_map)
  work["plateau_label"] = pd.Categorical(
    work["plateau_label"],
    categories=plateau_labels,
    ordered=True,
  )

  family_levels = sorted(work["family"].dropna().unique().tolist())
  work["family"] = pd.Categorical(
    work["family"], categories=family_levels, ordered=True
  )

  # Convert tau to string labels to avoid type-mismatch issues in manual scales.
  tau_levels = sorted(work["tau"].dropna().unique().tolist())
  tau_labels = [str(x) for x in tau_levels]
  work["tau_label"] = work["tau"].map(lambda x: str(x) if pd.notna(x) else x)
  work["tau_label"] = pd.Categorical(
    work["tau_label"], categories=tau_labels, ordered=True
  )

  return work


def summarize_with_ci(
  df: pd.DataFrame,
  y_col: str,
  n_boot: int = 1000,
  seed: int = 12345,
) -> pd.DataFrame:
  """
  Aggregate replicate-level data to mean + bootstrap CI for each
  (family, plateau_label, tau_label, n) combination.
  """
  required = {"family", "tau_label", "n", "plateau_label", y_col}
  missing = required - set(df.columns)
  if missing:
    raise ValueError(f"Missing required columns: {sorted(missing)}")

  rng = np.random.default_rng(seed)
  rows = []

  group_cols = ["family", "plateau_label", "tau_label", "n"]
  for keys, sub in df.groupby(group_cols, dropna=False):
    mean, lo, hi = _bootstrap_ci(sub[y_col].to_numpy(), rng=rng, n_boot=n_boot)
    rows.append(
      {
        "family": keys[0],
        "plateau_label": keys[1],
        "tau_label": keys[2],
        "n": keys[3],
        "y": mean,
        "ymin": lo,
        "ymax": hi,
      }
    )

  out = pd.DataFrame(rows)

  out["family"] = pd.Categorical(
    out["family"],
    categories=df["family"].cat.categories,
    ordered=True,
  )
  out["plateau_label"] = pd.Categorical(
    out["plateau_label"],
    categories=df["plateau_label"].cat.categories,
    ordered=True,
  )
  out["tau_label"] = pd.Categorical(
    out["tau_label"],
    categories=df["tau_label"].cat.categories,
    ordered=True,
  )

  return out


def tau_scale_map(tau_categories: list[str]) -> dict[str, str]:
  if len(tau_categories) > len(TAU_COLORS):
    raise ValueError(
      f"Found {len(tau_categories)} tau values, but only {len(TAU_COLORS)} colors are defined."
    )
  return {tau: TAU_COLORS[i] for i, tau in enumerate(tau_categories)}


def _base_plot(
  summary_df: pd.DataFrame,
  title: str,
  y_label: str,
  output_path: Path,
  n_list: list,
  add_hlines: list[float] | None = None,
) -> Path:
  tau_categories = list(summary_df["tau_label"].cat.categories)
  color_map = tau_scale_map(tau_categories)

  p = (
    ggplot(
      summary_df,
      aes(
        x="n",
        y="y",
        color="tau_label",
        fill="tau_label",
        group="tau_label",
      ),
    )
    + geom_ribbon(
      aes(ymin="ymin", ymax="ymax"),
      alpha=0.20,
      color=None,
      show_legend=False,
    )
    + geom_line(size=0.9)
    + geom_point(size=1.6)
    + facet_grid("plateau_label ~ family")
    + scale_color_manual(values=color_map, name="Tau")
    + scale_fill_manual(values=color_map, name="Tau")
    + scale_x_log10(breaks=n_list, labels=[str(x) for x in n_list])
    + labs(
      # title=title,
      x="Sample size (n)",
      y=y_label,
    )
    + theme_bw()
  )

  if add_hlines:
    for y in add_hlines:
      p = p + geom_hline(
        yintercept=y, linetype="dashed", color="gray", size=0.7
      )

  output_path.parent.mkdir(parents=True, exist_ok=True)
  p.save(str(output_path), width=13, height=9, dpi=300, verbose=False)
  return output_path


def plot_active_corners(
  df: pd.DataFrame,
  output_dir: Path,
  title_suffix: str,
  n_boot: int,
  seed: int,
) -> Path:
  n_list = sorted(df["n"].dropna().unique().tolist())
  summary = summarize_with_ci(df, "active_corners", n_boot=n_boot, seed=seed)

  return _base_plot(
    summary_df=summary,
    title=f"Corner detection based on Lambda and Eta using {title_suffix}",
    y_label="Number of active corners",
    output_path=output_dir / "corner_detection_active_corners.pdf",
    n_list=n_list,
    add_hlines=[1, 2],
  )


def plot_q(df: pd.DataFrame, output_dir: Path, n_boot: int, seed: int) -> Path:
  n_list = sorted(df["n"].dropna().unique().tolist())
  summary = summarize_with_ci(df, "q", n_boot=n_boot, seed=seed)

  return _base_plot(
    summary_df=summary,
    title="Selected q",
    y_label="Selected q",
    output_path=output_dir / "corner_detection_q.pdf",
    n_list=n_list,
  )


def plot_eta(
  df: pd.DataFrame, output_dir: Path, n_boot: int, seed: int
) -> Path:
  n_list = sorted(df["n"].dropna().unique().tolist())
  summary = summarize_with_ci(df, "eta_hat", n_boot=n_boot, seed=seed)

  return _base_plot(
    summary_df=summary,
    title="Estimated eta_hat",
    y_label="Estimated eta_hat",
    output_path=output_dir / "corner_detection_eta_hat.pdf",
    n_list=n_list,
  )


def main() -> None:
  args = parse_args()
  args.output_dir.mkdir(parents=True, exist_ok=True)
  set_common_style()

  df = pd.read_csv(args.input_csv)
  df = preprocess(df)

  saved = []
  if args.plot in ("active-corners", "all"):
    saved.append(
      plot_active_corners(
        df,
        args.output_dir,
        args.title_suffix,
        args.n_boot,
        args.seed,
      )
    )
  if args.plot in ("q", "all"):
    saved.append(plot_q(df, args.output_dir, args.n_boot, args.seed))
  if args.plot in ("eta", "all"):
    saved.append(plot_eta(df, args.output_dir, args.n_boot, args.seed))

  for path in saved:
    print(f"Saved {path}")


if __name__ == "__main__":
  main()
