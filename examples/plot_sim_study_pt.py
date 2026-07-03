#!/usr/bin/env python3
"""Plot results from the npptcop piecewise-copula simulation study.

What this script makes:
  1) Main metric line plots (ISE / IAE / KL) by family and sample size,
     for one selected tau and one selected smooth-power value.
  2) Transition-zone smooth-power selection figures (heatmap + summary table).
  3) Margin / validity boxplots aggregated over all n and tau.

The script is intentionally conservative:
  - it uses matplotlib only (no seaborn),
  - it tolerates older CSV layouts by normalizing a few model aliases,
  - and it skips missing model/region combinations silently.

Default strategy for epsilon:
  - choose the smooth-power value with the best median transition ISE
    among smooth PT models (for the selected tau/families slice),
  - then use that chosen power in the main line plots.

If you already know the epsilon choice, pass --smooth-power <value>.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_ALIASES = {
  "ParametricBody": "Parametric",
  "TLLBody": "TLL",
  "TailTLL": "TailTLL",
  "TailNegLog": "TailNegLog",
  "PT Param NegLog": "PT_Param_NegLog",
  "PT-TLL-Param": "PT_TLL_NegLog",
  "PT-Param-Param": "PT_Param_NegLog",
}

DEFAULT_LINE_MODELS = [
  "True",
  "Parametric",
  "TLL",
  "PT_TLL_TLL",
  "PT_TLL_TLL_Smooth",
  "PT_TLL_NegLog",
  "PT_TLL_NegLog_Smooth",
  "PT_Param_NegLog",
  "PT_Param_NegLog_Smooth",
]

METRICS = ["ISE", "IAE", "KL"]
REGIONS = ["full", "lower_tail", "transition"]


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Plot the npptcop simulation study results."
  )
  parser.add_argument(
    "--input",
    type=Path,
    default=Path("results/sim_study_pt.csv"),
    help="CSV produced by the simulation study.",
  )
  parser.add_argument(
    "--output-dir",
    type=Path,
    default=Path("figures/sim_study_pt"),
    help="Directory for figures and summary tables.",
  )
  parser.add_argument(
    "--tau",
    type=float,
    default=0.4,
    help="Tau value for the main line plots.",
  )
  parser.add_argument(
    "--families",
    nargs="+",
    default=["Clayton", "Gumbel", "Student", "Gaussian", "Tawn"],
    help="Families to include in the plots.",
  )
  parser.add_argument(
    "--smooth-power",
    type=float,
    default=None,
    help="Use this smooth-power for the main plots. If omitted, choose automatically.",
  )
  parser.add_argument(
    "--all-models",
    action="store_true",
    help="Show all models in the line plots instead of the shorter default set.",
  )
  parser.add_argument(
    "--include-transition-lineplots",
    action="store_true",
    help="Also create a line plot figure for the transition region.",
  )
  parser.add_argument(
    "--min-n",
    type=int,
    default=0,
    help="Optional lower bound on n for the line plots.",
  )
  return parser.parse_args()


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
  df = df.copy()

  if "target" not in df.columns and "metric" in df.columns:
    df = df.rename(columns={"metric": "target"})

  if "model" in df.columns:
    df["model"] = df["model"].replace(MODEL_ALIASES)

  if "family" in df.columns:
    df["family"] = df["family"].astype(str).str.strip()
    # Normalize a few common spellings.
    df["family"] = df["family"].replace(
      {
        "clayton": "Clayton",
        "gumbel": "Gumbel",
        "student": "Student",
        "gaussian": "Gaussian",
        "tawn": "Tawn",
      }
    )

  for col in [
    "tau",
    "n",
    "q",
    "smooth_power",
    "smooth_eps",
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
  ]:
    if col in df.columns:
      df[col] = pd.to_numeric(df[col], errors="coerce")

  if "region" in df.columns:
    df["region"] = df["region"].astype(str)

  if "target" in df.columns:
    df["target"] = df["target"].astype(str)

  return df


def median_summary(df: pd.DataFrame, metric: str) -> pd.DataFrame:
  cols = [
    c for c in ["model", "family", "tau", "smooth_power"] if c in df.columns
  ]
  out = (
    df.groupby(cols, dropna=False)[metric]
    .median()
    .reset_index()
    .sort_values(cols)
  )
  return out


def choose_smooth_power(
  df: pd.DataFrame,
  families: Iterable[str],
  tau: float,
  metric: str = "ISE",
) -> tuple[float, pd.DataFrame]:
  smooth = df[
    (df["region"] == "transition")
    & (df["target"] == "c")
    & (df["tau"] == tau)
    & (df["family"].isin(list(families)))
    & (df["model"].astype(str).str.contains("_Smooth", na=False))
  ].copy()

  if smooth.empty:
    raise ValueError(
      "No smooth-model transition rows found for the selected tau/families."
    )

  summary = (
    smooth.groupby(["smooth_power", "model"], dropna=False)[metric]
    .median()
    .reset_index()
  )

  # Pick the smooth-power with the lowest median across all smooth models.
  power_summary = (
    summary.groupby("smooth_power", dropna=False)[metric].median().sort_values()
  )
  best_power = float(power_summary.index[0])
  return best_power, summary


def select_models(df: pd.DataFrame, all_models: bool) -> list[str]:
  models = list(pd.unique(df["model"]))
  models = [m for m in models if isinstance(m, str)]
  if all_models:
    return sorted(models)

  ordered = [m for m in DEFAULT_LINE_MODELS if m in set(models)]
  # Fall back to any remaining models at the end, but keep the default shortlist first.
  remaining = [m for m in sorted(models) if m not in set(ordered)]
  return ordered + remaining


def dedupe_plot_rows(
  df: pd.DataFrame,
  region: str,
  tau: float,
  smooth_power: float,
  families: Iterable[str],
  min_n: int,
) -> pd.DataFrame:
  """Select one row per model/family/tau/n for a fixed region.

  Hard models may not carry smooth_power in all CSV versions, so:
    - smooth models are matched by smooth_power,
    - non-smooth models are accepted regardless of smooth_power,
    - duplicate rows are resolved by keeping the first occurrence.
  """
  fams = list(families)
  base = df[
    (df["region"] == region)
    & (df["target"] == "c")
    & (df["tau"] == tau)
    & (df["family"].isin(fams))
    & (df["n"] >= min_n)
  ].copy()

  if base.empty:
    return base

  is_smooth = base["model"].astype(str).str.contains("_Smooth", na=False)
  if region == "transition":
    base = base[
      (~is_smooth)
      | np.isclose(base["smooth_power"], smooth_power, equal_nan=False)
    ].copy()
  else:
    base = base[
      (~is_smooth)
      | np.isclose(base["smooth_power"], smooth_power, equal_nan=False)
    ].copy()

  # For rows where the CSV repeated the same model multiple times, keep the first.
  sort_cols = [
    c
    for c in ["seed", "family", "tau", "n", "model", "region", "smooth_power"]
    if c in base.columns
  ]
  if sort_cols:
    base = base.sort_values(sort_cols)

  dedup_cols = [
    c
    for c in [
      "seed",
      "family",
      "tau",
      "n",
      "model",
      "region",
      "target",
      "smooth_power",
    ]
    if c in base.columns
  ]
  base = base.drop_duplicates(subset=dedup_cols, keep="first")
  return base


def lineplot_region(
  df: pd.DataFrame,
  region: str,
  tau: float,
  smooth_power: float,
  families: list[str],
  models: list[str],
  outpath: Path,
) -> None:
  reg = dedupe_plot_rows(df, region, tau, smooth_power, families, min_n=0)
  reg = reg[reg["model"].isin(models)].copy()

  if reg.empty:
    print(f"[skip] no data for {region} / tau={tau} / power={smooth_power}")
    return

  fig, axes = plt.subplots(
    nrows=len(families),
    ncols=len(METRICS),
    figsize=(18, 3.2 * len(families)),
    sharex=True,
    sharey="col",
    constrained_layout=True,
  )

  if len(families) == 1:
    axes = np.array([axes])

  cmap = plt.get_cmap("tab20")
  colors = {m: cmap(i % 20) for i, m in enumerate(models)}

  for i, fam in enumerate(families):
    fam_df = reg[reg["family"] == fam]
    for j, metric in enumerate(METRICS):
      ax = axes[i, j]
      for model in models:
        sub = fam_df[fam_df["model"] == model].copy()
        if sub.empty or metric not in sub.columns:
          continue

        # Aggregate if there are multiple seeds for the same n.
        grouped = (
          sub.groupby("n", as_index=False)[metric].median().sort_values("n")
        )
        if grouped.empty:
          continue

        ls = "--" if "Smooth" in model else "-"
        ax.plot(
          grouped["n"],
          grouped[metric],
          marker="o",
          linestyle=ls,
          linewidth=1.4,
          markersize=4,
          label=model,
          color=colors.get(model),
        )

      ax.set_xscale("log")
      ax.set_yscale("log")
      ax.grid(True, which="major", alpha=0.35)
      ax.grid(True, which="minor", alpha=0.12)
      if i == 0:
        ax.set_title(metric)
      if j == 0:
        ax.set_ylabel(fam)
      if i == len(families) - 1:
        ax.set_xlabel("n")

  handles, labels = axes[0, -1].get_legend_handles_labels()
  fig.legend(
    handles,
    labels,
    loc="center left",
    bbox_to_anchor=(1.01, 0.5),
    frameon=False,
    title="model",
  )
  fig.suptitle(f"{region}: tau={tau}, smooth_power={smooth_power}", y=1.02)
  fig.savefig(outpath, dpi=220, bbox_inches="tight")
  plt.close(fig)


def transition_power_heatmap(
  df: pd.DataFrame,
  tau: float,
  families: list[str],
  outpath: Path,
  metric: str = "ISE",
) -> pd.DataFrame:
  smooth = df[
    (df["region"] == "transition")
    & (df["target"] == "c")
    & (df["tau"] == tau)
    & (df["family"].isin(families))
    & (df["model"].astype(str).str.contains("_Smooth", na=False))
  ].copy()

  if smooth.empty:
    raise ValueError("No smooth transition rows found for the selected slice.")

  summary = (
    smooth.groupby(["model", "smooth_power"], dropna=False)[metric]
    .median()
    .reset_index()
  )

  pivot = summary.pivot(index="model", columns="smooth_power", values=metric)
  pivot = pivot.sort_index()

  fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(pivot))))
  vals = np.log10(pivot.to_numpy(dtype=float))
  im = ax.imshow(vals, aspect="auto", interpolation="nearest")

  ax.set_xticks(range(len(pivot.columns)))
  ax.set_xticklabels([f"{x:g}" for x in pivot.columns])
  ax.set_yticks(range(len(pivot.index)))
  ax.set_yticklabels(pivot.index)
  ax.set_xlabel("smooth power")
  ax.set_ylabel("model")
  ax.set_title(f"Transition {metric} (log10 median), tau={tau}")

  cbar = fig.colorbar(im, ax=ax)
  cbar.set_label(f"log10 median {metric}")

  fig.tight_layout()
  fig.savefig(outpath, dpi=220, bbox_inches="tight")
  plt.close(fig)
  return summary


def margin_boxplots(
  df: pd.DataFrame,
  outpath: Path,
  families: Iterable[str],
  all_models: bool,
) -> pd.DataFrame:
  base = df[
    (df["region"] == "full")
    & (df["target"] == "c")
    & (df["family"].isin(list(families)))
  ].copy()

  if base.empty:
    raise ValueError("No full-region rows found for margin plots.")

  # The margin of a copula should be 1. Use mean marginal integral error.
  base["mass_err"] = pd.to_numeric(base["mass_err"], errors="coerce")
  base["marg_u_err"] = pd.to_numeric(base["marg_u_mean"], errors="coerce") - 1.0
  base["marg_v_err"] = pd.to_numeric(base["marg_v_mean"], errors="coerce") - 1.0

  models = select_models(base, all_models=all_models)
  base = base[base["model"].isin(models)].copy()

  fig, axes = plt.subplots(1, 3, figsize=(19, 6), constrained_layout=True)
  specs = [
    ("mass_err", "full-grid mass error"),
    ("marg_u_err", "u-marginal mean error"),
    ("marg_v_err", "v-marginal mean error"),
  ]

  for ax, (col, title) in zip(axes, specs):
    data = [
      base.loc[base["model"] == model, col].dropna().to_numpy()
      for model in models
    ]
    data = [d for d in data if len(d) > 0]
    labels = [
      model
      for model in models
      if len(base.loc[base["model"] == model, col].dropna()) > 0
    ]

    if not data:
      continue

    bp = ax.boxplot(
      data,
      labels=labels,
      showfliers=False,
      patch_artist=True,
    )
    for patch in bp["boxes"]:
      patch.set_alpha(0.6)

    ax.axhline(0.0, linestyle="--", linewidth=1.0, color="black")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, axis="y", alpha=0.3)

  fig.suptitle("Validity checks on the full square", y=1.02)
  fig.savefig(outpath, dpi=220, bbox_inches="tight")
  plt.close(fig)

  # Return a compact summary table for the report.
  summary = (
    base.groupby("model", dropna=False)[
      ["mass_err", "marg_u_err", "marg_v_err"]
    ]
    .median()
    .reset_index()
    .sort_values("model")
  )
  return summary


def power_selection_table(
  df: pd.DataFrame,
  tau: float,
  families: Iterable[str],
  metric: str,
) -> pd.DataFrame:
  smooth = df[
    (df["region"] == "transition")
    & (df["target"] == "c")
    & (df["tau"] == tau)
    & (df["family"].isin(list(families)))
    & (df["model"].astype(str).str.contains("_Smooth", na=False))
  ].copy()

  summary = (
    smooth.groupby(["model", "smooth_power"], dropna=False)[metric]
    .median()
    .reset_index()
    .sort_values(["model", "smooth_power"])
  )
  return summary


def main() -> None:
  args = parse_args()
  args.output_dir.mkdir(parents=True, exist_ok=True)

  df = pd.read_csv(args.input)
  df = normalize_columns(df)

  if "region" not in df.columns or "model" not in df.columns:
    raise ValueError("CSV does not contain the expected plotting columns.")

  # Main slice for the line plots.
  selected_families = [
    f for f in args.families if f in set(df["family"].dropna())
  ]
  if not selected_families:
    raise ValueError("No requested families are present in the CSV.")

  if args.smooth_power is None:
    best_power, summary = choose_smooth_power(
      df, families=selected_families, tau=args.tau, metric="ISE"
    )
    smooth_power = best_power
    summary_path = (
      args.output_dir / f"smooth_power_selection_tau{args.tau:g}.csv"
    )
    summary.to_csv(summary_path, index=False)
    print(
      f"[info] selected smooth_power={smooth_power:g} (saved {summary_path.name})"
    )
  else:
    smooth_power = float(args.smooth_power)

  models = select_models(df, all_models=args.all_models)

  # Line plots by region.
  for region in ["full", "lower_tail"]:
    out = (
      args.output_dir
      / f"{region}_lines_tau{args.tau:g}_power{smooth_power:g}.png"
    )
    lineplot_region(
      df=df,
      region=region,
      tau=args.tau,
      smooth_power=smooth_power,
      families=selected_families,
      models=models,
      outpath=out,
    )
    print(f"[ok] wrote {out.name}")

  if args.include_transition_lineplots:
    out = (
      args.output_dir
      / f"transition_lines_tau{args.tau:g}_power{smooth_power:g}.png"
    )
    lineplot_region(
      df=df,
      region="transition",
      tau=args.tau,
      smooth_power=smooth_power,
      families=selected_families,
      models=models,
      outpath=out,
    )
    print(f"[ok] wrote {out.name}")

  # Transition smooth-power selection heatmap.
  heatmap_out = (
    args.output_dir / f"transition_power_heatmap_tau{args.tau:g}.png"
  )
  heatmap_summary = transition_power_heatmap(
    df=df,
    tau=args.tau,
    families=selected_families,
    outpath=heatmap_out,
    metric="ISE",
  )
  heatmap_summary.to_csv(
    args.output_dir / f"transition_power_heatmap_summary_tau{args.tau:g}.csv",
    index=False,
  )
  print(f"[ok] wrote {heatmap_out.name}")

  # Margin / validity plots over all n and tau.
  margins_out = args.output_dir / "validity_boxplots_full.png"
  margins_summary = margin_boxplots(
    df=df,
    outpath=margins_out,
    families=selected_families,
    all_models=args.all_models,
  )
  margins_summary.to_csv(
    args.output_dir / "validity_boxplot_summary.csv", index=False
  )
  print(f"[ok] wrote {margins_out.name}")

  # Also save a compact power-summary table for later reporting.
  if args.smooth_power is None:
    power_table = power_selection_table(
      df=df,
      tau=args.tau,
      families=selected_families,
      metric="ISE",
    )
    power_table.to_csv(
      args.output_dir / f"smooth_power_table_tau{args.tau:g}.csv", index=False
    )

  print(f"[done] figures and summaries saved to {args.output_dir}")


if __name__ == "__main__":
  main()
