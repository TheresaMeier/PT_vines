"""Plot multivariate vine simulation results.

This script expects a long-format CSV with at least these columns:

  family, tau, n, model, ISE, IAE, KL

Optional columns that are ignored if present:

  dim (or d / dimension), seed, eval_size, target, region, p_hat, p_true, ...

It creates one PDF per (tau, metric) pair with a panel layout:
  rows    = families
  columns = dimensions
  x-axis   = sample size n
  y-axis   = median error (log scale)

Each line corresponds to one model.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRICS: tuple[str, ...] = ("ISE", "IAE", "KL")
DEFAULT_FAMILIES: tuple[str, ...] = ("Clayton", "Gumbel", "Student", "Gaussian")

# Raw model names -> display labels.
MODEL_LABELS: dict[str, str] = {
    "Parametric": "parametric",
    "TLL": "TLL",
    "PT_TLL_TLL": "PT-TLL/TLL",
    "PT_TLL_NegLog": "PT-TLL/NegLog",
    "PT_Param_TLL": "PT-param/TLL",
    "PT_Param_NegLog": "PT-param/NegLog",
    "PT_TLL_TLL_Smooth": "PT-TLL/TLL",
    "PT_TLL_NegLog_Smooth": "PT-TLL/NegLog",
    "PT_Param_TLL_Smooth": "PT-param/TLL",
    "PT_Param_NegLog_Smooth": "PT-param/NegLog",
}

MODEL_ORDER: tuple[str, ...] = (
    "parametric",
    "TLL",
    "PT-TLL/TLL",
    "PT-TLL/NegLog",
    "PT-param/TLL",
    "PT-param/NegLog",
)

MODEL_COLORS: dict[str, str] = {
    "parametric": "#4D4D4D",
    "TLL": "#0072B2",
    "PT-TLL/TLL": "#D55E00",
    "PT-TLL/NegLog": "#009E73",
    "PT-param/TLL": "#CC79A7",
    "PT-param/NegLog": "#E69F00",
}

# Nice log-scale breakpoints for the x-axis.
N_BREAKS: tuple[int, ...] = (500, 1000, 2000, 5000, 10000, 20000)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Long-format CSV produced by the vine simulation study.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("latex/figures/vine"),
        help="Directory where PDF figures will be written.",
    )
    p.add_argument(
        "--families",
        nargs="+",
        default=list(DEFAULT_FAMILIES),
        help="Families to include.",
    )
    p.add_argument(
        "--dims",
        nargs="+",
        type=int,
        default=None,
        help="Dimensions to include. If omitted, all dimensions in the CSV are used.",
    )
    p.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional list of display model labels to include.",
    )
    p.add_argument(
        "--min-n",
        type=int,
        default=0,
        help="Drop rows with n smaller than this value.",
    )
    p.add_argument(
        "--no-log-y",
        action="store_true",
        help="Use linear y-scale instead of log scale.",
    )
    return p.parse_args()


def _normalize_family(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.capitalize()


def _infer_dim_column(df: pd.DataFrame) -> str:
    for cand in ("dim", "d", "dimension"):
        if cand in df.columns:
            return cand
    raise ValueError("Could not find a dimension column. Expected one of: dim, d, dimension.")


def _pretty_model_name(raw: str) -> str:
    return MODEL_LABELS.get(raw, raw)


def _model_order_present(df: pd.DataFrame, selected_models: list[str] | None) -> list[str]:
    present = [m for m in pd.unique(df["model_label"].dropna()) if isinstance(m, str)]
    present_set = set(present)

    if selected_models is not None:
        present_set &= set(selected_models)

    ordered = [m for m in MODEL_ORDER if m in present_set]
    extra = sorted([m for m in present_set if m not in MODEL_ORDER])
    return ordered + extra


def load_results(path: Path) -> tuple[pd.DataFrame, str]:
    df = pd.read_csv(path)
    if df.empty:
        return df, "dim"

    dim_col = _infer_dim_column(df)

    if "target" in df.columns:
        df = df[df["target"].astype(str).str.lower().eq("c")].copy()

    if "region" in df.columns:
        df = df[df["region"].astype(str).str.lower().eq("full")].copy()

    if "model" not in df.columns:
        raise ValueError("CSV must contain a 'model' column.")

    if "tau" not in df.columns or "n" not in df.columns:
        raise ValueError("CSV must contain 'tau' and 'n' columns.")

    df["family"] = _normalize_family(df["family"])
    df["tau"] = pd.to_numeric(df["tau"], errors="coerce")
    df["n"] = pd.to_numeric(df["n"], errors="coerce")
    df[dim_col] = pd.to_numeric(df[dim_col], errors="coerce")
    for metric in METRICS:
        if metric in df.columns:
            df[metric] = pd.to_numeric(df[metric], errors="coerce")

    df = df.dropna(subset=["family", "tau", "n", dim_col])

    # Convert raw model names to display labels and drop anything we do not know.
    df["model_label"] = df["model"].astype(str).map(_pretty_model_name)
    df = df.dropna(subset=["model_label"]).copy()

    # Keep only numeric, positive metrics for plotting on log scale.
    for metric in METRICS:
        if metric not in df.columns:
            raise ValueError(f"CSV must contain a '{metric}' column.")
    return df, dim_col


def _median_series(
    frame: pd.DataFrame,
    group_cols: Iterable[str],
    value_col: str,
) -> pd.DataFrame:
    return (
        frame.groupby(list(group_cols), dropna=False, observed=True)[value_col]
        .median()
        .reset_index()
    )


def _panel_plot(
    df: pd.DataFrame,
    dim_col: str,
    tau: float,
    metric: str,
    families: list[str],
    dims: list[int],
    models: list[str] | None,
    outpath: Path,
    log_y: bool,
) -> None:
    sub = df[df["tau"] == tau].copy()
    sub = sub[sub[metric].notna() & (sub[metric] > 0)].copy()
    sub = sub[sub["family"].isin(families)].copy()
    sub = sub[sub[dim_col].isin(dims)].copy()

    if models is not None:
        sub = sub[sub["model_label"].isin(models)].copy()

    if sub.empty:
        raise ValueError(f"No usable rows for tau={tau}, metric={metric}")

    model_order = _model_order_present(sub, models)
    color_map = {m: MODEL_COLORS.get(m, plt.get_cmap("tab10")(i % 10)) for i, m in enumerate(model_order)}

    med = _median_series(sub, ["family", dim_col, "n", "model_label"], metric)
    med["model_label"] = pd.Categorical(med["model_label"], categories=model_order, ordered=True)
    med[dim_col] = pd.Categorical(med[dim_col], categories=dims, ordered=True)
    med["family"] = pd.Categorical(med["family"], categories=families, ordered=True)

    nrows, ncols = len(families), len(dims)
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(4.1 * ncols, 2.8 * nrows),
        sharex=True,
        sharey=False,
        constrained_layout=True,
    )

    if nrows == 1 and ncols == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = np.array([axes])
    elif ncols == 1:
        axes = np.array([[ax] for ax in axes])

    legend_handles = {}
    for i, fam in enumerate(families):
        for j, dim in enumerate(dims):
            ax = axes[i, j]
            cell = med[(med["family"] == fam) & (med[dim_col] == dim)].copy()
            if cell.empty:
                ax.set_axis_off()
                continue

            for model in model_order:
                gp = (
                    cell[cell["model_label"] == model]
                    .groupby("n", as_index=False)[metric]
                    .median()
                    .sort_values("n")
                )
                if gp.empty:
                    continue

                (line,) = ax.plot(
                    gp["n"],
                    gp[metric],
                    color=color_map[model],
                    linewidth=1.7,
                    marker="o",
                    markersize=3.5,
                    label=model,
                )
                if model not in legend_handles:
                    legend_handles[model] = line

            ax.set_xscale("log")
            if log_y:
                ax.set_yscale("log")
            ax.grid(True, which="major", alpha=0.3)
            ax.grid(True, which="minor", alpha=0.15)

            if i == nrows - 1:
                ax.set_xlabel("sample size n")
            if j == 0:
                ax.set_ylabel(f"{fam}\nmedian {metric}")
            if i == 0:
                ax.set_title(f"d = {dim}")

    fig.suptitle(f"{metric} at tau = {tau:g}", y=1.02)
    fig.legend(
        legend_handles.values(),
        legend_handles.keys(),
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
        title="Model",
    )
    fig.savefig(outpath, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df, dim_col = load_results(args.input)
    if df.empty:
        raise SystemExit(f"No rows loaded from {args.input}")

    families = [f for f in args.families if f in set(df["family"].dropna())]
    if not families:
        raise ValueError("None of the requested families are present in the CSV.")

    if args.dims is None:
        dims = sorted(int(d) for d in pd.unique(df[dim_col].dropna()))
    else:
        dims = args.dims

    models = args.models
    if models is not None:
        models = [m.strip() for m in models]

    df = df[df["n"] >= args.min_n].copy()

    taus = sorted(float(t) for t in pd.unique(df["tau"].dropna()))
    for tau in taus:
        for metric in METRICS:
            outpath = args.output_dir / f"vine_{metric.lower()}_tau_{tau:g}.pdf"
            _panel_plot(
                df=df,
                dim_col=dim_col,
                tau=tau,
                metric=metric,
                families=families,
                dims=dims,
                models=models,
                outpath=outpath,
                log_y=not args.no_log_y,
            )
            print(f"wrote {outpath}")

    print(f"[done] plots saved to {args.output_dir}")


if __name__ == "__main__":
    main()