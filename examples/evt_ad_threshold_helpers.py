"""Toy tools for joint threshold selection and asymptotic-dependence testing.

The implementation is intentionally small and pedagogical.  It fits the models

    AI: chi(p) = a p**beta,
    AD: chi(p) = lambda + a p**beta,

using a multinomial likelihood for nested lower-tail counts.  Threshold selection
and testing are performed on independent sample halves.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import chi2, norm, rankdata

try:
    import pyvinecopulib as pv
except ImportError:  # exact fallback samplers keep the notebook runnable
    pv = None

Family = Literal["gaussian", "clayton"]
TailModel = Literal["AI", "AD"]
BETA_MAX = 3.0


def simulate_bicop(
    family: Family,
    n: int,
    parameter: float,
    seed: int,
) -> tuple[np.ndarray, str]:
    """Simulate a Gaussian or Clayton copula.

    Uses ``pyvinecopulib.Bicop.simulate`` when available.  Otherwise, it uses
    exact Gaussian-copula and Marshall--Olkin Clayton samplers.
    """
    if pv is not None:
        bicop_family = (
            pv.BicopFamily.gaussian
            if family == "gaussian"
            else pv.BicopFamily.clayton
        )
        copula = pv.Bicop(
            family=bicop_family,
            parameters=np.array([[parameter]], dtype=float),
        )
        return copula.simulate(n=n, seeds=[seed]), "pyvinecopulib"

    rng = np.random.default_rng(seed)

    if family == "gaussian":
        rho = parameter
        z = rng.multivariate_normal(
            mean=np.zeros(2),
            cov=np.array([[1.0, rho], [rho, 1.0]]),
            size=n,
        )
        return norm.cdf(z), "exact fallback"

    theta = parameter
    frailty = rng.gamma(shape=1.0 / theta, scale=1.0, size=n)
    exponentials = rng.exponential(size=(n, 2))
    u = (1.0 + exponentials / frailty[:, None]) ** (-1.0 / theta)
    return u, "exact fallback"


def pseudo_observations(u: np.ndarray) -> np.ndarray:
    """Convert each margin to ranks in (0, 1)."""
    n = u.shape[0]
    return np.column_stack(
        [rankdata(u[:, j], method="average") / (n + 1.0) for j in range(2)]
    )


def empirical_chi(w: np.ndarray, p_grid: np.ndarray) -> np.ndarray:
    """Compute chi-hat(p) = P-hat(U <= p, V <= p) / p for W=max(U,V)."""
    return np.array([(w <= p).mean() / p for p in p_grid])


def tail_curve(parameters: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Evaluate chi(p) = lambda + a p**beta."""
    lam, a, beta = parameters
    return lam + a * np.asarray(p) ** beta


def _parameters_from_x(
    x: np.ndarray,
    p_max: float,
    model: TailModel,
    beta_min: float,
) -> np.ndarray:
    beta = beta_min + (BETA_MAX - beta_min) * expit(x[-1])

    if model == "AI":
        tail_fraction_at_pmax = expit(x[0])
        lam = 0.0
        a = tail_fraction_at_pmax / p_max**beta
    else:
        lam = 0.98 * expit(x[0])
        remaining_fraction = expit(x[1])
        a = remaining_fraction * (1.0 - lam) / p_max**beta

    return np.array([lam, a, beta])


def _multinomial_counts(w: np.ndarray, p_grid: np.ndarray) -> np.ndarray:
    return np.histogram(w, bins=np.r_[0.0, p_grid, np.inf])[0]


def _fit_tail_model(
    counts: np.ndarray,
    p_grid: np.ndarray,
    model: TailModel,
    beta_min: float,
    starts: list[np.ndarray] | None = None,
) -> dict:
    p_max = float(p_grid[-1])

    def objective(x: np.ndarray) -> float:
        lam, a, beta = _parameters_from_x(x, p_max, model, beta_min)
        cdf = lam * p_grid + a * p_grid ** (1.0 + beta)
        probabilities = np.diff(np.r_[0.0, cdf, 1.0])

        if np.any(probabilities <= 0.0) or not np.all(np.isfinite(probabilities)):
            return 1e100
        return -float(counts @ np.log(probabilities))

    if starts is None:
        if model == "AI":
            starts = [
                np.array(
                    [
                        logit(fraction),
                        logit(
                            np.clip(
                                (beta - beta_min) / (BETA_MAX - beta_min),
                                1e-5,
                                1.0 - 1e-5,
                            )
                        ),
                    ]
                )
                for fraction, beta in [(0.5, 0.25), (0.8, 0.5), (0.9, 1.5)]
            ]
        else:
            starts = []
            for lam, fraction, beta in [
                (0.01, 0.8, 0.25),
                (0.20, 0.6, 0.50),
                (0.50, 0.2, 1.00),
                (0.70, 0.1, 2.00),
                (0.85, 0.05, 0.20),
            ]:
                starts.append(
                    np.array(
                        [
                            logit(np.clip(lam / 0.98, 1e-5, 1.0 - 1e-5)),
                            logit(fraction),
                            logit(
                                np.clip(
                                    (beta - beta_min) / (BETA_MAX - beta_min),
                                    1e-5,
                                    1.0 - 1e-5,
                                )
                            ),
                        ]
                    )
                )

    best = None
    for x0 in starts:
        fit = minimize(
            objective,
            x0,
            method="L-BFGS-B",
            bounds=[(-14.0, 14.0)] * len(x0),
            options={"maxiter": 250, "ftol": 1e-10},
        )
        if best is None or fit.fun < best.fun:
            best = fit

    if best is None:
        raise RuntimeError("Tail-model optimization did not start.")

    parameters = _parameters_from_x(best.x, p_max, model, beta_min)
    lam, a, beta = parameters
    cdf = lam * p_grid + a * p_grid ** (1.0 + beta)
    probabilities = np.diff(np.r_[0.0, cdf, 1.0])

    return {
        "parameters": parameters,
        "loglik": -float(best.fun),
        "probabilities": probabilities,
        "x": best.x,
    }


def threshold_diagnostics(
    w: np.ndarray,
    p_grid: np.ndarray,
    candidate_sizes: list[int],
    beta_min: float,
) -> list[dict]:
    """Fit the AD curve for each candidate p_max and compute a simple GOF diagnostic."""
    full_counts = _multinomial_counts(w, p_grid)
    n = int(full_counts.sum())
    cumulative_tail_counts = np.cumsum(full_counts[:-1])
    output = []

    for m in candidate_sizes:
        grid = p_grid[:m]
        counts = np.r_[full_counts[:m], n - cumulative_tail_counts[m - 1]]
        fit = _fit_tail_model(counts, grid, model="AD", beta_min=beta_min)

        expected = n * fit["probabilities"]
        statistic = float(np.sum((counts - expected) ** 2 / expected))
        degrees_of_freedom = len(counts) - 1 - 3
        gof_pvalue = float(chi2.sf(statistic, degrees_of_freedom))

        output.append(
            {
                "m": m,
                "p_max": float(grid[-1]),
                "joint_exceedances": int(counts[:-1].sum()),
                "lambda_hat": float(fit["parameters"][0]),
                "beta_hat": float(fit["parameters"][2]),
                "gof_pvalue": gof_pvalue,
            }
        )

    return output


def select_threshold(
    diagnostics: list[dict],
    gof_alpha: float = 0.10,
    stability_window: int = 3,
    stability_tolerance: float = 0.08,
) -> dict:
    """Select the largest adequate and locally stable candidate threshold."""
    eligible = []

    for j, result in enumerate(diagnostics):
        if result["gof_pvalue"] < gof_alpha:
            continue

        if j >= stability_window - 1:
            recent_lambdas = [
                diagnostics[t]["lambda_hat"]
                for t in range(j - stability_window + 1, j + 1)
            ]
            if max(recent_lambdas) - min(recent_lambdas) <= stability_tolerance:
                eligible.append(result)

    if eligible:
        return eligible[-1]

    adequate = [x for x in diagnostics if x["gof_pvalue"] >= gof_alpha]
    if adequate:
        return adequate[-1]

    return max(diagnostics, key=lambda x: x["gof_pvalue"])


def bootstrap_test(
    w: np.ndarray,
    p_grid: np.ndarray,
    beta_min: float,
    bootstrap_replications: int,
    seed: int,
) -> dict:
    """Parametric-bootstrap LR test of AI versus AD at a fixed selected threshold."""
    counts = _multinomial_counts(w, p_grid)

    ai_fit = _fit_tail_model(counts, p_grid, model="AI", beta_min=beta_min)
    ad_fit = _fit_tail_model(counts, p_grid, model="AD", beta_min=beta_min)
    observed_lr = max(0.0, 2.0 * (ad_fit["loglik"] - ai_fit["loglik"]))

    rng = np.random.default_rng(seed)
    bootstrap_lr = np.empty(bootstrap_replications)

    for b in range(bootstrap_replications):
        bootstrap_counts = rng.multinomial(
            n=int(counts.sum()),
            pvals=ai_fit["probabilities"],
        )

        ai_boot = _fit_tail_model(
            bootstrap_counts,
            p_grid,
            model="AI",
            beta_min=beta_min,
            starts=[ai_fit["x"]],
        )

        near_null_ad_start = np.array(
            [logit(0.005 / 0.98), ai_boot["x"][0], ai_boot["x"][1]]
        )
        ad_boot = _fit_tail_model(
            bootstrap_counts,
            p_grid,
            model="AD",
            beta_min=beta_min,
            starts=[near_null_ad_start, ad_fit["x"]],
        )

        bootstrap_lr[b] = max(
            0.0,
            2.0 * (ad_boot["loglik"] - ai_boot["loglik"]),
        )

    p_value = (
        1.0 + np.sum(bootstrap_lr >= observed_lr - 1e-10)
    ) / (bootstrap_replications + 1.0)

    return {
        "counts": counts,
        "ai_fit": ai_fit,
        "ad_fit": ad_fit,
        "lr": observed_lr,
        "p_value": float(p_value),
        "bootstrap_lr": bootstrap_lr,
    }


def run_experiment(
    name: str,
    family: Family,
    parameter: float,
    true_lambda: float,
    n: int,
    p_grid: np.ndarray,
    candidate_sizes: list[int],
    beta_min: float,
    bootstrap_replications: int,
    seed: int,
) -> dict:
    """Simulate, split, select the threshold, and test on the independent half."""
    u, backend = simulate_bicop(family, n, parameter, seed)

    rng = np.random.default_rng(seed + 10_000)
    permutation = rng.permutation(n)
    selection_indices = permutation[: n // 2]
    testing_indices = permutation[n // 2 :]

    # Rank-transform within each half, preserving the split-sample separation.
    u_selection = pseudo_observations(u[selection_indices])
    u_testing = pseudo_observations(u[testing_indices])
    w_selection = np.max(u_selection, axis=1)
    w_testing = np.max(u_testing, axis=1)

    diagnostics = threshold_diagnostics(
        w_selection,
        p_grid,
        candidate_sizes,
        beta_min,
    )
    selected = select_threshold(diagnostics)
    selected_grid = p_grid[: selected["m"]]

    test = bootstrap_test(
        w_testing,
        selected_grid,
        beta_min,
        bootstrap_replications,
        seed + 20_000,
    )

    return {
        "name": name,
        "backend": backend,
        "true_lambda": true_lambda,
        "selection_n": len(w_selection),
        "testing_n": len(w_testing),
        "diagnostics": diagnostics,
        "selected": selected,
        "selected_grid": selected_grid,
        "w_testing": w_testing,
        "test": test,
    }


def summarize_experiments(experiments: list[dict]) -> pd.DataFrame:
    rows = []
    for experiment in experiments:
        selected = experiment["selected"]
        test = experiment["test"]
        lam_ad, _, _ = test["ad_fit"]["parameters"]
        _, _, beta_ai = test["ai_fit"]["parameters"]

        rows.append(
            {
                "model": experiment["name"],
                "simulation backend": experiment["backend"],
                "true lambda_L": experiment["true_lambda"],
                "selected p": selected["p_max"],
                "selected k (selection half)": round(
                    experiment["selection_n"] * selected["p_max"]
                ),
                "selection lambda_hat": selected["lambda_hat"],
                "selection GOF p": selected["gof_pvalue"],
                "test lambda_hat": lam_ad,
                "AI beta_hat": beta_ai,
                "AI eta_hat": 1.0 / (1.0 + beta_ai),
                "LR statistic": test["lr"],
                "bootstrap p": test["p_value"],
                "reject AI at 5%": test["p_value"] <= 0.05,
            }
        )
    return pd.DataFrame(rows)


def diagnostics_frame(experiments: list[dict]) -> pd.DataFrame:
    rows = []
    for experiment in experiments:
        selected_p = experiment["selected"]["p_max"]
        for row in experiment["diagnostics"]:
            rows.append(
                {
                    "model": experiment["name"],
                    **row,
                    "selected": row["p_max"] == selected_p,
                }
            )
    return pd.DataFrame(rows)
