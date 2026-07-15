"""npptcop: Nonparametric Pieced-Together Copulas.

Curated public API. The nonparametric tail copula density estimator
(``TailCopula``) is the method's second step; ``ParametricTailCopula`` is a
drop-in parametric alternative that fits a classical extreme-value tail family by
maximum likelihood; ``ProbitTLL`` is the underlying probit-transform
local-likelihood KDE (the bulk estimator); ``grid_metrics_density`` and
``unit_grid`` support grid-based evaluation and comparison.
"""

from npptcop.kde import ProbitTLL
from npptcop.metrics import grid_metrics_density, unit_grid
from npptcop.parametric import ParametricTailCopula, ParametricTailFit
from npptcop.pt import (
  PT_TLL_TLL,
  PiecewiseTailCopula,
  PT_Param_Dirichlet,
  PT_Param_HuslerReiss,
  PT_Param_Logistic,
  PT_Param_NegLog,
  PT_Param_TLL,
  PT_TLL_Dirichlet,
  PT_TLL_HuslerReiss,
  PT_TLL_Logistic,
  PT_TLL_NegLog,
)
from npptcop.tail import TailCopula, TailFit

__all__ = [
  "ParametricTailCopula",
  "ParametricTailFit",
  "ProbitTLL",
  "TailCopula",
  "TailFit",
  "grid_metrics_density",
  "unit_grid",
]

from npptcop.corner_selector import (
  EtaPathResult,
  PlateauResult,
  hill_eta_path,
  select_corner_q,
)
from npptcop.ipfp import CopulaProjector
from npptcop.pt_all_corners import (
  ActiveTailCorner,
  AdaptivePiecewiseTailCopula,
  AdaptivePTFit,
  CornerSelection,
)
