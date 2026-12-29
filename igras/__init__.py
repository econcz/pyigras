"""Imputation-Initialized Generalized RAS (iGRAS).

igras() imputes a table once with TMPinvi and balances it with GRAS;
gras() balances a complete table directly. Since version 2.0 igras() also
reconciles uncertain totals and subtotals and returns standard errors.
"""
from .balance import GRASResult, IGRASInputError, gras
from .estimator import IGRASResult, igras
from .reconcile import Reconciliation
from .bayes import (igras_bayes, igras_reduced, table_prior, scenario_prior,
                    source_prior)
from .dynamic import igras_dynamic

__version__ = "2.3.0"
__all__ = ["igras", "gras", "IGRASResult", "GRASResult", "Reconciliation",
           "IGRASInputError", "igras_bayes", "igras_reduced", "table_prior",
           "scenario_prior", "source_prior", "igras_dynamic"]
