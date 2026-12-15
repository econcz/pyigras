"""Imputation-Initialized Generalized RAS (iGRAS).

igras() imputes a table once with TMPinvi and balances it with GRAS;
gras() balances a complete table directly.
"""
from .balance import GRASResult, IGRASInputError, gras
from .estimator import IGRASResult, igras

__version__ = "1.0.2"
__all__ = ["igras", "gras", "IGRASResult", "GRASResult", "IGRASInputError"]
