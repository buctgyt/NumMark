"""Metadata-only RP2 solver contract namespace; execution is disabled."""

from .backend_adapter import BackendAdapterSpec
from .interface import SolverSpec
from .problem import SolverProblemSpec
from .residuals import ResidualSpec

__all__ = ["BackendAdapterSpec", "ResidualSpec", "SolverProblemSpec", "SolverSpec"]
