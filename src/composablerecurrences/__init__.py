"""Composable epidemiological recurrences backed by a trimmed Julia library."""

from ._loader import abi_version, get_lib, has_lib, lib_path
from .modifiers import (
    Flow,
    Kernel,
    ModAllocate,
    ModDepletion,
    Modifier,
    ModRecentExp,
    ModRedistribute,
    ModScaleClamp,
)
from .operators import (
    compose_delays,
    contributions,
    convolve,
    growth,
    mixing_matrix,
    recurrence,
    recurrence_depletion,
    recurrence_simple,
    recurrence_sizes,
    step_particles,
    table_contributions,
    window_sums,
)
from .smc import Smc2Fit, SmcFit, SmcSpec, smc, smc2, update

__version__ = "0.1.0"

__all__ = [
    "Flow",
    "Kernel",
    "ModAllocate",
    "ModDepletion",
    "ModRecentExp",
    "ModRedistribute",
    "ModScaleClamp",
    "Modifier",
    "Smc2Fit",
    "SmcFit",
    "SmcSpec",
    "__version__",
    "abi_version",
    "compose_delays",
    "contributions",
    "convolve",
    "get_lib",
    "growth",
    "has_lib",
    "lib_path",
    "mixing_matrix",
    "recurrence",
    "recurrence_depletion",
    "recurrence_simple",
    "recurrence_sizes",
    "smc",
    "smc2",
    "step_particles",
    "table_contributions",
    "update",
    "window_sums",
]
