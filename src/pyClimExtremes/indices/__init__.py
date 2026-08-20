"""ETCCDI index implementations.

Importing this module ensures all index classes are registered in the
INDEX_REGISTRY for discovery and computation.
"""

from .compute_frequencies import *
from .precipitation_indices import *
from .quantile_indices import *

# Expose only core workflow functions
from .registry import (
    get_creatable_indices,
    get_creatable_quantiles,
    resolve_frequencies,
    resolve_indices,
)

# Import all index modules to trigger @register_index decorators
from .temperature_indices import *

__all__ = [
    "resolve_indices",
    "resolve_frequencies",
    "get_creatable_indices",
    "get_creatable_quantiles",
]
