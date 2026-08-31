"""Paper-defined MSRC ablation variants."""

from .raw import fit as fit_raw
from .raw_pre import fit as fit_raw_pre
from .slow_only import fit as fit_slow_only
from .slow_only_pre import fit as fit_slow_only_pre

__all__ = ["fit_raw", "fit_raw_pre", "fit_slow_only", "fit_slow_only_pre"]
