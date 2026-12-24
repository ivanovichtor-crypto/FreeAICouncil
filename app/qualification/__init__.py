"""Stage 6.8 fixed-route qualification evidence CLI.

The package gathers diagnostic evidence only. It never activates a route,
changes Settings, imports the application database or writes council history.
"""

from .models import QualificationReport
from .probe_suite import OUTPUT_CAP_TOKENS, PROBE_CASES, probe_suite_version

__all__ = [
    "OUTPUT_CAP_TOKENS",
    "PROBE_CASES",
    "QualificationReport",
    "probe_suite_version",
]
