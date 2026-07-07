"""MMAS analysis tool: audio in -> validated emotion trajectory + song dissection."""

from .engine import MMASEngine, analyze
from .result import MMASAnalysis

__all__ = ["MMASEngine", "MMASAnalysis", "analyze"]
