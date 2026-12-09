"""Schema adapter for the unchanged SRP-WM candidate-only detector."""
from .detect import detect
from .detector import SRPWMDetector
__all__ = ["detect", "SRPWMDetector"]
