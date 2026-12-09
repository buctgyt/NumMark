"""Detector object for registry discovery and later execution."""
from __future__ import annotations
from .detect import detect


class STMarkDetector:
    """Thin object; all extraction and score logic remains in phase code."""
    detection_class = "semi-blind"

    def detect(self, candidate, key, metadata):
        return detect(candidate, key, metadata)
