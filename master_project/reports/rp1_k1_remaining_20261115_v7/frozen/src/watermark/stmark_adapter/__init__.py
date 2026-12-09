"""Thin execution adapter for the pinned ST-Mark phase implementation.

This package only translates the locked benchmark contract. It does not implement
or alter ST-Mark embedding, extraction, voting, score, or threshold semantics.
"""
from .embed import embed
from .detect import detect, extract
from .detector import STMarkDetector

__all__ = ["embed", "extract", "detect", "STMarkDetector"]
