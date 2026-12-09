"""Registry detector class for SRP-WM schema adaptation."""
from .detect import detect


class SRPWMDetector:
    detection_class = "blind"

    def detect(self, candidate, key, metadata, config=None):
        return detect(candidate, key, metadata, config)
