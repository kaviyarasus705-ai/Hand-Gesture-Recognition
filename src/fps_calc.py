"""Rolling FPS calculator based on OpenCV high-resolution tick counts."""
from __future__ import annotations

from collections import deque
import cv2 as cv


class CvFpsCalc:
    """Computes a smoothed frames-per-second value."""

    def __init__(self, buffer_len: int = 10) -> None:
        self._start_tick = cv.getTickCount()
        self._freq = 1000.0 / cv.getTickFrequency()
        self._difftimes: deque[float] = deque(maxlen=max(1, buffer_len))

    def get(self) -> float:
        current_tick = cv.getTickCount()
        diff_ms = (current_tick - self._start_tick) * self._freq
        self._start_tick = current_tick

        if diff_ms > 0:
            self._difftimes.append(diff_ms)

        if not self._difftimes:
            return 0.0

        avg_ms = sum(self._difftimes) / len(self._difftimes)
        if avg_ms <= 0:
            return 0.0
        return round(1000.0 / avg_ms, 1)

    def reset(self) -> None:
        self._start_tick = cv.getTickCount()
        self._difftimes.clear()
