"""L_k : médiane glissante du nombre de membres de la file (lisse les pics courts)."""

from __future__ import annotations

from collections import deque
from statistics import median


class SlidingMedian:
    def __init__(self, window_s: float):
        self.window_s = window_s
        self._values: deque[tuple[float, int]] = deque()

    def update(self, timestamp: float, value: int) -> float:
        self._values.append((timestamp, value))
        while self._values and timestamp - self._values[0][0] > self.window_s:
            self._values.popleft()
        return float(median(v for _, v in self._values))
