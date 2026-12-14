"""Historique des positions au sol de chaque piste (trajectoires, vitesse)."""

from __future__ import annotations

from collections import deque

import numpy as np


class TrackHistory:
    def __init__(self, maxlen: int = 300, forget_after: float = 10.0):
        self.maxlen = maxlen
        self.forget_after = forget_after  # secondes sans observation avant d'oublier une piste
        self._points: dict[int, deque[tuple[float, float, float]]] = {}

    def update(self, timestamp: float, tracks) -> None:
        for t in tracks:
            if t.cut_bottom:  # pieds hors image : position au sol inconnue
                continue
            x, y = t.foot
            self._points.setdefault(t.track_id, deque(maxlen=self.maxlen)).append((timestamp, x, y))
        stale = [i for i, pts in self._points.items() if timestamp - pts[-1][0] > self.forget_after]
        for i in stale:
            del self._points[i]

    def trail(self, track_id: int, last_n: int) -> np.ndarray:
        pts = self._points.get(track_id)
        if not pts:
            return np.empty((0, 2), dtype=np.int32)
        return np.array([(x, y) for _, x, y in list(pts)[-last_n:]], dtype=np.int32)

    def speed(self, track_id: int, window: float = 2.0) -> float | None:
        """Vitesse moyenne (pixels/s) sur les `window` dernières secondes — utilisée en phase 2."""
        pts = self._points.get(track_id)
        if not pts or len(pts) < 2:
            return None
        t_end = pts[-1][0]
        recent = [p for p in pts if t_end - p[0] <= window]
        if len(recent) < 2 or recent[-1][0] == recent[0][0]:
            return None
        dist = sum(np.hypot(b[1] - a[1], b[2] - a[2]) for a, b in zip(recent, recent[1:]))
        return dist / (recent[-1][0] - recent[0][0])
