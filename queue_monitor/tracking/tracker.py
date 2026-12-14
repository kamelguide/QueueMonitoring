"""Suivi multi-personnes avec ByteTrack : un identifiant anonyme et persistant par personne."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from queue_monitor.config import resolve_path
from queue_monitor.tracking.track import Track

if TYPE_CHECKING:
    from queue_monitor.detection import PersonDetector


class PersonTracker:
    """YOLO + ByteTrack via Ultralytics. Une instance = une vidéo (l'état du tracker persiste)."""

    def __init__(self, detector: "PersonDetector", tracker_config: str):
        self.detector = detector
        self.tracker_config = str(resolve_path(tracker_config))

    def update(self, image: np.ndarray) -> list[Track]:
        result = self.detector.model.track(
            image, persist=True, tracker=self.tracker_config,
            **self.detector.predict_kwargs(),
        )[0]
        boxes = result.boxes
        if boxes is None or boxes.id is None:
            return []
        height = result.orig_shape[0]
        margin = 0.005 * height  # quelques pixels de tolérance
        return [
            Track(int(i), tuple(map(float, b)), float(c), cut_bottom=bool(b[3] >= height - margin))
            for i, b, c in zip(boxes.id.cpu().numpy(), boxes.xyxy.cpu().numpy(),
                               boxes.conf.cpu().numpy())
        ]

    def reset(self) -> None:
        """À appeler avant une nouvelle vidéo : repart de zéro (nouveaux identifiants)."""
        predictor = getattr(self.detector.model, "predictor", None)
        if predictor is not None and getattr(predictor, "trackers", None):
            for t in predictor.trackers:
                t.reset()
