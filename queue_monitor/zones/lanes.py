"""Zones des caisses : polygone de file + zone caissier (exclue), mise à l'échelle."""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np


def as_polygon(points) -> np.ndarray:
    poly = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(poly) < 3:
        raise ValueError(f"Un polygone doit avoir au moins 3 points (reçu {len(poly)})")
    return poly


def point_in_polygon(point: tuple[float, float], polygon: np.ndarray) -> bool:
    """Vrai si le point est dans le polygone ou sur son bord."""
    return cv2.pointPolygonTest(polygon, (float(point[0]), float(point[1])), False) >= 0


@dataclass
class Lane:
    lane_id: int
    name: str
    queue_polygon: np.ndarray
    cashier_polygon: np.ndarray | None = None
    is_open: bool = True

    def __post_init__(self):
        self.queue_polygon = as_polygon(self.queue_polygon)
        if self.cashier_polygon is not None:
            self.cashier_polygon = as_polygon(self.cashier_polygon)

    def locate(self, point) -> str | None:
        """'cashier', 'queue' ou None. La zone caissier est prioritaire (exclusion)."""
        if self.cashier_polygon is not None and point_in_polygon(point, self.cashier_polygon):
            return "cashier"
        if point_in_polygon(point, self.queue_polygon):
            return "queue"
        return None


@dataclass
class LaneLayout:
    reference_size: tuple[int, int]  # (largeur, hauteur) de l'image où les zones ont été tracées
    lanes: list[Lane]

    def scaled_to(self, width: int, height: int) -> "LaneLayout":
        """Adapte les polygones si la vidéo n'a pas la résolution de référence."""
        sx = width / self.reference_size[0]
        sy = height / self.reference_size[1]
        if sx == 1 and sy == 1:
            return self
        factor = np.array([sx, sy], dtype=np.float32)
        lanes = [
            replace(
                lane,
                queue_polygon=lane.queue_polygon * factor,
                cashier_polygon=None if lane.cashier_polygon is None
                else lane.cashier_polygon * factor,
            )
            for lane in self.lanes
        ]
        return LaneLayout(reference_size=(width, height), lanes=lanes)

    def locate(self, point) -> tuple[int | None, str | None]:
        """(id de caisse, 'queue'|'cashier') du point au sol, ou (None, None)."""
        for lane in self.lanes:
            where = lane.locate(point)
            if where is not None:
                return lane.lane_id, where
        return None, None
