"""Piste suivie : identifiant anonyme + boîte + position au sol."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Track:
    track_id: int
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 en pixels
    conf: float
    # Boîte coupée par le bord bas de l'image : les pieds ne sont pas visibles,
    # le point bas-centre n'est donc PAS la vraie position au sol (à ignorer en phase 2).
    cut_bottom: bool = False

    @property
    def foot(self) -> tuple[float, float]:
        """Position au sol = point bas-centre de la boîte (robuste à la perspective)."""
        x1, _, x2, y2 = self.box
        return ((x1 + x2) / 2.0, y2)
