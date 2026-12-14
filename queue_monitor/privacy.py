"""Vie privée (diapo « Privacy is a system requirement ») : visages floutés dans les
démonstrations et les rapports.

Méthode : on pixelise la zone de la tête, c'est-à-dire le haut de chaque boîte « personne »
(head_ratio de la hauteur). Avantages : aucun modèle de visage à ajouter, couvre aussi les
visages de profil ou de dos, et la pixelisation forte est irréversible (contrairement à un
léger flou). Limite : une personne non suivie (non détectée, ou pas encore confirmée par
ByteTrack pendant les premières images) n'est pas floutée. Pour une diffusion publique,
relire la vidéo avant de la partager.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PrivacySettings:
    blur_faces: bool = True
    head_ratio: float = 0.25   # part haute de la boîte considérée comme la tête
    pixel_blocks: int = 6      # nombre de « gros pixels » sur la largeur de la tête


def blur_heads(image: np.ndarray, boxes, settings: PrivacySettings | None = None) -> None:
    """Pixelise en place la tête de chaque boîte (x1, y1, x2, y2)."""
    s = settings or PrivacySettings()
    if not s.blur_faces:
        return
    h_img, w_img = image.shape[:2]
    for x1, y1, x2, y2 in boxes:
        bw, bh = x2 - x1, y2 - y1
        if bw <= 2 or bh <= 2:
            continue
        # Tête : haut de la boîte, un peu élargi (cheveux, épaules).
        hx1 = int(max(0, x1 - 0.05 * bw))
        hx2 = int(min(w_img, x2 + 0.05 * bw))
        hy1 = int(max(0, y1 - 0.03 * bh))
        hy2 = int(min(h_img, y1 + s.head_ratio * bh))
        if hx2 - hx1 < 2 or hy2 - hy1 < 2:
            continue
        roi = image[hy1:hy2, hx1:hx2]
        blocks_x = max(1, s.pixel_blocks)
        blocks_y = max(1, round(blocks_x * roi.shape[0] / roi.shape[1]))
        small = cv2.resize(roi, (blocks_x, blocks_y), interpolation=cv2.INTER_AREA)
        image[hy1:hy2, hx1:hx2] = cv2.resize(small, (roi.shape[1], roi.shape[0]),
                                             interpolation=cv2.INTER_NEAREST)
