"""Lecture d'une vidéo ou d'une caméra, avec traitement d'une image sur N."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass
class Frame:
    index: int          # numéro de l'image dans la vidéo source
    timestamp: float    # secondes depuis le début (temps vidéo, ou temps réel pour une caméra)
    image: np.ndarray


class VideoSource:
    """`source` : chemin d'un fichier vidéo, ou index de caméra ("0")."""

    def __init__(self, source: str | int, stride: int = 1):
        self.is_camera = isinstance(source, int) or str(source).isdigit()
        self.source = int(source) if self.is_camera else str(source)
        if not self.is_camera and not Path(self.source).exists():
            raise FileNotFoundError(f"Vidéo introuvable : {self.source}")
        self.stride = max(1, int(stride))
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Impossible d'ouvrir la source vidéo : {self.source}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_count = n if n > 0 else None

    @property
    def output_fps(self) -> float:
        """Cadence des images effectivement traitées."""
        return self.fps / self.stride

    def __iter__(self) -> Iterator[Frame]:
        index = 0
        start = time.monotonic()
        while True:
            ok, image = self.cap.read()
            if not ok:
                break
            ts = time.monotonic() - start if self.is_camera else index / self.fps
            yield Frame(index, ts, image)
            # Images sautées : grab() avance sans décoder (plus rapide que read()).
            for _ in range(self.stride - 1):
                if not self.cap.grab():
                    return
            index += self.stride

    def first_frame(self) -> np.ndarray:
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, image = self.cap.read()
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        if not ok:
            raise RuntimeError("Impossible de lire la première image")
        return image

    def release(self) -> None:
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
