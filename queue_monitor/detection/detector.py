"""Détection des personnes avec YOLO (Ultralytics), modèle pré-entraîné COCO."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from ultralytics import YOLO

from queue_monitor.config import ModelSettings, resolve_path


def resolve_device(device: str) -> str:
    if device == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    return str(device)


@dataclass
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 en pixels
    conf: float
    class_id: int


class PersonDetector:
    """Enveloppe YOLO : charge le modèle une fois, applique les mêmes réglages partout."""

    def __init__(self, settings: ModelSettings):
        self.settings = settings
        self.device = resolve_device(settings.device)
        weights = resolve_path(settings.weights)
        # Poids locaux si présents, sinon nom officiel (téléchargement automatique).
        self.model = YOLO(str(weights) if weights.exists() else settings.weights)
        self.half = settings.half and self.device != "cpu"

    def predict_kwargs(self) -> dict:
        s = self.settings
        kwargs = dict(conf=s.conf, iou=s.iou, classes=s.classes, imgsz=s.imgsz,
                      device=self.device, verbose=False)
        if self.half:
            kwargs["quantize"] = 16  # FP16 sur GPU (remplace l'ancien argument half=True)
        return kwargs

    def detect(self, image: np.ndarray, conf: float | None = None) -> list[Detection]:
        """Détection seule, sans suivi (utile pour évaluer le détecteur : mAP, P, R)."""
        kwargs = self.predict_kwargs()
        if conf is not None:
            kwargs["conf"] = conf
        result = self.model.predict(image, **kwargs)[0]
        boxes = result.boxes
        return [
            Detection(tuple(map(float, b)), float(c), int(k))
            for b, c, k in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(),
                               boxes.cls.cpu().numpy())
        ]
