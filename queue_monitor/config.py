"""Chargement des fichiers de configuration (settings.yaml, lanes.yaml)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from queue_monitor import PROJECT_ROOT
from queue_monitor.alerts.rules import AlertRules
from queue_monitor.employees import EmployeeSettings
from queue_monitor.estimation.estimator import EstimationSettings
from queue_monitor.privacy import PrivacySettings
from queue_monitor.queue.rules import QueueRules
from queue_monitor.zones.lanes import Lane, LaneLayout


def resolve_path(path: str | Path) -> Path:
    """Chemin relatif -> relatif à la racine du projet."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


@dataclass
class ModelSettings:
    weights: str = "yolov8n.pt"
    device: str = "auto"
    imgsz: int = 640
    conf: float = 0.10
    iou: float = 0.50
    classes: list[int] = field(default_factory=lambda: [0])
    half: bool = True


@dataclass
class Settings:
    model: ModelSettings = field(default_factory=ModelSettings)
    vid_stride: int = 1
    tracker_config: str = "config/bytetrack.yaml"
    trail_length: int = 30
    queue: QueueRules = field(default_factory=QueueRules)
    estimation: EstimationSettings = field(default_factory=EstimationSettings)
    alerts: AlertRules = field(default_factory=AlertRules)
    privacy: PrivacySettings = field(default_factory=PrivacySettings)
    employees: EmployeeSettings = field(default_factory=EmployeeSettings)

    def as_dict(self) -> dict:
        return {
            "model": vars(self.model).copy(),
            "queue": vars(self.queue).copy(),
            "estimation": vars(self.estimation).copy(),
            "alerts": vars(self.alerts).copy(),
            "privacy": vars(self.privacy).copy(),
            "employees": vars(self.employees).copy(),
            "vid_stride": self.vid_stride,
            "tracker_config": self.tracker_config,
            "trail_length": self.trail_length,
        }


def load_settings(path: str | Path = "config/settings.yaml") -> Settings:
    raw = yaml.safe_load(resolve_path(path).read_text(encoding="utf-8")) or {}
    s = Settings(model=ModelSettings(**raw.get("model", {})))
    s.vid_stride = int(raw.get("video", {}).get("vid_stride", s.vid_stride))
    s.tracker_config = raw.get("tracker", {}).get("config", s.tracker_config)
    s.trail_length = int(raw.get("display", {}).get("trail_length", s.trail_length))
    s.queue = QueueRules(**{k: float(v) for k, v in (raw.get("queue") or {}).items()})
    s.estimation = EstimationSettings(**(raw.get("estimation") or {}))
    s.alerts = AlertRules(**(raw.get("alerts") or {}))
    s.privacy = PrivacySettings(**(raw.get("privacy") or {}))
    s.employees = EmployeeSettings(**(raw.get("employees") or {}))
    if s.vid_stride < 1:
        raise ValueError("video.vid_stride doit être >= 1")
    return s


def load_lanes(path: str | Path) -> LaneLayout:
    raw = yaml.safe_load(resolve_path(path).read_text(encoding="utf-8")) or {}
    lanes = [
        Lane(
            lane_id=int(item["id"]),
            name=str(item.get("name", f"Caisse {item['id']}")),
            queue_polygon=item["queue_polygon"],
            cashier_polygon=item.get("cashier_polygon"),
            is_open=bool(item.get("open", True)),
        )
        for item in raw.get("lanes", [])
    ]
    ids = [lane.lane_id for lane in lanes]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Identifiants de caisse en double dans {path}")
    w, h = raw["reference_size"]
    return LaneLayout(reference_size=(int(w), int(h)), lanes=lanes)


def save_lanes(layout: LaneLayout, path: str | Path) -> None:
    data = {
        "reference_size": list(layout.reference_size),
        "lanes": [
            {
                "id": lane.lane_id,
                "name": lane.name,
                "open": lane.is_open,
                "queue_polygon": lane.queue_polygon.tolist(),
                **({"cashier_polygon": lane.cashier_polygon.tolist()}
                   if lane.cashier_polygon is not None else {}),
            }
            for lane in layout.lanes
        ],
    }
    out = resolve_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Zones des caisses, en pixels de l'image de référence (reference_size).\n"
        "# queue_polygon : zone au sol où les clients attendent.\n"
        "# cashier_polygon : zone du caissier, exclue du comptage.\n"
        "# Généré / modifiable avec : python scripts/draw_zones.py\n"
    )
    out.write_text(header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
                   encoding="utf-8")
