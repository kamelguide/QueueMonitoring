"""Manifeste du jeu d'évaluation : vidéos, répartition train/val/test, scénarios, annotations.

Règles du cours appliquées ici :
  - pas de fuite de données : une même session de tournage (même jour, même caméra) n'apparaît
    que dans UNE partie (train, val ou test) ; avec group_by: site, un même magasin aussi ;
  - le test ne sert qu'une fois, à la fin (voir scripts/evaluate.py --final).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from queue_monitor.config import resolve_path

SPLITS = ("train", "val", "test")

# Les 12 scénarios du projet (fiche « Rieb Nouira & Kamel Bouain »).
SCENARIOS = {
    "low_traffic": "Faible affluence",
    "queue_growth": "Croissance de la file",
    "short_peaks": "Pics courts",
    "overload": "Surcharge",
    "lane_opening": "Ouverture d'une caisse",
    "imbalance": "Déséquilibre entre caisses",
    "passers_by": "Passants",
    "occlusion": "Occultations",
    "groups": "Groupes",
    "lane_switching": "Changement de caisse",
    "employees": "Employés",
    "lighting_shift": "Changement d'éclairage",
}


@dataclass
class VideoEntry:
    id: str
    split: str
    session: str
    site: str
    lanes: str                            # fichier des zones de cette caméra
    path: str | None = None               # vidéo (absente pour un jeu synthétique)
    scenarios: list[str] = field(default_factory=list)
    gt_mot: str | None = None             # niveau 2 : gt.txt (MOT 1.1, CVAT)
    events_gt: str | None = None          # niveau 3 : events_gt.csv
    lanes_gt: str | None = None           # niveau 3 : lanes_gt.csv (ouvertures réelles)
    yolo_dir: str | None = None           # niveau 1 : export CVAT « YOLO 1.1 »
    cvat_dir: str | None = None           # niveau 1 : export « CVAT for images/video 1.1 »
                                          # (avec images) : attribut employee -> phase 7
    tracks: str | None = None             # pistes déjà calculées (dossier avec tracks.csv)
    warmup_s: float = 0.0                 # début ignoré pour μ̂ et Ŵ
    notes: str = ""


@dataclass
class Manifest:
    path: Path
    videos: list[VideoEntry]
    group_by: tuple[str, ...] = ("session",)

    def split(self, name: str) -> list[VideoEntry]:
        return [v for v in self.videos if v.split == name]


def load_manifest(path: str | Path) -> Manifest:
    p = resolve_path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    known = set(VideoEntry.__dataclass_fields__)
    videos = []
    for item in raw.get("videos", []) or []:
        unknown = set(item) - known
        if unknown:
            raise ValueError(f"{p.name} : champ(s) inconnu(s) {sorted(unknown)} "
                             f"pour la vidéo {item.get('id')}")
        videos.append(VideoEntry(**item))
    group_by = raw.get("group_by", "session")
    group_by = tuple([group_by] if isinstance(group_by, str) else group_by)
    return Manifest(p, videos, group_by)


def check_manifest(m: Manifest, check_files: bool = True) -> tuple[list[str], list[str]]:
    """Retourne (erreurs, avertissements)."""
    errors, warnings = [], []
    ids = [v.id for v in m.videos]
    for dup in sorted({i for i in ids if ids.count(i) > 1}):
        errors.append(f"identifiant en double : {dup}")
    for v in m.videos:
        if v.split not in SPLITS:
            errors.append(f"{v.id} : split {v.split!r} (attendu : train, val ou test)")
        for s in v.scenarios:
            if s not in SCENARIOS:
                errors.append(f"{v.id} : scénario inconnu {s!r} (voir SCENARIOS)")
        if check_files:
            for key in ("path", "lanes", "gt_mot", "events_gt", "lanes_gt", "yolo_dir",
                        "cvat_dir", "tracks"):
                value = getattr(v, key)
                if value and not resolve_path(value).exists():
                    (errors if key in ("lanes",) else warnings).append(
                        f"{v.id} : {key} introuvable ({value})")
        if not v.path and not v.tracks:
            errors.append(f"{v.id} : ni vidéo (path) ni pistes (tracks)")

    # --- fuite de données : un groupe (session / site) dans une seule partie ------------
    for key in ("session", "site"):
        where = defaultdict(set)
        for v in m.videos:
            where[getattr(v, key)].add(v.split)
        for group, splits in sorted(where.items()):
            if len(splits) > 1:
                msg = (f"fuite possible : {key} {group!r} présent dans "
                       f"{' + '.join(s for s in SPLITS if s in splits)}")
                (errors if key in m.group_by else warnings).append(msg)

    # --- couverture des scénarios en validation et en test -------------------------------
    for split in ("val", "test"):
        covered = {s for v in m.split(split) for s in v.scenarios}
        missing = [SCENARIOS[s] for s in SCENARIOS if s not in covered]
        if m.split(split) and missing:
            warnings.append(f"{split} : scénarios absents -> {', '.join(missing)}")
    return errors, warnings


def coverage_table(m: Manifest) -> list[tuple[str, dict[str, int]]]:
    """Nombre de vidéos par scénario et par partie."""
    rows = []
    for key, label in SCENARIOS.items():
        rows.append((label, {s: sum(key in v.scenarios for v in m.split(s)) for s in SPLITS}))
    return rows
