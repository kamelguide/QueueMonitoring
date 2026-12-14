"""Évaluation de la détection (niveau 1 d'annotation : boîtes « personne » sur ~3000 images).

CVAT exporte au format « YOLO 1.1 » : un dossier obj_train_data/ avec chaque image et son
fichier .txt (classe x_centre y_centre largeur hauteur, normalisés). Ultralytics lit ce format
tel quel (étiquette à côté de l'image). On construit un fichier dataset.yaml par partie
(train/val/test) À PARTIR DU MANIFESTE, pour que les images d'une vidéo restent dans la même
partie que la vidéo (pas de fuite).
"""

from __future__ import annotations

from pathlib import Path

import yaml

from queue_monitor.config import resolve_path


def image_dirs(entries) -> list[str]:
    """Dossiers d'images YOLO des vidéos (sous-dossier obj_train_data si présent)."""
    dirs = []
    for v in entries:
        if not v.yolo_dir:
            continue
        d = resolve_path(v.yolo_dir)
        sub = d / "obj_train_data"
        dirs.append(str(sub if sub.is_dir() else d))
    return dirs


def build_dataset_yaml(manifest, out_path: str | Path) -> Path:
    """dataset.yaml Ultralytics (classe unique : personne) avec train / val / test."""
    data = {"names": {0: "person"}}
    for split in ("train", "val", "test"):
        dirs = image_dirs(manifest.split(split))
        if dirs:
            data[split] = dirs
    # Ultralytics exige « train » et « val » même pour une simple validation : une partie
    # absente est remplacée par une partie présente (jamais utilisée pour entraîner ici).
    present = [data[s] for s in ("val", "test", "train") if s in data]
    if not present:
        raise ValueError("aucune vidéo du manifeste n'a de yolo_dir (annotations niveau 1)")
    for split in ("train", "val"):
        data.setdefault(split, list(present[0]))   # copie : pas d'alias YAML
    out = resolve_path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return out


def validate_detector(weights: str, dataset_yaml: str | Path, split: str = "val",
                      imgsz: int = 640, device: str | None = None) -> dict:
    """mAP@0.5, mAP@0.5:0.95, précision, rappel sur la classe personne."""
    from ultralytics import YOLO

    model = YOLO(weights)
    # Modèle COCO : la classe 0 est « person », comme dans notre jeu.
    res = model.val(data=str(dataset_yaml), split=split, imgsz=imgsz, classes=[0],
                    device=device, plots=False, verbose=False)
    box = res.box
    return {"weights": weights, "imgsz": imgsz, "split": split,
            "map50": round(float(box.map50), 4), "map50_95": round(float(box.map), 4),
            "precision": round(float(box.mp), 4), "recall": round(float(box.mr), 4)}
