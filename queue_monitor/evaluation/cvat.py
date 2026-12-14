"""Lecture des exports CVAT XML (« CVAT for images 1.1 » et « CVAT for video 1.1 »).

On en tire les boîtes « person » avec leur attribut booléen `employee`, pour fabriquer les
vignettes du classifieur client / employé (phase 7). L'export doit inclure les images
(option « Save images ») : dossier images/ à côté de annotations.xml.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".PNG", ".JPG", ".bmp")


@dataclass
class PersonBox:
    image: Path
    frame: int
    box: tuple[float, float, float, float]   # x1, y1, x2, y2
    employee: bool
    occluded: bool
    track_id: int | None = None


def _employee(el) -> bool:
    for a in el.findall("attribute"):
        if a.get("name") == "employee":
            return (a.text or "").strip().lower() in ("true", "1", "yes", "oui")
    return False


def _find_image(images_dir: Path, name: str | None, frame: int) -> Path | None:
    if name:
        for cand in (images_dir / name, images_dir / Path(name).name):
            if cand.exists():
                return cand
    for ext in IMAGE_EXT:                       # export vidéo : frame_000123.PNG
        cand = images_dir / f"frame_{frame:06d}{ext}"
        if cand.exists():
            return cand
    return None


def load_cvat_xml(export_dir: str | Path, label: str = "person",
                  track_every: int = 25) -> list[PersonBox]:
    """Boîtes « person » d'un export CVAT. En mode suivi (track), une boîte toutes les
    `track_every` images par piste, pour éviter des vignettes quasi identiques."""
    d = Path(export_dir)
    root = ET.parse(d / "annotations.xml").getroot()
    images_dir = d / "images" if (d / "images").is_dir() else d
    out: list[PersonBox] = []
    for img in root.iter("image"):                       # CVAT for images
        frame = int(img.get("id", 0))
        path = _find_image(images_dir, img.get("name"), frame)
        if path is None:
            continue
        for b in img.findall("box"):
            if b.get("label") != label:
                continue
            out.append(PersonBox(path, frame, tuple(float(b.get(k)) for k in
                                                     ("xtl", "ytl", "xbr", "ybr")),
                                 _employee(b), b.get("occluded") == "1"))
    for tr in root.iter("track"):                        # CVAT for video
        if tr.get("label") != label:
            continue
        last = None
        for b in tr.findall("box"):
            frame = int(b.get("frame"))
            if b.get("outside") == "1" or (last is not None and frame - last < track_every):
                continue
            path = _find_image(images_dir, None, frame)
            if path is None:
                continue
            last = frame
            # L'attribut peut être porté par la boîte ou par la piste.
            emp = _employee(b) or _employee(tr)
            out.append(PersonBox(path, frame, tuple(float(b.get(k)) for k in
                                                     ("xtl", "ytl", "xbr", "ybr")),
                                 emp, b.get("occluded") == "1", int(tr.get("id"))))
    return out
