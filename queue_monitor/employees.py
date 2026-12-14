"""Phase 7 — Reconnaître les employés pour ne pas les compter dans les files.

Un employé qui range un rayon au bord de la file reste immobile plus de 10 s : les règles de
la phase 2 le compteraient comme client. On classe donc chaque personne suivie, à partir de
son apparence (uniforme, gilet), en « client » ou « employé ».

  - Classifieur : YOLOv8n-cls pré-entraîné sur ImageNet, adapté par transfert puis
    fine-tuning (scripts/train_employee_classifier.py) sur les vignettes annotées
    (attribut `employee` du niveau 1 d'annotation).
  - Vote par piste : une seule image est peu fiable (personne de dos, occultée). On
    moyenne la probabilité sur plusieurs images de la même piste ByteTrack. La décision est
    prise après `min_votes` images, bien avant les 10 s nécessaires pour entrer dans la file.
  - Les pistes reconnues comme employés sont retirées AVANT les règles de file
    (QueueAnalytics.update(..., exclude=...)) et affichées avec le statut « employee ».

Pas de reconnaissance d'identité : seule la tenue est utilisée, et rien n'est conservé.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EmployeeSettings:
    enabled: bool = False
    weights: str | None = None        # ex. runs/employees/essai/stage2/weights/best.pt
    threshold: float = 0.5            # choisi sur la VALIDATION par le script d'entraînement
    every_n_frames: int = 5           # classer chaque piste toutes les N images traitées
    min_votes: int = 3                # nb de vignettes avant de décider
    max_votes: int = 15               # au-delà, la décision est figée (économie de calcul)
    crop_pad: float = 0.10            # marge autour de la boîte
    min_height_px: int = 40           # vignettes trop petites ignorées
    imgsz: int = 224


class TrackVoter:
    """Moyenne des probabilités « employé » par piste."""

    def __init__(self, settings: EmployeeSettings):
        self.s = settings
        self._sum: dict[int, float] = {}
        self._n: dict[int, int] = {}

    def add(self, track_id: int, p_employee: float) -> None:
        self._sum[track_id] = self._sum.get(track_id, 0.0) + float(p_employee)
        self._n[track_id] = self._n.get(track_id, 0) + 1

    def votes(self, track_id: int) -> int:
        return self._n.get(track_id, 0)

    def probability(self, track_id: int) -> float | None:
        n = self._n.get(track_id, 0)
        return self._sum[track_id] / n if n else None

    def is_employee(self, track_id: int) -> bool:
        n = self._n.get(track_id, 0)
        return n >= self.s.min_votes and self._sum[track_id] / n >= self.s.threshold

    def needs_vote(self, track_id: int) -> bool:
        return self._n.get(track_id, 0) < self.s.max_votes

    def forget(self, alive: set[int]) -> None:
        for tid in [t for t in self._n if t not in alive]:
            del self._n[tid], self._sum[tid]


def crop(image: np.ndarray, box, pad: float) -> np.ndarray | None:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    dx, dy = pad * (x2 - x1), pad * (y2 - y1)
    x1, y1 = int(max(0, x1 - dx)), int(max(0, y1 - dy))
    x2, y2 = int(min(w, x2 + dx)), int(min(h, y2 + dy))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return image[y1:y2, x1:x2]


class EmployeeClassifier:
    """Classifieur Ultralytics (dossiers customer/ et employee/) appliqué aux vignettes."""

    def __init__(self, weights: str, imgsz: int = 224, device: str | None = None):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        names = {v: k for k, v in self.model.names.items()}
        if "employee" not in names:
            raise ValueError(f"{weights} : pas de classe 'employee' ({self.model.names})")
        self.employee_index = names["employee"]
        self.imgsz = imgsz
        self.device = device

    def __call__(self, crops: list[np.ndarray]) -> list[float]:
        if not crops:
            return []
        results = self.model.predict(crops, imgsz=self.imgsz, device=self.device, verbose=False)
        return [float(r.probs.data[self.employee_index]) for r in results]


class EmployeeFilter:
    """À chaque image : met à jour les votes et renvoie les pistes reconnues comme employés.

    `classify` : fonction (vignettes) -> probabilités ; EmployeeClassifier en vrai, un
    classifieur bruité en simulation.
    """

    def __init__(self, settings: EmployeeSettings, classify):
        self.s = settings
        self.classify = classify
        self.voter = TrackVoter(settings)
        self._frame = 0

    def update(self, image: np.ndarray | None, tracks) -> set[int]:
        self._frame += 1
        alive = {t.track_id for t in tracks}
        self.voter.forget(alive)
        if (self._frame - 1) % self.s.every_n_frames == 0:
            todo = [t for t in tracks if self.voter.needs_vote(t.track_id)
                    and t.box[3] - t.box[1] >= self.s.min_height_px]
            if image is not None:
                pairs = [(t, crop(image, t.box, self.s.crop_pad)) for t in todo]
                pairs = [(t, c) for t, c in pairs if c is not None]
                probs = self.classify([c for _, c in pairs])
                todo = [t for t, _ in pairs]
            else:                         # simulation : le classifieur reçoit les pistes
                probs = self.classify(todo)
            for t, p in zip(todo, probs):
                self.voter.add(t.track_id, p)
        return {tid for tid in alive if self.voter.is_employee(tid)}


class SimulatedClassifier:
    """Classifieur imparfait pour la simulation : bonne réponse avec la probabilité `accuracy`
    pour chaque vignette (erreurs indépendantes d'une image à l'autre)."""

    def __init__(self, is_employee, accuracy: float, seed: int = 0):
        self.is_employee = is_employee        # fonction track_id -> bool (vérité)
        self.accuracy = accuracy
        self.rng = np.random.default_rng(seed)

    def __call__(self, tracks) -> list[float]:
        out = []
        for t in tracks:
            truth = self.is_employee(t.track_id)
            right = self.rng.random() < self.accuracy
            confident = self.rng.uniform(0.6, 1.0)
            out.append(confident if truth == right else 1.0 - confident)
        return out
