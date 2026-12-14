"""Phase 2 — Qui fait partie de la file ? Comptage par caisse.

Règles (diapo « When does a person become a queue member? ») :
  1. point bas-centre dans le polygone de la file ;
  2. temps de présence >= min_dwell_s ;
  3. vitesse moyenne faible ;
  4. zone caissier exclue.

Robustesse :
  - sortie brève du polygone tolérée (exit_grace_s) ;
  - piste perdue (occlusion) encore comptée pendant lost_grace_s ;
  - nouvelle piste apparue près d'une piste perdue -> hérite de son état (changement d'ID) ;
  - L_k = médiane sur count_window_s.

Événements produits (pour les phases 3 et 4) :
  join     la personne devient membre (avec l'heure d'entrée dans la zone)
  served   une personne de la file entre dans la zone caissier de sa caisse
           (wait_s = attente mesurée). Membre, ou candidat présent depuis au moins
           min_served_dwell_s (file courte : servi avant les 10 s d'appartenance) ET resté
           au moins min_service_s dans la zone caissier (un passant ne fait que traverser).
  abandon  un membre quitte la zone sans passer par la caisse
  lost     un membre disparaît plus longtemps que lost_grace_s
  relink   une nouvelle piste reprend l'état d'une piste perdue
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from queue_monitor.queue.counter import SlidingMedian
from queue_monitor.queue.rules import QueueRules
from queue_monitor.tracking.track import Track
from queue_monitor.zones.lanes import LaneLayout


class Status(str, Enum):
    MEMBER = "member"        # compté dans la file
    CANDIDATE = "candidate"  # dans la zone, pas encore assez longtemps / trop rapide
    SERVING = "serving"      # client venu de la file, en cours de service à la caisse
    CASHIER = "cashier"      # dans la zone caissier sans venir de la file (ex. caissier)
    OUTSIDE = "outside"      # hors de toute zone
    UNKNOWN = "unknown"      # pieds hors image : position au sol inconnue
    EMPLOYEE = "employee"    # phase 7 : reconnu comme employé, exclu des files


@dataclass
class QueueEvent:
    time_s: float
    kind: str
    track_id: int
    lane_id: int | None
    entered_at: float | None = None
    wait_s: float | None = None
    detail: str = ""
    joined_at: float | None = None


@dataclass
class _Person:
    track_id: int
    last_seen: float
    lane_id: int | None = None        # caisse dont la personne occupe (ou occupait) la file
    entered_at: float | None = None   # entrée dans le polygone de la file
    last_in_queue: float | None = None
    member: bool = False
    joined_at: float | None = None
    last_foot: tuple[float, float] | None = None
    last_height: float = 0.0
    positions: deque = field(default_factory=deque)  # (t, x, y, hauteur boîte)
    serving_lane: int | None = None   # en cours de service à cette caisse (après "served")
    # Candidat (non membre) entré en caisse : (caisse, entrée en file, entrée en caisse),
    # confirmé "served" seulement s'il y reste min_service_s.
    short_pending: tuple[int, float, float] | None = None

    def reset_queue(self) -> None:
        self.lane_id = None
        self.entered_at = None
        self.last_in_queue = None
        self.member = False
        self.joined_at = None


@dataclass
class FrameResult:
    timestamp: float
    status: dict[int, Status]          # statut de chaque piste visible
    counts: dict[int, int]             # nombre brut de membres par caisse
    smoothed: dict[int, float]         # L_k (médiane glissante) par caisse
    events: list[QueueEvent]
    in_service: dict[int, int] = field(default_factory=dict)   # clients en caisse (0/1...)
    oldest_entry: dict[int, float | None] = field(default_factory=dict)  # plus ancien membre


class QueueEngine:
    def __init__(self, layout: LaneLayout, rules: QueueRules | None = None):
        self.layout = layout
        self.rules = rules or QueueRules()
        self._people: dict[int, _Person] = {}
        self._visible: set[int] = set()
        self._medians = {lane.lane_id: SlidingMedian(self.rules.count_window_s)
                         for lane in layout.lanes}

    # ------------------------------------------------------------------ API
    def update(self, timestamp: float, tracks: list[Track]) -> FrameResult:
        events: list[QueueEvent] = []
        status: dict[int, Status] = {}
        seen = set()
        # Pistes visibles sur cette image : aucune ne peut céder son état à une autre.
        self._visible = {t.track_id for t in tracks}

        for track in tracks:
            seen.add(track.track_id)
            if track.cut_bottom:
                person = self._people.get(track.track_id)
                if person is not None:
                    person.last_seen = timestamp  # toujours là, mais position au sol inconnue
                if person and person.member:
                    status[track.track_id] = Status.MEMBER
                elif person and person.serving_lane is not None:
                    status[track.track_id] = Status.SERVING
                else:
                    status[track.track_id] = Status.UNKNOWN
                continue
            status[track.track_id] = self._observe(timestamp, track, events)

        self._expire(timestamp, seen, events)

        counts = {lane.lane_id: 0 for lane in self.layout.lanes}
        in_service = dict(counts)
        oldest: dict[int, float | None] = {k: None for k in counts}
        for person in self._people.values():
            if person.member and person.lane_id in counts:
                counts[person.lane_id] += 1
                if oldest[person.lane_id] is None or person.entered_at < oldest[person.lane_id]:
                    oldest[person.lane_id] = person.entered_at
            if person.serving_lane in in_service:
                in_service[person.serving_lane] += 1
        smoothed = {k: self._medians[k].update(timestamp, n) for k, n in counts.items()}
        return FrameResult(timestamp, status, counts, smoothed, events, in_service, oldest)

    def speed(self, track_id: int) -> float | None:
        person = self._people.get(track_id)
        return None if person is None else self._speed(person)

    # ------------------------------------------------------------ internes
    def _observe(self, t: float, track: Track, events: list[QueueEvent]) -> Status:
        r = self.rules
        foot = track.foot
        height = max(track.box[3] - track.box[1], 1.0)
        lane_id, zone = self.layout.locate(foot)

        person = self._people.get(track.track_id)
        if person is None:
            person = _Person(track.track_id, last_seen=t)
            if zone == "queue":
                self._relink(t, person, foot, height, lane_id, events)
            self._people[track.track_id] = person

        person.last_seen = t
        person.last_foot = foot
        person.last_height = height
        person.positions.append((t, foot[0], foot[1], height))
        while person.positions and t - person.positions[0][0] > r.speed_window_s:
            person.positions.popleft()

        if zone != "cashier":
            person.serving_lane = None  # a quitté la caisse : service terminé
            person.short_pending = None  # a traversé la zone caissier sans s'arrêter

        if zone == "queue":
            if person.lane_id is not None and person.lane_id != lane_id:
                # Changement de file : on quitte l'ancienne, on recommence dans la nouvelle.
                if person.member:
                    events.append(QueueEvent(t, "abandon", person.track_id, person.lane_id,
                                             person.entered_at, detail=f"switch_to_{lane_id}",
                                             joined_at=person.joined_at))
                person.reset_queue()
            if person.entered_at is None:
                person.entered_at = t
            person.lane_id = lane_id
            person.last_in_queue = t
            if not person.member and t - person.entered_at >= r.min_dwell_s:
                speed = self._speed(person)
                if speed is not None and speed <= r.max_speed:
                    person.member = True
                    person.joined_at = t
                    events.append(QueueEvent(t, "join", person.track_id, lane_id,
                                             person.entered_at, joined_at=t))
            return Status.MEMBER if person.member else Status.CANDIDATE

        if zone == "cashier":
            if lane_id == person.lane_id and person.entered_at is not None:
                dwell = t - person.entered_at
                if person.member:
                    events.append(QueueEvent(t, "served", person.track_id, lane_id,
                                             person.entered_at, wait_s=dwell,
                                             joined_at=person.joined_at))
                    person.serving_lane = lane_id
                elif dwell >= r.min_served_dwell_s:
                    person.short_pending = (lane_id, person.entered_at, t)
            elif (person.short_pending is not None and person.short_pending[0] == lane_id
                  and t - person.short_pending[2] >= r.min_service_s):
                lane, entered, t_in = person.short_pending
                events.append(QueueEvent(t, "served", person.track_id, lane, entered,
                                         wait_s=t_in - entered, detail="short"))
                person.serving_lane = lane
                person.short_pending = None
            person.reset_queue()
            return Status.SERVING if person.serving_lane == lane_id else Status.CASHIER

        # Hors zone : on tolère une courte sortie avant de considérer un abandon.
        if person.lane_id is not None:
            if t - person.last_in_queue > r.exit_grace_s:
                if person.member:
                    events.append(QueueEvent(t, "abandon", person.track_id, person.lane_id,
                                             person.entered_at, joined_at=person.joined_at))
                person.reset_queue()
            elif person.member:
                return Status.MEMBER
        return Status.OUTSIDE

    def _expire(self, t: float, seen: set[int], events: list[QueueEvent]) -> None:
        for track_id in [i for i, p in self._people.items()
                         if i not in seen and t - p.last_seen > self.rules.lost_grace_s]:
            person = self._people.pop(track_id)
            if person.member:
                events.append(QueueEvent(t, "lost", track_id, person.lane_id, person.entered_at,
                                         joined_at=person.joined_at))

    def _relink(self, t, person: _Person, foot, height, lane_id, events) -> None:
        """Changement d'identifiant : reprendre l'état de la piste perdue la plus proche."""
        best, best_dist = None, self.rules.relink_max_dist * height
        for other in self._people.values():
            if (other.lane_id != lane_id or other.last_foot is None
                    or other.track_id in self._visible or other.last_seen >= t
                    or t - other.last_seen > self.rules.lost_grace_s):
                continue
            dist = float(np.hypot(foot[0] - other.last_foot[0], foot[1] - other.last_foot[1]))
            if dist <= best_dist:
                best, best_dist = other, dist
        if best is None:
            return
        del self._people[best.track_id]
        person.lane_id = best.lane_id
        person.entered_at = best.entered_at
        person.last_in_queue = best.last_in_queue
        person.member = best.member
        person.joined_at = best.joined_at
        person.positions = best.positions
        person.serving_lane = best.serving_lane
        person.short_pending = best.short_pending
        events.append(QueueEvent(t, "relink", person.track_id, lane_id, person.entered_at,
                                 detail=f"from_{best.track_id}"))

    def _speed(self, person: _Person) -> float | None:
        """Vitesse sur la fenêtre, en hauteurs de corps par seconde.

        Longueur du chemin entre positions moyennées par tranches de 0,5 s :
        - la moyenne par tranche gomme le tremblement des boîtes d'une personne immobile ;
        - la longueur du chemin (et non le déplacement net) détecte les allers-retours.
        """
        pts = np.asarray(person.positions, dtype=np.float64)
        if len(pts) < 2:
            return None
        duration = pts[-1, 0] - pts[0, 0]
        if duration < 0.5 * self.rules.speed_window_s:
            return None
        bins = np.floor((pts[:, 0] - pts[0, 0]) / 0.5)
        centers = np.array([pts[bins == b, 1:3].mean(axis=0) for b in np.unique(bins)])
        if len(centers) < 2:
            return None
        path = float(np.sum(np.hypot(*np.diff(centers, axis=0).T)))
        return path / float(pts[:, 3].mean()) / duration
