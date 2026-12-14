"""Simulateur de caisses vues de dessus, avec vérité terrain exacte.

Il produit des pistes (Track) comme YOLO + ByteTrack, avec :
  - arrivées aléatoires (Poisson), éventuellement une heure de pointe (taux multiplié) ;
  - une ou plusieurs caisses, chacune avec sa file et son caissier (service exponentiel) ;
  - un client choisit, à son arrivée, la caisse OUVERTE la moins chargée ;
  - une caisse fermée peut être ouverte en cours de route (open_lane) : boucle d'alerte ;
  - des passants qui traversent les zones de file sans s'arrêter ;
  - le tremblement des boîtes, et des changements d'identifiant (disparition 1 s, nouvel ID) ;
  - (phase 7) des employés qui s'arrêtent 20 à 120 s dans une zone de file pour ranger un rayon.

Vérité terrain enregistrée pour chaque client : caisse, entrée dans la zone de file, entrée en
caisse (= début de service), sortie de caisse ; et la longueur réelle de chaque file.

Géométrie (pixels) : caisse k centrée en x = 200 + 300 (k-1)
  zone caissier  y  80-200       file : places à y = 240, 300, 360, ...
  zone de file   y 200-1300      arrivée par le bas (y = 1360), sortie par le haut
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from queue_monitor.tracking.track import Track
from queue_monitor.zones.lanes import Lane, LaneLayout

LANE_X0 = 200.0
LANE_DX = 300.0
HALF_W = 100.0
CASHIER_Y = 140.0
FIRST_SLOT_Y = 240.0
SLOT_PX = 60.0
SPAWN_Y = 1360.0
QUEUE_BOTTOM_Y = 1300.0
CASHIER_BOTTOM_Y = 200.0
CASHIER_TOP_Y = 80.0
BOX_H = 100.0
HEIGHT = 1400


def lane_x(k: int) -> float:
    return LANE_X0 + LANE_DX * (k - 1)


def frame_width(n_lanes: int) -> int:
    return int(lane_x(n_lanes) + 400)


def sim_layout(n_lanes: int = 1, open_lanes: tuple[int, ...] | None = None) -> LaneLayout:
    lanes = []
    for k in range(1, n_lanes + 1):
        x0, x1 = lane_x(k) - HALF_W, lane_x(k) + HALF_W
        lanes.append(Lane(k, f"Caisse {k}",
                          queue_polygon=[[x0, CASHIER_BOTTOM_Y], [x1, CASHIER_BOTTOM_Y],
                                         [x1, QUEUE_BOTTOM_Y], [x0, QUEUE_BOTTOM_Y]],
                          cashier_polygon=[[x0, CASHIER_TOP_Y], [x1, CASHIER_TOP_Y],
                                           [x1, CASHIER_BOTTOM_Y], [x0, CASHIER_BOTTOM_Y]],
                          is_open=open_lanes is None or k in open_lanes))
    return LaneLayout((frame_width(n_lanes), HEIGHT), lanes)


@dataclass
class SimConfig:
    arrival_per_min: float = 0.8     # λ (hors pointe)
    service_mean_s: float = 60.0     # 1/μ  (μ = 1 client / min / caisse)
    duration_s: float = 3600.0
    fps: float = 5.0
    passers_per_min: float = 2.0     # passants qui traversent les zones de file
    id_switch_per_min: float = 0.0   # changements d'identifiant par personne et par minute
    jitter_px: float = 3.0
    walk_px_s: float = 90.0          # ~0,9 hauteur de corps / s
    seed: int = 0
    n_lanes: int = 1
    open_lanes: tuple[int, ...] | None = None   # None = toutes ouvertes
    # Heure de pointe : (début s, fin s, facteur multiplicatif sur λ). None = pas de pointe.
    rush: tuple[float, float, float] | None = None
    employees_per_hour: float = 0.0  # employés qui viennent travailler au bord d'une file
    employee_work_s: tuple[float, float] = (20.0, 120.0)

    @property
    def true_mu_per_min(self) -> float:
        return 60.0 / self.service_mean_s

    def arrival_rate(self, t: float) -> float:
        if self.rush and self.rush[0] <= t < self.rush[1]:
            return self.arrival_per_min * self.rush[2]
        return self.arrival_per_min


@dataclass
class _Agent:
    kind: str                       # "customer" | "passer" | "employee"
    index: int
    track_id: int
    x: float
    y: float
    lane: int = 0
    state: str = "queue"            # customer : queue -> to_cashier -> service -> leaving
    service_s: float = 0.0
    service_end: float | None = None
    target: tuple[float, float] | None = None   # employé : poste de travail
    hidden_until: float | None = None
    ids: list[int] = field(default_factory=list)
    uid: int = 0                    # identité réelle (constante), pour la vérité MOT

    def __post_init__(self):
        self.uid = self.uid or self.track_id


@dataclass
class CustomerTruth:
    index: int
    arrival: float
    lane: int
    track_ids: list[int]
    entered_queue: float | None = None
    entered_cashier: float | None = None
    left_cashier: float | None = None

    @property
    def wait_s(self) -> float | None:
        if self.entered_queue is None or self.entered_cashier is None:
            return None
        return self.entered_cashier - self.entered_queue


class QueueSimulator:
    def __init__(self, config: SimConfig):
        self.cfg = config
        self.rng = np.random.default_rng(config.seed)
        self.open = {k: config.open_lanes is None or k in config.open_lanes
                     for k in range(1, config.n_lanes + 1)}
        self.truth: list[CustomerTruth] = []
        # (t, {caisse: clients dans la zone de file})
        self.true_queue_len: list[tuple[float, dict[int, int]]] = []
        self.lane_events: list[tuple[float, str, int]] = []   # (t, "open", caisse)
        # Vérité MOT de la dernière image : (identité réelle, boîte exacte), occultés inclus.
        self.gt_boxes: list[tuple[int, tuple[float, float, float, float]]] = []
        self.track_kind: dict[int, str] = {}      # identifiant de piste -> customer/passer/employee
        self.employee_visits: list[tuple[float, float, int]] = []   # (arrivée au poste, fin, caisse)
        self._agents: list[_Agent] = []
        self._next_id = 1
        self._lam_max = config.arrival_per_min * (config.rush[2] if config.rush else 1.0)
        self._next_customer = self._draw(self._lam_max)
        self._next_passer = self._draw(config.passers_per_min)
        self._next_employee = self._draw(config.employees_per_hour / 60.0)

    # ------------------------------------------------------------------ API
    def frames(self):
        """Génère (t, [Track]) à cfg.fps images par seconde."""
        cfg = self.cfg
        dt = 1.0 / cfg.fps
        for i in range(int(cfg.duration_s * cfg.fps)):
            t = i * dt
            self._spawn(t)
            self._step(t, dt)
            yield t, self._observe(t)

    def open_lane(self, t: float, lane: int) -> None:
        if not self.open.get(lane, True):
            self.open[lane] = True
            self.lane_events.append((t, "open", lane))

    def close_lane(self, t: float, lane: int) -> None:
        """Plus aucun nouveau client ; ceux déjà en file sont servis."""
        if self.open.get(lane, False) and sum(self.open.values()) > 1:
            self.open[lane] = False
            self.lane_events.append((t, "close", lane))

    # ------------------------------------------------------------- dynamique
    def _draw(self, per_min: float) -> float:
        return float(self.rng.exponential(60.0 / per_min)) if per_min > 0 else float("inf")

    def _new_id(self, kind: str = "customer") -> int:
        self._next_id += 1
        self.track_kind[self._next_id - 1] = kind
        return self._next_id - 1

    def is_employee_track(self, track_id: int) -> bool:
        return self.track_kind.get(track_id) == "employee"

    def _choose_lane(self) -> int:
        load = {k: 0 for k, o in self.open.items() if o}
        for a in self._agents:
            if a.kind == "customer" and a.lane in load and a.state != "leaving":
                load[a.lane] += 1
        return min(load, key=lambda k: (load[k], k))

    def _spawn(self, t: float) -> None:
        # Processus de Poisson à taux variable (méthode d'amincissement).
        while self._next_customer <= t:
            t_arr = self._next_customer
            self._next_customer += self._draw(self._lam_max)
            if self.rng.random() > self.cfg.arrival_rate(t_arr) / self._lam_max:
                continue
            idx = len(self.truth)
            lane = self._choose_lane()
            a = _Agent("customer", idx, self._new_id("customer"), lane_x(lane), SPAWN_Y, lane=lane)
            a.ids.append(a.track_id)
            a.service_s = float(self.rng.exponential(self.cfg.service_mean_s))
            self._agents.append(a)
            self.truth.append(CustomerTruth(idx, t_arr, lane, a.ids))
        while self._next_passer <= t:
            y = float(self.rng.uniform(300, 1200))
            self._agents.append(_Agent("passer", -1, self._new_id("passer"), -50.0, y,
                                       state="pass"))
            self._next_passer += self._draw(self.cfg.passers_per_min)
        while self._next_employee <= t:
            lane = int(self.rng.integers(1, self.cfg.n_lanes + 1))
            side = 1.0 if self.rng.random() < 0.5 else -1.0
            target = (lane_x(lane) + side * 70.0, float(self.rng.uniform(350, 1100)))
            a = _Agent("employee", -1, self._new_id("employee"), -50.0, target[1],
                       lane=lane, state="to_spot", target=target)
            a.service_s = float(self.rng.uniform(*self.cfg.employee_work_s))
            self._agents.append(a)
            self._next_employee += self._draw(self.cfg.employees_per_hour / 60.0)

    def _move_towards(self, a: _Agent, x: float, y: float, dt: float) -> bool:
        dx, dy = x - a.x, y - a.y
        dist = float(np.hypot(dx, dy))
        step = self.cfg.walk_px_s * dt
        if dist <= step:
            a.x, a.y = x, y
            return True
        a.x += dx / dist * step
        a.y += dy / dist * step
        return False

    def _step(self, t: float, dt: float) -> None:
        width = frame_width(self.cfg.n_lanes)
        for k in self.open:
            customers = [a for a in self._agents if a.kind == "customer" and a.lane == k]
            busy = any(a.state in ("to_cashier", "service") or
                       (a.state == "leaving" and a.y >= CASHIER_TOP_Y) for a in customers)
            waiting = sorted((a for a in customers if a.state == "queue"), key=lambda a: a.index)
            for rank, a in enumerate(waiting):
                at_slot = self._move_towards(a, lane_x(k), FIRST_SLOT_Y + rank * SLOT_PX, dt)
                if rank == 0 and at_slot and not busy:
                    a.state = "to_cashier"
                    busy = True

        for a in list(self._agents):
            truth = self.truth[a.index] if a.kind == "customer" else None
            if a.state == "to_cashier":
                if self._move_towards(a, lane_x(a.lane), CASHIER_Y, dt):
                    a.state = "service"
                    a.service_end = t + a.service_s
            elif a.state == "service" and t >= a.service_end:
                a.state = "leaving"
            elif a.state == "leaving":
                if self._move_towards(a, lane_x(a.lane), -60.0, dt):
                    self._agents.remove(a)
            elif a.state == "pass":
                if self._move_towards(a, width + 50.0, a.y, dt):
                    self._agents.remove(a)
            elif a.state == "to_spot":
                if self._move_towards(a, *a.target, dt):
                    a.state, a.service_end = "work", t + a.service_s
                    self.employee_visits.append((t, a.service_end, a.lane))
            elif a.state == "work" and t >= a.service_end:
                a.state = "pass"                 # repart par la droite

            if truth is not None:  # vérité terrain : franchissement des limites des zones
                if truth.entered_queue is None and a.y <= QUEUE_BOTTOM_Y:
                    truth.entered_queue = t
                if truth.entered_cashier is None and a.y < CASHIER_BOTTOM_Y:
                    truth.entered_cashier = t
                if (truth.entered_cashier is not None and truth.left_cashier is None
                        and a.y < CASHIER_TOP_Y):
                    truth.left_cashier = t

        lengths = {k: 0 for k in self.open}
        for a in self._agents:
            if (a.kind == "customer" and a.state == "queue"
                    and CASHIER_BOTTOM_Y <= a.y <= QUEUE_BOTTOM_Y):
                lengths[a.lane] += 1
        self.true_queue_len.append((t, lengths))

    def _observe(self, t: float) -> list[Track]:
        cfg = self.cfg
        p_switch = cfg.id_switch_per_min / 60.0 / cfg.fps
        tracks = []
        self.gt_boxes = [(a.uid, (a.x - 20, a.y - BOX_H, a.x + 20, a.y)) for a in self._agents
                         if not (a.y < -BOX_H or a.x < -40)]
        for a in self._agents:
            if a.hidden_until is not None:
                if t < a.hidden_until:
                    continue
                a.hidden_until = None
                a.track_id = self._new_id(a.kind)   # réapparaît avec un nouvel identifiant
                a.ids.append(a.track_id)
            elif p_switch > 0 and self.rng.random() < p_switch:
                a.hidden_until = t + 1.0         # occlusion d'1 s
                continue
            if a.y < -BOX_H or a.x < -40:      # hors image
                continue
            x = a.x + self.rng.normal(0, cfg.jitter_px)
            y = a.y + self.rng.normal(0, cfg.jitter_px)
            tracks.append(Track(a.track_id, (x - 20, y - BOX_H, x + 20, y), 0.9))
        return tracks
