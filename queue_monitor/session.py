"""Session de surveillance en arrière-plan, pilotée par l'interface Streamlit.

Un fil d'exécution lit la source (vidéo, caméra ou simulation), applique tout le pipeline
(YOLO + ByteTrack -> file -> estimation -> alertes), floute les visages, dessine l'image,
journalise dans SQLite, et publie un instantané que l'interface lit périodiquement.
L'interface envoie les actions de l'employé (caisse ouverte, refus, fermeture) par une file
de commandes, appliquées avant l'image suivante.
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from queue_monitor import PROJECT_ROOT
from queue_monitor.config import Settings, load_lanes, resolve_path
from queue_monitor.pipeline import QueueAnalytics
from queue_monitor.privacy import PrivacySettings, blur_heads
from queue_monitor.storage import SqliteRecorder
from queue_monitor.tracking import TrackHistory
from queue_monitor.visualization import (
    draw_alert_banner, draw_lane_counts, draw_lanes, draw_tracks,
)

DEFAULT_DB = PROJECT_ROOT / "data" / "monitor.db"


@dataclass
class SessionConfig:
    kind: str                         # "video" | "camera" | "simulation"
    source: str                       # chemin vidéo, index caméra, ou nom du scénario
    settings: Settings
    lanes_path: str | None = None     # zones (vidéo / caméra)
    sim_config: object | None = None  # SimConfig (simulation)
    privacy: PrivacySettings | None = None   # None = settings.privacy
    speed: float = 1.0                # vitesse de lecture (fichier / simulation) ; 0 = maximum
    clock_start: datetime = field(default_factory=datetime.now)
    db_path: Path = DEFAULT_DB
    max_width: int = 1280             # image publiée réduite pour l'interface


class MonitorSession:
    def __init__(self, config: SessionConfig):
        self.cfg = config
        self._commands: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._snapshot: dict = {"status": "starting", "message": "Démarrage..."}
        self._alerts: deque = deque(maxlen=50)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.analytics: QueueAnalytics | None = None

    # ------------------------------------------------------------------ API UI
    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def join(self, timeout: float | None = None) -> None:
        self._thread.join(timeout)

    @property
    def running(self) -> bool:
        return self._thread.is_alive()

    def send(self, action: str, lane: int | None = None) -> None:
        """action : confirm (caisse ouverte) | dismiss (refus) | close (caisse fermée)."""
        self._commands.put((action, lane))

    def set_alert_rule(self, name: str, value) -> None:
        """Change un seuil d'alerte en direct (pris en compte à l'image suivante)."""
        self._commands.put(("rule", (name, value)))

    def snapshot(self) -> dict:
        with self._lock:
            snap = dict(self._snapshot)
            snap["recent_alerts"] = list(self._alerts)
        return snap

    # -------------------------------------------------------------- fil de travail
    def _publish(self, **kwargs) -> None:
        with self._lock:
            self._snapshot.update(kwargs)

    def _run(self) -> None:
        recorder = None
        last_t = 0.0
        try:
            frames, layout, sim = self._open_source()
            s = self.cfg.settings
            self.analytics = QueueAnalytics(layout, s.queue, s.estimation, s.alerts)
            recorder = SqliteRecorder(
                self.cfg.db_path, self.cfg.kind, str(self.cfg.source), self.cfg.lanes_path,
                s.as_dict(), self.cfg.clock_start)
            self._publish(status="running", session_id=recorder.session_id,
                          message="En cours", lane_names={l.lane_id: l.name for l in layout.lanes})
            history = TrackHistory()
            wall0 = time.monotonic()
            t_first = None
            last_publish = 0.0
            n = 0
            fps_t0, fps_n, fps = time.monotonic(), 0, 0.0

            for t, image, tracks in frames:
                if self._stop.is_set():
                    break
                self._apply_commands(t, sim)
                result = self.analytics.update(t, tracks)
                recorder.write(result)
                for a in result.alerts:
                    if a.kind != "level":
                        self._alerts.appendleft({"heure": recorder.wall(a.time_s)[11:],
                                                 "type": a.kind, "message": a.message})
                history.update(t, tracks)
                last_t, n = t, n + 1
                fps_n += 1
                if time.monotonic() - fps_t0 >= 1.0:
                    fps = fps_n / (time.monotonic() - fps_t0)
                    fps_t0, fps_n = time.monotonic(), 0

                # Rythme : temps de la source = temps réel x vitesse (fichier, simulation).
                if t_first is None:
                    t_first = t
                if self.cfg.kind != "camera" and self.cfg.speed > 0:
                    ahead = (t - t_first) / self.cfg.speed - (time.monotonic() - wall0)
                    if ahead > 0:
                        time.sleep(min(ahead, 0.5))

                # Publication de l'image au plus ~8 fois par seconde (coût de l'encodage).
                if time.monotonic() - last_publish >= 0.12:
                    last_publish = time.monotonic()
                    img = self._render(image, layout, tracks, history, result)
                    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    self._publish(
                        t=t, wall=recorder.wall(t), frame=jpg.tobytes() if ok else None,
                        estimates={k: vars(e).copy() for k, e in result.estimates.items()},
                        levels={k: getattr(v, "name", str(v)) for k, v in result.levels.items()},
                        store_level=result.store_level, open_lanes=dict(result.open_lanes),
                        banner=self.analytics.alerts.banner_message(),
                        pending=None if self.analytics.alerts.pending is None
                        else vars(self.analytics.alerts.pending).copy(),
                        cooldown_s=max(0.0, self.analytics.alerts.cooldown_until - t),
                        fps=fps, frames=n)
            self._publish(status="finished", message="Terminé")
        except Exception as exc:  # affiché dans l'interface
            self._publish(status="error", message=f"{type(exc).__name__}: {exc}",
                          trace=traceback.format_exc())
        finally:
            if recorder is not None:
                recorder.close(last_t)

    def _apply_commands(self, t: float, sim) -> None:
        while True:
            try:
                action, arg = self._commands.get_nowait()
            except queue.Empty:
                return
            a = self.analytics
            if action == "confirm":
                a.confirm_open(t, arg)
                if sim is not None:
                    sim.open_lane(t, arg)
            elif action == "close":
                a.close_lane(t, arg)
                if sim is not None:
                    sim.close_lane(t, arg)
            elif action == "dismiss":
                a.dismiss(t)
            elif action == "rule":
                name, value = arg
                setattr(a.alerts.rules, name, value)

    # ----------------------------------------------------------------- sources
    def _open_source(self):
        """Renvoie (itérateur de (t, image, tracks), zones, simulateur ou None)."""
        if self.cfg.kind == "simulation":
            from queue_monitor.sim import QueueSimulator, sim_layout
            from queue_monitor.sim.simulator import HEIGHT, frame_width
            cfg = self.cfg.sim_config
            sim = QueueSimulator(cfg)
            layout = sim_layout(cfg.n_lanes, cfg.open_lanes)
            size = (HEIGHT, frame_width(cfg.n_lanes), 3)

            def gen():
                for t, tracks in sim.frames():
                    yield t, np.full(size, 235, np.uint8), tracks
            return gen(), layout, sim

        from queue_monitor.detection import PersonDetector
        from queue_monitor.tracking import PersonTracker
        from queue_monitor.video import VideoSource
        s = self.cfg.settings
        self._publish(message="Chargement du modèle YOLO...")
        source = VideoSource(self.cfg.source, stride=s.vid_stride)
        if not self.cfg.lanes_path:
            raise ValueError("Choisissez un fichier de zones (config/lanes_*.yaml)")
        layout = load_lanes(self.cfg.lanes_path).scaled_to(source.width, source.height)
        tracker = PersonTracker(PersonDetector(s.model), s.tracker_config)
        privacy = self.cfg.privacy or s.privacy

        def gen():
            try:
                for frame in source:
                    tracks = tracker.update(frame.image)
                    blur_heads(frame.image, [t.box for t in tracks], privacy)
                    yield frame.timestamp, frame.image, tracks
            finally:
                source.release()
        return gen(), layout, None

    def _render(self, image, layout, tracks, history, result) -> np.ndarray:
        q = result.queue
        draw_lanes(image, layout, levels=result.levels)
        draw_tracks(image, tracks, history, self.cfg.settings.trail_length,
                    status={i: st.value for i, st in q.status.items()})
        draw_lane_counts(image, layout, q.counts, q.smoothed, result.estimates)
        draw_alert_banner(image, result.store_level, self.analytics.alerts.banner_message())
        h, w = image.shape[:2]
        if w > self.cfg.max_width:
            k = self.cfg.max_width / w
            image = cv2.resize(image, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
        return image


def with_overrides(settings: Settings, **alert_overrides) -> Settings:
    """Copie des réglages avec des seuils d'alerte modifiés (interface)."""
    s = replace(settings)
    s.alerts = replace(settings.alerts, **alert_overrides)
    return s


def list_videos() -> list[str]:
    root = PROJECT_ROOT / "data" / "videos"
    exts = {".mp4", ".avi", ".mov", ".mkv"}
    return sorted(str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")
                  for p in root.rglob("*") if p.suffix.lower() in exts) if root.exists() else []


def list_lane_files() -> list[str]:
    return sorted(f"config/{p.name}" for p in resolve_path("config").glob("lanes*.yaml"))
