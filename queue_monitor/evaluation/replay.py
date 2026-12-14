"""Rejeu des phases 2-4 (file, estimation, alertes) sur des pistes déjà calculées.

Le suivi (YOLO + ByteTrack) est lent ; les règles sont rapides. On suit donc chaque vidéo une
seule fois (tracks.csv), puis on rejoue les règles autant de fois que nécessaire pour régler
les seuils sur la validation.

Les ouvertures / fermetures RÉELLES de caisses (annotées dans lanes_gt.csv) sont rejouées comme
des confirmations de l'employé : le système sait qu'une caisse a ouvert, comme en magasin.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import pandas as pd

from queue_monitor.pipeline import QueueAnalytics
from queue_monitor.tracking.track import Track


@dataclass
class LaneAction:
    time_s: float
    action: str          # "open" | "close"
    lane_id: int


def load_lane_actions(path: str | Path | None) -> list[LaneAction]:
    """lanes_gt.csv : time_s, action (open/close), lane_id."""
    if path is None or not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return sorted((LaneAction(float(r["time_s"]), r["action"].strip(), int(r["lane_id"]))
                       for r in csv.DictReader(f)), key=lambda a: a.time_s)


def frames_from_tracks_csv(tracks_csv: str | Path, fps: float, stride: int = 1
                           ) -> Iterable[tuple[float, list[Track]]]:
    """Toutes les images traitées, y compris celles sans personne (absentes du CSV)."""
    df = pd.read_csv(tracks_csv)
    by_frame: dict[int, list[Track]] = {}
    for r in df.itertuples():
        by_frame.setdefault(int(r.frame), []).append(
            Track(int(r.track_id), (r.x1, r.y1, r.x2, r.y2), float(r.conf),
                  cut_bottom=bool(getattr(r, "cut_bottom", 0))))
    last = max(by_frame, default=-1)
    for i in range(0, last + 1, stride):
        yield i / fps, by_frame.get(i, [])


@dataclass
class ReplayOutput:
    times: list[float] = field(default_factory=list)
    # par caisse : séries alignées sur `times`
    members: dict[int, list[int]] = field(default_factory=dict)
    L: dict[int, list[float]] = field(default_factory=dict)
    in_service: dict[int, list[int]] = field(default_factory=dict)
    mu: dict[int, list[float]] = field(default_factory=dict)
    W: dict[int, list[float]] = field(default_factory=dict)
    alerting: list[bool] = field(default_factory=list)
    events: list = field(default_factory=list)      # QueueEvent
    alerts: list = field(default_factory=list)      # Alert
    little: dict = field(default_factory=dict)


def replay_analytics(frames: Iterable[tuple[float, list[Track]]], analytics: QueueAnalytics,
                     lane_actions: list[LaneAction] | None = None, recorder=None
                     ) -> ReplayOutput:
    """Passe chaque image dans le pipeline et garde tout ce qu'il faut pour l'évaluation."""
    out = ReplayOutput()
    lanes = [lane.lane_id for lane in analytics.layout.lanes]
    for series in (out.members, out.L, out.in_service, out.mu, out.W):
        series.update({k: [] for k in lanes})
    pending = list(lane_actions or [])
    for t, tracks in frames:
        while pending and pending[0].time_s <= t:
            act = pending.pop(0)
            is_open = analytics.alerts.open.get(act.lane_id)
            if act.action == "open" and is_open is False:
                analytics.confirm_open(act.time_s, act.lane_id)
            elif act.action == "close" and is_open:
                analytics.close_lane(act.time_s, act.lane_id)
        res = analytics.update(t, tracks)
        out.times.append(t)
        for k in lanes:
            e = res.estimates[k]
            out.members[k].append(e.members)
            out.L[k].append(e.L)
            out.in_service[k].append(e.in_service)
            out.mu[k].append(e.mu_per_min)
            out.W[k].append(e.W_hat_s)
        mgr = analytics.alerts
        out.alerting.append(mgr.pending is not None or mgr._escalated
                            or t < mgr.cooldown_until)
        out.events += res.queue.events
        out.alerts += res.alerts
        if recorder is not None:
            recorder.write(res)
    out.little = analytics.little.report()
    return out
