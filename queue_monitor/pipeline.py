"""Chaîne d'analyse après le suivi : file (phase 2) -> estimation (phase 3) -> alertes (phase 4).

Utilisée à l'identique en direct (run_tracking.py), en rejeu (replay_queue.py) et en
simulation (simulate_queue.py) : les mêmes règles produisent les mêmes résultats.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from queue_monitor.alerts import Alert, AlertManager, AlertRules
from queue_monitor.estimation import EstimationSettings, LaneEstimate, LittleCheck, WaitEstimator
from queue_monitor.queue import FrameResult, QueueEngine, QueueRules
from queue_monitor.queue.engine import Status
from queue_monitor.tracking.track import Track
from queue_monitor.zones.lanes import LaneLayout


@dataclass
class AnalyticsResult:
    queue: FrameResult
    estimates: dict[int, LaneEstimate]
    alerts: list[Alert] = field(default_factory=list)
    levels: dict = field(default_factory=dict)      # niveau par caisse (Level)
    store_level: str = "NORMAL"
    open_lanes: dict[int, bool] = field(default_factory=dict)


class QueueAnalytics:
    def __init__(self, layout: LaneLayout, rules: QueueRules | None = None,
                 estimation: EstimationSettings | None = None,
                 alert_rules: AlertRules | None = None):
        self.layout = layout
        lane_ids = [lane.lane_id for lane in layout.lanes]
        self.engine = QueueEngine(layout, rules)
        self.estimator = WaitEstimator(lane_ids, estimation)
        self.little = LittleCheck(lane_ids)
        self.alerts = AlertManager({lane.lane_id: (lane.name, lane.is_open)
                                    for lane in layout.lanes}, alert_rules)

    def update(self, timestamp: float, tracks: list[Track],
               exclude: set[int] | None = None) -> AnalyticsResult:
        """`exclude` (phase 7) : pistes reconnues comme employés, retirées des règles de file."""
        if exclude:
            tracks = [t for t in tracks if t.track_id not in exclude]
        q = self.engine.update(timestamp, tracks)
        for tid in exclude or ():
            q.status[tid] = Status.EMPLOYEE
        estimates = self.estimator.update(q)
        self.little.update(timestamp, q.counts, q.events)
        alerts = self.alerts.update(timestamp, estimates)
        # La caisse ouverte par l'employé apparaît comme ouverte à l'affichage.
        for lane in self.layout.lanes:
            lane.is_open = self.alerts.open[lane.lane_id]
        return AnalyticsResult(q, estimates, alerts, self.alerts.levels(),
                               self.alerts.store_level(), dict(self.alerts.open))

    # Actions de l'employé (interface) : prises en compte à la prochaine image.
    def confirm_open(self, timestamp: float, lane_id: int) -> None:
        self.alerts.confirm_open(timestamp, lane_id)

    def dismiss(self, timestamp: float) -> None:
        self.alerts.dismiss(timestamp)

    def close_lane(self, timestamp: float, lane_id: int) -> None:
        self.alerts.close_lane(timestamp, lane_id)
