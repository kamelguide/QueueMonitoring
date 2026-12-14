"""Écriture des résultats des phases 2-4 : comptages, événements, estimations, alertes."""

from __future__ import annotations

import csv
from pathlib import Path


class QueueRecorder:
    """queue_counts.csv (chaque image), events.csv, lane_metrics.csv (toutes les `period_s`)."""

    def __init__(self, out_dir: Path, period_s: float = 1.0):
        self.period_s = period_s
        self._files = {name: open(out_dir / name, "w", newline="", encoding="utf-8")
                       for name in ("queue_counts.csv", "events.csv", "lane_metrics.csv",
                                    "alerts.csv")}
        self._counts = csv.writer(self._files["queue_counts.csv"])
        self._events = csv.writer(self._files["events.csv"])
        self._metrics = csv.writer(self._files["lane_metrics.csv"])
        self._alerts = csv.writer(self._files["alerts.csv"])
        self._alerts.writerow(["time_s", "kind", "lane_id", "target_lane", "level", "message",
                               "reason"])
        self.alert_totals: dict[str, int] = {}
        self._counts.writerow(["time_s", "lane_id", "members", "L"])
        self._events.writerow(["time_s", "event", "track_id", "lane_id", "entered_at", "wait_s",
                               "detail", "joined_at"])
        self._metrics.writerow(["time_s", "lane_id", "members", "L", "in_service", "mu_per_min",
                                "prior_weight", "n_served_window", "busy_min_window", "W_hat_s",
                                "oldest_wait_s"])
        self._next_metrics_t: float | None = None
        self.event_totals: dict[str, int] = {}
        self.max_L: dict[int, float] = {}
        self.served_waits: dict[int, list[float]] = {}
        self.last_estimates = {}

    def write(self, result) -> None:
        """`result` : AnalyticsResult (pipeline) ou FrameResult (phase 2 seule)."""
        q = getattr(result, "queue", result)
        estimates = getattr(result, "estimates", None)
        for lane_id, n in q.counts.items():
            L = q.smoothed[lane_id]
            self._counts.writerow([f"{q.timestamp:.3f}", lane_id, n, f"{L:g}"])
            self.max_L[lane_id] = max(self.max_L.get(lane_id, 0.0), L)
        for e in q.events:
            self._events.writerow([
                f"{e.time_s:.3f}", e.kind, e.track_id, _fmt(e.lane_id), _fmt(e.entered_at, 3),
                _fmt(e.wait_s, 2), e.detail, _fmt(e.joined_at, 3),
            ])
            self.event_totals[e.kind] = self.event_totals.get(e.kind, 0) + 1
            if e.kind == "served" and e.wait_s is not None:
                self.served_waits.setdefault(e.lane_id, []).append(e.wait_s)
        for a in getattr(result, "alerts", None) or []:
            self._alerts.writerow([f"{a.time_s:.3f}", a.kind, _fmt(a.lane_id), _fmt(a.target_lane),
                                   a.level, a.message, a.reason])
            key = a.kind if a.kind != "level" else f"level_{a.level}"
            self.alert_totals[key] = self.alert_totals.get(key, 0) + 1
        if estimates:
            self.last_estimates = estimates
            if self._next_metrics_t is None or q.timestamp >= self._next_metrics_t:
                self._next_metrics_t = q.timestamp + self.period_s
                for k, est in estimates.items():
                    self._metrics.writerow([
                        f"{q.timestamp:.3f}", k, est.members, f"{est.L:g}", est.in_service,
                        f"{est.mu_per_min:.4f}", f"{est.prior_weight:.3f}", est.n_served_window,
                        f"{est.busy_min_window:.3f}", f"{est.W_hat_s:.1f}",
                        _fmt(est.oldest_wait_s, 1),
                    ])

    def summary(self) -> dict:
        out = {"events": dict(sorted(self.event_totals.items())),
               "max_L_per_lane": {str(k): v for k, v in sorted(self.max_L.items())}}
        if self.served_waits:
            out["measured_wait_s"] = {
                str(k): {"n": len(w), "mean": round(sum(w) / len(w), 1), "max": round(max(w), 1)}
                for k, w in sorted(self.served_waits.items())}
        if self.alert_totals:
            out["alerts"] = dict(sorted(self.alert_totals.items()))
        if self.last_estimates:
            out["final_mu_per_min"] = {str(k): round(e.mu_per_min, 3)
                                       for k, e in sorted(self.last_estimates.items())}
        return out

    def close(self) -> None:
        for f in self._files.values():
            f.close()


def _fmt(value, digits: int | None = None) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}" if digits is not None else str(value)
