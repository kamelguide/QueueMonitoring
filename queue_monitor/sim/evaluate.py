"""Évaluation des phases 2-4 sur simulation : sorties du pipeline vs vérité terrain."""

from __future__ import annotations

import bisect

import numpy as np

from queue_monitor.alerts import AlertRules
from queue_monitor.estimation import EstimationSettings
from queue_monitor.evaluation.operations import ALERT_KINDS, critical_truth, score_alerts
from queue_monitor.pipeline import QueueAnalytics
from queue_monitor.queue import QueueRules
from queue_monitor.sim.simulator import QueueSimulator, SimConfig, sim_layout

__all__ = ["ALERT_KINDS", "run_and_evaluate"]


def run_and_evaluate(cfg: SimConfig, rules: QueueRules | None = None,
                     estimation: EstimationSettings | None = None,
                     alert_rules: AlertRules | None = None,
                     warmup_s: float = 600.0, recorder=None, on_frame=None,
                     employee_delay_s: float | None = None, make_filter=None) -> dict:
    """Simule, applique le pipeline, compare à la vérité terrain.

    warmup_s          début ignoré pour μ̂ et Ŵ (le temps que la fenêtre de 10 min se remplisse)
    employee_delay_s  None : personne ne répond aux alertes. Sinon un employé simulé confirme
                      chaque demande « ouvrez la caisse X » après ce délai, et la caisse X
                      s'ouvre réellement dans la simulation (boucle fermée).
    make_filter       phase 7 : fonction (sim) -> EmployeeFilter ; les pistes reconnues comme
                      employés sont exclues des files.
    """
    alert_rules = alert_rules or AlertRules()
    sim = QueueSimulator(cfg)
    analytics = QueueAnalytics(sim_layout(cfg.n_lanes, cfg.open_lanes), rules, estimation,
                               alert_rules)
    lanes = list(range(1, cfg.n_lanes + 1))
    times = []
    series = {k: {"members": [], "L": [], "in_service": [], "mu": []} for k in lanes}
    alerting = []          # le magasin est-il en état d'alerte / d'action à cet instant ?
    served, alerts = [], []
    to_confirm: list[tuple[float, int]] = []
    emp_filter = make_filter(sim) if make_filter else None
    excluded_ids: set[int] = set()
    joined_ids: set[int] = set()

    for t, tracks in sim.frames():
        while to_confirm and to_confirm[0][0] <= t:   # employé simulé
            _, lane = to_confirm.pop(0)
            if not analytics.alerts.open[lane]:
                analytics.confirm_open(t, lane)
                sim.open_lane(t, lane)
        exclude = emp_filter.update(None, tracks) if emp_filter else None
        excluded_ids |= exclude or set()
        res = analytics.update(t, tracks, exclude)
        joined_ids |= {e.track_id for e in res.queue.events if e.kind == "join"}
        times.append(t)
        for k in lanes:
            e = res.estimates[k]
            s = series[k]
            s["members"].append(e.members)
            s["L"].append(e.L)
            s["in_service"].append(e.in_service)
            s["mu"].append(e.mu_per_min)
        mgr = analytics.alerts
        alerting.append(mgr.pending is not None or mgr._escalated or t < mgr.cooldown_until)
        served += [(e.track_id, e.wait_s) for e in res.queue.events if e.kind == "served"]
        for a in res.alerts:
            alerts.append(a)
            if a.kind == "open_lane" and employee_delay_s is not None:
                to_confirm.append((t + employee_delay_s, a.target_lane))
        if recorder is not None:
            recorder.write(res)
        if on_frame is not None:
            on_frame(t, tracks, res)

    times_a = np.array(times)
    after = times_a >= warmup_s

    # --- Attente mesurée (événements served) vs vraie attente -------------------------
    owner = {tid: c for c in sim.truth for tid in c.track_ids}
    done = [c for c in sim.truth if c.wait_s is not None]
    measured_err, matched = [], set()
    for tid, wait in served:
        c = owner.get(tid)
        if c is None or c.wait_s is None or c.index in matched:
            continue
        matched.add(c.index)
        measured_err.append(wait - c.wait_s)

    # --- Attente prédite à l'arrivée vs vraie attente ---------------------------------
    def predicted_at(lane: int, t_query: float, with_service: bool) -> float:
        s = series[lane]
        i = max(bisect.bisect_right(times, t_query) - 1, 0)
        ahead = s["L"][i] + (min(s["in_service"][i], 1) if with_service else 0)
        return 60.0 * ahead / s["mu"][i]

    # Référence naïve : toujours prédire l'attente moyenne (connue a posteriori = avantage
    # injuste pour la référence). Un bon estimateur doit faire mieux en suivant la charge.
    scored = [c for c in done if c.entered_queue >= warmup_s]
    mean_wait = float(np.mean([c.wait_s for c in scored])) if scored else 0.0
    pred = {"slide_L_over_mu": [], "L_plus_service_over_mu": [], "baseline_constant_mean": []}
    for c in scored:
        pred["slide_L_over_mu"].append(predicted_at(c.lane, c.entered_queue, False) - c.wait_s)
        pred["L_plus_service_over_mu"].append(
            predicted_at(c.lane, c.entered_queue, True) - c.wait_s)
        pred["baseline_constant_mean"].append(mean_wait - c.wait_s)

    # --- Comptage vs vraie longueur de file (caisse 1) ---------------------------------
    true_len = {k: np.array([d[k] for _, d in sim.true_queue_len], dtype=float) for k in lanes}
    mu1 = np.array(series[1]["mu"])

    def stats(errors) -> dict:
        e = np.asarray(errors, dtype=float)
        if e.size == 0:
            return {"n": 0}
        return {"n": int(e.size), "mae_s": round(float(np.abs(e).mean()), 1),
                "bias_s": round(float(e.mean()), 1)}

    true_waits = [c.wait_s for c in done]
    return {
        "config": {k: v for k, v in vars(cfg).items()},
        "customers": {"arrived": len(sim.truth), "served_truth": len(done),
                      "served_detected": len(matched),
                      "detection_rate": round(len(matched) / len(done), 3) if done else None,
                      "true_wait_mean_s": round(float(np.mean(true_waits)), 1) if done else None},
        "mu_per_min": {"true": round(cfg.true_mu_per_min, 3),
                       "estimated_mean_after_warmup": round(float(mu1[after].mean()), 3)
                       if after.any() else None,
                       "estimated_final": round(float(mu1[-1]), 3),
                       "relative_error_mean": round(float(np.abs(mu1[after] / cfg.true_mu_per_min
                                                                 - 1).mean()), 3)
                       if after.any() else None},
        "measured_wait_error": stats(measured_err),
        "predicted_wait_error": {k: stats(v) for k, v in pred.items()},
        "count_error": {
            "members_mae": round(float(np.abs(np.array(series[1]["members"])
                                              - true_len[1]).mean()), 3),
            "L_median_mae": round(float(np.abs(np.array(series[1]["L"])
                                               - true_len[1]).mean()), 3),
            "true_len_mean": round(float(true_len[1].mean()), 3),
        },
        "little": analytics.little.report().get("1"),
        "alerts": _evaluate_alerts(sim, alert_rules, times, true_len, alerting, alerts,
                                   cfg.duration_s),
        "service": _service_quality(sim, cfg),
        "employees": {
            "visits": len(sim.employee_visits),
            "employee_tracks": sum(k == "employee" for k in sim.track_kind.values()),
            "employee_tracks_joined_queue": sum(sim.is_employee_track(i) for i in joined_ids),
            "employee_tracks_excluded": sum(sim.is_employee_track(i) for i in excluded_ids),
            "customer_tracks_excluded": sum(sim.track_kind.get(i) == "customer"
                                            for i in excluded_ids),
        },
        "lane_openings": [(round(t, 1), lane) for t, kind, lane in sim.lane_events
                          if kind == "open"],
    }


def _evaluate_alerts(sim, rules, times, true_len, alerting, alerts, duration_s) -> dict:
    """Mêmes définitions que sur vidéo annotée (evaluation/operations.py)."""
    entries = {k: [(c.entered_queue, c.wait_s) for c in sim.truth
                   if c.lane == k and c.wait_s is not None] for k in true_len}
    crit = critical_truth(times, true_len, entries, rules)
    return score_alerts(times, crit, alerting, alerts, duration_s)


def _service_quality(sim, cfg: SimConfig) -> dict:
    """Qualité de service vécue par les clients (vraie attente)."""
    waits = [c.wait_s for c in sim.truth if c.wait_s is not None]
    out = {"wait_mean_s": round(float(np.mean(waits)), 1) if waits else None,
           "wait_max_s": round(float(np.max(waits)), 1) if waits else None,
           "share_over_5min": round(float(np.mean(np.array(waits) >= 300)), 3) if waits else None}
    if cfg.rush:
        start, end, _ = cfg.rush
        rush = [c.wait_s for c in sim.truth if c.wait_s is not None
                and start <= c.arrival < end + 1800]
        if rush:
            out["rush_wait_mean_s"] = round(float(np.mean(rush)), 1)
            out["rush_share_over_5min"] = round(float(np.mean(np.array(rush) >= 300)), 3)
    return out
