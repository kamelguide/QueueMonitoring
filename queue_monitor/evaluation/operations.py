"""Évaluation opérationnelle : files, attentes, débit de service et alertes vs vérité terrain.

Vérité terrain (niveau 3 d'annotation), events_gt.csv — un client par ligne :
    customer, lane_id, t_enter_queue, t_service_start, t_leave, outcome
    outcome = served     arrivé en caisse
              abandon    sorti de la file sans passer en caisse
              unfinished encore dans la file à la fin de la vidéo
    t_enter_queue vide = déjà dans la file au début de la vidéo (attente inconnue) ;
    t_service_start vide pour abandon / unfinished ; t_leave = sortie de caisse (served) ou de
    la file (abandon). Temps en secondes depuis le début de la vidéo.
Les ouvertures / fermetures réelles de caisses sont dans lanes_gt.csv (voir replay.py).

Mêmes définitions que l'évaluation sur simulation (sim/evaluate.py) :
  vraie longueur L*(t)   clients entrés dans la file et pas encore en caisse (ni partis)
  vraie attente          t_service_start - t_enter_queue
  situation critique     médiane 15 s de L* >= critical_L, ou le prochain client qui entre
                         (dans les 2 min) attendra >= critical_wait_s
"""

from __future__ import annotations

import bisect
import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import numpy as np
from scipy.optimize import linear_sum_assignment

from queue_monitor.alerts import AlertRules

ALERT_KINDS = ("open_lane", "rebalance", "escalate")
EVENTS_GT_COLUMNS = ["customer", "lane_id", "t_enter_queue", "t_service_start", "t_leave",
                     "outcome"]


@dataclass
class GtCustomer:
    customer: str
    lane_id: int
    t_enter_queue: float | None            # None : déjà en file au début de la vidéo
    t_service_start: float | None = None
    t_leave: float | None = None
    outcome: str = "served"

    @property
    def wait_s(self) -> float | None:
        if (self.outcome != "served" or self.t_service_start is None
                or self.t_enter_queue is None):
            return None
        return self.t_service_start - self.t_enter_queue

    @property
    def queue_exit(self) -> float | None:
        """Fin de présence dans la file (début de service, départ si abandon, None si encore
        en file à la fin)."""
        if self.outcome == "served":
            return self.t_service_start
        return self.t_leave if self.outcome == "abandon" else None


def _num(v: str) -> float | None:
    v = (v or "").strip()
    return float(v) if v else None


def load_events_gt(path: str | Path) -> list[GtCustomer]:
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        c = GtCustomer(r["customer"], int(r["lane_id"]), _num(r.get("t_enter_queue")),
                       _num(r.get("t_service_start")), _num(r.get("t_leave")),
                       (r.get("outcome") or "served").strip())
        if c.outcome not in ("served", "abandon", "unfinished"):
            raise ValueError(f"{path} : outcome inconnu {c.outcome!r} (client {c.customer})")
        if c.outcome == "served" and c.t_service_start is None:
            raise ValueError(f"{path} : client {c.customer} servi sans t_service_start")
        out.append(c)
    return out


def save_events_gt(customers: list[GtCustomer], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(EVENTS_GT_COLUMNS)
        for c in customers:
            w.writerow([c.customer, c.lane_id,
                        "" if c.t_enter_queue is None else f"{c.t_enter_queue:.2f}",
                        "" if c.t_service_start is None else f"{c.t_service_start:.2f}",
                        "" if c.t_leave is None else f"{c.t_leave:.2f}", c.outcome])


def from_simulation(sim) -> list[GtCustomer]:
    """Vérité terrain de la simulation au format events_gt (pour valider l'outil)."""
    out = []
    for c in sim.truth:
        if c.entered_queue is None:          # pas encore arrivé dans la zone de file
            continue
        if c.entered_cashier is None:        # encore en file à la fin
            out.append(GtCustomer(str(c.index), c.lane, c.entered_queue, outcome="unfinished"))
        else:
            out.append(GtCustomer(str(c.index), c.lane, c.entered_queue, c.entered_cashier,
                                  c.left_cashier, "served"))
    return out


# --------------------------------------------------------------------------- vérité dérivée
def true_lengths(gt: list[GtCustomer], times, lanes) -> dict[int, np.ndarray]:
    """L*(t) par caisse, aux instants `times`."""
    t = np.asarray(times, dtype=float)
    out = {}
    for k in lanes:
        n = np.zeros(len(t))
        for c in gt:
            if c.lane_id != k:
                continue
            start = c.t_enter_queue if c.t_enter_queue is not None else -np.inf
            end = c.queue_exit if c.queue_exit is not None else np.inf
            n += (t >= start) & (t < end)
        out[k] = n
    return out


def critical_truth(times, true_len: dict[int, np.ndarray],
                   entries: dict[int, list[tuple[float, float]]], rules: AlertRules,
                   window_s: float = 15.0, lookahead_s: float = 120.0) -> dict[int, np.ndarray]:
    """« File réellement critique », par caisse et par instant.

    entries[k] : (instant d'entrée dans la file, vraie attente) des clients servis de la caisse k.
    """
    t_arr = np.asarray(times, dtype=float)
    out = {}
    step = float(np.median(np.diff(t_arr))) if len(t_arr) > 1 else 1.0
    n_win = max(1, int(round(window_s / step)))
    for k, lengths in true_len.items():
        med = np.array([np.median(lengths[max(0, i - n_win + 1):i + 1])
                        for i in range(len(lengths))])
        crit = med >= rules.critical_L
        ent = sorted(entries.get(k, []))
        e_t = [e[0] for e in ent]
        for i, t in enumerate(t_arr):
            j = bisect.bisect_left(e_t, t)
            if j < len(ent) and ent[j][0] - t <= lookahead_s and ent[j][1] >= rules.critical_wait_s:
                crit[i] = True
        out[k] = crit
    return out


def episodes(times, flags, merge_gap_s: float = 60.0, min_len_s: float = 30.0):
    """Regroupe les instants critiques en épisodes (trous < 60 s fusionnés, durée >= 30 s)."""
    eps, start, last = [], None, None
    for t, f in zip(times, flags):
        if f:
            if start is None:
                start = t
            elif t - last > merge_gap_s:
                eps.append((start, last))
                start = t
            last = t
    if start is not None:
        eps.append((start, last))
    return [(s, e) for s, e in eps if e - s >= min_len_s]


def score_alerts(times, crit: dict[int, np.ndarray], alerting, alerts, duration_s: float,
                 before_s: float = 120.0, after_s: float = 60.0) -> dict:
    """Précision : une demande (open_lane / rebalance / escalate) est juste si une vraie situation
    critique existe entre 2 min avant et 1 min après. Rappel : un épisode critique réel est couvert
    si le magasin est en état d'alerte ou d'action (demande en cours, escalade, ou grâce après une
    ouverture) à un moment de l'épisode. Délai : début de l'épisode -> première demande."""
    t_arr = np.asarray(times, dtype=float)
    any_crit = (np.any(np.vstack(list(crit.values())), axis=0) if crit
                else np.zeros(len(t_arr), bool))
    eps = episodes(times, any_crit)
    requests = [a for a in alerts if a.kind in ALERT_KINDS]
    tp = 0
    for a in requests:
        window = (t_arr >= a.time_s - before_s) & (t_arr <= a.time_s + after_s)
        tp += bool(any_crit[window].any())
    covered, delays = 0, []
    alert_t = [a.time_s for a in requests]
    alerting = np.asarray(alerting, dtype=bool)
    for s, e in eps:
        window = (t_arr >= s - before_s) & (t_arr <= e)
        if alerting[window].any():
            covered += 1
            first = [t for t in alert_t if s - before_s <= t <= e]
            if first:
                delays.append(first[0] - s)
    hours = max(duration_s, 1e-9) / 3600.0
    return {
        "true_critical_episodes": len(eps),
        "covered_episodes": covered,
        "recall": round(covered / len(eps), 3) if eps else None,
        "requests": len(requests),
        "precision": round(tp / len(requests), 3) if requests else None,
        "false_requests_per_hour": round((len(requests) - tp) / hours, 2),
        "median_delay_s": round(median(delays), 1) if delays else None,
        "reminders": sum(a.kind == "remind" for a in alerts),
        "by_kind": {k: sum(a.kind == k for a in alerts) for k in sorted({a.kind for a in alerts})},
    }


# --------------------------------------------------------------------------- appariements
def match_times(pred: list[float], truth: list[float], tol_s: float) -> list[tuple[int, int]]:
    """Appariement un-à-un (hongrois) minimisant |Δt|, avec |Δt| <= tol_s."""
    if not pred or not truth:
        return []
    cost = np.abs(np.asarray(pred)[:, None] - np.asarray(truth)[None])
    big = 1e6
    rows, cols = linear_sum_assignment(np.where(cost <= tol_s, cost, big))
    return [(int(r), int(c)) for r, c in zip(rows, cols) if cost[r, c] <= tol_s]


def _stats(errors) -> dict:
    e = np.asarray(errors, dtype=float)
    if e.size == 0:
        return {"n": 0}
    return {"n": int(e.size), "mae_s": round(float(np.abs(e).mean()), 1),
            "bias_s": round(float(e.mean()), 1)}


def _busy_rate(gt: list[GtCustomer], lane: int) -> float | None:
    """Vrai débit de service (clients/min) : servis / temps où la caisse sert quelqu'un."""
    spans = sorted((c.t_service_start, c.t_leave) for c in gt
                   if c.lane_id == lane and c.outcome == "served" and c.t_leave is not None)
    if not spans:
        return None
    busy, cur_s, cur_e = 0.0, *spans[0]
    for s, e in spans[1:]:
        if s > cur_e:
            busy += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    busy += cur_e - cur_s
    return 60.0 * len(spans) / busy if busy > 0 else None


# --------------------------------------------------------------------------- évaluation
def evaluate_operations(gt: list[GtCustomer], out, rules: AlertRules, duration_s: float,
                        warmup_s: float = 0.0, served_tol_s: float = 3.0,
                        abandon_tol_s: float = 10.0) -> dict:
    """`out` : ReplayOutput (replay.py). warmup_s : début ignoré pour μ̂ et Ŵ."""
    lanes = sorted(out.L)
    times = np.asarray(out.times)
    after = times >= warmup_s
    true_len = true_lengths(gt, times, lanes)

    # --- comptage ------------------------------------------------------------------
    count = {}
    for k in lanes:
        count[str(k)] = {
            "members_mae": round(float(np.abs(np.array(out.members[k]) - true_len[k]).mean()), 3),
            "L_median_mae": round(float(np.abs(np.array(out.L[k]) - true_len[k]).mean()), 3),
            "true_len_mean": round(float(true_len[k].mean()), 3),
            "true_len_max": int(true_len[k].max()) if len(times) else 0,
        }

    # --- clients servis : détection + attente mesurée ------------------------------
    served_err, n_pred, n_true, n_match = [], 0, 0, 0
    for k in lanes:
        pred = [e for e in out.events if e.kind == "served" and e.lane_id == k
                and e.wait_s is not None]
        truth = [c for c in gt if c.lane_id == k and c.outcome == "served"
                 and c.t_service_start <= times[-1]]
        pairs = match_times([e.entered_at + e.wait_s for e in pred],
                            [c.t_service_start for c in truth], served_tol_s)
        served_err += [pred[i].wait_s - truth[j].wait_s for i, j in pairs
                       if truth[j].wait_s is not None]
        n_pred, n_true, n_match = n_pred + len(pred), n_true + len(truth), n_match + len(pairs)

    # --- abandons ---------------------------------------------------------------------
    ab_pred = [e for e in out.events if e.kind == "abandon"]
    ab_true = [c for c in gt if c.outcome == "abandon" and c.t_leave is not None]
    ab_match = 0
    for k in lanes:
        p = [e.time_s for e in ab_pred if e.lane_id == k]
        tr = [c.t_leave for c in ab_true if c.lane_id == k]
        ab_match += len(match_times(p, tr, abandon_tol_s))

    # --- attente prédite à l'entrée vs vraie attente ---------------------------------
    scored = [c for c in gt if c.wait_s is not None and c.t_enter_queue >= warmup_s
              and c.t_enter_queue <= times[-1]]
    mean_wait = float(np.mean([c.wait_s for c in scored])) if scored else 0.0
    pred_err, base_err = [], []
    for c in scored:
        i = max(bisect.bisect_right(out.times, c.t_enter_queue) - 1, 0)
        pred_err.append(out.W[c.lane_id][i] - c.wait_s)
        base_err.append(mean_wait - c.wait_s)

    # --- débit de service ---------------------------------------------------------------
    mu = {}
    for k in lanes:
        est = np.asarray(out.mu[k])
        true_mu = _busy_rate(gt, k)
        mu[str(k)] = {"true": round(true_mu, 3) if true_mu else None,
                      "estimated_mean": round(float(est[after].mean()), 3) if after.any()
                      else None}
        if true_mu and after.any():
            mu[str(k)]["relative_error_mean"] = round(float(np.abs(est[after] / true_mu - 1)
                                                            .mean()), 3)

    # --- alertes ----------------------------------------------------------------------
    entries = {k: [(c.t_enter_queue, c.wait_s) for c in gt
                   if c.lane_id == k and c.wait_s is not None] for k in lanes}
    crit = critical_truth(times, true_len, entries, rules)

    return {
        "customers": {"served_truth": n_true, "served_detected": n_pred, "served_matched": n_match,
                      "served_recall": round(n_match / n_true, 3) if n_true else None,
                      "served_precision": round(n_match / n_pred, 3) if n_pred else None,
                      "abandon_truth": len(ab_true), "abandon_detected": len(ab_pred),
                      "abandon_matched": ab_match},
        "count_error": count,
        "measured_wait_error": _stats(served_err),
        "predicted_wait_error": {"W_hat": _stats(pred_err), "baseline_constant_mean":
                                 _stats(base_err)},
        "mu_per_min": mu,
        "little": out.little,
        "alerts": score_alerts(times, crit, out.alerting, out.alerts, duration_s),
    }
