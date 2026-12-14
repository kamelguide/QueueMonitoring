"""Phase 4 — Niveaux par caisse et décisions d'alerte pour le magasin.

Niveau de chaque caisse ouverte (machine à états avec maintien, anti-bruit) :
  NORMAL    L < 3
  BUSY      L >= 3 pendant 30 s
  CRITICAL  L >= 5 ou W >= 5 min, pendant 10 s
  Descente d'un niveau après 30 s sous le seuil (hystérésis : pas de clignotement).

Décision (une seule demande en cours à la fois) :
  - une caisse ouverte est CRITICAL et pas de période de grâce :
      * une caisse fermée existe  -> "open_lane" : « Ouvrez la caisse X » (attend confirmation)
      * aucune caisse fermée, mais une autre caisse ouverte est peu chargée
                                  -> "rebalance" : « Orientez les clients vers la caisse Y »
      * aucune caisse fermée      -> "escalate" : statut aggravé, SANS consigne impossible
  - pas de confirmation après 2 min -> "remind" (répété toutes les 2 min)
  - la situation se résout seule    -> "resolved" (la demande est retirée)
  - l'employé confirme l'ouverture  -> "confirmed" : la caisse devient ouverte (elle entre dans
    les calculs dès l'image suivante) et aucune nouvelle alerte pendant 5 min
  - l'employé refuse                -> "dismissed" : pas de nouvelle demande pendant 5 min
Les changements de niveau sont aussi journalisés ("level") pour le tableau de bord.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from queue_monitor.alerts.rules import AlertRules


class Level(IntEnum):
    NORMAL = 0
    BUSY = 1
    CRITICAL = 2


@dataclass
class Alert:
    time_s: float
    kind: str                     # level | open_lane | remind | escalate | resolved |
                                  # confirmed | dismissed | closed
    lane_id: int | None           # caisse concernée (source du problème)
    target_lane: int | None = None  # caisse à ouvrir
    level: str = ""
    message: str = ""
    reason: str = ""


class _LaneLevel:
    def __init__(self, rules: AlertRules):
        self.r = rules
        self.level = Level.NORMAL
        self.busy_since: float | None = None
        self.crit_since: float | None = None
        self.calm_since: float | None = None

    def update(self, t: float, L: float, W: float) -> Level:
        r = self.r
        busy = L >= r.busy_L
        crit = L >= r.critical_L or (W >= r.critical_wait_s and L >= r.wait_min_L)
        self.busy_since = (self.busy_since if self.busy_since is not None else t) if busy else None
        self.crit_since = (self.crit_since if self.crit_since is not None else t) if crit else None

        if crit and t - self.crit_since >= r.critical_hold_s:
            target = Level.CRITICAL
        elif busy and t - self.busy_since >= r.busy_hold_s:
            target = Level.BUSY
        else:
            target = Level.NORMAL

        if target > self.level:
            self.level = target
            self.calm_since = None
        elif target < self.level:
            # Condition du niveau actuel plus remplie : on attend calm_hold_s avant de descendre.
            still = crit if self.level == Level.CRITICAL else busy
            if still:
                self.calm_since = None
            else:
                self.calm_since = self.calm_since if self.calm_since is not None else t
                if t - self.calm_since >= r.calm_hold_s:
                    # Descente d'un seul niveau à la fois (CRITICAL -> BUSY -> NORMAL).
                    self.level = Level(max(target, self.level - 1))
                    self.calm_since = None
        else:
            self.calm_since = None
        return self.level


class AlertManager:
    def __init__(self, lanes: dict[int, tuple[str, bool]], rules: AlertRules | None = None):
        """`lanes` : {id: (nom, ouverte)}."""
        self.rules = rules or AlertRules()
        self.names = {k: name for k, (name, _) in lanes.items()}
        self.open = {k: is_open for k, (_, is_open) in lanes.items()}
        self._levels = {k: _LaneLevel(self.rules) for k in lanes}
        self.pending: Alert | None = None
        self._last_notice = 0.0
        self.cooldown_until = float("-inf")
        self._escalated = False
        self._escalate_msg: str | None = None
        self._queued: list[Alert] = []  # alertes issues d'actions (confirmation...) à publier

    # -------------------------------------------------------------- état lisible (UI)
    def levels(self) -> dict[int, Level]:
        return {k: lv.level for k, lv in self._levels.items()}

    def banner_message(self) -> str | None:
        """Message à afficher en continu : demande en cours, ou escalade active."""
        if self.pending is not None:
            return self.pending.message
        return self._escalate_msg if self._escalated else None

    def store_level(self) -> str:
        """Niveau global affiché : NORMAL / BUSY / CRITICAL / REMIND."""
        open_levels = [lv.level for k, lv in self._levels.items() if self.open[k]]
        top = max(open_levels, default=Level.NORMAL)
        if self.pending is not None and self.pending.kind == "remind":
            return "REMIND"
        return top.name

    # ------------------------------------------------------------- actions employé
    def confirm_open(self, t: float, lane_id: int) -> None:
        self.open[lane_id] = True
        self._levels[lane_id] = _LaneLevel(self.rules)
        self.pending = None
        self._escalated = False
        self.cooldown_until = t + self.rules.cooldown_after_open_s
        self._queued.append(Alert(t, "confirmed", lane_id, lane_id, message=
                                  f"{self.names[lane_id]} ouverte (confirmé). "
                                  f"Pas de nouvelle alerte pendant "
                                  f"{self.rules.cooldown_after_open_s / 60:g} min."))

    def dismiss(self, t: float) -> None:
        if self.pending is None:
            return
        self._queued.append(Alert(t, "dismissed", self.pending.lane_id, self.pending.target_lane,
                                  message="Demande refusée par l'employé."))
        self.pending = None
        self.cooldown_until = t + self.rules.cooldown_after_open_s

    def close_lane(self, t: float, lane_id: int) -> None:
        self.open[lane_id] = False
        self._levels[lane_id] = _LaneLevel(self.rules)
        self._queued.append(Alert(t, "closed", lane_id, message=f"{self.names[lane_id]} fermée."))

    # ---------------------------------------------------------------- décision
    def update(self, t: float, estimates: dict) -> list[Alert]:
        """`estimates` : {lane_id: LaneEstimate} (phase 3)."""
        alerts, self._queued = self._queued, []
        r = self.rules

        for k, lv in self._levels.items():
            if not self.open[k] or k not in estimates:
                continue
            e = estimates[k]
            before = lv.level
            after = lv.update(t, e.L, self._wait(e))
            if after != before:
                alerts.append(Alert(t, "level", k, level=after.name,
                                    message=f"{self.names[k]} : {before.name} -> {after.name}",
                                    reason=self._reason(e)))

        critical = [k for k, lv in self._levels.items()
                    if self.open[k] and lv.level == Level.CRITICAL]
        if not critical:
            self._escalated = False
            if self.pending is not None:
                alerts.append(Alert(t, "resolved", self.pending.lane_id, self.pending.target_lane,
                                    message="Situation revenue à la normale : demande retirée."))
                self.pending = None
            return alerts

        worst = max(critical, key=lambda k: (estimates[k].L, self._wait(estimates[k])))
        if self.pending is not None:
            if t - self._last_notice >= r.remind_after_s:
                self._last_notice = t
                self.pending = Alert(t, "remind", worst, self.pending.target_lane, "CRITICAL",
                                     f"RAPPEL : ouvrez la {self.names[self.pending.target_lane]} "
                                     f"(pas de confirmation depuis "
                                     f"{r.remind_after_s / 60:g} min)",
                                     self._reason(estimates[worst]))
                alerts.append(self.pending)
            return alerts

        if t < self.cooldown_until:
            return alerts

        closed = [k for k, is_open in self.open.items() if not is_open]
        if closed:
            target = min(closed, key=lambda k: (abs(k - worst), k))  # la plus proche
            self.pending = Alert(t, "open_lane", worst, target, "CRITICAL",
                                 f"Ouvrez la {self.names[target]} "
                                 f"({self.names[worst]} saturée)", self._reason(estimates[worst]))
            self._last_notice = t
            alerts.append(self.pending)
        elif not self._escalated:
            self._escalated = True
            # Déséquilibre : une caisse ouverte, au niveau NORMAL, avec au moins
            # rebalance_gap clients de moins -> orienter les clients plutôt qu'escalader.
            quiet = [k for k, lv in self._levels.items()
                     if self.open[k] and k != worst and lv.level == Level.NORMAL and k in estimates
                     and estimates[k].L + r.rebalance_gap <= estimates[worst].L]
            if quiet:
                target = min(quiet, key=lambda k: (estimates[k].L, abs(k - worst)))
                self._escalate_msg = (f"Orientez les clients de la {self.names[worst]} "
                                      f"vers la {self.names[target]} (moins chargée)")
                alerts.append(Alert(t, "rebalance", worst, target, "CRITICAL",
                                    self._escalate_msg, self._reason(estimates[worst])))
            else:
                # Aucune caisse fermée : on aggrave le statut sans donner d'ordre impossible.
                self._escalate_msg = (f"Toutes les caisses sont ouvertes et la "
                                      f"{self.names[worst]} est saturée : prévenir le responsable")
                alerts.append(Alert(t, "escalate", worst, None, "CRITICAL", self._escalate_msg,
                                    self._reason(estimates[worst])))
        return alerts

    def _wait(self, e) -> float:
        oldest = e.oldest_wait_s or 0.0
        return {"predicted": e.W_hat_s, "oldest": oldest,
                "max": max(e.W_hat_s, oldest)}[self.rules.wait_source]

    @staticmethod
    def _reason(e) -> str:
        return f"L={e.L:g} W={e.W_hat_s / 60:.1f}min mu={e.mu_per_min:.2f}/min"
