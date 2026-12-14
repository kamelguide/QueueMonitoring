"""Journal d'annotation des événements (niveau 3), utilisé par scripts/annotate_events.py.

Chaque touche de l'annotateur ajoute une action horodatée ; l'état (clients en file, en caisse,
partis) est recalculé à partir du journal, ce qui rend « annuler » trivial et sûr.
Les files sont supposées FIFO : « début de service » s'applique au plus ancien client en
attente de la caisse choisie ; « abandon » au client sélectionné (par défaut le dernier).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from queue_monitor.evaluation.operations import GtCustomer, load_events_gt, save_events_gt
from queue_monitor.evaluation.replay import load_lane_actions


@dataclass
class Action:
    time_s: float | None
    kind: str          # enter | present | service | leave | abandon | open | close
    lane_id: int
    customer: str | None = None


class EventLog:
    def __init__(self):
        self.actions: list[Action] = []
        self._counter: dict[int, int] = {}

    # ---------------------------------------------------------------- état dérivé
    def customers(self) -> list[GtCustomer]:
        out: dict[str, GtCustomer] = {}
        for a in self.actions:
            if a.kind in ("enter", "present"):
                out[a.customer] = GtCustomer(a.customer, a.lane_id,
                                             a.time_s if a.kind == "enter" else None,
                                             outcome="unfinished")
            elif a.kind == "service":
                c = out[a.customer]
                c.t_service_start, c.outcome = a.time_s, "served"
            elif a.kind in ("leave", "abandon"):
                c = out[a.customer]
                c.t_leave = a.time_s
                if a.kind == "abandon":
                    c.outcome = "abandon"
        return list(out.values())

    def waiting(self, lane: int) -> list[GtCustomer]:
        """Clients en file à cette caisse, du plus ancien au plus récent."""
        return [c for c in self.customers() if c.lane_id == lane and c.outcome == "unfinished"]

    def in_service(self, lane: int) -> list[GtCustomer]:
        return [c for c in self.customers()
                if c.lane_id == lane and c.outcome == "served" and c.t_leave is None]

    def lane_actions(self) -> list[Action]:
        return [a for a in self.actions if a.kind in ("open", "close")]

    # ---------------------------------------------------------------- actions
    def _new_id(self, lane: int) -> str:
        used = {c.customer for c in self.customers()}
        n = self._counter.get(lane, 0)
        while True:
            n += 1
            cid = f"L{lane}-{n:03d}"
            if cid not in used:
                self._counter[lane] = n
                return cid

    def enter(self, t: float, lane: int) -> str:
        cid = self._new_id(lane)
        self.actions.append(Action(t, "enter", lane, cid))
        return cid

    def present_at_start(self, lane: int) -> str:
        cid = self._new_id(lane)
        self.actions.append(Action(None, "present", lane, cid))
        return cid

    def service(self, t: float, lane: int) -> str | None:
        """Le plus ancien client en attente passe en caisse."""
        w = self.waiting(lane)
        if not w:
            return None
        self.actions.append(Action(t, "service", lane, w[0].customer))
        return w[0].customer

    def leave(self, t: float, lane: int) -> str | None:
        """Le client en caisse (le plus ancien) quitte la caisse."""
        s = self.in_service(lane)
        if not s:
            return None
        self.actions.append(Action(t, "leave", lane, s[0].customer))
        return s[0].customer

    def abandon(self, t: float, lane: int, customer: str | None = None) -> str | None:
        """Abandon du client choisi (par défaut le dernier de la file)."""
        w = self.waiting(lane)
        if not w:
            return None
        cid = customer if customer in {c.customer for c in w} else w[-1].customer
        self.actions.append(Action(t, "abandon", lane, cid))
        return cid

    def lane(self, t: float, lane: int, action: str) -> None:
        self.actions.append(Action(t, action, lane))

    def undo(self) -> Action | None:
        return self.actions.pop() if self.actions else None

    # ---------------------------------------------------------------- fichiers
    def save(self, events_path: str | Path, lanes_path: str | Path) -> None:
        save_events_gt(self.customers(), events_path)
        with open(lanes_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["time_s", "action", "lane_id"])
            for a in self.lane_actions():
                w.writerow([f"{a.time_s:.2f}", a.kind, a.lane_id])

    @classmethod
    def load(cls, events_path: str | Path, lanes_path: str | Path | None = None) -> "EventLog":
        """Reprendre une annotation : le journal est reconstruit dans l'ordre chronologique."""
        log = cls()
        acts: list[tuple[float, int, Action]] = []
        if Path(events_path).exists():
            for c in load_events_gt(events_path):
                if c.t_enter_queue is None:
                    acts.append((float("-inf"), 0, Action(None, "present", c.lane_id,
                                                          c.customer)))
                else:
                    acts.append((c.t_enter_queue, 0, Action(c.t_enter_queue, "enter", c.lane_id,
                                                            c.customer)))
                if c.outcome == "served":
                    acts.append((c.t_service_start, 1, Action(c.t_service_start, "service",
                                                              c.lane_id, c.customer)))
                    if c.t_leave is not None:
                        acts.append((c.t_leave, 2, Action(c.t_leave, "leave", c.lane_id,
                                                          c.customer)))
                elif c.outcome == "abandon" and c.t_leave is not None:
                    acts.append((c.t_leave, 2, Action(c.t_leave, "abandon", c.lane_id,
                                                      c.customer)))
        for la in load_lane_actions(lanes_path):
            acts.append((la.time_s, 3, Action(la.time_s, la.action, la.lane_id)))
        log.actions = [a for _, _, a in sorted(acts, key=lambda x: (x[0], x[1]))]
        for c in log.customers():
            lane_n = c.customer.rsplit("-", 1)
            if len(lane_n) == 2 and lane_n[1].isdigit():
                log._counter[c.lane_id] = max(log._counter.get(c.lane_id, 0), int(lane_n[1]))
        return log
