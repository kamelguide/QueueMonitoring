"""Contrôle de cohérence par la loi de Little : L̄ = λ · W̄ (diapo : « a consistency check,
not the estimator »).

Système = « être membre de la file » (de join jusqu'à served / abandon / lost) :
  L̄  nombre moyen de membres (moyenne temporelle du comptage brut)
  λ   taux d'arrivée = nombre de join / durée observée
  W̄  durée moyenne passée comme membre

Si ratio = L̄ / (λ·W̄) s'éloigne de 1, le comptage et les événements ne racontent pas la
même histoire (ex. membres perdus puis recomptés après un changement d'identifiant).
"""

from __future__ import annotations


class LittleCheck:
    def __init__(self, lane_ids):
        self._area = {k: 0.0 for k in lane_ids}       # ∫ L(t) dt
        self._joins = {k: 0 for k in lane_ids}
        self._durations = {k: [] for k in lane_ids}   # durées de membre terminées
        self._open: dict[tuple[int, int], float] = {}  # (lane, track) -> joined_at
        self._t0: float | None = None
        self._last_t: float | None = None

    def update(self, t: float, counts: dict[int, int], events) -> None:
        if self._t0 is None:
            self._t0 = t
        if self._last_t is not None:
            dt = t - self._last_t
            for k, n in counts.items():
                self._area[k] += n * dt
        self._last_t = t
        for e in events:
            if e.lane_id not in self._joins:
                continue
            if e.kind == "join":
                self._joins[e.lane_id] += 1
                self._open[(e.lane_id, e.track_id)] = e.time_s
            elif e.kind == "relink":
                old = int(e.detail.removeprefix("from_")) if e.detail.startswith("from_") else None
                if old is not None and (e.lane_id, old) in self._open:
                    self._open[(e.lane_id, e.track_id)] = self._open.pop((e.lane_id, old))
            elif e.kind in ("served", "abandon", "lost") and e.joined_at is not None:
                self._open.pop((e.lane_id, e.track_id), None)
                self._durations[e.lane_id].append(e.time_s - e.joined_at)

    def report(self) -> dict:
        if self._t0 is None or self._last_t is None or self._last_t <= self._t0:
            return {}
        T = self._last_t - self._t0
        # Membres encore présents à la fin : durée tronquée (sinon W̄ serait biaisé vers le bas).
        open_by_lane = {k: [self._last_t - j for (lane, _), j in self._open.items() if lane == k]
                        for k in self._joins}
        out = {}
        for k in self._joins:
            durations = self._durations[k] + open_by_lane[k]
            L = self._area[k] / T
            lam = self._joins[k] / T
            W = sum(durations) / len(durations) if durations else 0.0
            ratio = L / (lam * W) if lam * W > 0 else None
            out[str(k)] = {"L_mean": round(L, 3), "lambda_per_min": round(60 * lam, 3),
                           "W_member_mean_s": round(W, 1),
                           "ratio": None if ratio is None else round(ratio, 3)}
        return out
