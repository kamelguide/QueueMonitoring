"""Phase 3 — Charge et attente prédite par caisse.

    Ŵ_k = (L_k + s_k) / μ̂_k

  L_k  membres de la file (médiane 15 s, phase 2)
  s_k  client en cours de service à la caisse (0 ou 1)
  μ̂_k débit de service (clients / min de caisse occupée)

La diapo donne Ŵ = L / μ̂. On ajoute s_k : un nouvel arrivant doit attendre la fin du client
en caisse en plus des L clients devant lui. Les deux formules sont comparées sur la
simulation (scripts/simulate_queue.py) ; l'écart justifie le choix.
"""

from __future__ import annotations

from dataclasses import dataclass

from queue_monitor.estimation.service import ServiceRateEstimator


@dataclass
class EstimationSettings:
    mu_prior_per_min: float = 1.0   # débit historique : 1 client / min / caisse
    prior_strength: float = 3.0     # poids de l'historique = 3 clients observés
    window_s: float = 600.0         # fenêtre de μ̂ : 10 min
    include_in_service: bool = True # Ŵ = (L + s) / μ̂  (False : formule de la diapo L / μ̂)


@dataclass
class LaneEstimate:
    lane_id: int
    members: int                # comptage brut
    L: float                    # médiane glissante
    in_service: int
    mu_per_min: float           # μ̂
    prior_weight: float         # part de l'historique dans μ̂
    n_served_window: int
    busy_min_window: float
    W_hat_s: float              # attente prédite pour un nouvel arrivant
    oldest_wait_s: float | None # attente en cours du plus ancien membre (mesurée)


class WaitEstimator:
    def __init__(self, lane_ids, settings: EstimationSettings | None = None):
        self.settings = settings or EstimationSettings()
        s = self.settings
        self.rates = {k: ServiceRateEstimator(s.mu_prior_per_min, s.prior_strength, s.window_s)
                      for k in lane_ids}

    def update(self, result) -> dict[int, LaneEstimate]:
        """`result` : FrameResult de la phase 2."""
        t = result.timestamp
        served = {k: 0 for k in self.rates}
        for e in result.events:
            if e.kind == "served" and e.lane_id in served:
                served[e.lane_id] += 1
        out = {}
        for k, rate in self.rates.items():
            members = result.counts.get(k, 0)
            in_service = result.in_service.get(k, 0)
            rate.update(t, busy=members > 0 or in_service > 0, served=served[k])
            mu = rate.rate_per_min
            L = result.smoothed.get(k, 0.0)
            ahead = L + (min(in_service, 1) if self.settings.include_in_service else 0)
            oldest = result.oldest_entry.get(k)
            out[k] = LaneEstimate(
                lane_id=k, members=members, L=L, in_service=in_service, mu_per_min=mu,
                prior_weight=rate.prior_weight, n_served_window=rate.n_served,
                busy_min_window=rate.busy_min, W_hat_s=60.0 * ahead / mu,
                oldest_wait_s=None if oldest is None else t - oldest,
            )
        return out
