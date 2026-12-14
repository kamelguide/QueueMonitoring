"""μ̂_k : débit de service d'une caisse (clients servis par minute de caisse occupée).

Diapo : « customers served, 10-minute window » + « start with historical service rates;
update when evidence is sufficient ».

Estimateur (moyenne a posteriori Gamma-Poisson) :

    μ̂ = (n + n0) / (T + n0 / μ0)

  n   clients servis dans la fenêtre (10 min)
  T   minutes pendant lesquelles la caisse était OCCUPÉE dans la fenêtre
      (file non vide ou client en caisse) : une caisse sans client ne sert personne,
      ce temps ne doit pas faire baisser μ̂
  μ0  débit historique (a priori, clients/min)
  n0  poids de l'a priori, en « nombre de clients équivalents »

Sans observation (n = T = 0) : μ̂ = μ0. Avec beaucoup d'observations : μ̂ ≈ n / T.
Le passage de l'un à l'autre est progressif, sans seuil arbitraire.
"""

from __future__ import annotations

from collections import deque


class ServiceRateEstimator:
    def __init__(self, prior_per_min: float, prior_strength: float, window_s: float):
        if prior_per_min <= 0:
            raise ValueError("Le débit a priori doit être > 0")
        self.mu0 = prior_per_min
        self.n0 = prior_strength
        self.window_s = window_s
        self._served: deque[float] = deque()                 # instants de service
        self._busy: deque[tuple[float, float]] = deque()     # (instant, durée occupée en s)
        self._busy_total = 0.0
        self._last_t: float | None = None

    def update(self, t: float, busy: bool, served: int = 0) -> None:
        if self._last_t is not None and busy:
            dt = max(t - self._last_t, 0.0)
            self._busy.append((t, dt))
            self._busy_total += dt
        self._last_t = t
        for _ in range(served):
            self._served.append(t)
        start = t - self.window_s
        while self._served and self._served[0] < start:
            self._served.popleft()
        while self._busy and self._busy[0][0] < start:
            self._busy_total -= self._busy.popleft()[1]

    @property
    def n_served(self) -> int:
        return len(self._served)

    @property
    def busy_min(self) -> float:
        return max(self._busy_total, 0.0) / 60.0

    @property
    def rate_per_min(self) -> float:
        return (self.n_served + self.n0) / (self.busy_min + self.n0 / self.mu0)

    @property
    def prior_weight(self) -> float:
        """Part de l'a priori dans μ̂ (1 = uniquement historique, 0 = uniquement observé)."""
        return self.n0 / (self.n_served + self.n0) if (self.n_served + self.n0) else 0.0
