"""Seuils des alertes (diapo « Alert only when action is justified »), dans settings.yaml."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AlertRules:
    """Valeurs par défaut = valeurs de la diapo. Les valeurs réglées du projet sont dans
    config/settings.yaml (critical_hold_s = 60, wait_min_L = 3 : voir PROJET.md, phase 4)."""
    busy_L: float = 3.0              # BUSY : L >= 3 ...
    busy_hold_s: float = 30.0        # ... pendant 30 s
    critical_L: float = 5.0          # CRITICAL : L >= 5 ...
    critical_wait_s: float = 300.0   # ... ou W >= 5 min
    critical_hold_s: float = 10.0    # condition critique maintenue 10 s (anti-pic de Ŵ)
    calm_hold_s: float = 30.0        # redescendre d'un niveau après 30 s sous le seuil
    remind_after_s: float = 120.0    # REMIND : pas de confirmation après 2 min
    cooldown_after_open_s: float = 300.0  # après une ouverture : 5 min sans nouvelle alerte
    # W comparé à critical_wait_s : "predicted" (Ŵ pour un nouvel arrivant),
    # "oldest" (attente en cours du plus ancien membre), "max" (le plus grand des deux).
    wait_source: str = "predicted"
    # Le critère d'attente ne compte que si L >= wait_min_L (0 = toujours, comme la diapo).
    # Évite les fausses alertes quand μ̂ chute brièvement alors que la file est courte.
    wait_min_L: float = 0.0
    # Déséquilibre (diapo, scénario 06) : sans caisse fermée, si une autre caisse ouverte a au
    # moins rebalance_gap clients de moins, on propose d'y orienter les clients.
    rebalance_gap: float = 2.0

    def __post_init__(self):
        if self.wait_source not in ("predicted", "oldest", "max"):
            raise ValueError("alerts.wait_source : predicted | oldest | max")
        if self.critical_L < self.busy_L:
            raise ValueError("alerts.critical_L doit être >= alerts.busy_L")
