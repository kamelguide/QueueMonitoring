"""Seuils des règles d'appartenance à la file (tous configurables dans settings.yaml)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class QueueRules:
    # Une personne devient membre de la file si son point au sol est dans le polygone de la file
    # depuis au moins min_dwell_s secondes ET si sa vitesse récente est faible.
    min_dwell_s: float = 10.0
    # Vitesse exprimée en "hauteurs de corps par seconde" (hauteur de la boîte) : indépendante
    # de la distance à la caméra. Marche normale ~0,7-0,8 ; client qui avance dans la file < 0,3.
    max_speed: float = 0.35
    speed_window_s: float = 3.0      # fenêtre de calcul de la vitesse (déplacement net)
    # Sortie du polygone tolérée pendant exit_grace_s (pas en arrière, boîte qui saute).
    exit_grace_s: float = 2.0
    # Piste perdue (occlusion) : le membre reste compté pendant lost_grace_s.
    lost_grace_s: float = 3.0
    # Ré-association après changement d'identifiant : une nouvelle piste apparue à moins de
    # relink_max_dist hauteurs de corps d'une piste perdue récemment hérite de son état.
    relink_max_dist: float = 0.75
    # File courte : une personne servie avant d'être membre compte quand même comme "servie"
    # si elle était dans la zone de file depuis au moins ce temps (sinon μ serait sous-estimé).
    min_served_dwell_s: float = 2.0
    # ... et seulement s'il reste au moins ce temps dans la zone caissier (vrai passage en
    # caisse) : un passant qui traverse la zone caissier n'est pas compté comme servi.
    min_service_s: float = 5.0
    # L_k = médiane du nombre de membres sur cette fenêtre glissante (anti-pics).
    count_window_s: float = 15.0

    def __post_init__(self):
        for name, value in vars(self).items():
            if value < 0:
                raise ValueError(f"queue.{name} doit être positif (reçu {value})")
