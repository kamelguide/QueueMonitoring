"""Dessin des zones, des pistes et des informations à l'écran."""

from __future__ import annotations

import cv2
import numpy as np

from queue_monitor.tracking import Track, TrackHistory
from queue_monitor.zones.lanes import LaneLayout

QUEUE_COLOR = (90, 200, 90)      # BGR
CASHIER_COLOR = (60, 60, 230)
CLOSED_COLOR = (150, 150, 150)
LEVEL_COLORS = {"NORMAL": (90, 200, 90), "BUSY": (0, 170, 255), "CRITICAL": (40, 40, 230),
                "REMIND": (180, 40, 200)}
TEXT_COLOR = (255, 255, 255)

# Couleur par statut (phase 2). None = couleur propre à l'identifiant.
STATUS_COLORS = {
    "member": (60, 200, 60),       # vert : compté dans la file
    "candidate": (0, 170, 255),    # orange : dans la zone, pas encore membre
    "cashier": (60, 60, 230),      # rouge : zone caissier, exclu
    "serving": (230, 160, 40),     # bleu : client en cours de service
    "outside": (170, 170, 170),    # gris : passant / hors zone
    "unknown": (200, 120, 200),    # violet : pieds hors image
    "employee": (230, 230, 0),     # cyan : employé (phase 7), exclu
}


def ui_scale(image: np.ndarray) -> float:
    """1.0 pour du 1080p, 2.0 pour de la 4K : textes et traits restent lisibles."""
    return max(min(image.shape[:2]) / 1080.0, 0.6)


def color_for_id(track_id: int) -> tuple[int, int, int]:
    """Couleur stable par identifiant (pour voir les changements d'ID à l'œil)."""
    rng = np.random.default_rng(track_id * 9973)
    return tuple(int(c) for c in rng.integers(64, 256, size=3))


def draw_lanes(image: np.ndarray, layout: LaneLayout, alpha: float = 0.25,
               levels: dict | None = None) -> None:
    """`levels` (phase 4) : la zone de file prend la couleur du niveau de la caisse."""
    k = ui_scale(image)
    overlay = image.copy()
    for lane in layout.lanes:
        level = levels.get(lane.lane_id) if levels else None
        queue_color = (CLOSED_COLOR if not lane.is_open
                       else LEVEL_COLORS.get(getattr(level, "name", level), QUEUE_COLOR))
        polys = [(lane.queue_polygon, queue_color)]
        if lane.cashier_polygon is not None:
            polys.append((lane.cashier_polygon, CASHIER_COLOR))
        for poly, color in polys:
            pts = poly.astype(np.int32)
            cv2.fillPoly(overlay, [pts], color)
            cv2.polylines(image, [pts], True, color, max(1, round(2 * k)))
        x, y = lane.queue_polygon.min(axis=0).astype(int)
        label = lane.name + ("" if lane.is_open else " (fermee)")
        if level is not None and lane.is_open:
            label += f" - {getattr(level, 'name', level)}"
        put_label(image, label, (x + 4, y + int(22 * k)), queue_color, k)
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, dst=image)


def draw_tracks(image: np.ndarray, tracks: list[Track], history: TrackHistory | None = None,
                trail_length: int = 30, zones: dict[int, str | None] | None = None,
                status: dict[int, str] | None = None) -> None:
    """`status` (phase 2) colore chaque personne selon son statut dans la file."""
    k = ui_scale(image)
    thick = max(1, round(2 * k))
    for t in tracks:
        st = status.get(t.track_id) if status else None
        color = STATUS_COLORS.get(str(st), color_for_id(t.track_id)) if st else color_for_id(t.track_id)
        x1, y1, x2, y2 = map(int, t.box)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thick)
        if history is not None and not t.cut_bottom:
            trail = history.trail(t.track_id, trail_length)
            if len(trail) > 1:
                cv2.polylines(image, [trail], False, color, thick)
        fx, fy = map(int, t.foot)
        r = max(3, round(5 * k))
        if t.cut_bottom:  # pieds hors image : point creux = position au sol non fiable
            cv2.circle(image, (fx, fy), r, color, thick)
        else:
            cv2.circle(image, (fx, fy), r, color, -1)
            cv2.circle(image, (fx, fy), r, (0, 0, 0), 1)
        label = f"#{t.track_id} {t.conf:.2f}"
        if zones and zones.get(t.track_id):
            label += f" {zones[t.track_id]}"
        if st:
            label += f" {st}"
        put_label(image, label, (x1, max(y1 - int(6 * k), int(14 * k))), color, k)


def draw_lane_counts(image: np.ndarray, layout: LaneLayout, counts: dict[int, int],
                     smoothed: dict[int, float], estimates: dict | None = None) -> None:
    """Sous le nom de chaque caisse : membres (brut), L_k, et avec la phase 3 μ̂ et Ŵ."""
    k = ui_scale(image)
    for lane in layout.lanes:
        x, y = lane.queue_polygon.min(axis=0).astype(int)
        text = f"n={counts.get(lane.lane_id, 0)}  L={smoothed.get(lane.lane_id, 0):g}"
        put_label(image, text, (x + 4, y + int(48 * k)), (40, 40, 40), k)
        est = (estimates or {}).get(lane.lane_id)
        if est is not None:
            text = f"mu={est.mu_per_min:.2f}/min  W={est.W_hat_s / 60:.1f} min"
            put_label(image, text, (x + 4, y + int(74 * k)), (40, 40, 40), k)


def draw_alert_banner(image: np.ndarray, store_level: str, message: str | None) -> None:
    """Bandeau en bas de l'image : niveau global et demande en cours (accents retirés)."""
    if store_level == "NORMAL" and not message:
        return
    k = ui_scale(image)
    text = store_level + (f" : {_ascii(message)}" if message else "")
    h = image.shape[0]
    put_label(image, text, (int(10 * k), h - int(16 * k)),
              LEVEL_COLORS.get(store_level, (40, 40, 40)), 1.2 * k)


def _ascii(text: str) -> str:
    import unicodedata
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def draw_hud(image: np.ndarray, lines: list[str]) -> None:
    k = ui_scale(image)
    y = int(28 * k)
    for line in lines:
        put_label(image, line, (int(10 * k), y), (40, 40, 40), k)
        y += int(26 * k)


def put_label(image, text, org, bg_color, k: float = 1.0) -> None:
    """Étiquette sur fond coloré. Texte ASCII seulement (OpenCV n'affiche pas les accents)."""
    scale = 0.55 * k
    weight = max(1, round(k))
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, weight)
    x, y = org
    cv2.rectangle(image, (x - 2, y - h - 4), (x + w + 2, y + base), bg_color, -1)
    b, g, r = bg_color
    fg = (0, 0, 0) if 0.114 * b + 0.587 * g + 0.299 * r > 150 else TEXT_COLOR
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, weight, cv2.LINE_AA)
