"""Phase 0 — Tracer les zones des caisses sur la première image de la vidéo.

Pour chaque caisse : d'abord le polygone de FILE (zone au sol où les clients attendent),
puis le polygone CAISSIER (zone exclue du comptage, optionnel).

Commandes :
  clic gauche   ajouter un point          clic droit / z   retirer le dernier point
  Entrée        valider le polygone        n                passer la zone caissier
  s             enregistrer et quitter     Échap            quitter sans enregistrer

Exemple :
  python scripts/draw_zones.py --source data/videos/public/grocery-store.mp4 --out config/lanes_grocery.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Console Windows (cp1252) : accents et lettres grecques (μ) sans erreur.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from queue_monitor.config import save_lanes  # noqa: E402
from queue_monitor.video import VideoSource  # noqa: E402
from queue_monitor.visualization import draw_hud, draw_lanes  # noqa: E402
from queue_monitor.zones.lanes import Lane, LaneLayout  # noqa: E402

WINDOW = "Zones des caisses"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, help="vidéo ou caméra (0)")
    p.add_argument("--out", default="config/lanes.yaml")
    p.add_argument("--max-width", type=int, default=1400, help="réduction d'affichage seulement")
    args = p.parse_args()

    with VideoSource(args.source) as src:
        base = src.first_frame()
    h, w = base.shape[:2]
    scale = min(1.0, args.max_width / w)  # affichage réduit, points enregistrés en pleine résolution

    lanes: list[Lane] = []
    points: list[tuple[int, int]] = []
    queue_poly = None  # polygone de file validé, en attente de la zone caissier

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((int(x / scale), int(y / scale)))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    def finish_lane(cashier):
        nonlocal queue_poly
        lane_id = len(lanes) + 1
        lanes.append(Lane(lane_id, f"Caisse {lane_id}", queue_poly, cashier))
        queue_poly = None

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    while True:
        img = base.copy()
        draw_lanes(img, LaneLayout((w, h), lanes))
        if queue_poly is not None:
            cv2.polylines(img, [np.int32(queue_poly)], True, (90, 200, 90), 2)
        if points:
            cv2.polylines(img, [np.int32(points)], False, (0, 255, 255), 2)
            for pt in points:
                cv2.circle(img, pt, 4, (0, 255, 255), -1)
        step = "CAISSIER (n = aucune)" if queue_poly is not None else "FILE"
        draw_hud(img, [f"Caisse {len(lanes) + 1} - polygone {step} : {len(points)} point(s)",
                       "Entree valider | clic droit annuler | s enregistrer | Echap quitter"])
        cv2.imshow(WINDOW, cv2.resize(img, None, fx=scale, fy=scale) if scale < 1 else img)

        key = cv2.waitKey(30) & 0xFF
        if key == 27:
            print("Annulé, rien n'est enregistré.")
            break
        if key == ord("z") and points:
            points.pop()
        elif key == 13:  # Entrée
            if len(points) < 3:
                print("Il faut au moins 3 points.")
                continue
            if queue_poly is None:
                queue_poly = list(points)
            else:
                finish_lane(list(points))
            points.clear()
        elif key == ord("n") and queue_poly is not None:
            finish_lane(None)
            points.clear()
        elif key == ord("s"):
            if queue_poly is not None:
                finish_lane(None)
            if not lanes:
                print("Aucune caisse tracée.")
                continue
            save_lanes(LaneLayout((w, h), lanes), args.out)
            print(f"{len(lanes)} caisse(s) enregistrée(s) dans {args.out}")
            break
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
