"""Phase 6 — Chronométrage manuel des clients (vérité terrain niveau 3).

Regardez la vidéo et appuyez sur une touche au moment où l'événement se produit.

  1-9       choisir la caisse
  e         un client ENTRE dans la file de la caisse choisie
  p         un client était DÉJÀ dans la file au début de la vidéo
  s         début de SERVICE : le plus ancien client en attente arrive en caisse
  l         le client en caisse QUITTE la caisse (fin de service)
  TAB       sélectionner un autre client en attente (pour un abandon)
  a         ABANDON du client sélectionné (par défaut le dernier de la file)
  o / c     la caisse choisie OUVRE / FERME réellement
  u         annuler la dernière action
  ESPACE    pause / lecture        , .  reculer / avancer de 2 s     < >  de 10 s
  [ ]       ralentir / accélérer   w    enregistrer                  q    enregistrer et quitter

Sorties (par défaut à côté de la vidéo, dans data/eval/annotations/<vidéo>/) :
  events_gt.csv   un client par ligne (voir queue_monitor/evaluation/operations.py)
  lanes_gt.csv    ouvertures / fermetures réelles
Relancer la commande reprend l'annotation existante.

  python scripts/annotate_events.py --video data/videos/site1/cam1_2027-01-10_a.mp4 --lanes config/lanes_site1.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import cv2  # noqa: E402

from queue_monitor import PROJECT_ROOT  # noqa: E402
from queue_monitor.config import load_lanes, resolve_path  # noqa: E402
from queue_monitor.evaluation.annotation import EventLog  # noqa: E402
from queue_monitor.visualization import draw_lanes  # noqa: E402

SPEEDS = [0.25, 0.5, 1.0, 2.0, 4.0]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True)
    p.add_argument("--lanes", help="zones à superposer (aide visuelle)")
    p.add_argument("--out", help="dossier de sortie (défaut data/eval/annotations/<vidéo>)")
    p.add_argument("--max-width", type=int, default=1280, help="largeur d'affichage")
    args = p.parse_args()

    video = resolve_path(args.video)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Vidéo illisible : {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    layout = load_lanes(args.lanes).scaled_to(w, h) if args.lanes else None
    out_dir = resolve_path(args.out) if args.out else \
        PROJECT_ROOT / "data" / "eval" / "annotations" / video.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    ev_path, ln_path = out_dir / "events_gt.csv", out_dir / "lanes_gt.csv"
    log = EventLog.load(ev_path, ln_path)
    print(f"{video.name} : {w}x{h}, {fps:.1f} FPS, {n_frames / fps:.0f} s — "
          f"{len(log.customers())} clients déjà annotés. Sorties : {out_dir}")

    lane = layout.lanes[0].lane_id if layout else 1
    selected = None            # client sélectionné pour un abandon
    paused, speed_i = True, 2
    scale = min(1.0, args.max_width / w)
    frame_idx, image = 0, None
    message = "ESPACE pour lancer la lecture"

    def seek(i):
        nonlocal frame_idx, image
        frame_idx = max(0, min(n_frames - 1, i))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, img = cap.read()
        if ok:
            image = img

    seek(0)
    while True:
        if not paused:
            ok, img = cap.read()
            if not ok:
                paused, message = True, "Fin de la vidéo"
            else:
                image, frame_idx = img, frame_idx + 1
        t = frame_idx / fps
        view = image.copy()
        if layout:
            draw_lanes(view, layout)
        if scale < 1.0:
            view = cv2.resize(view, None, fx=scale, fy=scale)
        _overlay(view, log, lane, selected, t, paused, SPEEDS[speed_i], message)
        cv2.imshow("Annotation des evenements", view)
        delay = 0 if paused else max(1, int(1000 / (fps * SPEEDS[speed_i])))
        key = cv2.waitKey(delay if not paused else 30) & 0xFF
        if key == 255:
            continue
        ch = chr(key)
        waiting = log.waiting(lane)
        if ch == "q":
            break
        elif ch == " ":
            paused = not paused
        elif ch.isdigit() and ch != "0":
            lane, selected = int(ch), None
        elif ch == "e":
            message = f"t={t:.1f} entree {log.enter(t, lane)}"
        elif ch == "p":
            message = f"deja present {log.present_at_start(lane)}"
        elif ch == "s":
            cid = log.service(t, lane)
            message = f"t={t:.1f} service {cid}" if cid else "aucun client en attente"
        elif ch == "l":
            cid = log.leave(t, lane)
            message = f"t={t:.1f} sortie de caisse {cid}" if cid else "personne en caisse"
        elif key == 9:   # TAB
            if waiting:
                ids = [c.customer for c in waiting]
                selected = ids[(ids.index(selected) - 1) % len(ids)] if selected in ids \
                    else ids[-1]
        elif ch == "a":
            cid = log.abandon(t, lane, selected)
            selected = None
            message = f"t={t:.1f} abandon {cid}" if cid else "aucun client en attente"
        elif ch in "oc":
            log.lane(t, lane, "open" if ch == "o" else "close")
            message = f"t={t:.1f} caisse {lane} {'ouverte' if ch == 'o' else 'fermee'}"
        elif ch == "u":
            a = log.undo()
            message = f"annule : {a.kind} {a.customer or a.lane_id}" if a else "rien a annuler"
        elif ch in ",.<>":
            step = {",": -2, ".": 2, "<": -10, ">": 10}[ch]
            seek(frame_idx + int(step * fps))
        elif ch == "[":
            speed_i = max(0, speed_i - 1)
        elif ch == "]":
            speed_i = min(len(SPEEDS) - 1, speed_i + 1)
        elif ch == "w":
            log.save(ev_path, ln_path)
            message = "enregistre"
    log.save(ev_path, ln_path)
    cap.release()
    cv2.destroyAllWindows()
    print(f"Enregistré : {ev_path} ({len(log.customers())} clients), {ln_path}")


def _overlay(img, log: EventLog, lane: int, selected, t, paused, speed, message):
    """Panneau d'état (texte ASCII : OpenCV n'affiche pas les accents)."""
    lines = [f"t={t:7.1f}s  {'PAUSE' if paused else 'LECTURE'} x{speed:g}   caisse choisie: {lane}",
             message]
    lanes = sorted({c.lane_id for c in log.customers()} | {lane})
    for k in lanes:
        w = [c.customer + ("*" if c.customer == selected else "") for c in log.waiting(k)]
        s = [c.customer for c in log.in_service(k)]
        lines.append(f"caisse {k}: file={len(w)} [{' '.join(w[-6:])}]  en caisse={' '.join(s)}")
    lines.append("e entree  s service  l sortie  a abandon  TAB choisir  o/c ouvrir/fermer  "
                 "u annuler  q quitter")
    y = 22
    for text in lines:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(img, (6, y - th - 6), (14 + tw, y + 6), (0, 0, 0), -1)
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)
        y += th + 14


if __name__ == "__main__":
    main()
