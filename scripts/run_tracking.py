"""Phases 1-4 — Détection (YOLO) + suivi (ByteTrack) + files + attente estimée + alertes.

Produit dans runs/<nom>/ :
  annotated.mp4     vidéo annotée (boîtes, ID, trajectoires, zones, statut, n et L par caisse)
  tracks.csv        une ligne par personne et par image traitée
  queue_counts.csv  (avec --lanes) membres et L_k par caisse et par image
  events.csv        (avec --lanes) join / served / abandon / lost / relink
  lane_metrics.csv  (avec --lanes) chaque seconde : L, μ̂, Ŵ, attente du plus ancien membre
  alerts.csv        (avec --lanes) niveaux, demandes d'ouverture, rappels, escalades

Avec --show, l'employé répond au clavier : touche 1-9 = la caisse N vient d'être ouverte
(ou fermée si elle était ouverte), r = refuser la demande en cours, q = quitter.
  summary.json      paramètres + statistiques pour comparer les essais

Pour rejouer seulement les règles de file (sans relancer YOLO) : scripts/replay_queue.py

Exemples :
  python scripts/run_tracking.py --source data/videos/public/grocery-store.mp4 --lanes config/lanes_grocery.yaml
  python scripts/run_tracking.py --source 0 --show                 # caméra
  python scripts/run_tracking.py --source video.mp4 --weights yolov8s.pt --imgsz 960 --name essai_s960
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Console Windows (cp1252) : accents et lettres grecques (μ) sans erreur.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2  # noqa: E402

from queue_monitor import PROJECT_ROOT  # noqa: E402
from queue_monitor.config import load_lanes, load_settings  # noqa: E402
from queue_monitor.detection import PersonDetector  # noqa: E402
from queue_monitor.pipeline import QueueAnalytics  # noqa: E402
from queue_monitor.privacy import blur_heads  # noqa: E402
from queue_monitor.queue.recorder import QueueRecorder  # noqa: E402
from queue_monitor.tracking import PersonTracker, TrackHistory  # noqa: E402
from queue_monitor.video import VideoSource  # noqa: E402
from queue_monitor.visualization import (  # noqa: E402
    draw_alert_banner, draw_hud, draw_lane_counts, draw_lanes, draw_tracks,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, help="chemin vidéo ou index caméra (0)")
    p.add_argument("--settings", default="config/settings.yaml")
    p.add_argument("--lanes", default=None, help="fichier des zones (active la phase 2)")
    p.add_argument("--name", default=None, help="nom du dossier de sortie dans runs/")
    p.add_argument("--max-seconds", type=float, default=None, help="ne traiter que le début")
    p.add_argument("--show", action="store_true", help="afficher en direct (q pour quitter)")
    p.add_argument("--no-video", action="store_true", help="ne pas écrire annotated.mp4")
    p.add_argument("--no-blur", action="store_true",
                   help="ne pas flouter les visages (usage interne uniquement)")
    p.add_argument("--db", default=None,
                   help="journaliser aussi dans une base SQLite (ex. data/monitor.db)")
    # Surcharges ponctuelles (une seule à la fois pour une comparaison propre).
    p.add_argument("--weights")
    p.add_argument("--imgsz", type=int)
    p.add_argument("--conf", type=float)
    p.add_argument("--stride", type=int)
    p.add_argument("--device")
    p.add_argument("--tracker", help="configuration du tracker (ex. config/botsort_reid.yaml)")
    return p.parse_args()


def main():
    args = parse_args()
    settings = load_settings(args.settings)
    for key in ("weights", "imgsz", "conf", "device"):
        if getattr(args, key) is not None:
            setattr(settings.model, key, getattr(args, key))
    if args.stride:
        settings.vid_stride = args.stride
    if args.tracker:
        settings.tracker_config = args.tracker

    source = VideoSource(args.source, stride=settings.vid_stride)
    layout = load_lanes(args.lanes).scaled_to(source.width, source.height) if args.lanes else None

    detector = PersonDetector(settings.model)
    tracker = PersonTracker(detector, settings.tracker_config)
    history = TrackHistory()

    src_name = "camera" if source.is_camera else Path(str(args.source)).stem
    run_name = args.name or f"{datetime.now():%Y%m%d_%H%M%S}_{src_name}"
    out_dir = PROJECT_ROOT / "runs" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = (QueueAnalytics(layout, settings.queue, settings.estimation, settings.alerts)
              if layout else None)
    recorder = QueueRecorder(out_dir) if engine else None
    db = None
    if engine and args.db:
        from queue_monitor.storage import SqliteRecorder
        db = SqliteRecorder(args.db, "camera" if source.is_camera else "video", str(args.source),
                            args.lanes, settings.as_dict(), datetime.now())
    if args.no_blur:
        settings.privacy.blur_faces = False

    writer = None
    if not args.no_video:
        writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 source.output_fps, (source.width, source.height))

    csv_file = open(out_dir / "tracks.csv", "w", newline="", encoding="utf-8")
    rows = csv.writer(csv_file)
    rows.writerow(["frame", "time_s", "track_id", "x1", "y1", "x2", "y2", "conf",
                   "foot_x", "foot_y", "cut_bottom", "lane_id", "zone"])

    print(f"Source : {args.source} ({source.width}x{source.height}, {source.fps:.1f} FPS, "
          f"1 image sur {settings.vid_stride}) | modèle {settings.model.weights} "
          f"imgsz={settings.model.imgsz} sur {detector.device}")

    ids_seen: set[int] = set()
    per_frame_counts: list[int] = []
    infer_times: list[float] = []
    n_frames = 0
    t_start = time.perf_counter()
    try:
        for frame in source:
            if args.max_seconds is not None and frame.timestamp > args.max_seconds:
                break
            t0 = time.perf_counter()
            tracks = tracker.update(frame.image)
            infer_times.append(time.perf_counter() - t0)
            history.update(frame.timestamp, tracks)

            zones = {}
            for t in tracks:
                # Pieds hors image : position au sol inconnue, pas d'affectation à une zone.
                lane_id, zone = (layout.locate(t.foot) if layout and not t.cut_bottom
                                 else (None, None))
                zones[t.track_id] = f"L{lane_id}:{zone}" if zone else None
                ids_seen.add(t.track_id)
                rows.writerow([frame.index, f"{frame.timestamp:.3f}", t.track_id,
                               *(f"{v:.1f}" for v in t.box), f"{t.conf:.3f}",
                               f"{t.foot[0]:.1f}", f"{t.foot[1]:.1f}", int(t.cut_bottom),
                               lane_id if lane_id is not None else "", zone or ""])
            per_frame_counts.append(len(tracks))
            n_frames += 1
            qres = engine.update(frame.timestamp, tracks) if engine else None
            if qres is not None:
                recorder.write(qres)
                if db is not None:
                    db.write(qres)

            if writer is not None or args.show:
                img = frame.image
                # Vie privée : têtes pixelisées AVANT tout affichage ou enregistrement.
                blur_heads(img, [t.box for t in tracks], settings.privacy)
                if layout:
                    draw_lanes(img, layout, levels=qres.levels if qres else None)
                if qres is not None:
                    q = qres.queue
                    draw_tracks(img, tracks, history, settings.trail_length,
                                status={i: s.value for i, s in q.status.items()})
                    draw_lane_counts(img, layout, q.counts, q.smoothed, qres.estimates)
                    draw_alert_banner(img, qres.store_level, engine.alerts.banner_message())
                    for a in qres.alerts:
                        if a.kind != "level":
                            print(f"  [ALERTE t={a.time_s:.0f}s] {a.kind} : {a.message}")
                else:
                    draw_tracks(img, tracks, history, settings.trail_length, zones)
                fps = 1.0 / max(sum(infer_times[-20:]) / len(infer_times[-20:]), 1e-6)
                draw_hud(img, [f"t={frame.timestamp:6.1f}s  personnes={len(tracks)}  "
                               f"IDs cumules={len(ids_seen)}  {fps:.1f} FPS"])
                if writer is not None:
                    writer.write(img)
                if args.show:
                    cv2.imshow("Suivi des files", img)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    if engine is not None:
                        _handle_key(key, engine, frame.timestamp)
            if n_frames % 100 == 0:
                print(f"  {n_frames} images, t={frame.timestamp:.1f}s, IDs={len(ids_seen)}")
    finally:
        source.release()
        csv_file.close()
        if recorder is not None:
            recorder.close()
        if db is not None:
            db.close((n_frames and frame.timestamp) or None)
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t_start
    # La première inférence inclut l'initialisation du modèle : exclue de la mesure de vitesse.
    steady = infer_times[1:] or infer_times
    summary = {
        "source": str(args.source),
        "lanes": args.lanes,
        "settings": settings.as_dict(),
        "device": detector.device,
        "fps": source.fps,
        "width": source.width,
        "height": source.height,
        "frames_processed": n_frames,
        "video_seconds": round(n_frames * settings.vid_stride / source.fps, 2),
        "wall_seconds": round(elapsed, 2),
        "pipeline_fps": round(n_frames / elapsed, 2) if elapsed else None,
        "inference_ms_mean": round(1000 * sum(steady) / len(steady), 1) if steady else None,
        "unique_track_ids": len(ids_seen),
        "persons_per_frame_mean": round(sum(per_frame_counts) / n_frames, 2) if n_frames else 0,
        "persons_per_frame_max": max(per_frame_counts, default=0),
    }
    if recorder is not None:
        summary["queue"] = recorder.summary()
        summary["little"] = engine.little.report()
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "settings"}, indent=2,
                     ensure_ascii=False))
    print(f"Résultats : {out_dir}")


def _handle_key(key: int, engine: QueueAnalytics, t: float) -> None:
    """Réponse de l'employé : chiffre = ouvrir/fermer la caisse, r = refuser la demande."""
    if ord("1") <= key <= ord("9"):
        lane = key - ord("0")
        if lane in engine.alerts.open:
            if engine.alerts.open[lane]:
                engine.close_lane(t, lane)
            else:
                engine.confirm_open(t, lane)
    elif key == ord("r"):
        engine.dismiss(t)


if __name__ == "__main__":
    main()
