"""Phases 2-4 — Rejouer files + estimation + alertes sur un tracks.csv (sans relancer YOLO).

Permet de régler les seuils de la file en quelques secondes : on change UN seuil dans
config/settings.yaml (section queue:), on rejoue, on compare.

Exemples :
  python scripts/replay_queue.py --run runs/people-walking_v8n_640 --lanes config/lanes_people_walking.yaml
  python scripts/replay_queue.py --run runs/subway_A_v8n_640 --lanes config/lanes_subway.yaml --video
  python scripts/replay_queue.py --run runs/subway_A_v8n_640 --lanes config/lanes_subway.yaml --set min_dwell_s=5

Sorties dans runs/<run>/<nom du replay>/ : queue_counts.csv, events.csv, lane_metrics.csv,
alerts.csv, summary.json
(+ annotated.mp4 avec --video, qui relit la vidéo source).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Console Windows (cp1252) : accents et lettres grecques (μ) sans erreur.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2  # noqa: E402
import pandas as pd  # noqa: E402

from queue_monitor.config import load_lanes, load_settings, resolve_path  # noqa: E402
from queue_monitor.pipeline import QueueAnalytics  # noqa: E402
from queue_monitor.queue.recorder import QueueRecorder  # noqa: E402
from queue_monitor.tracking import Track, TrackHistory  # noqa: E402
from queue_monitor.video import VideoSource  # noqa: E402
from queue_monitor.visualization import (  # noqa: E402
    draw_alert_banner, draw_hud, draw_lane_counts, draw_lanes, draw_tracks,
)


def load_tracks(csv_path: Path) -> list[tuple[int, float, list[Track]]]:
    df = pd.read_csv(csv_path)
    frames = []
    for (frame, t), g in df.groupby(["frame", "time_s"], sort=True):
        tracks = [Track(int(r.track_id), (r.x1, r.y1, r.x2, r.y2), float(r.conf),
                        cut_bottom=bool(getattr(r, "cut_bottom", 0)))
                  for r in g.itertuples()]
        frames.append((int(frame), float(t), tracks))
    return frames


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="dossier d'un essai de run_tracking.py")
    p.add_argument("--lanes", required=True)
    p.add_argument("--settings", default="config/settings.yaml")
    p.add_argument("--set", action="append", default=[], metavar="CLE=VALEUR",
                   help="surcharger un seuil queue:, estimation: ou alerts: (ex. min_dwell_s=5)")
    p.add_argument("--name", default=None, help="nom du sous-dossier de sortie")
    p.add_argument("--video", action="store_true", help="produire la vidéo annotée")
    args = p.parse_args()

    run_dir = resolve_path(args.run)
    run_summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    settings = load_settings(args.settings)
    for item in args.set:
        key, value = item.split("=", 1)
        target = next((g for g in (settings.queue, settings.estimation, settings.alerts)
                       if hasattr(g, key)), None)
        if target is None:
            p.error(f"seuil inconnu : {key}")
        setattr(target, key, type(getattr(target, key))(value))

    source = VideoSource(run_summary["source"], stride=run_summary["settings"]["vid_stride"])
    layout = load_lanes(args.lanes).scaled_to(source.width, source.height)
    engine = QueueAnalytics(layout, settings.queue, settings.estimation, settings.alerts)

    name = args.name or ("replay_" + "_".join(s.replace("=", "") for s in args.set)
                         if args.set else "replay")
    out_dir = run_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)
    recorder = QueueRecorder(out_dir)

    frames = load_tracks(run_dir / "tracks.csv")
    by_index = {f: (t, tracks) for f, t, tracks in frames}

    writer = None
    history = TrackHistory()
    if args.video:
        writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 source.output_fps, (source.width, source.height))
        iterator = ((fr.index, fr.timestamp, fr.image) for fr in source)
    else:
        # Toutes les images traitées, y compris celles sans personne (absentes du CSV),
        # pour que les délais (perte de piste, médiane) avancent comme en direct.
        last = max((f for f, _, _ in frames), default=-1)
        stride = source.stride
        iterator = ((i, i / source.fps, None) for i in range(0, last + 1, stride))

    for index, timestamp, image in iterator:
        t, tracks = by_index.get(index, (timestamp, []))
        result = engine.update(t, tracks)
        recorder.write(result)
        if writer is not None:
            history.update(t, tracks)
            draw_lanes(image, layout, levels=result.levels)
            q = result.queue
            draw_tracks(image, tracks, history, settings.trail_length,
                        status={i: s.value for i, s in q.status.items()})
            draw_lane_counts(image, layout, q.counts, q.smoothed, result.estimates)
            draw_alert_banner(image, result.store_level, engine.alerts.banner_message())
            draw_hud(image, [f"t={t:6.1f}s  vert=file  orange=candidat  bleu=en caisse  "
                             f"gris=passant  rouge=zone caisse"])
            writer.write(image)
    source.release()
    recorder.close()
    if writer is not None:
        writer.release()

    summary = {"run": str(args.run), "lanes": args.lanes, "queue_rules": vars(settings.queue),
               "estimation": vars(settings.estimation), "alerts_rules": vars(settings.alerts),
               **recorder.summary(),
               "little": engine.little.report()}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Résultats : {out_dir}")


if __name__ == "__main__":
    main()
