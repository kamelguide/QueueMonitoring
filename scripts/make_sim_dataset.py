"""Jeu d'évaluation SYNTHÉTIQUE, au format exact des vraies annotations (pour tester la chaîne).

Le simulateur joue le rôle de la caméra + du suivi : il écrit, pour chaque « vidéo » :
  track_run/tracks.csv + summary.json   comme scripts/run_tracking.py
  gt/gt.txt                             comme l'export CVAT « MOT 1.1 » (vraies identités)
  events_gt.csv, lanes_gt.csv           comme scripts/annotate_events.py
et un manifeste data/eval/sim/manifest.yaml (train / val / test séparés par session).

Ces chiffres ne remplacent PAS l'évaluation sur vidéos réelles : ils prouvent que les outils
mesurent ce qu'ils doivent mesurer (ex. des changements d'identité font baisser IDF1).

  python scripts/make_sim_dataset.py
  python scripts/evaluate.py --manifest data/eval/sim/manifest.yaml --split val
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import yaml  # noqa: E402

from queue_monitor import PROJECT_ROOT  # noqa: E402
from queue_monitor.config import save_lanes  # noqa: E402
from queue_monitor.evaluation.operations import from_simulation, save_events_gt  # noqa: E402
from queue_monitor.sim.simulator import (  # noqa: E402
    HEIGHT, QueueSimulator, SimConfig, frame_width, sim_layout,
)

# (id, split, session, site, scénarios, SimConfig, ouvertures réelles [(t, caisse)])
VIDEOS = [
    ("A1_calme", "train", "A_jour1", "A", ["low_traffic", "passers_by"],
     SimConfig(arrival_per_min=0.5, seed=11), []),
    ("A1_pointe", "train", "A_jour1", "A", ["queue_growth", "overload"],
     SimConfig(arrival_per_min=0.8, rush=(600, 1500, 1.8), seed=12), []),
    ("B1_occult", "val", "B_jour1", "B", ["occlusion", "passers_by"],
     SimConfig(arrival_per_min=0.8, id_switch_per_min=0.5, passers_per_min=4, seed=21), []),
    ("B1_ouverture", "val", "B_jour1", "B", ["queue_growth", "lane_opening"],
     SimConfig(arrival_per_min=0.9, rush=(300, 1500, 2.0), seed=22), [(1200.0, 2)]),
    ("C1_normal", "test", "C_jour1", "C", ["low_traffic"],
     SimConfig(arrival_per_min=0.7, seed=31), []),
    ("C1_surcharge", "test", "C_jour1", "C", ["overload", "occlusion", "lane_opening"],
     SimConfig(arrival_per_min=0.9, rush=(300, 1500, 2.2), id_switch_per_min=0.2, seed=32),
     [(1100.0, 2)]),
]


def write_video(root: Path, vid: str, cfg: SimConfig, openings) -> None:
    d = root / vid
    (d / "track_run").mkdir(parents=True, exist_ok=True)
    (d / "gt").mkdir(parents=True, exist_ok=True)
    sim = QueueSimulator(cfg)
    todo = sorted(openings)
    with open(d / "track_run" / "tracks.csv", "w", newline="", encoding="utf-8") as ft, \
            open(d / "gt" / "gt.txt", "w", newline="", encoding="utf-8") as fg:
        wt, wg = csv.writer(ft), csv.writer(fg)
        wt.writerow(["frame", "time_s", "track_id", "x1", "y1", "x2", "y2", "conf",
                     "foot_x", "foot_y", "cut_bottom", "lane_id", "zone"])
        for i, (t, tracks) in enumerate(sim.frames()):
            while todo and todo[0][0] <= t:
                sim.open_lane(t, todo.pop(0)[1])
            for tr in tracks:
                x1, y1, x2, y2 = tr.box
                wt.writerow([i, f"{t:.3f}", tr.track_id, f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}",
                             f"{y2:.1f}", f"{tr.conf:.3f}", f"{(x1 + x2) / 2:.1f}", f"{y2:.1f}",
                             0, "", ""])
            for uid, (x1, y1, x2, y2) in sim.gt_boxes:
                wg.writerow([i + 1, uid, f"{x1:.2f}", f"{y1:.2f}", f"{x2 - x1:.2f}",
                             f"{y2 - y1:.2f}", 1, 1, 1.0])
    (d / "track_run" / "summary.json").write_text(json.dumps(
        {"source": f"simulation:{vid}", "fps": cfg.fps, "stride": 1,
         "width": frame_width(cfg.n_lanes), "height": HEIGHT, "settings": {"vid_stride": 1}},
        indent=2), encoding="utf-8")
    save_events_gt(from_simulation(sim), d / "events_gt.csv")
    with open(d / "lanes_gt.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "action", "lane_id"])
        for t, kind, lane in sim.lane_events:
            w.writerow([f"{t:.2f}", kind, lane])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/eval/sim")
    p.add_argument("--minutes", type=float, default=30.0)
    args = p.parse_args()
    root = PROJECT_ROOT / args.out
    root.mkdir(parents=True, exist_ok=True)
    rel = Path(args.out).as_posix()
    save_lanes(sim_layout(2, open_lanes=(1,)), root / "lanes_sim.yaml")

    entries = []
    for vid, split, session, site, scenarios, cfg, openings in VIDEOS:
        cfg.duration_s = args.minutes * 60
        cfg.n_lanes, cfg.open_lanes = 2, (1,)
        print(f"- {vid} ({split})")
        write_video(root, vid, cfg, openings)
        entries.append({"id": vid, "split": split, "session": session, "site": site,
                        "lanes": f"{rel}/lanes_sim.yaml", "scenarios": scenarios,
                        "tracks": f"{rel}/{vid}/track_run", "gt_mot": f"{rel}/{vid}/gt/gt.txt",
                        "events_gt": f"{rel}/{vid}/events_gt.csv",
                        "lanes_gt": f"{rel}/{vid}/lanes_gt.csv", "warmup_s": 300.0,
                        "notes": "synthétique (simulateur)"})
    (root / "manifest.yaml").write_text(
        "# Jeu SYNTHÉTIQUE généré par scripts/make_sim_dataset.py (test des outils).\n"
        + yaml.safe_dump({"group_by": "session", "videos": entries}, allow_unicode=True,
                         sort_keys=False), encoding="utf-8")
    print(f"Manifeste : {root / 'manifest.yaml'}")


if __name__ == "__main__":
    main()
