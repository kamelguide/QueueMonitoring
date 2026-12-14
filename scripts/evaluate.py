"""Phase 6 — Évaluation sur le jeu annoté (manifeste), par vidéo et par scénario.

Pour chaque vidéo de la partie demandée :
  1. suivi YOLO + ByteTrack (une seule fois, mis en cache dans runs/eval/<id>_<modèle>/) ;
  2. si gt_mot     : MOTA, IDF1, HOTA, changements d'identité (niveau 2) ;
  3. si events_gt  : rejeu des règles de file / estimation / alertes avec les ouvertures
                     réelles de caisses, puis comptage, attentes, μ̂, alertes (niveau 3) ;
  4. rapport report.md + report.json : tableau par vidéo, moyennes par scénario.
Avec --detection : mAP de la détection sur les images annotées (niveau 1).

Méthode (cours) : on règle les seuils sur VAL (--split val, une seule modification à la fois
avec --set), puis on évalue UNE fois sur TEST (--split test --final). Chaque passage sur le
test est journalisé dans test_runs.log (à côté du manifeste) ; un second passage est refusé
sans --force-test.

Exemples :
  python scripts/evaluate.py --manifest data/eval/manifest.yaml --check
  python scripts/evaluate.py --manifest data/eval/manifest.yaml --split val
  python scripts/evaluate.py --manifest data/eval/manifest.yaml --split val --set busy_L=4
  python scripts/evaluate.py --manifest data/eval/manifest.yaml --split val --weights yolov8s.pt
  python scripts/evaluate.py --manifest data/eval/manifest.yaml --split test --final
  python scripts/evaluate.py --manifest data/eval/manifest.yaml --split val --detection
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402

from queue_monitor import PROJECT_ROOT  # noqa: E402
from queue_monitor.config import load_lanes, load_settings, resolve_path  # noqa: E402
from queue_monitor.evaluation.manifest import (  # noqa: E402
    SCENARIOS, check_manifest, coverage_table, load_manifest,
)
from queue_monitor.evaluation.mot import (  # noqa: E402
    evaluate_mot, load_mot, restrict_frames, tracks_to_mot,
)
from queue_monitor.evaluation.operations import (  # noqa: E402
    evaluate_operations, load_events_gt,
)
from queue_monitor.evaluation.replay import (  # noqa: E402
    frames_from_tracks_csv, load_lane_actions, replay_analytics,
)
from queue_monitor.pipeline import QueueAnalytics  # noqa: E402
from queue_monitor.queue.recorder import QueueRecorder  # noqa: E402

# Colonnes du tableau de synthèse : (titre, chemin dans le résultat, format)
COLUMNS = [
    ("MOTA", "mot.mota", "{:.3f}"),
    ("IDF1", "mot.idf1", "{:.3f}"),
    ("HOTA", "mot.hota", "{:.3f}"),
    ("ID sw", "mot.num_switches", "{:d}"),
    ("MAE L", "ops.L_mae", "{:.2f}"),
    ("Servis détectés", "ops.customers.served_recall", "{:.0%}"),
    ("MAE attente mesurée (s)", "ops.measured_wait_error.mae_s", "{:.1f}"),
    ("MAE Ŵ (s)", "ops.predicted_wait_error.W_hat.mae_s", "{:.1f}"),
    ("MAE référence (s)", "ops.predicted_wait_error.baseline_constant_mean.mae_s", "{:.1f}"),
    ("Erreur μ̂", "ops.mu_rel_err", "{:.0%}"),
    ("Précision alertes", "ops.alerts.precision", "{:.2f}"),
    ("Rappel alertes", "ops.alerts.recall", "{:.2f}"),
    ("Fausses alertes / h", "ops.alerts.false_requests_per_hour", "{:.2f}"),
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", default="data/eval/manifest.yaml")
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--settings", default="config/settings.yaml")
    p.add_argument("--set", action="append", default=[], metavar="CLE=VALEUR",
                   help="surcharger un seuil queue:, estimation: ou alerts:")
    p.add_argument("--weights", help="modèle de détection (sinon celui de settings.yaml)")
    p.add_argument("--imgsz", type=int)
    p.add_argument("--tracker", help="configuration du tracker (ex. config/botsort_reid.yaml)")
    p.add_argument("--retrack", action="store_true", help="refaire le suivi même s'il existe")
    p.add_argument("--only", nargs="*", help="limiter à ces identifiants de vidéo")
    p.add_argument("--check", action="store_true", help="vérifier le manifeste et s'arrêter")
    p.add_argument("--detection", action="store_true", help="évaluer aussi la détection (mAP)")
    p.add_argument("--final", action="store_true", help="obligatoire pour --split test")
    p.add_argument("--force-test", action="store_true",
                   help="autoriser un nouveau passage sur le test (à justifier dans le rapport)")
    p.add_argument("--name", help="nom du dossier du rapport")
    return p.parse_args()


def apply_overrides(settings, items, error):
    for item in items:
        key, value = item.split("=", 1)
        target = next((g for g in (settings.queue, settings.estimation, settings.alerts)
                       if hasattr(g, key)), None)
        if target is None:
            error(f"seuil inconnu : {key}")
        current = getattr(target, key)
        setattr(target, key, (value.lower() in ("1", "true", "yes")) if isinstance(current, bool)
                else type(current)(value))


def guard_test(args, config_hash: str, log_path: Path) -> None:
    if args.split != "test":
        return
    if not args.final:
        sys.exit("Le test ne sert qu'UNE fois, à la fin. Réglez tout sur --split val, puis "
                 "relancez avec --split test --final.")
    previous = log_path.read_text(encoding="utf-8").strip().splitlines() if log_path.exists() \
        else []
    if previous and not args.force_test:
        sys.exit("Le test a déjà été utilisé :\n  " + "\n  ".join(previous) +
                 "\nUn nouveau passage biaise le résultat. Si c'est indispensable "
                 "(ex. correction d'un bug), relancez avec --force-test et signalez-le dans le "
                 "rapport.")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S}  config={config_hash}"
                f"{'  (FORCÉ)' if previous else ''}\n")


# --------------------------------------------------------------------------- suivi
def ensure_tracks(v, settings, args) -> Path:
    """Dossier contenant tracks.csv + summary.json pour cette vidéo."""
    if v.tracks:
        return resolve_path(v.tracks)
    tag = (f"{Path(settings.model.weights).stem}_{settings.model.imgsz}_s{settings.vid_stride}"
           f"_{Path(settings.tracker_config).stem}")
    run_dir = PROJECT_ROOT / "runs" / "eval" / f"{v.id}_{tag}"
    if (run_dir / "tracks.csv").exists() and (run_dir / "summary.json").exists() \
            and not args.retrack:
        return run_dir
    cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / "run_tracking.py"),
           "--source", str(resolve_path(v.path)), "--lanes", v.lanes,
           "--settings", args.settings, "--name", f"eval/{run_dir.name}", "--no-video",
           "--weights", settings.model.weights, "--imgsz", str(settings.model.imgsz),
           "--tracker", str(settings.tracker_config)]
    print(f"  suivi : {' '.join(cmd[2:])}")
    subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)
    return run_dir


def video_info(run_dir: Path, v) -> dict:
    info = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    if "fps" not in info:      # essais antérieurs à la phase 6
        from queue_monitor.video import VideoSource
        src = VideoSource(info["source"])
        info.update(fps=src.fps, width=src.width, height=src.height)
        src.release()
    info.setdefault("stride", info.get("settings", {}).get("vid_stride", 1))
    return info


# --------------------------------------------------------------------------- une vidéo
def evaluate_video(v, settings, args, out_dir: Path) -> dict:
    run_dir = ensure_tracks(v, settings, args)
    info = video_info(run_dir, v)
    fps, stride = float(info["fps"]), int(info["stride"])
    result = {"id": v.id, "split": v.split, "site": v.site, "session": v.session,
              "scenarios": v.scenarios, "tracks": str(run_dir.relative_to(PROJECT_ROOT))
              if run_dir.is_relative_to(PROJECT_ROOT) else str(run_dir)}

    if v.gt_mot and resolve_path(v.gt_mot).exists():
        pred = tracks_to_mot(run_dir / "tracks.csv")
        gt = restrict_frames(load_mot(resolve_path(v.gt_mot)), stride)
        result["mot"] = evaluate_mot(gt, pred)

    if v.events_gt and resolve_path(v.events_gt).exists():
        layout = load_lanes(v.lanes).scaled_to(int(info["width"]), int(info["height"]))
        analytics = QueueAnalytics(layout, settings.queue, settings.estimation, settings.alerts)
        vid_dir = out_dir / v.id
        vid_dir.mkdir(parents=True, exist_ok=True)
        recorder = QueueRecorder(vid_dir)
        out = replay_analytics(frames_from_tracks_csv(run_dir / "tracks.csv", fps, stride),
                               analytics, load_lane_actions(resolve_path(v.lanes_gt)
                                                            if v.lanes_gt else None),
                               recorder=recorder)
        recorder.close()
        duration = out.times[-1] - out.times[0] if len(out.times) > 1 else 0.0
        ops = evaluate_operations(load_events_gt(resolve_path(v.events_gt)), out,
                                  settings.alerts, duration, warmup_s=v.warmup_s)
        ops["L_mae"] = float(np.mean([c["L_median_mae"] for c in ops["count_error"].values()]))
        errs = [m["relative_error_mean"] for m in ops["mu_per_min"].values()
                if "relative_error_mean" in m]
        ops["mu_rel_err"] = float(np.mean(errs)) if errs else None
        ops["duration_s"] = round(duration, 1)
        result["ops"] = ops
    return result


# --------------------------------------------------------------------------- rapport
def get(d: dict, path: str):
    for part in path.split("."):
        if not isinstance(d, dict) or part not in d:
            return None
        d = d[part]
    return d


def fmt(value, pattern: str) -> str:
    if value is None:
        return "–"
    try:
        return pattern.format(int(value) if pattern == "{:d}" else value)
    except (ValueError, TypeError):
        return str(value)


def mean_row(results: list[dict]) -> list:
    row = []
    for _, path, _ in COLUMNS:
        vals = [get(r, path) for r in results]
        vals = [x for x in vals if x is not None]
        row.append(float(np.mean(vals)) if vals else None)
    return row


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def write_report(out_dir: Path, args, settings, results, detection, warnings, config_hash):
    titles = [c[0] for c in COLUMNS]
    per_video = [[r["id"], ", ".join(SCENARIOS.get(s, s) for s in r["scenarios"]) or "–"]
                 + [fmt(get(r, p), f) for _, p, f in COLUMNS] for r in results]
    mean = mean_row(results)
    per_video.append(["**Moyenne**", f"{len(results)} vidéos"]
                     + [fmt(x, f if f != "{:d}" else "{:.1f}") for x, (_, _, f) in
                        zip(mean, COLUMNS)])
    by_scenario = []
    for key, label in SCENARIOS.items():
        sel = [r for r in results if key in r["scenarios"]]
        if sel:
            by_scenario.append([label, str(len(sel))] +
                               [fmt(x, f if f != "{:d}" else "{:.1f}")
                                for x, (_, _, f) in zip(mean_row(sel), COLUMNS)])
    md = [f"# Évaluation — partie {args.split.upper()}",
          "",
          f"- Date : {datetime.now():%Y-%m-%d %H:%M}",
          f"- Manifeste : `{args.manifest}`",
          f"- Modèle : {settings.model.weights}, imgsz {settings.model.imgsz}, "
          f"1 image sur {settings.vid_stride}, tracker {Path(settings.tracker_config).name}",
          f"- Surcharges : {', '.join(args.set) or 'aucune'}",
          f"- Empreinte de la configuration : `{config_hash}`",
          ""]
    if args.split == "test":
        md += ["> Résultat FINAL sur le test (utilisé une seule fois, voir test_runs.log à "
               "côté du manifeste).", ""]
    md += ["## Par vidéo", "", table(["Vidéo", "Scénarios"] + titles, per_video), "",
           "## Par scénario (moyenne des vidéos concernées)", "",
           table(["Scénario", "Vidéos"] + titles, by_scenario) if by_scenario
           else "_Aucun scénario renseigné._", ""]
    if detection:
        md += ["## Détection (niveau 1)", "",
               table(["Modèle", "imgsz", "mAP@0.5", "mAP@0.5:0.95", "Précision", "Rappel"],
                     [[detection["weights"], str(detection["imgsz"]),
                       f"{detection['map50']:.3f}", f"{detection['map50_95']:.3f}",
                       f"{detection['precision']:.3f}", f"{detection['recall']:.3f}"]]), ""]
    md += ["## Lecture", "",
           "- MOTA, IDF1, HOTA : qualité du suivi (1 = parfait). ID sw : changements d'identité.",
           "- MAE L : erreur moyenne sur la longueur de file (personnes).",
           "- Servis détectés : part des clients réellement servis que le système a vus passer "
           "en caisse (± 3 s).",
           "- MAE Ŵ vs référence : l'attente prédite doit faire mieux que « toujours l'attente "
           "moyenne » (connue a posteriori).",
           "- Alertes : une demande est juste s'il existe une vraie situation critique entre "
           "2 min avant et 1 min après ; rappel = épisodes critiques couverts.", ""]
    if warnings:
        md += ["## Avertissements du manifeste", ""] + [f"- {w}" for w in warnings] + [""]
    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")
    (out_dir / "report.json").write_text(json.dumps(
        {"split": args.split, "manifest": args.manifest, "overrides": args.set,
         "config_hash": config_hash, "settings": settings.as_dict(), "videos": results,
         "detection": detection}, indent=2, ensure_ascii=False, default=float), encoding="utf-8")


# --------------------------------------------------------------------------- main
def main():
    args = parse_args()
    manifest = load_manifest(args.manifest)
    errors, warnings = check_manifest(manifest)
    print(f"Manifeste : {len(manifest.videos)} vidéos "
          + ", ".join(f"{s} {len(manifest.split(s))}" for s in ("train", "val", "test")))
    for w in warnings:
        print(f"  ! {w}")
    for e in errors:
        print(f"  ERREUR {e}")
    if args.check:
        print("\nCouverture des scénarios (vidéos par partie) :")
        for label, counts in coverage_table(manifest):
            print(f"  {label:<28} " + "  ".join(f"{s}={n}" for s, n in counts.items()))
        sys.exit(1 if errors else 0)
    if errors:
        sys.exit("Corrigez le manifeste avant d'évaluer (fuite de données ou fichiers manquants).")

    p_err = argparse.ArgumentParser().error
    settings = load_settings(args.settings)
    apply_overrides(settings, args.set, p_err)
    if args.weights:
        settings.model.weights = args.weights
    if args.imgsz:
        settings.model.imgsz = args.imgsz
    if args.tracker:
        settings.tracker_config = args.tracker
    config_hash = hashlib.sha1(json.dumps(settings.as_dict(), sort_keys=True, default=str)
                               .encode()).hexdigest()[:10]
    guard_test(args, config_hash, manifest.path.parent / "test_runs.log")

    videos = manifest.split(args.split)
    if args.only:
        videos = [v for v in videos if v.id in args.only]
    if not videos:
        sys.exit(f"Aucune vidéo dans la partie {args.split}.")
    name = args.name or f"{datetime.now():%Y%m%d_%H%M%S}_{args.split}"
    out_dir = PROJECT_ROOT / "runs" / "eval" / "reports" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for v in videos:
        print(f"- {v.id}")
        r = evaluate_video(v, settings, args, out_dir)
        results.append(r)
        brief = {k: get(r, p) for k, p in (("MOTA", "mot.mota"), ("IDF1", "mot.idf1"),
                                            ("HOTA", "mot.hota"),
                                            ("attente MAE", "ops.measured_wait_error.mae_s"),
                                            ("alertes P", "ops.alerts.precision"),
                                            ("alertes R", "ops.alerts.recall"))
                 if get(r, p) is not None}
        print(f"    {brief}")

    detection = None
    if args.detection:
        from queue_monitor.evaluation.detection import build_dataset_yaml, validate_detector
        yaml_path = build_dataset_yaml(manifest, out_dir / "dataset.yaml")
        detection = validate_detector(settings.model.weights, yaml_path, args.split,
                                      settings.model.imgsz)
        print(f"  détection : {detection}")

    write_report(out_dir, args, settings, results, detection, warnings, config_hash)
    print(f"Rapport : {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
