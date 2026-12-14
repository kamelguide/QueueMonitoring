"""Phases 3-4 — Évaluer les phases 2-4 sur des files simulées (vérité terrain exacte).

Sans vidéos de caisses, la simulation donne de vrais temps d'attente pour mesurer :
  - l'attente mesurée (événements served) vs l'attente réelle ;
  - μ̂ vs le vrai débit de service ;
  - l'attente prédite Ŵ à l'arrivée (diapo L/μ̂ vs (L+s)/μ̂ vs référence constante) ;
  - l'erreur de comptage et le contrôle de Little ;
  - les alertes : précision, rappel, fausses demandes / h, délai ;
  - la boucle complète (pointe, 2 caisses) : attente des clients avec / sans réaction.

Exemples :
  python scripts/simulate_queue.py                         # tous les scénarios, 8 h chacun
  python scripts/simulate_queue.py --scenario charge_forte --hours 2 --video
  python scripts/simulate_queue.py --set min_dwell_s=5     # un seuil de file modifié

Sorties : runs/sim_<date>/report.json et report.md (+ events / métriques / vidéo par scénario).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Console Windows (cp1252) : accents et lettres grecques (μ) sans erreur.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from queue_monitor import PROJECT_ROOT  # noqa: E402
from queue_monitor.config import load_settings  # noqa: E402
from queue_monitor.queue.recorder import QueueRecorder  # noqa: E402
from queue_monitor.sim import SimConfig, sim_layout  # noqa: E402
from queue_monitor.sim.evaluate import run_and_evaluate  # noqa: E402
from queue_monitor.sim.simulator import frame_width  # noqa: E402
from queue_monitor.visualization import (  # noqa: E402
    draw_alert_banner, draw_hud, draw_lane_counts, draw_lanes, draw_tracks,
)

# Un seul facteur change par rapport à la référence (méthode du cours).
# (configuration, délai de réponse de l'employé simulé en s ou None = personne ne répond)
_RUSH = dict(n_lanes=2, open_lanes=(1,), arrival_per_min=0.7, rush=(3600.0, 5400.0, 2.2))
SCENARIOS = {
    "reference":        (SimConfig(arrival_per_min=0.8), None),                       # ρ = 0,8
    "charge_faible":    (SimConfig(arrival_per_min=0.5), None),                       # ρ = 0,5
    "charge_forte":     (SimConfig(arrival_per_min=0.95), None),                      # ρ = 0,95
    "changements_id":   (SimConfig(arrival_per_min=0.8, id_switch_per_min=0.5), None),
    "service_rapide":   (SimConfig(arrival_per_min=1.6, service_mean_s=30.0), None),  # μ = 2
    # Boucle complète : caisse 2 fermée, pointe x2,2 de 1 h à 1 h 30.
    "pointe_sans_reaction": (SimConfig(**_RUSH), None),
    "pointe_employe_60s":   (SimConfig(**_RUSH), 60.0),
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenario", choices=list(SCENARIOS), action="append",
                   help="scénario(s) à lancer (défaut : tous)")
    p.add_argument("--hours", type=float, default=8.0, help="durée simulée par graine")
    p.add_argument("--seeds", type=int, default=3, help="nombre de graines aléatoires")
    p.add_argument("--settings", default="config/settings.yaml")
    p.add_argument("--set", action="append", default=[], metavar="CLE=VALEUR",
                   help="surcharger un seuil (queue:, estimation: ou alerts:)")
    p.add_argument("--video", action="store_true", help="vidéo des 30 premières minutes (x8)")
    p.add_argument("--name", default=None)
    args = p.parse_args()

    settings = load_settings(args.settings)
    for item in args.set:
        key, value = item.split("=", 1)
        target = next((g for g in (settings.queue, settings.estimation, settings.alerts)
                       if hasattr(g, key)), None)
        if target is None:
            p.error(f"seuil inconnu : {key}")
        setattr(target, key, type(getattr(target, key))(value))

    out_dir = PROJECT_ROOT / "runs" / (args.name or f"sim_{datetime.now():%Y%m%d_%H%M%S}")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"settings": settings.as_dict(), "hours": args.hours, "seeds": args.seeds,
              "scenarios": {}}

    for name in args.scenario or list(SCENARIOS):
        runs = []
        for seed in range(args.seeds):
            base, employee = SCENARIOS[name]
            cfg = replace(base, duration_s=args.hours * 3600, seed=seed)
            sc_dir = out_dir / name / f"seed{seed}"
            sc_dir.mkdir(parents=True, exist_ok=True)
            recorder = QueueRecorder(sc_dir)
            on_frame = _video_writer(sc_dir, cfg) if (args.video and seed == 0) else None
            runs.append(run_and_evaluate(cfg, settings.queue, settings.estimation,
                                         settings.alerts, recorder=recorder,
                                         on_frame=on_frame, employee_delay_s=employee))
            recorder.close()
            if on_frame is not None:
                on_frame.close()
        report["scenarios"][name] = _aggregate(runs)
        _print_line(name, report["scenarios"][name])

    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    (out_dir / "report.md").write_text(_markdown(report), encoding="utf-8")
    print(f"\nRapport : {out_dir / 'report.md'}")


def _aggregate(runs: list[dict]) -> dict:
    """Moyenne des graines pour les nombres, et détail par graine."""
    def avg(path):
        vals = []
        for r in runs:
            v = r
            for k in path:
                v = v.get(k) if isinstance(v, dict) else None
            if isinstance(v, (int, float)):
                vals.append(v)
        return round(float(np.mean(vals)), 3) if vals else None

    pw = "predicted_wait_error"
    return {
        "true_wait_mean_s": avg(["customers", "true_wait_mean_s"]),
        "served_detection_rate": avg(["customers", "detection_rate"]),
        "measured_wait_mae_s": avg(["measured_wait_error", "mae_s"]),
        "mu_true": avg(["mu_per_min", "true"]),
        "mu_mean": avg(["mu_per_min", "estimated_mean_after_warmup"]),
        "mu_rel_error": avg(["mu_per_min", "relative_error_mean"]),
        "pred_mae_slide_s": avg([pw, "slide_L_over_mu", "mae_s"]),
        "pred_bias_slide_s": avg([pw, "slide_L_over_mu", "bias_s"]),
        "pred_mae_ours_s": avg([pw, "L_plus_service_over_mu", "mae_s"]),
        "pred_bias_ours_s": avg([pw, "L_plus_service_over_mu", "bias_s"]),
        "pred_mae_baseline_s": avg([pw, "baseline_constant_mean", "mae_s"]),
        "count_members_mae": avg(["count_error", "members_mae"]),
        "true_len_mean": avg(["count_error", "true_len_mean"]),
        "little_ratio": avg(["little", "ratio"]),
        "alert_precision": avg(["alerts", "precision"]),
        "alert_recall": avg(["alerts", "recall"]),
        "false_requests_per_hour": avg(["alerts", "false_requests_per_hour"]),
        "alert_delay_s": avg(["alerts", "median_delay_s"]),
        "wait_mean_s": avg(["service", "wait_mean_s"]),
        "share_over_5min": avg(["service", "share_over_5min"]),
        "rush_wait_mean_s": avg(["service", "rush_wait_mean_s"]),
        "per_seed": runs,
    }


COLUMNS = [
    ("Attente réelle moy. (s)", "true_wait_mean_s"),
    ("Servis détectés", "served_detection_rate"),
    ("Erreur attente mesurée (s)", "measured_wait_mae_s"),
    ("μ vrai", "mu_true"),
    ("μ̂ moyen", "mu_mean"),
    ("Erreur relative μ̂", "mu_rel_error"),
    ("Ŵ diapo L/μ̂ : MAE (biais)", ("pred_mae_slide_s", "pred_bias_slide_s")),
    ("Ŵ (L+s)/μ̂ : MAE (biais)", ("pred_mae_ours_s", "pred_bias_ours_s")),
    ("Référence constante : MAE", "pred_mae_baseline_s"),
    ("Erreur comptage (pers.)", "count_members_mae"),
    ("Little L̄/(λW̄)", "little_ratio"),
    ("Alertes : précision", "alert_precision"),
    ("Alertes : rappel", "alert_recall"),
    ("Fausses demandes / h", "false_requests_per_hour"),
    ("Délai médian d'alerte (s)", "alert_delay_s"),
    ("Clients : attente moy. (s)", "wait_mean_s"),
    ("Clients : part > 5 min", "share_over_5min"),
    ("Clients : attente pointe (s)", "rush_wait_mean_s"),
]


def _cell(agg, key):
    if isinstance(key, tuple):
        if agg[key[0]] is None or agg[key[1]] is None:
            return "-"
        return f"{agg[key[0]]} ({agg[key[1]]:+})"
    return "-" if agg[key] is None else str(agg[key])


def _print_line(name, agg):
    print(f"\n[{name}]")
    for label, key in COLUMNS:
        print(f"  {label:32} {_cell(agg, key)}")


def _markdown(report) -> str:
    names = list(report["scenarios"])
    lines = [f"# Simulation — {report['hours']} h x {report['seeds']} graines par scénario", "",
             "| Mesure | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for label, key in COLUMNS:
        lines.append(f"| {label} | " + " | ".join(_cell(report['scenarios'][n], key)
                                                  for n in names) + " |")
    return "\n".join(lines) + "\n"


class _video_writer:
    """Vidéo vue de dessus (accélérée x8) : les 30 premières minutes, ou la pointe s'il y en a."""

    def __init__(self, out_dir: Path, cfg: SimConfig, minutes: float = 30.0, speedup: int = 8):
        self.layout = sim_layout(cfg.n_lanes, cfg.open_lanes)
        self.width = frame_width(cfg.n_lanes)
        # Avec une pointe : de 10 min avant le début à 20 min après la fin.
        self.start = max(cfg.rush[0] - 600, 0) if cfg.rush else 0.0
        if cfg.rush:
            minutes = (cfg.rush[1] + 1200 - self.start) / 60
        self.limit = minutes * 60
        self.every = max(1, int(speedup))
        self.count = 0
        self.writer = cv2.VideoWriter(str(out_dir / "simulation.mp4"),
                                      cv2.VideoWriter_fourcc(*"mp4v"), cfg.fps,
                                      (self.width, 1400))
        self.messages = []

    def __call__(self, t, tracks, res):
        # Les alertes et l'état des caisses sont lus à CHAQUE image, même non dessinée.
        for a in res.alerts:
            if a.kind != "level":
                self.messages.append((t, a.message))
        for lane in self.layout.lanes:
            lane.is_open = res.open_lanes.get(lane.lane_id, lane.is_open)
        if t < self.start or t > self.start + self.limit:
            return
        self.count += 1
        if self.count % self.every:
            return
        img = np.full((1400, self.width, 3), 235, np.uint8)
        draw_lanes(img, self.layout, levels=res.levels)
        draw_tracks(img, tracks, status={i: s.value for i, s in res.queue.status.items()})
        draw_lane_counts(img, self.layout, res.queue.counts, res.queue.smoothed)
        e = res.estimates[1]
        draw_hud(img, [f"t={t / 60:5.1f} min  caisse 1 : L={e.L:g}  en caisse={e.in_service}",
                       f"mu={e.mu_per_min:.2f}/min  W={e.W_hat_s / 60:.1f} min  "
                       f"plus ancien={0 if e.oldest_wait_s is None else e.oldest_wait_s / 60:.1f} min"])
        banner = None
        if self.messages and t - self.messages[-1][0] < 60:
            banner = self.messages[-1][1]
        draw_alert_banner(img, res.store_level, banner)
        self.writer.write(img)

    def close(self):
        self.writer.release()


if __name__ == "__main__":
    main()
