"""Phase 7 — Effet des employés sur les files, et de leur exclusion (simulation).

Des employés s'arrêtent 20 à 120 s au bord d'une file (rangement). Sans filtre, les règles de la
phase 2 les comptent comme clients. On compare, un facteur à la fois :
  - pas d'employé (référence) ;
  - employés, sans filtre ;
  - filtre avec un classifieur imparfait (justesse par vignette 70 / 85 / 95 / 100 %) et vote ;
  - filtre à 85 % SANS vote (décision sur une seule vignette).

  python scripts/simulate_employees.py --hours 3 --seeds 3
Sortie : runs/<nom>/report.md + report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402

from queue_monitor import PROJECT_ROOT  # noqa: E402
from queue_monitor.config import load_settings  # noqa: E402
from queue_monitor.employees import (  # noqa: E402
    EmployeeFilter, EmployeeSettings, SimulatedClassifier,
)
from queue_monitor.sim.evaluate import run_and_evaluate  # noqa: E402
from queue_monitor.sim.simulator import SimConfig  # noqa: E402

BASE = SimConfig(arrival_per_min=0.8)


def make(accuracy: float, votes: bool = True):
    def factory(sim):
        s = EmployeeSettings(enabled=True, threshold=0.5)
        if not votes:
            s.min_votes = s.max_votes = 1
        return EmployeeFilter(s, SimulatedClassifier(sim.is_employee_track, accuracy,
                                                     seed=sim.cfg.seed))
    return factory


CONDITIONS = {
    "sans_employes": (0.0, None),
    "employes_sans_filtre": (6.0, None),
    "filtre_70": (6.0, make(0.70)),
    "filtre_85": (6.0, make(0.85)),
    "filtre_95": (6.0, make(0.95)),
    "filtre_parfait": (6.0, make(1.0)),
    "filtre_85_sans_vote": (6.0, make(0.85, votes=False)),
}

# (titre, extraction, format)
METRICS = [
    ("MAE L", lambda r: r["count_error"]["L_median_mae"], "{:.3f}"),
    ("Pistes employés entrées en file", lambda r: r["employees"]["employee_tracks_joined_queue"],
     "{:.1f}"),
    ("Pistes clients exclues à tort", lambda r: r["employees"]["customer_tracks_excluded"],
     "{:.1f}"),
    ("Clients servis détectés", lambda r: r["customers"]["detection_rate"], "{:.1%}"),
    ("MAE attente mesurée (s)", lambda r: r["measured_wait_error"].get("mae_s"), "{:.1f}"),
    ("Erreur μ̂", lambda r: r["mu_per_min"]["relative_error_mean"], "{:.1%}"),
    ("Demandes d'ouverture / h", lambda r: r["alerts"]["requests"] / r["_hours"], "{:.2f}"),
    ("Fausses demandes / h", lambda r: r["alerts"]["false_requests_per_hour"], "{:.2f}"),
]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hours", type=float, default=3.0)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--name", default="sim_phase7_employes")
    args = p.parse_args()
    s = load_settings()
    out_dir = PROJECT_ROOT / "runs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for name, (per_hour, factory) in CONDITIONS.items():
        runs = []
        for seed in range(args.seeds):
            cfg = replace(BASE, duration_s=args.hours * 3600, seed=seed,
                          employees_per_hour=per_hour)
            r = run_and_evaluate(cfg, s.queue, s.estimation, s.alerts, make_filter=factory)
            r["_hours"] = args.hours
            r.pop("config", None)
            runs.append(r)
        results[name] = runs
        means = [float(np.mean([f(r) for r in runs if f(r) is not None])) for _, f, _ in METRICS]
        print(f"{name:<22} " + "  ".join(f"{t}={fmt.format(m)}" for (t, _, fmt), m in
                                       zip(METRICS, means)))

    lines = [f"# Phase 7 — Employés dans les files ({args.hours:g} h × {args.seeds} graines, "
             f"λ = {BASE.arrival_per_min}/min, 6 employés/h, 20–120 s au bord de la file)", "",
             "| Condition | " + " | ".join(t for t, _, _ in METRICS) + " |",
             "|---|" + "---|" * len(METRICS)]
    for name, runs in results.items():
        cells = []
        for _, f, fmt in METRICS:
            vals = [f(r) for r in runs if f(r) is not None]
            cells.append(fmt.format(float(np.mean(vals))) if vals else "–")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False,
                                                    default=str), encoding="utf-8")
    print(f"Rapport : {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
