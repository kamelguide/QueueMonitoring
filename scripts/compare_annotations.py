"""Phase 6 — Accord entre deux annotateurs (contrôle croisé sur 10 % des données).

  gt.txt (MOT 1.1)   : l'annotateur B est évalué comme un « suivi » face à A -> MOTA, IDF1, HOTA
  events_gt.csv      : appariement des instants (entrée, début de service, sortie) à ± --tol s

Règle pratique : si l'accord entre humains est faible (ex. IDF1 < 0,9 ou plus de 10 % des
instants hors tolérance), préciser le guide d'annotation AVANT d'annoter le reste.

  python scripts/compare_annotations.py A/gt/gt.txt B/gt/gt.txt
  python scripts/compare_annotations.py A/events_gt.csv B/events_gt.csv --tol 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402

from queue_monitor.evaluation.mot import evaluate_mot, load_mot  # noqa: E402
from queue_monitor.evaluation.operations import load_events_gt, match_times  # noqa: E402


def compare_events(a_path, b_path, tol: float) -> dict:
    a, b = load_events_gt(a_path), load_events_gt(b_path)
    out = {"customers_a": len(a), "customers_b": len(b),
           "outcomes_a": {o: sum(c.outcome == o for c in a) for o in
                          ("served", "abandon", "unfinished")},
           "outcomes_b": {o: sum(c.outcome == o for c in b) for o in
                          ("served", "abandon", "unfinished")}}
    for field in ("t_enter_queue", "t_service_start", "t_leave"):
        matched, diffs, n_a, n_b = 0, [], 0, 0
        for lane in sorted({c.lane_id for c in a + b}):
            ta = [getattr(c, field) for c in a if c.lane_id == lane
                  and getattr(c, field) is not None]
            tb = [getattr(c, field) for c in b if c.lane_id == lane
                  and getattr(c, field) is not None]
            pairs = match_times(ta, tb, tol)
            matched += len(pairs)
            diffs += [tb[j] - ta[i] for i, j in pairs]
            n_a, n_b = n_a + len(ta), n_b + len(tb)
        out[field] = {"n_a": n_a, "n_b": n_b, "matched": matched,
                      "agreement": round(2 * matched / (n_a + n_b), 3) if n_a + n_b else None,
                      "mean_abs_diff_s": round(float(np.mean(np.abs(diffs))), 2)
                      if diffs else None}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a", help="annotation de référence (annotateur A)")
    p.add_argument("b", help="annotation à comparer (annotateur B)")
    p.add_argument("--tol", type=float, default=2.0, help="tolérance en secondes (événements)")
    args = p.parse_args()
    if Path(args.a).suffix.lower() == ".csv":
        res = compare_events(args.a, args.b, args.tol)
    else:
        res = evaluate_mot(load_mot(args.a), load_mot(args.b))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
