"""Phase 7 — Classifieur client / employé : transfert puis fine-tuning (méthode du cours).

  Étape 1 (transfert)    YOLOv8n-cls pré-entraîné ImageNet, couches de base GELÉES,
                         seule la tête de classification apprend (lr 1e-3).
  Étape 2 (fine-tuning)  on repart du meilleur modèle de l'étape 1, tout est dégelé,
                         petit taux d'apprentissage (lr 1e-4) pour ne pas « oublier ».
  Seuil                  choisi sur la VALIDATION : le plus grand rappel employé tel que la
                         précision employé >= --target-precision (exclure un vrai client à tort
                         fausse la file ; laisser passer un employé aussi, mais le vote par
                         piste rattrape une partie des erreurs). À défaut : meilleur F1.
Le test n'est pas utilisé ici : il est évalué une seule fois avec scripts/evaluate.py.

Sorties : runs/employees/<nom>/stage1, stage2 (Ultralytics), experiment.json (paramètres,
scores des deux étapes sur la validation, seuil) à recopier dans config/settings.yaml.

  python scripts/prepare_employee_dataset.py
  python scripts/train_employee_classifier.py --name essai1
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402

from queue_monitor import PROJECT_ROOT  # noqa: E402
from queue_monitor.config import resolve_path  # noqa: E402
from queue_monitor.employees import EmployeeClassifier  # noqa: E402


def val_scores(weights: Path, data: Path, imgsz: int, split: str = "val"):
    """Probabilités « employé » et vraies classes sur une partie."""
    import cv2

    clf = EmployeeClassifier(str(weights), imgsz)
    probs, labels = [], []
    for cls in ("customer", "employee"):
        files = sorted((data / split / cls).glob("*.jpg"))
        for i in range(0, len(files), 64):
            crops = [cv2.imread(str(f)) for f in files[i:i + 64]]
            probs += clf(crops)
            labels += [cls == "employee"] * len(crops)
    return np.array(probs), np.array(labels, dtype=bool)


def pr_table(probs, labels) -> list[dict]:
    rows = []
    for th in np.round(np.arange(0.05, 0.96, 0.05), 2):
        pred = probs >= th
        tp = int((pred & labels).sum())
        fp = int((pred & ~labels).sum())
        fn = int((~pred & labels).sum())
        prec = tp / (tp + fp) if tp + fp else 1.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({"threshold": float(th), "precision": round(prec, 4),
                     "recall": round(rec, 4), "f1": round(f1, 4),
                     "accuracy": round(float((pred == labels).mean()), 4)})
    return rows


def choose_threshold(rows, target_precision: float) -> dict:
    ok = [r for r in rows if r["precision"] >= target_precision and r["recall"] > 0]
    if ok:
        best = max(ok, key=lambda r: (r["recall"], -r["threshold"]))
        return {**best, "rule": f"rappel max avec précision >= {target_precision}"}
    best = max(rows, key=lambda r: r["f1"])
    return {**best, "rule": "meilleur F1 (précision cible inatteignable)"}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/employees")
    p.add_argument("--name", default=f"{datetime.now():%Y%m%d_%H%M%S}")
    p.add_argument("--model", default="yolov8n-cls.pt")
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--epochs-frozen", type=int, default=15)
    p.add_argument("--epochs-finetune", type=int, default=15)
    p.add_argument("--lr-frozen", type=float, default=1e-3)
    p.add_argument("--lr-finetune", type=float, default=1e-4)
    p.add_argument("--freeze", type=int, default=9,
                   help="couches gelées à l'étape 1 (9 = tout sauf la tête pour v8n-cls)")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--target-precision", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    from ultralytics import YOLO

    data = resolve_path(args.data)
    for split in ("train", "val"):
        for cls in ("customer", "employee"):
            if not any((data / split / cls).glob("*.jpg")):
                sys.exit(f"Pas de vignettes dans {data / split / cls} "
                         "(lancez scripts/prepare_employee_dataset.py)")
    project = PROJECT_ROOT / "runs" / "employees" / args.name
    common = dict(data=str(data), imgsz=args.imgsz, batch=args.batch, seed=args.seed,
                  deterministic=True, project=str(project), exist_ok=True, plots=False,
                  optimizer="AdamW", device=args.device, verbose=False,
                  # Augmentations modérées : la tenue (couleur) est l'indice principal,
                  # donc pas de changement de teinte.
                  hsv_h=0.0, hsv_s=0.3, hsv_v=0.3, fliplr=0.5)

    print("Étape 1 : transfert (base gelée)")
    YOLO(args.model).train(name="stage1", epochs=args.epochs_frozen, lr0=args.lr_frozen,
                           freeze=args.freeze, **common)
    w1 = project / "stage1" / "weights" / "best.pt"
    print("Étape 2 : fine-tuning (tout dégelé, petit taux d'apprentissage)")
    YOLO(str(w1)).train(name="stage2", epochs=args.epochs_finetune, lr0=args.lr_finetune,
                        **common)
    w2 = project / "stage2" / "weights" / "best.pt"

    report = {"args": vars(args), "stages": {}}
    for stage, w in (("stage1_transfert", w1), ("stage2_finetuning", w2)):
        probs, labels = val_scores(w, data, args.imgsz)
        rows = pr_table(probs, labels)
        report["stages"][stage] = {
            "weights": str(w.relative_to(PROJECT_ROOT)),
            "val_crops": int(len(labels)), "val_employees": int(labels.sum()),
            "accuracy_at_0.5": next(r["accuracy"] for r in rows if r["threshold"] == 0.5),
            "chosen": choose_threshold(rows, args.target_precision), "pr_table": rows}
    # Étape retenue : meilleur F1 au seuil choisi, sur la validation (un seul facteur : l'étape).
    best = max(report["stages"], key=lambda k: report["stages"][k]["chosen"]["f1"])
    report["selected"] = {"stage": best, "weights": report["stages"][best]["weights"],
                          "threshold": report["stages"][best]["chosen"]["threshold"]}
    (project / "experiment.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    for k, st in report["stages"].items():
        c = st["chosen"]
        print(f"{k:<20} justesse@0.5={st['accuracy_at_0.5']:.3f}  seuil={c['threshold']:.2f} "
              f"précision={c['precision']:.3f} rappel={c['recall']:.3f} F1={c['f1']:.3f}")
    sel = report["selected"]
    print(f"\nÀ reporter dans config/settings.yaml (section employees) :\n"
          f"  enabled: true\n  weights: {Path(sel['weights']).as_posix()}\n"
          f"  threshold: {sel['threshold']}")


if __name__ == "__main__":
    main()
