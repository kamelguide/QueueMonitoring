"""Phase 7 — Vignettes client / employé à partir des annotations CVAT (attribut `employee`).

Les vignettes d'une vidéo vont dans la partie (train / val / test) de cette vidéo dans le
manifeste : pas de fuite entre parties (un même employé vu en train et en test donnerait un
score trop optimiste).

Sortie (format « dossiers » d'Ultralytics pour la classification) :
  data/employees/<train|val|test>/<customer|employee>/<vidéo>_<image>_<n>.jpg

  python scripts/prepare_employee_dataset.py --manifest data/eval/manifest.yaml
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import cv2  # noqa: E402

from queue_monitor.config import resolve_path  # noqa: E402
from queue_monitor.employees import crop  # noqa: E402
from queue_monitor.evaluation.cvat import load_cvat_xml  # noqa: E402
from queue_monitor.evaluation.manifest import check_manifest, load_manifest  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", default="data/eval/manifest.yaml")
    p.add_argument("--out", default="data/employees")
    p.add_argument("--pad", type=float, default=0.10, help="marge autour de la boîte")
    p.add_argument("--min-height", type=int, default=40, help="vignettes plus petites ignorées")
    p.add_argument("--keep-occluded", action="store_true")
    p.add_argument("--track-every", type=int, default=25,
                   help="exports vidéo : 1 vignette toutes les N images par piste")
    args = p.parse_args()

    manifest = load_manifest(args.manifest)
    errors, _ = check_manifest(manifest, check_files=False)
    leaks = [e for e in errors if "fuite" in e]
    if leaks:
        sys.exit("Fuite de données dans le manifeste :\n  " + "\n  ".join(leaks))
    out = resolve_path(args.out)
    if out.exists():
        shutil.rmtree(out)
    counts: Counter = Counter()
    for v in manifest.videos:
        if not v.cvat_dir:
            continue
        boxes = load_cvat_xml(resolve_path(v.cvat_dir), track_every=args.track_every)
        cache: dict[Path, object] = {}
        for i, b in enumerate(boxes):
            if b.occluded and not args.keep_occluded:
                continue
            if b.box[3] - b.box[1] < args.min_height:
                continue
            if b.image not in cache:
                cache = {b.image: cv2.imread(str(b.image))}
            img = cache[b.image]
            c = crop(img, b.box, args.pad) if img is not None else None
            if c is None:
                continue
            cls = "employee" if b.employee else "customer"
            d = out / v.split / cls
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"{v.id}_{b.frame:06d}_{i}.jpg"), c)
            counts[(v.split, cls)] += 1
    if not counts:
        sys.exit("Aucune vignette : renseignez cvat_dir dans le manifeste (export CVAT XML "
                 "avec images, attribut employee).")
    for split in ("train", "val", "test"):
        c, e = counts[(split, "customer")], counts[(split, "employee")]
        if c + e:
            print(f"{split:<5} clients={c:5d}  employés={e:5d}  ({e / (c + e):.0%} d'employés)")
    if not counts[("val", "employee")]:
        print("  ! aucun employé en validation : le seuil ne pourra pas être choisi.")
    print(f"Vignettes : {out}")


if __name__ == "__main__":
    main()
