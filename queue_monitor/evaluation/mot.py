"""Métriques de suivi multi-objets : MOTA, IDF1 (motmetrics) et HOTA (réimplémenté).

Vérité terrain : export CVAT « MOT 1.1 » (gt/gt.txt), une ligne par boîte :
    frame, id, x, y, w, h, not_ignored, class_id, visibility      (frames numérotées à partir de 1)
Prédictions : tracks.csv de run_tracking.py (frame = index de l'image source, à partir de 0),
converti au même format (frame + 1).

Avec vid_stride > 1, seules les images traitées sont comparées (les autres n'ont pas de
prédiction : les compter ferait chuter MOTA à tort).

HOTA (Luiten et al., IJCV 2021) suit la logique de TrackEval :
  1. score d'alignement global entre chaque identité vraie et prédite (sur toute la vidéo) ;
  2. à chaque image, appariement hongrois maximisant  alignement × IoU ;
  3. pour chaque seuil α = 0,05 … 0,95 : DetA = TP / (TP + FN + FP),
     AssA = moyenne sur les TP de  TPA / (TPA + FNA + FPA),  HOTA_α = √(DetA · AssA) ;
  4. HOTA = moyenne sur α.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

MOT_COLUMNS = ["frame", "id", "x", "y", "w", "h"]
ALPHAS = np.arange(0.05, 0.99, 0.05)


# --------------------------------------------------------------------------- formats
def load_mot(path: str | Path, keep_ignored: bool = False) -> pd.DataFrame:
    """Lit un fichier MOT 1.1 (gt.txt de CVAT). Retourne frame, id, x, y, w, h."""
    df = pd.read_csv(path, header=None)
    names = ["frame", "id", "x", "y", "w", "h", "not_ignored", "class_id", "visibility"]
    df.columns = names[:df.shape[1]] + [f"extra{i}" for i in range(df.shape[1] - len(names))]
    if not keep_ignored and "not_ignored" in df:
        df = df[df["not_ignored"] != 0]
    return df[MOT_COLUMNS].astype({"frame": int, "id": int}).reset_index(drop=True)


def tracks_to_mot(tracks_csv: str | Path) -> pd.DataFrame:
    """tracks.csv (x1, y1, x2, y2 ; frame depuis 0) -> format MOT (x, y, w, h ; frame depuis 1)."""
    df = pd.read_csv(tracks_csv)
    return pd.DataFrame({"frame": df["frame"].astype(int) + 1, "id": df["track_id"].astype(int),
                         "x": df["x1"], "y": df["y1"], "w": df["x2"] - df["x1"],
                         "h": df["y2"] - df["y1"]})


def save_mot(df: pd.DataFrame, path: str | Path) -> None:
    """Écrit au format MOT 1.1 (not_ignored = 1, classe 1, visibilité 1)."""
    out = df[MOT_COLUMNS].copy()
    out["not_ignored"], out["class_id"], out["visibility"] = 1, 1, 1.0
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, header=False, index=False, float_format="%.2f")


def restrict_frames(gt: pd.DataFrame, stride: int = 1, last_frame: int | None = None,
                    first_frame: int = 1) -> pd.DataFrame:
    """Garde les images traitées : first_frame, first_frame + stride, … (numérotation MOT)."""
    keep = (gt["frame"] - first_frame) % stride == 0
    keep &= gt["frame"] >= first_frame
    if last_frame is not None:
        keep &= gt["frame"] <= last_frame
    return gt[keep].reset_index(drop=True)


# --------------------------------------------------------------------------- IoU
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU entre boîtes (x, y, w, h) : matrice len(a) × len(b)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, None, 0], b[None, :, 0]),
                 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, None, 1], b[None, :, 1]),
                 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def _by_frame(df: pd.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    return {int(f): (g["id"].to_numpy(), g[["x", "y", "w", "h"]].to_numpy(float))
            for f, g in df.groupby("frame")}


# --------------------------------------------------------------------------- CLEAR / ID
def clear_id_metrics(gt: pd.DataFrame, pred: pd.DataFrame, iou_thr: float = 0.5) -> dict:
    """MOTA, MOTP, IDF1, IDP, IDR, changements d'identité… (bibliothèque motmetrics)."""
    import motmetrics as mm

    acc = mm.MOTAccumulator(auto_id=False)
    g, p = _by_frame(gt), _by_frame(pred)
    empty = (np.zeros(0, int), np.zeros((0, 4)))
    for f in sorted(set(g) | set(p)):
        gid, gbox = g.get(f, empty)
        pid, pbox = p.get(f, empty)
        dist = 1.0 - iou_matrix(gbox, pbox)
        dist[dist > 1.0 - iou_thr] = np.nan          # pas d'appariement possible
        acc.update(gid.tolist(), pid.tolist(), dist, frameid=f)
    mh = mm.metrics.create()
    names = ["mota", "motp", "idf1", "idp", "idr", "precision", "recall", "num_switches",
             "num_false_positives", "num_misses", "num_objects", "num_unique_objects",
             "mostly_tracked", "mostly_lost", "num_fragmentations"]
    row = mh.compute(acc, metrics=names, name="all").iloc[0]
    out = {k: (int(row[k]) if k.startswith(("num_", "mostly")) else round(float(row[k]), 4))
           for k in names}
    out["motp_iou"] = round(1.0 - out.pop("motp"), 4) if not np.isnan(row["motp"]) else None
    return out


# --------------------------------------------------------------------------- HOTA
def hota(gt: pd.DataFrame, pred: pd.DataFrame) -> dict:
    """HOTA, DetA, AssA, LocA (moyennes sur α), d'après TrackEval."""
    g, p = _by_frame(gt), _by_frame(pred)
    gt_ids = {int(i): n for n, i in enumerate(sorted(gt["id"].unique()))}
    pr_ids = {int(i): n for n, i in enumerate(sorted(pred["id"].unique()))}
    n_g, n_p = len(gt_ids), len(pr_ids)
    n_gt_dets, n_pr_dets = len(gt), len(pred)
    if n_gt_dets == 0 or n_pr_dets == 0:
        return {"hota": 0.0, "deta": 0.0, "assa": 0.0, "loca": 0.0}

    frames = sorted(set(g) | set(p))
    empty = (np.zeros(0, int), np.zeros((0, 4)))
    data = []
    potential = np.zeros((n_g, n_p))
    gt_count = np.zeros((n_g, 1))
    pr_count = np.zeros((1, n_p))
    for f in frames:
        gid, gbox = g.get(f, empty)
        pid, pbox = p.get(f, empty)
        gi = np.array([gt_ids[int(i)] for i in gid], int)
        pi = np.array([pr_ids[int(i)] for i in pid], int)
        sim = iou_matrix(gbox, pbox)
        data.append((gi, pi, sim))
        if len(gi) and len(pi):
            denom = sim.sum(0)[None] + sim.sum(1)[:, None] - sim
            potential[gi[:, None], pi[None]] += np.where(denom > 0, sim / np.maximum(denom, 1e-12),
                                                         0)
        gt_count[gi] += 1
        pr_count[0, pi] += 1
    global_align = potential / np.maximum(gt_count + pr_count - potential, 1e-12)

    n_a = len(ALPHAS)
    tp = np.zeros(n_a)
    loc = np.zeros(n_a)
    matches = np.zeros((n_a, n_g, n_p))
    for gi, pi, sim in data:
        if len(gi) == 0 or len(pi) == 0:
            continue
        score = global_align[gi[:, None], pi[None]] * sim
        rows, cols = linear_sum_assignment(-score)
        for a, alpha in enumerate(ALPHAS):
            ok = sim[rows, cols] >= alpha - np.finfo(float).eps
            r, c = rows[ok], cols[ok]
            tp[a] += len(r)
            loc[a] += sim[r, c].sum()
            matches[a, gi[r], pi[c]] += 1

    fn = n_gt_dets - tp
    fp = n_pr_dets - tp
    deta = tp / np.maximum(tp + fn + fp, 1)
    assa = np.zeros(n_a)
    for a in range(n_a):
        m = matches[a]
        ass = m / np.maximum(gt_count + pr_count - m, 1)
        assa[a] = (m * ass).sum() / max(tp[a], 1)
    hota_a = np.sqrt(deta * assa)
    loca = np.where(tp > 0, loc / np.maximum(tp, 1), 0)
    return {"hota": round(float(hota_a.mean()), 4), "deta": round(float(deta.mean()), 4),
            "assa": round(float(assa.mean()), 4), "loca": round(float(loca.mean()), 4),
            "hota_050": round(float(hota_a[np.argmin(np.abs(ALPHAS - 0.5))]), 4)}


def evaluate_mot(gt: pd.DataFrame, pred: pd.DataFrame, iou_thr: float = 0.5,
                 frames: set[int] | None = None) -> dict:
    """Toutes les métriques de suivi pour une vidéo.

    frames : images évaluées (numérotation MOT). Par défaut, l'intervalle annoté
    [première, dernière image de la vérité terrain] : les prédictions hors de la partie
    annotée (souvent 30 min sur une vidéo plus longue) ne comptent pas comme fausses alarmes.
    """
    if frames is None:
        lo, hi = gt["frame"].min(), gt["frame"].max()
        pred = pred[(pred["frame"] >= lo) & (pred["frame"] <= hi)]
    else:
        gt = gt[gt["frame"].isin(frames)]
        pred = pred[pred["frame"].isin(frames)]
    out = {"frames_gt": int(gt["frame"].nunique()), "gt_ids": int(gt["id"].nunique()),
           "pred_ids": int(pred["id"].nunique())}
    out.update(clear_id_metrics(gt, pred, iou_thr))
    out.update(hota(gt, pred))
    return out
