"""Statistiques de service à partir du journal SQLite (tableau de bord, rapports)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd


def _read(conn, sql, params=()) -> pd.DataFrame:
    return pd.read_sql_query(sql, conn, params=params)


def sessions(db_path: str | Path) -> pd.DataFrame:
    if not Path(db_path).exists():
        return pd.DataFrame()
    with sqlite3.connect(str(db_path)) as conn:
        return _read(conn, "SELECT s.id, s.started_wall, s.ended_wall, s.kind, s.source, s.lanes, "
                           "(SELECT MAX(t) FROM metrics m WHERE m.session_id = s.id) AS duration_s "
                           "FROM sessions s ORDER BY s.id DESC")


def load_session(db_path: str | Path, session_id: int) -> dict[str, pd.DataFrame]:
    with sqlite3.connect(str(db_path)) as conn:
        out = {name: _read(conn, f"SELECT * FROM {name} WHERE session_id = ? ORDER BY t",
                           (session_id,))
               for name in ("metrics", "events", "alerts")}
    for df in out.values():
        if "wall" in df:
            df["wall"] = pd.to_datetime(df["wall"])
    return out


def session_kpis(data: dict[str, pd.DataFrame]) -> dict:
    """Indicateurs de service : attente, débit, charge, alertes, réactivité."""
    m, ev, al = data["metrics"], data["events"], data["alerts"]
    served = ev[ev.kind == "served"]
    waits = served.wait_s.dropna()
    out = {
        "duration_min": round(float(m.t.max()) / 60, 1) if len(m) else 0.0,
        "served": int(len(served)),
        "wait_mean_s": round(float(waits.mean()), 1) if len(waits) else None,
        "wait_p90_s": round(float(waits.quantile(0.9)), 1) if len(waits) else None,
        "wait_max_s": round(float(waits.max()), 1) if len(waits) else None,
        "share_over_5min": round(float((waits >= 300).mean()), 3) if len(waits) else None,
        "abandons": int((ev.kind == "abandon").sum()),
        "alerts": {k: int(v) for k, v in al[al.kind != "level"].kind.value_counts().items()},
    }
    # Réactivité : demande d'ouverture -> confirmation de l'employé.
    delays = []
    pending = None
    for row in al.itertuples():
        if row.kind == "open_lane":
            pending = row.t
        elif row.kind == "confirmed" and pending is not None:
            delays.append(row.t - pending)
            pending = None
        elif row.kind in ("resolved", "dismissed"):
            pending = None
    out["confirm_delay_mean_s"] = round(sum(delays) / len(delays), 1) if delays else None
    return out


def per_lane(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Par caisse : clients servis, attente moyenne, L moyen, μ̂ moyen, part du temps par niveau."""
    m, ev = data["metrics"], data["events"]
    if m.empty:
        return pd.DataFrame()
    opened = m[m.is_open == 1]
    rows = []
    for lane, g in opened.groupby("lane_id"):
        served = ev[(ev.kind == "served") & (ev.lane_id == lane)]
        levels = g.level.value_counts(normalize=True)
        rows.append({
            "caisse": int(lane),
            "servis": int(len(served)),
            "attente moy. (s)": round(float(served.wait_s.mean()), 1) if len(served) else None,
            "L moyen": round(float(g.L.mean()), 2),
            "μ̂ moyen (/min)": round(float(g.mu.mean()), 2),
            "% NORMAL": round(100 * float(levels.get("NORMAL", 0)), 1),
            "% BUSY": round(100 * float(levels.get("BUSY", 0)), 1),
            "% CRITICAL": round(100 * float(levels.get("CRITICAL", 0)), 1),
            "ouverte (min)": round(len(g) / 60, 1),
        })
    return pd.DataFrame(rows)


def arrivals_by_hour(data: dict[str, pd.DataFrame], clock_start) -> pd.DataFrame:
    """Arrivées en file par heure (heures de pointe) : heure d'entrée de chaque client
    servi, abandonné ou perdu (un client = un événement de fin)."""
    ev = data["events"]
    ends = ev[ev.kind.isin(["served", "abandon", "lost"]) & ev.entered_at.notna()]
    if ends.empty:
        return pd.DataFrame(columns=["heure", "arrivees"])
    entry = pd.to_datetime(clock_start) + pd.to_timedelta(ends.entered_at, unit="s")
    counts = entry.dt.floor("h").value_counts().sort_index()
    return pd.DataFrame({"heure": counts.index, "arrivees": counts.values})
