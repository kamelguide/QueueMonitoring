"""Journal SQLite des sessions : mesures par caisse, événements, alertes.

Une base unique (data/monitor.db) contient toutes les sessions. Chaque ligne porte l'heure
« murale » (wall = début de session + temps vidéo) pour calculer les heures de pointe.
Mode WAL : le tableau de bord peut lire pendant que la session écrit.
"""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timedelta
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_wall TEXT NOT NULL,
    ended_wall TEXT,
    kind TEXT NOT NULL,           -- video | camera | simulation
    source TEXT NOT NULL,
    lanes TEXT,
    settings TEXT
);
CREATE TABLE IF NOT EXISTS metrics (
    session_id INTEGER, wall TEXT, t REAL, lane_id INTEGER, is_open INTEGER, level TEXT,
    members INTEGER, L REAL, in_service INTEGER, mu REAL, W_hat_s REAL, oldest_wait_s REAL
);
CREATE TABLE IF NOT EXISTS events (
    session_id INTEGER, wall TEXT, t REAL, kind TEXT, track_id INTEGER, lane_id INTEGER,
    entered_at REAL, wait_s REAL, detail TEXT
);
CREATE TABLE IF NOT EXISTS alerts (
    session_id INTEGER, wall TEXT, t REAL, kind TEXT, lane_id INTEGER, target_lane INTEGER,
    level TEXT, message TEXT, reason TEXT
);
CREATE INDEX IF NOT EXISTS idx_metrics ON metrics(session_id, t);
CREATE INDEX IF NOT EXISTS idx_events ON events(session_id, t);
CREATE INDEX IF NOT EXISTS idx_alerts ON alerts(session_id, t);
"""


def connect(db_path: str | Path) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    return conn


class SqliteRecorder:
    """Même interface que QueueRecorder : write(AnalyticsResult), close().

    À créer dans le fil d'exécution qui écrit (contrainte de sqlite3).
    """

    def __init__(self, db_path: str | Path, kind: str, source: str, lanes: str | None,
                 settings: dict, clock_start: datetime, period_s: float = 1.0,
                 commit_every_s: float = 2.0):
        self.conn = connect(db_path)
        self.clock_start = clock_start
        self.period_s = period_s
        self.commit_every_s = commit_every_s
        cur = self.conn.execute(
            "INSERT INTO sessions (started_wall, kind, source, lanes, settings) "
            "VALUES (?, ?, ?, ?, ?)",
            (clock_start.isoformat(timespec="seconds"), kind, source, lanes,
             json.dumps(settings, ensure_ascii=False)))
        self.session_id = cur.lastrowid
        self.conn.commit()
        self._next_metrics_t: float | None = None
        self._last_commit = time.monotonic()

    def wall(self, t: float) -> str:
        return (self.clock_start + timedelta(seconds=t)).isoformat(timespec="seconds")

    def write(self, result) -> None:
        q = result.queue
        t = q.timestamp
        sid = self.session_id
        if q.events:
            self.conn.executemany(
                "INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?)",
                [(sid, self.wall(e.time_s), e.time_s, e.kind, e.track_id, e.lane_id,
                  e.entered_at, e.wait_s, e.detail) for e in q.events])
        if result.alerts:
            self.conn.executemany(
                "INSERT INTO alerts VALUES (?,?,?,?,?,?,?,?,?)",
                [(sid, self.wall(a.time_s), a.time_s, a.kind, a.lane_id, a.target_lane,
                  a.level, a.message, a.reason) for a in result.alerts])
        if self._next_metrics_t is None or t >= self._next_metrics_t:
            self._next_metrics_t = t + self.period_s
            rows = []
            for k, e in result.estimates.items():
                level = result.levels.get(k)
                rows.append((sid, self.wall(t), t, k, int(result.open_lanes.get(k, True)),
                             getattr(level, "name", str(level)), e.members, e.L, e.in_service,
                             e.mu_per_min, e.W_hat_s, e.oldest_wait_s))
            self.conn.executemany("INSERT INTO metrics VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        if time.monotonic() - self._last_commit >= self.commit_every_s:
            self.conn.commit()
            self._last_commit = time.monotonic()

    def close(self, end_t: float | None = None) -> None:
        if end_t is not None:
            self.conn.execute("UPDATE sessions SET ended_wall=? WHERE id=?",
                              (self.wall(end_t), self.session_id))
        self.conn.commit()
        self.conn.close()
