"""Phase 5 — Interface Streamlit : direct, réponse de l'employé, tableau de bord, zones.

Lancer :  .venv\\Scripts\\streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from datetime import datetime, time as dtime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import yaml  # noqa: E402

from queue_monitor.config import load_lanes, load_settings, resolve_path  # noqa: E402
from queue_monitor.privacy import PrivacySettings  # noqa: E402
from queue_monitor.session import (  # noqa: E402
    DEFAULT_DB, MonitorSession, SessionConfig, list_lane_files, list_videos,
)
from queue_monitor.sim import SimConfig  # noqa: E402
from queue_monitor.storage import load_session, session_kpis, sessions  # noqa: E402
from queue_monitor.storage.reports import arrivals_by_hour, per_lane  # noqa: E402
from queue_monitor.visualization import draw_lanes  # noqa: E402
from queue_monitor.zones.lanes import Lane, LaneLayout  # noqa: E402

# Palette (skill dataviz) : une couleur fixe par caisse, couleurs d'état réservées aux niveaux.
LANE_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
LEVEL_STYLE = {  # couleur d'état + icône + libellé : jamais la couleur seule
    "NORMAL": ("#0aac23", "🟢", "Normal"),
    "BUSY": ("#fbb315", "🟠", "Chargée"),
    "CRITICAL": ("#dc3c3d", "🔴", "Critique"),
    "REMIND": ("#dc3c3d", "🔔", "Rappel"),
}

SIM_SCENARIOS = {
    "Heure de pointe, 2 caisses (caisse 2 fermée)": SimConfig(
        n_lanes=2, open_lanes=(1,), arrival_per_min=0.7, rush=(1200.0, 3000.0, 2.2),
        duration_s=3 * 3600),
    "Journée calme, 1 caisse": SimConfig(arrival_per_min=0.5, duration_s=8 * 3600),
    "Forte charge, 3 caisses (2 et 3 fermées)": SimConfig(
        n_lanes=3, open_lanes=(1,), arrival_per_min=1.6, duration_s=3 * 3600),
}

st.set_page_config(page_title="Files d'attente aux caisses", page_icon="🛒", layout="wide")


def settings():
    if "settings" not in st.session_state:
        st.session_state.settings = load_settings()
    return st.session_state.settings


def current() -> MonitorSession | None:
    return st.session_state.get("session")


def fmt_min(seconds) -> str:
    if seconds is None or (isinstance(seconds, float) and np.isnan(seconds)):
        return "–"
    m, s = divmod(int(round(seconds)), 60)
    return f"{m} min {s:02d} s" if m else f"{s} s"


# ===================================================================== barre latérale
def sidebar() -> None:
    s = settings()
    st.sidebar.title("🛒 Files aux caisses")
    sess = current()
    running = sess is not None and sess.running

    st.sidebar.subheader("Source")
    kind = st.sidebar.radio("Type", ["Simulation", "Vidéo", "Caméra"], horizontal=True,
                            disabled=running,
                            help="Simulation : caisses virtuelles avec de vraies files, "
                                 "pour la démonstration sans vidéo.")
    cfg_kwargs = {}
    if kind == "Simulation":
        name = st.sidebar.selectbox("Scénario", list(SIM_SCENARIOS), disabled=running)
        cfg_kwargs = dict(kind="simulation", source=name, sim_config=SIM_SCENARIOS[name])
        speed = st.sidebar.slider("Vitesse (x temps réel)", 1, 60, 20, disabled=running)
    else:
        if kind == "Vidéo":
            videos = list_videos()
            upload = st.sidebar.file_uploader("Ajouter une vidéo", type=["mp4", "avi", "mov"],
                                              disabled=running)
            if upload is not None:
                dest = ROOT / "data" / "videos" / "uploads" / upload.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    dest.write_bytes(upload.getbuffer())
                videos = list_videos()
            source = st.sidebar.selectbox("Vidéo", videos, disabled=running)
            speed = st.sidebar.slider("Vitesse de lecture", 0.25, 4.0, 1.0, 0.25,
                                      disabled=running)
        else:
            source = st.sidebar.text_input("Index de la caméra", "0", disabled=running)
            speed = 1.0
        lanes = st.sidebar.selectbox("Zones des caisses", list_lane_files(), disabled=running,
                                     help="Créer / modifier dans l'onglet « Zones ».")
        cfg_kwargs = dict(kind="video" if kind == "Vidéo" else "camera", source=source,
                          lanes_path=lanes)

    start_time = st.sidebar.time_input("Heure de début (horloge des statistiques)",
                                       dtime(11, 0) if kind == "Simulation"
                                       else datetime.now().time().replace(second=0,
                                                                          microsecond=0),
                                       disabled=running)
    blur = st.sidebar.checkbox("Flouter les visages", value=s.privacy.blur_faces,
                               disabled=running or kind == "Simulation")

    c1, c2 = st.sidebar.columns(2)
    if c1.button("▶ Démarrer", disabled=running, width="stretch", type="primary"):
        privacy = PrivacySettings(blur, s.privacy.head_ratio, s.privacy.pixel_blocks)
        cfg = SessionConfig(settings=s, privacy=privacy, speed=float(speed),
                            clock_start=datetime.combine(datetime.now().date(), start_time),
                            db_path=DEFAULT_DB, **cfg_kwargs)
        st.session_state.session = MonitorSession(cfg)
        st.session_state.session.start()
        st.rerun()
    if c2.button("■ Arrêter", disabled=not running, width="stretch"):
        sess.stop()
        sess.join(5)
        st.rerun()

    with st.sidebar.expander("Seuils d'alerte", expanded=False):
        a = s.alerts
        values = {
            "busy_L": st.number_input("BUSY : L ≥", 1.0, 20.0, float(a.busy_L), 1.0),
            "busy_hold_s": st.number_input("... pendant (s)", 0.0, 600.0, float(a.busy_hold_s), 5.0),
            "critical_L": st.number_input("CRITICAL : L ≥", 1.0, 30.0, float(a.critical_L), 1.0),
            "critical_wait_s": 60 * st.number_input("... ou attente prédite ≥ (min)", 1.0, 30.0,
                                                    float(a.critical_wait_s) / 60, 0.5),
            "critical_hold_s": st.number_input("... maintenu (s)", 0.0, 600.0,
                                               float(a.critical_hold_s), 5.0),
            "remind_after_s": st.number_input("Rappel sans confirmation après (s)", 30.0, 900.0,
                                              float(a.remind_after_s), 10.0),
            "cooldown_after_open_s": st.number_input("Pause après ouverture (s)", 0.0, 1800.0,
                                                     float(a.cooldown_after_open_s), 30.0),
        }
        if st.button("Appliquer", width="stretch",
                     help="S'applique tout de suite à la session en cours et aux suivantes "
                          "(pas enregistré dans config/settings.yaml)."):
            if values["critical_L"] < values["busy_L"]:
                st.error("Le seuil CRITICAL doit être ≥ au seuil BUSY.")
            else:
                for k, v in values.items():
                    setattr(a, k, v)
                    if running:
                        sess.set_alert_rule(k, v)
                st.success("Seuils appliqués.")


# ======================================================================= onglet direct
@st.fragment(run_every=0.5)
def live_view() -> None:
    sess = current()
    if sess is None:
        st.info("Choisissez une source dans la barre latérale puis **▶ Démarrer**. "
                "Sans vidéo de caisses, la **simulation « Heure de pointe »** montre toute la "
                "boucle : alerte → confirmation → ouverture de la caisse.")
        return
    snap = sess.snapshot()
    status = snap.get("status")
    if status == "error":
        st.error(f"Erreur : {snap.get('message')}")
        with st.expander("Détail"):
            st.code(snap.get("trace", ""))
        return
    if "frame" not in snap:
        st.info(snap.get("message", "Démarrage..."))
        return

    left, right = st.columns([3, 2], gap="medium")
    with left:
        st.image(snap["frame"], width="stretch",
                 caption=f"{snap.get('wall', '')[11:]}  ·  {snap.get('fps', 0):.1f} images/s"
                         + ("  ·  session terminée" if status == "finished" else ""))
    with right:
        store = snap.get("store_level", "NORMAL")
        color, icon, label = LEVEL_STYLE.get(store, LEVEL_STYLE["NORMAL"])
        banner = snap.get("banner")
        box = {"NORMAL": st.success, "BUSY": st.warning}.get(store, st.error)
        box(f"{icon} **{label}**" + (f" — {banner}" if banner else ""))

        pending = snap.get("pending")
        if pending and pending.get("target_lane"):
            target = pending["target_lane"]
            b1, b2 = st.columns(2)
            if b1.button(f"✅ Caisse {target} ouverte", type="primary",
                         width="stretch", key=f"ok{target}"):
                sess.send("confirm", target)
            if b2.button("✖ Refuser", width="stretch", key="dismiss"):
                sess.send("dismiss")
        elif snap.get("cooldown_s", 0) > 0:
            st.caption(f"Pause après ouverture : encore {fmt_min(snap['cooldown_s'])} "
                       "sans nouvelle demande.")

        names = snap.get("lane_names", {})
        for k, e in sorted(snap.get("estimates", {}).items()):
            is_open = snap.get("open_lanes", {}).get(k, True)
            lvl = snap.get("levels", {}).get(k, "NORMAL")
            _, licon, llabel = LEVEL_STYLE.get(lvl, LEVEL_STYLE["NORMAL"])
            with st.container(border=True):
                head, action = st.columns([3, 1])
                head.markdown(f"**{names.get(k, f'Caisse {k}')}** — "
                              + (f"{licon} {llabel}" if is_open else "⚪ Fermée"))
                if action.button("Fermer" if is_open else "Ouvrir", key=f"tg{k}",
                                 width="stretch"):
                    sess.send("close" if is_open else "confirm", k)
                if is_open:
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("En file (L)", f"{e['L']:g}")
                    m2.metric("Attente prédite", fmt_min(e["W_hat_s"]))
                    m3.metric("Plus ancien", fmt_min(e["oldest_wait_s"]))
                    m4.metric("Débit μ̂", f"{e['mu_per_min']:.2f}/min")

        alerts = snap.get("recent_alerts", [])
        if alerts:
            st.markdown("**Dernières alertes**")
            st.dataframe(pd.DataFrame(alerts[:8]), hide_index=True, width="stretch")


# ================================================================ tableau de bord
def dashboard() -> None:
    table = sessions(DEFAULT_DB)
    if table.empty:
        st.info("Aucune session enregistrée pour l'instant.")
        return
    labels = {r.id: f"#{r.id} · {r.started_wall.replace('T', ' ')} · {r.kind} · "
                    f"{Path(str(r.source)).name} · {fmt_min(r.duration_s)}"
              for r in table.itertuples()}
    c1, c2 = st.columns([4, 1])
    sid = c1.selectbox("Session", list(labels), format_func=labels.get)
    c2.button("↻ Actualiser", width="stretch")
    data = load_session(DEFAULT_DB, sid)
    if data["metrics"].empty:
        st.info("Session sans mesures.")
        return
    started = table.set_index("id").loc[sid, "started_wall"]
    k = session_kpis(data)

    m = st.columns(6)
    m[0].metric("Clients servis", k["served"])
    m[1].metric("Attente moyenne", fmt_min(k["wait_mean_s"]))
    m[2].metric("Attente P90", fmt_min(k["wait_p90_s"]))
    m[3].metric("Attente > 5 min", "–" if k["share_over_5min"] is None
                else f"{100 * k['share_over_5min']:.1f} %")
    m[4].metric("Demandes d'ouverture", k["alerts"].get("open_lane", 0))
    m[5].metric("Délai de confirmation", fmt_min(k["confirm_delay_mean_s"]))

    met = data["metrics"].copy()
    met["caisse"] = "Caisse " + met.lane_id.astype(str)
    lanes_sorted = sorted(met.caisse.unique(), key=lambda x: int(x.split()[-1]))
    color = alt.Scale(domain=lanes_sorted, range=LANE_COLORS[:len(lanes_sorted)])
    hover = alt.selection_point(fields=["wall"], nearest=True, on="pointerover", empty=False)

    def line(df, y, title, y_title):
        base = alt.Chart(df).encode(
            x=alt.X("wall:T", title=None),
            y=alt.Y(f"{y}:Q", title=y_title),
            color=alt.Color("caisse:N", scale=color, legend=alt.Legend(orient="top", title=None)))
        lines = base.mark_line(strokeWidth=2)
        points = base.mark_point(size=60, filled=True).encode(
            opacity=alt.condition(hover, alt.value(1), alt.value(0)),
            tooltip=[alt.Tooltip("wall:T", title="Heure", format="%H:%M:%S"),
                     alt.Tooltip("caisse:N"), alt.Tooltip(f"{y}:Q", title=y_title, format=".1f")]
        ).add_params(hover)
        rule = alt.Chart(df).mark_rule(color="#999", strokeWidth=1).encode(
            x="wall:T").transform_filter(hover)
        return (lines + points + rule).properties(title=title, height=260)

    # Une seule échelle par graphique (jamais de double axe).
    met["W_min"] = met.W_hat_s / 60
    opened = met[met.is_open == 1]
    g1, g2 = st.columns(2)
    g1.altair_chart(line(opened, "L", "Personnes en file (L, médiane 15 s)", "personnes"),
                    width="stretch")
    g2.altair_chart(line(opened, "W_min", "Attente prédite pour un nouvel arrivant",
                         "minutes"), width="stretch")

    g3, g4 = st.columns(2)
    hours = arrivals_by_hour(data, started)
    if not hours.empty:
        peak = hours.loc[hours.arrivees.idxmax(), "heure"]
        bars = alt.Chart(hours).mark_bar(color=LANE_COLORS[0], cornerRadiusTopLeft=4,
                                         cornerRadiusTopRight=4).encode(
            x=alt.X("heure:T", title=None, timeUnit="hours"),
            y=alt.Y("arrivees:Q", title="clients"),
            tooltip=[alt.Tooltip("heure:T", title="Heure", format="%H:00"),
                     alt.Tooltip("arrivees:Q", title="Arrivées")])
        g3.altair_chart(bars.properties(
            title=f"Arrivées par heure — pointe : {pd.Timestamp(peak):%H:00}", height=260),
            width="stretch")

    lanes_tbl = per_lane(data)
    if not lanes_tbl.empty:
        share = lanes_tbl.melt(id_vars="caisse", value_vars=["% NORMAL", "% BUSY", "% CRITICAL"],
                               var_name="niveau", value_name="pct")
        share["niveau"] = share.niveau.str.replace("% ", "")
        share["libellé"] = share.niveau.map(lambda n: f"{LEVEL_STYLE[n][1]} {LEVEL_STYLE[n][2]}")
        share["caisse"] = "Caisse " + share.caisse.astype(str)
        order = ["NORMAL", "BUSY", "CRITICAL"]
        stacked = alt.Chart(share).mark_bar(stroke="white", strokeWidth=2).encode(
            y=alt.Y("caisse:N", title=None),
            x=alt.X("pct:Q", title="% du temps d'ouverture", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("libellé:N", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=[f"{LEVEL_STYLE[n][1]} {LEVEL_STYLE[n][2]}"
                                                    for n in order],
                                            range=[LEVEL_STYLE[n][0] for n in order])),
            order=alt.Order("ordre:Q"),
            tooltip=[alt.Tooltip("caisse:N"), alt.Tooltip("libellé:N", title="Niveau"),
                     alt.Tooltip("pct:Q", title="% du temps", format=".1f")],
        ).transform_calculate(ordre="indexof(['NORMAL','BUSY','CRITICAL'], datum.niveau)")
        g4.altair_chart(stacked.properties(title="Temps passé par niveau", height=260),
                        width="stretch")
        st.markdown("**Par caisse**")
        st.dataframe(lanes_tbl, hide_index=True, width="stretch")

    al = data["alerts"]
    al = al[al.kind != "level"]
    st.markdown("**Alertes et actions**")
    if al.empty:
        st.caption("Aucune alerte pendant cette session.")
    else:
        view = al.assign(heure=al.wall.dt.strftime("%H:%M:%S"))[
            ["heure", "kind", "lane_id", "target_lane", "message", "reason"]]
        st.dataframe(view, hide_index=True, width="stretch")
    c1, c2, c3 = st.columns(3)
    for col, name in zip((c1, c2, c3), ("metrics", "events", "alerts")):
        col.download_button(f"⬇ {name}.csv", data[name].to_csv(index=False).encode("utf-8"),
                            file_name=f"session{sid}_{name}.csv", mime="text/csv",
                            width="stretch")


# ======================================================================= onglet zones
def zones_editor() -> None:
    st.markdown("Tracez ou corrigez les zones de chaque caisse : **polygone de file** (zone au "
                "sol où les clients attendent) et **zone caissier** (exclue du comptage). "
                "Coordonnées en pixels de l'image ci-dessous (grille tous les 100 px). "
                "Tracé à la souris : `python scripts/draw_zones.py --source <vidéo>`.")
    videos = list_videos()
    if not videos:
        st.info("Ajoutez une vidéo (barre latérale) pour tracer ses zones.")
        return
    c1, c2 = st.columns(2)
    video = c1.selectbox("Vidéo de référence", videos, key="zone_video")
    files = list_lane_files()
    base_file = c2.selectbox("Partir du fichier", ["(nouveau)"] + files, key="zone_file")

    cap = cv2.VideoCapture(str(resolve_path(video)))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        st.error("Impossible de lire la vidéo.")
        return
    h, w = frame.shape[:2]
    if base_file == "(nouveau)":
        default = {"reference_size": [w, h], "lanes": [{
            "id": 1, "name": "Caisse 1", "open": True,
            "queue_polygon": [[w // 4, h // 3], [w // 2, h // 3], [w // 2, h - 50],
                              [w // 4, h - 50]],
            "cashier_polygon": [[w // 4, h // 5], [w // 2, h // 5], [w // 2, h // 3],
                                [w // 4, h // 3]]}]}
        text0 = yaml.safe_dump(default, sort_keys=False, allow_unicode=True)
    else:
        text0 = resolve_path(base_file).read_text(encoding="utf-8")
    text = st.text_area("Zones (YAML)", text0, height=300, key=f"yaml_{video}_{base_file}")

    preview = frame.copy()
    step = 100
    for x in range(0, w, step):
        cv2.line(preview, (x, 0), (x, h), (0, 220, 255), 1)
        cv2.putText(preview, str(x), (x + 3, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
    for y in range(0, h, step):
        cv2.line(preview, (0, y), (w, y), (0, 220, 255), 1)
        cv2.putText(preview, str(y), (3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
    try:
        raw = yaml.safe_load(text) or {}
        lanes = [Lane(int(it["id"]), str(it.get("name", f"Caisse {it['id']}")),
                      it["queue_polygon"], it.get("cashier_polygon"), bool(it.get("open", True)))
                 for it in raw.get("lanes", [])]
        layout = LaneLayout(tuple(raw.get("reference_size", [w, h])), lanes).scaled_to(w, h)
        draw_lanes(preview, layout)
        valid = True
    except Exception as exc:  # YAML ou polygone invalide
        st.error(f"Zones invalides : {exc}")
        valid = False
    st.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), width="stretch")

    c1, c2 = st.columns([3, 1])
    name = c1.text_input("Enregistrer sous", "config/lanes_" + Path(video).stem.replace("-", "_")
                         + ".yaml")
    if c2.button("💾 Enregistrer", disabled=not valid, width="stretch"):
        if not name.startswith("config/lanes") or not name.endswith(".yaml"):
            st.error("Le nom doit être de la forme config/lanes_xxx.yaml")
        else:
            resolve_path(name).write_text(text, encoding="utf-8")
            load_lanes(name)  # vérification
            st.success(f"Enregistré : {name}")


# ============================================================================ page
sidebar()
tab_live, tab_dash, tab_zones = st.tabs(["📹 Direct", "📊 Tableau de bord", "🗺️ Zones"])
with tab_live:
    live_view()
with tab_dash:
    dashboard()
with tab_zones:
    zones_editor()
