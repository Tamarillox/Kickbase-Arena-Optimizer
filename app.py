"""
app.py – Streamlit Dashboard für den Kickbase Arena Optimizer & KickTipp
Features:
- Kickbase Lineup Optimization mit ILP-Solver (Arena-Marktwerte)
- Einzelne Spieler halten (Fixieren) & Rest neu suchen
- Team komplett selbst aufstellen (Manueller Team-Builder)
- Spieler-Sperrliste (Sperren & Re-Optimize)
- Formations-Vergleich
- Account-gebundene permanente Marktwert-Korrekturen (gespeichert in custom_market_values.json)
- Live LigaInsider Scraping & KickTipp-Spieltagsprognosen
"""

import importlib
import json
import os
import streamlit as st
import pandas as pd

import kicktipp_learning
import kicktipp_engine
import matchup_engine
import data_collector
import optimizer

importlib.reload(kicktipp_learning)
importlib.reload(kicktipp_engine)
importlib.reload(matchup_engine)
importlib.reload(data_collector)
importlib.reload(optimizer)

from data_collector import run_pipeline_with_matchups, KickbaseAPIError, LigaInsiderError
from matchup_engine import apply_matchup_ranking, recalculate_ranking_scores
from optimizer import (
    optimize_lineup,
    evaluate_manual_lineup,
    get_valid_formations,
    OptimizationError,
)
from kicktipp_engine import run_kicktipp_live_pipeline, ENGINE_VERSION

# ---------------------------------------------------------------------------
# Page Config & Account-Bound Persistence Helpers
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="⚽ Kickbase & KickTipp Optimizer",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_MV_FILE = "custom_market_values.json"


def _normalize_user_key(email: str) -> str:
    return (email or "").strip().lower()


def _load_mv_store() -> dict:
    """
    Lädt den JSON-Speicher für manuelle Marktwerte.
    Unterstützt automatische Migration des alten flachen Formats auf Account-Bindung.
    """
    if os.path.exists(CUSTOM_MV_FILE):
        try:
            with open(CUSTOM_MV_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                if "accounts" in raw and isinstance(raw["accounts"], dict):
                    raw.setdefault("_legacy", {})
                    raw.setdefault("last_email", "")
                    return raw
                # Altes flaches Format: {"Spielername": 2800000.0, ...}
                legacy_mvs = {
                    str(k): float(v)
                    for k, v in raw.items()
                    if isinstance(v, (int, float))
                }
                return {"accounts": {}, "_legacy": legacy_mvs, "last_email": ""}
        except Exception:
            pass
    return {"accounts": {}, "_legacy": {}, "last_email": ""}


def _write_mv_store(store: dict):
    with open(CUSTOM_MV_FILE, "w", encoding="utf-8") as f:
        json.dump(store, f, indent=4, ensure_ascii=False)


def get_last_saved_email() -> str:
    store = _load_mv_store()
    return store.get("last_email", "") or os.getenv("KICKBASE_EMAIL", "")


def load_custom_market_values(email: str = "") -> dict:
    """
    Lädt die gespeicherten Marktwerte für den angegebenen Kickbase-Account (E-Mail).
    Migriert vorhandene Legacy-Werte automatisch beim ersten Eingeben der Zugangsdaten.
    """
    store = _load_mv_store()
    user_key = _normalize_user_key(email)

    if not user_key:
        # Falls noch keine E-Mail eingegeben wurde, zeige ggf. letztes Konto oder Legacy-Werte
        last_key = _normalize_user_key(store.get("last_email", ""))
        if last_key and last_key in store["accounts"]:
            return dict(store["accounts"][last_key])
        return dict(store.get("_legacy", {}))

    changed = False
    if user_key not in store["accounts"]:
        if store.get("_legacy"):
            # Bestehende Werte einmalig an diesen Account binden
            store["accounts"][user_key] = dict(store["_legacy"])
            store["_legacy"] = {}
            changed = True
        else:
            store["accounts"][user_key] = {}
            changed = True

    if store.get("last_email") != email.strip():
        store["last_email"] = email.strip()
        changed = True

    if changed:
        _write_mv_store(store)

    return dict(store["accounts"].get(user_key, {}))


def save_custom_market_values(data: dict, email: str = ""):
    """
    Speichert manuelle Marktwerte dauerhaft und fest an die Kickbase-Zugangsdaten (E-Mail) gebunden.
    """
    store = _load_mv_store()
    user_key = _normalize_user_key(email) or _normalize_user_key(store.get("last_email", ""))

    clean_data = {str(k): float(v) for k, v in data.items()}
    if user_key:
        store["accounts"][user_key] = clean_data
        if email and email.strip():
            store["last_email"] = email.strip()
        if store.get("_legacy"):
            store["_legacy"] = {}
    else:
        store["_legacy"] = clean_data

    _write_mv_store(store)


def apply_custom_market_values(df: pd.DataFrame, custom_mvs: dict) -> pd.DataFrame:
    """
    Setzt Marktwerte zunächst auf die Original-Arena-Werte (base_market_value) zurück
    und wendet anschließend die account-gebundenen manuellen Marktwerte an.
    """
    if df is None or df.empty:
        return df

    df = df.copy()
    if "base_market_value" in df.columns:
        df["market_value"] = df["base_market_value"].astype(float)
    else:
        df["base_market_value"] = df["market_value"].astype(float)

    if "base_mv_source" in df.columns:
        df["mv_source"] = df["base_mv_source"].astype(str)
    else:
        base_src = df["mv_source"].astype(str) if "mv_source" in df.columns else "arena_live"
        df["base_mv_source"] = base_src
        df["mv_source"] = base_src

    if not custom_mvs:
        return df

    for pid_or_name, val in custom_mvs.items():
        key_str = str(pid_or_name).strip()
        mask_id = df["id"].astype(str).str.strip() == key_str
        if mask_id.any():
            df.loc[mask_id, "market_value"] = float(val)
            df.loc[mask_id, "mv_source"] = "custom"
        else:
            mask_name = df["name"].astype(str).str.strip().str.lower() == key_str.lower()
            if mask_name.any():
                df.loc[mask_name, "market_value"] = float(val)
                df.loc[mask_name, "mv_source"] = "custom"
    return df


def refresh_dataframes_with_custom_mvs():
    """Aktualisiert all_players, optimizable und Ranking-Scores mit den Account-Marktwerten."""
    custom_mvs = st.session_state.get("custom_mvs", {})
    opt_mode = st.session_state.get("optimization_mode", "balanced")
    if st.session_state.get("all_players") is not None:
        df_all = apply_custom_market_values(st.session_state["all_players"], custom_mvs)
        st.session_state["all_players"] = recalculate_ranking_scores(df_all, mode=opt_mode)
    if st.session_state.get("optimizable") is not None:
        df_opt = apply_custom_market_values(st.session_state["optimizable"], custom_mvs)
        st.session_state["optimizable"] = recalculate_ranking_scores(df_opt, mode=opt_mode)


def get_solver_dataframe(included_ids: list[str] | None = None) -> pd.DataFrame:
    """
    Liefert das DataFrame für den Optimizer. Stellt sicher, dass manuell gehaltene
    Spieler aus all_players auch dann enthalten sind, wenn sie z. B. 0 Ø-Punkte haben.
    """
    opt_df = st.session_state["optimizable"].copy()
    opt_df["id"] = opt_df["id"].astype(str).str.strip()

    if included_ids and st.session_state.get("all_players") is not None:
        all_df = st.session_state["all_players"].copy()
        all_df["id"] = all_df["id"].astype(str).str.strip()
        missing_ids = {str(pid).strip() for pid in included_ids} - set(opt_df["id"])
        if missing_ids:
            extra_rows = all_df[all_df["id"].isin(missing_ids)].copy()
            if not extra_rows.empty:
                if "p_start" not in extra_rows.columns:
                    extra_rows["p_start"] = 1.0
                if "base_xp" not in extra_rows.columns:
                    pts_col = "median_points" if "median_points" in extra_rows.columns else "average_points"
                    extra_rows["base_xp"] = extra_rows[pts_col] * extra_rows["p_start"]
                if "xp" not in extra_rows.columns:
                    extra_rows["xp"] = extra_rows.get("matchup_xp", extra_rows["base_xp"])
                opt_df = pd.concat([opt_df, extra_rows], ignore_index=True)

    return opt_df


def _run_optimization(budget_value: float, formation_key: str) -> dict:
    """Führt den ILP-Optimizer mit den aktuellen Fixierungen, Sperren und Gegner-Einstellungen aus."""
    pinned_ids = list(st.session_state["pinned_players"].keys())
    solver_df = get_solver_dataframe(pinned_ids)
    return optimize_lineup(
        solver_df,
        budget=budget_value,
        formation=formation_key,
        excluded_player_ids=list(st.session_state["locked_out_players"].keys()),
        included_player_ids=pinned_ids,
        avoid_conflicts=st.session_state.get("avoid_conflicts", True),
    )


# ---------------------------------------------------------------------------
# State Initialization
# ---------------------------------------------------------------------------
if "kb_email" not in st.session_state:
    st.session_state["kb_email"] = get_last_saved_email()
if "kb_password" not in st.session_state:
    st.session_state["kb_password"] = os.getenv("KICKBASE_PASSWORD", "")
if "result" not in st.session_state:
    st.session_state["result"] = None
if "all_players" not in st.session_state:
    st.session_state["all_players"] = None
if "optimizable" not in st.session_state:
    st.session_state["optimizable"] = None
if "locked_out_players" not in st.session_state:
    st.session_state["locked_out_players"] = {}
if "pinned_players" not in st.session_state:
    st.session_state["pinned_players"] = {}
if "active_mv_account" not in st.session_state:
    st.session_state["active_mv_account"] = _normalize_user_key(st.session_state["kb_email"])
if "custom_mvs" not in st.session_state:
    st.session_state["custom_mvs"] = load_custom_market_values(st.session_state["kb_email"])
if "kicktipp_results" not in st.session_state:
    st.session_state["kicktipp_results"] = None
if "matchup_data" not in st.session_state:
    st.session_state["matchup_data"] = None
if "optimization_mode" not in st.session_state:
    st.session_state["optimization_mode"] = "balanced"
if "avoid_conflicts" not in st.session_state:
    st.session_state["avoid_conflicts"] = True
if "last_opt_settings" not in st.session_state:
    st.session_state["last_opt_settings"] = None
if "show_ranking_def" not in st.session_state:
    st.session_state["show_ranking_def"] = False
if "use_self_learning" not in st.session_state:
    st.session_state["use_self_learning"] = True

# ---------------------------------------------------------------------------
# Responsive CSS (Desktop + Mobile)
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .main .block-container { padding-top: 1.5rem; max-width: 1200px; }
    .pitch-container {
        background: linear-gradient(180deg, #1b5e20 0%, #2e7d32 30%, #388e3c 60%, #43a047 100%);
        border-radius: 16px; padding: 1.5rem 1rem; margin: 1rem 0; position: relative;
        min-height: 480px; border: 3px solid rgba(255,255,255,0.15);
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .player-card {
        background: rgba(255,255,255,0.95); border-radius: 10px; padding: 0.5rem 0.6rem;
        text-align: center; box-shadow: 0 4px 12px rgba(0,0,0,0.2);
        transition: transform 0.2s ease; min-width: 0;
    }
    .player-card.pinned-card {
        border: 2px solid #1976d2;
        background: #f0f7ff;
    }
    .player-card:hover { transform: translateY(-3px); box-shadow: 0 6px 20px rgba(0,0,0,0.3); }
    .player-card .name {
        font-weight: 700; font-size: 0.8rem; color: #1a1a1a; margin-bottom: 2px;
        white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }
    .player-card .team { font-size: 0.65rem; color: #475569; margin-bottom: 2px; font-weight: 600; }
    .player-card .match { font-size: 0.64rem; color: #334155; margin-bottom: 2px; font-weight: 600; }
    .player-card .xp { font-size: 0.76rem; color: #1b5e20; font-weight: 800; }
    .player-card .m-good { font-size: 0.63rem; color: #1b5e20; font-weight: 700; }
    .player-card .m-bad { font-size: 0.63rem; color: #b71c1c; font-weight: 700; }
    .player-card .m-neutral { font-size: 0.63rem; color: #475569; font-weight: 600; }
    .player-card .mv { font-size: 0.65rem; color: #475569; margin-top: 1px; }
    .player-card .rank-pill {
        display: inline-block; background: #e2e8f0; color: #0f172a;
        font-size: 0.6rem; font-weight: 700; padding: 1px 6px;
        border-radius: 6px; margin-top: 3px;
    }
    .captain-badge {
        display: inline-block; background: linear-gradient(135deg, #ffd700, #ffb300);
        color: #1a1a1a; font-weight: 800; font-size: 0.6rem; padding: 1px 5px;
        border-radius: 6px; margin-left: 3px;
    }
    .pin-badge {
        display: inline-block; background: #1976d2;
        color: #ffffff; font-weight: 700; font-size: 0.58rem; padding: 1px 4px;
        border-radius: 5px; margin-left: 3px;
    }
    .kpi-card {
        background: linear-gradient(135deg, #14281d 0%, #1e293b 100%); border-radius: 12px;
        padding: 1rem; text-align: center; border: 1px solid rgba(102, 187, 106, 0.35);
        box-shadow: 0 4px 12px rgba(0,0,0,0.2);
    }
    .kpi-card .value { font-size: 1.6rem; font-weight: 800; color: #66bb6a; }
    .kpi-card .label { font-size: 0.75rem; color: #e2e8f0; text-transform: uppercase; letter-spacing: 1px; }
    .section-header {
        font-size: 1.1rem; font-weight: 700; color: inherit;
        margin: 1.2rem 0 0.6rem 0; padding-bottom: 0.3rem; border-bottom: 2px solid #4caf50;
    }
    
    /* Mobile Media Queries */
    @media (max-width: 768px) {
        .main .block-container { padding: 0.8rem 0.3rem; }
        .player-card { padding: 0.3rem 0.2rem; }
        .player-card .name { font-size: 0.65rem; }
        .player-card .xp, .player-card .mv { font-size: 0.55rem; }
        .kpi-card .value { font-size: 1.2rem; }
        .kpi-card .label { font-size: 0.65rem; }
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def format_market_value(value: float) -> str:
    if value >= 1_000_000:
        if round(value) % 100_000 != 0:
            return f"{value / 1_000_000:.2f} Mio. €"
        return f"{value / 1_000_000:.1f} Mio. €"
    elif value >= 1_000:
        return f"{value / 1_000:.0f} Tsd. €"
    return f"{value:.0f} €"


def _format_mv_with_source(row: pd.Series) -> str:
    mv_str = format_market_value(float(row.get("market_value", 0.0)))
    src = str(row.get("mv_source", "")).strip()
    if src == "custom":
        return f"{mv_str} ✏️"
    if src == "liga_fallback":
        return f"{mv_str} (Liga*)"
    return mv_str


def render_player_card(player: pd.Series, is_captain: bool = False, is_pinned: bool = False) -> str:
    captain_html = '<span class="captain-badge">C</span>' if is_captain else ""
    pin_html = '<span class="pin-badge" title="Gehaltener Spieler">📌</span>' if is_pinned else ""
    extra_cls = " pinned-card" if is_pinned else ""

    match_lbl = str(player.get("match_label", "—") or "—")
    mf = float(player.get("matchup_factor", 1.0))
    mf_pct = (mf - 1.0) * 100.0
    if mf >= 1.05:
        mf_cls = "m-good"
        mf_txt = f"🟢 {mf_pct:+.0f}% Matchup"
    elif mf <= 0.94:
        mf_cls = "m-bad"
        mf_txt = f"🔴 {mf_pct:+.0f}% Matchup"
    else:
        mf_cls = "m-neutral"
        mf_txt = f"🟡 {mf_pct:+.0f}% Matchup"

    p_start_val = float(player.get("p_start", 1.0) or 0.0)
    start_badge_html = (
        f'<div class="m-neutral">⚠️ {p_start_val:.0%} Start</div>'
        if 0.0 < p_start_val < 0.85
        else ""
    )

    r_score = float(player.get("ranking_score", 0.0))
    p_rank = int(player.get("pos_rank", 0))
    rank_html = (
        f'<div class="rank-pill">🏆 #{p_rank} · {r_score:.0f} Pkt</div>'
        if p_rank > 0
        else ""
    )
    match_html = f'<div class="match">{match_lbl}</div><div class="{mf_cls}">{mf_txt}</div>' if match_lbl != "—" else ""

    parts = [
        f'<div class="player-card{extra_cls}">',
        f'<div class="name">{player["name"]}{captain_html}{pin_html}</div>',
        f'<div class="team">{player.get("team", "")}</div>',
    ]
    if match_html:
        parts.append(match_html)
    parts.append(f'<div class="xp">⚡ {player["xp"]:.1f} xP</div>')
    if start_badge_html:
        parts.append(start_badge_html)
    parts.append(f'<div class="mv">{format_market_value(player["market_value"])}</div>')
    if rank_html:
        parts.append(rank_html)
    parts.append("</div>")
    return "".join(parts)


def render_pitch(lineup: pd.DataFrame, captain_id: str):
    st.markdown('<div class="section-header">⚽ Aktuelle Aufstellung</div>', unsafe_allow_html=True)
    positions = {
        1: lineup[lineup["position"] == 1],
        2: lineup[lineup["position"] == 2],
        3: lineup[lineup["position"] == 3],
        4: lineup[lineup["position"] == 4],
    }
    position_labels = {4: "🔴 STURM", 3: "🟡 MITTELFELD", 2: "🔵 ABWEHR", 1: "🟢 TORWART"}
    pinned_ids = set(st.session_state.get("pinned_players", {}).keys())

    for pos in [4, 3, 2, 1]:
        pos_players = positions.get(pos, pd.DataFrame())
        if pos_players.empty:
            continue
        st.markdown(
            f"<div style='text-align:center;color:#888;font-size:0.75rem;font-weight:600;letter-spacing:2px;margin:0.5rem 0 0.3rem;'>"
            f"{position_labels[pos]}</div>",
            unsafe_allow_html=True,
        )
        n_players = len(pos_players)
        cols = st.columns(n_players, gap="small")
        for idx, (_, player) in enumerate(pos_players.iterrows()):
            pid_str = str(player.get("id", "")).strip()
            is_cap = pid_str == str(captain_id).strip() or bool(player.get("is_captain", False))
            is_pin = pid_str in pinned_ids or bool(player.get("is_pinned", False))
            with cols[idx]:
                st.markdown(render_player_card(player, is_cap, is_pin), unsafe_allow_html=True)


def render_kpis(result: dict):
    st.markdown('<div class="section-header">📊 KPI-Übersicht</div>', unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    base_xp = float(result.get("total_base_xp", result["total_xp"]))
    avg_rank = float(result.get("avg_ranking_score", 0.0))
    conflicts = result.get("matchup_conflicts", [])
    n_conf = len(conflicts)
    conf_icon = "✅ 0" if n_conf == 0 else f"⚠️ {n_conf}"
    conf_color = "#66bb6a" if n_conf == 0 else "#ffb74d"

    with col1:
        st.markdown(
            f'<div class="kpi-card"><div class="value">⚡ {result["total_xp"]:.1f}</div>'
            f'<div class="label">Matchup-xP (Basis: {base_xp:.1f})</div></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div class="kpi-card"><div class="value">🏆 {avg_rank:.1f}</div>'
            f'<div class="label">Ø Ranking-Score (0–100)</div></div>',
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f'<div class="kpi-card"><div class="value">💰 {format_market_value(result["total_market_value"])}</div>'
            f'<div class="label">Budget (Rest: {format_market_value(result["budget_remaining"])})</div></div>',
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            f'<div class="kpi-card"><div class="value" style="color:{conf_color};">{conf_icon} · {result["formation"]}</div>'
            f'<div class="label">Konflikte & Formation</div></div>',
            unsafe_allow_html=True,
        )

    if conflicts:
        st.warning(
            "⚠️ **Erkannte Gegner-Konflikte in der aktuellen Aufstellung:**\n"
            + "\n".join(f"- {c['message']}" for c in conflicts)
        )
    elif st.session_state.get("matchup_data") and st.session_state["matchup_data"].get("fixtures_by_team"):
        st.success(
            "✅ **Konfliktfreie Aufstellung:** Keine sich direkt widersprechenden Duelle "
            "(z. B. Keeper gegen gegnerischen Stürmer)."
        )


def render_detail_table(lineup: pd.DataFrame, captain_id: str):
    st.markdown('<div class="section-header">📋 Detaillierte Aufstellung</div>', unsafe_allow_html=True)
    display_df = lineup.copy()
    pinned_ids = set(st.session_state.get("pinned_players", {}).keys())

    display_df["Status"] = display_df.apply(
        lambda r: " ".join(
            filter(
                None,
                [
                    "👑 C" if (str(r.get("id", "")) == str(captain_id) or r.get("is_captain", False)) else "",
                    "📌 Gehalten" if (str(r.get("id", "")) in pinned_ids or r.get("is_pinned", False)) else "",
                ],
            )
        ),
        axis=1,
    )
    display_df["Marktwert (Arena)"] = display_df.apply(_format_mv_with_source, axis=1)
    display_df["Position"] = display_df["position_label"] if "position_label" in display_df.columns else display_df["position"]
    display_df["Gegner"] = display_df["match_label"] if "match_label" in display_df.columns else "—"

    if "dvp_label" in display_df.columns and "dvp_rank" in display_df.columns:
        display_df["DvP-Matchup"] = display_df.apply(
            lambda r: f"{r['dvp_label']} (#{int(r['dvp_rank'])}/18)" if str(r.get("match_label", "—")) != "—" else "—",
            axis=1,
        )
    if "matchup_factor" in display_df.columns:
        display_df["Matchup-Faktor"] = display_df["matchup_factor"].apply(lambda f: f"{(float(f) - 1.0) * 100:+.0f}%")

    median_col = display_df["median_points"] if "median_points" in display_df.columns else display_df["average_points"]
    display_df["Median Pkt"] = median_col.round(1)
    display_df["Ø Pkt"] = display_df["average_points"].round(1)
    display_df["Matchup-xP"] = display_df["xp"].round(1)
    if "pts_per_mio" in display_df.columns:
        display_df["Pkt / Mio. €"] = display_df["pts_per_mio"].round(1)
    if "ranking_score" in display_df.columns:
        display_df["Ranking"] = display_df.apply(
            lambda r: f"{float(r['ranking_score']):.1f} ({str(r.get('ranking_grade', '')).split()[0]}, #{int(r.get('pos_rank', 0))})",
            axis=1,
        )
    display_df["Starts (L5)"] = display_df.apply(
        lambda r: (
            f"{int(r.get('recent_starts_5', 0))}/{int(r.get('recent_games_5', 0))}"
            if int(r.get("recent_games_5", 0) or 0) > 0
            else "—"
        ),
        axis=1,
    )
    display_df["P(Start)"] = display_df["p_start"].apply(lambda p: f"{p:.0%}")
    display_df["LigaInsider"] = display_df.get("li_status", "—")

    columns_to_show = [
        "Status", "Name", "Verein", "Position", "Gegner", "DvP-Matchup",
        "Matchup-Faktor", "Median Pkt", "Ø Pkt", "Matchup-xP", "Marktwert (Arena)",
        "Pkt / Mio. €", "Ranking", "Starts (L5)", "P(Start)", "LigaInsider",
    ]
    display_df = display_df.rename(columns={"name": "Name", "team": "Verein"})
    existing_cols = [c for c in columns_to_show if c in display_df.columns]
    st.dataframe(display_df[existing_cols], use_container_width=True, hide_index=True, height=430)


# ---------------------------------------------------------------------------
# Sidebar (Lineup & Account-Gebundene Persistenz)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("# ⚽ Kickbase & KickTipp")
    st.markdown("### Manager Dashboard")
    st.markdown("---")

    st.markdown("#### 🔑 Kickbase Zugangsdaten")
    email = st.text_input(
        "Kickbase E-Mail",
        value=st.session_state.get("kb_email", ""),
        placeholder="deine@email.de",
        help="Deine gespeicherten Marktwerte werden automatisch an diese E-Mail-Adresse gebunden.",
    )
    password = st.text_input(
        "Kickbase Passwort",
        value=st.session_state.get("kb_password", ""),
        type="password",
        placeholder="Dein Passwort",
    )

    # Sobald eine E-Mail eingegeben oder geändert wird: zugehörige Marktwerte laden & binden
    normalized_input_email = _normalize_user_key(email)
    if normalized_input_email and normalized_input_email != st.session_state.get("active_mv_account", ""):
        st.session_state["kb_email"] = email.strip()
        st.session_state["active_mv_account"] = normalized_input_email
        st.session_state["custom_mvs"] = load_custom_market_values(email.strip())
        refresh_dataframes_with_custom_mvs()

    active_email_for_mv = email.strip() if email and email.strip() else st.session_state.get("kb_email", "")

    st.markdown("---")
    st.markdown("#### ⚙️ Arena-Einstellungen")

    budget = st.slider("💰 Budget (Mio. €)", min_value=50, max_value=300, value=150, step=5)
    budget_value = budget * 1_000_000

    formations = get_valid_formations()
    formation_options = ["auto (beste finden)"] + list(formations.keys())
    selected_formation = st.selectbox("📐 Formation", options=formation_options, index=0)
    formation_key = "auto" if selected_formation.startswith("auto") else selected_formation

    OPTIMIZATION_MODES = {
        "balanced": "⚖️ Ausgewogen (xP + Gegner-DvP + Ranking)",
        "matchup_heavy": "🎯 Stark gegnerorientiert (Matchup & DvP-Fokus)",
        "value_ranking": "💎 Ranking & Preis-Leistung (Pkt/Mio. € stärker)",
        "classic": "📊 Klassisch (nur Median-Punkte × Startelf)",
    }
    mode_keys = list(OPTIMIZATION_MODES.keys())
    cur_mode_idx = (
        mode_keys.index(st.session_state["optimization_mode"])
        if st.session_state.get("optimization_mode") in mode_keys
        else 0
    )
    selected_mode = st.selectbox(
        "🎯 Optimierungs-Fokus",
        options=mode_keys,
        index=cur_mode_idx,
        format_func=lambda k: OPTIMIZATION_MODES[k],
        help="Bestimmt, wie stark Gegner-DvP (zugelassene Punkte pro Position) und das Marktwert-Ranking gewichtet werden.",
    )
    st.session_state["optimization_mode"] = selected_mode

    avoid_conflicts = st.checkbox(
        "🛡️ Gegner-Konflikte vermeiden",
        value=st.session_state.get("avoid_conflicts", True),
        help=(
            "Verhindert gegenläufige Duelle aus demselben Spiel (z. B. Keeper Gladbach + Stürmer Bremen) "
            "und bestraft Abwehr vs. gegnerische Offensivspieler."
        ),
    )
    st.session_state["avoid_conflicts"] = avoid_conflicts

    st.markdown("---")
    sync_clicked = st.button("🔄 Daten neu laden & Optimieren", type="primary", use_container_width=True)

    # Gehaltene (Fixierte) Spieler Übersicht
    if st.session_state["pinned_players"]:
        st.markdown("---")
        st.markdown(f"#### 📌 Gehaltene Spieler ({len(st.session_state['pinned_players'])})")
        for pid, pname in list(st.session_state["pinned_players"].items()):
            c1, c2 = st.columns([3, 1])
            c1.caption(f"📌 {pname}")
            if c2.button("Lösen", key=f"unpin_side_{pid}"):
                del st.session_state["pinned_players"][pid]
                st.rerun()

        if st.button("🔓 Alle gehaltenen Spieler lösen", use_container_width=True):
            st.session_state["pinned_players"] = {}
            st.rerun()

    # Gesperrte Spieler Übersicht
    if st.session_state["locked_out_players"]:
        st.markdown("---")
        st.markdown(f"#### 🚫 Gesperrte Spieler ({len(st.session_state['locked_out_players'])})")
        for pid, pname in list(st.session_state["locked_out_players"].items()):
            c1, c2 = st.columns([3, 1])
            c1.caption(f"❌ {pname}")
            if c2.button("Freigeben", key=f"unlock_side_{pid}"):
                del st.session_state["locked_out_players"][pid]
                st.rerun()

        if st.button("🗑️ Alle Sperren löschen", use_container_width=True):
            st.session_state["locked_out_players"] = {}
            st.rerun()

    # Gespeicherte manuelle Marktwerte (Account-gebunden)
    st.markdown("---")
    st.markdown("#### 💰 Gespeicherte Marktwerte")
    if active_email_for_mv:
        st.caption(f"🔗 Gebunden an: **{active_email_for_mv}**")
    else:
        st.caption("ℹ️ Gib oben deine Kickbase E-Mail ein, um Marktwerte an deinen Account zu binden.")

    if st.session_state["custom_mvs"]:
        for p_key, p_val in list(st.session_state["custom_mvs"].items()):
            c1, c2 = st.columns([3, 1])
            c1.caption(f"{p_key}: **{format_market_value(p_val)}**")
            if c2.button("❌", key=f"del_mv_{p_key}", help="Korrektur löschen"):
                del st.session_state["custom_mvs"][p_key]
                save_custom_market_values(st.session_state["custom_mvs"], active_email_for_mv)
                refresh_dataframes_with_custom_mvs()
                st.rerun()

        if st.button("🗑️ Alle Korrekturen löschen", use_container_width=True):
            st.session_state["custom_mvs"] = {}
            save_custom_market_values({}, active_email_for_mv)
            refresh_dataframes_with_custom_mvs()
            st.rerun()
    else:
        st.caption("Keine manuellen Marktwerte für diesen Account hinterlegt.")


# ---------------------------------------------------------------------------
# Hauptbereich mit Tabs
# ---------------------------------------------------------------------------
st.markdown(
    "<h1 style='text-align:center;margin-bottom:0;'>⚽ Kickbase Arena & KickTipp</h1>"
    "<p style='text-align:center;color:#666;margin-top:0.2rem;'>"
    "Optimale Arena-Aufstellungen, manueller Team-Builder & datenbasierte Spieltagsprognosen</p>",
    unsafe_allow_html=True,
)

tab_optimizer, tab_kicktipp = st.tabs(["🧮 Lineup Optimizer & Team-Builder", "🎯 KickTipp Prognosen"])


# ===========================================================================
# TAB 1: KICKBASE LINEUP OPTIMIZER & TEAM-BUILDER
# ===========================================================================
with tab_optimizer:
    # 1. Pipeline ausführen wenn Login geklickt
    if sync_clicked:
        if not email or not password:
            st.error("⚠️ Bitte E-Mail und Passwort in der Sidebar eingeben.")
        else:
            st.session_state["kb_email"] = email.strip()
            st.session_state["kb_password"] = password
            st.session_state["active_mv_account"] = _normalize_user_key(email)
            st.session_state["custom_mvs"] = load_custom_market_values(email.strip())

            with st.spinner("🔄 Kickbase-Login, Arena-Marktwerte, Spieltags-Mediane, Gegner-DvP & LigaInsider-Abruf..."):
                try:
                    all_players, optimizable, matchup_data = run_pipeline_with_matchups(
                        email.strip(),
                        password,
                        mode=selected_mode,
                    )
                    st.session_state["matchup_data"] = matchup_data
                    all_players = apply_custom_market_values(all_players, st.session_state["custom_mvs"])
                    optimizable = apply_custom_market_values(optimizable, st.session_state["custom_mvs"])
                    st.session_state["all_players"] = recalculate_ranking_scores(all_players, mode=selected_mode)
                    st.session_state["optimizable"] = recalculate_ranking_scores(optimizable, mode=selected_mode)
                except KickbaseAPIError as e:
                    st.error(f"❌ Kickbase-Fehler: {e}")
                    st.stop()
                except Exception as e:
                    st.error(f"❌ Unerwarteter Fehler: {e}")
                    st.stop()

            with st.spinner("🧮 Konfliktfreie Gegner- & Ranking-Optimierung läuft..."):
                try:
                    result = _run_optimization(budget_value, formation_key)
                    st.session_state["result"] = result
                    st.session_state["last_opt_settings"] = (
                        budget_value,
                        formation_key,
                        selected_mode,
                        avoid_conflicts,
                    )
                except OptimizationError as e:
                    st.error(f"❌ {e}")
                    st.stop()
    elif st.session_state.get("optimizable") is not None:
        current_opt_settings = (budget_value, formation_key, selected_mode, avoid_conflicts)
        prev_opt_settings = st.session_state.get("last_opt_settings")
        if prev_opt_settings is not None and current_opt_settings != prev_opt_settings:
            prev_mode = prev_opt_settings[2]
            if selected_mode != prev_mode:
                m_data = st.session_state.get("matchup_data")
                if st.session_state.get("all_players") is not None:
                    st.session_state["all_players"] = apply_matchup_ranking(
                        st.session_state["all_players"], m_data, mode=selected_mode
                    )
                st.session_state["optimizable"] = apply_matchup_ranking(
                    st.session_state["optimizable"], m_data, mode=selected_mode
                )
            try:
                st.session_state["result"] = _run_optimization(budget_value, formation_key)
                st.session_state["last_opt_settings"] = current_opt_settings
            except OptimizationError as e:
                st.error(f"❌ {e}")

    # 2. Wenn Daten geladen sind: Werkzeuge für Marktwert, Spieler halten/sperren & Team selbst aufstellen
    if st.session_state.get("optimizable") is not None and st.session_state.get("result") is not None:
        current_lineup = st.session_state["result"]["lineup"]
        full_pool_df = (
            st.session_state["all_players"]
            if st.session_state.get("all_players") is not None
            else st.session_state["optimizable"]
        )

        # --- BEREICH A: MARKTWERT MANUELL ANPASSEN (ACCOUNT-GEBUNDEN) ---
        with st.expander("✏️ Arena-Marktwert eines Spielers manuell anpassen & dauerhaft für deinen Account speichern", expanded=False):
            player_names = sorted(full_pool_df["name"].dropna().unique().tolist())

            edit_col1, edit_col2, edit_col3 = st.columns([2, 2, 1])
            with edit_col1:
                selected_player = st.selectbox(
                    "Spieler wählen:",
                    options=player_names,
                    index=0 if player_names else None,
                )

            current_val = 0.0
            if selected_player:
                match_row = full_pool_df[full_pool_df["name"] == selected_player]
                if not match_row.empty:
                    current_val = float(match_row.iloc[0]["market_value"])

            with edit_col2:
                new_mv_input = st.number_input(
                    "Neuer Arena-Marktwert in € (z. B. 2800000):",
                    value=int(current_val),
                    step=100_000,
                    format="%d",
                )

            with edit_col3:
                st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                if st.button("💾 Speichern & Anwenden", type="primary", use_container_width=True):
                    if selected_player and new_mv_input > 0:
                        st.session_state["custom_mvs"][selected_player] = float(new_mv_input)
                        save_custom_market_values(st.session_state["custom_mvs"], active_email_for_mv)
                        refresh_dataframes_with_custom_mvs()

                        try:
                            new_result = _run_optimization(budget_value, formation_key)
                            st.session_state["result"] = new_result
                            st.success(
                                f"Marktwert für {selected_player} auf {format_market_value(new_mv_input)} "
                                f"gespeichert (Account: {active_email_for_mv or 'Lokal'})!"
                            )
                            st.rerun()
                        except OptimizationError as e:
                            st.error(f"❌ {e}")

        # --- BEREICH B: TEAM SELBST AUFSTELLEN / WUNSCHSPIELER KOMBINIEREN ---
        with st.expander("🛠️ Team selbst aufstellen / Beliebige Wunschspieler vorgeben", expanded=False):
            st.caption(
                "Stelle dir hier dein eigenes Team zusammen (komplette 11 Spieler) oder wähle einzelne Wunschspieler aus "
                "und lass den Optimizer die restlichen freien Positionen optimal auffüllen."
            )

            tb_top1, tb_top2, tb_top3 = st.columns([2, 2, 2])
            with tb_top1:
                only_fit_in_builder = st.checkbox("Nur fitte Spieler im Builder anzeigen", value=True)
            with tb_top2:
                load_current_clicked = st.button("📥 Aktuelle Elf in den Builder laden", use_container_width=True)
            with tb_top3:
                clear_builder_clicked = st.button("🗑️ Builder-Auswahl leeren", use_container_width=True)

            builder_pool = full_pool_df.copy()
            if "xp" not in builder_pool.columns:
                pts_col = "median_points" if "median_points" in builder_pool.columns else "average_points"
                builder_pool["xp"] = builder_pool.get(pts_col, 0.0) * builder_pool.get("p_start", 1.0)
            if only_fit_in_builder and "status" in builder_pool.columns:
                # Behalte bereits gepinnte oder in der aktuellen Elf stehende Spieler trotzdem in der Auswahl
                keep_ids = set(current_lineup["id"].astype(str)) | set(st.session_state["pinned_players"].keys())
                builder_pool = builder_pool[
                    (builder_pool["status"] == "fit") | (builder_pool["id"].astype(str).isin(keep_ids))
                ].copy()

            builder_pool = builder_pool.sort_values(["xp", "market_value"], ascending=[False, False]).reset_index(drop=True)

            # Option-Labels pro Position aufbauen
            pos_options_map: dict[int, dict[str, str]] = {1: {}, 2: {}, 3: {}, 4: {}}
            id_to_label_map: dict[str, str] = {}
            for _, row in builder_pool.iterrows():
                pid = str(row["id"]).strip()
                pos = int(row.get("position", 3))
                m_lbl = str(row.get("match_label", "")).strip()
                m_info = f" | {m_lbl}" if m_lbl and m_lbl != "—" else ""
                r_sc = float(row.get("ranking_score", 0.0))
                r_info = f" | Rang {r_sc:.0f}" if r_sc > 0 else ""
                label = (
                    f"{row['name']} ({row.get('team', '')}{m_info} | "
                    f"{format_market_value(row['market_value'])} | {row['xp']:.1f} xP{r_info})"
                )
                if pos in pos_options_map:
                    pos_options_map[pos][label] = pid
                    id_to_label_map[pid] = label

            # Session-State für die 4 Builder-Multiselects initialisieren/steuern
            for pos in (1, 2, 3, 4):
                ms_key = f"builder_pos_{pos}"
                if ms_key not in st.session_state:
                    # Standardmäßig mit bereits gehaltenen Spielern vorbelegen
                    default_labels = [
                        id_to_label_map[pid]
                        for pid in st.session_state["pinned_players"].keys()
                        if pid in id_to_label_map and id_to_label_map[pid] in pos_options_map[pos]
                    ]
                    st.session_state[ms_key] = default_labels

            if load_current_clicked:
                for pos in (1, 2, 3, 4):
                    pos_ids = current_lineup[current_lineup["position"] == pos]["id"].astype(str).str.strip().tolist()
                    st.session_state[f"builder_pos_{pos}"] = [
                        id_to_label_map[pid] for pid in pos_ids if pid in id_to_label_map and id_to_label_map[pid] in pos_options_map[pos]
                    ]
                st.rerun()

            if clear_builder_clicked:
                for pos in (1, 2, 3, 4):
                    st.session_state[f"builder_pos_{pos}"] = []
                st.rerun()

            b_col1, b_col2 = st.columns(2)
            with b_col1:
                sel_tw = st.multiselect(
                    "🟢 Torwart (1 für Vollaufstellung):",
                    options=list(pos_options_map[1].keys()),
                    key="builder_pos_1",
                    placeholder="Torwart wählen...",
                )
                sel_mit = st.multiselect(
                    "🟡 Mittelfeld (3–5 für Vollaufstellung):",
                    options=list(pos_options_map[3].keys()),
                    key="builder_pos_3",
                    placeholder="Mittelfeldspieler wählen...",
                )
            with b_col2:
                sel_abw = st.multiselect(
                    "🔵 Abwehr (3–5 für Vollaufstellung):",
                    options=list(pos_options_map[2].keys()),
                    key="builder_pos_2",
                    placeholder="Abwehrspieler wählen...",
                )
                sel_st = st.multiselect(
                    "🔴 Sturm (1–3 für Vollaufstellung):",
                    options=list(pos_options_map[4].keys()),
                    key="builder_pos_4",
                    placeholder="Stürmer wählen...",
                )

            builder_selected_ids = (
                [pos_options_map[1][lbl] for lbl in sel_tw if lbl in pos_options_map[1]]
                + [pos_options_map[2][lbl] for lbl in sel_abw if lbl in pos_options_map[2]]
                + [pos_options_map[3][lbl] for lbl in sel_mit if lbl in pos_options_map[3]]
                + [pos_options_map[4][lbl] for lbl in sel_st if lbl in pos_options_map[4]]
            )

            builder_df = builder_pool[builder_pool["id"].astype(str).isin(set(builder_selected_ids))].copy()
            b_count = len(builder_df)
            b_mv = float(builder_df["market_value"].sum()) if b_count > 0 else 0.0
            b_rem = budget_value - b_mv
            b_xp = float(builder_df["xp"].sum()) if b_count > 0 else 0.0

            st.markdown(
                f"**Auswahl-Status:** `{b_count} / 11 Spieler` "
                f"(`{len(sel_tw)} TW - {len(sel_abw)} ABW - {len(sel_mit)} MIT - {len(sel_st)} ST`) &nbsp;|&nbsp; "
                f"**Kosten:** `{format_market_value(b_mv)}` &nbsp;|&nbsp; "
                f"**Restbudget:** `{format_market_value(b_rem)}` &nbsp;|&nbsp; "
                f"**Basis-xP:** `{b_xp:.1f}`"
            )

            # Optionale Kapitänswahl bei 11 Spielern
            manual_cap_id = None
            if b_count == 11:
                cap_options = {"⚡ Automatisch (Spieler mit höchsten xP)": ""}
                for _, r in builder_df.iterrows():
                    cap_options[f"👑 {r['name']} ({r['xp']:.1f} xP)"] = str(r["id"])
                chosen_cap_label = st.selectbox("Kapitän für deine manuelle Aufstellung:", options=list(cap_options.keys()))
                manual_cap_id = cap_options[chosen_cap_label] or None

            act_col1, act_col2 = st.columns(2)
            with act_col1:
                if st.button(
                    "🧮 Gewählte Spieler halten & restliche Plätze optimal suchen",
                    type="primary",
                    use_container_width=True,
                    disabled=(b_count == 0 or b_count > 11),
                ):
                    st.session_state["pinned_players"] = {
                        str(r["id"]).strip(): r["name"] for _, r in builder_df.iterrows()
                    }
                    # Sicherstellen, dass gehaltene Spieler nicht gleichzeitig gesperrt sind
                    for pid in st.session_state["pinned_players"]:
                        st.session_state["locked_out_players"].pop(pid, None)

                    try:
                        new_result = _run_optimization(budget_value, formation_key)
                        st.session_state["result"] = new_result
                        st.rerun()
                    except OptimizationError as e:
                        st.error(f"❌ {e}")

            with act_col2:
                if st.button(
                    "⚽ Komplette eigene Elf (11 Spieler) direkt übernehmen",
                    use_container_width=True,
                    disabled=(b_count != 11),
                ):
                    try:
                        manual_res = evaluate_manual_lineup(
                            full_pool_df,
                            selected_player_ids=builder_selected_ids,
                            budget=budget_value,
                            captain_id=manual_cap_id,
                            pinned_player_ids=builder_selected_ids,
                        )
                        st.session_state["pinned_players"] = {
                            str(r["id"]).strip(): r["name"] for _, r in builder_df.iterrows()
                        }
                        st.session_state["result"] = manual_res
                        st.rerun()
                    except OptimizationError as e:
                        st.error(f"❌ {e}")

        # --- BEREICH C: EINZELNE SPIELER HALTEN & REST NEU SUCHEN / SPERREN ---
        st.markdown("---")
        hold_col, block_col = st.columns(2)

        player_choices = {
            f"{row['name']} ({row.get('team', '')} - {row['position_label']})": str(row["id"]).strip()
            for _, row in current_lineup.iterrows()
        }
        id_to_choice_label = {v: k for k, v in player_choices.items()}

        with hold_col:
            st.markdown("### 📌 Spieler halten & Rest neu suchen")
            default_held_labels = [
                id_to_choice_label[pid]
                for pid in st.session_state["pinned_players"].keys()
                if pid in id_to_choice_label
            ]
            selected_to_hold = st.multiselect(
                "Wähle Spieler aus der aktuellen Elf, die du **behalten (halten)** willst:",
                options=list(player_choices.keys()),
                default=default_held_labels,
                placeholder="Spieler zum Halten auswählen...",
            )
            replace_unheld = st.checkbox(
                "Übrige (nicht gehaltene) Spieler dieser Aufstellung ersetzen (komplett neu suchen)",
                value=True,
                help="Wenn aktiv, werden die nicht gehaltenen Spieler der aktuellen Elf gesperrt, damit der Solver für die offenen Plätze garantiert neue Spieler sucht.",
            )

            if st.button("📌 Gehaltene Spieler fixieren & Rest neu suchen", type="primary", use_container_width=True):
                held_ids = {player_choices[lbl]: lbl.split(" (")[0] for lbl in selected_to_hold}
                st.session_state["pinned_players"] = held_ids

                # Gehaltene Spieler aus evtl. Sperrliste entfernen
                for pid in held_ids:
                    st.session_state["locked_out_players"].pop(pid, None)

                if replace_unheld:
                    for lbl, pid in player_choices.items():
                        if pid not in held_ids:
                            st.session_state["locked_out_players"][pid] = lbl.split(" (")[0]

                try:
                    new_result = _run_optimization(budget_value, formation_key)
                    st.session_state["result"] = new_result
                    st.rerun()
                except OptimizationError as e:
                    st.error(f"❌ {e}")

        with block_col:
            st.markdown("### 🚫 Einzelne Spieler sperren")
            selected_to_block = st.multiselect(
                "Wähle Spieler aus der aktuellen Elf, die du **ausschließen (sperren)** willst:",
                options=list(player_choices.keys()),
                placeholder="Spieler zum Sperren auswählen...",
            )
            keep_others_when_blocking = st.checkbox(
                "Übrige (nicht gesperrte) Spieler der aktuellen Elf dabei behalten",
                value=False,
                help="Wenn aktiv, bleiben alle anderen Spieler deiner aktuellen Aufstellung erhalten und es wird nur für die gesperrten Spieler Ersatz gesucht.",
            )

            b_btn1, b_btn2 = st.columns([2, 1])
            with b_btn1:
                if st.button("🚫 Sperren & Neu berechnen", type="primary", use_container_width=True):
                    if selected_to_block:
                        blocked_now_ids = set()
                        for label in selected_to_block:
                            p_id = player_choices[label]
                            p_name = label.split(" (")[0]
                            st.session_state["locked_out_players"][p_id] = p_name
                            st.session_state["pinned_players"].pop(p_id, None)
                            blocked_now_ids.add(p_id)

                        if keep_others_when_blocking:
                            for label, p_id in player_choices.items():
                                if p_id not in blocked_now_ids:
                                    st.session_state["pinned_players"][p_id] = label.split(" (")[0]

                        try:
                            new_result = _run_optimization(budget_value, formation_key)
                            st.session_state["result"] = new_result
                            st.rerun()
                        except OptimizationError as e:
                            st.error(f"❌ {e}")

            with b_btn2:
                if st.button("🔄 Neu optimieren", use_container_width=True):
                    try:
                        new_result = _run_optimization(budget_value, formation_key)
                        st.session_state["result"] = new_result
                        st.rerun()
                    except OptimizationError as e:
                        st.error(f"❌ {e}")

    # 3. Anzeige des Spielfelds & KPIs
    result = st.session_state.get("result")
    if result:
        arena_meta = (st.session_state.get("matchup_data") or {}).get("arena_meta") or {}
        if arena_meta:
            raw_ch_name = str(arena_meta.get("challenge_name", "") or "").strip()
            verified_cnt = int(arena_meta.get("count_arena_live", 0)) + int(arena_meta.get("count_arena_cv", 0))
            total_cnt = int(arena_meta.get("total_players", 0))
            lineup_df = result.get("lineup")
            lineup_fb_cnt = (
                int((lineup_df["mv_source"].astype(str) == "liga_fallback").sum())
                if isinstance(lineup_df, pd.DataFrame) and "mv_source" in lineup_df.columns
                else 0
            )
            if lineup_fb_cnt > 0:
                st.warning(
                    f"⚠️ {lineup_fb_cnt} Spieler in der aktuellen Aufstellung ohne Arena-Preis nutzen gerundeten Liga-Fallback `Liga*`."
                )
            elif verified_cnt > 0:
                if raw_ch_name and "Challenge-Value cv" not in raw_ch_name:
                    st.caption(f"🏟️ **Arena-Marktwerte aktiv** ({raw_ch_name} · {verified_cnt}/{total_cnt} Spieler verifiziert)")
                else:
                    st.caption(f"🏟️ **Arena-Marktwerte aktiv** ({verified_cnt}/{total_cnt} Bundesliga-Spieler verifiziert)")

        render_kpis(result)

        if "all_formation_scores" in result and result["all_formation_scores"]:
            with st.expander("🔍 Mathematischer Formations-Vergleich (xP aller Formationen)", expanded=False):
                scores_df = pd.DataFrame(
                    [
                        {"Formation": f, "Erreichbare xP": pts, "Gewählt": "✅ Ja" if f == result["formation"] else "Nein"}
                        for f, pts in sorted(result["all_formation_scores"].items(), key=lambda x: x[1], reverse=True)
                    ]
                )
                st.dataframe(scores_df, use_container_width=True, hide_index=True)

        st.markdown("")
        render_pitch(result["lineup"], result["captain_id"])
        st.markdown("")
        render_detail_table(result["lineup"], result["captain_id"])

        # --- BEREICH D: SPIELER-RANKING & GEGNER-DvP MATRIX (MATCHUP-EXPLORER) ---
        st.markdown("")
        with st.expander("🏆 Spieler-Ranking & Gegner-DvP Matrix (Matchup-Explorer)", expanded=False):
            m_data_ui = st.session_state.get("matchup_data") or {}
            md_lbl_ui = m_data_ui.get("matchday_label", "Aktueller Spieltag")
            src_ui = m_data_ui.get("source", "LigaInsider Live")
            info_c1, info_c2 = st.columns([3, 2])
            with info_c1:
                st.caption(
                    f"📅 **{md_lbl_ui}** · Datenquelle: **{src_ui}** · "
                    "Bewertet alle Spieler nach Matchup-xP (auf Basis bereinigter Median-Punkte ohne Ausreißer), Median-Punkten, Gegner-DvP & Preis-Leistung."
                )
            with info_c2:
                if st.button("ℹ️ Wie funktioniert das Ranking-System?", use_container_width=True):
                    st.session_state["show_ranking_def"] = not st.session_state["show_ranking_def"]

            if st.session_state.get("show_ranking_def", False):
                st.info(
                    "### 🧠 Logik von Gegner-DvP, Ranking-System & Konflikt-Vermeidung\n"
                    "1. **📊 Bereinigter Median statt Ø-Punkte:** Aus der Spieltags-Historie jedes Spielers werden "
                    "extreme Ausreißer nach oben und unten per IQR-Filter (`[Q1 − 1,5 × IQR, Q3 + 1,5 × IQR]`) entfernt "
                    "und anschließend der **Median** gebildet.\n"
                    "2. **🔀 Startelfwahrscheinlichkeit & Doppel-Positionen:** Stehen auf LigaInsider zwei Spieler auf einer "
                    "Position, werden beide nicht mehr pauschal mit 100 % gewertet. Stattdessen wird `P(Start)` dynamisch aus "
                    "LigaInsider-Reihenfolge (1./2. Wahl) und der **Startelf-Quote der letzten 5 Spiele** aufgeteilt.\n"
                    "3. **🛡️ Gegner-DvP (Defense vs. Position):** Aus allen bisherigen Bundesliga-Spieltagen auf LigaInsider wird berechnet, "
                    "wie viele Punkte jede Mannschaft pro Position (**TW, ABW, MIT, ST**) zulässt (inkl. Empirical-Bayes-Glättung gegen Ausreißer). "
                    "Dazu kommen Teamstärke-Differenz und Heim-/Auswärtsfaktor.\n"
                    "4. **🏆 4-Säulen Spieler-Ranking (0–100 Punkte pro Position):**\n"
                    "   - **40 % Matchup-xP:** `Bereinigter Median × P(Startelf) × Matchup-Faktor`\n"
                    "   - **25 % Bereinigter Median (Roh-Klasse):** Damit starke Stammspieler durch ein schweres Spiel nicht komplett verschwinden\n"
                    "   - **20 % Gegner-DvP & Kontext:** Wie dankbar ist das konkrete Duell an diesem Spieltag?\n"
                    "   - **15 % Preis-Leistung (`Pkt / Mio. €`):** Berücksichtigt den Kickbase-Arena-Marktwert gezielt\n"
                    "5. **⚔️ Konflikt-Vermeidung im Optimizer:**\n"
                    "   - **Hartes Verbot:** Torwart von Team A wird **nicht** zusammen mit einem Stürmer von Gegner B aufgestellt "
                    "(außer du hast beide Spieler manuell gehalten/fixiert).\n"
                    "   - **Weiche Strafen:** Torwart vs. gegn. Mittelfeld (`-12 Pkt`), Abwehr vs. gegn. Stürmer (`-8 Pkt` + `-4 Pkt` je weiterem Spieler) "
                    "und Abwehr vs. gegn. Mittelfeld (`-3,5 Pkt`)."
                )

            exp_tab1, exp_tab2 = st.tabs([
                "🏆 Spieler-Ranking (Alle Kandidaten)",
                "🛡️ Gegner-DvP Matrix (Punkte zugelassen pro Position)",
            ])

            with exp_tab1:
                rank_pool = (
                    st.session_state["optimizable"].copy()
                    if st.session_state.get("optimizable") is not None
                    else full_pool_df.copy()
                )
                f_col1, f_col2, f_col3 = st.columns([2, 2, 2])
                with f_col1:
                    pos_filter = st.selectbox(
                        "Position filtern:",
                        options=["Alle", "TW", "ABW", "MIT", "ST"],
                        index=0,
                    )
                with f_col2:
                    only_li_starter = st.checkbox("Nur sichere Startelf (≥ 80 %)", value=False)
                with f_col3:
                    max_mv_pool = max(10, int(round(float(rank_pool["market_value"].max() or 50_000_000) / 1_000_000)) + 1)
                    max_mv_filter = st.slider(
                        "Max. Marktwert (Mio. €):",
                        min_value=1,
                        max_value=max_mv_pool,
                        value=max_mv_pool,
                    )

                if pos_filter != "Alle" and "position_label" in rank_pool.columns:
                    rank_pool = rank_pool[rank_pool["position_label"] == pos_filter]
                if only_li_starter and "p_start" in rank_pool.columns:
                    rank_pool = rank_pool[rank_pool["p_start"] >= 0.8]
                rank_pool = rank_pool[rank_pool["market_value"] <= max_mv_filter * 1_000_000].copy()

                if "ranking_score" in rank_pool.columns:
                    rank_pool = rank_pool.sort_values(["ranking_score", "xp"], ascending=[False, False])

                if not rank_pool.empty:
                    rank_view = pd.DataFrame({
                        "Pos-Rang": rank_pool["pos_rank"].astype(int) if "pos_rank" in rank_pool.columns else "-",
                        "Name": rank_pool["name"],
                        "Verein": rank_pool["team"],
                        "Pos": rank_pool["position_label"] if "position_label" in rank_pool.columns else rank_pool["position"],
                        "Gegner": rank_pool["match_label"] if "match_label" in rank_pool.columns else "—",
                        "DvP": rank_pool.apply(
                            lambda r: f"{r.get('dvp_label', '')} (#{int(r.get('dvp_rank', 9))})"
                            if str(r.get("match_label", "—")) != "—" else "—",
                            axis=1,
                        ),
                        "Faktor": rank_pool["matchup_factor"].apply(lambda f: f"{(float(f) - 1.0) * 100:+.0f}%")
                        if "matchup_factor" in rank_pool.columns else "0%",
                        "Median Pkt": (
                            rank_pool["median_points"] if "median_points" in rank_pool.columns else rank_pool["average_points"]
                        ).round(1),
                        "Ø Pkt": rank_pool["average_points"].round(1),
                        "Matchup-xP": rank_pool["xp"].round(1),
                        "Marktwert": rank_pool.apply(_format_mv_with_source, axis=1),
                        "Pkt/Mio": rank_pool["pts_per_mio"].round(1) if "pts_per_mio" in rank_pool.columns else 0.0,
                        "Starts (L5)": rank_pool.apply(
                            lambda r: (
                                f"{int(r.get('recent_starts_5', 0))}/{int(r.get('recent_games_5', 0))}"
                                if int(r.get("recent_games_5", 0) or 0) > 0
                                else "—"
                            ),
                            axis=1,
                        ),
                        "P(Start)": rank_pool["p_start"].apply(lambda p: f"{float(p):.0%}") if "p_start" in rank_pool.columns else "—",
                        "LigaInsider": rank_pool["li_status"] if "li_status" in rank_pool.columns else "—",
                        "Score": rank_pool["ranking_score"].round(1) if "ranking_score" in rank_pool.columns else 0.0,
                        "Tier": rank_pool["ranking_grade"] if "ranking_grade" in rank_pool.columns else "—",
                        "Begründung": rank_pool["ranking_reason"] if "ranking_reason" in rank_pool.columns else "—",
                    })
                    st.dataframe(rank_view, use_container_width=True, hide_index=True, height=420)
                else:
                    st.info("Keine Spieler für die gewählten Filter gefunden.")

            with exp_tab2:
                dvp_rows = m_data_ui.get("dvp_table_rows", [])
                if dvp_rows:
                    st.caption(
                        "Zeigt, wie viele LigaInsider-Punkte ein Verein im Schnitt gegen die jeweilige Position zulässt "
                        "(inkl. Faktor vs. Liga-Durchschnitt und Rang #1 = schwerster Gegner bis #18 = dankbarstes Matchup)."
                    )
                    dvp_df = pd.DataFrame(dvp_rows)
                    display_dvp_cols = [c for c in dvp_df.columns if not c.startswith("_")]
                    st.dataframe(dvp_df[display_dvp_cols], use_container_width=True, hide_index=True, height=460)
                else:
                    st.info("Noch keine Gegner-DvP-Matrix geladen. Klicke in der Sidebar auf „Daten neu laden & Optimieren“.")
    else:
        st.markdown("---")
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown(
                """
                <div style="text-align:center; padding:3rem 2rem; background: linear-gradient(135deg, #14281d 0%, #1e293b 100%);
                            border-radius:16px; border:1px solid rgba(102, 187, 106, 0.35);">
                    <div style="font-size:3rem; margin-bottom:1rem;">🏟️</div>
                    <h3 style="color:#ffffff; margin:0 0 0.5rem;">Bereit für den Spieltag?</h3>
                    <p style="color:#cbd5e1; margin:0; font-size:0.9rem;">
                        Gib deine Zugangsdaten ein und klicke auf <strong>„Daten neu laden & Optimieren"</strong>.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ===========================================================================
# TAB 2: KICKTIPP LIVE-PROGNOSEN (100% LigaInsider Live-Daten)
# ===========================================================================
with tab_kicktipp:
    st.markdown("### 🎯 KickTipp Live-Analyse & Spieltagstipps (100% LigaInsider)")
    st.caption(
        "Alle Daten werden live von **LigaInsider** gezogen: Aktueller Spieltag, alle bisherigen Saisonergebnisse, "
        "Gesamt-/Heim-/Auswärtstabelle, Tore & Gegentore, fehlende Schlüsselspieler (inkl. Toranteil & Noten) "
        "sowie taktische Team-Rankings (Standards-Stärke vs. Standards-Anfälligkeit, Luftkampf, Großchancen, Defensiv-Fehler)."
    )

    btn_col1, btn_col2 = st.columns([3, 2])
    with btn_col1:
        btn_scrape_kt = st.button(
            "🔄 Alle Daten jetzt live von LigaInsider laden & Tipps neu berechnen",
            type="primary",
            use_container_width=True,
        )
    with btn_col2:
        if "show_key_player_def" not in st.session_state:
            st.session_state["show_key_player_def"] = False
        if st.button(
            "ℹ️ Wie ist ein Schlüsselspieler definiert?",
            use_container_width=True,
        ):
            st.session_state["show_key_player_def"] = not st.session_state["show_key_player_def"]

    if st.session_state.get("show_key_player_def", False):
        st.info(
            "### 🧠 Definition & Kriterien für einen Schlüsselspieler (100 % LigaInsider-Daten)\n"
            "Ein verletzter, gesperrter oder angeschlagener Spieler wird automatisch als **Schlüsselspieler** eingestuft, "
            "sobald **mindestens eines** der folgenden objektiven Kriterien (inkl. der **vergangenen Saisons 2025/26 & 2024/25**) erfüllt ist:\n\n"
            "1. **🏆 Vorjahres-Leistungsträger & Stammkräfte (Saison 2025/26 & 2024/25 auf LigaInsider):**\n"
            "   - **Vorjahres-Topscorer:** Mindestens **7 Scorerpunkte** (Tore + Vorlagen) oder **≥ 15 % Anteil** an allen Teamtoren in einer der beiden Vorsaisons *(z. B. Jens Stage mit 11 Scorern 25/26 und 15 Scorern 24/25)*.\n"
            "   - **Vorjahres-Stammspieler / Dauerbrenner:** Mindestens **20 Bundesliga-Einsätze mit ≥ 65 Ø-Minuten** oder **≥ 1.000 LigaInsider-Gesamtpunkte** im Saison-Performance-Index.\n"
            "   - **Vorjahres-Top-Benotung:** Mindestens **15 Einsätze** mit **Ø ≥ 45 LigaInsider-Punkten** oder einer **Ø-Note ≤ 3,35**.\n"
            "2. **⚡ Aktuelle Saison (Laufende Bundesliga-Saison auf LigaInsider):**\n"
            "   - **Torbeteiligung:** Mindestens **3 Scorerpunkte** oder **≥ 15 % Anteil** an den bisherigen Saisontoren des Teams.\n"
            "   - **Stammplatz & Spielzeit:** Mindestens **360 Einsatzminuten** in der laufenden Saison.\n"
            "   - **Chancen & Performance-Index:** Mindestens **3 kreierte Großchancen** oder **Ø ≥ 48 LigaInsider-Punkte** (bei mind. 3 Einsätzen).\n"
            "3. **👑 Taktische Schlüsselrolle im Kernkader:**\n"
            "   - Kapitäne, gesetzte Stammtorhüter, Abwehrchefs, primäre Standard-Schützen und Zielspieler.\n\n"
            "*Hinweis zur Gewichtung:* Dadurch werden auch etablierte Schlüsselspieler zuverlässig erkannt, die in der laufenden Saison "
            "verletzungsbedingt erst wenig gespielt haben."
        )

    # Falls noch alte Daten ohne die neue LigaInsider-Engine im Session-State liegen, automatisch neu laden
    cached_kt = st.session_state.get("kicktipp_results")
    needs_reload = (
        btn_scrape_kt
        or cached_kt is None
        or not isinstance(cached_kt, dict)
        or cached_kt.get("engine_version") != ENGINE_VERSION
    )

    if needs_reload:
        with st.spinner("🕵️ Lade Spieltag, bisherige Ergebnisse, Tabellen (Gesamt/Heim/Auswärts), Tore/Gegentore, Schlüsselspieler & Taktik live von LigaInsider..."):
            importlib.reload(kicktipp_learning)
            importlib.reload(kicktipp_engine)
            st.session_state["kicktipp_results"] = kicktipp_engine.run_kicktipp_live_pipeline(
                use_self_learning=True
            )

    kt_data = st.session_state["kicktipp_results"]

    if kt_data:
        md_label = kt_data.get("matchday_label", "Aktueller Spieltag")
        matches_analyzed = kt_data.get("matches_analyzed", 0)
        inj_scraped = kt_data.get("total_injuries_scraped", 0)
        key_missing_cnt = kt_data.get("total_key_players_missing", 0)
        learning_report = kt_data.get("learning_report") or {}

        ctrl_col1, ctrl_col2 = st.columns([3, 1])
        with ctrl_col1:
            use_sl_toggle = st.checkbox(
                "🧠 Selbstlern-Kalibrierung aktiv (Tipps automatisch aus den letzten Spieltagen optimieren)",
                value=st.session_state.get("use_self_learning", True),
                help="Schaltet live zwischen den selbstkalibrierten Tipps und dem unkalibrierten Basismodell um.",
            )
            st.session_state["use_self_learning"] = use_sl_toggle
        with ctrl_col2:
            if st.button("🗑️ Lern-Historie zurücksetzen", use_container_width=True):
                kicktipp_learning.reset_learning_state()
                st.session_state["kicktipp_results"] = None
                st.rerun()

        k_col1, k_col2, k_col3, k_col4 = st.columns(4)
        with k_col1:
            st.metric("📅 Spieltag (LigaInsider)", md_label)
        with k_col2:
            st.metric("⚽ Bisherige Saisonspiele", f"{matches_analyzed} Spiele")
        with k_col3:
            st.metric("🏥 Ausfälle (LigaInsider)", f"{inj_scraped} Spieler")
        with k_col4:
            st.metric("🚨 Fehlende Schlüsselspieler", f"{key_missing_cnt} Leistungsträger")

        # -------------------------------------------------------------------
        # Selbstlern-Analyse: Fehler-Diagnose, Ausreißer-Ausschluss & Kalibrierung
        # -------------------------------------------------------------------
        if learning_report and learning_report.get("matches_evaluated", 0) > 0:
            base_sum = learning_report.get("baseline_summary", {})
            cal_sum = learning_report.get("calibrated_summary", {})
            out_cnt = int(learning_report.get("outliers_excluded_count", 0))
            strong_devs = learning_report.get("strong_deviations", [])
            outlier_evals = learning_report.get("outlier_evals", [])
            non_out_evals = learning_report.get("non_outlier_evals", [])
            cal_improved = bool(learning_report.get("calibration_improved", False))

            out_hint = ""
            if outlier_evals:
                ex_out = outlier_evals[0]
                out_hint = f" ({ex_out.get('home_short', ex_out['home'])} {ex_out['actual']} {ex_out.get('away_short', ex_out['away'])})"

            sl_banner = (
                f"📊 **Selbstlern-Bilanz ({learning_report.get('eval_window', 'Letzte Spieltage')}):** "
                f"Ø KickTipp-Punkte `{base_sum.get('avg_kt_pts', 0):.2f}` → `{cal_sum.get('avg_kt_pts', 0):.2f}` | "
                f"xG-Fehler (MAE) `{base_sum.get('lambda_mae', 0):.2f}` → `{cal_sum.get('lambda_mae', 0):.2f}` | "
                f"`{out_cnt}` Ausreißer ausgeschlossen{out_hint} | "
                f"`{len(strong_devs)}` starke Abweichungen analysiert"
            )
            st.caption(sl_banner)

            with st.expander("🧠 Selbstlern-Analyse: Warum weichen Tipps ab & automatische Anpassung", expanded=False):
                if cal_improved:
                    st.success(f"✅ {learning_report.get('message', '')}")
                else:
                    st.info(f"ℹ️ {learning_report.get('message', '')}")

                sl_k1, sl_k2, sl_k3, sl_k4 = st.columns(4)
                with sl_k1:
                    st.metric(
                        "Ø KickTipp-Pkt (Basis → Kalibriert)",
                        f"{cal_sum.get('avg_kt_pts', 0):.2f}",
                        delta=f"{cal_sum.get('avg_kt_pts', 0) - base_sum.get('avg_kt_pts', 0):+.2f}",
                    )
                with sl_k2:
                    st.metric(
                        "xG-Fehler MAE (kleiner = besser)",
                        f"{cal_sum.get('lambda_mae', 0):.3f}",
                        delta=f"{cal_sum.get('lambda_mae', 0) - base_sum.get('lambda_mae', 0):+.3f}",
                        delta_color="inverse",
                    )
                with sl_k3:
                    st.metric(
                        "Tendenz-Quote",
                        f"{cal_sum.get('tendency_rate_pct', 0):.1f}%",
                        delta=f"{cal_sum.get('tendency_rate_pct', 0) - base_sum.get('tendency_rate_pct', 0):+.1f}%",
                    )
                with sl_k4:
                    st.metric(
                        "Ausgeschlossene Ausreißer",
                        f"{out_cnt} Spiele",
                        delta=f"{len(strong_devs)} starke Abweichungen",
                        delta_color="off",
                    )

                sl_tab1, sl_tab2, sl_tab3 = st.tabs([
                    "🔍 Warum weichen meine Tipps ab?",
                    "⚙️ Automatische Berechnungs-Anpassungen",
                    "📈 Vorher-Nachher & Verlauf",
                ])

                with sl_tab1:
                    diag_filter = st.radio(
                        "Spiele filtern:",
                        options=["Starke Abweichungen", "Alle bewerteten Spiele", "Ausgeschlossene Ausreißer"],
                        horizontal=True,
                    )
                    if diag_filter == "Starke Abweichungen":
                        items_to_show = strong_devs
                    elif diag_filter == "Ausgeschlossene Ausreißer":
                        items_to_show = outlier_evals
                    else:
                        items_to_show = sorted(
                            learning_report.get("match_evaluations", []),
                            key=lambda x: (-int(x.get("md", 0)), x.get("kt_points", 0)),
                        )

                    if not items_to_show:
                        st.info("Keine Spiele in dieser Filter-Ansicht gefunden.")
                    else:
                        for ev in items_to_show:
                            is_out = bool(ev.get("is_outlier"))
                            badge = (
                                "🚫 Ausreißer – aus Lernmodell ausgeschlossen"
                                if is_out
                                else f"{ev.get('kt_points', 0)} Pkt ({ev.get('kt_label', '')})"
                            )
                            st.markdown(
                                f"**{ev.get('md', '?')}. Spieltag: {ev['home']} – {ev['away']}** &nbsp;|&nbsp; "
                                f"Unser Tipp: `{ev['tip']}` *(xG {ev['lambda_home']:.2f}:{ev['lambda_away']:.2f})* "
                                f"vs. Real: **`{ev['actual']}`** &nbsp;|&nbsp; **{badge}**"
                            )
                            if is_out:
                                st.warning(
                                    "**Ausreißer-Schutz aktiv:** " + " ".join(ev.get("reasons", []))
                                )
                            else:
                                st.markdown("**Warum weicht mein Tipp so stark vom echten Ergebnis ab?**" if ev.get("is_strong_deviation") else "**Analyse:**")
                                for r_txt in ev.get("reasons", []):
                                    st.markdown(f"- {r_txt}")
                                if ev.get("recommended_action"):
                                    st.caption(f"🛠️ Abgeleitete Anpassung: {ev['recommended_action']}")
                            st.markdown("---")

                with sl_tab2:
                    sys_findings = learning_report.get("systematic_findings", [])
                    if sys_findings:
                        st.markdown("##### 🧭 Systematische Erkenntnisse aus den letzten Spieltagen")
                        for sf in sys_findings:
                            st.markdown(f"- {sf}")

                    param_changes = learning_report.get("parameter_changes", [])
                    st.markdown("##### 🎛️ Angepasste Berechnungs-Parameter")
                    if param_changes:
                        p_df = pd.DataFrame([
                            {
                                "Parameter": p["label"],
                                "Basis-Wert": p["default_value"],
                                "Gelernter Wert": p["learned_value"],
                                "Änderung": f"{p['delta']:+.3f}",
                                "Begründung": p["reason"],
                            }
                            for p in param_changes
                        ])
                        st.dataframe(p_df, use_container_width=True, hide_index=True)
                    else:
                        st.info("Alle globalen Modell-Parameter liegen bereits auf ihrem Optimalwert.")

                    team_adjs = learning_report.get("team_adjustments_summary", [])
                    st.markdown("##### 🏟️ Gelernte Team-Korrekturen (ohne Ausreißer)")
                    if team_adjs:
                        t_df = pd.DataFrame([
                            {
                                "Verein": ta["team"],
                                "Offensiv-Korrektur (xG)": f"{ta['attack_adj']:+.2f}",
                                "Defensiv-Korrektur (xG)": f"{ta['concede_adj']:+.2f}",
                                "Reguläre Spiele": ta["matches"],
                                "Befund": ta["reason"],
                            }
                            for ta in team_adjs
                        ])
                        st.dataframe(t_df, use_container_width=True, hide_index=True)
                    else:
                        st.info("Keine signifikanten Team-Abweichungen über der Schrumpfungsschwelle.")

                with sl_tab3:
                    md_comp = learning_report.get("matchday_comparison", [])
                    if md_comp:
                        st.markdown("##### 📅 Spieltags-Vergleich: Basismodell vs. Selbstlern-Kalibrierung")
                        st.dataframe(pd.DataFrame(md_comp), use_container_width=True, hide_index=True)

                    live_tracked = learning_report.get("live_tracked_evals", [])
                    if live_tracked:
                        st.markdown("##### 📌 Auswertung gespeicherter Live-Tipps")
                        lt_df = pd.DataFrame([
                            {
                                "Spieltag": lt["matchday"],
                                "Partie": lt["match"],
                                "Basis-Tipp": lt["basis_tip"],
                                "Kalibrierter Tipp": lt["calibrated_tip"],
                                "Ergebnis": lt["actual"],
                                "Basis Pkt": lt["basis_pts"],
                                "Kalibriert Pkt": lt["calibrated_pts"],
                                "Ausreißer": "Ja" if lt["is_outlier"] else "Nein",
                            }
                            for lt in live_tracked
                        ])
                        st.dataframe(lt_df, use_container_width=True, hide_index=True)
        elif learning_report:
            st.info(f"ℹ️ {learning_report.get('message', '')}")

        st.markdown(
            """
            <style>
            /* Garantierter Maximal-Kontrast (WCAG AAA): Dunkle Scoreboard-Header mit reinweißer Schrift */
            div[data-testid="stExpander"] details {
                border: 1px solid rgba(102, 187, 106, 0.45) !important;
                border-left: 6px solid #4caf50 !important;
                border-radius: 10px !important;
                margin-bottom: 0.6rem !important;
                transition: all 0.15s ease-in-out;
            }
            div[data-testid="stExpander"] details:hover {
                border-color: #66bb6a !important;
                box-shadow: 0 4px 14px rgba(76, 175, 80, 0.28) !important;
            }
            div[data-testid="stExpander"] details summary {
                padding: 0.85rem 1.2rem !important;
                background: linear-gradient(90deg, #14281d 0%, #1e293b 100%) !important;
                color: #ffffff !important;
                border-radius: 8px !important;
            }
            div[data-testid="stExpander"] details summary p,
            div[data-testid="stExpander"] details summary span,
            div[data-testid="stExpander"] details summary strong,
            div[data-testid="stExpander"] details summary svg {
                font-size: 1.15rem !important;
                font-weight: 700 !important;
                color: #ffffff !important;
                fill: #ffffff !important;
                margin: 0 !important;
            }
            /* Ergebnis-Badge im Expander-Header: Leuchtendes Grün mit reinweißer Schrift */
            div[data-testid="stExpander"] details summary code,
            div[data-testid="stExpander"] details summary code * {
                background-color: #2e7d32 !important;
                color: #ffffff !important;
                font-size: 1.22rem !important;
                font-weight: 800 !important;
                padding: 4px 14px !important;
                border-radius: 7px !important;
                border: 2px solid #81c784 !important;
                letter-spacing: 1.5px !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(f"#### ⚽ Begegnungen & Ergebnistipps ({md_label})")
        st.caption("👆 **Klicke auf eine Begegnung**, um alle Statistiken (Tabellensituation, Tore/Gegentore, bisherige Ergebnisse, Schlüsselspieler & Standards) aufzuklappen.")

        for match in kt_data["predictions"]:
            det = match.get("details", {})
            h_rank = det.get("home_rank", "-")
            a_rank = det.get("away_rank", "-")
            h_v_rank = det.get("home_venue_rank", "-")
            a_v_rank = det.get("away_venue_rank", "-")
            h_pts = det.get("home_points", 0)
            a_pts = det.get("away_points", 0)
            h_wdl = det.get("home_wdl", "")
            a_wdl = det.get("away_wdl", "")
            h_goals = det.get("home_goals", "0:0")
            a_goals = det.get("away_goals", "0:0")
            h_gd = det.get("home_goal_diff", 0)
            a_gd = det.get("away_goal_diff", 0)
            h_v_goals = det.get("home_venue_goals", "0:0")
            a_v_goals = det.get("away_venue_goals", "0:0")
            h_v_pts = det.get("home_venue_points", 0)
            a_v_pts = det.get("away_venue_points", 0)
            use_sl_display = st.session_state.get("use_self_learning", True)
            cal_applied_match = bool(det.get("calibration_applied", False))
            uncal_tip = det.get("uncalibrated_tip", match["tip"])
            uncal_lam_h = float(det.get("uncalibrated_lambda_home", det.get("lambda_home", 1.3)))
            uncal_lam_a = float(det.get("uncalibrated_lambda_away", det.get("lambda_away", 1.1)))
            uncal_probs = det.get("uncalibrated_probabilities", det.get("probabilities", {"home": 34, "draw": 33, "away": 33}))

            if use_sl_display:
                display_tip = match["tip"]
                probs = det.get("probabilities", {"home": 34, "draw": 33, "away": 33})
                lam_h = det.get("lambda_home", 1.3)
                lam_a = det.get("lambda_away", 1.1)
            else:
                display_tip = uncal_tip
                probs = uncal_probs
                lam_h = uncal_lam_h
                lam_a = uncal_lam_a

            insights = det.get("insights", [])
            h_rec = det.get("home_recent_results", [])
            a_rec = det.get("away_recent_results", [])
            h_tac = det.get("home_tactical", {})
            a_tac = det.get("away_tactical", {})

            h_gd_str = f"+{h_gd}" if isinstance(h_gd, int) and h_gd > 0 else str(h_gd)
            a_gd_str = f"+{a_gd}" if isinstance(a_gd, int) and a_gd > 0 else str(a_gd)

            # Prominente, kontraststarke Kopfzeile: Wer gegen Wen + Ergebnis-Tipp als klarer Code-Badge
            expander_label = f"⚽  **{match['home']}**   –   **{match['away']}**   ·   Tipp:  `{display_tip}`"

            with st.expander(expander_label, expanded=False):
                # Großes Scoreboard-Banner im aufgeklappten Bereich (immer weiß auf dunkelgrün)
                st.markdown(
                    f"""
                    <div style="background:linear-gradient(135deg, #1b5e20 0%, #2e7d32 100%);color:#ffffff;
                                padding:14px 20px;border-radius:10px;margin-top:6px;margin-bottom:12px;
                                display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;
                                border:1px solid rgba(255,255,255,0.2);">
                        <div style="flex:1;text-align:right;padding-right:18px;">
                            <div style="font-size:1.15rem;font-weight:700;color:#ffffff;">🏠 {match['home']}</div>
                            <div style="font-size:0.84rem;color:#e8f5e9;">Platz #{h_rank} ({h_pts} Pkt) • {h_goals} Tore ({h_gd_str})</div>
                        </div>
                        <div style="background:rgba(0,0,0,0.32);padding:8px 22px;border-radius:8px;text-align:center;min-width:125px;border:1px solid rgba(255,255,255,0.25);">
                            <div style="font-size:1.65rem;font-weight:800;letter-spacing:2px;color:#ffffff;">{display_tip}</div>
                            <div style="font-size:0.76rem;color:#e8f5e9;">xG (λ): {lam_h:.2f} : {lam_a:.2f}</div>
                        </div>
                        <div style="flex:1;text-align:left;padding-left:18px;">
                            <div style="font-size:1.15rem;font-weight:700;color:#ffffff;">{match['away']} 🚌</div>
                            <div style="font-size:0.84rem;color:#e8f5e9;">Platz #{a_rank} ({a_pts} Pkt) • {a_goals} Tore ({a_gd_str})</div>
                        </div>
                    </div>
                    <div style="text-align:center;font-size:0.88rem;color:#f8fafc;background:#1e293b;
                                padding:9px 14px;border-radius:8px;margin-bottom:14px;border:1px solid rgba(255,255,255,0.12);">
                        <strong style="color:#ffffff;">1X2-Wahrscheinlichkeiten:</strong> &nbsp;
                        🏠 Heimsieg: <strong style="color:#81c784;">{probs['home']}%</strong> &nbsp;|&nbsp;
                        🤝 Remis: <strong style="color:#ffd54f;">{probs['draw']}%</strong> &nbsp;|&nbsp;
                        🚌 Auswärtssieg: <strong style="color:#64b5f6;">{probs['away']}%</strong>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                delta_h = float(det.get("calibration_delta_home", 0.0))
                delta_a = float(det.get("calibration_delta_away", 0.0))
                if use_sl_display and cal_applied_match and (
                    match["tip"] != uncal_tip or abs(delta_h) >= 0.08 or abs(delta_a) >= 0.08
                ):
                    st.info(
                        f"🧠 **Selbstlern-Anpassung aktiv:** Basis-Tipp `{uncal_tip}` "
                        f"(xG {uncal_lam_h:.2f}:{uncal_lam_a:.2f}) → Angepasst auf **`{match['tip']}`** "
                        f"(xG {lam_h:.2f}:{lam_a:.2f})"
                    )

                # Wichtigste Prognose-Gründe auf einen Blick
                if insights:
                    st.markdown("##### 💡 Entscheidende Faktoren für diesen Tipp")
                    for ins in insights:
                        st.markdown(f"- {ins}")
                    st.markdown("---")

                # Detaillierte Gegenüberstellung (Heim vs. Auswärts)
                d_col1, d_col2 = st.columns(2)
                with d_col1:
                    st.markdown(f"##### 🏠 {match['home']}")
                    st.markdown(
                        f"- **📊 Tabellensituation (LigaInsider):** Platz **#{h_rank}** (`{h_pts} Punkte`, Bilanz `{h_wdl}`)\n"
                        f"- **⚽ Tore & Gegentore (Gesamt):** `{h_goals} Tore` (Tordifferenz `{h_gd_str}`)\n"
                        f"- **🏟️ Heimtabelle (LigaInsider):** Platz **#{h_v_rank}** (`{h_v_pts} Punkte`, `{h_v_goals} Tore`)\n"
                        f"- **📈 Form & letzte 5 Spiele:** `{det.get('home_form_str', '—')}` ({', '.join(h_rec) if h_rec else '—'})\n"
                        f"- **🎯 Standards & Taktik (LigaInsider):**\n"
                        f"  - Standards-Offensivwert: `{h_tac.get('standard_attack_score', 78)}` | Standards-Anfälligkeit: `{h_tac.get('standard_vulnerability_score', 25)}`\n"
                        f"  - Luftkampfquote: `{h_tac.get('aerial_quote', 50.0)}%` | Kreierte Großchancen: `{h_tac.get('big_chances_created', 0)}` | Schüsse aufs Tor: `{h_tac.get('shots_on_target', 0)}`\n"
                        f"  - TW-Strafraumbeherrschung: `{h_tac.get('gk_box_command_quote', 65.0)}%` | Begangene Fouls: `{h_tac.get('fouls_committed', 0)}`"
                    )
                    h_km = det.get("home_key_missing", [])
                    if h_km:
                        st.warning(
                            "🚨 **Fehlende Schlüsselspieler (LigaInsider):**\n"
                            + "\n".join(f"- **{kp['name']}** ({kp['key_description']} – *{kp.get('reason', 'Ausfall')}*)" for kp in h_km)
                        )
                    else:
                        st.success(f"✅ Keine akuten Schlüsselspieler-Ausfälle ({det.get('home_total_injuries', 0)} Kader-Ausfälle gesamt)")

                with d_col2:
                    st.markdown(f"##### 🚌 {match['away']}")
                    st.markdown(
                        f"- **📊 Tabellensituation (LigaInsider):** Platz **#{a_rank}** (`{a_pts} Punkte`, Bilanz `{a_wdl}`)\n"
                        f"- **⚽ Tore & Gegentore (Gesamt):** `{a_goals} Tore` (Tordifferenz `{a_gd_str}`)\n"
                        f"- **🛣️ Auswärtstabelle (LigaInsider):** Platz **#{a_v_rank}** (`{a_v_pts} Punkte`, `{a_v_goals} Tore`)\n"
                        f"- **📈 Form & letzte 5 Spiele:** `{det.get('away_form_str', '—')}` ({', '.join(a_rec) if a_rec else '—'})\n"
                        f"- **🎯 Standards & Taktik (LigaInsider):**\n"
                        f"  - Standards-Offensivwert: `{a_tac.get('standard_attack_score', 78)}` | Standards-Anfälligkeit: `{a_tac.get('standard_vulnerability_score', 25)}`\n"
                        f"  - Luftkampfquote: `{a_tac.get('aerial_quote', 50.0)}%` | Kreierte Großchancen: `{a_tac.get('big_chances_created', 0)}` | Schüsse aufs Tor: `{a_tac.get('shots_on_target', 0)}`\n"
                        f"  - TW-Strafraumbeherrschung: `{a_tac.get('gk_box_command_quote', 65.0)}%` | Begangene Fouls: `{a_tac.get('fouls_committed', 0)}`"
                    )
                    a_km = det.get("away_key_missing", [])
                    if a_km:
                        st.warning(
                            "🚨 **Fehlende Schlüsselspieler (LigaInsider):**\n"
                            + "\n".join(f"- **{kp['name']}** ({kp['key_description']} – *{kp.get('reason', 'Ausfall')}*)" for kp in a_km)
                        )
                    else:
                        st.success(f"✅ Keine akuten Schlüsselspieler-Ausfälle ({det.get('away_total_injuries', 0)} Kader-Ausfälle gesamt)")

        st.markdown("")
        # Gesamte LigaInsider-Tabellen ebenfalls zum Aufklappen
        if kt_data.get("standings_table"):
            with st.expander("📊 Komplette LigaInsider-Tabellen aufklappen (Gesamt-, Heim- & Auswärtstabelle inkl. Tore, Gegentore & Taktik)", expanded=False):
                tbl_tab1, tbl_tab2, tbl_tab3 = st.tabs([
                    "🏆 Gesamttabelle, Tore/Gegentore & Taktik (LigaInsider)",
                    "🏠 Heimtabelle (LigaInsider)",
                    "🚌 Auswärtstabelle (LigaInsider)",
                ])
                with tbl_tab1:
                    st.dataframe(pd.DataFrame(kt_data["standings_table"]), use_container_width=True, hide_index=True)
                with tbl_tab2:
                    if kt_data.get("home_standings_table"):
                        st.dataframe(pd.DataFrame(kt_data["home_standings_table"]), use_container_width=True, hide_index=True)
                with tbl_tab3:
                    if kt_data.get("away_standings_table"):
                        st.dataframe(pd.DataFrame(kt_data["away_standings_table"]), use_container_width=True, hide_index=True)

        st.markdown("")
        st.markdown("#### 🏅 Saison-Bonusfragen (Mathematisch ermittelt)")
        b_col1, b_col2 = st.columns(2)
        for idx, bq in enumerate(kt_data["bonus_questions"]):
            target_col = b_col1 if idx % 2 == 0 else b_col2
            with target_col:
                with st.expander(f"{bq['question']}", expanded=True):
                    st.markdown(f"**Tipp:** `{bq['answer']}`")
                    st.markdown(f"**Wahrscheinlichkeit:** {bq['confidence']}")
                    st.caption(f"💡 *Begründung:* {bq['reasoning']}")

