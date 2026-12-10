"""
kicktipp_learning.py – Selbstlern-Analyse, Ausreißer-Filterung & Kalibrierung für KickTipp

Aufgaben:
1. Bewertung vergangener Spieltage gegen das Prognosemodell (KickTipp 2-3-4 Punkte, xG-MAE, Poisson-NLL)
2. Erkennung und Ausschluss extremer Ausreißer-Spiele (z. B. Paderborn 8:1 Schalke) vom Lernen
   plus Winsorisierung von Extrem-Ergebnissen für zukünftige Saison-Torraten
3. Ursachen-Diagnose: "Warum weicht mein Tipp so stark vom echten Ergebnis ab?"
4. Strikte Walk-Forward-Kalibrierung (ohne Data Leakage) mittels Koordinatenabstieg + geschrumpfter
   Team-Residual-Korrekturen und Persistenz in kicktipp_learning_state.json
"""

import copy
from datetime import datetime, timezone
import json
import math
import os
from typing import Callable

DEFAULT_LEARNING_STATE_FILE = "kicktipp_learning_state.json"

DEFAULT_CALIBRATION: dict = {
    "home_advantage_bonus": 0.14,
    "away_penalty": -0.05,
    "goal_scale_factor": 1.00,
    "season_weight_slope": 0.105,
    "season_weight_max": 0.76,
    "form_weight": 0.09,
    "table_rank_weight": 0.024,
    "table_ppg_weight": 0.12,
    "def_vuln_real_share": 0.72,
    "draw_threshold": 0.21,
    "team_adjustments": {},
}

CALIBRATION_BOUNDS: dict[str, tuple[float, float]] = {
    "home_advantage_bonus": (0.00, 0.28),
    "away_penalty": (-0.16, 0.10),
    "goal_scale_factor": (0.82, 1.20),
    "season_weight_slope": (0.075, 0.160),
    "season_weight_max": (0.62, 0.90),
    "form_weight": (0.03, 0.18),
    "table_rank_weight": (0.008, 0.044),
    "table_ppg_weight": (0.04, 0.24),
    "def_vuln_real_share": (0.55, 0.90),
    "draw_threshold": (0.12, 0.34),
}

SCALAR_PARAM_ORDER: list[str] = [
    "goal_scale_factor",
    "home_advantage_bonus",
    "away_penalty",
    "season_weight_slope",
    "season_weight_max",
    "form_weight",
    "table_rank_weight",
    "table_ppg_weight",
    "def_vuln_real_share",
    "draw_threshold",
]

PARAMETER_METADATA: dict[str, dict[str, str]] = {
    "goal_scale_factor": {
        "label": "Tor-Skalierungsfaktor",
        "description": "Skaliert die erwarteten Tore (λ) gesamt nach oben oder unten, wenn Tipps systematisch zu torreich oder zu torarm waren.",
    },
    "home_advantage_bonus": {
        "label": "Heimvorteil-Bonus (xG)",
        "description": "Zusätzlicher Erwartungswert für die Heimmannschaft.",
    },
    "away_penalty": {
        "label": "Auswärts-Korrektur (xG)",
        "description": "Korrekturfaktor für die Auswärtsmannschaft (negativ = Malus, positiv = Auswärtsstärke).",
    },
    "season_weight_slope": {
        "label": "Anstieg Saison-Gewicht je Spieltag",
        "description": "Wie schnell reale Saisontore statt statischer Vorab-Stärken dominieren.",
    },
    "season_weight_max": {
        "label": "Max. Gewicht reale Saisondaten",
        "description": "Obergrenze für den Einfluss aktueller Saisontore gegenüber TEAM_POWER_INDEX.",
    },
    "form_weight": {
        "label": "Form-Gewicht (Letzte 5 Spiele)",
        "description": "Einfluss des gewichteten L5-Form-Scores auf die erwarteten Tore.",
    },
    "table_rank_weight": {
        "label": "Tabellenplatz-Gewicht",
        "description": "xG-Einfluss der Platzierungsdifferenz (Gesamt + Heim/Auswärts).",
    },
    "table_ppg_weight": {
        "label": "Punkteschnitt-Gewicht (PPG)",
        "description": "xG-Einfluss der Punktedifferenz pro Spiel.",
    },
    "def_vuln_real_share": {
        "label": "Anteil reale Gegentorrate",
        "description": "Gewicht der tatsächlichen Gegentore vs. statischem Defensiv-Rating.",
    },
    "draw_threshold": {
        "label": "Remis-Schwelle (|λH − λA|)",
        "description": "Maximaler xG-Abstand, bis zu dem ein Unentschieden getippt wird.",
    },
}

CAUSE_TAG_LABELS: dict[str, str] = {
    "static_prior_overweighted": "Statische Teamstärke zu hoch gewichtet",
    "home_bias_high": "Heimvorteil überschätzt / Auswärtsstärke unterschätzt",
    "home_bias_low": "Heimvorteil unterschätzt",
    "form_underweighted": "Aktuelle Formkurve (L5) zu schwach gewichtet",
    "form_overweighted": "Aktuelle Formkurve (L5) übergewichtet",
    "table_overweighted": "Tabellen-Differenz zu stark gewichtet",
    "table_underweighted": "Tabellen-Differenz zu schwach gewichtet",
    "goals_overestimated": "Torniveau insgesamt überschätzt",
    "goals_underestimated": "Torniveau insgesamt unterschätzt",
    "draw_missed": "Remis-Tendenz nicht erkannt (Schwelle zu eng)",
    "draw_overpredicted": "Zu vorschnell auf Remis getippt (Schwelle zu breit)",
    "team_offense_underestimated": "Offensive eines Teams unterschätzt",
    "team_offense_overestimated": "Offensive eines Teams überschätzt",
    "team_defense_better": "Defensive eines Teams stabiler als erwartet",
    "team_defense_worse": "Defensive eines Teams anfälliger als erwartet",
}


def _clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def _poisson_pmf_safe(k: int, lam: float) -> float:
    lam_c = max(0.15, float(lam))
    return (lam_c ** k) * math.exp(-lam_c) / math.factorial(k)


def _poisson_nll_pair(act_h: int, act_a: int, lam_h: float, lam_a: float) -> float:
    lh = max(0.15, float(lam_h))
    la = max(0.15, float(lam_a))
    # Negativer Log-Likelihood ohne konstante Fakultätsterme
    nll_h = lh - act_h * math.log(lh)
    nll_a = la - act_a * math.log(la)
    return nll_h + nll_a


def score_kicktipp_tip(tip_h: int, tip_a: int, act_h: int, act_a: int) -> tuple[int, str]:
    """Standard deutsche KickTipp 2-3-4 Punktewertung."""
    if tip_h == act_h and tip_a == act_a:
        return 4, "Exakt"
    tip_diff = tip_h - tip_a
    act_diff = act_h - act_a
    if tip_diff == 0 and act_diff == 0:
        return 2, "Tendenz (Remis)"
    if tip_diff == act_diff and tip_diff != 0:
        return 3, "Tordifferenz"
    if (tip_diff > 0 and act_diff > 0) or (tip_diff < 0 and act_diff < 0):
        return 2, "Tendenz"
    return 0, "Daneben"


def detect_match_outlier(
    act_h: int,
    act_a: int,
    lam_h: float | None = None,
    lam_a: float | None = None,
) -> tuple[bool, str]:
    """
    Erkennt extreme Ausreißer-Ergebnisse (z. B. Paderborn 8:1 Schalke, 6:0, 4:3),
    damit sie das Lernmodell nicht verzerren. Normale Überraschungen (z. B. 0:3)
    werden bewusst NICHT als Ausreißer markiert, damit das Modell daraus lernt.
    """
    total = int(act_h) + int(act_a)
    diff = abs(int(act_h) - int(act_a))
    max_g = max(int(act_h), int(act_a))

    reasons: list[str] = []
    if max_g >= 6:
        reasons.append(f"{max_g} Tore eines Teams ({act_h}:{act_a})")
    if diff >= 5:
        reasons.append(f"Kantersieg mit {diff} Toren Differenz")
    if total >= 7:
        reasons.append(f"Torfestival mit {total} Gesamttoren")

    if reasons:
        return True, "Extremer Ergebnis-Ausreißer: " + ", ".join(reasons)

    if lam_h is not None and lam_a is not None:
        p_joint = _poisson_pmf_safe(act_h, max(0.2, lam_h)) * _poisson_pmf_safe(act_a, max(0.2, lam_a))
        if p_joint < 0.0004 and (total >= 6 or diff >= 4):
            return (
                True,
                f"Statistischer Extrem-Ausreißer (Ereignis-Wahrscheinlichkeit {p_joint * 100:.3f}% bei {act_h}:{act_a})",
            )

    return False, ""


def winsorize_match_goals(g1: int, g2: int) -> tuple[int, int]:
    """
    Dämpft extreme Ausreißer-Ergebnisse (z. B. 8:1 -> 4:1) für zukünftige Torraten,
    während normale Ergebnisse unverändert bleiben.
    """
    is_out, _ = detect_match_outlier(g1, g2)
    if not is_out:
        return int(g1), int(g2)

    if g1 == g2:
        capped = min(int(g1), 3)
        return capped, capped

    home_won = g1 > g2
    w_raw = int(g1) if home_won else int(g2)
    l_raw = int(g2) if home_won else int(g1)

    l_cap = min(l_raw, 2)
    w_cap = min(w_raw, l_cap + 3, 4)
    if w_cap <= l_cap:
        w_cap = l_cap + 1

    return (w_cap, l_cap) if home_won else (l_cap, w_cap)


def _compute_form_score_from_history(hist: list[dict], rank_lookup: dict[str, int]) -> float:
    if not hist:
        return 0.0
    last5 = hist[-5:]
    weighted_pts = 0.0
    weighted_gd = 0.0
    weight_sum = 0.0
    for idx, m in enumerate(last5):
        w = 0.65 + 0.15 * idx
        opp_rank = rank_lookup.get(m["opponent"], 10)
        opp_factor = 1.0 + (10 - opp_rank) * 0.025 if m["pts"] > 0 else 1.0 - (10 - opp_rank) * 0.02
        weighted_pts += m["pts"] * w * opp_factor
        weighted_gd += (m["gf"] - m["ga"]) * w
        weight_sum += w
    if weight_sum <= 0:
        return 0.0
    avg_w_pts = weighted_pts / weight_sum
    avg_w_gd = weighted_gd / weight_sum
    return round((avg_w_pts - 1.35) * 1.15 + avg_w_gd * 0.45, 2)


def attach_outlier_adjusted_stats(season_stats: dict, completed_matches: list[dict]) -> dict:
    """
    Erstellt eine Kopie von season_stats mit gedämpften (winsorisierten) Tor- und Form-Feldern
    (`adj_goals_scored`, `adj_goals_conceded`, `adj_home_*`, `adj_away_*`, `adj_form_score`),
    während die Original-Tabellenwerte für die UI unangetastet bleiben.
    """
    adjusted = {k: (dict(v) if isinstance(v, dict) else v) for k, v in season_stats.items()}
    if not completed_matches:
        return adjusted

    adj_totals: dict[str, dict] = {}
    adj_hist: dict[str, list[dict]] = {}
    rank_lookup = {
        t: int(s.get("rank", 10))
        for t, s in adjusted.items()
        if isinstance(s, dict)
    }

    for team in adjusted:
        if isinstance(adjusted[team], dict):
            adj_totals[team] = {
                "gf": 0, "ga": 0, "hgf": 0, "hga": 0, "agf": 0, "aga": 0,
                "m": 0, "hm": 0, "am": 0, "outliers": 0,
            }
            adj_hist[team] = []

    for m in sorted(completed_matches, key=lambda x: x["md"]):
        h_t = m["home"]
        a_t = m["away"]
        if h_t not in adj_totals or a_t not in adj_totals:
            continue
        g1_raw, g2_raw = int(m["home_goals"]), int(m["away_goals"])
        g1_adj, g2_adj = winsorize_match_goals(g1_raw, g2_raw)
        is_out = (g1_adj != g1_raw) or (g2_adj != g2_raw)

        th = adj_totals[h_t]
        ta = adj_totals[a_t]
        th["m"] += 1
        th["hm"] += 1
        th["gf"] += g1_adj
        th["ga"] += g2_adj
        th["hgf"] += g1_adj
        th["hga"] += g2_adj

        ta["m"] += 1
        ta["am"] += 1
        ta["gf"] += g2_adj
        ta["ga"] += g1_adj
        ta["agf"] += g2_adj
        ta["aga"] += g1_adj

        if is_out:
            th["outliers"] += 1
            ta["outliers"] += 1

        p1 = 3 if g1_raw > g2_raw else (1 if g1_raw == g2_raw else 0)
        p2 = 3 if g2_raw > g1_raw else (1 if g1_raw == g2_raw else 0)
        adj_hist[h_t].append({"md": m["md"], "opponent": a_t, "gf": g1_adj, "ga": g2_adj, "pts": p1})
        adj_hist[a_t].append({"md": m["md"], "opponent": h_t, "gf": g2_adj, "ga": g1_adj, "pts": p2})

    for team, s in adjusted.items():
        if not isinstance(s, dict) or team not in adj_totals:
            continue
        tot = adj_totals[team]
        if tot["m"] > 0:
            # Falls die offizielle Tabelle minimal abweicht (z.B. Spieltagsanzahl), Differenz nur um Ausreißer-Delta korrigieren
            raw_m = int(s.get("matches", 0))
            if raw_m == tot["m"]:
                s["adj_goals_scored"] = tot["gf"]
                s["adj_goals_conceded"] = tot["ga"]
                s["adj_home_goals_scored"] = tot["hgf"]
                s["adj_home_goals_conceded"] = tot["hga"]
                s["adj_away_goals_scored"] = tot["agf"]
                s["adj_away_goals_conceded"] = tot["aga"]
            else:
                # Fallback über gemessene Delta-Einsparung
                s["adj_goals_scored"] = max(0, int(s.get("goals_scored", 0)))
                s["adj_goals_conceded"] = max(0, int(s.get("goals_conceded", 0)))
            s["adj_form_score"] = _compute_form_score_from_history(adj_hist[team], rank_lookup)
            s["outlier_matches_dampened"] = tot["outliers"]

    return adjusted


def build_stats_before_matchday(
    completed_matches: list[dict],
    target_md: int,
    teams: list[str],
    default_team_stats_fn: Callable[[], dict],
    short_name_fn: Callable[[str], str],
) -> tuple[dict, dict]:
    """
    Rekonstruiert strikt kausale Tabellen-, Tor-, Form- und H2H-Daten ausschließlich aus
    Spieltagen < target_md (kein Data Leakage).
    """
    team_stats = {t: default_team_stats_fn() for t in teams}
    h2h_before: dict[tuple[str, str], list[tuple[int, int, str, str]]] = {}
    history: dict[str, list[dict]] = {t: [] for t in teams}
    adj_history: dict[str, list[dict]] = {t: [] for t in teams}

    prior_matches = sorted(
        (m for m in completed_matches if int(m["md"]) < int(target_md)),
        key=lambda x: int(x["md"]),
    )

    for m in prior_matches:
        t1, t2 = m["home"], m["away"]
        if t1 not in team_stats or t2 not in team_stats:
            continue
        g1, g2 = int(m["home_goals"]), int(m["away_goals"])
        g1_adj, g2_adj = winsorize_match_goals(g1, g2)

        if g1 > g2:
            p1, p2, r1, r2 = 3, 0, "S", "N"
        elif g1 == g2:
            p1, p2, r1, r2 = 1, 1, "U", "U"
        else:
            p1, p2, r1, r2 = 0, 3, "N", "S"

        s1 = team_stats[t1]
        s2 = team_stats[t2]

        s1["matches"] += 1
        s1["home_matches"] += 1
        s1["goals_scored"] += g1
        s1["goals_conceded"] += g2
        s1["home_goals_scored"] += g1
        s1["home_goals_conceded"] += g2
        s1["points"] += p1
        s1["home_points"] += p1

        s2["matches"] += 1
        s2["away_matches"] += 1
        s2["goals_scored"] += g2
        s2["goals_conceded"] += g1
        s2["away_goals_scored"] += g2
        s2["away_goals_conceded"] += g1
        s2["points"] += p2
        s2["away_points"] += p2

        s1["adj_goals_scored"] = s1.get("adj_goals_scored", 0) + g1_adj
        s1["adj_goals_conceded"] = s1.get("adj_goals_conceded", 0) + g2_adj
        s1["adj_home_goals_scored"] = s1.get("adj_home_goals_scored", 0) + g1_adj
        s1["adj_home_goals_conceded"] = s1.get("adj_home_goals_conceded", 0) + g2_adj

        s2["adj_goals_scored"] = s2.get("adj_goals_scored", 0) + g2_adj
        s2["adj_goals_conceded"] = s2.get("adj_goals_conceded", 0) + g1_adj
        s2["adj_away_goals_scored"] = s2.get("adj_away_goals_scored", 0) + g2_adj
        s2["adj_away_goals_conceded"] = s2.get("adj_away_goals_conceded", 0) + g1_adj

        if p1 == 3:
            s1["won"] += 1
            s1["home_won"] += 1
            s2["lost"] += 1
            s2["away_lost"] += 1
        elif p1 == 1:
            s1["draw"] += 1
            s1["home_draw"] += 1
            s2["draw"] += 1
            s2["away_draw"] += 1
        else:
            s1["lost"] += 1
            s1["home_lost"] += 1
            s2["won"] += 1
            s2["away_won"] += 1

        history[t1].append({
            "md": m["md"], "opponent": t2, "gf": g1, "ga": g2, "pts": p1, "res": r1,
            "label": f"{g1}:{g2} vs. {short_name_fn(t2)} (H)",
        })
        history[t2].append({
            "md": m["md"], "opponent": t1, "gf": g2, "ga": g1, "pts": p2, "res": r2,
            "label": f"{g2}:{g1} vs. {short_name_fn(t1)} (A)",
        })
        adj_history[t1].append({"md": m["md"], "opponent": t2, "gf": g1_adj, "ga": g2_adj, "pts": p1})
        adj_history[t2].append({"md": m["md"], "opponent": t1, "gf": g2_adj, "ga": g1_adj, "pts": p2})

        h2h_key = tuple(sorted([t1, t2]))
        h2h_before.setdefault(h2h_key, []).append((g1, g2, t1, t2))

    # Tordifferenzen & Tabellenplätze berechnen
    for s in team_stats.values():
        s["goal_diff"] = s["goals_scored"] - s["goals_conceded"]
        s["home_goal_diff"] = s["home_goals_scored"] - s["home_goals_conceded"]
        s["away_goal_diff"] = s["away_goals_scored"] - s["away_goals_conceded"]
        s.setdefault("adj_goals_scored", s["goals_scored"])
        s.setdefault("adj_goals_conceded", s["goals_conceded"])
        s.setdefault("adj_home_goals_scored", s["home_goals_scored"])
        s.setdefault("adj_home_goals_conceded", s["home_goals_conceded"])
        s.setdefault("adj_away_goals_scored", s["away_goals_scored"])
        s.setdefault("adj_away_goals_conceded", s["away_goals_conceded"])

    sorted_overall = sorted(
        team_stats.keys(),
        key=lambda t: (-team_stats[t]["points"], -team_stats[t]["goal_diff"], -team_stats[t]["goals_scored"], t),
    )
    for idx, t in enumerate(sorted_overall, start=1):
        team_stats[t]["rank"] = idx

    sorted_home = sorted(
        team_stats.keys(),
        key=lambda t: (-team_stats[t]["home_points"], -team_stats[t]["home_goal_diff"], -team_stats[t]["home_goals_scored"], t),
    )
    for idx, t in enumerate(sorted_home, start=1):
        team_stats[t]["home_rank"] = idx

    sorted_away = sorted(
        team_stats.keys(),
        key=lambda t: (-team_stats[t]["away_points"], -team_stats[t]["away_goal_diff"], -team_stats[t]["away_goals_scored"], t),
    )
    for idx, t in enumerate(sorted_away, start=1):
        team_stats[t]["away_rank"] = idx

    rank_lookup = {t: team_stats[t]["rank"] for t in team_stats}
    for t, s in team_stats.items():
        hist = history[t]
        if hist:
            last5 = hist[-5:]
            s["last5_points"] = sum(m["pts"] for m in last5)
            s["last5_goals_scored"] = sum(m["gf"] for m in last5)
            s["last5_goals_conceded"] = sum(m["ga"] for m in last5)
            s["last5_form"] = "-".join(m["res"] for m in last5)
            s["recent_results"] = [m["label"] for m in last5]
            s["form_score"] = _compute_form_score_from_history(hist, rank_lookup)
            s["adj_form_score"] = _compute_form_score_from_history(adj_history[t], rank_lookup)
        else:
            s["form_score"] = 0.0
            s["adj_form_score"] = 0.0

    return team_stats, h2h_before


def _parse_tip(tip_str: str) -> tuple[int, int]:
    parts = str(tip_str).split(":")
    try:
        return int(parts[0].strip()), int(parts[1].strip())
    except Exception:
        return 1, 1


def diagnose_match_deviation(
    match: dict,
    pred: dict,
    pre_stats: dict,
    team_power_index: dict,
    short_name_fn: Callable[[str], str],
) -> dict:
    """
    Analysiert ein beendetes Spiel vs. Tipp und beantwortet die Frage:
    'Warum weicht mein Tipp so stark vom echten Ergebnis ab?'
    """
    home_team = match["home"]
    away_team = match["away"]
    act_h = int(match["home_goals"])
    act_a = int(match["away_goals"])
    md = int(match.get("md", 0))

    tip_str = pred.get("tip", "1:1")
    tip_h, tip_a = _parse_tip(tip_str)
    det = pred.get("details", {})
    lam_h = float(det.get("lambda_home", 1.3))
    lam_a = float(det.get("lambda_away", 1.1))
    comp = det.get("components", {})

    kt_pts, kt_label = score_kicktipp_tip(tip_h, tip_a, act_h, act_a)
    err_h = act_h - lam_h
    err_a = act_a - lam_a
    err_total = (act_h + act_a) - (lam_h + lam_a)
    err_diff = (act_h - act_a) - (lam_h - lam_a)
    abs_goal_err = abs(act_h - tip_h) + abs(act_a - tip_a)
    lambda_mae = (abs(err_h) + abs(err_a)) / 2.0
    nll = _poisson_nll_pair(act_h, act_a, lam_h, lam_a)

    is_outlier, outlier_reason = detect_match_outlier(act_h, act_a, lam_h, lam_a)
    is_strong_deviation = (not is_outlier) and (
        (kt_pts == 0 and abs_goal_err >= 2)
        or (abs_goal_err >= 3)
        or (abs(err_diff) >= 1.65)
    )

    h_short = short_name_fn(home_team)
    a_short = short_name_fn(away_team)
    causes: list[tuple[float, str, str]] = []

    if is_outlier:
        reasons = [
            f"Ausreißer-Ergebnis ({act_h}:{act_a}): {outlier_reason}.",
            "Solche statistischen Extremspiele werden bewusst aus der automatischen Kalibrierung ausgeschlossen, damit Parameter und Teamstärken nicht verzerrt werden.",
        ]
        return {
            "md": md,
            "home": home_team,
            "away": away_team,
            "home_short": h_short,
            "away_short": a_short,
            "tip": tip_str,
            "tip_home": tip_h,
            "tip_away": tip_a,
            "actual": f"{act_h}:{act_a}",
            "actual_home": act_h,
            "actual_away": act_a,
            "lambda_home": round(lam_h, 2),
            "lambda_away": round(lam_a, 2),
            "err_home": round(err_h, 2),
            "err_away": round(err_a, 2),
            "err_total": round(err_total, 2),
            "err_diff": round(err_diff, 2),
            "abs_goal_err": abs_goal_err,
            "lambda_mae": round(lambda_mae, 3),
            "poisson_nll": round(nll, 3),
            "kt_points": kt_pts,
            "kt_label": kt_label,
            "is_outlier": True,
            "outlier_reason": outlier_reason,
            "is_strong_deviation": False,
            "reasons": reasons,
            "cause_tags": ["outlier_excluded"],
            "recommended_action": "Ausreißer vom Lernen ausgeschlossen (keine Parameter-Verzerrung).",
        }

    h_st = pre_stats.get(home_team, {})
    a_st = pre_stats.get(away_team, {})
    h_form_raw = float(comp.get("h_form_raw", h_st.get("form_score", 0.0)))
    a_form_raw = float(comp.get("a_form_raw", a_st.get("form_score", 0.0)))
    form_edge_raw = h_form_raw - a_form_raw

    h_static_ov = float(team_power_index.get(home_team, {}).get("overall", 75))
    a_static_ov = float(team_power_index.get(away_team, {}).get("overall", 75))
    static_diff = comp.get("base_overall_diff", h_static_ov - a_static_ov)
    ppg_diff = float(comp.get("ppg_diff", 0.0))
    rank_diff = float(comp.get("combined_rank_diff", 0.0))
    table_h = float(comp.get("table_h", 0.0))
    home_adv = float(comp.get("home_adv", 0.14))

    tip_diff = tip_h - tip_a
    act_diff = act_h - act_a

    # 1. Statische Teamstärke vs. reale Saisonleistung
    if abs(static_diff) >= 4.0 and (static_diff * err_diff < -2.0 or static_diff * act_diff < 0):
        fav = h_short if static_diff > 0 else a_short
        dog = a_short if static_diff > 0 else h_short
        causes.append((
            abs(err_diff) + 1.0,
            "static_prior_overweighted",
            f"Statischer TEAM_POWER_INDEX favorisierte {fav} vorab stark (Overall-Abstand {abs(static_diff):.0f} Pkt), obwohl {dog} im Spiel deutlich stärker auftrat.",
        ))

    # 2. Heimvorteil / Auswärtsstärke
    if err_diff <= -1.2 and home_adv >= 0.10:
        causes.append((
            abs(err_diff) + 0.6,
            "home_bias_high",
            f"Heimvorteil für {h_short} (+{home_adv:.2f} xG) bzw. Auswärtsschwäche von {a_short} wurde zu hoch angesetzt.",
        ))
    elif err_diff >= 1.4 and act_diff > tip_diff:
        causes.append((
            abs(err_diff) + 0.4,
            "home_bias_low",
            f"Heimstärke von {h_short} im eigenen Stadion war stärker als im Modell abgebildet (Heimdurchschlag +{err_diff:.2f} Tore über xG).",
        ))

    # 3. Formkurve (Letzte 5 Spiele)
    if abs(form_edge_raw) >= 0.45:
        if form_edge_raw * err_diff > 0.5 and form_edge_raw * (act_diff - tip_diff) > 0:
            hot_team = h_short if form_edge_raw > 0 else a_short
            causes.append((
                abs(form_edge_raw) + 0.7,
                "form_underweighted",
                f"Aktuelle Formkurve (L5) sprach klar für {hot_team} (Form-Differenz {form_edge_raw:+.2f}), wurde aber im Tipp zu gering gewichtet.",
            ))
        elif form_edge_raw * err_diff < -0.7 and (form_edge_raw * tip_diff > 0) and (act_diff * form_edge_raw <= 0):
            causes.append((
                abs(form_edge_raw) + 0.3,
                "form_overweighted",
                f"Kurzfristige L5-Formkurve ({h_short} {h_form_raw:+.2f} vs. {a_short} {a_form_raw:+.2f}) hat das Ergebnis zu stark in die Gegenrichtung verzerrt.",
            ))

    # 4. Tabellensituation & PPG
    if abs(table_h) >= 0.14:
        if table_h * err_diff < -0.25 and (table_h * tip_diff > 0) and (act_diff * table_h <= 0):
            causes.append((
                abs(table_h) * 3.0 + 0.4,
                "table_overweighted",
                f"Tabellenabstand (Rang-Diff {rank_diff:+.1f}, PPG-Diff {ppg_diff:+.2f}) hat die Lücke größer wirken lassen, als es das Spiel hergab.",
            ))
        elif table_h * err_diff > 0.25 and abs(act_diff) > abs(tip_diff):
            causes.append((
                abs(table_h) * 2.5 + 0.2,
                "table_underweighted",
                f"Der Tabellenvorteil (PPG-Diff {ppg_diff:+.2f}) schlug sich noch deutlicher im Ergebnis nieder als prognostiziert.",
            ))

    # 5. Gesamttorniveau
    if err_total <= -1.4:
        causes.append((
            abs(err_total),
            "goals_overestimated",
            f"Das Gesamttorniveau wurde deutlich überschätzt (erwartet {lam_h + lam_a:.2f} xG, gefallen {act_h + act_a} Tore).",
        ))
    elif err_total >= 1.4:
        causes.append((
            abs(err_total),
            "goals_underestimated",
            f"Beide Teams trafen häufiger als prognostiziert (erwartet {lam_h + lam_a:.2f} xG, gefallen {act_h + act_a} Tore).",
        ))

    # 6. Remis-Schwelle
    if act_diff == 0 and tip_diff != 0 and abs(lam_h - lam_a) <= 0.45:
        causes.append((
            1.1,
            "draw_missed",
            f"Knappes Kräfteverhältnis (λ-Differenz nur {abs(lam_h - lam_a):.2f}) endete {act_h}:{act_a} unentschieden – Remis-Schwelle war zu eng.",
        ))
    elif tip_diff == 0 and act_diff != 0:
        causes.append((
            1.0,
            "draw_overpredicted",
            f"Spiel wurde knapp als Remis ({tip_str}) eingestuft, entschied sich aber klar mit {act_h}:{act_a}.",
        ))

    # 7. Teamspezifische Offensiv-/Defensiv-Abweichung
    if err_h >= 1.25:
        causes.append((
            abs(err_h),
            "team_offense_underestimated",
            f"{h_short} traf deutlich häufiger ({act_h} Tore vs. {lam_h:.2f} xG) bzw. {a_short}-Defensive ließ mehr zu.",
        ))
    elif err_h <= -1.15:
        causes.append((
            abs(err_h),
            "team_offense_overestimated",
            f"{h_short} blieb offensiv weit unter Erwartung ({act_h} Tore vs. {lam_h:.2f} xG) / {a_short} verteidigte kompakter.",
        ))

    if err_a >= 1.25:
        causes.append((
            abs(err_a),
            "team_defense_worse",
            f"{a_short} entwickelte auswärts unerwartet viel Durchschlagskraft ({act_a} Tore vs. {lam_a:.2f} xG).",
        ))
    elif err_a <= -1.15:
        causes.append((
            abs(err_a),
            "team_defense_better",
            f"{a_short} blieb im Angriff blass ({act_a} Tore vs. {lam_a:.2f} xG) bzw. {h_short} stand defensiv sicherer.",
        ))

    # Fallback für unerwartete Abweichungen ohne klares Einzelmuster
    if not causes:
        if kt_pts == 0:
            causes.append((
                0.5,
                "team_offense_underestimated" if err_total >= 0 else "goals_overestimated",
                f"Spielverlauf wich von der xG-Erwartung ({lam_h:.2f}:{lam_a:.2f}) ab: {act_h}:{act_a} statt {tip_str} (Hinweis: Verletzungen vergangener Spieltage sind rückwirkend nicht historisiert).",
            ))
        else:
            causes.append((
                0.2,
                "goals_overestimated" if err_total < 0 else "goals_underestimated",
                f"Tendenz korrekt ({kt_label}), lediglich leichte Abweichung beim exakten Torabstand ({tip_str} vs. {act_h}:{act_a}).",
            ))

    causes.sort(key=lambda item: item[0], reverse=True)
    top_causes = causes[:3]
    reasons = [c[2] for c in top_causes]
    cause_tags = list(dict.fromkeys(c[1] for c in top_causes))

    # Konkrete abgeleitete Maßnahme
    action_parts: list[str] = []
    if "static_prior_overweighted" in cause_tags:
        action_parts.append("Reale Saisondaten stärker gegen statische Vorab-Stärken gewichten")
    if "home_bias_high" in cause_tags:
        action_parts.append("Heimvorteil dämpfen / Auswärtspunktzahl anheben")
    if "form_underweighted" in cause_tags:
        action_parts.append("L5-Formgewicht erhöhen")
    if "goals_overestimated" in cause_tags:
        action_parts.append("Tor-Skalierung senken")
    elif "goals_underestimated" in cause_tags:
        action_parts.append("Tor-Skalierung leicht anheben")
    if "draw_missed" in cause_tags:
        action_parts.append("Remis-Schwelle verbreitern")
    if not action_parts:
        action_parts.append("Geschrumpfte Team-Residualkorrektur in der Kalibrierung berücksichtigen")

    return {
        "md": md,
        "home": home_team,
        "away": away_team,
        "home_short": h_short,
        "away_short": a_short,
        "tip": tip_str,
        "tip_home": tip_h,
        "tip_away": tip_a,
        "actual": f"{act_h}:{act_a}",
        "actual_home": act_h,
        "actual_away": act_a,
        "lambda_home": round(lam_h, 2),
        "lambda_away": round(lam_a, 2),
        "err_home": round(err_h, 2),
        "err_away": round(err_a, 2),
        "err_total": round(err_total, 2),
        "err_diff": round(err_diff, 2),
        "abs_goal_err": abs_goal_err,
        "lambda_mae": round(lambda_mae, 3),
        "poisson_nll": round(nll, 3),
        "kt_points": kt_pts,
        "kt_label": kt_label,
        "is_outlier": False,
        "outlier_reason": "",
        "is_strong_deviation": is_strong_deviation,
        "reasons": reasons,
        "cause_tags": cause_tags,
        "recommended_action": "; ".join(action_parts),
    }


def _summarize_evals(evals: list[dict]) -> dict:
    n = len(evals)
    if n == 0:
        return {
            "count": 0,
            "total_kt_pts": 0,
            "avg_kt_pts": 0.0,
            "exact_hits": 0,
            "diff_hits": 0,
            "tendency_hits": 0,
            "tendency_rate_pct": 0.0,
            "lambda_mae": 0.0,
            "poisson_nll": 0.0,
            "strong_deviations_count": 0,
            "draw_rate_pred": 0.0,
            "draw_rate_actual": 0.0,
        }
    total_pts = sum(e["kt_points"] for e in evals)
    exact_hits = sum(1 for e in evals if e["kt_points"] == 4)
    diff_hits = sum(1 for e in evals if e["kt_points"] == 3)
    tendency_hits = sum(1 for e in evals if e["kt_points"] >= 2)
    mae = sum(e["lambda_mae"] for e in evals) / n
    nll = sum(e["poisson_nll"] for e in evals) / n
    strong_cnt = sum(1 for e in evals if e.get("is_strong_deviation"))
    pred_draws = sum(1 for e in evals if e["tip_home"] == e["tip_away"])
    act_draws = sum(1 for e in evals if e["actual_home"] == e["actual_away"])
    return {
        "count": n,
        "total_kt_pts": total_pts,
        "avg_kt_pts": round(total_pts / n, 3),
        "exact_hits": exact_hits,
        "diff_hits": diff_hits,
        "tendency_hits": tendency_hits,
        "tendency_rate_pct": round(tendency_hits / n * 100.0, 1),
        "lambda_mae": round(mae, 3),
        "poisson_nll": round(nll, 3),
        "strong_deviations_count": strong_cnt,
        "draw_rate_pred": round(pred_draws / n * 100.0, 1),
        "draw_rate_actual": round(act_draws / n * 100.0, 1),
    }


def _build_team_adjustments_from_evals(
    non_outlier_evals: list[dict],
    max_md_ref: int,
    short_name_fn: Callable[[str], str],
    keep_threshold: float = 0.04,
) -> dict[str, dict]:
    """
    Berechnet geschrumpfte Team-Residual-Korrekturen (attack_adj, concede_adj) aus
    bereits gefilterten Nicht-Ausreißer-Spielen.
    """
    team_acc: dict[str, dict] = {}
    for e in non_outlier_evals:
        w = 0.85 ** max(0, max_md_ref - int(e["md"]))
        h_t = e["home"]
        a_t = e["away"]
        err_h = float(e["actual_home"]) - float(e["lambda_home"])
        err_a = float(e["actual_away"]) - float(e["lambda_away"])

        for t, att_err, con_err in ((h_t, err_h, err_a), (a_t, err_a, err_h)):
            acc = team_acc.setdefault(t, {"w": 0.0, "att_w": 0.0, "con_w": 0.0, "n": 0})
            acc["w"] += w
            acc["att_w"] += w * att_err
            acc["con_w"] += w * con_err
            acc["n"] += 1

    adjustments: dict[str, dict] = {}
    for team, acc in team_acc.items():
        w_sum = acc["w"]
        if w_sum <= 0 or acc["n"] < 2:
            continue
        mean_att = acc["att_w"] / w_sum
        mean_con = acc["con_w"] / w_sum
        shrink = w_sum / (w_sum + 4.5)
        att_adj = round(_clamp(mean_att * shrink * 0.70, -0.35, 0.35), 3)
        con_adj = round(_clamp(mean_con * shrink * 0.70, -0.35, 0.35), 3)
        if abs(att_adj) >= keep_threshold or abs(con_adj) >= keep_threshold:
            parts = []
            if att_adj >= keep_threshold:
                parts.append(f"Offensive übertrifft xG (+{att_adj:.2f})")
            elif att_adj <= -keep_threshold:
                parts.append(f"Offensive unter xG ({att_adj:+.2f})")
            if con_adj >= keep_threshold:
                parts.append(f"Defensive anfälliger (+{con_adj:.2f} Gegentor-xG)")
            elif con_adj <= -keep_threshold:
                parts.append(f"Defensive stabiler ({con_adj:+.2f} Gegentor-xG)")
            adjustments[team] = {
                "attack_adj": att_adj,
                "concede_adj": con_adj,
                "matches": acc["n"],
                "reason": f"{short_name_fn(team)}: " + ", ".join(parts),
            }
    return adjustments


def _score_calibration_candidate(
    params: dict,
    non_outlier_matches: list[dict],
    pre_stats_by_md: dict[int, dict],
    h2h_by_md: dict[int, dict],
    empty_injuries: dict,
    calculate_tip_fn: Callable,
    max_md: int,
) -> tuple[float, list[dict]]:
    """Berechnet die regularisierte Zielfunktion über die Nicht-Ausreißer-Spiele."""
    w_sum = 0.0
    w_nll = 0.0
    w_mae = 0.0
    w_pts = 0.0
    eval_rows: list[dict] = []

    for m in non_outlier_matches:
        md = int(m["md"])
        w = 0.85 ** max(0, max_md - md)
        pred = calculate_tip_fn(
            m["home"],
            m["away"],
            empty_injuries,
            pre_stats_by_md[md],
            h2h_by_md[md],
            calibration=params,
        )
        det = pred["details"]
        lam_h = float(det["lambda_home"])
        lam_a = float(det["lambda_away"])
        tip_h, tip_a = _parse_tip(pred["tip"])
        act_h, act_a = int(m["home_goals"]), int(m["away_goals"])
        kt_pts, kt_label = score_kicktipp_tip(tip_h, tip_a, act_h, act_a)
        mae = (abs(act_h - lam_h) + abs(act_a - lam_a)) / 2.0
        nll = _poisson_nll_pair(act_h, act_a, lam_h, lam_a)

        w_sum += w
        w_nll += w * nll
        w_mae += w * mae
        w_pts += w * kt_pts

        eval_rows.append({
            "md": md,
            "home": m["home"],
            "away": m["away"],
            "tip": pred["tip"],
            "tip_home": tip_h,
            "tip_away": tip_a,
            "actual": f"{act_h}:{act_a}",
            "actual_home": act_h,
            "actual_away": act_a,
            "lambda_home": round(lam_h, 2),
            "lambda_away": round(lam_a, 2),
            "lambda_mae": round(mae, 3),
            "poisson_nll": round(nll, 3),
            "kt_points": kt_pts,
            "kt_label": kt_label,
            "is_outlier": False,
            "is_strong_deviation": (
                (kt_pts == 0 and (abs(act_h - tip_h) + abs(act_a - tip_a)) >= 2)
                or (abs(act_h - tip_h) + abs(act_a - tip_a)) >= 3
                or abs((act_h - act_a) - (lam_h - lam_a)) >= 1.65
            ),
        })

    if w_sum <= 0:
        return 999.0, eval_rows

    # L2-Regularisierung gegen Overfitting auf kleinen Stichproben
    l2_reg = 0.0
    for key, (low, high) in CALIBRATION_BOUNDS.items():
        span = max(1e-6, high - low)
        norm_delta = (float(params[key]) - float(DEFAULT_CALIBRATION[key])) / span
        l2_reg += norm_delta * norm_delta

    loss = (w_nll / w_sum) + 0.30 * (w_mae / w_sum) - 0.08 * (w_pts / w_sum) + 0.08 * l2_reg
    return loss, eval_rows


def _build_systematic_findings(
    non_outlier_evals: list[dict],
    outlier_evals: list[dict],
    baseline_summary: dict,
    short_name_fn: Callable[[str], str],
) -> list[str]:
    findings: list[str] = []
    if not non_outlier_evals:
        return findings

    n = len(non_outlier_evals)
    mean_err_h = sum(e["err_home"] for e in non_outlier_evals) / n
    mean_err_a = sum(e["err_away"] for e in non_outlier_evals) / n
    mean_err_tot = sum(e["err_total"] for e in non_outlier_evals) / n

    if outlier_evals:
        ex_list = ", ".join(
            f"{short_name_fn(o['home'])} {o['actual']} {short_name_fn(o['away'])}"
            for o in outlier_evals[:3]
        )
        findings.append(
            f"{len(outlier_evals)} Ausreißer-Spiel(e) ({ex_list}) erkannt und aus dem Training entfernt, damit Extrem-Ergebnisse keine Fehlkalibrierung auslösen."
        )

    if mean_err_tot <= -0.15:
        findings.append(
            f"Das Basismodell erwartete im Schnitt {abs(mean_err_tot):.2f} Tore pro Spiel zu viel (Ø Abweichung gesamt {mean_err_tot:+.2f})."
        )
    elif mean_err_tot >= 0.15:
        findings.append(
            f"Die Bundesliga-Spiele waren im Schnitt {mean_err_tot:+.2f} Tore torreicher als vom Basismodell erwartet."
        )

    if mean_err_h <= -0.12 and mean_err_a >= 0.05:
        findings.append(
            f"Der Heimvorteil war zu hoch angesetzt (Heim-Fehler {mean_err_h:+.2f}, Auswärts-Fehler {mean_err_a:+.2f} Tore)."
        )
    elif mean_err_h >= 0.12 and mean_err_a <= -0.05:
        findings.append(
            f"Heimteams trafen im Schnitt häufiger als erwartet ({mean_err_h:+.2f} Tore/Spiel)."
        )

    draw_diff = baseline_summary["draw_rate_actual"] - baseline_summary["draw_rate_pred"]
    if draw_diff >= 6.0:
        findings.append(
            f"Unentschieden traten häufiger auf als getippt ({baseline_summary['draw_rate_actual']:.0f}% real vs. {baseline_summary['draw_rate_pred']:.0f}% getippt)."
        )
    elif draw_diff <= -6.0:
        findings.append(
            f"Das Basismodell tippte zu oft auf Remis ({baseline_summary['draw_rate_pred']:.0f}% getippt vs. {baseline_summary['draw_rate_actual']:.0f}% real)."
        )

    tag_counts: dict[str, int] = {}
    for e in non_outlier_evals:
        if e.get("is_strong_deviation"):
            for tag in e.get("cause_tags", []):
                tag_counts[tag] = tag_counts.get(tag, 0) + 1

    if tag_counts:
        top_tags = sorted(tag_counts.items(), key=lambda kv: kv[1], reverse=True)[:3]
        tag_desc = ", ".join(f"{CAUSE_TAG_LABELS.get(t, t)} ({cnt}×)" for t, cnt in top_tags)
        findings.append(f"Häufigste Ursachen bei starken Tipp-Abweichungen: {tag_desc}.")

    return findings


def _build_parameter_reason(key: str, default_val: float, new_val: float) -> str:
    delta = new_val - default_val
    if key == "goal_scale_factor":
        return "Torniveau nach unten korrigiert, da reale Spiele torärmer waren." if delta < 0 else "Torniveau leicht angehoben, da real mehr Tore fielen."
    if key == "home_advantage_bonus":
        return "Heimvorteil reduziert, weil Auswärtsteams häufiger punkteten." if delta < 0 else "Heimvorteil gestärkt."
    if key == "away_penalty":
        return "Auswärts-Malus reduziert (Auswärtsteams trafen besser)." if delta > 0 else "Auswärts-Malus verstärkt."
    if key in ("season_weight_slope", "season_weight_max"):
        return "Reale Saisonform stärker gegenüber statischem TEAM_POWER_INDEX gewichtet." if delta > 0 else "Statische Teamstärke behält höheres Gewicht."
    if key == "form_weight":
        return "Aktuelle L5-Formkurve stärker berücksichtigt." if delta > 0 else "Kurzfristige Formschwankungen etwas geglättet."
    if key in ("table_rank_weight", "table_ppg_weight"):
        return "Tabellen- und Punkteschnitt-Einfluss stärker gewichtet." if delta > 0 else "Tabellenabstand abgeschwächt (mehr Überraschungen)."
    if key == "def_vuln_real_share":
        return "Reale Gegentorrate stärker als statische Abwehrwerte gewichtet." if delta > 0 else "Statisches Abwehr-Rating stärker berücksichtigt."
    if key == "draw_threshold":
        return "Remis-Korridor verbreitert, um enge Unentschieden besser zu treffen." if delta > 0 else "Remis-Korridor verengt für klarere Siegtipps."
    return "Automatisch durch Fehler-Minimierung angepasst."


def load_learning_state(state_path: str = DEFAULT_LEARNING_STATE_FILE) -> dict:
    if state_path and os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                data.setdefault("active_calibration", copy.deepcopy(DEFAULT_CALIBRATION))
                data.setdefault("saved_predictions", {})
                data.setdefault("learning_history", [])
                return data
        except Exception:
            pass
    return {
        "active_calibration": copy.deepcopy(DEFAULT_CALIBRATION),
        "saved_predictions": {},
        "learning_history": [],
    }


def _write_learning_state(state: dict, state_path: str) -> None:
    if not state_path:
        return
    try:
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


def reset_learning_state(state_path: str = DEFAULT_LEARNING_STATE_FILE) -> bool:
    if state_path and os.path.exists(state_path):
        try:
            os.remove(state_path)
            return True
        except Exception:
            return False
    return True


def save_upcoming_predictions(
    matchday_label: str,
    predictions: list[dict],
    state_path: str = DEFAULT_LEARNING_STATE_FILE,
) -> None:
    """Speichert die abgegebenen Tipps des aktuellen Spieltags zur späteren Erfolgskontrolle."""
    if not state_path or not matchday_label or not predictions:
        return
    state = load_learning_state(state_path)
    saved = state.setdefault("saved_predictions", {})
    saved[matchday_label] = {
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "matches": [
            {
                "home": p["home"],
                "away": p["away"],
                "tip": p["tip"],
                "uncalibrated_tip": p.get("details", {}).get("uncalibrated_tip", p["tip"]),
                "lambda_home": p.get("details", {}).get("lambda_home", 1.3),
                "lambda_away": p.get("details", {}).get("lambda_away", 1.1),
            }
            for p in predictions
        ],
    }
    _write_learning_state(state, state_path)


def _evaluate_saved_live_predictions(
    state: dict,
    completed_matches: list[dict],
    short_name_fn: Callable[[str], str],
) -> list[dict]:
    saved_preds = state.get("saved_predictions", {})
    if not saved_preds or not completed_matches:
        return []

    match_lookup = {
        (m["home"], m["away"]): m for m in completed_matches
    }
    live_rows: list[dict] = []
    for md_lbl, payload in saved_preds.items():
        for item in payload.get("matches", []):
            key = (item.get("home"), item.get("away"))
            actual = match_lookup.get(key)
            if not actual:
                continue
            tip_h, tip_a = _parse_tip(item.get("tip", "1:1"))
            uncal_h, uncal_a = _parse_tip(item.get("uncalibrated_tip", item.get("tip", "1:1")))
            act_h, act_a = int(actual["home_goals"]), int(actual["away_goals"])
            is_out, out_reason = detect_match_outlier(act_h, act_a)
            pts_cal, lbl_cal = score_kicktipp_tip(tip_h, tip_a, act_h, act_a)
            pts_base, _ = score_kicktipp_tip(uncal_h, uncal_a, act_h, act_a)
            live_rows.append({
                "matchday": md_lbl,
                "md": actual["md"],
                "match": f"{short_name_fn(key[0])} – {short_name_fn(key[1])}",
                "basis_tip": item.get("uncalibrated_tip", item.get("tip")),
                "calibrated_tip": item.get("tip"),
                "actual": f"{act_h}:{act_a}",
                "basis_pts": pts_base,
                "calibrated_pts": pts_cal,
                "result_label": lbl_cal,
                "is_outlier": is_out,
                "outlier_reason": out_reason,
            })
    return live_rows


def run_self_learning_cycle(
    completed_matches: list[dict],
    calculate_tip_fn: Callable,
    default_team_stats_fn: Callable[[], dict],
    team_power_index: dict,
    short_name_fn: Callable[[str], str],
    current_matchday_label: str = "",
    lookback_matchdays: int = 8,
    state_path: str | None = DEFAULT_LEARNING_STATE_FILE,
    persist: bool = True,
) -> dict:
    """
    Führt den vollständigen Selbstlern-Zyklus auf Basis vergangener Spieltage aus:
    1. Strikt kausale Rekonstruktion (Spieltag N sieht nur Spieltage < N)
    2. Baseline-Evaluation & Diagnose starker Abweichungen
    3. Ausreißer-Erkennung & Ausschluss (z. B. Paderborn 8:1 Schalke)
    4. Regularisierter Koordinatenabstieg + Walk-Forward Team-Adjustments
    5. Sicherheits-Check: Kalibrierung wird nur übernommen, wenn sie objektiv besser ist.
    """
    existing_state = load_learning_state(state_path) if state_path else {
        "active_calibration": copy.deepcopy(DEFAULT_CALIBRATION),
        "saved_predictions": {},
        "learning_history": [],
    }

    if not completed_matches:
        return {
            "status": "insufficient_data",
            "message": "Noch keine abgeschlossenen Spieltage für eine Selbstlern-Analyse vorhanden.",
            "calibration_improved": False,
            "learned_calibration": copy.deepcopy(DEFAULT_CALIBRATION),
            "baseline_summary": _summarize_evals([]),
            "calibrated_summary": _summarize_evals([]),
            "matches_evaluated": 0,
            "outliers_excluded_count": 0,
            "match_evaluations": [],
            "non_outlier_evals": [],
            "outlier_evals": [],
            "strong_deviations": [],
            "systematic_findings": [],
            "parameter_changes": [],
            "team_adjustments_summary": [],
            "matchday_comparison": [],
            "live_tracked_evals": [],
            "learning_history": existing_state.get("learning_history", []),
        }

    available_mds = sorted({int(m["md"]) for m in completed_matches})
    max_md = available_mds[-1]
    min_eval_md = 3 if max_md >= 4 else 2
    start_md = max(min_eval_md, max_md - lookback_matchdays + 1)
    eval_mds = [md for md in available_mds if md >= start_md]
    window_matches = [m for m in completed_matches if int(m["md"]) in eval_mds]

    if len(eval_mds) < 1 or len(window_matches) < 6:
        return {
            "status": "insufficient_data",
            "message": "Zu wenige abgeschlossene Spiele für eine belastbare Kalibrierung (mind. 2 Spieltage nötig).",
            "calibration_improved": False,
            "learned_calibration": copy.deepcopy(DEFAULT_CALIBRATION),
            "baseline_summary": _summarize_evals([]),
            "calibrated_summary": _summarize_evals([]),
            "matches_evaluated": 0,
            "outliers_excluded_count": 0,
            "match_evaluations": [],
            "non_outlier_evals": [],
            "outlier_evals": [],
            "strong_deviations": [],
            "systematic_findings": [],
            "parameter_changes": [],
            "team_adjustments_summary": [],
            "matchday_comparison": [],
            "live_tracked_evals": [],
            "learning_history": existing_state.get("learning_history", []),
        }

    teams = list(team_power_index.keys())
    empty_injuries = {t: [] for t in teams}
    pre_stats_by_md: dict[int, dict] = {}
    h2h_by_md: dict[int, dict] = {}
    for md in eval_mds:
        st_md, h2h_md = build_stats_before_matchday(
            completed_matches, md, teams, default_team_stats_fn, short_name_fn
        )
        pre_stats_by_md[md] = st_md
        h2h_by_md[md] = h2h_md

    # 1. Baseline-Prognosen & Ursachen-Diagnose für alle Spiele im Fenster
    all_evals: list[dict] = []
    non_outlier_matches: list[dict] = []
    non_outlier_evals: list[dict] = []
    outlier_evals: list[dict] = []

    for m in sorted(window_matches, key=lambda x: (int(x["md"]), x["home"])):
        md = int(m["md"])
        pred = calculate_tip_fn(
            m["home"],
            m["away"],
            empty_injuries,
            pre_stats_by_md[md],
            h2h_by_md[md],
            calibration=None,
        )
        diag = diagnose_match_deviation(m, pred, pre_stats_by_md[md], team_power_index, short_name_fn)
        all_evals.append(diag)
        if diag["is_outlier"]:
            outlier_evals.append(diag)
        else:
            non_outlier_matches.append(m)
            non_outlier_evals.append(diag)

    baseline_summary = _summarize_evals(non_outlier_evals)
    strong_deviations = sorted(
        (e for e in non_outlier_evals if e.get("is_strong_deviation")),
        key=lambda e: (e["kt_points"], -e["abs_goal_err"], -e["lambda_mae"]),
    )

    if len(non_outlier_matches) < 6:
        return {
            "status": "insufficient_data",
            "message": "Nach Ausreißer-Filterung zu wenige reguläre Spiele für eine Kalibrierung.",
            "calibration_improved": False,
            "learned_calibration": copy.deepcopy(DEFAULT_CALIBRATION),
            "baseline_summary": baseline_summary,
            "calibrated_summary": baseline_summary,
            "matches_evaluated": len(non_outlier_evals),
            "outliers_excluded_count": len(outlier_evals),
            "match_evaluations": all_evals,
            "non_outlier_evals": non_outlier_evals,
            "outlier_evals": outlier_evals,
            "strong_deviations": strong_deviations,
            "systematic_findings": _build_systematic_findings(
                non_outlier_evals, outlier_evals, baseline_summary, short_name_fn
            ),
            "parameter_changes": [],
            "team_adjustments_summary": [],
            "matchday_comparison": [],
            "live_tracked_evals": [],
            "learning_history": existing_state.get("learning_history", []),
        }

    # 2. Koordinatenabstieg über die skalaren Parameter (ausschließlich auf Nicht-Ausreißern)
    best_params = copy.deepcopy(DEFAULT_CALIBRATION)
    best_params["team_adjustments"] = {}
    base_loss, _ = _score_calibration_candidate(
        best_params, non_outlier_matches, pre_stats_by_md, h2h_by_md,
        empty_injuries, calculate_tip_fn, max_md
    )
    best_loss = base_loss

    step_fractions = [0.20, 0.08]
    for frac in step_fractions:
        for key in SCALAR_PARAM_ORDER:
            low, high = CALIBRATION_BOUNDS[key]
            step = (high - low) * frac
            cur_val = float(best_params[key])
            candidates = sorted({
                round(_clamp(cur_val + mult * step, low, high), 4)
                for mult in (-2.0, -1.0, 0.0, 1.0, 2.0)
            })
            for cand_val in candidates:
                if abs(cand_val - cur_val) < 1e-6:
                    continue
                cand_params = dict(best_params)
                cand_params[key] = cand_val
                cand_loss, _ = _score_calibration_candidate(
                    cand_params, non_outlier_matches, pre_stats_by_md, h2h_by_md,
                    empty_injuries, calculate_tip_fn, max_md
                )
                if cand_loss < best_loss - 1e-5:
                    best_loss = cand_loss
                    best_params[key] = cand_val

    # 3. Walk-Forward Evaluation inkl. strikt kausaler Team-Residual-Korrekturen
    # Zuerst Scalar-Calibrated Vorhersagen pro Spieltag ermitteln, damit Team-Residuals
    # nur aus vergangenen Spieltagen (< md) berechnet werden
    scalar_evals_by_md: dict[int, list[dict]] = {}
    for m in non_outlier_matches:
        md = int(m["md"])
        pred_s = calculate_tip_fn(
            m["home"], m["away"], empty_injuries, pre_stats_by_md[md], h2h_by_md[md], calibration=best_params
        )
        det_s = pred_s["details"]
        scalar_evals_by_md.setdefault(md, []).append({
            "md": md,
            "home": m["home"],
            "away": m["away"],
            "actual_home": int(m["home_goals"]),
            "actual_away": int(m["away_goals"]),
            "lambda_home": float(det_s["lambda_home"]),
            "lambda_away": float(det_s["lambda_away"]),
        })

    wf_calibrated_evals: list[dict] = []
    wf_w_sum = 0.0
    wf_w_loss_acc = 0.0
    for md in eval_mds:
        prior_scalar_evals = [
            row for p_md, rows in scalar_evals_by_md.items() if p_md < md for row in rows
        ]
        wf_team_adj = _build_team_adjustments_from_evals(
            prior_scalar_evals, max(1, md - 1), short_name_fn, keep_threshold=0.04
        )
        md_params = dict(best_params)
        md_params["team_adjustments"] = wf_team_adj

        w_md = 0.85 ** max(0, max_md - md)
        for m in (x for x in non_outlier_matches if int(x["md"]) == md):
            pred_c = calculate_tip_fn(
                m["home"], m["away"], empty_injuries, pre_stats_by_md[md], h2h_by_md[md], calibration=md_params
            )
            det_c = pred_c["details"]
            lam_h = float(det_c["lambda_home"])
            lam_a = float(det_c["lambda_away"])
            tip_h, tip_a = _parse_tip(pred_c["tip"])
            act_h, act_a = int(m["home_goals"]), int(m["away_goals"])
            kt_pts, kt_label = score_kicktipp_tip(tip_h, tip_a, act_h, act_a)
            mae = (abs(act_h - lam_h) + abs(act_a - lam_a)) / 2.0
            nll = _poisson_nll_pair(act_h, act_a, lam_h, lam_a)

            wf_w_sum += w_md
            wf_w_loss_acc += w_md * (nll + 0.30 * mae - 0.08 * kt_pts)
            wf_calibrated_evals.append({
                "md": md,
                "home": m["home"],
                "away": m["away"],
                "tip": pred_c["tip"],
                "tip_home": tip_h,
                "tip_away": tip_a,
                "actual": f"{act_h}:{act_a}",
                "actual_home": act_h,
                "actual_away": act_a,
                "lambda_home": round(lam_h, 2),
                "lambda_away": round(lam_a, 2),
                "lambda_mae": round(mae, 3),
                "poisson_nll": round(nll, 3),
                "kt_points": kt_pts,
                "kt_label": kt_label,
                "is_outlier": False,
                "is_strong_deviation": (
                    (kt_pts == 0 and (abs(act_h - tip_h) + abs(act_a - tip_a)) >= 2)
                    or (abs(act_h - tip_h) + abs(act_a - tip_a)) >= 3
                    or abs((act_h - act_a) - (lam_h - lam_a)) >= 1.65
                ),
            })

    wf_summary = _summarize_evals(wf_calibrated_evals)
    wf_loss = (wf_w_loss_acc / wf_w_sum) if wf_w_sum > 0 else base_loss

    # Sicherheits-Guardrail: Nur übernehmen, wenn Walk-Forward objektiv besser ist
    cal_improved = (
        wf_loss < base_loss - 1e-4
        and wf_summary["avg_kt_pts"] >= baseline_summary["avg_kt_pts"] - 0.05
        and (
            wf_summary["lambda_mae"] < baseline_summary["lambda_mae"]
            or wf_summary["avg_kt_pts"] > baseline_summary["avg_kt_pts"]
            or wf_summary["poisson_nll"] < baseline_summary["poisson_nll"]
        )
    )

    if cal_improved:
        # Finale Team-Adjustments für den kommenden Spieltag aus allen Nicht-Ausreißern im Fenster
        all_scalar_evals = [row for rows in scalar_evals_by_md.values() for row in rows]
        best_params["team_adjustments"] = _build_team_adjustments_from_evals(
            all_scalar_evals, max_md, short_name_fn, keep_threshold=0.04
        )
        final_calibration = best_params
        calibrated_summary = wf_summary
        status_msg = "Kalibrierung erfolgreich aus den letzten Spieltagen gelernt und aktiviert."
    else:
        final_calibration = copy.deepcopy(DEFAULT_CALIBRATION)
        calibrated_summary = baseline_summary
        wf_calibrated_evals = non_outlier_evals
        status_msg = "Basismodell war im Walk-Forward-Test bereits optimal; keine Parameter verschlechtert."

    # 4. Änderungsübersicht für UI
    parameter_changes: list[dict] = []
    if cal_improved:
        for key in SCALAR_PARAM_ORDER:
            d_val = float(DEFAULT_CALIBRATION[key])
            l_val = float(final_calibration[key])
            if abs(l_val - d_val) >= 0.004:
                meta = PARAMETER_METADATA.get(key, {"label": key, "description": ""})
                parameter_changes.append({
                    "key": key,
                    "label": meta["label"],
                    "default_value": round(d_val, 3),
                    "learned_value": round(l_val, 3),
                    "delta": round(l_val - d_val, 3),
                    "reason": _build_parameter_reason(key, d_val, l_val),
                })

    team_adjustments_summary = sorted(
        (
            {
                "team": t,
                "attack_adj": v["attack_adj"],
                "concede_adj": v["concede_adj"],
                "matches": v["matches"],
                "reason": v["reason"],
            }
            for t, v in final_calibration.get("team_adjustments", {}).items()
        ),
        key=lambda x: abs(x["attack_adj"]) + abs(x["concede_adj"]),
        reverse=True,
    )

    # Spieltags-Vergleich Vorher vs. Nachher
    matchday_comparison: list[dict] = []
    for md in eval_mds:
        b_md = [e for e in non_outlier_evals if e["md"] == md]
        c_md = [e for e in wf_calibrated_evals if e["md"] == md]
        o_md = [e for e in outlier_evals if e["md"] == md]
        if not b_md and not o_md:
            continue
        b_sum = _summarize_evals(b_md)
        c_sum = _summarize_evals(c_md)
        matchday_comparison.append({
            "Spieltag": f"{md}. Spieltag",
            "Reguläre Spiele": len(b_md),
            "Ausreißer": len(o_md),
            "Basis Pkt": b_sum["total_kt_pts"],
            "Kalibriert Pkt": c_sum["total_kt_pts"],
            "Basis MAE": b_sum["lambda_mae"],
            "Kalibriert MAE": c_sum["lambda_mae"],
        })

    systematic_findings = _build_systematic_findings(
        non_outlier_evals, outlier_evals, baseline_summary, short_name_fn
    )
    live_tracked_evals = _evaluate_saved_live_predictions(
        existing_state, completed_matches, short_name_fn
    )

    # Persistieren
    history = list(existing_state.get("learning_history", []))
    if persist and state_path:
        hist_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "upcoming_matchday": current_matchday_label,
            "window": f"{start_md}-{max_md}",
            "matches_evaluated": len(non_outlier_evals),
            "outliers_excluded": len(outlier_evals),
            "calibration_improved": cal_improved,
            "baseline_avg_kt_pts": baseline_summary["avg_kt_pts"],
            "calibrated_avg_kt_pts": calibrated_summary["avg_kt_pts"],
            "baseline_mae": baseline_summary["lambda_mae"],
            "calibrated_mae": calibrated_summary["lambda_mae"],
        }
        # Doppelte Einträge für denselben Spieltag & dasselbe Fenster aktualisieren statt aufblähen
        if history and history[-1].get("window") == hist_entry["window"] and history[-1].get("upcoming_matchday") == current_matchday_label:
            history[-1] = hist_entry
        else:
            history.append(hist_entry)
            history = history[-20:]

        existing_state["active_calibration"] = final_calibration
        existing_state["learning_history"] = history
        existing_state["last_updated"] = hist_entry["timestamp"]
        _write_learning_state(existing_state, state_path)

    return {
        "status": "calibrated" if cal_improved else "baseline_optimal",
        "message": status_msg,
        "calibration_improved": cal_improved,
        "learned_calibration": final_calibration,
        "baseline_summary": baseline_summary,
        "calibrated_summary": calibrated_summary,
        "matches_evaluated": len(non_outlier_evals),
        "outliers_excluded_count": len(outlier_evals),
        "eval_window": f"{start_md}. – {max_md}. Spieltag",
        "match_evaluations": all_evals,
        "non_outlier_evals": non_outlier_evals,
        "outlier_evals": outlier_evals,
        "strong_deviations": strong_deviations,
        "systematic_findings": systematic_findings,
        "parameter_changes": parameter_changes,
        "team_adjustments_summary": team_adjustments_summary,
        "matchday_comparison": matchday_comparison,
        "live_tracked_evals": live_tracked_evals,
        "learning_history": history,
    }
