"""
matchup_engine.py – Gegner-, DvP- (Defense vs. Position) & Ranking-Engine für Kickbase

Verantwortlich für:
- Live-Abruf der aktuellen Spieltags-Paarungen von LigaInsider
- Berechnung der zugelassenen Punkte pro Position (DvP) über alle absolvierten Spieltage
  mit Empirical-Bayes-Shrinkage gegen den Liga-Durchschnitt
- Berechnung von Matchup-Faktor und Matchup-xP unter Berücksichtigung von Gegner-DvP,
  Teamstärke-Differenz und Heim-/Auswärtsfaktor
- Ganzheitliches Spieler-Ranking-System (0–100 Score):
  40% Matchup-xP, 25% Median-Punkte (bereinigt), 20% Gegner-DvP & Kontext, 15% Preis-Leistung (Pkt/Mio. €)
- Konflikt-Erkennung innerhalb einer Aufstellung (z. B. TW Gladbach vs. ST Bremen)
"""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import re
import pandas as pd
from bs4 import BeautifulSoup

from kicktipp_engine import (
    TEAM_POWER_INDEX,
    _create_li_scraper,
    _parse_german_float,
    _parse_li_matchday_rows,
    _parse_li_standings_table,
    _short_team_name,
    fetch_official_matchday_fixtures,
    match_team_name,
)

# Mapping von LigaInsider-Positionsbezeichnungen auf Kickbase-Positions-IDs
LI_POS_TO_KB_POS: dict[str, int] = {
    "torhüter": 1,
    "torwart": 1,
    "tw": 1,
    "innenverteidiger": 2,
    "außenverteidiger": 2,
    "abwehr": 2,
    "abw": 2,
    "zentrales mittelfeld": 3,
    "offensives mittelfeld": 3,
    "defensives mittelfeld": 3,
    "rechtes mittelfeld": 3,
    "linkes mittelfeld": 3,
    "mittelfeld": 3,
    "mit": 3,
    "stürmer": 4,
    "mittelstürmer": 4,
    "sturm": 4,
    "st": 4,
}

# Prior-Gewichte für Empirical-Bayes-Shrinkage (vermeidet Ausreißer bei kleiner Stichprobe)
PRIOR_SHRINKAGE_K: dict[int, float] = {
    1: 4.0,
    2: 12.0,
    3: 12.0,
    4: 6.0,
}

DEFAULT_LEAGUE_AVG_BY_POS: dict[int, float] = {
    1: 52.0,
    2: 42.0,
    3: 41.0,
    4: 40.0,
}

MODE_SENSITIVITY: dict[str, float] = {
    "classic": 0.0,
    "balanced": 1.0,
    "value_ranking": 1.0,
    "matchup_heavy": 1.35,
}

KB_POS_LABELS: dict[int, str] = {
    1: "TW",
    2: "ABW",
    3: "MIT",
    4: "ST",
}


def _compute_team_strengths(standings_by_team: dict) -> dict[str, float]:
    """
    Kombiniert langfristige Kaderstärke (TEAM_POWER_INDEX) mit aktueller Saison-Tabellenleistung.
    """
    strengths: dict[str, float] = {}
    for team, cfg in TEAM_POWER_INDEX.items():
        base_overall = float(cfg.get("overall", 75.0))
        st_row = standings_by_team.get(team)
        if st_row and int(st_row.get("matches", 0)) > 0:
            matches = int(st_row["matches"])
            ppg = float(st_row.get("points", 0)) / matches
            gd_pg = (float(st_row.get("goals_scored", 0)) - float(st_row.get("goals_conceded", 0))) / matches
            season_strength = 75.0 + (ppg - 1.38) * 10.0 + gd_pg * 4.5
            w = min(0.65, matches * 0.065)
            strength = (1.0 - w) * base_overall + w * season_strength
        else:
            strength = base_overall
        strengths[team] = round(max(62.0, min(98.0, strength)), 2)
    return strengths


def _dvp_label_for_rank(rank: int) -> str:
    if rank <= 5:
        return "🔴 Schwer"
    if rank <= 13:
        return "🟡 Neutral"
    return "🟢 Top-Matchup"


def _assign_ranks_and_labels(dvp_matrix: dict[str, dict[int, dict]]) -> None:
    """Vergibt je Position die Ränge #1 (schwerster Gegner) bis #18 (dankbarster Gegner)."""
    for pos in (1, 2, 3, 4):
        teams_sorted = sorted(
            dvp_matrix.keys(),
            key=lambda t: dvp_matrix[t][pos]["shrunk_avg"],
        )
        for idx, team in enumerate(teams_sorted, start=1):
            dvp_matrix[team][pos]["rank"] = idx
            dvp_matrix[team][pos]["label"] = _dvp_label_for_rank(idx)


def _fallback_dvp_matrix(team_strengths: dict[str, float]) -> dict[str, dict[int, dict]]:
    """
    Fallback-Matrix aus TEAM_POWER_INDEX, falls noch keine Spieltage absolviert wurden
    oder LigaInsider /noten/spieltag/ temporär nicht erreichbar ist.
    """
    dvp_matrix: dict[str, dict[int, dict]] = {}
    for team, cfg in TEAM_POWER_INDEX.items():
        def_rating = float(cfg.get("defense", 76.0))
        off_rating = float(cfg.get("offense", 76.0))
        team_str = float(team_strengths.get(team, cfg.get("overall", 76.0)))
        dvp_matrix[team] = {}
        for pos in (1, 2, 3, 4):
            league_avg = DEFAULT_LEAGUE_AVG_BY_POS[pos]
            if pos == 1:
                # Keeper sammeln gegen offensivstarke oder chancenreiche Teams tendenziell mehr Paraden,
                # aber kassieren öfter Gegentore – moderate Streuung über Offensiv- & Teamstärke
                ratio = 1.0 + (78.0 - off_rating) * 0.004 + (76.0 - team_str) * 0.003
            elif pos == 2:
                ratio = 1.0 + (76.0 - def_rating) * 0.009
            elif pos == 3:
                ratio = 1.0 + (76.0 - def_rating) * 0.010
            else:
                ratio = 1.0 + (76.0 - def_rating) * 0.012
            ratio = round(max(0.74, min(1.26, ratio)), 3)
            shrunk_avg = round(league_avg * ratio, 1)
            dvp_matrix[team][pos] = {
                "raw_avg": shrunk_avg,
                "shrunk_avg": shrunk_avg,
                "dvp_ratio": ratio,
                "sample_size": 0,
                "rank": 9,
                "label": "🟡 Neutral",
            }
    _assign_ranks_and_labels(dvp_matrix)
    return dvp_matrix


def _build_dvp_table_rows(
    dvp_matrix: dict[str, dict[int, dict]],
    team_strengths: dict[str, float],
) -> list[dict]:
    rows: list[dict] = []
    for team in sorted(dvp_matrix.keys()):
        row = {
            "Verein": team,
            "Teamstärke": round(team_strengths.get(team, 75.0), 1),
        }
        for pos, label in KB_POS_LABELS.items():
            entry = dvp_matrix[team][pos]
            row[f"{label} Pkt zugelassen"] = entry["shrunk_avg"]
            row[f"{label} Faktor"] = f"{entry['dvp_ratio']:.2f}x"
            row[f"{label} Rang"] = f"#{entry['rank']} ({entry['label'].split()[0]})"
            row[f"_{label}_rank_num"] = entry["rank"]
        rows.append(row)
    return rows


def fetch_matchup_and_dvp_data(scraper=None) -> dict:
    """
    Lädt live von LigaInsider:
    - Aktuelle Spieltags-Paarungen (/bundesliga/spieltage/)
    - Aktuelle Tabelle (/bundesliga/tabelle/)
    - Alle bisherigen Spieltage + Spieltags-Noten (/bundesliga/noten/spieltag/)
    und berechnet die positionsbezogene DvP-Matrix (Punkte zugelassen pro Position).
    """
    own_scraper = scraper or _create_li_scraper()

    fixtures: list[tuple[str, str]] = []
    matchday_label = "Aktueller Spieltag"
    past_md_urls: list[tuple[int, str]] = []
    try:
        fixtures, matchday_label, past_md_urls = fetch_official_matchday_fixtures(own_scraper)
    except Exception:
        pass

    fixtures_by_team: dict[str, dict] = {}
    for h_team, a_team in fixtures:
        h_clean = match_team_name(h_team)
        a_clean = match_team_name(a_team)
        if not h_clean or not a_clean:
            continue
        h_short = _short_team_name(h_clean)
        a_short = _short_team_name(a_clean)
        fixtures_by_team[h_clean] = {
            "opponent": a_clean,
            "opponent_short": a_short,
            "is_home": True,
            "match_label": f"vs. {a_short} (H)",
        }
        fixtures_by_team[a_clean] = {
            "opponent": h_clean,
            "opponent_short": h_short,
            "is_home": False,
            "match_label": f"@ {h_short} (A)",
        }

    # Spieltags-URLs für LigaInsider-Noten auslesen
    noten_urls: dict[int, str] = {}
    try:
        r_noten = own_scraper.get("https://www.ligainsider.de/bundesliga/noten/spieltag/", timeout=12)
        if r_noten.status_code == 200 and r_noten.text:
            soup_n = BeautifulSoup(r_noten.text, "html.parser")
            for sel in soup_n.find_all("select"):
                opts = sel.find_all("option")
                if any("Spieltag" in o.get_text() for o in opts):
                    for o in opts:
                        txt = o.get_text(strip=True)
                        val = o.get("value", "").strip()
                        m = re.match(r"^(\d+)\.", txt)
                        if m and val:
                            noten_urls[int(m.group(1))] = (
                                f"https://www.ligainsider.de{val}" if val.startswith("/") else val
                            )
    except Exception:
        pass

    # Parallel laden: Tabelle + vergangene Spieltage + Spieltags-Noten
    tasks: list[tuple[str, str]] = [
        ("standings", "https://www.ligainsider.de/bundesliga/tabelle/"),
    ]
    for md_num, md_url in past_md_urls:
        tasks.append((f"fix_{md_num}", md_url))
        if md_num in noten_urls:
            tasks.append((f"noten_{md_num}", noten_urls[md_num]))

    def _fetch_one(item: tuple[str, str]) -> tuple[str, str]:
        key, url = item
        try:
            resp = own_scraper.get(url, timeout=12)
            if resp.status_code == 200:
                return key, resp.text
        except Exception:
            pass
        return key, ""

    pages: dict[str, str] = {}
    if tasks:
        try:
            with ThreadPoolExecutor(max_workers=8) as executor:
                for key, html in executor.map(_fetch_one, tasks):
                    if html:
                        pages[key] = html
        except Exception:
            pass

    standings_by_team: dict[str, dict] = {}
    if pages.get("standings"):
        for row in _parse_li_standings_table(pages["standings"]):
            t_name = row.get("team", "")
            if t_name:
                standings_by_team[t_name] = row

    team_strengths = _compute_team_strengths(standings_by_team)

    # DvP aus allen absolvierten Spieltagen berechnen
    allowed_pts: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    matchdays_analyzed = 0
    for md_num, _ in sorted(past_md_urls, key=lambda x: x[0]):
        fix_html = pages.get(f"fix_{md_num}", "")
        noten_html = pages.get(f"noten_{md_num}", "")
        if not fix_html or not noten_html:
            continue

        opp_map: dict[str, str] = {}
        for h_team, _, a_team in _parse_li_matchday_rows(fix_html):
            if h_team and a_team:
                opp_map[h_team] = a_team
                opp_map[a_team] = h_team

        if not opp_map:
            continue

        soup = BeautifulSoup(noten_html, "html.parser")
        rows_found = 0
        for tr in soup.select("table#DataTable tbody tr"):
            tds = tr.find_all("td")
            if len(tds) < 9:
                continue
            team = match_team_name(tds[3].get_text(strip=True))
            pos_raw = tds[4].get_text(strip=True).lower()
            pos = LI_POS_TO_KB_POS.get(pos_raw)
            pts = _parse_german_float(tds[7].get_text(strip=True))
            mins = _parse_german_float(tds[8].get_text(strip=True))
            opp = opp_map.get(team)
            if opp in TEAM_POWER_INDEX and pos in (1, 2, 3, 4) and mins >= 30:
                allowed_pts[opp][pos].append(pts)
                rows_found += 1
        if rows_found > 0:
            matchdays_analyzed += 1

    # Wenn echte Spieltagsdaten vorhanden sind: Empirical-Bayes-Shrinkage gegen Liga-Durchschnitt
    total_samples = sum(
        len(allowed_pts[t][pos]) for t in allowed_pts for pos in (1, 2, 3, 4)
    )
    if total_samples >= 40 and matchdays_analyzed > 0:
        league_avg_by_pos: dict[int, float] = {}
        for pos in (1, 2, 3, 4):
            vals = [p for t in allowed_pts for p in allowed_pts[t][pos]]
            league_avg_by_pos[pos] = round(
                (sum(vals) / len(vals)) if vals else DEFAULT_LEAGUE_AVG_BY_POS[pos],
                1,
            )

        dvp_matrix: dict[str, dict[int, dict]] = {}
        for team in TEAM_POWER_INDEX.keys():
            dvp_matrix[team] = {}
            for pos in (1, 2, 3, 4):
                lg_avg = league_avg_by_pos[pos]
                vals = allowed_pts[team][pos]
                n = len(vals)
                raw_avg = (sum(vals) / n) if n > 0 else lg_avg
                k = PRIOR_SHRINKAGE_K[pos]
                shrunk_avg = (n * raw_avg + k * lg_avg) / (n + k)
                dvp_ratio = shrunk_avg / lg_avg if lg_avg > 0 else 1.0
                dvp_ratio = max(0.68, min(1.32, dvp_ratio))
                dvp_matrix[team][pos] = {
                    "raw_avg": round(raw_avg, 1),
                    "shrunk_avg": round(shrunk_avg, 1),
                    "dvp_ratio": round(dvp_ratio, 3),
                    "sample_size": n,
                    "rank": 9,
                    "label": "🟡 Neutral",
                }
        _assign_ranks_and_labels(dvp_matrix)
        source = f"LigaInsider Live ({matchdays_analyzed} Spieltage)"
    else:
        league_avg_by_pos = dict(DEFAULT_LEAGUE_AVG_BY_POS)
        dvp_matrix = _fallback_dvp_matrix(team_strengths)
        source = "Team-Power-Fallback"

    dvp_table_rows = _build_dvp_table_rows(dvp_matrix, team_strengths)

    return {
        "matchday_label": matchday_label,
        "matchdays_analyzed": matchdays_analyzed,
        "fixtures": fixtures,
        "fixtures_by_team": fixtures_by_team,
        "dvp_matrix": dvp_matrix,
        "league_avg_by_pos": league_avg_by_pos,
        "team_strengths": team_strengths,
        "standings_by_team": standings_by_team,
        "dvp_table_rows": dvp_table_rows,
        "source": source,
    }


def _robust_norm(series: pd.Series, ref_series: pd.Series) -> pd.Series:
    """Normiert eine Kennzahl robust anhand von 5.- und 95.-Perzentil auf [10, 100]."""
    clean_ref = ref_series.dropna()
    if clean_ref.empty:
        return pd.Series(50.0, index=series.index)
    low = float(clean_ref.quantile(0.05))
    high = float(clean_ref.quantile(0.95))
    if high <= low + 1e-6:
        return pd.Series(55.0, index=series.index)
    scaled = 10.0 + ((series.astype(float) - low) / (high - low)) * 90.0
    return scaled.clip(lower=0.0, upper=100.0)


def _grade_from_score(score: float) -> str:
    if score >= 82.0:
        return "S (Top)"
    if score >= 68.0:
        return "A (Stark)"
    if score >= 52.0:
        return "B (Solide)"
    if score >= 36.0:
        return "C (Riskant)"
    return "D (Meiden)"


def recalculate_ranking_scores(players_df: pd.DataFrame, mode: str = "balanced") -> pd.DataFrame:
    """
    Berechnet das ganzheitliche Spieler-Ranking (0–100 Score), Positions- & Gesamtränge,
    Preis-Leistung (`pts_per_mio`) und den Solver-Score (`opt_score`) neu – ohne Web-Requests.
    """
    if players_df is None or players_df.empty:
        return players_df

    df = players_df.copy()

    if "p_start" not in df.columns:
        df["p_start"] = 1.0
    if "average_points" not in df.columns:
        df["average_points"] = 0.0
    if "median_points" not in df.columns:
        df["median_points"] = df["average_points"].astype(float)
    if "market_value" not in df.columns:
        df["market_value"] = 500_000.0
    if "matchup_factor" not in df.columns:
        df["matchup_factor"] = 1.0
    if "base_xp" not in df.columns:
        df["base_xp"] = df["median_points"].astype(float) * df["p_start"].astype(float)
    if "matchup_xp" not in df.columns:
        df["matchup_xp"] = df["base_xp"].astype(float) * df["matchup_factor"].astype(float)

    df["xp"] = df["matchup_xp"].astype(float) if mode != "classic" else df["base_xp"].astype(float)

    mv_mio = df["market_value"].astype(float).clip(lower=500_000.0) / 1_000_000.0
    df["pts_per_mio"] = (df["matchup_xp"].astype(float) / mv_mio).round(2)

    df["ranking_score"] = 0.0
    df["opt_score"] = df["xp"].astype(float)

    for pos in (1, 2, 3, 4):
        pos_mask = df["position"] == pos
        if not pos_mask.any():
            continue

        sub = df.loc[pos_mask]
        if "status" in sub.columns:
            ref_mask = (sub["status"] == "fit") & (sub["median_points"].astype(float) > 0)
        else:
            ref_mask = sub["median_points"].astype(float) > 0
        ref_sub = sub[ref_mask] if ref_mask.sum() >= 3 else sub

        mxp_n = _robust_norm(sub["matchup_xp"], ref_sub["matchup_xp"])
        med_n = _robust_norm(sub["median_points"], ref_sub["median_points"])
        val_n = _robust_norm(sub["pts_per_mio"], ref_sub["pts_per_mio"])
        dvp_n = ((sub["matchup_factor"].astype(float) - 0.65) / 0.70 * 100.0).clip(0.0, 100.0)

        raw_score = 0.40 * mxp_n + 0.25 * med_n + 0.20 * dvp_n + 0.15 * val_n

        p_start = sub["p_start"].astype(float)
        start_mult = pd.Series(1.0, index=sub.index)
        mid_high = (p_start >= 0.30) & (p_start < 0.80)
        mid_low = (p_start > 0.0) & (p_start < 0.30)
        zero_mask = p_start <= 0.0
        start_mult.loc[mid_high] = 0.45 + 0.55 * ((p_start.loc[mid_high] - 0.30) / 0.50)
        start_mult.loc[mid_low] = 0.25 + 0.20 * (p_start.loc[mid_low] / 0.30)
        start_mult.loc[zero_mask] = 0.15

        scores = (raw_score * start_mult).round(1).clip(0.0, 100.0)
        df.loc[pos_mask, "ranking_score"] = scores

        # Solver-Zielgröße je nach gewähltem Optimierungs-Fokus
        if mode == "classic":
            df.loc[pos_mask, "opt_score"] = sub["base_xp"].astype(float)
        elif mode == "value_ranking":
            fit_mxp = ref_sub["matchup_xp"].astype(float)
            pos_med_xp = float(fit_mxp.median()) if not fit_mxp.empty and float(fit_mxp.median()) > 0 else 45.0
            df.loc[pos_mask, "opt_score"] = (
                0.75 * sub["matchup_xp"].astype(float)
                + 0.25 * (scores * (pos_med_xp / 65.0))
            )
        else:
            # balanced & matchup_heavy: Matchup-xP primär, Ranking-Score als leichter Tie-Breaker
            df.loc[pos_mask, "opt_score"] = sub["matchup_xp"].astype(float) + scores * 0.02

    df["ranking_grade"] = df["ranking_score"].apply(_grade_from_score)

    # Positions-Rang (1..N pro Position) & Gesamt-Rang (1..N)
    df["pos_rank"] = (
        df.groupby("position")["ranking_score"]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    df["overall_rank"] = (
        df["ranking_score"]
        .rank(method="first", ascending=False)
        .astype(int)
    )

    # Verständliche Ranking-Begründung pro Spieler generieren
    reasons = []
    for _, row in df.iterrows():
        parts = []
        p_st = float(row.get("p_start", 1.0))
        if p_st >= 0.80:
            parts.append("Startelf")
        elif p_st >= 0.35:
            parts.append(f"Startelf-Duell ({p_st:.0%})")
        elif p_st > 0:
            parts.append(f"Bank-Option ({p_st:.0%})")
        else:
            parts.append("Kein Starter")

        mf = float(row.get("matchup_factor", 1.0))
        dvp_r = int(row.get("dvp_rank", 9))
        if mf >= 1.08:
            parts.append(f"Top-Matchup (DvP #{dvp_r}/18, +{(mf - 1.0) * 100:.0f}%)")
        elif mf <= 0.90:
            parts.append(f"Schweres Matchup (DvP #{dvp_r}/18, {(mf - 1.0) * 100:.0f}%)")
        else:
            parts.append(f"Neutrales Matchup (DvP #{dvp_r}/18)")

        ppm = float(row.get("pts_per_mio", 0.0))
        if ppm >= 5.5:
            parts.append(f"Top Preis-Leistung ({ppm:.1f} Pkt/Mio)")
        elif ppm > 0:
            parts.append(f"{ppm:.1f} Pkt/Mio")

        reasons.append(" · ".join(parts))

    df["ranking_reason"] = reasons
    return df


def apply_matchup_ranking(
    players_df: pd.DataFrame,
    matchup_data: dict | None,
    mode: str = "balanced",
) -> pd.DataFrame:
    """
    Reichert das Spieler-DataFrame mit Gegner-Daten, DvP-Matchup-Faktor, Matchup-xP
    und dem 4-Säulen-Ranking-Score an.
    """
    if players_df is None or players_df.empty:
        return players_df

    df = players_df.copy()
    if "p_start" not in df.columns:
        df["p_start"] = 1.0
    if "average_points" not in df.columns:
        df["average_points"] = 0.0
    if "median_points" not in df.columns:
        df["median_points"] = df["average_points"].astype(float)

    df["base_xp"] = df["median_points"].astype(float) * df["p_start"].astype(float)
    df["team_canonical"] = df["team"].astype(str).apply(match_team_name)

    m_data = matchup_data or {}
    fixtures_by_team = m_data.get("fixtures_by_team", {})
    dvp_matrix = m_data.get("dvp_matrix", {})
    team_strengths = m_data.get("team_strengths", {})

    sensitivity = MODE_SENSITIVITY.get(mode, 1.0)

    opponents: list[str] = []
    opp_shorts: list[str] = []
    is_homes: list[bool] = []
    match_labels: list[str] = []
    dvp_ratios: list[float] = []
    dvp_ranks: list[int] = []
    dvp_pts_allowed: list[float] = []
    dvp_labels: list[str] = []
    matchup_factors: list[float] = []

    for _, row in df.iterrows():
        own_team = str(row.get("team_canonical", "")).strip()
        pos = int(row.get("position", 3))
        fix = fixtures_by_team.get(own_team)

        if fix and fix.get("opponent"):
            opp = fix["opponent"]
            opp_short = fix.get("opponent_short") or _short_team_name(opp)
            is_home = bool(fix.get("is_home", True))
            m_label = fix.get("match_label", f"vs. {opp_short}")
        else:
            opp = ""
            opp_short = ""
            is_home = True
            m_label = "—"

        dvp_info = dvp_matrix.get(opp, {}).get(pos, {}) if opp else {}
        dvp_ratio = float(dvp_info.get("dvp_ratio", 1.0))
        dvp_rank = int(dvp_info.get("rank", 9))
        dvp_pts = float(dvp_info.get("shrunk_avg", 0.0))
        dvp_lbl = str(dvp_info.get("label", "🟡 Neutral"))

        if opp and sensitivity > 0.0:
            dvp_effect = (dvp_ratio - 1.0) * 0.85 * sensitivity
            own_str = float(team_strengths.get(own_team, TEAM_POWER_INDEX.get(own_team, {}).get("overall", 76.0)))
            opp_str = float(team_strengths.get(opp, TEAM_POWER_INDEX.get(opp, {}).get("overall", 76.0)))
            strength_diff = own_str - opp_str
            venue_adj = 2.5 if is_home else -2.5

            if pos == 1:
                context_effect = max(-0.07, min(0.07, (strength_diff + venue_adj) * 0.0025)) * sensitivity
            else:
                context_effect = max(-0.12, min(0.12, (strength_diff + venue_adj) * 0.0045)) * sensitivity

            m_factor = max(0.65, min(1.38, (1.0 + dvp_effect) * (1.0 + context_effect)))
        else:
            m_factor = 1.0

        opponents.append(opp)
        opp_shorts.append(opp_short)
        is_homes.append(is_home)
        match_labels.append(m_label)
        dvp_ratios.append(round(dvp_ratio, 3))
        dvp_ranks.append(dvp_rank)
        dvp_pts_allowed.append(round(dvp_pts, 1))
        dvp_labels.append(dvp_lbl)
        matchup_factors.append(round(m_factor, 3))

    df["opponent"] = opponents
    df["opponent_short"] = opp_shorts
    df["is_home"] = is_homes
    df["match_label"] = match_labels
    df["dvp_ratio"] = dvp_ratios
    df["dvp_rank"] = dvp_ranks
    df["dvp_pts_allowed"] = dvp_pts_allowed
    df["dvp_label"] = dvp_labels
    df["matchup_factor"] = matchup_factors
    df["matchup_xp"] = (df["base_xp"].astype(float) * df["matchup_factor"].astype(float)).round(2)

    return recalculate_ranking_scores(df, mode=mode)


def detect_lineup_conflicts(lineup_df: pd.DataFrame) -> list[dict]:
    """
    Prüft eine Aufstellung auf direkt gegenläufige Paarungen aus demselben Spiel
    (z. B. Torwart Team A + Stürmer Team B).
    """
    if lineup_df is None or lineup_df.empty:
        return []
    if "opponent" not in lineup_df.columns:
        return []

    records = lineup_df.to_dict("records")
    conflicts: list[dict] = []
    seen_pairs: set[tuple[str, str]] = set()

    severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}

    for i, p1 in enumerate(records):
        t1 = str(p1.get("team_canonical") or match_team_name(str(p1.get("team", "")))).strip()
        opp1 = str(p1.get("opponent") or "").strip()
        if not t1 or not opp1:
            continue
        pos1 = int(p1.get("position", 3))
        name1 = str(p1.get("name", ""))

        for j in range(i + 1, len(records)):
            p2 = records[j]
            t2 = str(p2.get("team_canonical") or match_team_name(str(p2.get("team", "")))).strip()
            opp2 = str(p2.get("opponent") or "").strip()
            if not t2 or not opp2:
                continue

            # Spielen die beiden Teams direkt gegeneinander?
            if t1 == t2 or not (t1 == opp2 or t2 == opp1):
                continue

            pos2 = int(p2.get("position", 3))
            name2 = str(p2.get("name", ""))

            pair_key = tuple(sorted([f"{i}_{name1}", f"{j}_{name2}"]))
            if pair_key in seen_pairs:
                continue

            # Defensiver Spieler (1/2) vs. Offensiver Gegenspieler (3/4) normiert anordnen
            a, b = (p1, p2) if pos1 <= pos2 else (p2, p1)
            a_pos = int(a.get("position", 3))
            b_pos = int(b.get("position", 3))
            a_name = str(a.get("name", ""))
            b_name = str(b.get("name", ""))
            a_team = _short_team_name(str(a.get("team_canonical") or a.get("team", "")))
            b_team = _short_team_name(str(b.get("team_canonical") or b.get("team", "")))

            if a_pos == 1 and b_pos == 4:
                seen_pairs.add(pair_key)
                conflicts.append({
                    "severity": "critical",
                    "penalty": 35.0,
                    "player_1": a_name,
                    "player_2": b_name,
                    "message": (
                        f"🔴 Kritischer Konflikt: Keeper **{a_name}** ({a_team}) spielt direkt gegen "
                        f"Stürmer **{b_name}** ({b_team}) – jede Torbeteiligung des Stürmers schadet dem Keeper."
                    ),
                })
            elif a_pos == 1 and b_pos == 3:
                seen_pairs.add(pair_key)
                conflicts.append({
                    "severity": "high",
                    "penalty": 12.0,
                    "player_1": a_name,
                    "player_2": b_name,
                    "message": (
                        f"🟠 Starker Konflikt: Keeper **{a_name}** ({a_team}) spielt gegen "
                        f"Mittelfeldspieler **{b_name}** ({b_team})."
                    ),
                })
            elif a_pos == 2 and b_pos == 4:
                seen_pairs.add(pair_key)
                conflicts.append({
                    "severity": "medium",
                    "penalty": 8.0,
                    "player_1": a_name,
                    "player_2": b_name,
                    "message": (
                        f"🟡 Moderater Konflikt: Abwehrspieler **{a_name}** ({a_team}) spielt gegen "
                        f"Stürmer **{b_name}** ({b_team}) (Zu-Null-Bonus vs. Torgefahr)."
                    ),
                })
            elif a_pos == 2 and b_pos == 3:
                seen_pairs.add(pair_key)
                conflicts.append({
                    "severity": "low",
                    "penalty": 3.5,
                    "player_1": a_name,
                    "player_2": b_name,
                    "message": (
                        f"ℹ️ Leichter Konflikt: Abwehrspieler **{a_name}** ({a_team}) trifft auf "
                        f"Mittelfeldspieler **{b_name}** ({b_team})."
                    ),
                })

    conflicts.sort(key=lambda c: severity_order.get(c["severity"], 9))
    return conflicts
