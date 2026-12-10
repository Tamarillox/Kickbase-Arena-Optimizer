"""
test_optimizer.py – Mathematischer Verifikationstest für den Solver
"""
import pandas as pd
from optimizer import optimize_lineup

# 1. Synthetischen Datensatz erstellen
# Stürmer haben extrem viele Punkte (sollte 3-4-3 oder 4-3-3 erzwingen)
test_players = pd.DataFrame([
    # Torhüter (pos: 1)
    {"id": "tw1", "name": "TW Stamm", "team": "FCB", "position": 1, "market_value": 10_000_000, "average_points": 80, "xp": 80, "status": "fit"},
    {"id": "tw2", "name": "TW Ersatz", "team": "BVB", "position": 1, "market_value": 5_000_000, "average_points": 50, "xp": 50, "status": "fit"},
    
    # Abwehr (pos: 2) - solide Punkte
    {"id": "abw1", "name": "ABW 1", "team": "B04", "position": 2, "market_value": 10_000_000, "average_points": 60, "xp": 60, "status": "fit"},
    {"id": "abw2", "name": "ABW 2", "team": "B04", "position": 2, "market_value": 10_000_000, "average_points": 60, "xp": 60, "status": "fit"},
    {"id": "abw3", "name": "ABW 3", "team": "RBL", "position": 2, "market_value": 10_000_000, "average_points": 60, "xp": 60, "status": "fit"},
    {"id": "abw4", "name": "ABW 4", "team": "RBL", "position": 2, "market_value": 10_000_000, "average_points": 40, "xp": 40, "status": "fit"},
    {"id": "abw5", "name": "ABW 5", "team": "SGE", "position": 2, "market_value": 10_000_000, "average_points": 30, "xp": 30, "status": "fit"},

    # Mittelfeld (pos: 3)
    {"id": "mit1", "name": "MIT 1", "team": "SGE", "position": 3, "market_value": 12_000_000, "average_points": 70, "xp": 70, "status": "fit"},
    {"id": "mit2", "name": "MIT 2", "team": "SGE", "position": 3, "market_value": 12_000_000, "average_points": 70, "xp": 70, "status": "fit"},
    {"id": "mit3", "name": "MIT 3", "team": "VFB", "position": 3, "market_value": 12_000_000, "average_points": 70, "xp": 70, "status": "fit"},
    {"id": "mit4", "name": "MIT 4", "team": "VFB", "position": 3, "market_value": 12_000_000, "average_points": 70, "xp": 70, "status": "fit"},
    {"id": "mit5", "name": "MIT 5", "team": "VFB", "position": 3, "market_value": 12_000_000, "average_points": 50, "xp": 50, "status": "fit"},

    # Stürmer (pos: 4) - Extrem hohe Punkte
    {"id": "st1", "name": "ST Star 1", "team": "FCB", "position": 4, "market_value": 15_000_000, "average_points": 120, "xp": 120, "status": "fit"},
    {"id": "st2", "name": "ST Star 2", "team": "BVB", "position": 4, "market_value": 15_000_000, "average_points": 110, "xp": 110, "status": "fit"},
    {"id": "st3", "name": "ST Star 3", "team": "BVB", "position": 4, "market_value": 15_000_000, "average_points": 100, "xp": 100, "status": "fit"},
])

print("=== TEST 1: Basis-Optimierung (Sollte 3-4-3 wählen) ===")
res1 = optimize_lineup(test_players, budget=150_000_000, formation="auto")
print(f"Gewählte Formation: {res1['formation']} | xP: {res1['total_xp']}")
print(f"Scores aller Formationen: {res1['all_formation_scores']}")
assert res1["formation"] == "3-4-3", "Fehler: 3-4-3 hätte gewinnen müssen!"

print("\n=== TEST 2: Stürmer sperren (Sollte dynamisch auf 4-4-2 oder 3-5-2 wechseln) ===")
res2 = optimize_lineup(
    test_players,
    budget=150_000_000,
    formation="auto",
    excluded_player_ids=["st3"]  # ST 3 gesperrt -> nur noch 2 Stürmer übrig
)
print(f"Neue Formation nach Sperre: {res2['formation']} | xP: {res2['total_xp']}")
print(f"Scores aller Formationen: {res2['all_formation_scores']}")
assert res2["formation"] in ("3-5-2", "4-4-2"), "Fehler: Solver hätte auf 2 Stürmer wechseln müssen!"

print("\n=== TEST 3: Einzelne Spieler halten & Rest neu suchen ===")
# tw2 (Ersatzkeeper) und abw5 (Ersatzabwehr) erzwingen
res3 = optimize_lineup(
    test_players,
    budget=150_000_000,
    formation="auto",
    included_player_ids=["tw2", "abw5"],
)
selected_ids_3 = set(res3["lineup"]["id"].tolist())
print(f"Aufgestellte IDs mit gehaltenen Spielern: {selected_ids_3}")
assert "tw2" in selected_ids_3 and "abw5" in selected_ids_3, "Fehler: Gehaltene Spieler fehlen!"
assert bool(res3["lineup"].loc[res3["lineup"]["id"] == "tw2", "is_pinned"].iloc[0]) is True

print("\n=== TEST 4: Komplettes Team selbst aufstellen (evaluate_manual_lineup) ===")
from optimizer import evaluate_manual_lineup
manual_ids = ["tw2", "abw1", "abw2", "abw3", "abw4", "mit1", "mit2", "mit3", "mit4", "st1", "st2"]
res4 = evaluate_manual_lineup(test_players, selected_player_ids=manual_ids, budget=150_000_000, captain_id="mit1")
print(f"Manuelle Formation: {res4['formation']} | Kapitän: {res4['captain_name']} | xP: {res4['total_xp']}")
assert res4["formation"] == "4-4-2"
assert res4["captain_id"] == "mit1"

# ---------------------------------------------------------------------------
# Neue Tests: Gegner-Konflikte, DvP & Ranking-System
# ---------------------------------------------------------------------------
from matchup_engine import (
    apply_matchup_ranking,
    detect_lineup_conflicts,
    fetch_matchup_and_dvp_data,
)

print("\n=== TEST 5: Konflikt-Verbot (Torwart Gladbach vs. Stürmer Bremen) ===")
# Gladbach spielt gegen Bremen: TW Gladbach (100 Pkt) & ST Bremen (115 Pkt) vs. Alternativen (90 Pkt / 105 Pkt)
conflict_pool = pd.DataFrame([
    {"id": "tw_bmg", "name": "Nicolas", "team": "Borussia Mönchengladbach", "team_canonical": "Borussia Mönchengladbach", "opponent": "SV Werder Bremen", "position": 1, "market_value": 8_000_000, "average_points": 100, "xp": 100, "opt_score": 100, "status": "fit"},
    {"id": "tw_alt", "name": "Rönnow", "team": "1. FC Union Berlin", "team_canonical": "1. FC Union Berlin", "opponent": "FC Augsburg", "position": 1, "market_value": 8_000_000, "average_points": 90, "xp": 90, "opt_score": 90, "status": "fit"},
    {"id": "abw_1", "name": "ABW 1", "team": "FC Bayern München", "team_canonical": "FC Bayern München", "opponent": "Hamburger SV", "position": 2, "market_value": 10_000_000, "average_points": 70, "xp": 70, "opt_score": 70, "status": "fit"},
    {"id": "abw_2", "name": "ABW 2", "team": "FC Bayern München", "team_canonical": "FC Bayern München", "opponent": "Hamburger SV", "position": 2, "market_value": 10_000_000, "average_points": 70, "xp": 70, "opt_score": 70, "status": "fit"},
    {"id": "abw_3", "name": "ABW 3", "team": "RB Leipzig", "team_canonical": "RB Leipzig", "opponent": "SC Freiburg", "position": 2, "market_value": 10_000_000, "average_points": 70, "xp": 70, "opt_score": 70, "status": "fit"},
    {"id": "mit_1", "name": "MIT 1", "team": "Bayer 04 Leverkusen", "team_canonical": "Bayer 04 Leverkusen", "opponent": "Borussia Dortmund", "position": 3, "market_value": 10_000_000, "average_points": 75, "xp": 75, "opt_score": 75, "status": "fit"},
    {"id": "mit_2", "name": "MIT 2", "team": "Bayer 04 Leverkusen", "team_canonical": "Bayer 04 Leverkusen", "opponent": "Borussia Dortmund", "position": 3, "market_value": 10_000_000, "average_points": 75, "xp": 75, "opt_score": 75, "status": "fit"},
    {"id": "mit_3", "name": "MIT 3", "team": "VfB Stuttgart", "team_canonical": "VfB Stuttgart", "opponent": "Eintracht Frankfurt", "position": 3, "market_value": 10_000_000, "average_points": 75, "xp": 75, "opt_score": 75, "status": "fit"},
    {"id": "mit_4", "name": "MIT 4", "team": "VfB Stuttgart", "team_canonical": "VfB Stuttgart", "opponent": "Eintracht Frankfurt", "position": 3, "market_value": 10_000_000, "average_points": 75, "xp": 75, "opt_score": 75, "status": "fit"},
    {"id": "st_svw", "name": "Bremen ST", "team": "SV Werder Bremen", "team_canonical": "SV Werder Bremen", "opponent": "Borussia Mönchengladbach", "position": 4, "market_value": 10_000_000, "average_points": 115, "xp": 115, "opt_score": 115, "status": "fit"},
    {"id": "st_alt", "name": "Alt ST", "team": "TSG 1899 Hoffenheim", "team_canonical": "TSG 1899 Hoffenheim", "opponent": "1. FC Köln", "position": 4, "market_value": 10_000_000, "average_points": 105, "xp": 105, "opt_score": 105, "status": "fit"},
    {"id": "st_2", "name": "ST 2", "team": "FC Bayern München", "team_canonical": "FC Bayern München", "opponent": "Hamburger SV", "position": 4, "market_value": 10_000_000, "average_points": 95, "xp": 95, "opt_score": 95, "status": "fit"},
    {"id": "st_3", "name": "ST 3", "team": "RB Leipzig", "team_canonical": "RB Leipzig", "opponent": "SC Freiburg", "position": 4, "market_value": 10_000_000, "average_points": 92, "xp": 92, "opt_score": 92, "status": "fit"},
])

res_no_avoid = optimize_lineup(conflict_pool, budget=150_000_000, formation="3-4-3", avoid_conflicts=False)
ids_no_avoid = set(res_no_avoid["lineup"]["id"].tolist())
assert "tw_bmg" in ids_no_avoid and "st_svw" in ids_no_avoid, "Ohne Konfliktschutz wären beide Top-Scorer gewählt!"

res_avoid = optimize_lineup(conflict_pool, budget=150_000_000, formation="3-4-3", avoid_conflicts=True)
ids_avoid = set(res_avoid["lineup"]["id"].tolist())
print(f"  Ohne Konfliktschutz: {sorted(ids_no_avoid)} | Konflikte: {len(res_no_avoid['matchup_conflicts'])}")
print(f"  Mit Konfliktschutz:  {sorted(ids_avoid)} | Konflikte: {len(res_avoid['matchup_conflicts'])}")
assert not ("tw_bmg" in ids_avoid and "st_svw" in ids_avoid), "TW Gladbach + ST Bremen darf mit Konfliktschutz NICHT zusammen aufgestellt werden!"
assert len(res_avoid["matchup_conflicts"]) == 0, "Aufstellung sollte komplett konfliktfrei sein!"

print("\n=== TEST 6: Abwehr vs. gegnerischer Stürmer Konflikt-Strafe ===")
def_st_pool = conflict_pool[conflict_pool["id"] != "tw_bmg"].copy()
# Füge einen Verteidiger von Gladbach (73 Pkt) hinzu, der gegen Bremen ST (115 Pkt) spielt
extra_abw = pd.DataFrame([
    {"id": "abw_bmg", "name": "Gladbach ABW", "team": "Borussia Mönchengladbach", "team_canonical": "Borussia Mönchengladbach", "opponent": "SV Werder Bremen", "position": 2, "market_value": 10_000_000, "average_points": 73, "xp": 73, "opt_score": 73, "status": "fit"},
])
def_st_pool = pd.concat([def_st_pool, extra_abw], ignore_index=True)
# Tausche tw_alt als einzigen TW, und zwinge Bremen ST via 118 Punkte rein -> Gladbach ABW (73) sollte gegenüber FCB/RBL ABW (70) abgewertet werden (-8 Pkt Konfliktstrafe)
res_def_st = optimize_lineup(def_st_pool, budget=150_000_000, formation="3-4-3", avoid_conflicts=True)
ids_def_st = set(res_def_st["lineup"]["id"].tolist())
print(f"  Gewählte Spieler (ABW vs ST Test): {sorted(ids_def_st)}")
assert "st_svw" in ids_def_st and "abw_bmg" not in ids_def_st, "Abwehrspieler gegen eigenen aufgestellten Stürmer muss durch Konfliktstrafe verdrängt werden!"

print("\n=== TEST 7: Explizit gepinnter Konflikt crasht nicht & wird gemeldet ===")
res_pinned_conf = optimize_lineup(
    conflict_pool,
    budget=150_000_000,
    formation="3-4-3",
    included_player_ids=["tw_bmg", "st_svw"],
    avoid_conflicts=True,
)
assert "tw_bmg" in set(res_pinned_conf["lineup"]["id"]) and "st_svw" in set(res_pinned_conf["lineup"]["id"])
assert any(c["severity"] == "critical" for c in res_pinned_conf["matchup_conflicts"]), "Kritischer Konflikt muss gemeldet werden!"
print(f"  Gepinnter Konflikt sauber gelöst & erkannt: {res_pinned_conf['matchup_conflicts'][0]['message']}")

print("\n=== TEST 8: DvP & Teamstärke – Schwaches Team @ Top-Defensive vs. Dankbares Matchup ===")
mock_matchup_data = {
    "fixtures_by_team": {
        "FC Bayern München": {"opponent": "FC Augsburg", "opponent_short": "Augsburg", "is_home": True, "match_label": "vs. Augsburg (H)"},
        "FC Augsburg": {"opponent": "FC Bayern München", "opponent_short": "Bayern", "is_home": False, "match_label": "@ Bayern (A)"},
        "SV Werder Bremen": {"opponent": "Borussia Mönchengladbach", "opponent_short": "Gladbach", "is_home": True, "match_label": "vs. Gladbach (H)"},
        "Borussia Mönchengladbach": {"opponent": "SV Werder Bremen", "opponent_short": "Bremen", "is_home": False, "match_label": "@ Bremen (A)"},
    },
    "dvp_matrix": {
        "FC Bayern München": {4: {"shrunk_avg": 29.0, "dvp_ratio": 0.75, "rank": 1, "label": "🔴 Schwer"}},
        "Borussia Mönchengladbach": {4: {"shrunk_avg": 49.5, "dvp_ratio": 1.18, "rank": 18, "label": "🟢 Top-Matchup"}},
        "FC Augsburg": {4: {"shrunk_avg": 44.0, "dvp_ratio": 1.08, "rank": 14, "label": "🟢 Top-Matchup"}},
        "SV Werder Bremen": {4: {"shrunk_avg": 41.0, "dvp_ratio": 1.00, "rank": 9, "label": "🟡 Neutral"}},
    },
    "team_strengths": {
        "FC Bayern München": 94.0,
        "FC Augsburg": 72.0,
        "SV Werder Bremen": 77.0,
        "Borussia Mönchengladbach": 73.0,
    },
}
dvp_test_df = pd.DataFrame([
    {"id": "fca_st", "name": "Schwaches Team ST", "team": "FC Augsburg", "position": 4, "market_value": 14_000_000, "average_points": 105.0, "p_start": 1.0, "status": "fit"},
    {"id": "svw_st", "name": "Dankbares Matchup ST", "team": "SV Werder Bremen", "position": 4, "market_value": 12_000_000, "average_points": 92.0, "p_start": 1.0, "status": "fit"},
    {"id": "fcb_st", "name": "Bayern Superstar ST", "team": "FC Bayern München", "position": 4, "market_value": 40_000_000, "average_points": 195.0, "p_start": 1.0, "status": "fit"},
])
ranked_df = apply_matchup_ranking(dvp_test_df, mock_matchup_data, mode="balanced").set_index("id")
print(
    f"  Augsburg ST (@ Bayern): Matchup-xP={ranked_df.loc['fca_st', 'matchup_xp']:.1f}, Ranking={ranked_df.loc['fca_st', 'ranking_score']:.1f}\n"
    f"  Bremen ST (vs Gladbach): Matchup-xP={ranked_df.loc['svw_st', 'matchup_xp']:.1f}, Ranking={ranked_df.loc['svw_st', 'ranking_score']:.1f}\n"
    f"  Bayern Superstar ST:     Matchup-xP={ranked_df.loc['fcb_st', 'matchup_xp']:.1f}, Ranking={ranked_df.loc['fcb_st', 'ranking_score']:.1f}"
)
assert ranked_df.loc["svw_st", "matchup_xp"] > ranked_df.loc["fca_st", "matchup_xp"], "Spieler mit leichtem Matchup muss trotz niedrigerer Ø-Punkte höhere Matchup-xP haben!"
assert ranked_df.loc["svw_st", "ranking_score"] > ranked_df.loc["fca_st", "ranking_score"], "Spieler mit dankbarem Matchup & besserem Preis-Leistungs-Verhältnis muss höher ranken!"
assert ranked_df.loc["fcb_st", "pos_rank"] == 1, "Superstar (195 Ø-Pkt) muss trotz hohem Marktwert #1 auf seiner Position bleiben!"

print("\n=== TEST 9: Live-Abruf LigaInsider Matchups & DvP-Matrix ===")
live_matchup = fetch_matchup_and_dvp_data()
print(f"  Spieltag: {live_matchup['matchday_label']} | Quelle: {live_matchup['source']} | Paarungen: {len(live_matchup['fixtures'])}")
assert len(live_matchup["fixtures"]) == 9, f"Erwartet 9 Paarungen, erhalten: {len(live_matchup['fixtures'])}"
assert len(live_matchup["fixtures_by_team"]) == 18, f"Erwartet 18 Teams im Spielplan, erhalten: {len(live_matchup['fixtures_by_team'])}"
assert len(live_matchup["dvp_matrix"]) == 18, "DvP-Matrix muss alle 18 Teams enthalten!"
for team, pos_dict in live_matchup["dvp_matrix"].items():
    for pos, info in pos_dict.items():
        assert 0.65 <= info["dvp_ratio"] <= 1.40, f"Unrealistische DvP-Ratio bei {team} pos {pos}: {info['dvp_ratio']}"

# ---------------------------------------------------------------------------
# Neue Tests: Bereinigter Median & geleerte Marktwerte
# ---------------------------------------------------------------------------
import json
from data_collector import (
    _extract_current_season_scores,
    calculate_xp,
    compute_robust_median,
)

print("\n=== TEST 10: compute_robust_median (Ausreißer nach oben & unten entfernen) ===")
assert compute_robust_median([35, 40, 45, 50, 55, 60, 65, 240, 260]) == (50.0, 2)
assert compute_robust_median([-45, -20, 70, 75, 80, 85, 90, 95, 100]) == (85.0, 2)
assert compute_robust_median([-40, 60, 65, 70, 75, 80, 85, 90, 280]) == (75.0, 2)
assert compute_robust_median([50, 50, 50, 50, 200]) == (50.0, 1)
assert compute_robust_median([]) == (None, 0)
assert compute_robust_median([80]) == (80.0, 0)
assert compute_robust_median([40, 80]) == (60.0, 0)
assert compute_robust_median([10, 70, 280]) == (70.0, 0)
print("  [OK] Alle Median- und Ausreißer-Szenarien korrekt berechnet.")

print("\n=== TEST 11: _extract_current_season_scores (aktuelle Saison & Einsatzfilter) ===")
mock_perf = {
    "it": [
        {
            "ti": "2024/2025",
            "n": "Bundesliga",
            "ph": [
                {"day": 1, "p": 300, "mp": "90'", "st": 5, "mdst": 2, "cur": False},
            ],
        },
        {
            "ti": "2025/2026",
            "n": "Bundesliga",
            "ph": [
                {"day": 1, "p": 110, "mp": "90'", "st": 5, "mdst": 2, "cur": False},
                {"day": 2, "p": 45, "mp": "25'", "st": 3, "mdst": 2, "cur": False},
                {"day": 3, "p": -15, "mp": "45'", "st": 5, "mdst": 2, "cur": False},
                {"day": 4, "p": 0, "mp": "0'", "st": 4, "mdst": 2, "cur": False},
                {"day": 5, "p": 80, "mp": "88'", "st": 5, "mdst": 2, "cur": True},
                {"day": 6, "p": None, "mp": None, "st": 0, "mdst": 0, "cur": False},
            ],
        },
    ]
}
extracted = _extract_current_season_scores(mock_perf)
assert extracted == [110.0, 45.0, -15.0, 80.0], f"Unerwartete extrahierte Punkte: {extracted}"
print(f"  [OK] Extrahierte Spieltags-Punkte: {extracted}")

print("\n=== TEST 12: Pipeline nutzt median_points statt average_points ===")
med_df = pd.DataFrame([
    {"id": "p_a", "name": "Ausreißer-Spieler", "team": "FC Bayern München", "position": 3, "market_value": 15_000_000, "average_points": 120.0, "median_points": 70.0, "p_start": 1.0, "status": "fit"},
    {"id": "p_b", "name": "Konstant-Spieler", "team": "FC Bayern München", "position": 3, "market_value": 15_000_000, "average_points": 90.0, "median_points": 95.0, "p_start": 1.0, "status": "fit"},
    {"id": "p_c", "name": "Dritter-Spieler", "team": "FC Bayern München", "position": 3, "market_value": 15_000_000, "average_points": 60.0, "median_points": 60.0, "p_start": 1.0, "status": "fit"},
])
med_ranked = apply_matchup_ranking(med_df, {}, mode="balanced")
med_xp_df = calculate_xp(med_ranked).set_index("id")
assert med_xp_df.loc["p_b", "base_xp"] > med_xp_df.loc["p_a", "base_xp"]
assert med_xp_df.loc["p_b", "matchup_xp"] > med_xp_df.loc["p_a", "matchup_xp"]
assert med_xp_df.loc["p_b", "xp"] > med_xp_df.loc["p_a", "xp"]
assert med_xp_df.loc["p_b", "ranking_score"] > med_xp_df.loc["p_a", "ranking_score"]
print("  [OK] Konstant-Spieler (Median 95, Ø 90) schlägt Ausreißer-Spieler (Median 70, Ø 120).")

print("\n=== TEST 13: custom_market_values.json ist geleert ===")
with open("custom_market_values.json", "r", encoding="utf-8") as f:
    mv_store = json.load(f)
assert mv_store.get("accounts") == {} and mv_store.get("_legacy") == {}, f"Unerwarteter Inhalt: {mv_store}"
print("  [OK] Manuelle Marktwerte sind vollständig gelöscht.")

from data_collector import (
    _apply_arena_market_values,
    _extract_challenge_value,
    _rank_challenge_candidates,
)

print("\n=== TEST 14: _rank_challenge_candidates (aktive 1. BL Matchday Challenge bevorzugt) ===")
ranked_challenges = _rank_challenge_candidates([
    ({"ch": "701", "cpi": "2", "t": 2, "n": "2. Bundesliga Matchday Challenge", "il": False}, "overview"),
    ({"ch": "700", "chn": "Perfect Matchday Challenge #24", "cpi": "1", "cht": 5, "il": False}, "lobby_overview"),
    ({"ch": "698", "n": "Bundesliga Matchday Challenge #23", "cpi": "1", "cht": 2, "il": True}, "lobby_overview"),
    ({"ch": "699", "li": "10009155", "n": "Bundesliga Matchday Challenge #24", "cpi": "1", "cht": 2, "il": False}, "selection"),
])
assert ranked_challenges[0]["id"] == "699", f"Erwartet Challenge 699 an Spitze, erhalten: {ranked_challenges[0]}"
assert ranked_challenges[0]["league_id"] == "10009155"
assert "701" not in [c["id"] for c in ranked_challenges], "2. Bundesliga muss strikt ausgefiltert werden!"
print(f"  [OK] Top-Challenge korrekt gewählt: {ranked_challenges[0]['id']} ({ranked_challenges[0]['name']})")

print("\n=== TEST 15: _extract_challenge_value (`cv` aus Player-Details) ===")
assert _extract_challenge_value({"mv": 65765467, "cv": 65000000}) == 65000000.0
assert _extract_challenge_value({"mv": 65765467, "cv": 0}) is None
assert _extract_challenge_value({"mv": 65765467}) is None
assert _extract_challenge_value({}) is None
print("  [OK] Challenge Value (`cv`) wird sauber extrahiert.")

print("\n=== TEST 16: _apply_arena_market_values (Priorität & Schutz vor Namensgleichheit) ===")
base_players = [
    {"id": "7226", "tid": "2", "name": "Kane", "market_value": 65_765_467.0, "average_points": 230.0},
    {"id": "2383", "tid": "3", "name": "Schlotterbeck", "market_value": 34_210_000.0, "average_points": 150.0},
    {"id": "9999", "tid": "13", "name": "Schlotterbeck", "market_value": 8_340_000.0, "average_points": 75.0},
    {"id": "5555", "tid": "14", "name": "Fallback Spieler", "market_value": 4_160_000.0, "average_points": 40.0},
]
arena_map = {
    "2383": {"id": "2383", "tid": "3", "name": "Schlotterbeck", "market_value": 31_000_000.0, "average_points": 150.0},
}
cv_map = {
    "7226": 65_000_000.0,
}
updated_players, mv_stats = _apply_arena_market_values(base_players, arena_map, cv_map)
by_id = {p["id"]: p for p in updated_players}
assert by_id["2383"]["market_value"] == 31_000_000.0 and by_id["2383"]["mv_source"] == "arena_live"
assert by_id["7226"]["market_value"] == 65_000_000.0 and by_id["7226"]["mv_source"] == "arena_cv"
assert by_id["9999"]["market_value"] == 8_300_000.0 and by_id["9999"]["mv_source"] == "liga_fallback", (
    "Namensvetter auf anderem Verein darf NICHT den Marktwert von Nico Schlotterbeck erben!"
)
assert by_id["5555"]["market_value"] == 4_200_000.0 and by_id["5555"]["mv_source"] == "liga_fallback"
assert mv_stats == {"count_arena_live": 1, "count_arena_cv": 1, "count_fallback": 2, "total_players": 4}
print(f"  [OK] Priorität & Team-Schutz verifiziert: {mv_stats}")

from data_collector import (
    _extract_recent_starts,
    _parse_li_pitch_html,
    compute_start_probability,
    fuzzy_match_players,
    scrape_ligainsider,
)

print("\n=== TEST 17: _extract_recent_starts (Startelf-Quote der letzten 5 Spiele) ===")
mock_starts_payload = {
    "it": [
        {
            "ti": "2025/2026",
            "n": "Bundesliga",
            "ph": [
                {"day": 1, "st": 5, "mdst": 2, "p": 120, "cur": False},
                {"day": 2, "st": 4, "mdst": 2, "p": 0, "cur": False},
                {"day": 3, "st": 5, "mdst": 2, "p": 90, "cur": False},
                {"day": 4, "st": 3, "mdst": 2, "p": 35, "cur": False},
                {"day": 5, "st": 5, "mdst": 2, "p": 110, "cur": False},
                {"day": 6, "st": 5, "mdst": 2, "p": 140, "cur": False},
                {"day": 7, "st": 8, "mdst": 2, "p": 25, "cur": True},
                {"day": 8, "st": 0, "mdst": 0, "p": None, "cur": False},
            ],
        }
    ]
}
assert _extract_recent_starts(mock_starts_payload, window=5) == (3, 5)
print("  [OK] Letzte 5 abgeschlossene Spiele korrekt ausgewertet (3/5 Starts).")

print("\n=== TEST 18: _parse_li_pitch_html (Solo vs. Doppel-Position auf LigaInsider) ===")
mock_li_html = """
<div class="stadium_container_bg">
  <div class="player_position_column">
    <div class="player_name"><a href="/jonas-urbig_1/" itemprop="athlete">Urbig</a></div>
    <div class="color_box">
      <span class="green"></span><span class="green"></span><span class="green"></span><span class="green"></span><span class="green"></span>
    </div>
  </div>
  <div class="player_position_column">
    <div class="sub_child" style="display: block;">
      <div class="player_name"><a href="/josip-stanisic_2/" itemprop="athlete">Stanišić</a></div>
      <div class="color_box">
        <span class="yellow"></span><span class="green"></span><span class="green"></span><span class="green"></span><span class="green"></span>
      </div>
    </div>
    <div class="sub_child" style="display: none;">
      <div class="player_name"><a href="/sacha-boey_3/" itemprop="athlete">Boey</a></div>
      <div class="color_box">
        <span class="orange"></span><span class="yellow"></span><span class="orange"></span><span class="green"></span><span class="green"></span>
      </div>
    </div>
  </div>
</div>
"""
parsed_li = _parse_li_pitch_html(mock_li_html, "Fc Bayern Muenchen")
by_li_name = {p["name"]: p for p in parsed_li}
assert by_li_name["Urbig"]["li_role"] == "solo"
assert by_li_name["Urbig"]["li_starts_5"] == 5 and by_li_name["Urbig"]["li_games_5"] == 5
assert by_li_name["Stanišić"]["li_role"] == "primary_contested" and by_li_name["Stanišić"]["li_slot_rank"] == 1
assert by_li_name["Stanišić"]["li_competitor"] == "Boey" and by_li_name["Stanišić"]["li_starts_5"] == 4
assert by_li_name["Boey"]["li_role"] == "alt_contested" and by_li_name["Boey"]["li_slot_rank"] == 2
assert by_li_name["Boey"]["li_competitor"] == "Stanišić" and by_li_name["Boey"]["li_starts_5"] == 2
print("  [OK] Solo-Starter und Doppel-Position (1./2. Wahl + 5-Spiele-Balken) sauber erkannt.")

print("\n=== TEST 19: fuzzy_match_players & compute_start_probability ===")
assert compute_start_probability("solo", 5, 5) == 1.0
assert compute_start_probability("solo", 0, 5) == 0.85

kb_match_df = pd.DataFrame([
    {"id": "1", "name": "Urbig", "team": "FC Bayern München", "status": "fit", "median_points": 85.0, "recent_starts_5": 5, "recent_games_5": 5},
    {"id": "2", "name": "Stanišić", "team": "FC Bayern München", "status": "fit", "median_points": 90.0, "recent_starts_5": 4, "recent_games_5": 5},
    {"id": "3", "name": "Boey", "team": "FC Bayern München", "status": "fit", "median_points": 70.0, "recent_starts_5": 2, "recent_games_5": 5},
    {"id": "4", "name": "Bankspieler", "team": "FC Bayern München", "status": "fit", "median_points": 40.0, "recent_starts_5": 3, "recent_games_5": 5},
    {"id": "5", "name": "Verletzter", "team": "FC Bayern München", "status": "verletzt", "median_points": 100.0, "recent_starts_5": 5, "recent_games_5": 5},
])
matched_df = fuzzy_match_players(kb_match_df, parsed_li).set_index("id")
assert matched_df.loc["1", "p_start"] == 1.0
p_stan = matched_df.loc["2", "p_start"]
p_boey = matched_df.loc["3", "p_start"]
assert 0.55 < p_stan < 0.75 and 0.25 < p_boey < 0.45 and abs((p_stan + p_boey) - 1.0) <= 0.02
assert "1. Wahl" in matched_df.loc["2", "li_status"] and "2. Wahl" in matched_df.loc["3", "li_status"]
assert matched_df.loc["4", "p_start"] == 0.20
assert matched_df.loc["5", "p_start"] == 0.0

# Wenn 2. Wahl deutlich häufiger gestartet hat (4/5 vs 0/5), überholt sie die 1. Wahl
kb_flip_df = pd.DataFrame([
    {"id": "2", "name": "Stanišić", "team": "FC Bayern München", "status": "fit", "median_points": 90.0, "recent_starts_5": 0, "recent_games_5": 5},
    {"id": "3", "name": "Boey", "team": "FC Bayern München", "status": "fit", "median_points": 70.0, "recent_starts_5": 4, "recent_games_5": 5},
])
flipped_df = fuzzy_match_players(kb_flip_df, parsed_li).set_index("id")
assert flipped_df.loc["3", "p_start"] > flipped_df.loc["2", "p_start"], (
    "2. Wahl mit 4/5 Starts muss höhere Startwahrscheinlichkeit haben als 1. Wahl mit 0/5 Starts!"
)
print(f"  [OK] Startelf-Duell-Wahrscheinlichkeiten: Stanišić={p_stan:.0%}, Boey={p_boey:.0%} | Flip: {flipped_df.loc['2', 'p_start']:.0%} vs {flipped_df.loc['3', 'p_start']:.0%}")

print("\n=== TEST 20: Live-Abruf LigaInsider Aufstellungen (Doppel-Positionen) ===")
live_li = scrape_ligainsider()
roles_found = {p.get("li_role") for p in live_li}
contested_cnt = sum(1 for p in live_li if p.get("li_role") in ("primary_contested", "alt_contested"))
solo_cnt = sum(1 for p in live_li if p.get("li_role") == "solo")
assert len(live_li) > 100 and "solo" in roles_found and contested_cnt > 0, (
    f"Unerwartete Live-LigaInsider-Struktur: total={len(live_li)}, roles={roles_found}"
)
print(f"  [OK] Live-LigaInsider geparst: {solo_cnt} Solo-Starter, {contested_cnt} Spieler in Doppel-Positionen.")

print("\n=== TEST 21: MLS / Nicht-Bundesliga-Challenges werden strikt herausgefiltert ===")
mls_filtered = _rank_challenge_candidates([
    ({"ch": "888", "cpi": "12", "cht": 2, "n": "Audi 2026 MLS Cup Playoffs Challenge", "il": False}, "my"),
    ({"ch": "888", "t": 2, "il": False}, "explore"),
    ({"ch": "901", "t": 2, "il": False}, "explore_bl1"),
])
mls_ids = [c["id"] for c in mls_filtered]
assert "888" not in mls_ids, f"MLS-Challenge darf niemals übernommen werden: {mls_filtered}"
assert mls_ids == ["901"] and mls_filtered[0]["cpi"] == "1"

bl_only_players = [
    {"id": "10", "tid": "2", "name": "Kane", "market_value": 65_000_000.0, "average_points": 200.0},
]
mixed_arena = {
    "10": {"id": "10", "tid": "2", "name": "Kane", "market_value": 64_000_000.0, "average_points": 200.0},
    "9999": {"id": "9999", "tid": "999", "name": "MLS Spieler", "market_value": 12_000_000.0, "average_points": 90.0},
}
filtered_res, _ = _apply_arena_market_values(bl_only_players, mixed_arena, {}, valid_team_ids={"2", "3"})
assert [p["id"] for p in filtered_res] == ["10"], "Fremd-Liga-Spieler darf nicht in den Bundesliga-Pool gelangen!"
print("  [OK] MLS- und Fremd-Liga-Schutz erfolgreich verifiziert.")

print("\n[OK] Alle mathematischen Solver-, Konflikt-, DvP-, Median-, Arena-, Startelf- & Live-Tests erfolgreich bestanden!")