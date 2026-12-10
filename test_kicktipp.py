"""
test_kicktipp.py – Verifikation der erweiterten KickTipp-Prognose-Engine:
1. Poisson-Modell & Ergebnis-Variation
2. Bisherige Saisonergebnisse, aktuelle Tabellensituation & Tore/Gegentore
3. Schlüsselspieler-Erkennung & stärkere Gewichtung gegenüber Kaderspielern
4. Taktische LigaInsider-Daten (Standards-Stärke vs. Standards-Anfälligkeit, Großchancen, Fehler)
5. Live-End-to-End-Pipeline (OpenLigaDB + LigaInsider)
"""
import json
import os

from kicktipp_engine import (
    calculate_match_tip,
    _poisson_most_likely_score,
    _default_team_season_dict,
    _short_team_name,
    TEAM_POWER_INDEX,
    run_kicktipp_live_pipeline,
)
from kicktipp_learning import (
    CALIBRATION_BOUNDS,
    DEFAULT_LEARNING_STATE_FILE,
    detect_match_outlier,
    diagnose_match_deviation,
    run_self_learning_cycle,
)

# Test 1: Poisson-Funktion direkt testen
print("=== TEST 1: Poisson Most-Likely-Score ===")
test_cases = [
    (0.6, 0.5, "Defensiv-Duell"),
    (1.0, 0.8, "Unterdurchschnittlich"),
    (1.3, 1.1, "Durchschnitt"),
    (1.8, 1.2, "Heim leicht überlegen"),
    (2.5, 1.0, "Heim stark überlegen"),
    (2.8, 2.2, "Offensiv-Spektakel"),
    (0.8, 2.0, "Auswärts dominiert"),
    (1.5, 1.5, "Ausgeglichen"),
    (3.0, 0.5, "Totale Heimdominanz"),
]

results = []
for lam_h, lam_a, label in test_cases:
    h, a = _poisson_most_likely_score(lam_h, lam_a)
    result_str = f"{h}:{a}"
    results.append(result_str)
    print(f"  lambda({lam_h:.1f}/{lam_a:.1f}) -> {result_str:>5}  ({label})")

unique_results = set(results)
print(f"\n  Verschiedene Ergebnisse: {len(unique_results)} von {len(results)}")
assert len(unique_results) >= 4, f"FEHLER: Nur {len(unique_results)} verschiedene Ergebnisse!"
print("  [OK] Ausreichende Variation!\n")

# Test 2: Kein Tor-Wert > 6
print("=== TEST 2: Realismus-Check (keine Tore > 6) ===")
for lam_h, lam_a, label in test_cases:
    h, a = _poisson_most_likely_score(lam_h, lam_a)
    assert h <= 6, f"FEHLER: {h} Heimtore bei lambda={lam_h}"
    assert a <= 6, f"FEHLER: {a} Auswärttore bei lambda={lam_a}"
print("  [OK] Alle Ergebnisse realistisch!\n")

# Test 3: Tabellensituation & Tore/Gegentore
print("=== TEST 3: Tabellensituation & Tore/Gegentore ===")
empty_injuries = {t: [] for t in TEAM_POWER_INDEX}
base_stats = {
    t: {
        "rank": 10,
        "matches": 7,
        "points": 10,
        "goals_scored": 10,
        "goals_conceded": 10,
        "form_score": 0.0,
    }
    for t in TEAM_POWER_INDEX
}

res_neutral = calculate_match_tip("SC Freiburg", "SV Werder Bremen", empty_injuries, base_stats)

table_stats = {k: dict(v) for k, v in base_stats.items()}
# Freiburg auf Platz 2 mit starker Offensive (18:6 Tore), Bremen auf Platz 17 mit schwacher Defensive (6:21 Tore)
table_stats["SC Freiburg"] = {
    "rank": 2, "matches": 7, "points": 17, "goals_scored": 18, "goals_conceded": 6,
    "home_matches": 4, "home_goals_scored": 11, "home_goals_conceded": 2, "form_score": 1.8,
}
table_stats["SV Werder Bremen"] = {
    "rank": 17, "matches": 7, "points": 4, "goals_scored": 6, "goals_conceded": 21,
    "away_matches": 4, "away_goals_scored": 2, "away_goals_conceded": 13, "form_score": -1.5,
}
res_table = calculate_match_tip("SC Freiburg", "SV Werder Bremen", empty_injuries, table_stats)
print(
    f"  Neutral: xG {res_neutral['details']['lambda_home']:.2f}:{res_neutral['details']['lambda_away']:.2f} ({res_neutral['tip']}) | "
    f"Mit Tabelle/Toren (#2 18:6 vs #17 6:21): xG {res_table['details']['lambda_home']:.2f}:{res_table['details']['lambda_away']:.2f} ({res_table['tip']})"
)
assert res_table["details"]["lambda_home"] > res_neutral["details"]["lambda_home"] + 0.5, "Tabellen- und Torvorteil muss Heim-xG deutlich steigern!"
assert res_table["details"]["lambda_away"] < res_neutral["details"]["lambda_away"], "Abstiegsplatz & Torflaute muss Auswärts-xG senken!"
print("  [OK] Tabellensituation und Tore/Gegentore wirken korrekt!\n")

# Test 4: Schlüsselspieler-Prüfung (Key Player vs. Kaderspieler)
print("=== TEST 4: Schlüsselspieler-Ausfall vs. ohne Ausfall ===")
inj_key = {t: [] for t in TEAM_POWER_INDEX}
inj_key["FC Bayern München"] = ["Harry Kane", "Jamal Musiala", "Dayot Upamecano"]
res_full_squad = calculate_match_tip("FC Bayern München", "Borussia Dortmund", empty_injuries, base_stats)
res_missing_keys = calculate_match_tip("FC Bayern München", "Borussia Dortmund", inj_key, base_stats)
print(
    f"  Bayern Bestbesetzung: xG {res_full_squad['details']['lambda_home']:.2f}:{res_full_squad['details']['lambda_away']:.2f} ({res_full_squad['tip']})\n"
    f"  Ohne Kane, Musiala & Upamecano: xG {res_missing_keys['details']['lambda_home']:.2f}:{res_missing_keys['details']['lambda_away']:.2f} ({res_missing_keys['tip']})"
)
assert len(res_missing_keys["details"]["home_key_missing"]) == 3, "Alle 3 Bayern-Schlüsselspieler müssen erkannt werden!"
assert res_missing_keys["details"]["lambda_home"] < res_full_squad["details"]["lambda_home"] - 0.3, "Ausfall von Kane & Musiala muss Bayern-xG senken!"
assert res_missing_keys["details"]["lambda_away"] > res_full_squad["details"]["lambda_away"], "Ausfall von Abwehrchef Upamecano muss Gegner-xG erhöhen!"
print("  [OK] Schlüsselspieler-Ausfälle werden erkannt und gewichtet!\n")

# Test 5: Standards-Vorteil (Standards-starkes Team vs. Standards-anfälliges Team)
print("=== TEST 5: Taktischer Standards-Vorteil (LigaInsider-Metriken) ===")
inj_with_tactics = {t: [] for t in TEAM_POWER_INDEX}
inj_with_tactics["_meta"] = {
    "detailed_injuries": {},
    "key_players_missing": {},
    "tactical_by_team": {
        "1. FC Union Berlin": {
            "aerial_won": 120, "aerial_total": 200, "aerial_quote": 60.0,
            "cb_st_aerial_won": 55, "fouls_committed": 35, "big_chances_created": 12,
            "shots_on_target": 25, "errors_before_shot": 1, "gk_crosses_claimed": 8,
            "gk_crosses_total": 10, "gk_box_command_quote": 80.0,
            "ball_recoveries": 95, "turnovers": 30,
            "standard_attack_score": 94.0, "standard_vulnerability_score": 18.0,
        },
        "Borussia Mönchengladbach": {
            "aerial_won": 70, "aerial_total": 160, "aerial_quote": 43.8,
            "cb_st_aerial_won": 18, "fouls_committed": 72, "big_chances_created": 6,
            "shots_on_target": 14, "errors_before_shot": 5, "gk_crosses_claimed": 3,
            "gk_crosses_total": 8, "gk_box_command_quote": 37.5,
            "ball_recoveries": 60, "turnovers": 55,
            "standard_attack_score": 72.0, "standard_vulnerability_score": 44.0,
        },
    },
}
res_no_tac = calculate_match_tip("1. FC Union Berlin", "Borussia Mönchengladbach", empty_injuries, base_stats)
res_tac = calculate_match_tip("1. FC Union Berlin", "Borussia Mönchengladbach", inj_with_tactics, base_stats)
print(
    f"  Union vs. Gladbach Standard-Bonus: +{res_tac['details']['home_standard_bonus']:.2f} xG "
    f"(Gesamt-xG: {res_tac['details']['lambda_home']:.2f} statt {res_no_tac['details']['lambda_home']:.2f})"
)
assert res_tac["details"]["home_standard_bonus"] >= 0.15, "Hoher Standards-Vorteil muss signifikanten Bonus liefern!"
assert any("Standards-Vorteil" in ins for ins in res_tac["details"]["insights"]), "Standards-Insight muss in der Begründung stehen!"
print("  [OK] Standards-Matchup & Taktik-Bonus funktionieren!\n")

# Test 6: Live-Pipeline End-to-End testen
print("=== TEST 6: Live-Pipeline (OpenLigaDB + LigaInsider Live-Scraping) ===")
live_data = run_kicktipp_live_pipeline()
print(f"  Spieltag: {live_data['matchday_label']}")
print(f"  Analysierte Saisonspiele: {live_data['matches_analyzed']}")
print(f"  Gescrapte LigaInsider-Ausfälle: {live_data['total_injuries_scraped']}")
print(f"  Erkannte Schlüsselspieler-Ausfälle: {live_data['total_key_players_missing']}")
for p in live_data["predictions"][:4]:
    print(f"    {p['home']:28s} vs {p['away']:28s} -> {p['tip']} | {p['analysis'][:110]}...")

# Prüfe explizit, dass Jens Stage bei SV Werder Bremen über Vorjahresdaten als fehlender Schlüsselspieler erkannt wird
bremen_match = next((p for p in live_data["predictions"] if p["home"] == "SV Werder Bremen" or p["away"] == "SV Werder Bremen"), None)
assert bremen_match is not None, "SV Werder Bremen muss im Spielplan enthalten sein!"
bremen_keys = (
    bremen_match["details"]["home_key_missing"]
    if bremen_match["home"] == "SV Werder Bremen"
    else bremen_match["details"]["away_key_missing"]
)
stage_entry = next((kp for kp in bremen_keys if "Stage" in kp["name"]), None)
print("  Bremen fehlende Schlüsselspieler:", [f"{kp['name']} ({kp['key_description']})" for kp in bremen_keys])
assert stage_entry is not None, "FEHLER: Jens Stage muss bei Bremen als fehlender Schlüsselspieler aufgelistet sein!"
assert "25/26" in stage_entry["key_description"] or "24/25" in stage_entry["key_description"], (
    "FEHLER: Jens Stage muss Vorjahres-Statistiken von LigaInsider in seiner Beschreibung enthalten!"
)

assert live_data["matches_analyzed"] > 0, "Es müssen echte bisherige Saisonspiele geladen worden sein!"
assert live_data["total_injuries_scraped"] > 0, "Es müssen echte Verletzungen von LigaInsider geladen worden sein!"
assert len(live_data["predictions"]) == 9, "Es müssen 9 Spieltagspaarungen prognostiziert werden!"
print("\n[OK] Basis-Tests 1-6 erfolgreich bestanden!\n")

# Test 7: Ausreißer-Erkennung (z. B. Paderborn 8:1 Schalke)
print("=== TEST 7: Ausreisser-Erkennung (Outlier Filter) ===")
out_8_1, r_8_1 = detect_match_outlier(8, 1)
out_6_0, _ = detect_match_outlier(6, 0)
out_4_3, _ = detect_match_outlier(4, 3)
out_upset, _ = detect_match_outlier(0, 3, 1.9, 0.8)
out_norm, _ = detect_match_outlier(2, 1)
print(f"  8:1 -> {out_8_1} ({r_8_1})")
print(f"  0:3 (bei xG 1.9:0.8) -> {out_upset} (normale Ueberraschung bleibt lernbar)")
assert out_8_1 is True, "8:1 muss als Ausreisser erkannt werden!"
assert out_6_0 is True, "6:0 muss als Ausreisser erkannt werden!"
assert out_4_3 is True, "4:3 (7 Tore) muss als Ausreisser erkannt werden!"
assert out_upset is False, "Normale Ueberraschung (0:3) darf nicht als Ausreisser verworfen werden!"
assert out_norm is False, "Normales 2:1 darf kein Ausreisser sein!"
print("  [OK] Ausreisser-Erkennung arbeitet praezise!\n")

# Test 8: Ursachen-Diagnose ("Warum weicht mein Tipp so stark vom echten Ergebnis ab?")
print("=== TEST 8: Ursachen-Diagnose fuer starke Abweichung ===")
diag_stats = {k: dict(v) for k, v in base_stats.items()}
diag_stats["FC Bayern München"]["form_score"] = -1.2
diag_stats["FC Augsburg"]["form_score"] = 1.6
pred_diag = calculate_match_tip("FC Bayern München", "FC Augsburg", empty_injuries, diag_stats)
diag_res = diagnose_match_deviation(
    {"md": 6, "home": "FC Bayern München", "away": "FC Augsburg", "home_goals": 0, "away_goals": 2},
    pred_diag,
    diag_stats,
    TEAM_POWER_INDEX,
    _short_team_name,
)
print(f"  Tipp {diag_res['tip']} vs Real {diag_res['actual']} -> stark abweichend: {diag_res['is_strong_deviation']}")
for r_line in diag_res["reasons"]:
    print(f"    - {r_line}")
assert diag_res["is_outlier"] is False
assert diag_res["is_strong_deviation"] is True, "0:2 bei klarem Heim-Tipp muss als starke Abweichung gelten!"
assert len(diag_res["reasons"]) >= 1
assert len(diag_res["cause_tags"]) >= 1
assert bool(diag_res["recommended_action"])
print("  [OK] Ursachen-Diagnose liefert verstaendliche Gruende & Massnahmen!\n")

# Test 9: Selbstlern-Kalibrierung auf synthetischem Datensatz inkl. 8:1 Ausreisser-Schutz
print("=== TEST 9: Selbstlern-Kalibrierung & Ausreisser-Immunitaet ===")
teams_list = list(TEAM_POWER_INDEX.keys())
synthetic_matches = []
# 6 Spieltage mit systematisch torarmen Spielen & Auswaertsstaerke (0:1, 1:1, 0:0, 1:2)
score_pattern = [(0, 1), (1, 1), (0, 0), (1, 2), (1, 0), (0, 1), (1, 1), (0, 2), (1, 1)]
for md in range(1, 7):
    shifted = teams_list[md:] + teams_list[:md]
    for i in range(9):
        h_t = shifted[i]
        a_t = shifted[17 - i]
        g_h, g_a = score_pattern[(i + md) % len(score_pattern)]
        if md == 4 and i == 0:
            # Injiziere extremes 8:1 Ausreisser-Spiel zwischen Paderborn und Schalke
            h_t, a_t, g_h, g_a = "SC Paderborn 07", "FC Schalke 04", 8, 1
        synthetic_matches.append({
            "md": md, "home": h_t, "away": a_t, "home_goals": g_h, "away_goals": g_a,
        })

syn_report = run_self_learning_cycle(
    completed_matches=synthetic_matches,
    calculate_tip_fn=calculate_match_tip,
    default_team_stats_fn=_default_team_season_dict,
    team_power_index=TEAM_POWER_INDEX,
    short_name_fn=_short_team_name,
    current_matchday_label="7. Spieltag",
    persist=False,
    state_path=None,
)
print(
    f"  Status: {syn_report['status']} | Ausreisser ausgeschlossen: {syn_report['outliers_excluded_count']} | "
    f"MAE Basis {syn_report['baseline_summary']['lambda_mae']:.3f} -> Kalibriert {syn_report['calibrated_summary']['lambda_mae']:.3f}"
)
assert any(
    o["home"] == "SC Paderborn 07" and o["away"] == "FC Schalke 04" and o["actual"] == "8:1"
    for o in syn_report["outlier_evals"]
), "Paderborn 8:1 Schalke muss in outlier_evals ausgeschlossen sein!"

learned_cal = syn_report["learned_calibration"]
for p_key, (p_low, p_high) in CALIBRATION_BOUNDS.items():
    assert p_low <= learned_cal[p_key] <= p_high, f"Parameter {p_key}={learned_cal[p_key]} ausserhalb Bounds!"

pb_adj = learned_cal["team_adjustments"].get("SC Paderborn 07", {}).get("attack_adj", 0.0)
assert abs(pb_adj) <= 0.35, f"Paderborn-Adjustment ({pb_adj}) darf nicht durch 8:1 explodieren!"
assert syn_report["calibration_improved"] is True, "Kalibrierung muss bei systematischer Verzerrung greifen!"
assert syn_report["calibrated_summary"]["lambda_mae"] < syn_report["baseline_summary"]["lambda_mae"], (
    "Kalibrierter MAE muss auf Nicht-Ausreissern sinken!"
)
assert learned_cal["goal_scale_factor"] < 1.0 or learned_cal["home_advantage_bonus"] < 0.14
print("  [OK] Selbstlern-Kalibrierung lernt ohne Ausreisser-Verzerrung!\n")

# Test 10: Live-End-to-End Selbstlern-Analyse auf echten LigaInsider-Daten
print("=== TEST 10: Live-Selbstlern-Analyse (LigaInsider) ===")
rep = live_data.get("learning_report", {})
assert rep, "learning_report muss in run_kicktipp_live_pipeline() enthalten sein!"
assert rep.get("matches_evaluated", 0) > 0, "Es muessen reale Spiele evaluiert worden sein!"
print(
    f"  Fenster: {rep.get('eval_window')} | Evaluiert: {rep.get('matches_evaluated')} Spiele | "
    f"Ausreisser ausgeschlossen: {rep.get('outliers_excluded_count')}"
)
print(
    f"  Basis: {rep['baseline_summary']['avg_kt_pts']:.2f} Pkt/Spiel (MAE {rep['baseline_summary']['lambda_mae']:.3f}) | "
    f"Kalibriert: {rep['calibrated_summary']['avg_kt_pts']:.2f} Pkt/Spiel (MAE {rep['calibrated_summary']['lambda_mae']:.3f})"
)
print(f"  Starke Abweichungen analysiert: {len(rep.get('strong_deviations', []))}")
if rep.get("outlier_evals"):
    for oe in rep["outlier_evals"]:
        print(f"  Ausgeschlossener Ausreisser: MD {oe['md']} {oe['home']} {oe['actual']} {oe['away']}")
if rep.get("parameter_changes"):
    print("  Angepasste Parameter:")
    for pc in rep["parameter_changes"]:
        print(f"    - {pc['key']}: {pc['default_value']} -> {pc['learned_value']} ({pc['delta']:+})")

assert os.path.exists(DEFAULT_LEARNING_STATE_FILE), "kicktipp_learning_state.json muss erzeugt worden sein!"
with open(DEFAULT_LEARNING_STATE_FILE, "r", encoding="utf-8") as f:
    saved_state = json.load(f)
assert "active_calibration" in saved_state and "learning_history" in saved_state

print("\n[OK] Alle 10 KickTipp- und Selbstlern-Tests erfolgreich bestanden!")
