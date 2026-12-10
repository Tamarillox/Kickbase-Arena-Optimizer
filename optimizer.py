"""
optimizer.py – ILP-basierte Aufstellungs-Optimierung für Kickbase Arena
"""

import pandas as pd
from pulp import (
    LpMaximize,
    LpProblem,
    LpVariable,
    lpSum,
    LpStatus,
    PULP_CBC_CMD,
)

try:
    from matchup_engine import detect_lineup_conflicts
except ImportError:
    def detect_lineup_conflicts(lineup_df: pd.DataFrame) -> list[dict]:
        return []

VALID_FORMATIONS: dict[str, dict[int, int]] = {
    "3-4-3": {1: 1, 2: 3, 3: 4, 4: 3},
    "3-5-2": {1: 1, 2: 3, 3: 5, 4: 2},
    "4-3-3": {1: 1, 2: 4, 3: 3, 4: 3},
    "4-4-2": {1: 1, 2: 4, 3: 4, 4: 2},
    "4-5-1": {1: 1, 2: 4, 3: 5, 4: 1},
    "5-3-2": {1: 1, 2: 5, 3: 3, 4: 2},
    "5-4-1": {1: 1, 2: 5, 3: 4, 4: 1},
}


def get_valid_formations() -> dict[str, dict[int, int]]:
    return VALID_FORMATIONS.copy()


class OptimizationError(Exception):
    pass


def _solve_for_formation(
    players: pd.DataFrame,
    budget: float,
    formation: dict[int, int],
    formation_name: str,
    included_indices: list[int] | None = None,
    avoid_conflicts: bool = True,
    hard_tw_st: bool = True,
    score_column: str = "opt_score",
) -> tuple[float, list[int], int] | None:
    n = len(players)
    if n < 11:
        return None

    included_indices = included_indices or []
    included_set = set(included_indices)

    # Vorab-Check: Gibt es überhaupt genug Spieler auf jeder Position für diese Formation?
    positions_available = players["position"].value_counts().to_dict()
    for pos, required_count in formation.items():
        if positions_available.get(pos, 0) < required_count:
            return None  # Formation mangels Spielern nicht lösbar

    # Vorab-Check: Überschreiten die gehaltenen Spieler bereits die Positions-Limits dieser Formation?
    if included_indices:
        inc_positions = players.iloc[included_indices]["position"].value_counts().to_dict()
        for pos, inc_count in inc_positions.items():
            if inc_count > formation.get(pos, 0):
                return None

    prob = LpProblem(f"Kickbase_Arena_{formation_name}", LpMaximize)

    x = [LpVariable(f"x_{i}", cat="Binary") for i in range(n)]
    c = [LpVariable(f"c_{i}", cat="Binary") for i in range(n)]

    score_col = score_column if score_column in players.columns else "xp"
    score_values = players[score_col].astype(float).values
    market_values = players["market_value"].astype(float).values
    positions = players["position"].astype(int).values
    teams = players["team"].astype(str).values

    # Basis-Zielfunktion: Summe Score/xP + Kapitän-Bonus
    obj_expr = lpSum(score_values[i] * x[i] + score_values[i] * c[i] for i in range(n))
    penalty_expr = 0

    # Gegner-Konflikte innerhalb derselben Begegnung vermeiden / bestrafen
    if avoid_conflicts and "opponent" in players.columns:
        team_col = "team_canonical" if "team_canonical" in players.columns else "team"
        canon_teams = players[team_col].astype(str).str.strip().values
        opponents = players["opponent"].astype(str).str.strip().values

        team_pos_indices: dict[tuple[str, int], list[int]] = {}
        team_opponent: dict[str, str] = {}

        for i in range(n):
            t_i = canon_teams[i]
            opp_i = opponents[i]
            p_i = int(positions[i])
            team_pos_indices.setdefault((t_i, p_i), []).append(i)
            if t_i and opp_i and opp_i.lower() not in ("nan", "none", "") and t_i != opp_i:
                team_opponent.setdefault(t_i, opp_i)

        for pair_idx, (team_a, team_b) in enumerate(sorted(team_opponent.items())):
            tw_A = team_pos_indices.get((team_a, 1), [])
            abw_A = team_pos_indices.get((team_a, 2), [])
            mit_B = team_pos_indices.get((team_b, 3), [])
            st_B = team_pos_indices.get((team_b, 4), [])

            # 1. Torwart (A) vs. gegn. Stürmer (B): härtestmöglicher Konflikt
            if tw_A and st_B:
                sum_tw_A = lpSum(x[i] for i in tw_A)
                tw_pinned = any(i in included_set for i in tw_A)
                if hard_tw_st:
                    for j in st_B:
                        if not (tw_pinned and j in included_set):
                            prob += sum_tw_A + x[j] <= 1
                else:
                    conf_tw_st = LpVariable(f"conf_tw_st_{pair_idx}", lowBound=0)
                    prob += conf_tw_st >= lpSum(x[j] for j in st_B) - 3 * (1 - sum_tw_A)
                    penalty_expr += 35.0 * conf_tw_st

            # 2. Torwart (A) vs. gegn. Mittelfeld (B): spürbare Abwertung
            if tw_A and mit_B:
                sum_tw_A = lpSum(x[i] for i in tw_A)
                conf_tw_mit = LpVariable(f"conf_tw_mit_{pair_idx}", lowBound=0)
                prob += conf_tw_mit >= lpSum(x[j] for j in mit_B) - 5 * (1 - sum_tw_A)
                penalty_expr += 12.0 * conf_tw_mit

            # 3. Abwehr (A) vs. gegn. Stürmer (B) / Mittelfeld (B)
            if abw_A and (st_B or mit_B):
                has_def_A = LpVariable(f"has_def_{pair_idx}", cat="Binary")
                for i in abw_A:
                    prob += has_def_A >= x[i]
                prob += has_def_A <= lpSum(x[i] for i in abw_A)

                if st_B:
                    has_st_B = LpVariable(f"has_st_{pair_idx}", cat="Binary")
                    for j in st_B:
                        prob += has_st_B >= x[j]
                    prob += has_st_B <= lpSum(x[j] for j in st_B)

                    both_def_st = LpVariable(f"both_def_st_{pair_idx}", cat="Binary")
                    prob += both_def_st >= has_def_A + has_st_B - 1
                    extra_def_st = LpVariable(f"extra_def_st_{pair_idx}", lowBound=0)
                    prob += extra_def_st >= (
                        lpSum(x[i] for i in abw_A)
                        + lpSum(x[j] for j in st_B)
                        - 2
                        - 6 * (1 - both_def_st)
                    )
                    penalty_expr += 8.0 * both_def_st + 4.0 * extra_def_st

                if mit_B:
                    has_mit_B = LpVariable(f"has_mit_{pair_idx}", cat="Binary")
                    for j in mit_B:
                        prob += has_mit_B >= x[j]
                    prob += has_mit_B <= lpSum(x[j] for j in mit_B)

                    both_def_mit = LpVariable(f"both_def_mit_{pair_idx}", cat="Binary")
                    prob += both_def_mit >= has_def_A + has_mit_B - 1
                    penalty_expr += 3.5 * both_def_mit

    prob += obj_expr - penalty_expr

    # Constraints
    prob += lpSum(x[i] for i in range(n)) == 11
    prob += lpSum(market_values[i] * x[i] for i in range(n)) <= budget

    # Gehaltene / Fixierte Spieler müssen aufgestellt werden
    for idx in included_indices:
        prob += x[idx] == 1

    # Max. 3 Spieler pro Verein
    for team in set(teams):
        team_indices = [i for i in range(n) if teams[i] == team]
        if team_indices:
            prob += lpSum(x[i] for i in team_indices) <= 3

    # Exakt 1 Kapitän (der auch aufgestellt sein muss)
    prob += lpSum(c[i] for i in range(n)) == 1
    for i in range(n):
        prob += c[i] <= x[i]

    # Formationseinschränkungen
    for pos, count in formation.items():
        pos_indices = [i for i in range(n) if positions[i] == pos]
        prob += lpSum(x[i] for i in pos_indices) == count

    solver = PULP_CBC_CMD(msg=False, timeLimit=15)
    prob.solve(solver)

    if LpStatus[prob.status] != "Optimal":
        return None

    selected = [i for i in range(n) if x[i].varValue and x[i].varValue > 0.5]
    captain = next((i for i in range(n) if c[i].varValue and c[i].varValue > 0.5), selected[0])
    obj_value = prob.objective.value() if prob.objective.value() else 0.0

    return (obj_value, selected, captain)


def optimize_lineup(
    players: pd.DataFrame,
    budget: float = 150_000_000,
    formation: str = "auto",
    excluded_player_ids: list[str] | None = None,
    included_player_ids: list[str] | None = None,
    avoid_conflicts: bool = True,
    score_column: str = "opt_score",
) -> dict:
    if players.empty:
        raise OptimizationError("Keine Spieler für die Optimierung verfügbar.")

    df = players.copy()
    df["id"] = df["id"].astype(str).str.strip()

    included = {str(pid).strip() for pid in (included_player_ids or []) if str(pid).strip()}
    blocked = {str(pid).strip() for pid in (excluded_player_ids or []) if str(pid).strip()} - included

    if blocked:
        df = df[~df["id"].isin(blocked)].copy()

    df = df.reset_index(drop=True)

    if len(df) < 11:
        raise OptimizationError("Zu viele Spieler gesperrt. Mindestens 11 Spieler erforderlich.")

    # Gehaltene Spieler validieren
    included_indices: list[int] = []
    if included:
        inc_mask = df["id"].isin(included)
        inc_df = df[inc_mask]
        if len(inc_df) > 11:
            raise OptimizationError(
                f"Es sind {len(inc_df)} Spieler als 'gehalten' markiert – maximal 11 sind möglich."
            )
        inc_mv = float(inc_df["market_value"].sum())
        if inc_mv > budget:
            raise OptimizationError(
                f"Die gehaltenen Spieler kosten bereits {inc_mv / 1_000_000:.1f} Mio. € "
                f"und überschreiten das Budget ({budget / 1_000_000:.1f} Mio. €)."
            )
        club_counts = inc_df["team"].value_counts()
        if not club_counts.empty and club_counts.iloc[0] > 3:
            bad_club = club_counts.index[0]
            raise OptimizationError(
                f"Maximal 3 Spieler pro Verein erlaubt! Du hältst aktuell {club_counts.iloc[0]} Spieler von {bad_club}."
            )
        included_indices = inc_df.index.tolist()

    formations_to_try = VALID_FORMATIONS if formation == "auto" else {formation: VALID_FORMATIONS[formation]}

    best_result = None
    best_formation_name = None
    best_obj = -float("inf")
    formation_scores = {}

    for fname, fconfig in formations_to_try.items():
        result = _solve_for_formation(
            df,
            budget,
            fconfig,
            fname,
            included_indices=included_indices,
            avoid_conflicts=avoid_conflicts,
            hard_tw_st=True,
            score_column=score_column,
        )
        if result:
            formation_scores[fname] = round(result[0], 1)
            if result[0] > best_obj:
                best_obj = result[0]
                best_result = result
                best_formation_name = fname

    # Fallback: Wenn harter TW-vs-ST-Constraint mangels Auswahl/Budget keine Lösung zulässt,
    # löse mit starker weicher Strafe (-35 Pkt) statt hartem Verbot
    if best_result is None and avoid_conflicts:
        for fname, fconfig in formations_to_try.items():
            result = _solve_for_formation(
                df,
                budget,
                fconfig,
                fname,
                included_indices=included_indices,
                avoid_conflicts=True,
                hard_tw_st=False,
                score_column=score_column,
            )
            if result:
                formation_scores[fname] = round(result[0], 1)
                if result[0] > best_obj:
                    best_obj = result[0]
                    best_result = result
                    best_formation_name = fname

    if best_result is None:
        if included:
            raise OptimizationError(
                "Keine gültige Aufstellung mit den gehaltenen Spielern gefunden. "
                "Prüfe das Restbudget, die Formation (Tipp: 'auto' wählen) oder löse einzelne gehaltene/gesperrte Spieler."
            )
        raise OptimizationError(
            "Keine gültige Aufstellung gefunden. Bitte prüfe das Budget oder hebe einige Spielersperren auf."
        )

    obj_value, selected_indices, captain_idx = best_result
    lineup_df = df.iloc[selected_indices].copy()
    lineup_df["is_captain"] = lineup_df.index == captain_idx
    lineup_df["is_pinned"] = lineup_df["id"].isin(included)
    lineup_df = lineup_df.sort_values("position").reset_index(drop=True)

    total_mv = lineup_df["market_value"].sum()
    captain_row = df.iloc[captain_idx]
    total_xp = float(lineup_df["xp"].sum() + captain_row["xp"])
    if "base_xp" in lineup_df.columns:
        total_base_xp = float(lineup_df["base_xp"].sum() + captain_row["base_xp"])
    else:
        total_base_xp = total_xp
    avg_ranking_score = (
        round(float(lineup_df["ranking_score"].mean()), 1)
        if "ranking_score" in lineup_df.columns
        else 0.0
    )
    matchup_conflicts = detect_lineup_conflicts(lineup_df)
    conflict_penalty = round(sum(float(c.get("penalty", 0.0)) for c in matchup_conflicts), 1)

    return {
        "lineup": lineup_df,
        "captain_id": str(captain_row.get("id", "")),
        "captain_name": captain_row["name"],
        "formation": best_formation_name,
        "total_xp": round(total_xp, 2),
        "total_base_xp": round(total_base_xp, 2),
        "avg_ranking_score": avg_ranking_score,
        "matchup_conflicts": matchup_conflicts,
        "conflict_penalty": conflict_penalty,
        "total_market_value": float(total_mv),
        "budget_remaining": float(budget - total_mv),
        "all_formation_scores": formation_scores,
    }


def evaluate_manual_lineup(
    players: pd.DataFrame,
    selected_player_ids: list[str],
    budget: float = 150_000_000,
    captain_id: str | None = None,
    pinned_player_ids: list[str] | None = None,
) -> dict:
    """
    Erstellt ein Aufstellungs-Ergebnis direkt aus 11 manuell ausgewählten Spielern.
    """
    if players.empty:
        raise OptimizationError("Keine Spielerdaten vorhanden.")

    df = players.copy()
    df["id"] = df["id"].astype(str).str.strip()
    if "xp" not in df.columns:
        pts_col = "median_points" if "median_points" in df.columns else "average_points"
        df["xp"] = df.get(pts_col, 0.0) * df.get("p_start", 1.0)

    sel_ids = [str(pid).strip() for pid in selected_player_ids if str(pid).strip()]
    lineup_df = df[df["id"].isin(set(sel_ids))].copy()
    lineup_df = lineup_df.drop_duplicates(subset=["id"]).reset_index(drop=True)

    if len(lineup_df) != 11:
        raise OptimizationError(
            f"Eine manuelle Aufstellung benötigt genau 11 Spieler (aktuell ausgewählt: {len(lineup_df)}). "
            f"Tipp: Nutze 'Gewählte Spieler halten & Rest optimal auffüllen', wenn du weniger als 11 Spieler vorgibst!"
        )

    pos_counts = lineup_df["position"].value_counts().to_dict()
    n_tw = pos_counts.get(1, 0)
    n_abw = pos_counts.get(2, 0)
    n_mit = pos_counts.get(3, 0)
    n_st = pos_counts.get(4, 0)

    if n_tw != 1:
        raise OptimizationError(f"Die Aufstellung muss genau 1 Torwart enthalten (aktuell: {n_tw}).")

    formation_str = f"{n_abw}-{n_mit}-{n_st}"
    if formation_str not in VALID_FORMATIONS:
        valid_str = ", ".join(VALID_FORMATIONS.keys())
        raise OptimizationError(
            f"Ungültige Formation {formation_str} ({n_tw} TW, {n_abw} ABW, {n_mit} MIT, {n_st} ST). "
            f"Erlaubte Formationen: {valid_str}."
        )

    club_counts = lineup_df["team"].value_counts()
    if not club_counts.empty and club_counts.iloc[0] > 3:
        bad_club = club_counts.index[0]
        raise OptimizationError(
            f"Maximal 3 Spieler pro Verein erlaubt! Du hast {club_counts.iloc[0]} Spieler von {bad_club} gewählt."
        )

    total_mv = float(lineup_df["market_value"].sum())
    if total_mv > budget:
        raise OptimizationError(
            f"Deine manuelle Aufstellung kostet {total_mv / 1_000_000:.1f} Mio. € "
            f"und überschreitet das Budget von {budget / 1_000_000:.1f} Mio. €."
        )

    # Kapitän bestimmen (manuell gewählt oder bester xP-Spieler)
    cap_id_clean = str(captain_id).strip() if captain_id else ""
    if cap_id_clean and cap_id_clean in set(lineup_df["id"]):
        cap_idx = lineup_df[lineup_df["id"] == cap_id_clean].index[0]
    else:
        cap_idx = lineup_df["xp"].idxmax()

    pinned_set = {str(pid).strip() for pid in (pinned_player_ids or sel_ids)}
    lineup_df["is_captain"] = lineup_df.index == cap_idx
    lineup_df["is_pinned"] = lineup_df["id"].isin(pinned_set)
    captain_row = lineup_df.loc[cap_idx]
    total_xp = float(lineup_df["xp"].sum() + captain_row["xp"])
    if "base_xp" in lineup_df.columns:
        total_base_xp = float(lineup_df["base_xp"].sum() + captain_row["base_xp"])
    else:
        total_base_xp = total_xp
    avg_ranking_score = (
        round(float(lineup_df["ranking_score"].mean()), 1)
        if "ranking_score" in lineup_df.columns
        else 0.0
    )
    matchup_conflicts = detect_lineup_conflicts(lineup_df)
    conflict_penalty = round(sum(float(c.get("penalty", 0.0)) for c in matchup_conflicts), 1)

    lineup_df = lineup_df.sort_values("position").reset_index(drop=True)

    return {
        "lineup": lineup_df,
        "captain_id": str(captain_row.get("id", "")),
        "captain_name": captain_row["name"],
        "formation": formation_str,
        "total_xp": round(total_xp, 2),
        "total_base_xp": round(total_base_xp, 2),
        "avg_ranking_score": avg_ranking_score,
        "matchup_conflicts": matchup_conflicts,
        "conflict_penalty": conflict_penalty,
        "total_market_value": total_mv,
        "budget_remaining": float(budget - total_mv),
        "all_formation_scores": {formation_str: round(total_xp, 1)},
    }