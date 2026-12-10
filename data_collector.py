"""
data_collector.py – Kickbase API & LigaInsider Scraping Pipeline

Verantwortlich für:
- Kickbase Login & Spieler-Abruf
- LigaInsider Scraping via Cloudscraper
- Fuzzy-Matching beider Datenquellen
- Strenge xP-Berechnung (nur verifizierte Starter)
"""

import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
import requests
from requests.adapters import HTTPAdapter
import pandas as pd
from bs4 import BeautifulSoup
from rapidfuzz import fuzz, process
import cloudscraper
from dotenv import load_dotenv

from matchup_engine import (
    fetch_matchup_and_dvp_data,
    apply_matchup_ranking,
    recalculate_ranking_scores,
    match_team_name,
)

load_dotenv()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
KICKBASE_API_BASE = "https://api.kickbase.com/v4"
LIGAINSIDER_URL = "https://www.ligainsider.de/bundesliga/voraussichtliche-aufstellung/"
POSITION_MAP = {1: "TW", 2: "ABW", 3: "MIT", 4: "ST"}

HEADERS_API = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json",
}


# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------
class KickbaseAPIError(Exception):
    """Fehler bei der Kommunikation mit der Kickbase API."""
    pass


class LigaInsiderError(Exception):
    """Fehler beim Auslesen von LigaInsider."""
    pass


# ---------------------------------------------------------------------------
# Kickbase API
# ---------------------------------------------------------------------------
def kickbase_login(email: str, password: str) -> dict:
    url = f"{KICKBASE_API_BASE}/user/login"
    payload = {"em": email, "pass": password, "loy": False, "rep": {}}

    try:
        resp = requests.post(url, json=payload, headers=HEADERS_API, timeout=15)
    except requests.RequestException as exc:
        raise KickbaseAPIError(f"Netzwerkfehler beim Login: {exc}") from exc

    if resp.status_code != 200:
        raise KickbaseAPIError(
            f"Login fehlgeschlagen (HTTP {resp.status_code}). Bitte E-Mail und Passwort prüfen."
        )

    data = resp.json()
    token = data.get("tkn") or data.get("token") or data.get("accessToken")
    if not token:
        raise KickbaseAPIError("Kein Auth-Token in der API-Antwort gefunden.")

    leagues = data.get("srvl", data.get("leagues", data.get("lg", [])))
    return {"token": token, "leagues": leagues}


def _get_auth_headers(token: str) -> dict:
    return {**HEADERS_API, "Authorization": f"Bearer {token}"}


def _parse_player_v4(p: dict, fallback_team: str = "", team_map: dict[str, str] | None = None) -> dict:
    name = p.get("n", "") or p.get("pn", "") or p.get("name", "")
    if not name:
        fn = p.get("fn", "") or p.get("firstName", "")
        ln = p.get("ln", "") or p.get("lastName", "")
        name = f"{fn} {ln}".strip()

    # Marktwert aus allen möglichen Kickbase-Feldern auslesen
    raw_mv = (
        p.get("marketValue")
        or p.get("mv")
        or p.get("price")
        or p.get("m")
        or p.get("market_value")
        or 0
    )

    # Position sicherstellen (1=TW, 2=ABW, 3=MIT, 4=ST)
    raw_pos = p.get("pos") or p.get("position") or p.get("p") or 1

    # Durchschnitts- und Gesamtpunkte
    raw_ap = p.get("ap") or p.get("averagePoints") or p.get("avgPoints") or p.get("points") or 0
    raw_tp = p.get("tp") or p.get("totalPoints") or 0

    # Status (0/fit, 1/verletzt, 2/gesperrt)
    raw_st = p.get("st", 0)
    if isinstance(raw_st, int):
        status = {0: "fit", 1: "verletzt", 2: "gesperrt"}.get(raw_st, "fit")
    elif isinstance(raw_st, str):
        status = raw_st.lower()
    else:
        status = "fit"

    tid_str = str(p.get("tid", "")).strip()
    team_name = p.get("tn", "") or fallback_team
    if not team_name and team_map and tid_str in team_map:
        team_name = team_map[tid_str]
    if not team_name:
        team_name = tid_str

    return {
        "id": str(p.get("i", p.get("pi", p.get("id", "")))).strip(),
        "tid": tid_str,
        "name": name,
        "team": team_name,
        "position": int(raw_pos),
        "market_value": float(raw_mv),
        "average_points": float(raw_ap),
        "total_points": float(raw_tp),
        "status": status,
    }


_NON_BUNDESLIGA_MARKERS = (
    "mls",
    "playoffs",
    "2. bundesliga",
    "2.bl",
    "2-bundesliga",
    "laliga",
    "la liga",
    "premier league",
    "serie a",
    "ligue 1",
    "champions league",
    "europa league",
    "conference league",
    "frauen",
    "women",
    "dfb",
    "pokal",
    "wm ",
    "em ",
    "world cup",
    "euro ",
)


def _rank_challenge_candidates(raw_entries: list[tuple[dict, str]]) -> list[dict]:
    """
    Führt Challenge-Metadaten über alle Endpunkte zusammen, filtert Nicht-1.-Bundesliga-Challenges
    strikt heraus und sortiert nach Relevanz für die aktive 1. Bundesliga Matchday Challenge.
    """
    merged: dict[str, dict] = {}
    preferred_lock_sources = {"selection", "my", "lobby_live", "lobby_overview"}

    for item, source_tag in raw_entries:
        if not isinstance(item, dict):
            continue
        ch_id = str(item.get("ch", item.get("i", item.get("id", "")))).strip()
        if not ch_id:
            continue

        league_id = str(item.get("li", "")).strip()
        name = str(item.get("n", item.get("chn", ""))).strip()
        cpi = str(item.get("cpi", "")).strip()
        if source_tag == "explore_bl1" and not cpi:
            cpi = "1"
        cht = item.get("cht", item.get("t", 0))
        has_il = "il" in item
        is_locked = bool(item.get("il", False))

        entry = merged.get(ch_id)
        if entry is None:
            merged[ch_id] = {
                "id": ch_id,
                "league_id": league_id,
                "name": name,
                "cpi": cpi,
                "cht": cht,
                "is_locked": is_locked,
                "lock_priority": 1 if (has_il and source_tag in preferred_lock_sources) else (0 if has_il else -1),
                "sources": {source_tag},
            }
        else:
            entry["sources"].add(source_tag)
            if not entry["league_id"] and league_id:
                entry["league_id"] = league_id
            if not entry["name"] and name:
                entry["name"] = name
            if not entry["cpi"] and cpi:
                entry["cpi"] = cpi
            if not entry["cht"] and cht:
                entry["cht"] = cht
            if has_il:
                prio = 1 if source_tag in preferred_lock_sources else 0
                if prio >= entry["lock_priority"]:
                    entry["is_locked"] = is_locked
                    entry["lock_priority"] = prio

    valid_candidates: list[dict] = []
    for entry in merged.values():
        cpi = entry["cpi"]
        cname = entry["name"].lower()

        # Pass 2: Harter Filter gegen Nicht-1.-Bundesliga-Challenges (z. B. MLS, 2. BL, LaLiga)
        if cpi and cpi != "1":
            continue
        if "1. bundesliga" not in cname and any(marker in cname for marker in _NON_BUNDESLIGA_MARKERS):
            continue

        # Pass 3: Bewertung der verbleibenden 1.-Bundesliga-Kandidaten
        cht = entry["cht"]
        sources = entry["sources"]
        score = 0
        if cpi == "1":
            score += 100
        if "bundesliga" in cname and "2." not in cname and "2-" not in cname:
            score += 40
        if cht == 2:
            score += 40
        if "matchday" in cname and "perfect" not in cname:
            score += 25
        if "perfect" in cname or cht == 5:
            score -= 40
        if not entry["is_locked"]:
            score += 20
        if "selection" in sources or "my" in sources:
            score += 20
        if "explore_bl1" in sources:
            score += 10
        if entry["league_id"]:
            score += 5

        valid_candidates.append({
            "id": entry["id"],
            "league_id": entry["league_id"],
            "name": entry["name"],
            "cpi": cpi,
            "cht": cht,
            "is_locked": entry["is_locked"],
            "score": score,
        })

    return sorted(valid_candidates, key=lambda c: c["score"], reverse=True)


def _get_active_challenges(auth_headers: dict) -> list[dict]:
    """
    Ermittelt aktive Kickbase Arena / Challenge Metadaten (bevorzugt offene 1. Bundesliga Matchday Challenge).
    """
    endpoints = [
        ("selection", f"{KICKBASE_API_BASE}/challenges/selection"),
        ("lobby_overview", f"{KICKBASE_API_BASE}/challenges/lobby/overview"),
        ("lobby_live", f"{KICKBASE_API_BASE}/challenges/lobby/overview/live"),
        ("explore_bl1", f"{KICKBASE_API_BASE}/challenges/lobby/explore/1"),
        ("overview", f"{KICKBASE_API_BASE}/challenges/overview"),
        ("recommended", f"{KICKBASE_API_BASE}/challenges/recommended"),
        ("explore", f"{KICKBASE_API_BASE}/challenges/lobby/explore"),
    ]

    raw_entries: list[tuple[dict, str]] = []
    session = requests.Session()
    session.headers.update(auth_headers)
    try:
        for ep_tag, url in endpoints:
            try:
                resp = session.get(url, timeout=10)
                if resp.status_code != 200:
                    continue
                data = resp.json()
                for key in ("it", "my", "exp", "spo", "chl"):
                    val = data.get(key)
                    if isinstance(val, list):
                        tag = "my" if key == "my" else ep_tag
                        for item in val:
                            if isinstance(item, dict):
                                raw_entries.append((item, tag))
                if isinstance(data.get("sch"), dict):
                    raw_entries.append((data["sch"], ep_tag))
            except requests.RequestException:
                continue
    finally:
        session.close()

    return _rank_challenge_candidates(raw_entries)


def _get_active_challenge_ids(auth_headers: dict) -> list[str]:
    """Kompatibilitäts-Wrapper: liefert nur die sortierten Challenge-IDs."""
    return [c["id"] for c in _get_active_challenges(auth_headers)]


def _extract_player_list_from_payload(data: dict) -> list[dict]:
    """Extrahiert Spieler-Dicts aus verschiedenen Challenge-Response-Strukturen."""
    if not isinstance(data, dict):
        return []
    for key in ("it", "lp", "usfp", "pl", "players"):
        val = data.get(key)
        if isinstance(val, list) and val:
            # Prüfen ob es wirklich Spieler-Objekte sind (haben pi/i und mv/pos/n/pn)
            first = val[0]
            if isinstance(first, dict) and any(k in first for k in ("mv", "pos", "pi", "pn")):
                return val
    return []


def _fetch_selection_players(
    session: requests.Session,
    url_selection: str,
    team_map: dict[str, str],
    arena_players: dict[str, dict],
    rep_by_pos: dict[int, tuple[str, float]],
    max_rep_id: str | None,
) -> None:
    """
    Lädt alle wählbaren Spieler über einen /lineup/selection-Endpoint
    über alle Positionen und alle Ersatz-Varianten (ohne vorzeitigen Abbruch).
    """
    for pos in (1, 2, 3, 4):
        param_variants = [{"position": str(pos)}]
        pos_rep = rep_by_pos.get(pos)
        pos_rep_id = pos_rep[0] if pos_rep else None
        if pos_rep_id:
            param_variants.append({"position": str(pos), "playerToBeReplacedById": str(pos_rep_id)})
        if max_rep_id and max_rep_id != pos_rep_id:
            param_variants.append({"position": str(pos), "playerToBeReplacedById": str(max_rep_id)})

        for base_params in param_variants:
            start = 0
            page_size = 250
            while start <= 1000:
                params = {**base_params, "start": str(start), "max": str(page_size)}
                try:
                    resp = session.get(url_selection, params=params, timeout=12)
                    if resp.status_code != 200:
                        break
                    items = _extract_player_list_from_payload(resp.json())
                    if not items:
                        break

                    new_count = 0
                    for raw_p in items:
                        parsed = _parse_player_v4(raw_p, team_map=team_map)
                        pid = parsed["id"]
                        if pid and parsed["market_value"] > 0:
                            if pid not in arena_players:
                                new_count += 1
                            arena_players[pid] = parsed

                    if new_count == 0:
                        break
                    start += len(items)
                except requests.RequestException:
                    break


def _fetch_arena_players_for_challenge(
    auth_headers: dict,
    challenge_id: str,
    team_map: dict[str, str],
    challenge_league_id: str = "",
) -> tuple[dict[str, dict], dict]:
    """
    Lädt alle Spieler und deren spezifische Arena-Marktwerte für eine Challenge-ID
    über /v4/challenges/{challengeId}/lineup/overview & /selection sowie ggf. /v4/leagues/{li}/...
    """
    arena_players: dict[str, dict] = {}
    rep_by_pos: dict[int, tuple[str, float]] = {}
    max_rep_id: str | None = None
    max_rep_mv = -1.0
    resolved_league_id = str(challenge_league_id or "").strip()
    resolved_cpi = ""
    resolved_name = ""

    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=12, pool_maxsize=12)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(auth_headers)

    def _fetch_profile_meta() -> tuple[str, str]:
        nonlocal resolved_cpi, resolved_name
        try:
            resp_prof = session.get(f"{KICKBASE_API_BASE}/challenges/{challenge_id}/profile", timeout=10)
            if resp_prof.status_code == 200:
                prof = resp_prof.json()
                if isinstance(prof, dict):
                    p_cpi = str(prof.get("cpi", "")).strip()
                    p_name = str(prof.get("n", "")).strip()
                    if p_cpi and not resolved_cpi:
                        resolved_cpi = p_cpi
                    if p_name and not resolved_name:
                        resolved_name = p_name
                    return p_cpi, p_name
        except requests.RequestException:
            pass
        return "", ""

    def _ingest_overview(ov_data: dict) -> bool:
        nonlocal resolved_league_id, resolved_cpi, max_rep_id, max_rep_mv
        if not isinstance(ov_data, dict):
            return True
        ov_cpi = str(ov_data.get("cpi", "")).strip()
        if ov_cpi:
            if ov_cpi != "1":
                resolved_cpi = ov_cpi
                return False
            if not resolved_cpi:
                resolved_cpi = ov_cpi
        li_val = str(ov_data.get("li", "")).strip()
        if li_val and not resolved_league_id:
            resolved_league_id = li_val
        for raw_p in _extract_player_list_from_payload(ov_data):
            parsed = _parse_player_v4(raw_p, team_map=team_map)
            pid = parsed["id"]
            if not pid:
                continue
            if parsed["market_value"] > 0 or pid not in arena_players:
                arena_players[pid] = parsed
            pos = parsed.get("position", 0)
            mv = float(parsed.get("market_value", 0.0))
            if pos in (1, 2, 3, 4):
                cur = rep_by_pos.get(pos)
                if cur is None or mv > cur[1]:
                    rep_by_pos[pos] = (pid, mv)
            if mv > max_rep_mv:
                max_rep_mv = mv
                max_rep_id = pid
        return True

    try:
        # 1. Lineup-Overview abrufen & prüfen, ob es wirklich 1. Bundesliga (cpi == "1") ist
        url_overview = f"{KICKBASE_API_BASE}/challenges/{challenge_id}/lineup/overview"
        try:
            resp = session.get(url_overview, timeout=12)
            if resp.status_code in (400, 403, 404):
                p_cpi, p_name = _fetch_profile_meta()
                if (p_cpi and p_cpi != "1") or (
                    p_name and "1. bundesliga" not in p_name.lower() and any(m in p_name.lower() for m in _NON_BUNDESLIGA_MARKERS)
                ):
                    return {}, {
                        "challenge_id": challenge_id,
                        "challenge_league_id": "",
                        "cpi": p_cpi or resolved_cpi,
                        "challenge_name": p_name or resolved_name,
                        "rejected": True,
                    }
                try:
                    session.post(f"{KICKBASE_API_BASE}/challenges/{challenge_id}/join", timeout=10)
                    session.post(f"{KICKBASE_API_BASE}/challenges/join", json={"ch": str(challenge_id)}, timeout=10)
                    resp = session.get(url_overview, timeout=12)
                except requests.RequestException:
                    pass
            if resp.status_code == 200:
                if not _ingest_overview(resp.json()):
                    return {}, {
                        "challenge_id": challenge_id,
                        "challenge_league_id": "",
                        "cpi": resolved_cpi,
                        "challenge_name": resolved_name,
                        "rejected": True,
                    }
        except requests.RequestException:
            pass

        if not resolved_name or not resolved_cpi:
            p_cpi, p_name = _fetch_profile_meta()
            if (p_cpi and p_cpi != "1") or (
                p_name and "1. bundesliga" not in p_name.lower() and any(m in p_name.lower() for m in _NON_BUNDESLIGA_MARKERS)
            ):
                return {}, {
                    "challenge_id": challenge_id,
                    "challenge_league_id": "",
                    "cpi": p_cpi or resolved_cpi,
                    "challenge_name": p_name or resolved_name,
                    "rejected": True,
                }

        if resolved_league_id and not arena_players:
            try:
                resp_li = session.get(f"{KICKBASE_API_BASE}/leagues/{resolved_league_id}/lineup/overview", timeout=12)
                if resp_li.status_code == 200:
                    if not _ingest_overview(resp_li.json()):
                        return {}, {
                            "challenge_id": challenge_id,
                            "challenge_league_id": "",
                            "cpi": resolved_cpi,
                            "challenge_name": resolved_name,
                            "rejected": True,
                        }
            except requests.RequestException:
                pass

        # 2. Alle wählbaren Challenge-Spieler über /challenges/{id}/lineup/selection abrufen
        url_selection = f"{KICKBASE_API_BASE}/challenges/{challenge_id}/lineup/selection"
        _fetch_selection_players(session, url_selection, team_map, arena_players, rep_by_pos, max_rep_id)

        # 3. Falls noch nicht vollständig (< 250 Spieler), über Challenge-Liga-Selection nachladen
        if resolved_league_id and len(arena_players) < 250:
            url_league_sel = f"{KICKBASE_API_BASE}/leagues/{resolved_league_id}/lineup/selection"
            _fetch_selection_players(session, url_league_sel, team_map, arena_players, rep_by_pos, max_rep_id)

        # 4. Fallback: unpositionierte Abfrage auf /lineup/selection, falls noch fast leer
        if len(arena_players) < 20:
            for extra_params in ({"start": "0", "max": "500"}, {}):
                try:
                    resp = session.get(url_selection, params=extra_params, timeout=12)
                    if resp.status_code == 200:
                        for raw_p in _extract_player_list_from_payload(resp.json()):
                            parsed = _parse_player_v4(raw_p, team_map=team_map)
                            if parsed["id"] and parsed["market_value"] > 0:
                                arena_players[parsed["id"]] = parsed
                except requests.RequestException:
                    continue
    finally:
        session.close()

    return arena_players, {
        "challenge_id": challenge_id,
        "challenge_league_id": resolved_league_id,
        "cpi": resolved_cpi,
        "challenge_name": resolved_name,
        "rejected": False,
    }


def _extract_challenge_value(payload: dict) -> float | None:
    """Liest den offiziellen Arena/Challenge-Marktwert (`cv`) aus einer Player-Detail-Antwort."""
    if not isinstance(payload, dict):
        return None
    raw_cv = payload.get("cv")
    if isinstance(raw_cv, (int, float)) and raw_cv > 0:
        return float(raw_cv)
    return None


def _fetch_challenge_values_for_players(
    token: str,
    player_ids: list[str],
    challenge_league_id: str = "",
) -> dict[str, float]:
    """
    Lädt für Spieler, die im /lineup/selection-Endpoint wegen Budgetgrenzen fehlten,
    parallel den offiziellen Challenge Value (`cv`) aus den Kickbase-Spielerdetails.
    """
    unique_ids = list(dict.fromkeys(str(pid).strip() for pid in player_ids if str(pid).strip()))
    if not unique_ids:
        return {}

    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=12, pool_maxsize=12)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(_get_auth_headers(token))

    def _get_with_retry(url: str):
        resp = session.get(url, timeout=8)
        if resp.status_code == 429 or resp.status_code >= 500:
            time.sleep(0.3)
            resp = session.get(url, timeout=8)
        return resp

    def _fetch_one(pid: str) -> tuple[str, float | None]:
        try:
            if challenge_league_id:
                resp_lg = _get_with_retry(f"{KICKBASE_API_BASE}/leagues/{challenge_league_id}/players/{pid}")
                if resp_lg.status_code == 200:
                    cv_val = _extract_challenge_value(resp_lg.json())
                    if cv_val is not None:
                        return pid, cv_val

            resp_comp = _get_with_retry(f"{KICKBASE_API_BASE}/competitions/1/players/{pid}")
            if resp_comp.status_code == 200:
                return pid, _extract_challenge_value(resp_comp.json())
        except Exception:
            pass
        return pid, None

    results: dict[str, float] = {}
    try:
        with ThreadPoolExecutor(max_workers=8) as executor:
            for pid, cv_val in executor.map(_fetch_one, unique_ids):
                if cv_val is not None:
                    results[pid] = cv_val
    finally:
        session.close()

    return results


def _apply_arena_market_values(
    players: list[dict],
    arena_players_by_id: dict[str, dict],
    cv_by_id: dict[str, float],
    valid_team_ids: set[str] | None = None,
) -> tuple[list[dict], dict]:
    """
    Wendet Arena-Marktwerte in klarer Priorität an:
    1. Live-Arena-Preis (`arena_live`) über Player-ID oder eindeutiges (Name, Team-ID)-Paar
    2. Offizieller Challenge Value (`arena_cv`) aus den Player-Details (`cv`)
    3. Gerundeter Manager-Liga-Marktwert (`liga_fallback`) als letzter Notfall-Fallback
    """
    arena_by_name_team: dict[tuple[str, str], dict] = {}
    for ap in arena_players_by_id.values():
        ap_name = str(ap.get("name", "")).strip().lower()
        ap_tid = str(ap.get("tid", "")).strip()
        if ap_name and ap_tid:
            arena_by_name_team[(ap_name, ap_tid)] = ap

    seen_ids: set[str] = set()
    updated: list[dict] = []
    for raw_p in players:
        p = dict(raw_p)
        pid = str(p.get("id", "")).strip()
        if pid:
            seen_ids.add(pid)
        pname_key = str(p.get("name", "")).strip().lower()
        tid = str(p.get("tid", "")).strip()

        arena_p = arena_players_by_id.get(pid)
        if arena_p is None and pname_key and tid:
            arena_p = arena_by_name_team.get((pname_key, tid))

        if arena_p and arena_p.get("market_value", 0) > 0:
            p["market_value"] = float(arena_p["market_value"])
            p["mv_source"] = "arena_live"
            if arena_p.get("average_points", 0) > 0:
                p["average_points"] = float(arena_p["average_points"])
        elif pid in cv_by_id and cv_by_id[pid] > 0:
            p["market_value"] = float(cv_by_id[pid])
            p["mv_source"] = "arena_cv"
        elif p.get("market_value", 0) > 0:
            p["market_value"] = float(round(p["market_value"] / 100_000) * 100_000)
            p["mv_source"] = "liga_fallback"
        else:
            p["mv_source"] = "unknown"

        updated.append(p)

    for pid, arena_p in arena_players_by_id.items():
        ap_tid = str(arena_p.get("tid", "")).strip()
        if valid_team_ids is not None and ap_tid not in valid_team_ids:
            continue
        if pid not in seen_ids and arena_p.get("name") and arena_p.get("market_value", 0) > 0:
            extra = dict(arena_p)
            extra["mv_source"] = "arena_live"
            updated.append(extra)
            seen_ids.add(pid)

    stats = {
        "count_arena_live": sum(1 for p in updated if p.get("mv_source") == "arena_live"),
        "count_arena_cv": sum(1 for p in updated if p.get("mv_source") == "arena_cv"),
        "count_fallback": sum(1 for p in updated if p.get("mv_source") == "liga_fallback"),
        "total_players": len(updated),
    }
    return updated, stats


def _parse_minutes_played(mp_val) -> int:
    """Parst Einsatzminuten wie \"91'\", \"34'\", \"0'\", 45 oder None zu int."""
    if mp_val is None:
        return 0
    if isinstance(mp_val, (int, float)):
        return max(0, int(mp_val))
    match = re.search(r"(\d+)", str(mp_val))
    return int(match.group(1)) if match else 0


def _select_current_season_ph(perf_payload: dict) -> list[dict]:
    """Wählt die Spieltags-Einträge (`ph`) der aktuellen Bundesliga-Saison aus."""
    seasons = perf_payload.get("it") if isinstance(perf_payload, dict) else None
    if not isinstance(seasons, list) or not seasons:
        return []

    target_season = None
    for season in seasons:
        if not isinstance(season, dict):
            continue
        ph_list = season.get("ph")
        if isinstance(ph_list, list) and any(isinstance(e, dict) and e.get("cur") is True for e in ph_list):
            target_season = season
            break

    if target_season is None:
        bundesliga_seasons = [
            s for s in seasons
            if isinstance(s, dict) and "bundesliga" in str(s.get("n", "")).lower()
        ]
        target_season = bundesliga_seasons[-1] if bundesliga_seasons else seasons[-1]

    if not isinstance(target_season, dict):
        return []

    ph_entries = target_season.get("ph", [])
    return [e for e in ph_entries if isinstance(e, dict)] if isinstance(ph_entries, list) else []


def _extract_current_season_scores(perf_payload: dict) -> list[float]:
    """
    Extrahiert alle tatsächlich gespielten Spieltags-Punkte der aktuellen Saison
    aus dem Kickbase-Performance-Endpoint.
    """
    ph_entries = _select_current_season_ph(perf_payload)
    if not ph_entries:
        return []

    scores: list[float] = []
    for entry in ph_entries:
        raw_p = entry.get("p")
        if raw_p is None:
            continue

        mp_raw = entry.get("mp")
        mins = _parse_minutes_played(mp_raw)
        played = mins > 0 or (
            mp_raw in (None, "")
            and entry.get("st") in (3, 5, 8)
            and entry.get("mdst") == 2
        )
        if not played:
            continue

        try:
            scores.append(float(raw_p))
        except (TypeError, ValueError):
            continue

    return scores


def _extract_recent_starts(perf_payload: dict, window: int = 5) -> tuple[int, int]:
    """
    Ermittelt aus dem Kickbase-Performance-Payload, wie oft ein Spieler in den
    letzten `window` abgeschlossenen Spieltagen der aktuellen Saison gestartet ist (`st == 5`).
    """
    ph_entries = _select_current_season_ph(perf_payload)
    if not ph_entries:
        return (0, 0)

    completed = [
        e for e in ph_entries
        if e.get("mdst") == 2 or e.get("st") in (3, 4, 5, 8) or e.get("p") is not None
    ]
    if not completed:
        return (0, 0)

    completed.sort(key=lambda e: int(e.get("day", 0) or 0))
    recent = completed[-window:]
    starts = sum(1 for e in recent if e.get("st") == 5)
    return (starts, len(recent))


def compute_robust_median(scores: list[float], iqr_factor: float = 1.5) -> tuple[float | None, int]:
    """
    Berechnet den Median der Spieltags-Punkte nach Entfernung extremer Ausreißer
    sowohl nach oben als auch nach unten (IQR-Methode: [Q1 - 1.5*IQR, Q3 + 1.5*IQR]).
    Gibt (bereinigter_median, anzahl_entfernter_ausreisser) zurück.
    """
    if not scores:
        return (None, 0)

    s = pd.Series(scores, dtype=float)
    if len(s) < 4:
        return (round(float(s.median()), 1), 0)

    q1 = float(s.quantile(0.25))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - iqr_factor * iqr
    upper = q3 + iqr_factor * iqr

    filtered = s[(s >= lower) & (s <= upper)]
    if filtered.empty:
        filtered = s

    outliers_removed = int(len(s) - len(filtered))
    return (round(float(filtered.median()), 1), outliers_removed)


def _fetch_player_performance_data(
    token: str,
    player_ids: list[str],
    league_id: str = "",
) -> dict[str, dict]:
    """
    Lädt parallel Spieltags-Punktehistorie und Startelf-Quote der letzten 5 Spiele
    aller relevanten Spieler aus Kickbase (ein Request pro Spieler).
    """
    unique_ids = list(dict.fromkeys(str(pid).strip() for pid in player_ids if str(pid).strip()))
    if not unique_ids:
        return {}

    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=12, pool_maxsize=12)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(_get_auth_headers(token))

    def _fetch_one(pid: str) -> tuple[str, dict]:
        comp_url = f"{KICKBASE_API_BASE}/competitions/1/players/{pid}/performance"
        try:
            resp = session.get(comp_url, timeout=8)
            if resp.status_code == 429 or resp.status_code >= 500:
                time.sleep(0.3)
                resp = session.get(comp_url, timeout=8)

            if resp.status_code in (403, 404) and league_id:
                league_url = f"{KICKBASE_API_BASE}/leagues/{league_id}/players/{pid}/performance"
                resp = session.get(league_url, timeout=8)

            if resp.status_code == 200:
                payload = resp.json()
                scores = _extract_current_season_scores(payload)
                starts_5, games_5 = _extract_recent_starts(payload, window=5)
                return pid, {
                    "scores": scores,
                    "recent_starts_5": starts_5,
                    "recent_games_5": games_5,
                }
        except Exception:
            pass
        return pid, {"scores": [], "recent_starts_5": 0, "recent_games_5": 0}

    results: dict[str, dict] = {}
    try:
        with ThreadPoolExecutor(max_workers=8) as executor:
            for pid, pdata in executor.map(_fetch_one, unique_ids):
                if pdata["scores"] or pdata["recent_games_5"] > 0:
                    results[pid] = pdata
    finally:
        session.close()

    return results


def _fetch_player_performance_scores(
    token: str,
    player_ids: list[str],
    league_id: str = "",
) -> dict[str, list[float]]:
    """Kompatibilitäts-Wrapper: liefert nur die gespielten Spieltags-Punkte."""
    pdata = _fetch_player_performance_data(token, player_ids, league_id=league_id)
    return {pid: d["scores"] for pid, d in pdata.items() if d.get("scores")}


def fetch_kickbase_players(token: str, league_id: str = "") -> pd.DataFrame:
    """
    Lädt alle Bundesliga-Spieler und aktualisiert deren Marktwerte gezielt
    mit den offiziellen Arena-/Challenge-Marktwerten (aus /v4/challenges/...).
    """
    auth_headers = _get_auth_headers(token)
    players = []
    team_map: dict[str, str] = {}

    # 1. Alle Bundesliga-Team-IDs holen
    team_ids = []
    try:
        url_ranking = f"{KICKBASE_API_BASE}/competitions/1/ranking"
        resp = requests.get(url_ranking, headers=auth_headers, timeout=15)
        if resp.status_code == 200:
            for team in resp.json().get("it", []):
                tid = str(team.get("tid", "")).strip()
                tn = team.get("tn", "")
                if tid:
                    team_ids.append((tid, tn))
                    if tn:
                        team_map[tid] = tn
    except requests.RequestException:
        pass

    # 2. Basis-Kader aller Teams laden (enthält Vereinsnamen, Gesamtpunkte etc.)
    for tid, tn in team_ids:
        try:
            url_team = f"{KICKBASE_API_BASE}/competitions/1/teams/{tid}/teamprofile"
            resp = requests.get(url_team, headers=auth_headers, timeout=15)
            if resp.status_code == 200:
                data = resp.json()
                team_name = data.get("tn", tn)
                if tid and team_name:
                    team_map[tid] = team_name
                for p in data.get("it", []):
                    players.append(_parse_player_v4(p, team_name, team_map=team_map))
        except requests.RequestException:
            continue

    # 3. Arena-Modus (Challenge) Marktwerte abrufen (strikt auf die beste verifizierte 1.-BL-Challenge)
    bl_player_ids = {str(p.get("id", "")).strip() for p in players if str(p.get("id", "")).strip()}
    arena_players_by_id: dict[str, dict] = {}
    active_challenge: dict = {}
    active_challenge_name = ""
    active_challenge_league_id = ""
    challenges = _get_active_challenges(auth_headers)
    for ch in challenges:
        fetched, ch_meta = _fetch_arena_players_for_challenge(
            auth_headers,
            ch["id"],
            team_map,
            challenge_league_id=ch.get("league_id", ""),
        )
        if ch_meta.get("rejected"):
            continue
        meta_cpi = str(ch_meta.get("cpi", "")).strip()
        if meta_cpi and meta_cpi != "1":
            continue

        overlap = sum(1 for pid in fetched if pid in bl_player_ids) if bl_player_ids else len(fetched)
        if fetched and overlap == 0:
            # Keine Überschneidung mit Bundesliga-Spielern (z. B. fremde Liga) -> verwerfen
            continue

        resolved_li = ch_meta.get("challenge_league_id", "") or ch.get("league_id", "")
        if overlap > 0 or (meta_cpi == "1" and resolved_li):
            arena_players_by_id = fetched
            active_challenge = ch
            active_challenge_name = ch_meta.get("challenge_name") or ch.get("name", "")
            active_challenge_league_id = resolved_li
            break

    # 4. Fehlende relevante Spieler über offiziellen Challenge Value (`cv`) nachladen
    missing_cv_ids = [
        str(p.get("id", "")).strip()
        for p in players
        if str(p.get("id", "")).strip()
        and str(p.get("id", "")).strip() not in arena_players_by_id
        and (
            p.get("status") == "fit"
            or float(p.get("average_points", 0) or 0) > 0
            or float(p.get("total_points", 0) or 0) > 0
        )
    ]
    cv_by_id = _fetch_challenge_values_for_players(
        token,
        missing_cv_ids,
        challenge_league_id=active_challenge_league_id,
    )

    valid_tids = set(team_map.keys()) if team_map else None
    players, mv_stats = _apply_arena_market_values(
        players,
        arena_players_by_id,
        cv_by_id,
        valid_team_ids=valid_tids,
    )

    if not players:
        raise KickbaseAPIError("Keine Spieler in Kickbase gefunden.")

    if not active_challenge_name and mv_stats.get("count_arena_cv", 0) > 0:
        active_challenge_name = "1. Bundesliga Arena (via Challenge-Value cv)"

    df = pd.DataFrame(players)
    df["id"] = df["id"].astype(str).str.strip()
    df["base_market_value"] = df["market_value"].astype(float)
    df["base_mv_source"] = df["mv_source"].astype(str)
    df["position_label"] = df["position"].map(POSITION_MAP).fillna("MIT")
    df.attrs["arena_meta"] = {
        "challenge_id": active_challenge.get("id", ""),
        "challenge_name": active_challenge_name,
        "challenge_league_id": active_challenge_league_id,
        **mv_stats,
    }

    eligible_mask = (df["average_points"].astype(float) > 0) | (df["total_points"].astype(float) > 0)
    eligible_ids = df.loc[eligible_mask, "id"].tolist()
    perf_by_id = _fetch_player_performance_data(token, eligible_ids, league_id=league_id)

    median_pts: list[float] = []
    games_played: list[int] = []
    outliers_removed: list[int] = []
    recent_starts_5: list[int] = []
    recent_games_5: list[int] = []
    for _, row in df.iterrows():
        pid = str(row["id"]).strip()
        pdata = perf_by_id.get(pid, {})
        scores = pdata.get("scores", [])
        med, n_out = compute_robust_median(scores)
        if med is not None:
            median_pts.append(med)
            games_played.append(len(scores))
            outliers_removed.append(n_out)
        else:
            median_pts.append(float(row["average_points"]))
            games_played.append(0)
            outliers_removed.append(0)
        recent_starts_5.append(int(pdata.get("recent_starts_5", 0)))
        recent_games_5.append(int(pdata.get("recent_games_5", 0)))

    df["median_points"] = median_pts
    df["games_played"] = games_played
    df["outliers_removed"] = outliers_removed
    df["recent_starts_5"] = recent_starts_5
    df["recent_games_5"] = recent_games_5
    return df


# ---------------------------------------------------------------------------
# LigaInsider Scraping – Voraussichtliche Aufstellung
# ---------------------------------------------------------------------------

# Bundesliga team slugs + LigaInsider IDs for direct access (fallback)
# IDs verified against ligainsider.de/bundesliga/voraussichtliche-aufstellung/
_TEAM_PAGES = [
    "fc-bayern-muenchen/1", "borussia-dortmund/14", "bayer-04-leverkusen/4",
    "rb-leipzig/1311", "eintracht-frankfurt/3", "vfb-stuttgart/12",
    "sc-freiburg/18", "borussia-moenchengladbach/5", "tsg-hoffenheim/10",
    "1-fc-union-berlin/1246", "sv-werder-bremen/2", "fc-augsburg/21",
    "1-fsv-mainz-05/17", "hamburger-sv/9", "1-fc-koeln/15",
    "fc-schalke-04/13",
]


def _create_scraper():
    """Create a cloudscraper instance that can bypass Cloudflare."""
    return cloudscraper.create_scraper(
        browser={
            "browser": "chrome",
            "platform": "windows",
            "desktop": True,
        }
    )


def _extract_team_urls_from_overview(scraper) -> list[str]:
    """
    Scrape the overview page to get all team page URLs.
    Returns list of relative URLs like '/rb-leipzig/1311/'.
    """
    try:
        resp = scraper.get(LIGAINSIDER_URL, timeout=20)
        if resp.status_code != 200:
            return []
        soup = BeautifulSoup(resp.text, "html.parser")
        urls = set()
        for a in soup.find_all("a", href=True):
            href = a["href"]
            # Team page pattern: /team-slug/id/
            if re.match(r"^/[a-z0-9-]+/\d+/?$", href):
                urls.add(href.rstrip("/") + "/")
        return list(urls)
    except Exception:
        return []


def _extract_color_box_starts(container) -> tuple[int, int]:
    """
    Liest die 5-Spiele-Einsatzbilanz aus dem LigaInsider-Balken (`div.color_box`):
    `green` = Startelf, `yellow`/`orange`/`red` = kein Start, `grey` = kein Spiel.
    """
    if container is None:
        return (0, 0)
    box = None
    for candidate in container.find_all("div", class_="color_box"):
        classes = candidate.get("class") or []
        if "boost_box" not in classes:
            box = candidate
            break
    if box is None:
        return (0, 0)

    spans = box.find_all("span")[:5]
    starts = 0
    games = 0
    for sp in spans:
        cls_list = [c.lower() for c in (sp.get("class") or [])]
        if not cls_list or "grey" in cls_list:
            continue
        games += 1
        if "green" in cls_list:
            starts += 1
    return (starts, games)


def _extract_athlete_from_container(container) -> tuple[str, str]:
    if container is None:
        return ("", "")
    a = container.find("a", attrs={"itemprop": "athlete"})
    if a is None:
        name_div = container.find("div", class_="player_name")
        if name_div is not None:
            a = name_div.find("a")
    if a is None:
        return ("", "")
    return (a.get_text(strip=True), a.get("href", "").strip())


def _parse_li_pitch_html(html: str, team_name: str) -> list[dict]:
    """
    Parst die LigaInsider-Aufstellungsseite und unterscheidet zwischen alleinigen Startern
    (`solo`) und umkämpften Doppel-Positionen (`primary_contested` vs. `alt_contested`).
    """
    if not html:
        return []

    soup = BeautifulSoup(html, "html.parser")
    pitch = soup.find("div", class_="stadium_container_bg")
    scope = pitch if pitch is not None else soup
    columns = scope.find_all("div", class_="player_position_column")

    starters: list[dict] = []
    seen_hrefs: set[str] = set()

    if columns:
        for col_idx, col in enumerate(columns):
            slot_id = f"{team_name}::{col_idx}"
            sub_children = col.find_all("div", class_="sub_child", recursive=False)

            if len(sub_children) >= 2:
                raw_candidates: list[dict] = []
                for child in sub_children:
                    name, href = _extract_athlete_from_container(child)
                    dedup_key = href or f"{slot_id}::{name}"
                    if not name or dedup_key in seen_hrefs:
                        continue
                    seen_hrefs.add(dedup_key)
                    style_str = str(child.get("style", "")).replace(" ", "").lower()
                    is_hidden = "display:none" in style_str
                    li_s5, li_g5 = _extract_color_box_starts(child)
                    raw_candidates.append({
                        "name": name,
                        "is_hidden": is_hidden,
                        "li_starts_5": li_s5,
                        "li_games_5": li_g5,
                    })

                if len(raw_candidates) >= 2:
                    # Sichtbare 1. Wahl zuerst, danach versteckte Alternative(n)
                    ordered = sorted(raw_candidates, key=lambda c: 1 if c["is_hidden"] else 0)
                    total = len(ordered)
                    names_all = [c["name"] for c in ordered]
                    for rank_idx, cand in enumerate(ordered, start=1):
                        others = [n for i, n in enumerate(names_all, start=1) if i != rank_idx]
                        role = "primary_contested" if rank_idx == 1 else "alt_contested"
                        starters.append({
                            "name": cand["name"],
                            "team": team_name,
                            "li_status": "Startelf-Duell",
                            "li_role": role,
                            "li_slot_id": slot_id,
                            "li_slot_rank": rank_idx,
                            "li_slot_total": total,
                            "li_competitor": " / ".join(others),
                            "li_starts_5": cand["li_starts_5"],
                            "li_games_5": cand["li_games_5"],
                        })
                elif len(raw_candidates) == 1:
                    cand = raw_candidates[0]
                    starters.append({
                        "name": cand["name"],
                        "team": team_name,
                        "li_status": "Startelf",
                        "li_role": "solo",
                        "li_slot_id": slot_id,
                        "li_slot_rank": 1,
                        "li_slot_total": 1,
                        "li_competitor": "",
                        "li_starts_5": cand["li_starts_5"],
                        "li_games_5": cand["li_games_5"],
                    })
            else:
                target_box = sub_children[0] if len(sub_children) == 1 else col
                name, href = _extract_athlete_from_container(target_box)
                if not name:
                    name, href = _extract_athlete_from_container(col)
                dedup_key = href or f"{slot_id}::{name}"
                if name and dedup_key not in seen_hrefs:
                    seen_hrefs.add(dedup_key)
                    li_s5, li_g5 = _extract_color_box_starts(target_box)
                    if li_g5 == 0:
                        li_s5, li_g5 = _extract_color_box_starts(col)
                    starters.append({
                        "name": name,
                        "team": team_name,
                        "li_status": "Startelf",
                        "li_role": "solo",
                        "li_slot_id": slot_id,
                        "li_slot_rank": 1,
                        "li_slot_total": 1,
                        "li_competitor": "",
                        "li_starts_5": li_s5,
                        "li_games_5": li_g5,
                    })
        return starters

    if pitch is not None:
        for col_idx, a in enumerate(pitch.find_all("a", attrs={"itemprop": "athlete"})):
            name = a.get_text(strip=True)
            href = a.get("href", "")
            if name and href and href not in seen_hrefs:
                seen_hrefs.add(href)
                starters.append({
                    "name": name,
                    "team": team_name,
                    "li_status": "Startelf",
                    "li_role": "solo",
                    "li_slot_id": f"{team_name}::{col_idx}",
                    "li_slot_rank": 1,
                    "li_slot_total": 1,
                    "li_competitor": "",
                    "li_starts_5": 0,
                    "li_games_5": 0,
                })

    return starters


def _scrape_team_lineup(scraper, team_url: str) -> list[dict]:
    """
    Scrape a single team's lineup page, e.g.
    https://www.ligainsider.de/rb-leipzig/1311/
    """
    full_url = f"https://www.ligainsider.de{team_url}"
    slug = team_url.strip("/").rsplit("/", 1)[0]
    team_name = slug.replace("-", " ").title()

    try:
        resp = scraper.get(full_url, timeout=30)
        if resp.status_code != 200:
            return []
    except Exception:
        return []

    return _parse_li_pitch_html(resp.text, team_name)


def scrape_ligainsider() -> list[dict]:
    """
    Scrape the predicted starting XI from LigaInsider for all Bundesliga teams.

    Returns a list of dicts: [{name, team, li_status}, ...]
    Where li_status is 'Startelf' for predicted starters.
    """
    scraper = _create_scraper()

    # 1. Try to get team URLs from overview page
    team_urls = _extract_team_urls_from_overview(scraper)

    # 2. Fallback: use hardcoded team slugs
    if not team_urls:
        team_urls = [f"/{slug}/" for slug in _TEAM_PAGES]

    # 3. Scrape each team's lineup in parallel
    all_starters = []

    def _scrape_one(url: str) -> list[dict]:
        try:
            return _scrape_team_lineup(scraper, url)
        except Exception:
            return []

    try:
        with ThreadPoolExecutor(max_workers=6) as executor:
            for starters in executor.map(_scrape_one, team_urls):
                if starters:
                    all_starters.extend(starters)
    except Exception:
        for url in team_urls:
            all_starters.extend(_scrape_one(url))

    return all_starters


def _raw_contested_score(slot_rank: int, slot_total: int, start_rate: float | None) -> float:
    """Roh-Gewicht für einen Spieler auf einer umkämpften LigaInsider-Position."""
    if slot_total <= 1:
        base = 1.0
    elif slot_total == 2:
        base = 0.62 if slot_rank == 1 else 0.38
    else:
        base = 0.50 if slot_rank == 1 else 0.50 / max(1, slot_total - 1)

    if start_rate is not None:
        return 0.65 * base + 0.35 * max(0.0, min(1.0, float(start_rate)))
    return base


def compute_start_probability(
    li_role: str,
    recent_starts_5: int,
    recent_games_5: int,
    base_points: float = 0.0,
    slot_total: int = 1,
    slot_rank: int = 1,
    competitor_rates: list[tuple[int, float | None]] | None = None,
) -> float:
    """
    Berechnet die Startelfwahrscheinlichkeit `p_start` aus LigaInsider-Status
    (Solo vs. 1./2. Wahl im Positionsduell) und der Startelf-Quote der letzten 5 Spiele.
    """
    start_rate = (recent_starts_5 / recent_games_5) if recent_games_5 > 0 else None

    if li_role == "solo":
        if start_rate is not None:
            return round(0.85 + 0.15 * max(0.0, min(1.0, start_rate)), 2)
        return 1.0

    if li_role in ("primary_contested", "alt_contested"):
        my_raw = _raw_contested_score(slot_rank, slot_total, start_rate)
        if competitor_rates:
            total_raw = my_raw + sum(
                _raw_contested_score(c_rank, slot_total, c_rate)
                for c_rank, c_rate in competitor_rates
            )
            if total_raw > 0:
                return round(my_raw / total_raw, 2)
        return round(my_raw, 2)

    # li_role == "none" (fit, aber nicht auf dem LigaInsider-Spielfeld)
    if start_rate is not None and recent_starts_5 > 0:
        return round(min(0.30, 0.05 + 0.25 * start_rate), 2)
    if base_points >= 50:
        return 0.10
    return 0.0


def fuzzy_match_players(
    kb_players: pd.DataFrame,
    li_players: list[dict],
    threshold: int = 85,
) -> pd.DataFrame:
    """
    Matcht Kickbase-Spieler gegen die voraussichtliche LigaInsider-Aufstellung
    inkl. Erkennung von Doppel-Positionen (1./2. Wahl) und Startelf-Quote der letzten 5 Spiele.
    """
    valid_statuses = {"Startelf", "Startelf-Duell"}
    normalized_li: list[dict] = []
    for raw_entry in (li_players or []):
        if not isinstance(raw_entry, dict):
            continue
        status_val = str(raw_entry.get("li_status", "")).strip()
        if status_val not in valid_statuses and not raw_entry.get("li_role"):
            continue
        name = str(raw_entry.get("name", "")).strip()
        if not name:
            continue
        team = str(raw_entry.get("team", "")).strip()
        role = str(raw_entry.get("li_role", "")).strip()
        if not role:
            role = "solo"
        normalized_li.append({
            "name": name,
            "team": team,
            "team_canon": match_team_name(team) if team else "",
            "li_role": role,
            "li_slot_id": str(raw_entry.get("li_slot_id", "")).strip(),
            "li_slot_rank": int(raw_entry.get("li_slot_rank", 1) or 1),
            "li_slot_total": int(raw_entry.get("li_slot_total", 1) or 1),
            "li_competitor": str(raw_entry.get("li_competitor", "")).strip(),
            "li_starts_5": int(raw_entry.get("li_starts_5", 0) or 0),
            "li_games_5": int(raw_entry.get("li_games_5", 0) or 0),
        })

    # 1. Jedem fitten Kickbase-Spieler den passenden LigaInsider-Eintrag zuordnen
    row_li_indices: list[int | None] = []
    matched_li_to_row: dict[int, int] = {}

    for row_idx, (_, row) in enumerate(kb_players.iterrows()):
        kb_status = row.get("status", "fit")
        if kb_status != "fit" or not normalized_li:
            row_li_indices.append(None)
            continue

        kb_name = str(row.get("name", "")).strip()
        kb_team = str(row.get("team", "")).strip()
        kb_team_canon = match_team_name(kb_team) if kb_team else ""
        kb_team_low = kb_team.lower()

        team_candidates: list[int] = []
        if kb_team_low:
            for li_idx, entry in enumerate(normalized_li):
                li_t_canon = entry["team_canon"]
                li_t_low = entry["team"].lower()
                if (kb_team_canon and li_t_canon and kb_team_canon == li_t_canon) or (
                    li_t_low and fuzz.partial_ratio(kb_team_low, li_t_low) >= 70
                ):
                    team_candidates.append(li_idx)

        matched_li_idx: int | None = None
        if team_candidates:
            cand_map = {idx: normalized_li[idx]["name"] for idx in team_candidates}
            m = process.extractOne(kb_name, cand_map, scorer=fuzz.token_sort_ratio)
            if m and m[1] >= threshold:
                matched_li_idx = m[2]
        else:
            all_map = {idx: entry["name"] for idx, entry in enumerate(normalized_li)}
            m_all = process.extractOne(kb_name, all_map, scorer=fuzz.token_sort_ratio)
            if m_all and m_all[1] >= threshold:
                matched_li_idx = m_all[2]

        row_li_indices.append(matched_li_idx)
        if matched_li_idx is not None and matched_li_idx not in matched_li_to_row:
            matched_li_to_row[matched_li_idx] = row_idx

    # 2. Effektive L5-Starts pro Zeile & pro LigaInsider-Eintrag auflösen
    effective_starts: list[int] = []
    effective_games: list[int] = []
    li_entry_rate: dict[int, float | None] = {}

    for row_idx, (_, row) in enumerate(kb_players.iterrows()):
        kb_s5 = int(row.get("recent_starts_5", 0) or 0)
        kb_g5 = int(row.get("recent_games_5", 0) or 0)
        li_idx = row_li_indices[row_idx]
        if kb_g5 > 0:
            s5, g5 = kb_s5, kb_g5
        elif li_idx is not None and normalized_li[li_idx]["li_games_5"] > 0:
            s5 = normalized_li[li_idx]["li_starts_5"]
            g5 = normalized_li[li_idx]["li_games_5"]
        else:
            s5, g5 = 0, 0
        effective_starts.append(s5)
        effective_games.append(g5)

    for li_idx, entry in enumerate(normalized_li):
        if li_idx in matched_li_to_row:
            r_idx = matched_li_to_row[li_idx]
            g5 = effective_games[r_idx]
            s5 = effective_starts[r_idx]
            li_entry_rate[li_idx] = (s5 / g5) if g5 > 0 else None
        elif entry["li_games_5"] > 0:
            li_entry_rate[li_idx] = entry["li_starts_5"] / entry["li_games_5"]
        else:
            li_entry_rate[li_idx] = None

    slot_groups: dict[str, list[int]] = {}
    for li_idx, entry in enumerate(normalized_li):
        sid = entry["li_slot_id"]
        if sid:
            slot_groups.setdefault(sid, []).append(li_idx)

    # 3. Finale Startelfwahrscheinlichkeit & Status-Label bestimmen
    matched_statuses: list[tuple[str, float, str]] = []
    for row_idx, (_, row) in enumerate(kb_players.iterrows()):
        kb_status = row.get("status", "fit")
        if kb_status != "fit":
            matched_statuses.append(("Kickbase: Nicht fit", 0.0, "none"))
            continue

        s5 = effective_starts[row_idx]
        g5 = effective_games[row_idx]
        base_points = float(row.get("median_points", row.get("average_points", 0)) or 0.0)
        li_idx = row_li_indices[row_idx]

        if li_idx is None:
            p_start = compute_start_probability("none", s5, g5, base_points=base_points)
            matched_statuses.append(("Kein Starter lt. LigaInsider", p_start, "none"))
            continue

        entry = normalized_li[li_idx]
        role = entry["li_role"]
        sid = entry["li_slot_id"]
        slot_total = entry["li_slot_total"]
        slot_rank = entry["li_slot_rank"]
        comp_name = entry["li_competitor"]

        competitor_rates: list[tuple[int, float | None]] = []
        if role in ("primary_contested", "alt_contested") and sid in slot_groups:
            for other_idx in slot_groups[sid]:
                if other_idx != li_idx:
                    competitor_rates.append(
                        (normalized_li[other_idx]["li_slot_rank"], li_entry_rate.get(other_idx))
                    )

        p_start = compute_start_probability(
            li_role=role,
            recent_starts_5=s5,
            recent_games_5=g5,
            base_points=base_points,
            slot_total=slot_total,
            slot_rank=slot_rank,
            competitor_rates=competitor_rates or None,
        )

        if role == "primary_contested":
            lbl = f"Startelf-Duell 1. Wahl (vs. {comp_name})" if comp_name else "Startelf-Duell 1. Wahl"
        elif role == "alt_contested":
            lbl = f"Startelf-Duell 2. Wahl (vs. {comp_name})" if comp_name else "Startelf-Duell 2. Wahl"
        else:
            lbl = "Startelf (LigaInsider)"

        matched_statuses.append((lbl, p_start, role))

    df_out = kb_players.copy()
    df_out["recent_starts_5"] = effective_starts
    df_out["recent_games_5"] = effective_games
    df_out["li_status"] = [s[0] for s in matched_statuses]
    df_out["p_start"] = [s[1] for s in matched_statuses]
    df_out["li_role"] = [s[2] for s in matched_statuses]
    return df_out


def calculate_xp(players: pd.DataFrame) -> pd.DataFrame:
    """
    Berechnet xP tolerant, damit der ILP-Solver für alle Formationen genug Auswahl hat.
    Bewahrt bereits berechnete Matchup-xP, falls vorhanden.
    """
    df = players.copy()
    if "p_start" not in df.columns:
        df["p_start"] = 1.0

    pts_col = "median_points" if "median_points" in df.columns else "average_points"
    df["base_xp"] = df[pts_col].astype(float) * df["p_start"].astype(float)
    if "matchup_xp" in df.columns:
        df["xp"] = df["matchup_xp"].astype(float)
    else:
        df["xp"] = df["base_xp"].astype(float)

    # Filter: Nur verletzte/gesperrte Spieler ausschließen, Punkte über 0 bevorzugen
    mask = (
        (df["status"] == "fit")
        & (df[pts_col].astype(float) > 0)
    )
    filtered = df[mask].copy()

    # Falls der Filter zu streng war, nimm alle fitten Spieler
    if len(filtered) < 15:
        filtered = df[df["status"] == "fit"].copy()

    filtered["id"] = filtered["id"].astype(str)
    return filtered.sort_values("xp", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Pipeline Entry Point
# ---------------------------------------------------------------------------
def run_pipeline_with_matchups(
    email: str,
    password: str,
    mode: str = "balanced",
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Komplette Kickbase- & LigaInsider-Pipeline inkl. Gegner-DvP & Spieler-Ranking.
    """
    auth = kickbase_login(email, password)
    token = auth["token"]

    leagues = auth.get("leagues", [])
    league_id = ""
    if leagues:
        first = leagues[0]
        league_id = str(first.get("i", first.get("id", first.get("leagueId", "")))) if isinstance(first, dict) else str(first)

    all_players = fetch_kickbase_players(token, league_id)
    arena_meta = dict(all_players.attrs.get("arena_meta", {}))

    try:
        li_players = scrape_ligainsider()
        all_players = fuzzy_match_players(all_players, li_players)
    except Exception as e:
        # IMPORTANT: Do NOT mark all fit players as starters on failure!
        # That was the old bug. Instead, mark them as unavailable.
        all_players["li_status"] = f"LigaInsider nicht verfügbar ({type(e).__name__})"
        all_players["p_start"] = 0.0

    try:
        matchup_data = fetch_matchup_and_dvp_data()
    except Exception:
        matchup_data = {}

    matchup_data = dict(matchup_data) if isinstance(matchup_data, dict) else {}
    if arena_meta:
        matchup_data["arena_meta"] = arena_meta

    all_players = apply_matchup_ranking(all_players, matchup_data, mode=mode)
    all_players["id"] = all_players["id"].astype(str).str.strip()

    optimizable = calculate_xp(all_players)
    optimizable = recalculate_ranking_scores(optimizable, mode=mode)
    return all_players, optimizable, matchup_data


def run_pipeline(email: str, password: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_players, optimizable, _ = run_pipeline_with_matchups(email, password)
    return all_players, optimizable