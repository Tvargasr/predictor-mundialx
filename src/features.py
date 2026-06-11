"""
Feature engineering for match outcome and goal prediction.

Uses pre-built indexes for O(n log n) total complexity instead of
naive O(n²) per-match DataFrame scans.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from collections import defaultdict

from src.elo import EloIndex, BASE_ELO, HOME_ADVANTAGE, expected_score

FEATURE_COLS = [
    "elo_home", "elo_away", "elo_diff",
    "elo_win_prob",
    "is_neutral",
    "home_recent_win_rate", "away_recent_win_rate",
    "home_competitive_win_rate", "away_competitive_win_rate",
    "home_recent_goals_scored", "home_recent_goals_conceded",
    "away_recent_goals_scored", "away_recent_goals_conceded",
    "home_form_goal_diff", "away_form_goal_diff",
    "goals_ratio_home", "goals_ratio_away",
    "h2h_home_win_rate", "h2h_draw_rate", "h2h_away_win_rate",
    "h2h_home_avg_goals", "h2h_away_avg_goals",
    # Real-time tournament performance (0 until WC scores are added)
    "home_tournament_pts", "home_tournament_gd",
    "away_tournament_pts", "away_tournament_gd",
]

# Exponential decay factor for recent form (per match, most-recent = 1.0)
FORM_DECAY = 0.85
# Friendly matches count at half weight in form calculations
FRIENDLY_WEIGHT = 0.5
# FIFA World Cup matches count at 3x weight — signals real tournament performance
WC_WEIGHT = 3.0
# Lookback window (days) for current-tournament stats
TOURNAMENT_WINDOW_DAYS = 60

# Default H2H rates when no historical data exists (neutral venue averages)
H2H_DEFAULTS = {
    "h2h_home_win_rate": 0.442,
    "h2h_draw_rate": 0.222,
    "h2h_away_win_rate": 0.336,
    "h2h_home_avg_goals": 1.35,
    "h2h_away_avg_goals": 1.05,
}


# ── Team name normalization ───────────────────────────────────────────────────

def normalize_results(
    results_df: pd.DataFrame,
    former_names_df: pd.DataFrame,
) -> pd.DataFrame:
    """Apply former-name normalization to home_team/away_team columns once."""
    df = results_df.copy()

    # Build lookup: former_name → [(current, start_ts, end_ts)]
    name_map: dict[str, list] = defaultdict(list)
    for _, row in former_names_df.iterrows():
        name_map[row["former"]].append((
            row["current"],
            pd.Timestamp(row["start_date"]),
            pd.Timestamp(row["end_date"]),
        ))

    def resolve(name: str, date: pd.Timestamp) -> str:
        for current, start, end in name_map.get(name, []):
            if start <= date <= end:
                return current
        return name

    dates = df["date"]
    df["home_team"] = [resolve(h, d) for h, d in zip(df["home_team"], dates)]
    df["away_team"] = [resolve(a, d) for a, d in zip(df["away_team"], dates)]
    return df


# ── Efficient per-team match index ───────────────────────────────────────────

class TeamMatchIndex:
    """
    Pre-built index for fast recent-match lookups.
    For each team, stores arrays of dates and match stats sorted chronologically.
    Lookup cost: O(log n) binary search + O(k) for k recent matches.
    """

    def __init__(self, completed_df: pd.DataFrame) -> None:
        # Per team: sorted arrays of (date, scored, conceded, is_friendly, tournament)
        self._dates: dict[str, np.ndarray] = {}
        self._scored: dict[str, np.ndarray] = {}
        self._conceded: dict[str, np.ndarray] = {}
        self._friendly: dict[str, np.ndarray] = {}
        self._tournament: dict[str, np.ndarray] = {}

        sorted_df = completed_df.sort_values("date")

        all_teams = set(sorted_df["home_team"].unique()) | set(sorted_df["away_team"].unique())
        for team in all_teams:
            home_rows = sorted_df[sorted_df["home_team"] == team]
            away_rows = sorted_df[sorted_df["away_team"] == team]

            home_data = pd.DataFrame({
                "date": home_rows["date"].values,
                "scored": home_rows["home_score"].astype(float).values,
                "conceded": home_rows["away_score"].astype(float).values,
                "friendly": home_rows["tournament"].str.contains("riendly", case=False).values,
                "tournament": home_rows["tournament"].values,
            })
            away_data = pd.DataFrame({
                "date": away_rows["date"].values,
                "scored": away_rows["away_score"].astype(float).values,
                "conceded": away_rows["home_score"].astype(float).values,
                "friendly": away_rows["tournament"].str.contains("riendly", case=False).values,
                "tournament": away_rows["tournament"].values,
            })
            combined = pd.concat([home_data, away_data]).sort_values("date")

            self._dates[team] = combined["date"].values.astype("datetime64[ns]")
            self._scored[team] = combined["scored"].values
            self._conceded[team] = combined["conceded"].values
            self._friendly[team] = combined["friendly"].values.astype(bool)
            self._tournament[team] = combined["tournament"].values

    def get_competitive_win_rate(self, team: str, before_date: pd.Timestamp, n: int = 10) -> float:
        """Win rate in the last n competitive (non-friendly) matches."""
        if team not in self._dates or len(self._dates[team]) == 0:
            return 0.5

        dates = self._dates[team]
        friendly = self._friendly[team]
        scored = self._scored[team]
        conceded = self._conceded[team]

        idx = int(np.searchsorted(dates, np.datetime64(before_date), side="left"))
        if idx == 0:
            return 0.5

        # Scan backwards, collecting only competitive matches
        comp_wins, comp_total = 0.0, 0
        i = idx - 1
        while i >= 0 and comp_total < n:
            if not friendly[i]:
                if scored[i] > conceded[i]:
                    comp_wins += 1
                comp_total += 1
            i -= 1

        if comp_total == 0:
            return 0.5
        return comp_wins / comp_total

    def get_form(self, team: str, before_date: pd.Timestamp, n: int = 10) -> dict:
        """Return weighted form stats for a team before a given date."""
        if team not in self._dates or len(self._dates[team]) == 0:
            return _default_form()

        dates = self._dates[team]
        idx = int(np.searchsorted(dates, np.datetime64(before_date), side="left"))
        if idx == 0:
            return _default_form()

        start = max(0, idx - n)
        scored = self._scored[team][start:idx]
        conceded = self._conceded[team][start:idx]
        friendly = self._friendly[team][start:idx]

        k = len(scored)
        # Exponential decay: most recent match gets weight 1.0
        decay_weights = np.array([FORM_DECAY ** (k - 1 - i) for i in range(k)])
        # Down-weight friendlies, up-weight World Cup matches (highest competitive signal)
        tournaments = self._tournament[team][start:idx]
        is_wc = np.array(["FIFA World Cup" in t for t in tournaments])
        tour_weights = np.where(is_wc, WC_WEIGHT, np.where(friendly, FRIENDLY_WEIGHT, 1.0))
        weights = decay_weights * tour_weights
        total = weights.sum()
        if total == 0:
            return _default_form()

        gd = scored - conceded
        win_rate = float(np.dot(weights, (gd > 0).astype(float)) / total)
        avg_scored = float(np.dot(weights, scored) / total)
        avg_conceded = float(np.dot(weights, conceded) / total)
        avg_gd = avg_scored - avg_conceded

        return {
            "win_rate": win_rate,
            "goals_scored": avg_scored,
            "goals_conceded": avg_conceded,
            "goal_diff": avg_gd,
        }


    def get_tournament_stats(
        self,
        team: str,
        before_date: pd.Timestamp,
        tournament_name: str,
        days_window: int = TOURNAMENT_WINDOW_DAYS,
    ) -> dict:
        """
        Points and goal difference accumulated in the current edition of
        `tournament_name` (matches within `days_window` days whose tournament
        field contains `tournament_name`).

        Returns zeros when the team hasn't played in this tournament yet —
        e.g. before the competition starts or for each team's first game.
        As real scores are added to results.csv, subsequent predictions
        automatically pick up the accumulated pts/gd from earlier games.
        """
        if team not in self._dates or len(self._dates[team]) == 0:
            return {"tournament_pts": 0.0, "tournament_gd": 0.0}

        dates = self._dates[team]
        window_start = np.datetime64(before_date - pd.Timedelta(days=days_window))

        idx = int(np.searchsorted(dates, np.datetime64(before_date), side="left"))
        if idx == 0:
            return {"tournament_pts": 0.0, "tournament_gd": 0.0}

        tournaments = self._tournament[team]
        scored = self._scored[team]
        conceded = self._conceded[team]

        pts = 0.0
        gd = 0.0
        for i in range(idx - 1, -1, -1):
            if dates[i] < window_start:
                break
            if tournament_name in tournaments[i]:
                gd += float(scored[i] - conceded[i])
                if scored[i] > conceded[i]:
                    pts += 3.0
                elif scored[i] == conceded[i]:
                    pts += 1.0

        return {"tournament_pts": pts, "tournament_gd": gd}


def _default_form() -> dict:
    return {"win_rate": 0.5, "goals_scored": 1.2, "goals_conceded": 1.2, "goal_diff": 0.0}


# ── Efficient H2H index ───────────────────────────────────────────────────────

class H2HIndex:
    """
    Pre-built index for head-to-head lookups between any two teams.
    Key: frozenset({team_a, team_b}) → sorted arrays of match data.
    """

    def __init__(self, completed_df: pd.DataFrame) -> None:
        self._dates: dict[frozenset, np.ndarray] = {}
        self._home_goals: dict[frozenset, np.ndarray] = {}
        self._away_goals: dict[frozenset, np.ndarray] = {}
        # track which of the two teams was "home" in each historical match
        self._first_team: dict[frozenset, list[str]] = {}

        sorted_df = completed_df.sort_values("date")

        pair_rows: dict[frozenset, list] = defaultdict(list)
        for _, row in sorted_df.iterrows():
            key = frozenset([row["home_team"], row["away_team"]])
            pair_rows[key].append((
                row["date"],
                row["home_team"],
                float(row["home_score"]),
                float(row["away_score"]),
            ))

        for key, records in pair_rows.items():
            self._dates[key] = np.array([r[0] for r in records], dtype="datetime64[ns]")
            self._first_team[key] = [r[1] for r in records]
            self._home_goals[key] = np.array([r[2] for r in records])
            self._away_goals[key] = np.array([r[3] for r in records])

    def get_h2h(
        self,
        home_team: str,
        away_team: str,
        before_date: pd.Timestamp,
    ) -> dict:
        key = frozenset([home_team, away_team])
        if key not in self._dates:
            return H2H_DEFAULTS.copy()

        dates = self._dates[key]
        idx = int(np.searchsorted(dates, np.datetime64(before_date), side="left"))
        if idx == 0:
            return H2H_DEFAULTS.copy()

        # Use all historical data; apply exponential decay
        first_teams = self._first_team[key][:idx]
        raw_home = self._home_goals[key][:idx]
        raw_away = self._away_goals[key][:idx]

        # Flip goals so perspective is always: home_team vs away_team
        h_goals = np.where(
            [t == home_team for t in first_teams], raw_home, raw_away
        ).astype(float)
        a_goals = np.where(
            [t == home_team for t in first_teams], raw_away, raw_home
        ).astype(float)

        k = idx
        decay_weights = np.array([FORM_DECAY ** (k - 1 - i) for i in range(k)])
        total = decay_weights.sum()

        home_wins = float(np.dot(decay_weights, (h_goals > a_goals).astype(float)) / total)
        draws = float(np.dot(decay_weights, (h_goals == a_goals).astype(float)) / total)
        away_wins = float(np.dot(decay_weights, (h_goals < a_goals).astype(float)) / total)
        avg_h = float(np.dot(decay_weights, h_goals) / total)
        avg_a = float(np.dot(decay_weights, a_goals) / total)

        return {
            "h2h_home_win_rate": home_wins,
            "h2h_draw_rate": draws,
            "h2h_away_win_rate": away_wins,
            "h2h_home_avg_goals": avg_h,
            "h2h_away_avg_goals": avg_a,
        }


# ── Feature row assembly ──────────────────────────────────────────────────────

def _goals_ratio(scored: float, conceded: float) -> float:
    total = scored + conceded
    return scored / total if total > 0 else 0.5


def _build_row(
    home_team: str,
    away_team: str,
    match_date: pd.Timestamp,
    is_neutral: bool,
    tournament: str,
    elo_index: EloIndex,
    team_index: TeamMatchIndex,
    h2h_index: H2HIndex,
) -> dict:
    elo_home = elo_index.get(home_team, match_date)
    elo_away = elo_index.get(away_team, match_date)

    # ELO-based win probability (pure strength signal, no ML)
    home_eff = elo_home + (0 if is_neutral else HOME_ADVANTAGE)
    elo_win_prob = expected_score(home_eff, elo_away)

    home_form = team_index.get_form(home_team, match_date)
    away_form = team_index.get_form(away_team, match_date)
    h2h = h2h_index.get_h2h(home_team, away_team, match_date)

    home_comp_wr = team_index.get_competitive_win_rate(home_team, match_date)
    away_comp_wr = team_index.get_competitive_win_rate(away_team, match_date)

    home_ts = team_index.get_tournament_stats(home_team, match_date, tournament)
    away_ts = team_index.get_tournament_stats(away_team, match_date, tournament)

    return {
        "elo_home": elo_home,
        "elo_away": elo_away,
        "elo_diff": elo_home - elo_away,
        "elo_win_prob": elo_win_prob,
        "is_neutral": int(is_neutral),
        "home_recent_win_rate": home_form["win_rate"],
        "away_recent_win_rate": away_form["win_rate"],
        "home_competitive_win_rate": home_comp_wr,
        "away_competitive_win_rate": away_comp_wr,
        "home_recent_goals_scored": home_form["goals_scored"],
        "home_recent_goals_conceded": home_form["goals_conceded"],
        "away_recent_goals_scored": away_form["goals_scored"],
        "away_recent_goals_conceded": away_form["goals_conceded"],
        "home_form_goal_diff": home_form["goal_diff"],
        "away_form_goal_diff": away_form["goal_diff"],
        "goals_ratio_home": _goals_ratio(home_form["goals_scored"], home_form["goals_conceded"]),
        "goals_ratio_away": _goals_ratio(away_form["goals_scored"], away_form["goals_conceded"]),
        "home_tournament_pts": home_ts["tournament_pts"],
        "home_tournament_gd": home_ts["tournament_gd"],
        "away_tournament_pts": away_ts["tournament_pts"],
        "away_tournament_gd": away_ts["tournament_gd"],
        **h2h,
    }


def build_training_dataset(
    results_df: pd.DataFrame,
    elo_timeseries: pd.DataFrame,
    start_date: str = "2000-01-01",
) -> pd.DataFrame:
    """
    Build one feature row per completed match after start_date.
    Pre-builds team and H2H indexes so total cost is O(n log n).
    Targets: outcome (0=away_win, 1=draw, 2=home_win), home_goals, away_goals.
    """
    completed = results_df[results_df["home_score"].notna()].copy()

    elo_index = EloIndex(elo_timeseries)
    team_index = TeamMatchIndex(completed)
    h2h_index = H2HIndex(completed)

    training_matches = completed[
        completed["date"] >= pd.Timestamp(start_date)
    ].sort_values("date")

    rows = []
    for _, match in training_matches.iterrows():
        row = _build_row(
            home_team=match["home_team"],
            away_team=match["away_team"],
            match_date=match["date"],
            is_neutral=bool(match["neutral"]),
            tournament=match["tournament"],
            elo_index=elo_index,
            team_index=team_index,
            h2h_index=h2h_index,
        )
        hg = float(match["home_score"])
        ag = float(match["away_score"])
        outcome = 2 if hg > ag else (0 if hg < ag else 1)
        row.update({
            "outcome": outcome,
            "home_goals": int(hg),
            "away_goals": int(ag),
            "date": match["date"],
            "home_team": match["home_team"],
            "away_team": match["away_team"],
            "tournament": match["tournament"],
        })
        rows.append(row)

    return pd.DataFrame(rows)


def build_prediction_dataset(
    fixtures_df: pd.DataFrame,
    elo_timeseries: pd.DataFrame,
    results_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build feature rows for the 72 WC 2026 fixtures."""
    completed = results_df[results_df["home_score"].notna()].copy()

    elo_index = EloIndex(elo_timeseries)
    team_index = TeamMatchIndex(completed)
    h2h_index = H2HIndex(completed)

    rows = []
    for _, fix in fixtures_df.iterrows():
        row = _build_row(
            home_team=fix["home_team"],
            away_team=fix["away_team"],
            match_date=fix["date"],
            is_neutral=bool(fix["neutral"]),
            tournament=fix["tournament"],
            elo_index=elo_index,
            team_index=team_index,
            h2h_index=h2h_index,
        )
        rows.append(row)
    return pd.DataFrame(rows)
