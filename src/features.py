"""
Feature engineering for match-outcome and goal prediction.

Each completed match is converted into a feature vector summarising:

  * **Strength signals** — Elo ratings of both teams as of the match date,
    Elo-derived win probability, neutral-venue flag.
  * **Recent form** — exponentially-weighted win rate, goals scored /
    conceded, and goal difference over each team's last 10 matches.
    Friendlies are half-weighted, FIFA World Cup matches are 3×-weighted.
  * **Head-to-head** — exponentially-weighted historical win/draw/loss
    rate and average goals between the two specific teams.
  * **Live tournament form** — points and goal-difference accumulated in
    the current edition of the tournament (e.g. group-stage results when
    predicting later group-stage matches).

Performance: pre-builds three indexes (Elo, per-team, head-to-head) so the
full feature matrix is O(n log n) end-to-end instead of the O(n²) we'd get
from per-match DataFrame scans.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from collections import defaultdict

from src.elo import EloIndex, BASE_ELO, HOME_ADVANTAGE, expected_score

# Order matters: this is the canonical feature list consumed by the models.
# Grouped here by what each block represents.
FEATURE_COLS = [
    # Pure strength
    "elo_home", "elo_away", "elo_diff", "elo_win_prob",
    # Venue
    "is_neutral",
    # Recent form (last 10 matches, decayed + tournament-weighted)
    "home_recent_win_rate", "away_recent_win_rate",
    "home_competitive_win_rate", "away_competitive_win_rate",
    "home_recent_goals_scored", "home_recent_goals_conceded",
    "away_recent_goals_scored", "away_recent_goals_conceded",
    "home_form_goal_diff", "away_form_goal_diff",
    "goals_ratio_home", "goals_ratio_away",
    # Head-to-head history
    "h2h_home_win_rate", "h2h_draw_rate", "h2h_away_win_rate",
    "h2h_home_avg_goals", "h2h_away_avg_goals",
    # Live tournament performance (zero until earlier WC games are added
    # back into results.csv — once they are, later matches automatically
    # pick up the accumulated pts/gd).
    "home_tournament_pts", "home_tournament_gd",
    "away_tournament_pts", "away_tournament_gd",
]

# Exponential decay factor for recent form (per match, most-recent = 1.0).
# 0.85 ≈ 50% weight on match 5 ago, 20% on match 10 ago.
FORM_DECAY = 0.85
# Down-weight friendlies in form calculations — they correlate poorly
# with competitive performance (rotated squads, low intensity).
FRIENDLY_WEIGHT = 0.5
# Up-weight World Cup matches — the highest-stakes competitive signal.
WC_WEIGHT = 3.0
# Lookback window (days) for current-tournament stats. Long enough to
# cover an entire WC, short enough not to leak prior editions.
TOURNAMENT_WINDOW_DAYS = 60

# Default H2H rates used when two teams have never met before.
# Numbers are dataset-wide averages — slightly home-biased to reflect
# neutral-leaning international fixtures.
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
    """
    Resolve historical country renames in `home_team`/`away_team`.

    Example: matches played by "West Germany" prior to 1990 are relabelled
    "Germany" so that the Elo timeseries for Germany is continuous.
    Each former-name row carries a (start_date, end_date) validity window
    and we apply only the entry that brackets each match's date.
    """
    df = results_df.copy()

    # Lookup: former_name → list of (current_name, start_ts, end_ts).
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
    Pre-built per-team chronological index of (date, scored, conceded,
    is_friendly, tournament) — built once, queried O(log n + k) per call.

    Built via two ``groupby`` passes (one over `home_team`, one over
    `away_team`) which is ~50× faster on cold start than scanning the
    full DataFrame once per team.
    """

    def __init__(self, completed_df: pd.DataFrame) -> None:
        # Per team: sorted arrays of (date, scored, conceded, is_friendly,
        # tournament). Stored as separate dicts of numpy arrays so that
        # vectorised slicing on hot paths needs no DataFrame allocation.
        self._dates: dict[str, np.ndarray] = {}
        self._scored: dict[str, np.ndarray] = {}
        self._conceded: dict[str, np.ndarray] = {}
        self._friendly: dict[str, np.ndarray] = {}
        self._tournament: dict[str, np.ndarray] = {}

        sorted_df = completed_df.sort_values("date").reset_index(drop=True)

        # "riendly" substring is intentional: matches both "Friendly" and
        # any future casing/qualifier ("Friendly tournament", etc.).
        is_friendly = sorted_df["tournament"].str.contains(
            "riendly", case=False, na=False
        ).values
        dates_arr = sorted_df["date"].values.astype("datetime64[ns]")
        tour_arr = sorted_df["tournament"].values
        hs = sorted_df["home_score"].astype(float).values
        as_ = sorted_df["away_score"].astype(float).values

        # Collect home appearances for every team in one pass.
        per_team_home: dict[str, list[int]] = defaultdict(list)
        per_team_away: dict[str, list[int]] = defaultdict(list)
        for i, (h, a) in enumerate(zip(sorted_df["home_team"].values,
                                       sorted_df["away_team"].values)):
            per_team_home[h].append(i)
            per_team_away[a].append(i)

        all_teams = set(per_team_home) | set(per_team_away)
        for team in all_teams:
            h_idx = np.array(per_team_home.get(team, []), dtype=np.int64)
            a_idx = np.array(per_team_away.get(team, []), dtype=np.int64)

            # Build per-team arrays from sorted_df rows (sorted_df is already
            # date-ascending, so concatenated indices preserve chronological
            # order *after* a final argsort by date).
            team_idx = np.concatenate([h_idx, a_idx])
            scored = np.concatenate([hs[h_idx], as_[a_idx]])
            conceded = np.concatenate([as_[h_idx], hs[a_idx]])

            order = np.argsort(dates_arr[team_idx], kind="stable")
            team_idx_sorted = team_idx[order]

            self._dates[team] = dates_arr[team_idx_sorted]
            self._scored[team] = scored[order]
            self._conceded[team] = conceded[order]
            self._friendly[team] = is_friendly[team_idx_sorted].astype(bool)
            self._tournament[team] = tour_arr[team_idx_sorted]

    def get_competitive_win_rate(self, team: str, before_date: pd.Timestamp, n: int = 10) -> float:
        """
        Win rate over the last `n` *competitive* (non-friendly) matches
        strictly before `before_date`. Returns 0.5 if the team has fewer
        than one competitive match on record before that date.
        """
        if team not in self._dates or len(self._dates[team]) == 0:
            return 0.5

        dates = self._dates[team]
        friendly = self._friendly[team]
        scored = self._scored[team]
        conceded = self._conceded[team]

        idx = int(np.searchsorted(dates, np.datetime64(before_date), side="left"))
        if idx == 0:
            return 0.5

        # Walk backwards collecting only competitive matches.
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
        """
        Exponentially-decayed form stats over a team's last `n` matches
        before `before_date`. Friendlies are down-weighted by
        :data:`FRIENDLY_WEIGHT`; FIFA World Cup matches are up-weighted by
        :data:`WC_WEIGHT`. Returns neutral defaults when the team has no
        prior matches.
        """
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
        tournaments = self._tournament[team][start:idx]

        k = len(scored)
        # Exponential decay: most recent match gets weight 1.0.
        decay_weights = np.array([FORM_DECAY ** (k - 1 - i) for i in range(k)])
        # Exact string match — "FIFA World Cup" *only*, not the
        # "FIFA World Cup qualification (…)" variants. The previous
        # substring check accidentally promoted all qualifiers too.
        is_wc = np.array([t == "FIFA World Cup" for t in tournaments])
        tour_weights = np.where(is_wc, WC_WEIGHT,
                                np.where(friendly, FRIENDLY_WEIGHT, 1.0))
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
        `tournament_name` (any match within `days_window` days whose
        ``tournament`` field contains `tournament_name`).

        Returns zeros when the team hasn't played in this tournament yet
        — e.g. before the competition starts or for each team's first
        match. As real scores are added to results.csv during the
        tournament, later predictions automatically pick up the
        accumulated pts/gd from earlier games.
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
    """Neutral form values used when a team has no prior matches."""
    return {"win_rate": 0.5, "goals_scored": 1.2, "goals_conceded": 1.2, "goal_diff": 0.0}


# ── Efficient H2H index ───────────────────────────────────────────────────────

class H2HIndex:
    """
    Pre-built head-to-head index keyed by the unordered pair
    ``frozenset({team_a, team_b})``. Built in one vectorised pass and
    queried O(log n + k) per call.
    """

    def __init__(self, completed_df: pd.DataFrame) -> None:
        self._dates: dict[frozenset, np.ndarray] = {}
        self._home_goals: dict[frozenset, np.ndarray] = {}
        self._away_goals: dict[frozenset, np.ndarray] = {}
        # First-team-in-pair-was-home, in chronological order per pair.
        self._first_team: dict[frozenset, list[str]] = {}

        sorted_df = completed_df.sort_values("date").reset_index(drop=True)

        # Vectorised extraction of the four arrays we need; no .iterrows().
        dates_arr = sorted_df["date"].values
        home_arr = sorted_df["home_team"].values
        away_arr = sorted_df["away_team"].values
        hs_arr = sorted_df["home_score"].astype(float).values
        as_arr = sorted_df["away_score"].astype(float).values

        pair_rows: dict[frozenset, list[int]] = defaultdict(list)
        for i, (h, a) in enumerate(zip(home_arr, away_arr)):
            pair_rows[frozenset((h, a))].append(i)

        for key, idxs in pair_rows.items():
            arr = np.array(idxs, dtype=np.int64)
            self._dates[key] = dates_arr[arr].astype("datetime64[ns]")
            self._first_team[key] = list(home_arr[arr])
            self._home_goals[key] = hs_arr[arr]
            self._away_goals[key] = as_arr[arr]

    def get_h2h(
        self,
        home_team: str,
        away_team: str,
        before_date: pd.Timestamp,
    ) -> dict:
        """
        Exponentially-decayed H2H summary as seen from `home_team`'s
        perspective (so goals are flipped for historical matches where
        the team played away). Returns :data:`H2H_DEFAULTS` if the pair
        has never met before `before_date`.
        """
        key = frozenset([home_team, away_team])
        if key not in self._dates:
            return H2H_DEFAULTS.copy()

        dates = self._dates[key]
        idx = int(np.searchsorted(dates, np.datetime64(before_date), side="left"))
        if idx == 0:
            return H2H_DEFAULTS.copy()

        # Reframe each historical match so "h_goals" is always the goals
        # scored by `home_team`, regardless of who was actually at home.
        first_teams = self._first_team[key][:idx]
        raw_home = self._home_goals[key][:idx]
        raw_away = self._away_goals[key][:idx]

        is_home_perspective = np.array([t == home_team for t in first_teams])
        h_goals = np.where(is_home_perspective, raw_home, raw_away).astype(float)
        a_goals = np.where(is_home_perspective, raw_away, raw_home).astype(float)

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
    """Goals scored / total goals; 0.5 when no goals have been scored."""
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
    """
    Assemble one feature row dict for a single fixture. All lookups are
    *strictly before* `match_date` to avoid temporal leakage.
    """
    elo_home = elo_index.get(home_team, match_date)
    elo_away = elo_index.get(away_team, match_date)

    # Pure-Elo win probability, baseline strength signal that the ML
    # model can lean on directly without re-deriving from elo_diff.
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
    Build one feature row per completed match on or after `start_date`.

    Pre-built indexes (Elo, TeamMatch, H2H) keep total cost at O(n log n).
    Adds three target columns:

    * ``outcome`` — 0=away_win, 1=draw, 2=home_win
    * ``home_goals`` / ``away_goals`` — integer scores

    plus identifier columns kept for downstream filtering/inspection.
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
    """
    Build feature rows for the 72 WC 2026 fixtures (no target columns —
    these matches haven't been played).
    """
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
