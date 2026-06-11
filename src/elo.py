import math
import pandas as pd
import numpy as np

BASE_ELO = 1500.0
HOME_ADVANTAGE = 100.0

TOURNAMENT_K: dict[str, float] = {
    "FIFA World Cup": 60,
    "FIFA World Cup qualification": 40,
    "FIFA World Cup qualification (CONMEBOL)": 40,
    "FIFA World Cup qualification (UEFA)": 40,
    "FIFA World Cup qualification (CAF)": 40,
    "FIFA World Cup qualification (AFC)": 40,
    "FIFA World Cup qualification (CONCACAF)": 40,
    "FIFA World Cup qualification (OFC)": 40,
    "FIFA World Cup qualification (Intercontinental play-offs)": 50,
    "UEFA Euro": 35,
    "UEFA European Championship": 35,
    "Copa América": 35,
    "African Cup of Nations": 35,
    "AFC Asian Cup": 35,
    "CONCACAF Gold Cup": 30,
    "Gold Cup": 30,
    "UEFA Nations League": 25,
    "CONCACAF Nations League": 25,
    "UEFA Euro qualification": 25,
    "African Cup of Nations qualification": 25,
    "AFC Asian Cup qualification": 25,
    "CECAFA Cup": 20,
    "COSAFA Cup": 20,
    "Friendly": 15,
}
DEFAULT_K = 20.0


def k_factor(tournament: str) -> float:
    for key, k in TOURNAMENT_K.items():
        if key.lower() in tournament.lower() or tournament.lower() in key.lower():
            return k
    return DEFAULT_K


def expected_score(elo_a: float, elo_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))


def outcome_score(home_goals: float, away_goals: float) -> tuple[float, float]:
    if home_goals > away_goals:
        return 1.0, 0.0
    elif home_goals < away_goals:
        return 0.0, 1.0
    else:
        return 0.5, 0.5


def margin_multiplier(goal_diff: int) -> float:
    raw = 1.0 + math.log(1.0 + abs(goal_diff))
    return min(raw, 2.5)


def compute_elo_timeseries(results_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute ELO ratings for every team after every match.
    Returns DataFrame with columns: [date, team, elo_before, elo_after, opponent].
    """
    ratings: dict[str, float] = {}
    records: list[dict] = []

    completed = results_df[results_df["home_score"].notna()].sort_values("date").copy()

    for _, row in completed.iterrows():
        home = row["home_team"]
        away = row["away_team"]
        is_neutral = bool(row["neutral"])
        tournament = str(row["tournament"])

        home_elo = ratings.get(home, BASE_ELO)
        away_elo = ratings.get(away, BASE_ELO)

        # Apply home advantage to effective ratings for expected score computation
        home_eff = home_elo + (0 if is_neutral else HOME_ADVANTAGE)
        away_eff = away_elo

        exp_home = expected_score(home_eff, away_eff)
        exp_away = 1.0 - exp_home

        home_goals = float(row["home_score"])
        away_goals = float(row["away_score"])
        act_home, act_away = outcome_score(home_goals, away_goals)

        k = k_factor(tournament)
        gd = abs(int(home_goals - away_goals))
        mult = margin_multiplier(gd)

        new_home_elo = home_elo + k * mult * (act_home - exp_home)
        new_away_elo = away_elo + k * mult * (act_away - exp_away)

        records.append({
            "date": row["date"],
            "team": home,
            "opponent": away,
            "elo_before": home_elo,
            "elo_after": new_home_elo,
        })
        records.append({
            "date": row["date"],
            "team": away,
            "opponent": home,
            "elo_before": away_elo,
            "elo_after": new_away_elo,
        })

        ratings[home] = new_home_elo
        ratings[away] = new_away_elo

    return pd.DataFrame(records)


def compute_elo_ratings(
    results_df: pd.DataFrame,
    cutoff_date: str | None = None,
) -> dict[str, float]:
    """Return final ELO ratings dict, optionally cut off at a date."""
    df = results_df
    if cutoff_date:
        df = results_df[results_df["date"] < pd.Timestamp(cutoff_date)]
    ts = compute_elo_timeseries(df)
    if ts.empty:
        return {}
    latest = ts.sort_values("date").groupby("team")["elo_after"].last()
    return latest.to_dict()


def get_elo_at_date(
    elo_timeseries: pd.DataFrame,
    team: str,
    date: pd.Timestamp,
) -> float:
    """Return team's ELO as of `date` (last recorded value before that date)."""
    team_ts = elo_timeseries[
        (elo_timeseries["team"] == team) & (elo_timeseries["date"] < date)
    ]
    if team_ts.empty:
        return BASE_ELO
    return float(team_ts.sort_values("date").iloc[-1]["elo_after"])


class EloIndex:
    """
    Fast O(log n) ELO lookup by team and date.
    Built once from the full timeseries; replaces per-query DataFrame scans.
    """

    def __init__(self, elo_timeseries: pd.DataFrame) -> None:
        self._dates: dict[str, np.ndarray] = {}
        self._elos: dict[str, np.ndarray] = {}

        for team, grp in elo_timeseries.groupby("team"):
            sorted_grp = grp.sort_values("date")
            self._dates[team] = sorted_grp["date"].values.astype("datetime64[ns]")
            self._elos[team] = sorted_grp["elo_after"].values.astype(float)

    def get(self, team: str, before_date: pd.Timestamp) -> float:
        if team not in self._dates:
            return BASE_ELO
        dates = self._dates[team]
        idx = int(np.searchsorted(dates, np.datetime64(before_date), side="left"))
        if idx == 0:
            return BASE_ELO
        return float(self._elos[team][idx - 1])
