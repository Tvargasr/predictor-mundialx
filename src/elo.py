"""
ELO rating system for international football.

Standard Elo update (FIDE-style 400-divisor) adapted for football with three
football-specific tweaks:

  1. **Per-tournament K-factor.** A FIFA World Cup match moves ratings more
     than a friendly does — `TOURNAMENT_K` encodes this. Values are chosen
     to mirror the FIFA/Elo ratings convention used by eloratings.net.
  2. **Home advantage.** Non-neutral home teams are treated as +100 Elo for
     the purpose of expected-score computation only. The +100 is not added
     to the stored rating; it just shifts the prediction.
  3. **Margin-of-victory multiplier.** Goal difference inflates the update
     via `1 + ln(1 + |gd|)`, capped at 2.5 (FiveThirtyEight-style).

Initial rating for any new team is `BASE_ELO = 1500`. Convergence after
~150 years of matches makes the initial value largely irrelevant for modern
teams.

Two consumer-facing helpers are exposed:

- :func:`compute_elo_timeseries` — replay every match and emit a long-format
  DataFrame of (date, team, elo_before, elo_after, opponent) rows.
- :class:`EloIndex` — O(log n) "what was team X's Elo on date Y?" lookup
  built once from the timeseries, used during feature engineering.
"""
import math
import pandas as pd
import numpy as np

# Default Elo a team is seeded at the first time it appears in the data.
BASE_ELO = 1500.0
# Elo points added to the home team's *effective* rating in non-neutral games.
# Calibrated against eloratings.net; ~100 reproduces their home-win priors.
HOME_ADVANTAGE = 100.0

# K-factor: how much a single match can move a rating. Larger K = faster
# response, more noise. Knockout & high-stakes competitions get a larger K.
# Keys are matched against the `tournament` column via case-insensitive
# equality first, then longest-key substring fallback (see ``k_factor``).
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
# K-factor for any tournament not in the table above (mid-tier cups,
# defunct competitions, regional minor tournaments).
DEFAULT_K = 20.0


def k_factor(tournament: str) -> float:
    """
    Map a tournament name to its Elo K-factor.

    Resolution order:

    1. **Exact, case-insensitive match** against a `TOURNAMENT_K` key.
    2. **Longest-key substring match:** the longest key whose lower-cased
       form is contained in the tournament name wins.

    The substring step is deliberately one-directional: only "key is a
    substring of tournament", never the reverse. This avoids a bug where
    a short, generic key like ``"FIFA World Cup"`` would otherwise also
    match the much-longer ``"FIFA World Cup qualification (CONMEBOL)"``
    and award qualifiers the K=60 reserved for the actual tournament.
    Longest-key-first prefers the most specific entry when several match.
    """
    t_lower = tournament.lower()
    # Exact case-insensitive match — preferred whenever the dataset uses
    # one of the canonical tournament names.
    for key in TOURNAMENT_K:
        if key.lower() == t_lower:
            return TOURNAMENT_K[key]
    # Substring fallback. Sort longest-first so that
    # "FIFA World Cup qualification" wins over "FIFA World Cup"
    # when both appear in the tournament string.
    for key in sorted(TOURNAMENT_K, key=len, reverse=True):
        if key.lower() in t_lower:
            return TOURNAMENT_K[key]
    return DEFAULT_K


def expected_score(elo_a: float, elo_b: float) -> float:
    """
    Logistic expected-score for team A vs team B under the standard
    FIDE Elo formulation. The 400 divisor means a 400-point gap maps to
    ~91% expected score for the stronger side.
    """
    return 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))


def outcome_score(home_goals: float, away_goals: float) -> tuple[float, float]:
    """Return the actual-score pair (home, away): 1/0, 0/1, or 0.5/0.5."""
    if home_goals > away_goals:
        return 1.0, 0.0
    elif home_goals < away_goals:
        return 0.0, 1.0
    else:
        return 0.5, 0.5


def margin_multiplier(goal_diff: int) -> float:
    """
    Goal-difference scaling factor on the Elo update.
    ``1 + ln(1 + |gd|)`` rewards big wins but with diminishing returns;
    capped at 2.5 so a 7-0 blowout doesn't dominate the rating history.
    """
    raw = 1.0 + math.log(1.0 + abs(goal_diff))
    return min(raw, 2.5)


def compute_elo_timeseries(results_df: pd.DataFrame) -> pd.DataFrame:
    """
    Replay every completed match chronologically and emit per-team Elo
    snapshots before and after each appearance.

    Returns a long-format DataFrame with columns:
    ``[date, team, opponent, elo_before, elo_after]`` — two rows per
    match (one from each team's perspective). Used downstream by
    :class:`EloIndex` for fast per-date lookups.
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

        # Home advantage shifts only the *effective* rating used for the
        # prediction — the stored ratings remain venue-agnostic.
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
    """
    Final Elo per team, optionally as of a cutoff date.
    Convenience wrapper around :func:`compute_elo_timeseries`.
    """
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
    """
    Slow O(n) variant of "team's Elo just before `date`". Kept for
    notebooks / ad-hoc use. Production paths should use :class:`EloIndex`.
    """
    team_ts = elo_timeseries[
        (elo_timeseries["team"] == team) & (elo_timeseries["date"] < date)
    ]
    if team_ts.empty:
        return BASE_ELO
    return float(team_ts.sort_values("date").iloc[-1]["elo_after"])


class EloIndex:
    """
    O(log n) Elo lookup by (team, date).

    Built once from the full timeseries, then queried millions of times
    during feature engineering. Stores per-team sorted arrays of dates
    and post-match ratings; lookup is a single ``np.searchsorted``.

    Unseen teams (never present in the source data) return ``BASE_ELO``.
    """

    def __init__(self, elo_timeseries: pd.DataFrame) -> None:
        self._dates: dict[str, np.ndarray] = {}
        self._elos: dict[str, np.ndarray] = {}

        for team, grp in elo_timeseries.groupby("team"):
            sorted_grp = grp.sort_values("date")
            self._dates[team] = sorted_grp["date"].values.astype("datetime64[ns]")
            self._elos[team] = sorted_grp["elo_after"].values.astype(float)

    def get(self, team: str, before_date: pd.Timestamp) -> float:
        """
        Return the team's last recorded Elo *strictly before* ``before_date``.
        Returns ``BASE_ELO`` if the team has no prior matches in the index.
        """
        if team not in self._dates:
            return BASE_ELO
        dates = self._dates[team]
        idx = int(np.searchsorted(dates, np.datetime64(before_date), side="left"))
        if idx == 0:
            return BASE_ELO
        return float(self._elos[team][idx - 1])
