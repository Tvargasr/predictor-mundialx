"""
FIFA World Cup 2026 group-stage definitions.

Hard-coded data: the 12 official groups from the FIFA WC 2026 draw, and the
loader that pulls the 72 corresponding fixture rows out of the raw
``results.csv`` (those rows have NA scores because the matches haven't been
played yet).
"""
import pandas as pd

# Official FIFA WC 2026 draw, 48 teams in 12 groups (A–L). Team-name strings
# must match what `results.csv` uses *after* former-name normalization.
GROUPS: dict[str, list[str]] = {
    "A": ["Mexico", "South Korea", "Czech Republic", "South Africa"],
    "B": ["Canada", "Bosnia and Herzegovina", "Switzerland", "Qatar"],
    "C": ["United States", "Paraguay", "Turkey", "Australia"],
    "D": ["Germany", "Curaçao", "Ivory Coast", "Ecuador"],
    "E": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "F": ["Belgium", "Iran", "New Zealand", "Egypt"],
    "G": ["Spain", "Cape Verde", "Saudi Arabia", "Uruguay"],
    "H": ["France", "Senegal", "Iraq", "Norway"],
    "I": ["Argentina", "Algeria", "Austria", "Jordan"],
    "J": ["Portugal", "DR Congo", "Uzbekistan", "Colombia"],
    "K": ["England", "Croatia", "Ghana", "Panama"],
    "L": ["Brazil", "Morocco", "Haiti", "Scotland"],
}

# Reverse index: team → group letter. Used to tag fixture rows.
TEAM_TO_GROUP: dict[str, str] = {
    team: group for group, teams in GROUPS.items() for team in teams
}


def get_group_for_team(team: str) -> str:
    """Return the group letter for a team, or '?' if not in the WC 2026 draw."""
    return TEAM_TO_GROUP.get(team, "?")


def load_wc_fixtures(results_path: str) -> pd.DataFrame:
    """
    Return the 72 WC 2026 fixture rows (matches with no recorded score)
    enriched with a ``group`` letter and a sequential ``match_number``
    within each group.

    Raises ``ValueError`` if a fixture references a team that isn't in
    :data:`GROUPS` — silently dropping such a row would corrupt later
    predictions, and the most likely cause is a typo in either the CSV
    or in :data:`GROUPS` itself that the user wants to know about.
    """
    df = pd.read_csv(results_path, parse_dates=["date"])
    fixtures = df[df["home_score"].isna() & (df["tournament"] == "FIFA World Cup")].copy()
    fixtures = fixtures.sort_values("date").reset_index(drop=True)

    fixtures["group"] = fixtures["home_team"].map(TEAM_TO_GROUP)

    unmapped = fixtures[fixtures["group"].isna()]
    if not unmapped.empty:
        bad = sorted(set(unmapped["home_team"]).union(
            t for t in unmapped["away_team"] if t not in TEAM_TO_GROUP
        ))
        raise ValueError(
            "Fixtures reference teams not present in GROUPS — "
            "fix the team name in src/fixtures.py or in results.csv: "
            f"{bad}"
        )

    # Sequential match number (1–6) within each group, ordered by date.
    match_numbers: list[int] = []
    group_match_counter: dict[str, int] = {g: 0 for g in GROUPS}
    for _, row in fixtures.iterrows():
        g = row["group"]
        group_match_counter[g] += 1
        match_numbers.append(group_match_counter[g])
    fixtures["match_number"] = match_numbers

    return fixtures[["group", "match_number", "date", "home_team", "away_team", "city", "country", "neutral", "tournament"]]
