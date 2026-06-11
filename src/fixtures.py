import pandas as pd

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

TEAM_TO_GROUP: dict[str, str] = {
    team: group for group, teams in GROUPS.items() for team in teams
}


def get_group_for_team(team: str) -> str:
    return TEAM_TO_GROUP.get(team, "?")


def load_wc_fixtures(results_path: str) -> pd.DataFrame:
    """Return the 72 WC 2026 fixture rows (NA scores) with group column added."""
    df = pd.read_csv(results_path, parse_dates=["date"])
    fixtures = df[df["home_score"].isna() & (df["tournament"] == "FIFA World Cup")].copy()
    fixtures = fixtures.sort_values("date").reset_index(drop=True)

    fixtures["group"] = fixtures["home_team"].map(TEAM_TO_GROUP)

    match_numbers: list[int] = []
    group_match_counter: dict[str, int] = {g: 0 for g in GROUPS}
    for _, row in fixtures.iterrows():
        g = row["group"]
        group_match_counter[g] += 1
        match_numbers.append(group_match_counter[g])
    fixtures["match_number"] = match_numbers

    return fixtures[["group", "match_number", "date", "home_team", "away_team", "city", "country", "neutral", "tournament"]]
