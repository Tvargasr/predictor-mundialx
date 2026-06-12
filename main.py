#!/usr/bin/env python3
"""
CLI entry point.

Two modes:

  * Default (no flag): print the current WC 2026 teams ranked by Elo,
    then run the full prediction pipeline and write the CSV.
  * ``--backtest``: walk-forward backtest on WC 2010, 2014, 2018, 2022
    and print a summary table.
"""
import argparse
import random
import numpy as np
import pandas as pd

from src.predict import run_prediction_pipeline
from src.model import backtest_world_cups
from src.features import normalize_results
from src.elo import compute_elo_timeseries, EloIndex
from src.fixtures import load_wc_fixtures


def print_elo_ranking(results_path: str, former_names_path: str) -> None:
    """
    Print the 48 WC 2026 teams ranked by their current Elo rating.

    "Current" means as of tomorrow (today + 1 day) so that any match
    completed today is included via the strictly-before-date semantics
    of :class:`EloIndex`.
    """
    results_df = pd.read_csv(results_path, parse_dates=["date"])
    former_names_df = pd.read_csv(
        former_names_path, parse_dates=["start_date", "end_date"]
    )
    results_df = normalize_results(results_df, former_names_df)
    completed = results_df[results_df["home_score"].notna()].copy()

    elo_ts = compute_elo_timeseries(completed)
    elo_index = EloIndex(elo_ts)

    fixtures_df = load_wc_fixtures(results_path)
    teams = sorted(
        set(fixtures_df["home_team"]) | set(fixtures_df["away_team"])
    )
    today = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)

    rankings = [(team, elo_index.get(team, today)) for team in teams]
    rankings.sort(key=lambda x: x[1], reverse=True)

    print("\n" + "=" * 50)
    print("  WC 2026 TEAMS — CURRENT ELO RANKING")
    print("=" * 50)
    for rank, (team, elo) in enumerate(rankings, 1):
        print(f"  {rank:>2}. {team:<28} {elo:>7.1f}")
    print("=" * 50 + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FIFA World Cup 2026 match predictor"
    )
    parser.add_argument(
        "--data-dir",
        default="data/raw",
        help="Directory containing the raw CSV files (default: data/raw)",
    )
    parser.add_argument(
        "--output",
        default="output/group_stage_predictions.csv",
        help="Output CSV path (default: output/group_stage_predictions.csv)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--backtest",
        action="store_true",
        help="Run walk-forward backtest on WC 2010, 2014, 2018, 2022",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output (applies to both prediction and backtest)",
    )
    return parser.parse_args()


def main() -> None:
    """Top-level dispatch: backtest vs full prediction pipeline."""
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    results_path = f"{args.data_dir}/results.csv"
    former_names_path = f"{args.data_dir}/former_names.csv"

    if args.backtest:
        if not args.quiet:
            print("Running walk-forward backtest on past World Cups...")
        results_df = pd.read_csv(results_path, parse_dates=["date"])
        former_names_df = pd.read_csv(former_names_path, parse_dates=["start_date", "end_date"])
        results_df = normalize_results(results_df, former_names_df)

        backtest_df = backtest_world_cups(results_df, years=[2010, 2014, 2018, 2022])

        if args.quiet:
            return

        print("\n" + "=" * 65)
        print("  BACKTEST RESULTS — WC Group Stage Outcome Prediction")
        print("=" * 65)
        print(f"  {'Year':<6} {'Matches':<9} {'Accuracy':<10} {'Log-loss':<10} {'MAE H':<8} {'MAE A'}")
        print("  " + "-" * 55)
        for _, row in backtest_df.iterrows():
            print(
                f"  {int(row['year']):<6} {int(row['n_matches']):<9} "
                f"{row['accuracy']:<10.3f} {row['log_loss']:<10.3f} "
                f"{row['home_goals_mae']:<8.3f} {row['away_goals_mae']:.3f}"
            )
        if not backtest_df.empty:
            print("  " + "-" * 55)
            print(
                f"  {'MEAN':<6} {'':<9} "
                f"{backtest_df['accuracy'].mean():<10.3f} "
                f"{backtest_df['log_loss'].mean():<10.3f} "
                f"{backtest_df['home_goals_mae'].mean():<8.3f} "
                f"{backtest_df['away_goals_mae'].mean():.3f}"
            )
        print("=" * 65 + "\n")
    else:
        if not args.quiet:
            print_elo_ranking(results_path, former_names_path)
        run_prediction_pipeline(
            results_path=results_path,
            former_names_path=former_names_path,
            output_path=args.output,
            random_seed=args.seed,
            verbose=not args.quiet,
        )


if __name__ == "__main__":
    main()
