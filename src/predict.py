"""
End-to-end WC 2026 prediction pipeline.

Loads the raw CSVs, normalizes team names, replays Elo history, engineers
features, trains models on a temporal train/validation split, retrains on
the full dataset, and emits the 72-row group-stage prediction CSV.
"""
import numpy as np
import pandas as pd

from src.elo import compute_elo_timeseries
from src.features import (
    normalize_results,
    build_training_dataset,
    build_prediction_dataset,
    FEATURE_COLS,
)
from src.fixtures import load_wc_fixtures
from src.model import (
    filter_competitive,
    train_outcome_model,
    train_goals_model,
    predict_outcome_probs,
    predict_expected_goals,
    scoreline_to_outcome_probs,
    scoreline_with_wc_prior,
    find_optimal_thresholds,
    predict_with_thresholds,
    ensemble_probabilities,
    evaluate_model,
)


def format_output(
    fixtures_df: pd.DataFrame,
    final_probs: np.ndarray,
    home_goals_pred: list[int],
    away_goals_pred: list[int],
) -> pd.DataFrame:
    """
    Assemble the final output DataFrame.

    `final_probs` must follow the canonical pipeline column order
    ``[away_win, draw, home_win]`` — that's the order
    :func:`predict_outcome_probs` and :func:`ensemble_probabilities`
    produce. This function unpacks them into the human-friendly
    ``home_win_prob / draw_prob / away_win_prob`` columns used in the CSV
    and tags each row with a single-letter `predicted_result` derived
    from the predicted scoreline.
    """
    away_win_prob = final_probs[:, 0]
    draw_prob = final_probs[:, 1]
    home_win_prob = final_probs[:, 2]

    predicted_result = []
    for hg, ag in zip(home_goals_pred, away_goals_pred):
        if hg > ag:
            predicted_result.append("H")
        elif hg == ag:
            predicted_result.append("D")
        else:
            predicted_result.append("A")

    out = fixtures_df[["group", "match_number", "date", "home_team", "away_team"]].copy()
    out["home_goals_pred"] = home_goals_pred
    out["away_goals_pred"] = away_goals_pred
    out["home_win_prob"] = np.round(home_win_prob, 3)
    out["draw_prob"] = np.round(draw_prob, 3)
    out["away_win_prob"] = np.round(away_win_prob, 3)
    out["predicted_result"] = predicted_result
    return out


def print_group_summary(predictions_df: pd.DataFrame) -> None:
    """Pretty-print the 12 groups to stdout, one match per line."""
    print("\n" + "=" * 70)
    print("  FIFA WORLD CUP 2026 — GROUP STAGE PREDICTIONS")
    print("=" * 70)
    for group in sorted(predictions_df["group"].unique()):
        grp = predictions_df[predictions_df["group"] == group]
        print(f"\n  GROUP {group}")
        print("  " + "-" * 60)
        for _, row in grp.iterrows():
            home = row["home_team"]
            away = row["away_team"]
            hg = int(row["home_goals_pred"])
            ag = int(row["away_goals_pred"])
            res = row["predicted_result"]
            hw = row["home_win_prob"]
            d = row["draw_prob"]
            aw = row["away_win_prob"]
            print(
                f"  {home:>22} {hg}-{ag} {away:<22} "
                f"  [{res}]  H:{hw:.0%} D:{d:.0%} A:{aw:.0%}"
            )
    print("\n" + "=" * 70 + "\n")


def run_prediction_pipeline(
    results_path: str = "data/raw/results.csv",
    former_names_path: str = "data/raw/former_names.csv",
    output_path: str = "output/group_stage_predictions.csv",
    random_seed: int = 42,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Full end-to-end prediction pipeline.

    Stages:

    1.  Load CSVs and normalize team names.
    2.  Split completed matches from the 72 WC 2026 fixtures.
    3.  Replay Elo history on all completed matches.
    4.  Build the feature matrix from 2000 onwards.
    5.  Temporal train/validation split at 2022-01-01.
    6.  Train the outcome and goals models on the pre-2022 split.
    7.  Tune classification thresholds on the validation predictions
        (used for evaluation only — see :data:`WC_WIN_THRESHOLD` below).
    8.  Report validation metrics.
    9.  Retrain both models on the full dataset (no holdout) so the
        final predictions use every available match.
    10. Build feature rows for the 72 WC 2026 fixtures.
    11. Predict — ensemble the calibrated classifier with the Poisson
        Dixon-Coles marginals, then derive a scoreline for each match.
    12. Write the CSV and pretty-print the per-group summary.
    """
    np.random.seed(random_seed)

    # ── 1. Load & normalize ──────────────────────────────────────────────────
    if verbose:
        print("Loading data...")
    results_df = pd.read_csv(results_path, parse_dates=["date"])
    former_names_df = pd.read_csv(former_names_path, parse_dates=["start_date", "end_date"])
    results_df = normalize_results(results_df, former_names_df)

    # ── 2. Separate completed matches from fixtures ───────────────────────────
    completed = results_df[results_df["home_score"].notna()].copy()
    fixtures_df = load_wc_fixtures(results_path)

    if verbose:
        print(f"  Completed matches: {len(completed):,}")
        print(f"  WC 2026 fixtures: {len(fixtures_df)}")

    # ── 3. Compute ELO timeseries ─────────────────────────────────────────────
    if verbose:
        print("Computing ELO ratings...")
    elo_ts = compute_elo_timeseries(completed)

    # ── 4. Build training dataset (post-2000) ─────────────────────────────────
    if verbose:
        print("Building feature matrix...")
    train_df = build_training_dataset(
        completed, elo_ts, start_date="2000-01-01"
    )
    if verbose:
        print(f"  Training rows: {len(train_df):,}")

    # ── 5. Temporal train/validation split ────────────────────────────────────
    val_cutoff = pd.Timestamp("2022-01-01")
    train_mask = train_df["date"] < val_cutoff
    val_mask = train_df["date"] >= val_cutoff

    train_split = train_df[train_mask]
    val_split = train_df[val_mask]

    # Competitive-only subsets for the outcome model (friendlies poison
    # the win/draw/loss signal).
    comp_train = filter_competitive(train_split)
    comp_val = filter_competitive(val_split)

    X_comp_train = comp_train[FEATURE_COLS]
    y_out_train = comp_train["outcome"]

    X_comp_val = comp_val[FEATURE_COLS]
    y_out_val = comp_val["outcome"]

    # Goals model uses every match (Poisson copes with friendlies).
    y_home_train = train_split["home_goals"]
    y_away_train = train_split["away_goals"]

    if verbose:
        print(f"  Train: {len(train_split):,} | Val: {len(val_split):,}")
        print(f"  Competitive train: {len(comp_train):,} | Competitive val: {len(comp_val):,}")

    # ── 6. Train models on training split ─────────────────────────────────────
    if verbose:
        print("Training outcome model (LightGBM / logistic)...")
    outcome_model = train_outcome_model(X_comp_train, y_out_train)

    if verbose:
        print("Training goals models (Poisson GLM)...")
    home_goals_model, away_goals_model = train_goals_model(
        train_split[FEATURE_COLS], y_home_train, y_away_train
    )

    # ── 7. Find optimal thresholds on validation set ──────────────────────────
    val_probs = predict_outcome_probs(outcome_model, X_comp_val)
    th_home, th_draw = find_optimal_thresholds(val_probs, y_out_val)

    if verbose:
        print(f"  Optimal thresholds: home={th_home:.2f}, draw={th_draw:.2f}")

    # ── 8. Evaluate on validation set ─────────────────────────────────────────
    if verbose:
        print("Evaluating on validation set (2022-2026)...")
    metrics = evaluate_model(
        outcome_model, home_goals_model, away_goals_model,
        X_comp_val, y_out_val,
        comp_val["home_goals"], comp_val["away_goals"],
        th_home=th_home, th_draw=th_draw,
    )
    if verbose:
        print(f"  Accuracy (argmax):  {metrics['accuracy_argmax']:.3f}")
        print(f"  Accuracy (thresh):  {metrics['accuracy_threshold']:.3f}")
        print(f"  Log-loss:           {metrics['log_loss']:.3f}  (random baseline: {1.099:.3f})")
        print(f"  Home goals MAE:     {metrics['home_goals_mae']:.3f}")
        print(f"  Away goals MAE:     {metrics['away_goals_mae']:.3f}")

    # ── 9. Retrain on full dataset ────────────────────────────────────────────
    if verbose:
        print("Retraining on full dataset for final predictions...")
    comp_full = filter_competitive(train_df)
    outcome_model_final = train_outcome_model(comp_full[FEATURE_COLS], comp_full["outcome"])
    home_model_final, away_model_final = train_goals_model(
        train_df[FEATURE_COLS], train_df["home_goals"], train_df["away_goals"]
    )

    # ── 10. Build prediction features for 72 fixtures ─────────────────────────
    if verbose:
        print("Building prediction features for WC 2026 fixtures...")
    pred_features = build_prediction_dataset(fixtures_df, elo_ts, completed)

    # ── 11. Predict ───────────────────────────────────────────────────────────
    if verbose:
        print("Generating predictions...")

    logistic_probs = predict_outcome_probs(outcome_model_final, pred_features)

    home_lambdas, away_lambdas = predict_expected_goals(
        home_model_final, away_model_final, pred_features
    )

    # Convert Dixon-Coles marginals from (home, draw, away) to the
    # canonical (away, draw, home) order so it lines up with the
    # classifier output before ensembling.
    poisson_probs = np.array([
        [a, d, h]
        for h, d, a in (
            scoreline_to_outcome_probs(hl, al)
            for hl, al in zip(home_lambdas, away_lambdas)
        )
    ])

    final_probs = ensemble_probabilities(logistic_probs, poisson_probs, logistic_weight=0.6)

    # WC_WIN_THRESHOLD: deliberately fixed at 0.45 for the *prediction*
    # path even though step 7 tuned data-driven thresholds for the
    # evaluation path. Rationale: the tuned thresholds were fit to a
    # different model (pre-2022 only) and to a different objective
    # (validation accuracy); transferring them to the full-data final
    # model is shaky. 0.45 produces a realistic ~20% draw rate at WC
    # group stage. The tuned values stay informative — they tell us
    # how well-calibrated the validation model is — but they are not
    # applied to the production prediction.
    WC_WIN_THRESHOLD = 0.45
    away_p = final_probs[:, 0]
    home_p = final_probs[:, 2]

    home_goals_pred = []
    away_goals_pred = []
    for hl, al, hw, aw in zip(home_lambdas, away_lambdas, home_p, away_p):
        if hw >= WC_WIN_THRESHOLD:
            result = "H"
        elif aw >= WC_WIN_THRESHOLD:
            result = "A"
        else:
            result = "D"
        hg, ag = scoreline_with_wc_prior(hl, al, result, alpha=0.25)
        home_goals_pred.append(hg)
        away_goals_pred.append(ag)

    # ── 12. Format & save ─────────────────────────────────────────────────────
    output_df = format_output(fixtures_df, final_probs, home_goals_pred, away_goals_pred)
    output_df.to_csv(output_path, index=False)

    if verbose:
        print(f"\nPredictions saved to: {output_path}")
        print_group_summary(output_df)

    return output_df
