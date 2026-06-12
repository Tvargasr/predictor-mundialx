"""
Modelling layer: outcome classifier, goal regressor, evaluation, backtest.

Two complementary models are trained on the engineered features:

  * **Outcome model** — 3-class classifier (away/draw/home) trained on
    competitive (non-friendly) matches only. LightGBM if available,
    falls back to an L2-logistic-regression pipeline. Output is
    probability-calibrated with isotonic regression.
  * **Goals model** — two independent Poisson GLMs (statsmodels) for
    home- and away-goal rates, blended at scoreline level with a
    Dixon-Coles (1997) low-score correction.

Top-level utilities also expose:

  * :func:`ensemble_probabilities` — convex combination of the outcome
    classifier and the Dixon-Coles scoreline marginals.
  * :func:`scoreline_with_wc_prior` — argmax scoreline subject to a
    required result (H/D/A), blending the Poisson PMF with the empirical
    WC scoreline distribution.
  * :func:`backtest_world_cups` — walk-forward replay on past WC group
    stages, used to validate that fixes don't degrade accuracy.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import log_loss, accuracy_score
from scipy.stats import poisson

try:
    import lightgbm as lgb
    _LGBM_AVAILABLE = True
except ImportError:
    _LGBM_AVAILABLE = False

from src.features import FEATURE_COLS, build_training_dataset, build_prediction_dataset
from src.elo import compute_elo_timeseries

# Feature subsets the Poisson GLMs use. Each home/away model is fed an
# asymmetric view: the team's own attack signals plus the opponent's
# defensive signals.
POISSON_HOME_FEATURES = [
    "elo_home", "elo_away", "elo_diff", "is_neutral",
    "home_recent_goals_scored", "away_recent_goals_conceded",
    "home_form_goal_diff", "h2h_home_avg_goals",
    "home_tournament_pts", "home_tournament_gd",
]
POISSON_AWAY_FEATURES = [
    "elo_away", "elo_home", "is_neutral",
    "away_recent_goals_scored", "home_recent_goals_conceded",
    "away_form_goal_diff", "h2h_away_avg_goals",
    "away_tournament_pts", "away_tournament_gd",
]

# Dixon-Coles ρ — controls the low-score correction (Dixon & Coles 1997).
# Positive ρ deflates 1-1 outcomes and inflates 0-0/1-0/0-1; the empirical
# football literature converges around 0.10–0.15.
DIXON_COLES_RHO = 0.13

# Empirical scoreline frequencies from WC matches 1994–2022 (≈500 games),
# used as a soft prior to nudge the Poisson argmax towards realistic
# football scorelines. Values are auto-normalized below to sum to 1.0.
_WC_SCORELINE_PRIORS_RAW: dict[tuple[int, int], float] = {
    (1, 0): 0.1120, (2, 1): 0.1080, (1, 1): 0.1020,
    (0, 1): 0.0960, (0, 0): 0.0780, (2, 0): 0.0700,
    (1, 2): 0.0680, (0, 2): 0.0580, (2, 2): 0.0480,
    (3, 0): 0.0360, (3, 1): 0.0320, (0, 3): 0.0300,
    (1, 3): 0.0240, (2, 3): 0.0200, (3, 2): 0.0200,
    (4, 0): 0.0180, (4, 1): 0.0140, (1, 4): 0.0080,
    (3, 3): 0.0080, (6, 1): 0.0080, (0, 4): 0.0060,
    (5, 0): 0.0060, (4, 2): 0.0040, (2, 4): 0.0040,
    (2, 5): 0.0040, (7, 0): 0.0040,
}
_PRIOR_TOTAL = sum(_WC_SCORELINE_PRIORS_RAW.values())
# Normalize so blending with the model via (1-α)·p_model + α·p_prior is
# meaningful — both summands live on the same probability scale.
WC_SCORELINE_PRIORS: dict[tuple[int, int], float] = {
    k: v / _PRIOR_TOTAL for k, v in _WC_SCORELINE_PRIORS_RAW.items()
}


def filter_competitive(df: pd.DataFrame) -> pd.DataFrame:
    """Drop friendly matches (case-insensitive substring on 'friendly')."""
    return df[~df["tournament"].str.contains("riendly", case=False, na=False)].copy()


def _dixon_coles_tau(i: int, j: int, lh: float, la: float, rho: float) -> float:
    """
    Dixon-Coles τ correction (1997) applied only to the four lowest-score
    cells. Scales the independent-Poisson joint pmf to better match the
    empirical over-representation of 0-0/1-0/0-1 and under-representation
    of 1-1 in football. All other (i, j) return 1.0 (no correction).
    """
    if i == 0 and j == 0:
        return 1.0 - lh * la * rho
    elif i == 1 and j == 0:
        return 1.0 + la * rho
    elif i == 0 and j == 1:
        return 1.0 + lh * rho
    elif i == 1 and j == 1:
        return 1.0 - rho
    return 1.0


def train_outcome_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> object:
    """
    Train the 3-class outcome model with isotonic calibration on top.

    Uses LightGBM (gradient-boosted trees) when available — handles
    feature interactions natively, no scaling needed. Falls back to an
    L2-regularised logistic regression pipeline (StandardScaler + LR)
    with GridSearchCV over C ∈ {0.01, 0.1, 1, 5}.

    Calibration is via :class:`CalibratedClassifierCV` (isotonic) on a
    3-fold TimeSeriesSplit so calibration data is always older than the
    held-out fold being calibrated.
    """
    if _LGBM_AVAILABLE:
        base = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=6,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
        )
        tscv = TimeSeriesSplit(n_splits=3, gap=200)
        calibrated = CalibratedClassifierCV(base, method="isotonic", cv=tscv)
        calibrated.fit(X_train[FEATURE_COLS], y_train)
        return calibrated

    # Fallback path — no LightGBM available.
    base = LogisticRegression(
        solver="lbfgs", class_weight="balanced",
        max_iter=2000, random_state=42,
    )
    tscv = TimeSeriesSplit(n_splits=3, gap=100)
    pipe = Pipeline([("scaler", StandardScaler()), ("lr", base)])
    gs = GridSearchCV(pipe, {"lr__C": [0.01, 0.1, 1.0, 5.0]},
                      cv=tscv, scoring="neg_log_loss", n_jobs=-1)
    gs.fit(X_train[FEATURE_COLS], y_train)
    calibrated = CalibratedClassifierCV(gs.best_estimator_, method="isotonic", cv=3)
    calibrated.fit(X_train[FEATURE_COLS], y_train)
    return calibrated


def train_goals_model(
    X_train: pd.DataFrame,
    y_home_train: pd.Series,
    y_away_train: pd.Series,
) -> tuple:
    """
    Fit the home- and away-goal Poisson GLMs (statsmodels).
    Returns the two fitted GLMResults objects.
    """
    X_h = sm.add_constant(X_train[POISSON_HOME_FEATURES])
    X_a = sm.add_constant(X_train[POISSON_AWAY_FEATURES])

    home_model = sm.GLM(
        y_home_train, X_h, family=sm.families.Poisson()
    ).fit(disp=False)

    away_model = sm.GLM(
        y_away_train, X_a, family=sm.families.Poisson()
    ).fit(disp=False)

    return home_model, away_model


def predict_outcome_probs(model, X: pd.DataFrame) -> np.ndarray:
    """
    Predict 3-class probabilities. Output column order matches the
    label encoding used throughout the pipeline:
    ``[P(away_win), P(draw), P(home_win)]`` (classes 0, 1, 2).
    """
    return model.predict_proba(X[FEATURE_COLS])


def predict_expected_goals(
    home_model,
    away_model,
    X: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (home_lambdas, away_lambdas) — Poisson rates per match."""
    X_h = sm.add_constant(X[POISSON_HOME_FEATURES], has_constant="add")
    X_a = sm.add_constant(X[POISSON_AWAY_FEATURES], has_constant="add")
    return np.array(home_model.predict(X_h)), np.array(away_model.predict(X_a))


def find_optimal_thresholds(
    probs_val: np.ndarray,
    y_val: pd.Series,
) -> tuple[float, float]:
    """
    Grid search over (home_threshold, draw_threshold) that maximises
    accuracy on the validation predictions.

    These thresholds are used by :func:`evaluate_model` only — the
    prediction pipeline applies a fixed ``WC_WIN_THRESHOLD`` instead.
    """
    best_acc = 0.0
    best_th_h, best_th_d = 0.45, 0.25
    y_arr = np.array(y_val)

    for th_h in np.arange(0.35, 0.65, 0.02):
        for th_d in np.arange(0.18, 0.38, 0.02):
            preds = predict_with_thresholds(probs_val, th_h, th_d)
            acc = accuracy_score(y_arr, preds)
            if acc > best_acc:
                best_acc = acc
                best_th_h, best_th_d = th_h, th_d

    return float(best_th_h), float(best_th_d)


def predict_with_thresholds(
    probs: np.ndarray,
    th_home: float = 0.45,
    th_draw: float = 0.25,
) -> np.ndarray:
    """
    Convert ``(n, 3)`` probability array → class labels using priority
    thresholds rather than plain argmax.

    Priority order:

    1. If ``P(home) ≥ th_home`` → predict home win (class 2).
    2. Else if ``P(draw) ≥ th_draw`` and ``P(draw) ≥ P(away)`` → draw (1).
    3. Otherwise → away win (class 0).

    This favours decisive predictions when the model is confident in a
    home win, while still admitting draws as a fallback when the draw
    probability is competitive — a better fit for the real ~24% draw
    rate than the naïve argmax (which under-predicts draws because they
    rarely dominate either home or away in a 3-class softmax).
    """
    preds = []
    for away_p, draw_p, home_p in probs:
        if home_p >= th_home:
            preds.append(2)
        elif draw_p >= th_draw and draw_p >= away_p:
            preds.append(1)
        else:
            preds.append(0)
    return np.array(preds)


def scoreline_to_outcome_probs(
    home_lambda: float,
    away_lambda: float,
    max_goals: int = 10,
    rho: float = DIXON_COLES_RHO,
) -> tuple[float, float, float]:
    """
    P(home_win), P(draw), P(away_win) by summing the Dixon-Coles–
    corrected joint Poisson pmf over an 11×11 scoreline grid and
    normalising. Output order is (home, draw, away).
    """
    home_win = draw = away_win = 0.0
    for i in range(max_goals + 1):
        p_i = poisson.pmf(i, home_lambda)
        for j in range(max_goals + 1):
            p = p_i * poisson.pmf(j, away_lambda) * _dixon_coles_tau(i, j, home_lambda, away_lambda, rho)
            if i > j:
                home_win += p
            elif i == j:
                draw += p
            else:
                away_win += p
    total = home_win + draw + away_win
    return home_win / total, draw / total, away_win / total


def scoreline_with_wc_prior(
    home_lambda: float,
    away_lambda: float,
    result: str,
    alpha: float = 0.25,
    max_goals: int = 8,
    rho: float = DIXON_COLES_RHO,
) -> tuple[int, int]:
    """
    Most-probable scoreline consistent with a required `result`
    ('H'/'D'/'A'), blending the Dixon-Coles–corrected Poisson pmf with
    the empirical WC scoreline prior:

        score(i, j) = (1 - α) · p_model(i, j) + α · p_prior(i, j)

    `alpha` controls how much the historical prior pulls the argmax
    toward common football scorelines (0 = pure model, 1 = pure prior).
    The current default of 0.25 was tuned by hand to avoid the
    Poisson model's tendency to over-pick 1-1.
    """
    best_p = -1.0
    best_i, best_j = (1, 0) if result == "H" else (1, 1) if result == "D" else (0, 1)

    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            # Skip scorelines inconsistent with the required result.
            if result == "H" and i <= j:
                continue
            if result == "D" and i != j:
                continue
            if result == "A" and i >= j:
                continue

            p_model = (
                poisson.pmf(i, home_lambda)
                * poisson.pmf(j, away_lambda)
                * _dixon_coles_tau(i, j, home_lambda, away_lambda, rho)
            )
            p_prior = WC_SCORELINE_PRIORS.get((i, j), 0.0)
            p = (1 - alpha) * p_model + alpha * p_prior

            if p > best_p:
                best_p = p
                best_i, best_j = i, j

    return best_i, best_j


def lambda_to_scoreline(
    home_lambda: float,
    away_lambda: float,
    max_goals: int = 8,
    rho: float = DIXON_COLES_RHO,
) -> tuple[int, int]:
    """
    Unconstrained argmax of the Dixon-Coles–corrected joint pmf — the
    single most likely scoreline ignoring any result requirement.
    """
    best_p = -1.0
    best_i, best_j = 1, 0
    for i in range(max_goals + 1):
        p_i = poisson.pmf(i, home_lambda)
        for j in range(max_goals + 1):
            p = p_i * poisson.pmf(j, away_lambda) * _dixon_coles_tau(i, j, home_lambda, away_lambda, rho)
            if p > best_p:
                best_p = p
                best_i, best_j = i, j
    return best_i, best_j


def ensemble_probabilities(
    logistic_probs: np.ndarray,
    poisson_probs: np.ndarray,
    logistic_weight: float = 0.6,
) -> np.ndarray:
    """
    Convex combination of the outcome model and the Dixon-Coles scoreline
    marginals, renormalised row-wise. Both inputs must share the
    ``[away, draw, home]`` column order.
    """
    combined = logistic_weight * logistic_probs + (1 - logistic_weight) * poisson_probs
    return combined / combined.sum(axis=1, keepdims=True)


def evaluate_model(
    outcome_model,
    home_goals_model,
    away_goals_model,
    X_test: pd.DataFrame,
    y_outcome_test: pd.Series,
    y_home_test: pd.Series,
    y_away_test: pd.Series,
    th_home: float = 0.45,
    th_draw: float = 0.25,
) -> dict:
    """
    Compute headline metrics on a held-out set: accuracy under both the
    naïve argmax and the threshold rule, multinomial log-loss, and MAE
    on each team's goal-rate forecast vs. actual goals.
    """
    probs = predict_outcome_probs(outcome_model, X_test)
    preds_argmax = np.argmax(probs, axis=1)
    preds_thresh = predict_with_thresholds(probs, th_home, th_draw)

    acc_argmax = accuracy_score(y_outcome_test, preds_argmax)
    acc_thresh = accuracy_score(y_outcome_test, preds_thresh)
    ll = log_loss(y_outcome_test, probs, labels=[0, 1, 2])

    home_lambda, away_lambda = predict_expected_goals(
        home_goals_model, away_goals_model, X_test
    )
    home_mae = float(np.mean(np.abs(home_lambda - y_home_test.values)))
    away_mae = float(np.mean(np.abs(away_lambda - y_away_test.values)))

    return {
        "accuracy_argmax": acc_argmax,
        "accuracy_threshold": acc_thresh,
        "log_loss": ll,
        "home_goals_mae": home_mae,
        "away_goals_mae": away_mae,
    }


def backtest_world_cups(
    results_df: pd.DataFrame,
    years: list[int] = [2010, 2014, 2018, 2022],
) -> pd.DataFrame:
    """
    Walk-forward backtest on past WC group stages.

    For each `year`:
      1. Train on everything strictly before that WC.
      2. Build features for the group-stage matches (June of that year).
      3. Score argmax accuracy, multinomial log-loss, and per-team goal MAE.

    Years with too little training data (<500 feature rows) are skipped.
    """
    results_rows = []

    for year in years:
        # WC 2022 was played in Nov–Dec (Qatar); all others started in
        # June. Use a calendar-wide window and restrict by tournament
        # tag so the group stage gets isolated cleanly either way.
        cutoff = pd.Timestamp(f"{year}-05-01")
        wc_end = pd.Timestamp(f"{year + 1}-01-01")

        train_df = results_df[results_df["date"] < cutoff].copy()
        all_wc_matches = results_df[
            results_df["home_score"].notna() &
            (results_df["date"] >= cutoff) &
            (results_df["date"] < wc_end) &
            (results_df["tournament"] == "FIFA World Cup")
        ].copy().sort_values("date")
        # Group stage = first 48 matches in 2010/2014/2018 (8 groups of 4,
        # 6 matches each) or first 48 in 2022 (8 groups of 4). The older
        # 1998-2006 format also yields 48. Take the first 48 by date.
        wc_matches = all_wc_matches.head(48).copy()

        if len(wc_matches) == 0:
            continue

        print(f"\nBacktesting {year} WC ({len(wc_matches)} group stage matches)...")

        elo_ts = compute_elo_timeseries(train_df)
        all_features = build_training_dataset(train_df, elo_ts, start_date="2000-01-01")

        if len(all_features) < 500:
            continue

        # Outcome model: competitive matches only.
        comp_features = filter_competitive(all_features)
        X_comp = comp_features[FEATURE_COLS]
        y_out = comp_features["outcome"]

        # Goals model: all matches (Poisson copes fine with friendlies).
        X_all = all_features[FEATURE_COLS]
        y_home = all_features["home_goals"]
        y_away = all_features["away_goals"]

        outcome_model = train_outcome_model(X_comp, y_out)
        home_model, away_model = train_goals_model(X_all, y_home, y_away)

        wc_feat_df = build_prediction_dataset(wc_matches, elo_ts, train_df)
        hg = wc_matches["home_score"].astype(float).values
        ag = wc_matches["away_score"].astype(float).values
        wc_feat_df["home_goals"] = hg
        wc_feat_df["away_goals"] = ag
        wc_feat_df["outcome"] = np.where(hg > ag, 2, np.where(hg < ag, 0, 1))

        X_wc = wc_feat_df[FEATURE_COLS]
        y_outcome_actual = wc_feat_df["outcome"]

        probs = predict_outcome_probs(outcome_model, X_wc)
        preds = np.argmax(probs, axis=1)
        acc = accuracy_score(y_outcome_actual, preds)
        ll = log_loss(y_outcome_actual, probs, labels=[0, 1, 2])

        home_lam, away_lam = predict_expected_goals(home_model, away_model, X_wc)
        home_mae = float(np.mean(np.abs(home_lam - wc_feat_df["home_goals"].values)))
        away_mae = float(np.mean(np.abs(away_lam - wc_feat_df["away_goals"].values)))

        results_rows.append({
            "year": year,
            "n_matches": len(wc_feat_df),
            "accuracy": round(acc, 3),
            "log_loss": round(ll, 3),
            "home_goals_mae": round(home_mae, 3),
            "away_goals_mae": round(away_mae, 3),
        })
        print(f"  Accuracy: {acc:.3f} | Log-loss: {ll:.3f} | MAE home: {home_mae:.3f} away: {away_mae:.3f}")

    return pd.DataFrame(results_rows)
