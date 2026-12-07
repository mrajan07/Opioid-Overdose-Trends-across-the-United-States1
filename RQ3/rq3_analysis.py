"""
CSE 163 PROJECT
PART 3: REPORT AND CODE
Mahima Rajan, Rishali Vuriti, Maya Raghavan
Research Question 3: Can naloxone dispensing data predict state drug
overdose mortality?

Reads rq3_merged_data_file.csv (made by rq3_eda.py) and compares:
  - a persistence baseline (this year = last year)
  - multiple linear regression
  - random forest regression
on two feature sets, so we can see whether naloxone adds anything
beyond last year's mortality:
  A: prev-year death rate only
  B: prev-year death rate + naloxone dispensing rate

Split is chronological: train 2019-2021, test 2022-2024.
Linear regression predicts the death rate directly ("level"). Random
forest is run both ways: "level" and the year-over-year change ("change",
added back to last year's rate). Metrics are always computed on the death
rate itself.

Outputs: rq3_analysis_results.csv, rq3_permutation_importance.csv, and
three figures:
  rq3_plot2_actual_vs_pred.png    actual vs predicted, both models
  rq3_plot3_yearly_average.png    average death rate by year, actual vs models
  rq3_plot4_model_comparison.png  test MAE with and without naloxone

Figure colors follow the model: linear regression = blue,
random forest = orange, persistence baseline = gray.
"""

from typing import Any
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV

DATA_FILE = "rq3_merged_data_file.csv"
STATE = "state"
YEAR = "year"
DEATH = "death_rate_per_100000"
NALOXONE = "naloxone_dispensing_rate_per_100"
PREV = "prev_year_death_rate_per_100000"

TRAIN_YEARS = [2019, 2020, 2021]
TEST_YEARS = [2022, 2023, 2024]
SEED = 42

FEATURE_SETS = {
    "A: prev death only": [PREV],
    "B: prev death + naloxone": [PREV, NALOXONE],
}

RF_GRID = {
    "n_estimators": [200],
    "max_depth": [2, 3, 5],
    "min_samples_leaf": [5, 10, 20],
}
"""
Type aliases used throughout the file.
ModelKey: (model name, feature set name, target mode), for example
("Random Forest", "B: prev death + naloxone", "level")
Predictions: for each model, the test rows and the predicted death rates
FittedModels: for each model, the fitted model, its input columns, and the
test rows it is scored on
"""
ModelKey = tuple[str, str, str]
Predictions = dict[ModelKey, tuple[pd.DataFrame, np.ndarray]]
FittedModels = dict[ModelKey, tuple[Any, list[str], pd.DataFrame]]


def load_data(path: str = DATA_FILE) -> pd.DataFrame:
    """
    Load the merged state-year data, sorted by state and year.
    """
    return pd.read_csv(path).sort_values([STATE, YEAR]).reset_index(drop=True)


def split_chronological(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split by time: TRAIN_YEARS rows train, TEST_YEARS rows test.
    """
    train = df[df[YEAR].isin(TRAIN_YEARS)].reset_index(drop=True)
    test = df[df[YEAR].isin(TEST_YEARS)].reset_index(drop=True)
    return train, test


def expanding_window_folds(
    train: pd.DataFrame,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Time-ordered CV folds: train on years before year k, validate on year k.
    Returns (train_positions, validation_positions) pairs for GridSearchCV.
    """
    years = sorted(train[YEAR].unique())
    folds = []
    for k in range(1, len(years)):
        tr = np.where(train[YEAR] < years[k])[0]
        va = np.where(train[YEAR] == years[k])[0]
        folds.append((tr, va))
    return folds


def metrics(
    y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray
) -> dict[str, float]:
    """Return MAE, MSE, RMSE and R2 for the predictions."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": r2_score(y_true, y_pred),
    }


def make_target(train: pd.DataFrame, mode: str) -> np.ndarray:
    """Training target: the death rate ("level") or its change ("change")."""
    if mode == "change":
        return (train[DEATH] - train[PREV]).to_numpy()
    return train[DEATH].to_numpy()


def to_level(pred: np.ndarray, frame: pd.DataFrame, mode: str) -> np.ndarray:
    """Convert predictions to death rates (adds last year's for "change")."""
    return pred + frame[PREV].to_numpy() if mode == "change" else pred


def fit_linear(
    train: pd.DataFrame, features: list[str], mode: str
) -> LinearRegression:
    """Fit a linear regression on the training rows."""
    model = LinearRegression()
    model.fit(train[features], make_target(train, mode))
    return model


def fit_random_forest(
    train: pd.DataFrame, features: list[str], mode: str
) -> tuple[RandomForestRegressor, dict[str, int]]:
    """
    Fit a random forest, tuning its settings with time-ordered CV.

    Returns the best forest (refit on all training rows) and its settings.
    """
    search = GridSearchCV(
        RandomForestRegressor(random_state=SEED),
        RF_GRID,
        cv=expanding_window_folds(train),
        scoring="neg_mean_absolute_error",
    )
    search.fit(train[features], make_target(train, mode))
    return search.best_estimator_, search.best_params_


def run_experiments(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, Predictions, FittedModels]:
    """
    Fit and score every model, feature set and target on the test years.
    Returns the results table, the predictions and the fitted models.
    """
    rows: list[dict[str, Any]] = []
    predictions: Predictions = {}
    fitted: FittedModels = {}

    # Persistence baseline (no training) on the full test set
    _, test_all = split_chronological(df)
    rows.append({"model": "Persistence", "features": "prev death (copied)",
                 "target": "-", "n_train": 0, "n_test": len(test_all),
                 "best_params": "",
                 **metrics(test_all[DEATH], test_all[PREV])})
    predictions[("Persistence", "A: prev death only", "-")] = (
        test_all, test_all[PREV].to_numpy())

    for fs_name, features in FEATURE_SETS.items():
        train, test = split_chronological(df)
        # Linear regression: level only. With last year's death rate as a
        # feature, a "change" target gives identical predictions.
        # Random forest: both targets, since they differ for trees.
        for name, mode in (("Linear Regression", "level"),
                           ("Random Forest", "level"),
                           ("Random Forest", "change")):
            if name == "Linear Regression":
                model, p = fit_linear(train, features, mode), ""
            else:
                model, params = fit_random_forest(train, features, mode)
                p = str(params)
            pred = to_level(model.predict(test[features]), test, mode)
            rows.append({"model": name, "features": fs_name,
                         "target": mode, "n_train": len(train),
                         "n_test": len(test), "best_params": p,
                         **metrics(test[DEATH], pred)})
            predictions[(name, fs_name, mode)] = (test, pred)
            fitted[(name, fs_name, mode)] = (model, features, test)

    results = pd.DataFrame(rows)
    return results, predictions, fitted


def rf_importance(fitted: FittedModels, key: ModelKey) -> pd.DataFrame:
    """
    Built-in and permutation importance of a fitted forest (test years).
    Returns one row per feature, most important first.
    """
    model, features, test = fitted[key]
    mode = key[2]
    y = make_target(test, mode)
    perm = permutation_importance(
        model, test[features], y, n_repeats=50, random_state=SEED,
        scoring="neg_mean_absolute_error")
    return pd.DataFrame({
        "feature": features,
        "builtin_importance": model.feature_importances_,
        "permutation_mae_increase": perm.importances_mean,
        "permutation_std": perm.importances_std,
    }).sort_values("permutation_mae_increase", ascending=False)


# Matplotlib's default colors, kept consistent across figures by model
LR_COLOR = "tab:blue"       # linear regression
RF_COLOR = "tab:orange"     # random forest
BASE_COLOR = "tab:gray"     # persistence baseline

LR_B: ModelKey = ("Linear Regression", "B: prev death + naloxone", "level")
RF_B: ModelKey = ("Random Forest", "B: prev death + naloxone", "level")

DPI = 200


def save(
    fig: Figure,
    path: str,
    rect: tuple[float, float, float, float] | None = None,
) -> None:
    """
    Tidy the layout, save the figure to `path`, and close it.
    `rect` (left, bottom, right, top) leaves room for a figure-level title.
    """
    if rect:
        fig.tight_layout(rect=rect)
    else:
        fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_actual_vs_predicted(
    predictions: Predictions,
    results: pd.DataFrame,
    path: str = "rq3_plot1_actual_vs_pred.png",
) -> None:
    """
    Plot actual vs. predicted test-year death rates, one panel per model.
    """
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharex=True, sharey=True)
    panels = [(LR_B, "Linear regression", LR_COLOR),
              (RF_B, "Random forest", RF_COLOR)]
    top = 0
    for key, _, _ in panels:
        test, pred = predictions[key]
        top = max(top, test[DEATH].max(), pred.max())
    top = np.ceil(top / 10) * 10

    for ax, (key, name, color) in zip(axes, panels):
        test, pred = predictions[key]
        ax.scatter(test[DEATH], pred, color=color, alpha=0.6)
        ax.plot([0, top], [0, top], "k--", label="Perfect prediction")
        mae = results[(results.model == key[0]) & (results.features == key[1])
                      & (results.target == key[2])].MAE.iloc[0]
        ax.set_title(f"{name} (test MAE {mae:.2f})")
        ax.set_xlabel("Actual death rate (per 100,000)")
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_aspect("equal")
        ax.legend(loc="upper left")
    axes[0].set_ylabel("Predicted death rate (per 100,000)")
    fig.suptitle("Actual vs. predicted death rates, test years 2022-2024 "
                 "(last year's rate + naloxone)")
    save(fig, path, rect=(0, 0, 1, 0.97))


def plot_yearly_average(
    df: pd.DataFrame,
    predictions: Predictions,
    path: str = "rq3_plot2_yearly_average.png",
) -> None:
    """Plot average death rate by year: actual vs. each model's predictions."""
    fig, ax = plt.subplots(figsize=(6, 4))
    actual = df.groupby(YEAR)[DEATH].mean()
    ax.plot(actual.index, actual.values, color="black", marker="o",
            label="Actual")
    for key, name, color in ((LR_B, "Linear regression", LR_COLOR),
                             (RF_B, "Random forest", RF_COLOR)):
        test, pred = predictions[key]
        avg = pd.Series(pred).groupby(test[YEAR].to_numpy()).mean()
        x = [TRAIN_YEARS[-1]] + list(avg.index)
        y = [actual[TRAIN_YEARS[-1]]] + list(avg.values)
        ax.plot(x, y, color=color, marker="o", label=name)
    ax.axvline(TRAIN_YEARS[-1] + 0.5, color="gray", linestyle=":",
               label="Start of test years")
    ax.set_xticks(range(2019, 2025))
    ax.set_xlabel("Year")
    ax.set_ylabel("Average death rate across states (per 100,000)")
    ax.set_title("Average overdose death rate: actual vs. model predictions\n"
                 "Models predict continued growth; actual rates flatten, "
                 "then drop in 2024", fontsize=10)
    ax.legend()
    save(fig, path)


def plot_model_comparison(
    results: pd.DataFrame, path: str = "rq3_plot3_model_comparison.png"
) -> None:
    """
    Bar chart of test MAE per model: without (solid) vs. with naloxone.
    """
    def mae(model: str, target: str, fs: str) -> float:
        """Test MAE for a model and target; fs is feature set "A" or "B"."""
        r = results[(results.model == model) & (results.target == target)
                    & (results.features.str.startswith(fs))]
        return r.MAE.iloc[0]

    groups = [("Persistence\n(same as last year)", None, BASE_COLOR),
              ("Linear\nregression", ("Linear Regression", "level"), LR_COLOR),
              ("Random forest\n(level)", ("Random Forest", "level"), RF_COLOR),
              ("Random forest\n(change)", ("Random Forest", "change"),
               RF_COLOR)]
    persistence = results[results.model == "Persistence"].MAE.iloc[0]

    fig, ax = plt.subplots(figsize=(6.5, 4))
    w = 0.36
    for i, (label, spec, color) in enumerate(groups):
        if spec is None:
            bars = [(i, persistence, True)]
        else:
            bars = [(i - w / 2, mae(*spec, "A"), True),
                    (i + w / 2, mae(*spec, "B"), False)]
        for x, value, solid in bars:
            width = 0.5 if spec is None else w
            ax.bar(x, value, width=width, facecolor=color
                   if solid else "white",
                   edgecolor=color, hatch=None if solid else "////")
            ax.text(x, value + 0.1, f"{value:.2f}", ha="center", va="bottom")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylabel("Test MAE (deaths per 100,000)\nlower is better")
    ax.set_ylim(0, max(results.MAE) * 1.45)
    ax.legend(handles=[Patch(facecolor="gray", edgecolor="gray",
                             label="Last year's death rate only"),
                       Patch(facecolor="white", edgecolor="gray", hatch="////",
                             label="Last year's death rate + naloxone")],
              loc="upper left")
    ax.set_title("Adding naloxone did not improve predictions\n"
                 "Test years 2022-2024; every trained model is beaten by the "
                 "persistence baseline", fontsize=10)
    save(fig, path)


def main() -> None:
    """Run every model, print and save the results, and draw the figures."""
    df = load_data()
    print(f"Loaded {df.shape[0]} rows; train {TRAIN_YEARS}, test {TEST_YEARS}")

    results, predictions, fitted = run_experiments(df)
    show = results.drop(columns="best_params").round(3)
    print("\n=== Test-set performance (death rate per 100,000) ===")
    print(show.to_string(index=False))
    results.to_csv("rq3_model_results.csv", index=False)
    print("\n=== Naloxone ablation (change in test MAE vs. feature set A) ===")
    for (name, mode), grp in results[results.model != "Persistence"].groupby(
            ["model", "target"]):
        base = grp[grp.features.str.startswith("A")].MAE.iloc[0]
        for _, r in grp.iterrows():
            if not r.features.startswith("A"):
                print(f"{name:18s} {mode:6s} {r.features:26s} "
                      f"MAE {r.MAE:.3f} vs {base:.3f}  ({r.MAE - base:+.3f})")
    rf = results[(results.model == "Random Forest")
                 & (~results.features.str.startswith("A"))]
    best = rf.sort_values("MAE").iloc[0]
    best_key = ("Random Forest", best.features, best.target)
    print(f"\nBest naloxone Random Forest: {best_key}, "
          f"params {best.best_params}")
    imp = rf_importance(fitted, best_key)
    print(imp.round(4).to_string(index=False))
    imp.to_csv("rq3_permutation_importance.csv", index=False)
    plot_actual_vs_predicted(predictions, results)
    plot_yearly_average(df, predictions)
    plot_model_comparison(results)
    print("\nSaved rq3_model_results.csv, rq3_permutation_importance.csv "
          "and rq3_plot1..3 figures")


if __name__ == "__main__":
    main()
