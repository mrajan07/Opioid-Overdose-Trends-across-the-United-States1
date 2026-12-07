"""
CSE 163 PROJECT PART 3
REPORT AND CODE
Mahima Rajan, Rishali Vuriti, Maya Raghavan
Tests for rq3_analysis.py.

The tests use a small made-up dataset so the right answers can be worked
out by hand.
"""

import numpy as np
import pandas as pd

import rq3_analysis
from rq3_analysis import DEATH, NALOXONE, PREV, STATE, YEAR


def make_panel(noise: bool = False) -> pd.DataFrame:
    """
    Builds 10 states x 6 years (2019-2024) of made-up data where every
    state rises by 2 per year. A small repeating wiggle is added if
    noise is True.
    """
    rows = []
    for s in range(10):
        for y in range(2019, 2025):
            wiggle = ((s * 7 + y) % 5) - 2 if noise else 0
            rows.append({
                STATE: f's{s}', YEAR: y,
                DEATH: float(10 + 3 * s + 2 * (y - 2019) + wiggle),
                NALOXONE: round(0.1 * (y - 2018) + 0.05 * s, 3)
            })
    df = pd.DataFrame(rows)
    df[PREV] = df.groupby(STATE)[DEATH].shift(1).fillna(df[DEATH] - 2)
    return df


def test_split_chronological() -> None:
    """
    Tests whether 2019-2021 rows train and 2022-2024 rows test.
    """
    train, test = rq3_analysis.split_chronological(make_panel())

    assert set(train[YEAR]) == {2019, 2020, 2021}
    assert set(test[YEAR]) == {2022, 2023, 2024}
    assert len(train) == len(test) == 30
    assert list(test.index) == list(range(30))


def test_expanding_window_folds() -> None:
    """
    Tests whether each fold trains on earlier years and validates on
    the next year.
    """
    train, _ = rq3_analysis.split_chronological(make_panel())
    folds = rq3_analysis.expanding_window_folds(train)

    assert len(folds) == 2
    for (tr, va), val_year in zip(folds, [2020, 2021]):
        assert set(train.loc[va, YEAR]) == {val_year}
        assert train.loc[tr, YEAR].max() < val_year


def test_metrics() -> None:
    """
    Tests whether MAE, MSE, RMSE and R2 match a hand calculation.
    """
    result = rq3_analysis.metrics(
        np.array([10.0, 20.0, 30.0]), np.array([12.0, 18.0, 33.0])
    )

    assert abs(result['MAE'] - 7 / 3) < 1e-9
    assert abs(result['MSE'] - 17 / 3) < 1e-9
    assert abs(result['RMSE'] - (17 / 3) ** 0.5) < 1e-9
    assert abs(result['R2'] - (1 - 17 / 200)) < 1e-9


def test_make_target() -> None:
    """
    Tests whether the level target is the death rate and the change
    target is the death rate minus last year's.
    """
    data = pd.DataFrame({DEATH: [10.0, 20.0], PREV: [8.0, 25.0]})

    assert list(rq3_analysis.make_target(data, 'level')) == [10.0, 20.0]
    assert list(rq3_analysis.make_target(data, 'change')) == [2.0, -5.0]


def test_to_level() -> None:
    """
    Tests whether change predictions get last year's rate added back
    and level predictions stay the same.
    """
    data = pd.DataFrame({PREV: [10.0, 20.0]})
    pred = np.array([1.0, 2.0])

    assert list(rq3_analysis.to_level(pred, data, 'change')) == [11.0, 22.0]
    assert list(rq3_analysis.to_level(pred, data, 'level')) == [1.0, 2.0]


def test_fit_linear() -> None:
    """
    Tests whether linear regression recovers a known formula,
    death = 2 + 0.5 * prev + 3 * naloxone.
    """
    prev = np.array([10.0, 20.0, 15.0, 30.0, 25.0, 40.0])
    nal = np.array([0.1, 0.5, 0.2, 0.9, 0.3, 0.4])
    train = pd.DataFrame({
        PREV: prev, NALOXONE: nal, DEATH: 2 + 0.5 * prev + 3 * nal
    })

    model = rq3_analysis.fit_linear(train, [PREV, NALOXONE], 'level')

    assert np.allclose(model.coef_, [0.5, 3.0])
    assert abs(model.intercept_ - 2.0) < 1e-8


def test_linear_level_and_change_match() -> None:
    """
    Tests whether linear regression gives the same death rate
    predictions for the level and change targets.
    """
    train, test = rq3_analysis.split_chronological(make_panel(noise=True))
    features = [PREV, NALOXONE]

    preds = []
    for mode in ['level', 'change']:
        model = rq3_analysis.fit_linear(train, features, mode)
        preds.append(
            rq3_analysis.to_level(model.predict(test[features]), test, mode)
        )

    assert np.allclose(preds[0], preds[1])


def test_fit_random_forest() -> None:
    """
    Tests whether the tuned forest has 200 trees and settings that
    come from the search grid.
    """
    train, _ = rq3_analysis.split_chronological(make_panel(noise=True))

    model, params = rq3_analysis.fit_random_forest(
        train, [PREV, NALOXONE], 'level'
    )

    assert model.n_estimators == 200
    assert set(params) == set(rq3_analysis.RF_GRID)
    assert all(v in rq3_analysis.RF_GRID[k] for k, v in params.items())


def test_run_experiments() -> None:
    """
    Tests whether the results table has 7 rows and the baseline and
    linear scores match what the made-up data implies.
    """
    results, predictions, fitted = rq3_analysis.run_experiments(make_panel())

    assert len(results) == 7
    assert len(predictions) == 7
    assert len(fitted) == 6

    base = results[results.model == 'Persistence'].iloc[0]
    assert base.n_train == 0 and base.n_test == 30
    assert abs(base.MAE - 2.0) < 1e-9

    linear = results[results.model == 'Linear Regression']
    assert list(linear.target) == ['level', 'level']
    assert (linear.MAE < 1e-6).all()


def test_rf_importance() -> None:
    """
    Tests whether the importance table has one row per feature,
    sorted from most to least important.
    """
    _, _, fitted = rq3_analysis.run_experiments(make_panel(noise=True))
    key = ('Random Forest', 'B: prev death + naloxone', 'level')

    result = rq3_analysis.rf_importance(fitted, key)

    assert set(result.feature) == {PREV, NALOXONE}
    assert abs(result.builtin_importance.sum() - 1.0) < 1e-9
    assert result.permutation_mae_increase.is_monotonic_decreasing


def main() -> None:
    """
    Runs all tests for the Research Question 3 model.

    Calls each testing function and prints a success message
    if all assertions pass.
    """
    test_split_chronological()
    test_expanding_window_folds()
    test_metrics()
    test_make_target()
    test_to_level()
    test_fit_linear()
    test_linear_level_and_change_match()
    test_fit_random_forest()
    test_run_experiments()
    test_rf_importance()

    print('All RQ3 model tests passed!')


if __name__ == '__main__':
    main()
