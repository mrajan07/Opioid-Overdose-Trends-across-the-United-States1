"""
Maya Raghavan, Mahima Rajan, Rishali Vuriti
CSE 163 Autumn 2026
Research Question 1 - Analysis Test File

This file tests the aggregation functions used in the final
analysis with small sample DataFrames.
"""

import pandas as pd

from rq1_analysis import (
    mortality_by_category,
    averages_by_year,
    averages_by_state,
    category_order
)


def test_mortality_by_category() -> None:
    """
    Tests whether average mortality rates are correctly
    calculated for each dispensing category.
    """
    data = pd.DataFrame({
        'Opioid Dispensing Rate (per 100 persons)': [
            'Low', 'Low', 'High', 'High'
        ],
        'Death Rate': [10.0, 20.0, 30.0, 40.0]
    })

    result = mortality_by_category(data)

    assert len(result) == 2
    assert result.loc['Low'] == 15.0
    assert result.loc['High'] == 35.0


def test_averages_by_year() -> None:
    """
    Tests whether average dispensing and mortality rates
    are correctly calculated for each year.
    """
    data = pd.DataFrame({
        'Year': [2020, 2020, 2021, 2021],
        'Opioid Dispensing Rate': [20.0, 40.0, 30.0, 50.0],
        'Death Rate': [10.0, 20.0, 30.0, 40.0]
    })

    result = averages_by_year(data)

    assert len(result) == 2
    assert result.loc[2020, 'Opioid Dispensing Rate'] == 30.0
    assert result.loc[2021, 'Opioid Dispensing Rate'] == 40.0
    assert result.loc[2020, 'Death Rate'] == 15.0
    assert result.loc[2021, 'Death Rate'] == 35.0


def test_averages_by_state() -> None:
    """
    Tests whether average dispensing and mortality rates
    are correctly calculated for each location.
    """
    data = pd.DataFrame({
        'Location': [
            'Alabama', 'Alabama', 'Alaska', 'Alaska'
        ],
        'Opioid Dispensing Rate': [40.0, 60.0, 20.0, 30.0],
        'Death Rate': [20.0, 30.0, 10.0, 20.0]
    })

    result = averages_by_state(data)

    assert len(result) == 2
    assert result.loc['Alabama', 'Opioid Dispensing Rate'] == 50.0
    assert result.loc['Alabama', 'Death Rate'] == 25.0
    assert result.loc['Alaska', 'Opioid Dispensing Rate'] == 25.0
    assert result.loc['Alaska', 'Death Rate'] == 15.0


def test_category_order() -> None:
    """
    Tests whether dispensing categories are ordered correctly
    from lowest to highest average dispensing rate.
    """
    data = pd.DataFrame({
        'Opioid Dispensing Rate (per 100 persons)': [
            'High', 'Low', 'Medium', 'High', 'Low', 'Medium'
        ],
        'Opioid Dispensing Rate': [
            60.0, 20.0, 40.0, 70.0, 30.0, 50.0
        ]
    })

    result = category_order(data)

    assert result == ['Low', 'Medium', 'High']


def main() -> None:
    """
    Runs all tests for the Research Question 1 analysis.

    Calls each testing function and prints a success message
    if all assertions pass.
    """
    test_mortality_by_category()
    test_averages_by_year()
    test_averages_by_state()
    test_category_order()

    print('All RQ1 analysis tests passed!')


if __name__ == '__main__':
    main()
