"""
Rishali Vuriti, Mahima Rajan, Maya Raghavan
CSE 163 A
Research Question 2

This program tests for rq2_analysis.py
"""

import pandas as pd
from rq2_analysis import assign_opioid_groups, summarize_groups


def make_test_data() -> pd.DataFrame:
    """
    Create a small DataFrame to test the RQ2 analysis.
    """
    data = {
        "Year": [2019, 2020] * 4,
        "Location": [
            "A", "A", "B", "B",
            "C", "C", "D", "D"
        ],
        "Death Rate": [8, 8, 6, 6, 2, 2, 4, 4],
        "Opioid Dispensing Rate": [
            10, 10, 20, 20, 30, 30, 40, 40
        ],
        "Naloxone Dispensing Rate": [
            1, 1, 2, 2, 1, 1, 2, 2
        ]
    }

    return pd.DataFrame(data)


def test_assign_opioid_groups() -> None:
    """
    Test that states are assigned to the correct opioid groups.
    """
    data = make_test_data()

    grouped, median_rate = assign_opioid_groups(data)

    assert median_rate == 25

    assert list(
        grouped[grouped["Location"] == "A"]["Opioid Group"]
    ) == ["Lower", "Lower"]

    assert list(
        grouped[grouped["Location"] == "B"]["Opioid Group"]
    ) == ["Lower", "Lower"]

    assert list(
        grouped[grouped["Location"] == "C"]["Opioid Group"]
    ) == ["Higher", "Higher"]

    assert list(
        grouped[grouped["Location"] == "D"]["Opioid Group"]
    ) == ["Higher", "Higher"]


def test_summarize_groups() -> None:
    """
    Test that group averages and correlations are calculated correctly.
    """
    data = make_test_data()

    grouped, median_rate = assign_opioid_groups(data)
    summary = summarize_groups(grouped)

    lower = summary[summary["Opioid Group"] == "Lower"]
    higher = summary[summary["Opioid Group"] == "Higher"]

    assert list(lower["Number of States"]) == [2]
    assert list(higher["Number of States"]) == [2]

    assert list(lower["Number of Observations"]) == [4]
    assert list(higher["Number of Observations"]) == [4]

    assert list(lower["Average Opioid Rate"]) == [15.0]
    assert list(higher["Average Opioid Rate"]) == [35.0]

    assert round(list(lower["Correlation"])[0], 5) == -1.0
    assert round(list(higher["Correlation"])[0], 5) == 1.0
