"""
Maya Raghavan, Mahima Rajan, Rishali Vuriti
CSE 163 Autumn 2026
Opioid Dispensing and Overdose Mortality - Research Question 1

This file compares opioid dispensing rates and drug overdose
mortality rates across states, years, and dispensing categories
from 2019 to 2024.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

from rq1_eda import load_data, merge_data


MORTALITY_FILE = 'Drug Overdose Mortality by State.csv'
DISPENSING_FILE = 'State Opioid Dispensing Rates.csv'
OUTPUT_FOLDER = 'rq1_results'


def mortality_by_category(data: pd.DataFrame) -> pd.Series:
    """
    Takes the merged DataFrame and returns the average drug
    overdose mortality rate for each opioid dispensing category.
    """
    category = 'Opioid Dispensing Rate (per 100 persons)'

    return data.groupby(category)['Death Rate'].mean()


def averages_by_year(data: pd.DataFrame) -> pd.DataFrame:
    """
    Takes the merged DataFrame and returns the average opioid
    dispensing and overdose mortality rates for each year.
    """
    return data.groupby('Year')[
        ['Opioid Dispensing Rate', 'Death Rate']
    ].mean()


def averages_by_state(data: pd.DataFrame) -> pd.DataFrame:
    """
    Takes the merged DataFrame and returns the average opioid
    dispensing and overdose mortality rates for each location.
    """
    return data.groupby('Location')[
        ['Opioid Dispensing Rate', 'Death Rate']
    ].mean()


def category_order(data: pd.DataFrame) -> list[str]:
    """
    Takes the merged DataFrame and returns dispensing category
    names ordered from lowest to highest average dispensing rate.
    """
    category = 'Opioid Dispensing Rate (per 100 persons)'

    averages = data.groupby(category)[
        'Opioid Dispensing Rate'
    ].mean()

    return averages.sort_values().index.tolist()


def plot_mortality_by_category(data: pd.DataFrame) -> None:
    """
    Takes the merged DataFrame and creates a bar chart comparing
    average overdose mortality rates across dispensing categories.
    Categories are ordered from lowest to highest dispensing rate.
    """
    averages = mortality_by_category(data)
    order = category_order(data)

    averages = averages.loc[order]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(averages.index, averages)

    ax.set_title('Average Overdose Mortality by Dispensing Category')
    ax.set_xlabel('Opioid Prescriptions Dispensed per 100 People')
    ax.set_ylabel('Average Deaths per 100,000 People')

    plt.setp(ax.get_xticklabels(), rotation=20, ha='right')

    fig.tight_layout()

    fig.savefig(
        os.path.join(
            OUTPUT_FOLDER,
            'mortality_by_dispensing_category.png'
        )
    )

    plt.close(fig)


def plot_state_averages(averages: pd.DataFrame) -> None:
    """
    Takes a DataFrame of average dispensing and mortality rates
    by location and saves a scatter plot comparing the rates.

    Each point represents one state or Washington, D.C.,
    averaged across the six years of the study period.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(
        averages['Opioid Dispensing Rate'],
        averages['Death Rate'],
        alpha=0.7
    )

    ax.set_title('Average Dispensing and Mortality Rates by State')
    ax.set_xlabel('Average Prescriptions per 100 People')
    ax.set_ylabel('Average Deaths per 100,000 People')

    fig.tight_layout()

    fig.savefig(
        os.path.join(OUTPUT_FOLDER, 'state_average_relationship.png')
    )

    plt.close(fig)


def plot_category_distribution(data: pd.DataFrame) -> None:
    """
    Takes the merged DataFrame and creates a box plot showing
    the distribution of overdose mortality rates within each
    opioid dispensing category.
    """
    category = 'Opioid Dispensing Rate (per 100 persons)'
    order = category_order(data)

    distributions = []

    for name in order:
        group = data[data[category] == name]
        distributions.append(group['Death Rate'])

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.boxplot(distributions)

    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels(order, rotation=20, ha='right')

    ax.set_title('Overdose Mortality Distribution by Dispensing Category')
    ax.set_xlabel('Opioid Prescriptions Dispensed per 100 People')
    ax.set_ylabel('Deaths per 100,000 People')

    fig.tight_layout()

    fig.savefig(
        os.path.join(OUTPUT_FOLDER, 'mortality_distribution.png')
    )

    plt.close(fig)


def main() -> None:
    """
    Runs the final analysis for Research Question 1.

    Loads and merges the CDC datasets, calculates average
    rates by year, location, and dispensing category,
    and generates visualizations.
    """
    mortality, dispensing = load_data(
        MORTALITY_FILE, DISPENSING_FILE
    )

    merged = merge_data(mortality, dispensing)

    categories = mortality_by_category(merged)
    yearly = averages_by_year(merged)
    states = averages_by_state(merged)

    order = category_order(merged)

    print('Research Question 1 Results')

    print()
    print('Average mortality by dispensing category:')
    print(categories.loc[order].round(2))

    print()
    print('Average dispensing and mortality rates by year:')
    print(yearly.round(2))

    print()
    print('Average dispensing and mortality rates by state:')
    print(states.round(2))

    print()
    print('Five locations with the highest average dispensing rates:')
    print(states.sort_values(
        'Opioid Dispensing Rate', ascending=False
    ).head().round(2))

    print()
    print('Five locations with the highest average mortality rates:')
    print(states.sort_values(
        'Death Rate', ascending=False
    ).head().round(2))

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    plot_mortality_by_category(merged)
    plot_state_averages(states)
    plot_category_distribution(merged)

    print()
    print('Files saved in:', OUTPUT_FOLDER)


if __name__ == '__main__':
    main()
