"""
Rishali Vuriti, Mahima Rajan, Maya Raghavan
CSE 163 A
Research Question 2

This program compares naloxone dispensing and overdose death
rates between states with higher and lower opioid dispensing rates.
"""

import pandas as pd


def assign_opioid_groups(
    combined: pd.DataFrame
) -> tuple[pd.DataFrame, float]:
    """
    Divide states into higher and lower opioid dispensing groups
    based on the median of their average opioid dispensing rates.
    """
    state_rates = combined.groupby("Location")[
        "Opioid Dispensing Rate"
    ].mean()

    median_rate = state_rates.median()

    groups = {}

    for state in state_rates.index:
        if state_rates[state] > median_rate:
            groups[state] = "Higher"
        else:
            groups[state] = "Lower"

    combined["Opioid Group"] = combined["Location"].map(groups)

    return combined, median_rate


def summarize_groups(grouped: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate average rates and correlations for each group.
    """
    results = []

    for group in ["Lower", "Higher"]:
        group_data = grouped[grouped["Opioid Group"] == group]

        results.append({
            "Opioid Group": group,
            "Number of States": group_data["Location"].nunique(),
            "Number of Observations": len(group_data),
            "Average Opioid Rate": group_data[
                "Opioid Dispensing Rate"
            ].mean(),
            "Average Naloxone Rate": group_data[
                "Naloxone Dispensing Rate"
            ].mean(),
            "Average Death Rate": group_data["Death Rate"].mean(),
            "Correlation": group_data["Naloxone Dispensing Rate"].corr(
                group_data["Death Rate"]
            )
        })

    return pd.DataFrame(results)


def main() -> None:
    """
    Run the RQ2 analysis.
    """
    combined = pd.read_csv("rq2_combined.csv")

    grouped, median_rate = assign_opioid_groups(combined)

    print("Median State Opioid Dispensing Rate:")
    print(median_rate)

    print("\nGroup Summary:")
    print(summarize_groups(grouped).to_string(index=False))


if __name__ == "__main__":
    main()
