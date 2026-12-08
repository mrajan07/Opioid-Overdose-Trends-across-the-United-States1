# Opioid-Overdose-Trends-across-the-United-States1
Opioid Overdose Trends across the United States

Rishali Vuriti, Maya Raghavan, Mahima Rajan

CSE 163 A
This project combines three CDC state-level datasets (2019-2024) to study how opioid dispensing, naloxone dispensing, and drug overdose mortality relate. It answers three research questions (see the report for details):

Do states with higher opioid prescription rates have higher drug overdose mortality rates?
Is higher naloxone dispensing associated with lower overdose mortality, and does this differ between states with higher and lower opioid dispensing?
Can naloxone dispensing data predict overdose mortality across states?

Requirements:
1. Python 3.10 or newer
2. Pandas
3. numpy
4. matplotlib
5. scikit-learn
6. seaborn

Data:
Download the three CDC datasets and save them in the repository root using the filenames below:

1) Dataset: Drug Overdose Mortality by State
   Link:
   Save As: Drug Overdose Mortality by State.csv
2) Opioid dispensing rates by state
   Link: 
   Save As: State Opioid Dispensing Rates.csv
3) Naloxone dispensing rates by state
   Link:
   Save As: State Naloxone Dispensing Rates.csv

Files:
1. rq1_eda.py - Loads, cleans, and merges the opioid dispensing and drug overdose mortality datasets. Calculates summary statistics and Pearson correlation, generates exploratory visualizations, and saves the merged dataset as rq1_merged_data_file.csv.
2. rq1_analysis.py - Analyzes the relationship between opioid dispensing and overdose mortality by comparing mortality across dispensing categories, calculating state and yearly averages, and generating visualizations.
3. test_rq1 - analysis - Tests the data cleaning and merging functions in rq1_eda.py using sample DataFrames with known expected values, including matching state-year observations and handling whitespace in location names.
4. test_rq1 - analysis - Tests the functions in rq1_analysis.py that calculate mortality averages by dispensing category, yearly averages, state averages, and dispensing category ordering using sample data with known values.
   
6. rq2_eda.py - Cleans and combines the three CDC datasets, then saves the merged data as rq2_combined.csv.
7. rq2_analysis.py - Groups states by opioid dispensing rates and analyzes the relationship between naloxone dispensing and overdose mortality.
8. test_rq2_eda.py - Tests the data cleaning and merging functions in rq2_eda.py using sample DataFrames.
9. test_rq2_analysis.py - Tests the grouping and summary functions in rq2_analysis.py using sample data with known values.
    
11. rq3_eda - RQ3 data cleaning and merging, adds the previous-year death rate, makes the RQ3 EDA figures, and writes rq3_merged_data_file.csv.
12. rq3_analysis - persistence baseline, linear regression, and random forest on two feature sets, with a chronological split (train 2019-2021, test 2022-2024). Writes the results tables and figures.
13. test_rq2_eda - Checks the real merged RQ3 dataset (306 rows, no missing values, no negative numbers).
14. test_rq3_analysis - Tests the RQ3 ML functions on made-up data with known answers.

How to reproduce the results:
1. Install the requirements and download the data
2. Run the scripts in this order:
   
   a) rq1_eda.py

   b) rq1_analysis.py

   c) rq2_eda.py
   
   d) rq2_analysis.py
   
   e) rq3_eda.py

   f) rq3_analysis.py
4. Run the tests:
   a) test_rq1_eda.py
   
   b) test_rq1_analysis.py
   
   c) test_rq2_eda.py
   
   d) test_rq2_analysis.py
   
   e) test_rq3_eda.py
   
   f) test_rq3_analysis.py

Outputs:

1. Running rq1_eda.py creates:

a) rq1_merged_data_file.csv - Merged opioid dispensing and drug overdose mortality dataset containing 306 state-year observations from 2019 to 2024.

b) dispensing_vs_mortality.png - Scatter plot comparing opioid dispensing rates and drug overdose mortality rates.

c) yearly_trends.png - Line plots showing changes in average opioid dispensing and drug overdose mortality rates from 2019 to 2024.

2. Running rq1_analysis.py creates:

a) mortality_by_dispensing_category.png - Bar chart comparing average drug overdose mortality rates across four opioid dispensing categories.

b) mortality_distribution.png - Box plot comparing the distribution of drug overdose mortality rates across opioid dispensing categories.

c) state_average_relationship.png - Scatter plot comparing average opioid dispensing and drug overdose mortality rates for all 50 across the 6 year period.

1. Running rq2_eda.py creates:

   a) rq2_combined.csv: Cleaned and merged dataset containing opioid dispensing, naloxone dispensing, and drug overdose mortality rates for 2019–2024 across 51 locations.

2. Running rq2_analysis.py displays:

   a) The median opioid dispensing rate used to divide locations into higher and lower groups.

   b) A group summary comparing the average opioid dispensing rate, average naloxone dispensing rate, average drug overdose death rate, and correlation for each group.
   
3. Running rq3_analysis.py creates:
   
  a) rq3_model_results.csv: test-set MAE, MSE, RMSE, and R² for every model and feature set.

  b) rq3_permutation_importance.csv: feature importance for the best random forest that uses naloxone.

  c) rq3_plot3_yearly_average.png and rq3_plot4_model_comparison.png
