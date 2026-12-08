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
1. rq1_eda.py -
2. rq1_analysis.py
3. test_rq1 - analysis
4. test_rq1 - analysis
5. rq2_eda -
6. rq2_ analysis
7. test_rq2
8. test_rq2
9. rq3_eda - RQ3 data cleaning and merging, adds the previous-year death rate, makes the RQ3 EDA figures, and writes rq3_merged_data_file.csv.
10. rq3_analysis - persistence baseline, linear regression, and random forest on two feature sets, with a chronological split (train 2019-2021, test 2022-2024). Writes the results tables and figures.
11. test_rq2_eda - Checks the real merged RQ3 dataset (306 rows, no missing values, no negative numbers).
12. test_rq3_analysis - Tests the RQ3 ML functions on made-up data with known answers.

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
1. Running rq3_analysis.py creates:
   
  a) rq3_model_results.csv: test-set MAE, MSE, RMSE, and R² for every model and feature set.

  b) rq3_permutation_importance.csv: feature importance for the best random forest that uses naloxone.

  c) rq3_plot3_yearly_average.png and rq3_plot4_model_comparison.png
