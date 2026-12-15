# Insurance vs. racial disparities in diabetic inpatient testing (association rule mining)

Course project (ECE data mining, Purdue, Fall 2026). Mines the UCI "Diabetes 130-US Hospitals
1999-2008" data with FP-Growth and tests whether racial gaps in A1C testing persist within
insurance (payer_code) strata.

## Run
    python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python 00_download_data.py        # or place diabetic_data.csv in data/ yourself
    python 01_prepare_data.py         # cleaning + item matrices
    python 02_mine_and_test.py        # FP-Growth, H1-H3, Figure 1  (log: output/results_log.txt)
    python 03_compare_miners.py       # FP-Growth vs Apriori timing (--low also tries support 0.01; heavy)

## Data and license
Dataset: Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). Diabetes 130-US Hospitals for Years
1999-2008 [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J
(CC BY 4.0). The raw data is not redistributed here. Paper: Strack et al. (2014), BioMed Research
International. Code in this repo: MIT License.

## Notes
Association rules show correlation, not causation. Data covers 1999-2008 inpatient stays only.
Exact itemset/rule counts can differ by a few items between pandas/mlxtend versions.
