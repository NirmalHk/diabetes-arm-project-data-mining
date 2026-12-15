"""
Step 1: clean the raw UCI diabetes file and build the item matrices.

Input : data/diabetic_data.csv  (raw UCI file, 101,766 rows x 50 cols)
Output: output/clean_data.csv           readable cleaned table
        output/item_matrix_full.csv     one-hot items, all columns
        output/item_matrix_focused.csv  one-hot items, demographics + care/outcome only
"""
import os
import numpy as np
import pandas as pd

RAW_PATH = "data/diabetic_data.csv"
OUT_DIR = "output"
os.makedirs(OUT_DIR, exist_ok=True)

# na_filter=False so pandas keeps the literal text "None" in A1Cresult / max_glu_serum
rawTable = pd.read_csv(RAW_PATH, na_filter=False)
print("raw rows/cols:", rawTable.shape)
stageLog = [("Raw UCI file", len(rawTable), rawTable.shape[1])]

# ---- 1. drop weight and near-constant columns --------------------------------
tbl = rawTable.replace("?", np.nan)
dropCols = ["weight"]
for colName in tbl.columns:
    topShare = tbl[colName].value_counts(normalize=True, dropna=False).iloc[0]
    if colName not in ("weight",) and topShare >= 0.998:
        dropCols.append(colName)
print("dropping near-constant / empty columns:", dropCols)
tbl = tbl.drop(columns=dropCols)
stageLog.append(("Dropped weight + near-constant cols", len(tbl), tbl.shape[1]))

# ---- 2. one encounter per patient (earliest encounter_id) --------------------
tbl = tbl.sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first")
stageLog.append(("One encounter per patient", len(tbl), tbl.shape[1]))

# ---- 3. remove expired / hospice discharges ----------------------------------
endOfLifeCodes = [11, 13, 14, 19, 20, 21]
tbl = tbl[~tbl["discharge_disposition_id"].isin(endOfLifeCodes)]
stageLog.append(("Removed expired/hospice discharges", len(tbl), tbl.shape[1]))

# ---- 4. drop the 3 rows with unknown gender ----------------------------------
tbl = tbl[tbl["gender"].isin(["Male", "Female"])]
stageLog.append(("Dropped unknown-gender rows", len(tbl), tbl.shape[1]))

# ---- 5. drop ids and the two secondary diagnoses -----------------------------
tbl = tbl.drop(columns=["encounter_id", "patient_nbr", "diag_2", "diag_3"])

# ---- 6. ICD-9 primary diagnosis -> clinical group ----------------------------
def icd9Group(codeText):
    if pd.isna(codeText):
        return "Other"
    codeText = str(codeText)
    if codeText.startswith(("V", "E")):
        return "Other"
    val = float(codeText)
    if np.floor(val) == 250:
        return "Diabetes"
    if 390 <= val <= 459 or val == 785:
        return "Circulatory"
    if 460 <= val <= 519 or val == 786:
        return "Respiratory"
    if 520 <= val <= 579 or val == 787:
        return "Digestive"
    if 800 <= val <= 999:
        return "Injury"
    if 710 <= val <= 739:
        return "Musculoskeletal"
    if 580 <= val <= 629 or val == 788:
        return "Genitourinary"
    if 140 <= val <= 239:
        return "Neoplasms"
    return "Other"

tbl["diag_1"] = tbl["diag_1"].apply(icd9Group)

# ---- 7. missing text categories ----------------------------------------------
# NOTE: "NotOrdered" (not "None") because pandas re-reads the word "None" as NaN.
for colName in ["max_glu_serum", "A1Cresult"]:
    tbl[colName] = tbl[colName].replace("None", "NotOrdered")
for colName in ["race", "payer_code", "medical_specialty"]:
    tbl[colName] = tbl[colName].fillna("Unknown")

# ---- 8. bin numeric columns ---------------------------------------------------
def tertileBins(series, rawSeries):
    # cutpoints are the 33rd/66th percentiles of the full raw file, so bins don't shift after filtering
    lo, hi = rawSeries.quantile([1 / 3, 2 / 3])
    return pd.cut(series, bins=[-np.inf, lo, hi, np.inf], labels=["low", "medium", "high"])

def manualBins(series, edges, labels):
    return pd.cut(series, bins=edges, labels=labels, right=True, include_lowest=True)

tbl["time_in_hospital_bin"] = tertileBins(tbl["time_in_hospital"], rawTable["time_in_hospital"])
tbl["num_lab_procedures_bin"] = tertileBins(tbl["num_lab_procedures"], rawTable["num_lab_procedures"])
tbl["num_medications_bin"] = tertileBins(tbl["num_medications"], rawTable["num_medications"])
tbl["num_procedures_bin"] = manualBins(tbl["num_procedures"], [-1, 0, 1, 100], ["low", "medium", "high"])
# prior-year visit counts are >85% zero, so quantiles would collapse: use fixed cutpoints
for colName in ["number_outpatient", "number_emergency", "number_inpatient"]:
    tbl[colName + "_bin"] = manualBins(tbl[colName], [-1, 0, 2, 1000], ["low", "medium", "high"])
# number_diagnoses is capped near 9 by the billing system: fixed cutpoints again
tbl["number_diagnoses_bin"] = manualBins(tbl["number_diagnoses"], [0, 5, 8, 100], ["low", "medium", "high"])

numericCols = ["time_in_hospital", "num_lab_procedures", "num_medications", "num_procedures",
               "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
tbl = tbl.drop(columns=numericCols)

# ---- 9. collapse categories under 1% into "Other" ----------------------------
drugCols = ["metformin", "repaglinide", "nateglinide", "glimepiride", "glipizide", "glyburide",
            "pioglitazone", "rosiglitazone", "acarbose", "insulin", "glyburide-metformin"]
# drug dose-change columns keep every level (Up/Down are clinically meaningful even if rare)
keepAsIs = {"readmitted", "A1Cresult", "max_glu_serum", "gender", "age", "change", "diabetesMed"} | set(drugCols)
tbl = tbl.astype(object)
for colName in tbl.columns:
    if colName in keepAsIs or colName.endswith("_bin"):
        continue
    shares = tbl[colName].value_counts(normalize=True)
    rareVals = shares[shares < 0.01].index
    tbl[colName] = tbl[colName].where(~tbl[colName].isin(rareVals), "Other")
for colName in tbl.columns:                       # ids stored as ints -> strings for items
    tbl[colName] = tbl[colName].astype(str)

assert tbl.isna().sum().sum() == 0
print("\nStage log (rows, cols):")
for stage, nRows, nCols in stageLog:
    print(f"  {stage:<40} {nRows:>8,} {nCols:>4}")
print("final cleaned table:", tbl.shape)
tbl.to_csv(f"{OUT_DIR}/clean_data.csv", index=False)

# ---- 10. one-hot item matrices -----------------------------------------------
fullItems = pd.get_dummies(tbl, prefix_sep="=").astype(bool)
fullItems.to_csv(f"{OUT_DIR}/item_matrix_full.csv", index=False)
print("full item matrix:", fullItems.shape)

demoCols = ["race", "gender", "age", "payer_code"]
careCols = ["A1Cresult", "max_glu_serum", "num_lab_procedures_bin", "num_medications_bin",
            "num_procedures_bin", "time_in_hospital_bin", "number_outpatient_bin",
            "number_emergency_bin", "number_inpatient_bin", "readmitted"]
focusedItems = pd.get_dummies(tbl[demoCols + careCols], prefix_sep="=").astype(bool)
focusedItems.to_csv(f"{OUT_DIR}/item_matrix_focused.csv", index=False)
print("focused item matrix:", focusedItems.shape)
