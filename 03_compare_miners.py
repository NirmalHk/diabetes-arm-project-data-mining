"""
Step 3: FP-Growth vs Apriori timing on the focused item matrix.

Usage:  python 03_compare_miners.py            (safe: support 0.10 and 0.05 only)
        python 03_compare_miners.py --low      (also tries 0.01; Apriori may use many GB of RAM)
"""
import sys
import time
import pandas as pd
from mlxtend.frequent_patterns import fpgrowth, apriori

itemMatrix = pd.read_csv("output/item_matrix_focused.csv").astype(bool)
supportLevels = [0.10, 0.05] + ([0.01] if "--low" in sys.argv else [])

print(f"{'min_support':>11} {'algorithm':>10} {'seconds':>8} {'itemsets':>9}")
for level in supportLevels:
    for algoName, algoFunc in [("FP-Growth", fpgrowth), ("Apriori", apriori)]:
        startTime = time.time()
        found = algoFunc(itemMatrix, min_support=level, max_len=4, use_colnames=True)
        print(f"{level:>11} {algoName:>10} {time.time() - startTime:>8.2f} {len(found):>9,}")
if 0.01 not in supportLevels:
    fpStart = time.time()
    fpLow = fpgrowth(itemMatrix, min_support=0.01, max_len=4, use_colnames=True)
    print(f"{0.01:>11} {'FP-Growth':>10} {time.time() - fpStart:>8.2f} {len(fpLow):>9,}   (Apriori skipped; run with --low)")
