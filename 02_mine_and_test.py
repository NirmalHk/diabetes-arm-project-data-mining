"""
Step 2: FP-Growth rule mining + the three hypothesis tests + Figure 1.

Input : output/clean_data.csv, output/item_matrix_focused.csv  (from step 1)
Output: output/demo_to_care_rules.csv, output/fig1_a1c_gap.png, printed results
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import fpgrowth, association_rules

OUT_DIR = "output"
cleanTbl = pd.read_csv(f"{OUT_DIR}/clean_data.csv", keep_default_na=False)
itemMatrix = pd.read_csv(f"{OUT_DIR}/item_matrix_focused.csv").astype(bool)

# ------------------------------------------------------------------ rule mining
MIN_SUPPORT, MIN_CONF, MAX_LEN = 0.01, 0.1, 4
freqSets = fpgrowth(itemMatrix, min_support=MIN_SUPPORT, max_len=MAX_LEN, use_colnames=True)
print(f"FP-Growth: {len(freqSets):,} frequent itemsets")
allRules = association_rules(freqSets, metric="confidence", min_threshold=MIN_CONF)

demoPrefixes = ("race=", "gender=", "age=", "payer_code=")
def onlyDemo(itemSet):
    return all(it.startswith(demoPrefixes) for it in itemSet)
def onlyCare(itemSet):
    return not any(it.startswith(demoPrefixes) for it in itemSet)

keepMask = allRules["antecedents"].apply(onlyDemo) & allRules["consequents"].apply(onlyCare)
demoToCare = allRules[keepMask].sort_values("lift", ascending=False)
print(f"rules kept (demographic/insurance -> care/outcome): {len(demoToCare):,}")
demoToCare.to_csv(f"{OUT_DIR}/demo_to_care_rules.csv", index=False)

def lookupRule(antItems, conItem):
    hit = demoToCare[(demoToCare["antecedents"] == frozenset(antItems)) &
                     (demoToCare["consequents"] == frozenset([conItem]))]
    return hit.iloc[0] if len(hit) else None

print("\nCase-study rules:")
for who in ["race=Caucasian", "race=AfricanAmerican"]:
    r = lookupRule([who, "payer_code=MC"], "A1Cresult=NotOrdered")
    if r is not None:
        print(f"  {{{who}, payer_code=MC}} -> A1Cresult=NotOrdered  "
              f"support={r['support']:.3f} conf={r['confidence']:.3f} lift={r['lift']:.2f}")

# ------------------------------------------------------------------ H1
def groupRate(frame, groupCol, flagCol, flagVal):
    return frame.groupby(groupCol)[flagCol].apply(lambda s: (s == flagVal).mean())

overallRate = (cleanTbl["A1Cresult"] == "NotOrdered").mean()
raceRates = groupRate(cleanTbl, "race", "A1Cresult", "NotOrdered")
raceRates = raceRates.drop("Unknown", errors="ignore")      # unknown race is not a real group
baseGap = raceRates.max() - raceRates.min()
print(f"\nH1  P(A1C not ordered) overall = {overallRate:.3f}")
print(raceRates.round(3).to_string())
print(f"    overall gap (max-min) = {baseGap:.3f}")

SHRINK_RATIO, MIN_STRATUM = 0.5, 1000       # decision rule fixed before looking at results
stratumRows = []
for payer, sub in cleanTbl.groupby("payer_code"):
    if len(sub) < MIN_STRATUM:
        continue
    rates = groupRate(sub, "race", "A1Cresult", "NotOrdered").drop("Unknown", errors="ignore")
    rates = rates[sub["race"].value_counts()[rates.index] >= 100]   # ignore tiny race cells
    gap = rates.max() - rates.min()
    verdict = "shrinks" if gap < SHRINK_RATIO * baseGap else "persists"
    stratumRows.append((payer, len(sub), gap, verdict))
stratumTbl = pd.DataFrame(stratumRows, columns=["payer", "n", "gap", "verdict"]).sort_values("n", ascending=False)
print("\n    payer strata (n >= 1000):")
print(stratumTbl.to_string(index=False))
print(f"    strata that shrink: {(stratumTbl.verdict == 'shrinks').sum()} of {len(stratumTbl)}")

# Figure 1: P(A1C not ordered) by race, overall vs two largest payer strata
bigTwo = stratumTbl["payer"].head(2).tolist()
raceOrder = raceRates.sort_values(ascending=False).index.tolist()
panels = {"Overall": cleanTbl}
for p in bigTwo:
    panels[f"payer={p}"] = cleanTbl[cleanTbl["payer_code"] == p]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
barW = 0.27
for k, (label, frame) in enumerate(panels.items()):
    vals = [(frame[frame["race"] == rc]["A1Cresult"] == "NotOrdered").mean() for rc in raceOrder]
    ax.bar([i + (k - 1) * barW for i in range(len(raceOrder))], vals, barW,
           label=f"{label} (n={len(frame):,})")
ax.set_xticks(range(len(raceOrder)))
ax.set_xticklabels(raceOrder, rotation=20)
ax.set_ylabel("P(A1C test not ordered)")
ax.set_ylim(0, 1)
ax.set_title("A1C testing gap by race persists within payer strata")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig1_a1c_gap.png", dpi=150)

# ------------------------------------------------------------------ H2
print("\nH2  treatment intensity by race (share in 'high' bin):")
for col in ["num_medications_bin", "num_lab_procedures_bin", "time_in_hospital_bin"]:
    r = groupRate(cleanTbl, "race", col, "high").drop("Unknown", errors="ignore")
    print(f"    {col:<26} min={r.min():.3f} ({r.idxmin()})  max={r.max():.3f} ({r.idxmax()})  gap={r.max()-r.min():.3f}")

# ------------------------------------------------------------------ H3
notOrd = cleanTbl[cleanTbl["A1Cresult"] == "NotOrdered"]
ordered = cleanTbl[cleanTbl["A1Cresult"] != "NotOrdered"]
print(f"\nH3  P(readmit<30 | A1C not ordered) = {(notOrd['readmitted'] == '<30').mean():.3f}")
print(f"    P(readmit<30 | A1C ordered)     = {(ordered['readmitted'] == '<30').mean():.3f}")
print("    readmit<30 by race within 'not ordered':")
print(groupRate(notOrd, "race", "readmitted", "<30").round(3).to_string())
unk = cleanTbl[cleanTbl["payer_code"] == "Unknown"]
print(f"\nUnknown-payer readmit<30 = {(unk['readmitted'] == '<30').mean():.3f}  vs overall {(cleanTbl['readmitted'] == '<30').mean():.3f}")
