# Does insurance explain away racial gaps in diabetic testing?

Final project for my data mining class (ECE, Purdue, Fall 2026). I took ~70k diabetic hospital
stays, mined them with FP-Growth, and asked one question: **if Hispanic and Black patients get an
A1C test less often, is that just because of what insurance they have, or does the gap stick around
even when you hold insurance fixed?**

Short answer: mostly it sticks around. Longer answer below, including the parts that didn't work out
the way I expected.

## Why I cared

A1C is the standard blood test for how well someone's diabetes is controlled. Whether it gets
ordered during a hospital stay shouldn't depend on your race. If a gap shows up, the fix depends on
the cause: a gap driven by insurance points at coverage and billing, a gap that survives controlling
for insurance points at clinical decision-making. Past work has found racial gaps in diabetes care
(Chin et al., 2004), so I wanted to see if this dataset shows one and whether insurance explains it.

## The data

[UCI Diabetes 130-US Hospitals, 1999-2008](https://archive.ics.uci.edu/dataset/296)
(Strack et al., 2014): 101,766 inpatient encounters, 50 columns, CC BY 4.0. Raw data is not in this
repo, `00_download_data.py` pulls it.

Cleaning went like this:

| Step | Rows left |
|---|---|
| Raw file | 101,766 |
| Drop `weight` (97% missing) and 12 near-constant drug columns | 101,766 |
| One encounter per patient (earliest one) | 71,518 |
| Remove patients who died or went to hospice (readmission means nothing there) | 69,973 |
| Drop 3 rows with unknown gender | **69,970** |

Then I grouped diagnoses into 8 ICD-9 categories, binned 8 numeric columns into low/medium/high,
and collapsed any category under 1% into "Other". Two things bit me:

- **A1C "None" doesn't mean missing, it means the test wasn't ordered.** That's the whole thing I'm
  studying, so I kept it as its own value (`NotOrdered`). Fun gotcha: pandas silently reads the word
  "None" back in as NaN when you reload a CSV, so I renamed it.
- A few columns (prior-year ER/outpatient/inpatient visits) are over 85% zeros, and
  `number_diagnoses` is capped by the billing system, so quantile bins collapsed. I used fixed
  cutpoints for those.

## Method

Each stay becomes a set of items like `race=Hispanic`, `payer_code=MC`, `A1Cresult=NotOrdered`.
I mined rules of the form demographics/insurance → testing/care/outcome with FP-Growth (mlxtend),
`min_support=0.01`, `max_len=4`, `min_confidence=0.1`, then kept only rules with demographic or
insurance items on the left and care or outcome items on the right (13,804 rules).

The real test: take a rule's confidence on everyone, then recompute it inside each insurance group.
I wrote the decision rule *before* looking at results: the gap **shrinks** if, inside a payer group
(at least 1,000 stays, ignoring race cells under 100 people), it falls below 50% of the overall gap.
Otherwise it **persists**.

## Results

### H1: is there a testing gap by race, and does insurance explain it?

Overall, 81.6% of stays never got an A1C test. By race: Caucasian 82.5%, Other 78.1%,
African American 79.5%, Hispanic 73.7%. That's an 8.8-point gap between the highest and lowest.

| Payer group (n) | Gap | Verdict |
|---|---|---|
| Overall (69,970) | 0.088 | baseline |
| Medicare (19,782) | 0.084 | persists |
| Unknown payer (30,414) | 0.095 | persists (wider) |
| HM (3,984) | 0.014 | shrinks |
| BC (3,397) | 0.008 | shrinks |
| SP (3,303) | 0.126 | persists |
| MD (2,165) | 0.048 | persists (barely) |

Across all 10 payer groups with at least 1,000 stays, **8 persist and 2 shrink** (HM and BC). The two
biggest groups cover 71.7% of patients and the gap doesn't move. So insurance explains some of it in
some payer groups, but not the main story.

![A1C testing gap by race, overall and within the two biggest payer groups](output/fig1_a1c_gap.png)

A couple of the actual mined rules say the same thing: `{race=Caucasian, payer_code=MC} →
{A1Cresult=NotOrdered}` has confidence 0.848, and the African American version is 0.843, both close to
their overall numbers (0.825 and 0.795). Hispanic patients are only 1.6% of the data, so they never
clear the support threshold inside a single payer group. That's why the grouped table carries the
conclusion and not the mined rules alone.

### H2: do treatment intensity gaps show up too?

Yes, smaller. The share of patients in the "high" medication-count bin ranges from 20.2% (Hispanic)
to 30.4% (Caucasian), a 10.2-point gap. Lab procedures (4.3 pts) and length of stay (4.9 pts) are
smaller. I only did this as a quick check, not a full stratified study.

### H3: does skipping the test mean more 30-day readmissions?

Barely. 9.1% were readmitted within 30 days when A1C wasn't ordered vs 8.4% when it was, so the
direction matches what I guessed but it's a 0.7-point difference and I never ran a significance
test. I'd call it weakly supported at best. Note: an earlier draft of my analysis had these two
numbers swapped, which flipped the conclusion. I caught it when I rebuilt everything from scratch for
this repo, so the numbers here are the ones the code actually produces.

### FP-Growth vs Apriori

I expected FP-Growth to win everywhere. It didn't:

| min_support | FP-Growth | Apriori | Itemsets |
|---|---|---|---|
| 0.10 | 0.72s | 0.51s | 2,757 |
| 0.05 | 1.56s | 1.30s | 6,707 |
| 0.01 | ~4.5s | ran out of memory in my earlier run | 25,689 |

At high support Apriori is actually a bit faster. At 0.01, the level I needed to keep small groups
visible, Apriori's candidate generation blew up on memory while FP-Growth was fine. (`python
03_compare_miners.py --low` lets you try it yourself, it's heavy.)

## Limitations

- Correlation, not causation. A race-linked gap could be hospital, region, or how sick people were.
- No severity measure beyond diagnosis category and procedure counts.
- 1999-2008, diabetic inpatient stays only. Might not hold for today or for outpatient care.
- 40-50% of `payer_code` is missing. The "Unknown payer" group isn't random either: its 30-day
  readmission rate is 9.9% vs 9.0% overall, so it probably skews toward uninsured or self-pay.

## Run it yourself

```
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python 00_download_data.py       # or drop diabetic_data.csv into data/
python 01_prepare_data.py        # cleaning + item matrices
python 02_mine_and_test.py       # FP-Growth, H1-H3, the figure  (log in output/results_log.txt)
python 03_compare_miners.py      # FP-Growth vs Apriori timing
```

Exact itemset and rule counts can differ by a handful between pandas/mlxtend versions.

## AI use

I used Claude for help planning the analysis, writing and debugging the code, and drafting the
report. This was allowed for the project and is disclosed in the report itself.

## References

- Strack et al. (2014). Impact of HbA1c Measurement on Hospital Readmission Rates. *BioMed Research International.*
- Clore, Cios, DeShazo & Strack (2014). Diabetes 130-US Hospitals for Years 1999-2008 [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J
- Agrawal & Srikant (1994). Fast Algorithms for Mining Association Rules. VLDB.
- Han, Pei & Yin (2000). Mining Frequent Patterns without Candidate Generation. ACM SIGMOD.
- Chin et al. (2004). Racial disparities in diabetes care processes, outcomes, and treatment intensity. *Medical Care.*

Code is MIT licensed. Data is CC BY 4.0 (not redistributed here).
