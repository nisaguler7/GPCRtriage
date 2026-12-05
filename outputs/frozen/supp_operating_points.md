## a  The two false-positive budgets

metric | Gs (0.1) | Gi/o (0.1) | Gq/11 (0.1) | G12/13 (0.1) | Gs (0.2) | Gi/o (0.2) | Gq/11 (0.2) | G12/13 (0.2)
--- | --- | --- | --- | --- | --- | --- | --- | ---
threshold | 0.571 | 0.857 | 0.800 | 0.500 | 0.417 | 0.800 | 0.714 | 0.348
TPR | 0.491 | 0.277 | 0.112 | 0.265 | 0.667 | 0.409 | 0.379 | 0.500
FPR | 0.071 | 0.064 | 0.029 | 0.040 | 0.165 | 0.149 | 0.162 | 0.140
precision | 0.757 | 0.927 | 0.867 | 0.600 | 0.644 | 0.889 | 0.800 | 0.447
enrichment | 2.44 | 1.24 | 1.37 | 3.25 | 2.08 | 1.19 | 1.27 | 2.42
labeled receptors flagged | 37 | 41 | 15 | 15 | 59 | 63 | 55 | 38
orphans flagged | 25 | 15 | 1 | 11 | 37 | 20 | 15 | 19

budget | status | mean families per orphan | assays for the 75 orphans | orphans unflagged
--- | --- | --- | --- | ---
0.1 | prespecified | 0.693 | 52 of 300 | 31
0.2 | exploratory | 1.213 | 91 of 300 | 11

## b  Family-grouped bootstrap intervals

family | n pos | AUROC [95 %] | AP [95 %] | Brier change [95 %] | ECE change [95 %]
--- | --- | --- | --- | --- | ---
Gs | 57 | 0.810 [0.714, 0.885] | 0.715 [0.519, 0.851] | -0.033 [-0.078, +0.014] | -0.120 [-0.167, -0.009]
Gi/o | 137 | 0.674 [0.589, 0.774] | 0.850 [0.778, 0.922] | -0.054 [-0.125, -0.010] | -0.143 [-0.230, -0.028]
Gq/11 | 116 | 0.648 [0.529, 0.732] | 0.751 [0.670, 0.844] | -0.126 [-0.209, -0.043] | -0.216 [-0.329, -0.096]
G12/13 | 34 | 0.706 [0.541, 0.802] | 0.429 [0.228, 0.630] | -0.056 [-0.101, -0.015] | -0.095 [-0.148, -0.037]

Supplementary Table S13 | The two false-positive budgets, and how precisely each per-family quantity is estimated. (a) Both budgets as columns rather than a sweep with a chosen point. 0.10 was declared before any calibration was measured; 0.20 was chosen after seeing the cross-validated sweep and its effect on the 75-orphan deliverable, so it is a tuned operating point and is labelled exploratory. The last rows are what makes the choice arguable rather than arbitrary: at 0.10 the Gq/11 flag fires for one orphan of 75 and 31 orphans receive no panel at all, against 11 at 0.20. (b) Family-grouped bootstrap over 45 cross-validation groups, resampling whole groups rather than receptors, since receptor-level resampling would break the dependence the grouping exists to handle. The calibration change is measured on the nested scores, not on the isotonic map fitted to the scores it is then scored on. G12/13 has 34 positives and its intervals are correspondingly wide. Read against the permutation nulls in Table 1, only Gs has an AUROC interval that lies wholly above its own null; the point estimates of all four exceed it.
