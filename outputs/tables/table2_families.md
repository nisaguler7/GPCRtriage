**Table 2. Per-family discrimination, calibration and the operating point in use.**

| family | n pos | prev. | AUROC | null | AP | thresh. | TPR | FPR | prec. | enrich. | flags | ECE raw / cal. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gs | 57 | 0.310 | 0.810 | 0.572 | 0.715 | 0.42 | 0.667 | 0.165 | 0.644 | 2.08 | 59 | 0.161 / 0.080 |
| Gi/o | 137 | 0.745 | 0.674 | 0.589 | 0.850 | 0.80 | 0.409 | 0.149 | 0.889 | 1.19 | 63 | 0.209 / 0.065 |
| Gq/11 | 116 | 0.630 | 0.648 | 0.575 | 0.751 | 0.71 | 0.379 | 0.162 | 0.800 | 1.27 | 55 | 0.248 / 0.075 |
| G12/13 | 34 | 0.185 | 0.706 | 0.584 | 0.429 | 0.35 | 0.500 | 0.140 | 0.447 | 2.42 | 38 | 0.135 / 0.025 |

Columns, in order: positives, prevalence, AUROC, the 95th percentile of the permutation null, average precision, the flag threshold, true- and false-positive rate at it, precision, enrichment over the base rate, the number of orphans flagged, and expected calibration error before and after isotonic calibration. 'n pos' counts every receptor annotated with that family, primary or secondary, which is what a per-family head is trained against; it is deliberately not the primary-class count quoted elsewhere (Gs 38, Gi/o 105, Gq/11 72, G12/13 11), and the gap is largest for G12/13 because it is almost never a receptor's primary coupling. Out-of-fold, family-grouped CV on 184 labelled receptors. Thresholds are chosen per family under a 0.2 false-positive budget and are NOT comparable between families, so a score of 0.5 means something different in each row. ECE is from the nested run, where the isotonic fit lives inside the inner folds.
