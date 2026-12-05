# Paper numbers: where each one comes from

Frozen at tag **`paper-v1`**. Every number below is reproducible from the artefact named beside it at
that tag. If a number is not in this list, it is not a paper number - do not quote it.

**Reporting order** (see the README's reporting hierarchy): per-family output is primary, the
conformal set is the calibrated statement, top-1 and macro-F1 are a secondary convenience. Never
quote top-1 without the per-family numbers beside it.

Regenerate everything with: `python train.py` → `python -m models.multilabel --refit` →
`python predict_orphans.py` → the `evaluate_*.py` scripts → `python evidence_table.py` →
`python freeze_counts.py` → `python -m models.assay_burden` → `python -m models.operating_points`
→ `python -m models.distance_strata` → `python provenance_table.py` → `python cohort_crosswalk.py`
→ `python figures.py`.

**Then check it, rather than trusting this file.** Three commands, and all three must pass before
a number is quoted anywhere:

| command | what it holds together |
| --- | --- |
| `python freeze_counts.py --check` | the artefacts against the published Table 1 |
| `python -m tests.test_frozen_counts` + `test_crosswalk` + `test_exclusions` | the artefacts against each other |
| `python verify_manuscript.py` | **the manuscript against the artefacts** |

The last one is the one that was missing. The reviewer's first point was a table and a text that
disagreed, and nothing in the repository could have caught it: the tests checked artefacts, and the
manuscript was assembled by hand. `verify_manuscript.py` recomputes each quoted value from its
artefact, requires the exact string in the document, checks Table 1 and Table 2 cell by cell, and
keeps a denylist of superseded values so a reverted paragraph cannot quietly restore one.
`AGENTGPCR_REPR` may be left unset; `train.py` falls back to `config.SELECTED_REPR` and
`predict_orphans.py` restores the trained value from `outputs/representation.json`.

## Dataset

| number | value | artefact |
| --- | --- | --- |
| receptors / labelled / orphans | 259 / 184 / 75 | `data/feature_store.h5` (`data.feature_engineering`) |
| cohort rule, per receptor, with the reason | 287 rows: 184 labelled / 75 prediction / 28 excluded | `outputs/frozen/crosswalk.csv` |
| excluded, with reason | GPR79, pseudogene | `data/raw/excluded_pseudogenes.tsv` |
| representation | `ICL2+TM5in+TM6in`, dim 3840 | `outputs/representation.json`, `config.SELECTED_REPR` |
| primary-class counts | Gs 38, Gi/o 105, Gq/11 72, G12/13 11 | `outputs/cv_summary.json → class_counts` |
| **single**-primary counts | Gs 25, Gi/o 82, Gq/11 48, **G12/13 0** | `cv_summary.json → single_primary_counts` |
| multi-primary receptors | 29 of 184 (one with all four) | derived from `labels/Y` in the store |

## Primary: per-family (multi-label)

| number | artefact |
| --- | --- |
| AUROC, AP, permutation null95 per family — **quote the RAW ones** | `cv_summary.json → multilabel.families` |
| operating point in use (threshold, TPR, FPR, precision, enrichment) | `cv_summary.json → multilabel.families_calibrated` |
| flag rule, in words | `cv_summary.json → multilabel.flag_rule` |
| calibration quality, nested and honest (ECE, Brier, before/after) | `outputs/family_calibration.json → nested` |
| reliability table and operating point with bootstrap CIs | `outputs/family_calibration.json → families` |
| FPR-budget sensitivity | `outputs/family_calibration.json → fpr_sweep` |
| orphans flagged per family | `outputs/orphan_predictions.csv → family_candidates` |
| per-family vs shared representation, nested (tested, rejected) | `outputs/family_specific.json` |

## Calibrated statement

| number | value | artefact |
| --- | --- | --- |
| conformal coverage / target / mean set size | 0.899 / 0.90 / 1.64 | `cv_summary.json → conformal` |
| nonconformity, quantile, q̂, cut, grouping | 1 − max p over annotated primaries; ⌈(n+1)(1−α)⌉-th order statistic; n = 184 → 167th, q̂ = 0.777, cut 0.223; 45 groups | `models/conformal.py`, `outputs/operating_points.json` |
| coverage by distance stratum | 0.932 near / 0.876 far / 0.893 hardest | `outputs/distance_strata.json → conformal` |
| coverage, multi- vs single-primary | 0.965 (n = 29) / 0.893 (n = 155) | `models/conformal.py`, recomputed at seed 0 |

Note its scope: the sets are built on the out-of-fold probabilities of the **homology-aware
gradient-boosting axis** (`models/ml_model.py`), NOT on the fused score — only that axis reproduces
0.899 and 1.64. The guarantee is per **receptor** — "the set contains a true primary coupling about
90 % of the time" — not per family, and success is permissive (any annotated primary family), which
is why the multi-primary subset covers higher.

## Secondary: top-1 and macro-F1

| number | artefact |
| --- | --- |
| per-axis macro-F1, top-1, null95, significance | `cv_summary.json → axes` |
| fusion weights | `outputs/fusion_weights.json` |
| **which classes macro-F1 covers** (3, not 4) | `cv_summary.json → axes.*.macro_f1_classes` |
| classes top-1 cannot emit | `cv_summary.json → not_top1_predictable` |
| performance by distance to the nearest labelled relative | `cv_summary.json → homology_strata` |
| per-class precision/recall/F1 and confusion | `cv_summary.json → axes.*.per_class`, `.confusion` |

## Representation choice — report both

| number | value | artefact |
| --- | --- | --- |
| full-data ablation gain over whole sequence | +0.110 [+0.041, +0.195] | `outputs/region_ablation.json` |
| **nested CV gain (unbiased)** | **+0.035 ± 0.040, not significant** | `outputs/nested_selection.json` |
| selection stability | chosen in 7 of 15 outer folds | `outputs/nested_selection.json` |
| pairwise separability of the three learnable classes | `outputs/pairwise_separability.json` |

## Validation sets (all held out: orphans are never trained on)

| set | n | headline | artefact |
| --- | --- | --- | --- |
| **structures** (partner observed) | 18 | model top-1 13/18 = 0.722 [0.49, 0.88]; **5/7 = 0.714 where GtoPdb is silent**; always-Gs, the best constant rule, 9/18 = 0.500, paired McNemar p = 0.22 | `outputs/structure_validation.{csv,json}` |
| GtoPdb orphan annotation | 30 | strict hit 0.700 [0.52, 0.83] vs always-Gi/o 0.567 [0.39, 0.73] | `outputs/orphan_gtopdb_validation.{csv,json}` |
| experimental assays | 28 | per-family AUROC and flag precision/recall | `outputs/external_validation.{csv,json}` |
| all four sources side by side, with DOIs and PDB codes | 75 | — | `outputs/evidence_table.{csv,md}`, `outputs/evidence_sources.csv` |

Overlap between them is measured, not assumed: 11 of the 18 structure receptors also have GtoPdb
annotation, 12 have assay data, 18 of the 30 GtoPdb-annotated orphans also have assay data, and 7
appear in all three. Every receptor-evidence pair, with its PDB code or DOI, is in
`outputs/frozen/provenance.csv`.

> **The curated set was 17 until 2026-12-05 and the old number is wrong.** `evaluate_orphan_gtopdb.py`
> and `evidence_table.py` matched receptors by rebuilding an entry name from the workbook's UniProt
> mnemonic; our entry names follow GPCRdb and the two disagree for 13 receptors (bb3/brs3,
> gpr65/psyr, gpr68/ogr1, the four mrgprx/mrgx, and others), so 13 orphans WITH a curated primary
> coupling were silently dropped. Both now resolve on the accession. Anything quoting 17, 0.824 or
> 9-of-9 predates the fix.

## Statements that must accompany the numbers

1. **G12/13 is not a top-1 class, and it is not a conformal-set member either.** No receptor has it
   as its only primary coupling, so a top-1 argmax can never emit it and it is absent from macro-F1
   — which is therefore over 3 classes. The conformal set is built from a four-way probability
   vector over the same primary-coupling labels and inherits the blind spot: G12/13 appears in **0 of the 75** orphan sets while 19
   receptors are flagged for it. So the conformal guarantee says nothing about G12/13, and the
   per-family heads are the only output that can. Report G12/13 from them alone.
2. **macro-F1 covers 3 of 4 classes.** `macro_f1_classes` names them.
3. **The expression axis is a measured negative result**: below its own permutation null, fusion
   weight 0. Not a coverage problem (258 of 259 have a profile). Kept deliberately —
   `models/expression_similarity.py` says why.
4. **Tier 1's homology condition was tested and dropped.** It did not survive a retraining. Tier 1
   now rests on unanimity plus a singleton conformal set. `models/tier_threshold.py` has the history.
5. **`FAMILY_FLAG_MAX_FPR = 0.20` is post-hoc.** 0.10 was pre-declared; 0.20 was chosen after seeing
   the sweep. It affects no AUROC and no rank-based output. `config.py` records this.
6. **Per-family scores are not comparable across families, and the flags are not a ranking.** Each
   family's threshold is set to its own FPR budget, so they differ widely (Gs 0.42, Gq/11 0.71,
   Gi/o 0.80, G12/13 0.35). In **20 of 75 orphans** the highest-scoring family is not flagged while
   a lower-scoring one is; GPR17 is the clearest case (Gi/o 0.75 against a 0.80 threshold, G12/13
   0.35 against a 0.35 threshold). Isotonic calibration maps scores onto plateaus and the ROC
   threshold is one of those plateau values, so a score can sit exactly on its threshold — 8 of 75
   do for G12/13. Report a flag as a per-family decision at a stated FPR, never as "the predicted
   family".
7. **The time-split retrospective test is impossible with GtoPdb data** — blind set 0, and no label
   changed in seven and a half years. `evaluate_retrospective.py` has the paths and commits.
8. **CONTACT is not only the 52 contact positions, and no contact block adds anything to the
   selected representation.** The source table lists `ICL3` as a whole segment, so every ICL3
   residue is marked: CONTACT is 29–51 residues without it and up to 261 with it, size correlating
   with ICL3 length at r = 0.995, and 45 of 258 receptors exceed 80 residues. Describe it as "the
   contact positions plus the whole of ICL3", never as 52 positions.
   Two **post-hoc** runs (5 repeats, 300 family-level bootstraps; both selected nothing and wrote
   nothing). Adding each remaining block to ICL2+TM5in+TM6in: every paired difference includes 0 —
   `+CONTACT` +0.001 [−0.056, +0.052], `+H8C` +0.022 [−0.037, +0.075], `+TM3in+H8C+ICL3` +0.022
   [−0.031, +0.079], and on a fresh ESM pass `+CONTACT_NUMBERED` −0.009 [−0.068, +0.044],
   `+CONTACT_REST` −0.018 [−0.069, +0.032]. The test is not blind to small effects: in the same
   runs `whole` (−0.113), `CONTACT` (−0.141) and `CONTACT_REST` alone (−0.158) all exclude 0.
   **A hypothesis that was refuted, and should not be repeated:** the ICL3 clause looked like the
   reason CONTACT underperforms. Removing it (`CONTACT_NUMBERED`) gives 0.538 against CONTACT's
   0.560, interval including 0 — the loop is real, the explanation was wrong.
   One positive observation, not acted on: `CONTACT_NUMBERED` alone reaches **G12/13 AUROC 0.728**,
   the best of any single 1280-d block (whole-sequence 0.537). The interface positions carry G12/13
   signal; they add nothing the selection does not already have. Do not build on that 0.728 — it is
   one CV run with no interval, and statement 9 shows per-family region choice does not generalise.
   The selection stands unchanged.
9. **Different families do favour different regions, and choosing per family still loses.**
   `models/family_specific.py` tests this by nested CV (5 outer repeats, pre-declared rule,
   `outputs/family_specific.json`). The inner folds pick consistently per family — Gq/11 takes
   **ICL2 in 15 of 25** folds, Gs takes ICL2+TM5in+TM6in in 18 — so the pattern is real. But the
   out-of-sample paired difference, family-specific minus shared, is **negative for all four**:
   Gs −0.013 ± 0.022, Gi/o −0.027 ± 0.016, Gq/11 −0.038 ± 0.051, G12/13 −0.006 ± 0.041. The shared
   representation is kept for every family. G12/13 is the clearest case of why: its pick scatters
   over TM3in (9), TM6in (6), CONTACT (5), ICL2 (3) and two more across 25 folds — a choice made on
   noise, not a region the family needs. Report this as a tested and rejected design, and do not
   claim that a family couples "through" the region its inner folds happened to prefer.
10. **A structure shows one engineered complex**: an observed partner means it can bind, not that it
   is the only one. GPR4 shows all four families across 25 structures.
11. **Two known errors, both confirmed by structures**: GPR75 (tier 1, confidence 0.950, predicted
   Gi/o, observed Gq/11) and GPR65 (observed Gs, which every output missed at p(Gs)=0.016).
12. **Report repeat mean ± SD, never a single run.** A rebuild of the feature store moved lr's pooled
   macro-F1 by about 0.02 through fp16 batch composition alone.

## Table 3 — the hypothesis ledger

The manuscript's Table 3 lists every hypothesis tested and its verdict, and this is its source.
It is an **index, not a second copy**: wherever a number already appears above, the row points at
the statement rather than repeating it, so there is exactly one place to correct. Unlike Tables 1
and 2 this one cannot be generated — `tables.py` says why — so it is maintained here by hand.

| hypothesis | verdict | where the numbers are |
| --- | --- | --- |
| The intracellular face beats the whole sequence | **not significant** — kept for its G12/13 AUROC, not its macro-F1 | "Representation choice", both rows |
| The extracellular face predicts coupling (declared negative control) | **behaved as a control should**, 0.414, lowest of fourteen | `outputs/region_ablation.json` |
| The published contact positions are the right representation | **no**, 0.566, below the whole sequence | statement 8 |
| The activation-core nodes are the right representation | **no**, 0.597 | `outputs/region_ablation.json` |
| Adding a contact block to the selected representation helps | **no**, every paired difference includes 0 | statement 8 |
| The `ICL3` clause explains why CONTACT underperforms | **no — our own conjecture, retracted** | statement 8 |
| Each family should read its own region | **no**, negative for all four families | statement 9 |
| Co-expression predicts a shared transducer | **no**, below its own null, fusion weight 0 | statement 3 |
| Homology should gate tier 1 | **no — removed twice** | statement 4 |
| Archived snapshots give a time-split test | **not testable**, blind set 0 | statement 7 |
| Accuracy degrades without a close labelled relative | **partly — top-1 only** (0.793 → 0.565); per-family AUROC does not degrade outside its interval and G12/13 rises (0.628 → 0.836) | `outputs/distance_strata.json` |

> **The headline count is eleven, not thirteen.** Table 3 holds thirteen entries, but one is the declared negative control (it scored lowest of fourteen, which is the control working) and one could not be run (the time-split's blind set was empty). Neither is a hypothesis. Eleven were genuine tests: ten negatives and one partial survival. The rows are grouped in the table by kind — representation choices, mechanistic hypotheses, decisions about the deliverable — and `verify_manuscript.py` counts them and checks the four places in the prose that summarise them.
| Per-position association reveals interface specificity | **no — phylogenetic confounding** | new entry below |
| The unassayed orphans are an experimental shortlist | **no**, 22 of 24 are well studied | new entry below, and the README's `never_assayed` note |

Three rows are not recorded anywhere above, so their numbers are given here.

13. **Accuracy degrades with distance from the labelled set, and this is the one mechanistic
   condition that survived measurement.** Receptors are stratified by similarity to their nearest
   relative in the fold that held them out. For the deep axis, top-1 falls from **0.793 in the near
   half to 0.565 in the hardest quartile**, still above the stratum's own permutation null.
   `outputs/cv_summary.json` → `homology_strata`, drawn as Figure 3.
   Quote this as a **top-1** effect: macro-F1 is not monotone across the strata — the far half
   scores above the near half for every axis — and Figure 3b says so rather than omitting the panel.
14. **Per-position association does not reveal interface specificity.** Testing each generic
   position for association with a family marks **47 % of all positions** as associated, and
   enrichment of the known contact positions among them is not significant (**p = 0.10**). The
   receptors are related, so a position tracks the phylogeny before it tracks the transducer.
   **Not reproducible from a committed artefact**: this was a post-hoc run that wrote nothing.
   Treat the two numbers as provenance for a negative result, and re-measure before quoting them
   as anything else.
15. **`never_assayed` is not an experimental shortlist.** A PubMed screen of all 24 receptors with
   transducer and second-messenger terms returns **five or more papers for 22 of them**. The column
   means no measurement reached *our* curated set. **Not reproducible from a committed artefact**:
   the screen was manual. The README's evidence-table section carries the same warning, because the
   column invites the opposite reading at the point where a reader meets it.

## Not frozen — the "later" list

**Ligand deorphanization is not attempted here and is the stated future work.** This pipeline
predicts the transducer, not the ligand; the README's opening section says why that is still a
deorphanization tool (it tells the bench which readout to build) and why the wrong readout makes a
real ligand look negative. Finding the ligand needs chemistry this project does not carry.

psnGPCRdb network analysis and the Structure / G-protein-interface / ligand-interaction agents as
*predictors* (a per-family evidence-combination step does not exist yet); re-deriving the fusion
weights and the tier definition per family; the contact-informed substitution matrix for the
G protein interface, which needs more labelled receptors than 184.

Label resolution rather than more receptors: `data/raw/GPCR-G_protein_couplings.xlsx` is already on
disk and only its **GtoPdb** tab is used, as binary primary/secondary over four families. The
workbook also carries Bouvier-GEMTA (100 receptors), Martemyanov-FreeGβγ (116), Inoue-TGFα (117 with
a cutoff tab, 150 more unused) and Lambert constitutive (75), several of them as quantitative
log(Emax/EC50) **per Gα subtype** - GsL, Golf, Gi1, Gi2, Gi3, GoA, GoB, Gz, Gq and so on. Those tabs
currently feed only `data/experimental_support_labels.csv`, which grades evidence for 82 receptors
already labelled by GtoPdb. Using them as labels would change the provenance field away from
`verified` and must be a declared, separate analysis - but it is the one route to a finer target
that does not leave Class A, and it is the obvious thing to try for Gi/o, whose family-level flag
carries only 1.19x enrichment because 74 % of receptors couple to it.
