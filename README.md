# GPCRtriage - Class A orphan GPCR deorphanization (drug repurposing removed)

> Renamed from AgentGPCR on 2026-12-05. The evidence-report agents are still here;
> they are an interface feature and are not evaluated, so the name no longer leads
> with them. The entry point is now `gpcrtriage.py`. The `AGENTGPCR_*` environment
> variables keep their names so existing scripts and shells keep working.

**Writing the paper? Start from [PAPER_NUMBERS.md](PAPER_NUMBERS.md)** - it lists every reportable
number, the artefact it comes from, and the statements that must accompany it. Numbers are frozen at
tag `paper-v1`.

## Just cloned this? Start here

Nothing below needs a download, a GPU or an API key. The frozen artefacts every number is read
from are in the repository, so the results can be checked before anything is rebuilt.

```
pip install -r requirements.txt

python tests/test_frozen_counts.py   # holds the frozen artefacts to each other
python freeze_counts.py --check      # regenerates Table 1 and fails if any value moved
python tables.py                     # writes the paper's tables   -> outputs/tables/
python figures.py                    # draws the paper's figures   -> outputs/figures/
```

Those four run from a clean clone; they were tested that way. The rest of the pipeline - fetching
the source databases and retraining - is the **Run order** section below, and it needs the network
and, for the embeddings, a GPU worth having. `python gpcrtriage.py` opens the desktop application,
which reads the frozen predictions and needs neither.

`data/raw/` holds the untouched API responses the pipeline was built from - GPCRdb, the Guide to
PHARMACOLOGY, UniProt and the Human Protein Atlas - so the cohort can be audited without refetching
anything. That data belongs to those projects and carries their terms and citation requirements;
cite them, not this repository, when you use it. `python -m data.fetch_verified_labels` and
`python -m data.fetch_expression` retrieve it again from the original sources.

## What this predicts, and why that is a deorphanization tool

This pipeline does **not** deorphanize in the usual sense of that word. It does not search for an
orphan receptor's endogenous ligand; it predicts which **G protein family** the receptor couples to.

The two are different, and the second is an instrument for the first. To deorphanize a receptor at
the bench you first have to know which assay to build, because the readout follows the transducer:
**Gs** raises cAMP, **Gi/o** lowers forskolin-stimulated cAMP, **Gq/11** mobilises calcium, and
**G12/13** is read through Rho or an SRE reporter. Choose the wrong readout and a genuine ligand
comes back negative - the receptor responded, in a channel nobody was recording. That is the failure
this output is meant to prevent, which is also why the per-family flags and the conformal set matter
more here than a single best guess: a panel built from a set of candidate transducers survives being
wrong about any one of them, and a panel built from one forced class does not.

Finding the ligand itself is the other half of the problem and is not attempted here; it is in the
future work, where it needs chemistry this project does not carry.

## Reporting hierarchy - read this before quoting any number
1. **Primary: the per-family (multi-label) output.** One independent head per G protein family, so a
   receptor can be flagged for several. This is what the biology does - **29 of the 184 labelled
   receptors have more than one primary coupling, and one has all four** - and it is the only view in
   which **G12/13 exists at all**: no receptor has G12/13 as its *only* primary coupling, so a top-1
   argmax can never emit it. Report per-family AUROC / AP against each family's own permutation null.
2. **Calibrated statement: the conformal set.** Empirical coverage 0.899 against a 0.90 target, mean
   set size 1.64. Note what it is and is not: it is calibrated from **one axis's** single-label score
   (the XGBoost axis, `models/ml_model.py`) and its guarantee is per **receptor** - "the set contains
   a true primary coupling about 90 % of the time" - not per family.
   The primary output now has a calibrated statement of its own. The heads are isotonic-calibrated on
   out-of-fold scores and flagged at an FPR-controlled threshold (`config.FAMILY_FLAG_MAX_FPR = 0.20`
   - see that constant for why it is 0.20 and why that choice is **post-hoc**) instead of a Youden
   point. Nested measurement - isotonic fitted on inner folds only, so no
   optimism - shows **ECE falling for 4 of 4 families**: Gs 0.161 → 0.080, Gi/o 0.209 → 0.065,
   Gq/11 0.248 → 0.075, G12/13 0.135 → 0.025, with the Brier score improving in every family too.
   Quote the **raw** AUROC, not the calibrated one: isotonic preserves the ranking but creates ties
   that nudge `roc_auc_score` (Gs 0.81 → 0.83), which is a tie-handling artefact, not better ranking.
3. **Secondary: top-1 and macro-F1 - a convenience.** One class, forced. macro-F1 is averaged over
   the **3** classes that have a single-primary receptor, not 4 (`macro_f1_classes` in
   `cv_summary.json` names them). Never quote top-1 without the per-family numbers beside it.

On the 28 orphans with assay detections, overlap with the assays was 24 / 25 / 26 for
top-1 / conformal / flags **before the flags were calibrated**, and a permutation test keeping both
margins showed that was not a quality ranking: top-1 reached 24 naming one family against a chance of
17.4 (p=0.001), the conformal set 25 naming 1.43 against 22.3 (**p=0.060, not above chance**), the
flags 26 naming 1.82 against 20.1 (p=0.001).

Calibration changes those counts, and the FPR budget is the knob. At a budget of 0.10 the flags fired
rarely - Gq/11 for 1 orphan of 75 rather than 31 - which pushed flag overlap down to 16/28 and left
GPR61 missed by all three outputs. At the committed 0.20 the flags overlap **22/28** and **nothing is
missed by all three** again. Either way the trade is explicit: at the old Youden point the Gq/11 flag
had precision 0.62 against a 0.63 base rate, so it restated the prevalence rather than predicting
anything. `models/family_calibration.py --sweep` prints the trade at several budgets; pick it
knowingly.

The case for the hierarchy above never rested on those overlap counts. It rests on the structural
facts: G12/13 cannot be a top-1 output at all, 29 receptors couple to several G proteins, the
representation gain appears only per-family, and a softmax cannot say "both".

Switching the headline this way makes some numbers *worse*, which is the right reason to do it:
per-family AUROC is Gs 0.810, G12/13 0.706, Gi/o 0.674, Gq/11 0.648, while top-1 accuracy reads
0.745 - because top-1 collects a free ride from Gi/o being the majority class and the per-family
view does not give it.

Two things deliberately **not** changed with it, so neither looks like an oversight: the fusion
weights are still derived from macro-F1 (a top-1 metric), and the tier definition is still built on
top-1 agreement across the axes. Re-deriving either is an open decision requiring retraining and
recalibration - see `utils/fusion.py`.

## Run order (Windows PowerShell or Linux)
1. `pip install -r requirements.txt`   (use a CUDA build of torch from pytorch.org for the RTX GPU)
2. `python -m utils.hardware`   -> prints your CPU/GPU/VRAM/RAM and a recommended ESM-2 size
   e.g. `$env:AGENTGPCR_ESM="esm2_t30_150M_UR50D"; $env:AGENTGPCR_XGB_DEVICE="cuda"`
3. (internet) `python -m data.fetch_verified_labels`   -> verified labels + sequences + UniProt-checked orphan accessions
4. (internet) `python -m data.fetch_expression`        -> Human Protein Atlas expression matrix (optional: `--bgee file --gxa file`)
5. `python -m tests.test_pipeline` and `python -m tests.e2e_synthetic`   -> wiring tests (synthetic data)
   `python -m tests.test_regions`     -> region masks (incl. the activation core's x-number matching)
   `python -m tests.test_exclusions`  -> negative control on the REAL artefacts: a receptor that encodes
   no protein must not appear in the feature store or in any prediction file. Re-run it after rebuilding
   the store or regenerating predictions; it fails on stale output files, which is the point.
6. `python train.py`            -> features, grouped-CV, MLP ensemble, MAML, XGBoost+homology, conformal; writes outputs/cv_summary.json
7. `set GROQ_API_KEY=...` then `python app.py`

## Where the manuscript is

The manuscript is an unpublished Word document and is **not** in this repository. Four scripts need
it - `verify_manuscript.py`, `provenance_table.py`, `reembed_figures.py` and `response_letter.py` -
and they find it through `manuscript.py`, which looks, in order, at `--docx`, the `GPCRTRIAGE_DOCX`
environment variable, a `manuscript.txt` at this folder's root holding one line with the path
(gitignored), and finally any `GPCRtriage*.docx` beside or inside this folder. If none of those
finds it the error names all four rather than printing a path that cannot exist on your machine.

Everything else runs without the manuscript:

```
python freeze_counts.py --check        # regenerates Table 1 and fails if any value moved
python tests/test_frozen_counts.py     # holds the frozen artefacts to each other
python verify_manuscript.py --docx ... # checks the manuscript against the artefacts
```

## Representation: report both numbers
`config.SELECTED_REPR = "ICL2+TM5in+TM6in"` (ICL2 + the intracellular ends of TM5 and TM6) is what
`train.py` uses when `AGENTGPCR_REPR` is unset. Two numbers belong together in any write-up:

| estimate | over the whole sequence | source |
| --- | --- | --- |
| full-data ablation | macro-F1 0.700, **+0.110 [+0.041, +0.195]** | `outputs/region_ablation.json` |
| nested CV (unbiased) | **+0.035 ± 0.040** — not significant | `outputs/nested_selection.json` |

The gap is selection bias: the ablation scores a representation on the receptors it was chosen with.
Quoting only the first number would overstate the gain by a factor of three. The combination is kept
because the per-family AUROCs beat the whole sequence clearly (G12/13 0.717 vs 0.553 in the nested
run) - a gain top-1 macro-F1 cannot show, since G12/13 is not a top-1 class at all. Selection is also
unstable (chosen in 7 of 15 outer folds; TM5in 3, ACTIVATION_CORE 2, TM3in 2, TM6in 1), so the
defensible claim is "this representation is reasonable", not "this representation is best".

## Optional analyses
* `python -m models.region_ablation`  - which part of the receptor carries the signal. Candidate set
  includes `CONTACT` (G protein contact positions, Matic et al. 2023) and `ACTIVATION_CORE` (the ten
  class A nodes that persist across OFF -> ON, Gentile et al. JACS Au 2026, doi:10.1021/jacsau.6c00851).
  Both are in the pre-declared main set; they overlap by only ~4 of 10 residues, so neither replaces
  the other. `python -m data.audit_contact_positions` reports that overlap and whether every position
  resolved in the GPCRdb numbering.
* `python evidence_table.py`          - what each source says about each receptor, side by side,
  with citations. Three sources are kept separate and never merged into one "truth": the model's
  fused prediction (tier, confidence, conformal set, family flags), GtoPdb's curated primary and
  secondary with its object URL, and **every individual assay** with its laboratory, detected
  families, DOI and whether a physiological or surrogate ligand was used.
  `--receptor GPR75`, `--disagreements`. Writes `outputs/evidence_table.csv` (wide),
  `outputs/evidence_sources.csv` (one row per assay, with the DOI - the citable form) and
  `outputs/evidence_table.md` (per-receptor dossier for the supplement).

  Why per-assay rather than a merged set: collapsing the assays makes one ligand-free reading look
  like settled fact. Over the 75 predicted orphans, model/GtoPdb is 15 agree, 2 disagree, 58 GtoPdb
  silent, and of the four top-1/assay disagreements only two involve a ligand-stimulated measurement
  (GPR35 surrogate, GPR65 physiological) while GPR132 and GPR61 rest on constitutive activity alone.
  The script ranks them. It also separates `never_assayed` (24) from `assayed_nothing_detected` (23),
  which are different facts - the second is a negative measurement, and absence of detection is never
  treated as a negative label here.

  **`never_assayed` is a statement about this table, not about the literature.** It means no
  measurement reached the curated assay set, and the field has usually measured the receptor anyway.
  Checked, because the column invites the opposite reading: a PubMed screen of all 24 (gene symbol
  AND G protein / cAMP / calcium / coupling / constitutive-activity terms) returns five or more
  papers for 22 of them - GPR3 112, GPR37 123, MRGPRX2 315, LGR5 549 - and only MRGPRX3 (2) and
  GPR42 (4) come back nearly empty, both of those mostly family reviews rather than measurements of
  that receptor. So the column marks where **our evidence is thin**, and must not be turned into a
  shortlist of receptors nobody has tested; building one from it was tried and it did not survive
  the screen.

  **Judge the pipeline by all three of its outputs, not by top-1.** Against the 28 receptors with
  assay detections: top-1 argmax overlaps 24, the conformal set 25, the multi-label family flags
  **26** - and **no receptor is missed by all three**, so every top-1 miss is covered by another
  output. The single-class reduction is the weak step, not the model. The table therefore carries
  `top1_vs_assays`, `conformal_vs_assays` and `flags_vs_assays` separately, plus
  `model_top1_margin`: GPR65 is the only orphan whose margin is under 0.05 (0.003 - Gq/11 0.4393 vs
  Gi/o 0.4363) and it is also the clearest top-1 disagreement, which is the pipeline saying it does
  not know while the top-1 column throws that away.
* `python evaluate_structures.py`     - the strongest of the three validation sets: **18 of the 76
  orphans have a receptor-G protein complex structure**, so the partner is *observed*, not inferred.
  They are orphans and therefore excluded from training. Source is GPCRdb's structure service
  (already a dependency) and PDB codes travel with every row, so each claim is citable - GPR75
  Gq/11: `9XQC`; GPR65 Gs: `9BHL, 9JFT`; GPR4 shows all four families across 25 structures.

  | source | agreement with the observed partner |
  | --- | --- |
  | model top-1 | 13/18 = 0.722, CI95 [0.49, 0.88] |
  | model family flags | 13/18 = 0.722 |
  | conformal set | 12/18 = 0.667 |
  | GtoPdb | **9/9 = 1.000**, CI95 [0.70, 1.0] |
  | assays | 10/12 = 0.833 |

  **These are not a ranking, and the denominators are why**: GtoPdb and the assays are scored only
  where they have something to say, the model everywhere. Where GtoPdb speaks it is right every time -
  it speaks for half of them. The figure that measures what the model *adds* is its agreement on the
  9 receptors GtoPdb does **not** annotate: **6/9 = 0.667, CI95 [0.35, 0.88]**.

  Caveats the script prints rather than assumes away: a structure shows one engineered complex, so an
  observed partner means it *can* bind, not that it is the only partner, and absence from the PDB is
  never evidence against a family; non-human and chimeric subunits are mapped only where the alpha
  subunit is unambiguous, and anything else is reported; n=18, so a few receptors move every rate.

  It settles two cases this project had argued over. **GPR75**: the structure shows Gq/11, siding with
  GtoPdb against the model's tier-1, confidence-0.950 call of Gi/o - so it is a real error, not the
  "contested receptor" the assay data (a ligand-free constitutive reading) had suggested. **GPR65**:
  observed Gs, which is exactly the family every output missed (p(Gs)=0.016). Of the five top-1
  disagreements, three are covered by the flags or the conformal set and two - GPR65, GPR75 - by
  nothing.
* `python evaluate_orphan_gtopdb.py`  - held-out validation that needs no snapshot. In GtoPdb
  "orphan" means no known endogenous **ligand**, not unknown coupling: 17 of our 76 orphans carry a
  curated primary transducer while still sitting in the orphan family. They are excluded from
  training, so they are already held out. Strict hit **0.824, CI95 [0.59, 0.94]** (n=17) against the
  trivial always-Gi/o rule at **0.647, CI95 [0.41, 0.83]** - above it, but the intervals overlap, so
  encouraging rather than decisive, and the script says so itself. Tier 1 scores 0.875 (n=8) and
  tier 2 0.750 (n=8). Not independent of `evaluate_external.py`: 9 of the 17 also carry assay
  detections in `data/experimental_coupling.csv`, which the script counts and prints.

  The script cross-checks every receptor against that assay data, because a miss against GtoPdb is
  only a model error if something independent agrees with GtoPdb. Of the three misses, **one is
  contested** - GPR75, tier 1, confidence 0.950, predicted Gi/o where GtoPdb curates Gq/11 but the
  assay data in this project reports **Gi/o** - and the other two have no assay data at all, so they
  are unadjudicated. **No miss is confirmed as a model error by independent data**, which makes 0.824
  a lower bound. Report it that way; do not present GPR75 as a confident failure.
* `python evaluate_retrospective.py`  - time-split validation against an archived label snapshot.
  **Not possible with GtoPdb data, and that is measured**: GPCRdb's git history does hold archived
  coupling files back to 2016, but against the 2019-04-04 snapshot the blind set is 0 and not one of
  the 184 shared receptors changed its primary coupling set in seven and a half years. The script's
  docstring lists the exact paths and commits so nobody repeats the search. Kept for a future source
  whose labels do grow.
* `python evaluate_external.py`       - orphan predictions vs. experimental coupling assays.
* `python -m models.tier_threshold`   - tries to learn tier 1's homology cut from cross-validation and
  writes `outputs/tier_threshold.json`. Run it after `train.py` and BEFORE `predict_orphans.py`, and
  re-run it whenever the reference axis is retrained - the answer is not stable. **On the current run
  it finds NO admissible cut**, so the homology condition is skipped and tier 1 rests on unanimity
  plus a singleton conformal set (27/75 orphans). History worth knowing, because the condition has
  been wrong twice: it began as "top quartile of labelled-receptor similarities", which no orphan
  could reach because that reference distribution is built from family mates (median orphan
  percentile 0.08, 0/75 at tier 1); the cross-validated cut that replaced it looked significant on
  one run (+0.202, CI excluding 0) and not on the next (+0.117, CI including 0). The effect was never
  monotone in the cut, so treat any future "significant" cut with suspicion.
* `python -m models.family_specific`  - should every G protein family use the same representation?
  A tempting story says no: the G protein binds through a specific part of the intracellular face,
  so a family whose contacts sit on TM6 should be read from TM6, and one that leans on ICL2 from
  ICL2. The region ablation encourages it, since different families do favour different regions,
  and the per-family heads make it cheap to act on. This module tests it properly: nested CV, the
  representation chosen inside every outer training set, the rule fixed in advance, test receptors
  never touched. `outputs/family_specific.json`.

  **The observation is real and the generalisation does not hold.** The inner folds do pick
  consistently per family - across 25 outer folds Gq/11 takes `ICL2` in 15 and Gs takes
  `ICL2+TM5in+TM6in` in 18 - so anyone looking at the ablation will see the pattern. But measured on
  receptors that took no part in the choice, family-specific is worse than one shared
  representation for **all four** families: Gs -0.013 ± 0.022, Gi/o -0.027 ± 0.016, Gq/11
  -0.038 ± 0.051, G12/13 -0.006 ± 0.041 AUROC. The shared representation is kept for every family.

  G12/13 shows why, and it is the family the story is most often told about. Its pick scatters over
  `TM3in` (9 folds), `TM6in` (6), `CONTACT` (5), `ICL2` (3) and two more: six different answers in
  25 folds, on 34 positive receptors. A family whose coupling genuinely ran through one region
  would not do that. The same caution applies to single-run per-family AUROCs that look striking -
  `CONTACT_NUMBERED` alone reaches G12/13 0.728, the best of any single block, and it means less
  than it looks (PAPER_NUMBERS statements 8 and 9).

  So the sentence to avoid in the manuscript is "G12/13 is recognised through the contact positions
  while Gs is recognised through ICL2 and the helix ends". It is the natural reading of the
  ablation, it was tested directly, and the data do not support it. Reporting that is worth more
  than the claim would have been: the alternative is a reader deriving it from the same table and
  believing it.
* `python -m models.homology_strata_report` - re-cuts the far/near strata from the saved out-of-fold
  predictions without retraining, and keeps `cv_summary.json` in step.
* `python -m models.family_calibration`   - the calibrated statement for the PRIMARY output, which
  had none of its own. Reports per family: a reliability table (observed positive rate per predicted
  probability bin), the ECE and Brier score, and the operating point **already in use** with its
  out-of-fold TPR/FPR and family-level bootstrap intervals. It selects no threshold and refits
  nothing, so it carries no selection optimism - the lesson from `tier_threshold.py`.

  `--nested` gives the honest before/after (isotonic fitted on inner folds only); `--sweep` prints
  the FPR-budget trade. At the committed budget of 0.20:

  | family | base rate | nested ECE raw → cal | threshold | TPR | FPR | precision | enrichment | orphans flagged |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | Gs | 0.31 | 0.161 → **0.080** | 0.42 | 0.67 | 0.17 | 0.64 | **2.08** | 37 |
  | Gi/o | 0.74 | 0.209 → **0.065** | 0.80 | 0.41 | 0.15 | 0.89 | 1.19 | 20 |
  | Gq/11 | 0.63 | 0.248 → **0.075** | 0.71 | 0.38 | 0.16 | 0.80 | 1.27 | 15 |
  | G12/13 | 0.18 | 0.135 → **0.025** | 0.35 | 0.50 | 0.14 | 0.45 | **2.42** | 19 |

  Every family's flag is enriched over its base rate, where before calibration Gq/11 (0.62 vs 0.63)
  and G12/13 (0.20 vs 0.18) were not - those two flags carried measurably **zero** information.

  What the budget buys, on the 75-orphan deliverable rather than in the abstract:

  | budget | flags issued | expected correct | assay overlap | orphans with no flag |
  | --- | --- | --- | --- | --- |
  | 0.05 | 46 | 37.9 | 15/28 | 35 |
  | 0.10 | 52 | 40.3 | 16/28 | 31 |
  | **0.20** | **91** | **62.1** | **22/28** | **11** |
  | 0.30 | 117 | 73.3 | 24/28 | 8 |

  Note what strictness does and does not do. It does **not** improve the ranking - every AUROC/AP and
  the score-ranked `orphan_family_shortlist.csv` are identical at any budget, because the threshold
  governs one binary annotation. It raises precision **per claim** while lowering the **total** number
  of correct claims: ~40 at 0.10 against ~62 at 0.20. By 0.30 the gains flatten while precision keeps
  falling, so 0.20 is the knee on both the sweep and the orphan output. **0.20 is post-hoc** - 0.10
  was the pre-declared value - and `config.FAMILY_FLAG_MAX_FPR` records that; say so in any write-up.
  184 receptors over 5 bins is thin, so quote the intervals. `train.py` persists `oof_fam` and `P` in
  `oof_axes.npz` so all of this recomputes without retraining; the script re-runs the family CV
  itself if they are missing.
* `python -m models.pairwise_separability` - what the model actually separates, pair by pair, since a
  4-way macro-F1 averages an easy separation over hard ones and over one that is impossible. Result
  (`outputs/pairwise_separability.json`):

  | pair | n | dedicated AUROC [95% family bootstrap] | null95 | hardest quartile | existing 4-way model |
  | --- | --- | --- | --- | --- | --- |
  | Gs vs Gi/o | 107 | 0.889 [0.755, 0.968] | 0.604 | 0.735 | **0.920** |
  | Gs vs Gq/11 | 73 | 0.803 [0.654, 0.927] | 0.609 | 0.750 | **0.857** |
  | Gi/o vs Gq/11 | 130 | **0.851** [0.731, 0.938] | 0.585 | 0.789 | 0.814 |

  **No binary head was added to the pipeline, because the data does not justify one.** The existing
  multi-class model already separates Gs/Gi/o and Gs/Gq/11 better than a head trained on that pair
  alone - it sees 184 receptors instead of 107, and the third class provides contrast, so this is a
  multi-task benefit rather than an unfair comparison. Only Gi/o vs Gq/11 gains (+0.037), and that
  sits well inside the bootstrap interval. Treat the table as a diagnostic to report, not a model to
  build. Gs vs Gi/o is the most separable pair, which is the same ordering Gentile et al. (JACS Au
  2026) find from structure networks; their 97.3 % / 90.9 % are classification accuracies on
  experimental complexes, so they are not comparable to an AUROC on sequence - only the ordering is.

## Things you must check on the first real run
* `data/raw/unmapped_transduction.tsv`  - GtoPdb transduction strings the mapper did not recognise (never guessed)
* `data/raw/skipped_receptors.tsv`      - receptors without target/primary coupling
* `data/orphan_list_resolved.csv`       - orphan accessions corrected from UniProt (two built-in accessions were duplicated)
* `data/raw/excluded_pseudogenes.tsv`   - receptors dropped because they encode no protein (currently GPR79).
  They are excluded from the feature store, the orphan predictions and the application; cite this file's
  `reason` column in the methods section. Orphan count is 75, not the 76 of the IUPHAR list.
* the printed "SINGLE-primary counts", NOT the primary-class counts. A class is reachable by a top-1
  argmax only if some receptor has it as its ONLY primary coupling. G12/13 has 11 primaries and **0**
  single ones (all 11 are LPA/S1P-type receptors that also couple to Gi/o or Gq/11), so no top-1 model
  can ever output it and it is outside macro-F1 - which is therefore averaged over 3 classes, as
  `macro_f1_classes` in cv_summary.json now states. Report G12/13 from the per-family heads only
  (multi-label AUROC 0.71 vs null 0.58 there); do not quote a top-1 number for it.
* `outputs/cv_summary.json` - an axis marked "NOT above chance" gets fusion weight 0. Currently that
  is the **expression axis**, and it is a reportable negative result rather than something to fix:
  macro-F1 0.373 against its own permutation null of 0.394, top-1 0.543 (the sequence kNN baseline
  reaches 0.571), below chance in all three homology strata, weight 0.000 assigned by the rule. Not a
  coverage problem - 258 of 259 receptors have a profile. Tissue-level co-expression simply does not
  predict which G protein a Class A receptor couples to. The axis is kept deliberately: it is the only
  axis independent of sequence, so its failure bounds what the sequence axes could be accused of
  rediscovering, and it demonstrates that the weighting rule really can zero an axis out.
  `models/expression_similarity.py` carries the full reasoning; do not quietly re-weight it.
* the "by distance to the nearest labelled relative" table train.py prints (and
  `cv_summary.json -> homology_strata`). An orphan has no labelled sibling, so the `hardest_quartile`
  and `far_half` rows - not the pooled score - are what an axis delivers in use. An axis whose far
  stratum is "NOT above chance" is not usable for orphans however good its pooled number looks;
  report those rows, not the average. The cuts are quantiles: an absolute cut is useless here because
  grouped CV removes a receptor's whole family, so all 184 sit below the 0.85 constant. The strata
  overlap by design (`hardest_quartile` is a subset of `far_half`), so their n's do not add up.
* The GtoPdb endpoint shapes (targets?accession=..., targets/{id}/transduction) were written from documentation recall and
  could not be tested from the build sandbox (no network). The script stops loudly if a response is not as expected.
