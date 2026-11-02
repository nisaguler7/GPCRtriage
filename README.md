# AgentGPCR - Class A orphan GPCR deorphanization (drug repurposing removed)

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

## Optional analyses
* `python -m models.region_ablation`  - which part of the receptor carries the signal. Candidate set
  includes `CONTACT` (G protein contact positions, Matic et al. 2023) and `ACTIVATION_CORE` (the ten
  class A nodes that persist across OFF -> ON, Gentile et al. JACS Au 2026, doi:10.1021/jacsau.6c00851).
  Both are in the pre-declared main set; they overlap by only ~4 of 10 residues, so neither replaces
  the other. `python -m data.audit_contact_positions` reports that overlap and whether every position
  resolved in the GPCRdb numbering.
* `python evaluate_retrospective.py`  - time-split validation: fit on an archived label snapshot
  (`data/label_snapshot_<YEAR>.csv`) and score on the receptors curated only afterwards. Needs a real
  archived GtoPdb/GproteinDb release; the script prints how to build one and refuses to guess. Also
  reports label churn between the snapshot and today.
* `python evaluate_external.py`       - orphan predictions vs. experimental coupling assays.
* `python -m models.tier_threshold`   - learns tier 1's homology cut from cross-validation and writes
  `outputs/tier_threshold.json`. Run it after `train.py` and BEFORE `predict_orphans.py`: without the
  file the homology condition is not evaluated and tier 1 becomes more permissive (every record says
  so in `ml_output.homology_cut`). It replaced a "top quartile of labelled-receptor similarities" rule
  that no orphan could satisfy - that reference distribution was built from family mates, so orphans
  sat at a median percentile of 0.08 and tier 1 was unreachable (0/75).
* `python -m models.homology_strata_report` - re-cuts the far/near strata from the saved out-of-fold
  predictions without retraining, and keeps `cv_summary.json` in step.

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
* `outputs/cv_summary.json` - an axis marked "NOT above chance" gets fusion weight 0
* the "by distance to the nearest labelled relative" table train.py prints (and
  `cv_summary.json -> homology_strata`). An orphan has no labelled sibling, so the `far_half` /
  `below_threshold` row - not the pooled score - is what an axis delivers in use. An axis whose far
  stratum is "NOT above chance" is not usable for orphans however good its pooled number looks;
  report that row, not the average.
* The GtoPdb endpoint shapes (targets?accession=..., targets/{id}/transduction) were written from documentation recall and
  could not be tested from the build sandbox (no network). The script stops loudly if a response is not as expected.
