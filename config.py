"""
config.py  ─  Central configuration for the orphan GPCR pipeline.
"""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:          # .env is optional; GROQ_API_KEY can be a real env var
    pass

try:
    import torch
except Exception:            # data-only scripts (fetchers) can run without a working torch
    torch = None

# ── Project root ───────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
_WORK = os.getenv("AGENTGPCR_WORKDIR")          # tests point this at a scratch dir
DATA_DIR   = Path(_WORK) / "data" if _WORK else ROOT / "data"
RAW_DIR    = DATA_DIR / "raw"      # untouched API responses (audit trail)
MODEL_DIR  = Path(_WORK) / "checkpoints" if _WORK else ROOT / "models" / "checkpoints"
OUTPUT_DIR = Path(_WORK) / "outputs" if _WORK else ROOT / "outputs"

for d in [DATA_DIR, RAW_DIR, MODEL_DIR, OUTPUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Device ─────────────────────────────────────────────────────────────────────
DEVICE = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
if os.getenv("AGENTGPCR_QUIET") != "1":
    print(f"[config] Using device: {DEVICE}")

# ── ESM-2 model ────────────────────────────────────────────────────────────────
# esm2_t33_650M_UR50D is the model the reported results were produced with; a smaller
# variant can be selected with the AGENTGPCR_ESM env var on hardware that cannot hold it
# (`python -m utils.hardware` reports what fits). Embeddings are cached per model name.
ESM_VARIANTS = {                      # name -> (embedding dim, num layers)
    "esm2_t6_8M_UR50D":    (320, 6),
    "esm2_t12_35M_UR50D":  (480, 12),
    "esm2_t30_150M_UR50D": (640, 30),
    "esm2_t33_650M_UR50D": (1280, 33),
}
ESM_MODEL_NAME = os.getenv("AGENTGPCR_ESM", "esm2_t33_650M_UR50D")
ESM_EMBED_DIM  = ESM_VARIANTS[ESM_MODEL_NAME][0]

# ── Receptor representation ────────────────────────────────────────────────────
# The representation train.py uses when AGENTGPCR_REPR is unset. Chosen by the pre-declared rule in
# models/region_ablation.py (ICL2 + the intracellular ends of TM5 and TM6).
#
# Report BOTH numbers for it, never only the first:
#   full-data ablation      macro-F1 0.700, +0.110 [+0.041, +0.195] over the whole sequence
#   nested CV (unbiased)    +0.035 +/- 0.040 over the whole sequence -> NOT significant
# The gap is selection bias: the ablation scores the representation on the receptors it chose it
# with, and models/nested_selection.py repeats the choice inside every outer fold to remove that.
# The combination is kept anyway because the per-family (multi-label) AUROCs are clearly better than
# the whole sequence - G12/13 0.717 vs 0.553 in the nested run - a gain top-1 macro-F1 cannot show
# since G12/13 is not a top-1 class at all. The selection is also unstable (7/15 outer folds), so
# the claim is "this representation is defensible", not "this representation is best".
SELECTED_REPR = "ICL2+TM5in+TM6in"

# ── Training hyperparameters ───────────────────────────────────────────────────
# Epoch count is NOT fixed: it is chosen by grouped cross-validation (early
# stopping on out-of-fold loss), then the final model is refit on all labels.
PRETRAIN_EPOCHS   = 300           # upper bound for early stopping
EARLY_STOP_PATIENCE = 30
META_LR           = 1e-3
FINETUNE_LR       = 1e-3
WEIGHT_DECAY      = 1e-2
BATCH_SIZE        = 16
N_ENSEMBLE        = 5             # seeds averaged in the final DL model
CV_FOLDS          = 5
CV_REPEATS        = 3
MAX_SEQ_LEN       = 1022          # ESM-2 limit; GPCRs rarely exceed it, no silent truncation at 512
# Receptors that encode no protein: excluded from the feature store entirely by
# data.feature_engineering.assemble_table, which records them in data/raw/excluded_pseudogenes.tsv.
# The value is the reason, and it is what the methods section should cite.
PSEUDOGENES       = {"gpr79_human": "IUPHAR/BPS lists GPR79 as a pseudogene; encodes no receptor "
                                    "protein, so no G protein coupling can be predicted"}
RANDOM_SEED       = 42

# ── MAML settings ──────────────────────────────────────────────────────────────
# Neighbour-conditioned MAML: for every receptor the "support set" is its K
# nearest labelled receptors in ESM space (self excluded); the query is the
# receptor itself. Trained in train.py, used for every orphan in app.py.
MAML_N_SHOT       = 8             # K nearest labelled neighbours
MAML_INNER_STEPS  = 3
MAML_INNER_LR     = 0.05
MAML_META_STEPS   = 600
MAML_TASK_BATCH   = 8

# ── XGBoost settings ───────────────────────────────────────────────────────────
XGB_PARAMS = {
    "n_estimators":     300,
    "max_depth":        5,
    "learning_rate":    0.05,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "tree_method":      "hist",
    "device":           os.getenv("AGENTGPCR_XGB_DEVICE", "cpu"),  # "cuda" also works
    "random_state":     RANDOM_SEED,
}

# ── Thresholds ─────────────────────────────────────────────────────────────────
PSEUDO_LABEL_SIM_THRESHOLD = 0.85
CONFIDENCE_HIGH_THRESHOLD  = 0.75
CONFORMAL_ALPHA            = 0.1
CONFORMAL_MIN_CALIB        = 30   # refuse to calibrate on fewer labelled receptors
# A family is flagged for a receptor only if its CALIBRATED score clears the threshold whose
# out-of-fold false-positive rate is at most this. It replaced a Youden threshold (max TPR-FPR):
# Youden ignores the base rate, and models/family_calibration.py measured the consequence - at the
# Youden point the Gq/11 flag had precision 0.62 against a 0.63 base rate and G12/13 0.20 against
# 0.18, i.e. no information at all, while Gi/o admitted half the negatives (FPR 0.51).
#
# PROVENANCE, because it matters for how this may be reported: 0.10 was declared BEFORE any of the
# calibration work was measured. 0.20 was then chosen AFTER seeing both the cross-validated sweep
# (`python -m models.family_calibration --sweep`) and its effect on the 75-orphan deliverable, so it
# is a TUNED operating point, not a pre-declared one, and any write-up must say so. What moved the
# decision: at 0.10 the Gq/11 flag fired for 1 orphan of 75 - precise but effectively silent - while
# at 0.20 it fires for 15 at precision 0.80, expected-correct flags across all families rise from
# about 40 to about 62, the orphans with no flag at all fall from 31 to 11, and every family's
# enrichment stays above 1.19. By 0.30 the gains flatten while precision keeps falling, so 0.20 is
# the knee on both the CV sweep and the orphan output.
# Note what this does NOT affect: the per-family ranking, every AUROC/AP, and the score-ranked
# shortlist in outputs/orphan_family_shortlist.csv are all independent of this threshold. It governs
# one binary annotation.
FAMILY_FLAG_MAX_FPR        = 0.20
HOMOLOGY_TOP_K             = 5

# ── Language model for the evidence-report layer ───────────────────────────────
# The key is read from the environment (or an optional .env that is never committed) and is
# never written to a file, printed or stored in an artefact. The report layer is optional:
# every number the pipeline reports is produced without it.
GROQ_API_KEY  = os.getenv("GROQ_API_KEY", "")
LLM_MODEL     = os.getenv("AGENTGPCR_LLM", "openai/gpt-oss-120b")
# Reasoning models spend part of the completion budget before writing any text, so the budget
# is generous and configurable; `python -m agents.check_llm` reports how much a model uses.
LLM_MAX_TOKENS = int(os.getenv("AGENTGPCR_LLM_MAX_TOKENS", "3000"))
CLAUDE_MODEL  = LLM_MODEL            # name kept for existing imports

# ── External API URLs ──────────────────────────────────────────────────────────
GPCRDB_BASE_URL  = "https://gpcrdb.org/services"
GTOPDB_BASE_URL  = "https://www.guidetopharmacology.org/services"
HPA_DOWNLOAD_URL = "https://www.proteinatlas.org/download/rna_tissue_consensus.tsv.zip"
UNIPROT_BASE_URL = "https://rest.uniprot.org/uniprotkb"
PUBMED_BASE_URL  = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

# ── Classes ────────────────────────────────────────────────────────────────────
GPROTEIN_CLASSES = ["Gs", "Gi/o", "Gq/11", "G12/13"]
NUM_CLASSES      = len(GPROTEIN_CLASSES)
CLASS_TO_IDX     = {c: i for i, c in enumerate(GPROTEIN_CLASSES)}
IDX_TO_CLASS     = {i: c for c, i in CLASS_TO_IDX.items()}

# ── Confidence tier labels ─────────────────────────────────────────────────────
# Worded from the rule utils/fusion.py applies (batch_fuse); change both together.
TIER_LABELS = {
    1: "all four supervised axes agree and the conformal set is exactly that family. A homology-support "
       "condition was tested and dropped: out-of-fold accuracy did not separate at any similarity cut "
       "(models/tier_threshold.py; it is re-applied automatically if a future run finds a cut)",
    2: "at least three of the four supervised axes agree on the family",
    3: "fewer than three of the four supervised axes agree on the family",
}
