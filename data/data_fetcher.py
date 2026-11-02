"""
data/data_fetcher.py
IUPHAR Class A orphan list (authority for orphan membership) + UniProt sequence helper.

Orphan list: Full IUPHAR Class A orphan list from:
  https://www.guidetopharmacology.org/GRAC/FamilyDisplayForward?familyId=16
  Categorized as:
    - No pharmacology (familyId=1111)
    - Only surrogate ligands (familyId=1112)
    - Emerging pharmacology (familyId=1113)
    - GPR42, GPR84 (familyId=1115)
    - LGR4, LGR5, LGR6 (familyId=1116)
    - MAS1, BB3, GPR17 (familyId=1114)
"""

import time
import requests
import pandas as pd
from pathlib import Path
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import DATA_DIR, GPCRDB_BASE_URL, UNIPROT_BASE_URL


def _get(url, params=None, retries=3):
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            print(f"  [fetch] Attempt {attempt+1} failed for {url}: {e}")
            time.sleep(2 ** attempt)
    return None


def fetch_class_a_gpcrs(force=False):
    cache = DATA_DIR / "class_a_gpcrs.csv"
    if cache.exists() and not force:
        print("[data] Loading Class A GPCRs from cache.")
        return pd.read_csv(cache)

    print("[data] Using full IUPHAR Class A orphan list...")
    data = _get_builtin_class_a_list()

    rows = []
    for r in data:
        family = r.get("family", "")
        name   = r.get("name", "")
        rows.append({
            "entry_name": r.get("entry_name", ""),
            "uniprot_id": r.get("accession", ""),
            "name":       name,
            "family":     family,
            "iuphar_category": r.get("iuphar_category", ""),
            "is_orphan":  r.get("ligand_type", "") == "orphan",
        })

    df = pd.DataFrame(rows).drop_duplicates("entry_name")
    df = df[df["entry_name"].str.len() > 0].reset_index(drop=True)
    df.to_csv(cache, index=False)
    n_orphan = df["is_orphan"].sum()
    print(f"  -> {len(df)} receptors ({n_orphan} orphans, {len(df)-n_orphan} non-orphans)")
    return df


def _get_builtin_class_a_list():
    """
    IUPHAR Class A orphan GPCRs — exact list from guidetopharmacology.org
    familyId=16 (Class A Orphans, excluding tentative pseudogenes)

    UniProt accessions from UniProt.org (human canonical sequences).
    """
    receptors = [

        # ── No pharmacology (familyId=1111) — 22 receptors ────────────────────
        {"entry_name": "gpr20_human",    "accession": "Q99678", "name": "GPR20",    "family": "Class A orphan", "iuphar_category": "no_pharmacology",      "ligand_type": "orphan"},
        {"entry_name": "gpr22_human",    "accession": "Q99680", "name": "GPR22",    "family": "Class A orphan", "iuphar_category": "no_pharmacology",      "ligand_type": "orphan"},
        {"entry_name": "gpr26_human",    "accession": "Q8NDV2", "name": "GPR26",    "family": "Class A orphan", "iuphar_category": "no_pharmacology",      "ligand_type": "orphan"},
        {"entry_name": "gpr33_human",    "accession": "Q49SQ1", "name": "GPR33",    "family": "Class A orphan", "iuphar_category": "no_pharmacology",      "ligand_type": "orphan"},
        {"entry_name": "gpr45_human",    "accession": "Q9Y5Y3", "name": "GPR45",    "family": "Class A orphan", "iuphar_category": "no_pharmacology",      "ligand_type": "orphan"},
        {"entry_name": "gpr50_human",    "accession": "Q13585", "name": "GPR50",    "family": "Class A orphan", "iuphar_category": "no_pharmacology",      "ligand_type": "orphan"},
        {"entry_name": "gpr62_human",    "accession": "Q9BZJ7", "name": "GPR62",    "family": "Class A orphan", "iuphar_category": "no_pharmacology",      "ligand_type": "orphan"},
        {"entry_name": "gpr78_human",    "accession": "Q9NQ88", "name": "GPR78",    "family": "Class A orphan", "iuphar_category": "no_pharmacology",      "ligand_type": "orphan"},
        {"entry_name": "gpr79_human",    "accession": "Q9NRG4", "name": "GPR79",    "family": "Class A orphan", "iuphar_category": "no_pharmacology",      "ligand_type": "orphan"},
        {"entry_name": "gpr82_human",    "accession": "Q9NRG3", "name": "GPR82",    "family": "Class A orphan", "iuphar_category": "no_pharmacology",      "ligand_type": "orphan"},
        {"entry_name": "gpr135_human",   "accession": "Q8IZ08", "name": "GPR135",   "family": "Class A orphan", "iuphar_category": "no_pharmacology",      "ligand_type": "orphan"},
        {"entry_name": "gpr141_human",   "accession": "Q7Z602", "name": "GPR141",   "family": "Class A orphan", "iuphar_category": "no_pharmacology",      "ligand_type": "orphan"},
        {"entry_name": "gpr148_human",   "accession": "Q8TDV0", "name": "GPR148",   "family": "Class A orphan", "iuphar_category": "no_pharmacology",      "ligand_type": "orphan"},
        {"entry_name": "gpr149_human",   "accession": "Q8TDT2", "name": "GPR149",   "family": "Class A orphan", "iuphar_category": "no_pharmacology",      "ligand_type": "orphan"},
        {"entry_name": "gpr150_human",   "accession": "Q8TDS7", "name": "GPR150",   "family": "Class A orphan", "iuphar_category": "no_pharmacology",      "ligand_type": "orphan"},
        {"entry_name": "gpr152_human",   "accession": "Q8TDT4", "name": "GPR152",   "family": "Class A orphan", "iuphar_category": "no_pharmacology",      "ligand_type": "orphan"},
        {"entry_name": "gpr153_human",   "accession": "Q9P1E3", "name": "GPR153",   "family": "Class A orphan", "iuphar_category": "no_pharmacology",      "ligand_type": "orphan"},
        {"entry_name": "gpr161_human",   "accession": "Q8N6U8", "name": "GPR161",   "family": "Class A orphan", "iuphar_category": "no_pharmacology",      "ligand_type": "orphan"},
        {"entry_name": "gpr176_human",   "accession": "O00214", "name": "GPR176",   "family": "Class A orphan", "iuphar_category": "no_pharmacology",      "ligand_type": "orphan"},
        {"entry_name": "mrgprf_human",   "accession": "Q96LB1", "name": "MRGPRF",   "family": "Class A orphan", "iuphar_category": "no_pharmacology",      "ligand_type": "orphan"},
        {"entry_name": "mrgprg_human",   "accession": "Q9UKX0", "name": "MRGPRG",   "family": "Class A orphan", "iuphar_category": "no_pharmacology",      "ligand_type": "orphan"},
        {"entry_name": "mrgprx3_human",  "accession": "Q96LB2", "name": "MRGPRX3",  "family": "Class A orphan", "iuphar_category": "no_pharmacology",      "ligand_type": "orphan"},

        # ── Only surrogate ligands (familyId=1112) — 5 receptors ──────────────
        {"entry_name": "gpr21_human",    "accession": "Q99679", "name": "GPR21",    "family": "Class A orphan", "iuphar_category": "surrogate_only",       "ligand_type": "orphan"},
        {"entry_name": "gpr27_human",    "accession": "O14898", "name": "GPR27",    "family": "Class A orphan", "iuphar_category": "surrogate_only",       "ligand_type": "orphan"},
        {"entry_name": "gpr52_human",    "accession": "Q9Y2T5", "name": "GPR52",    "family": "Class A orphan", "iuphar_category": "surrogate_only",       "ligand_type": "orphan"},
        {"entry_name": "gpr85_human",    "accession": "P60893", "name": "GPR85",    "family": "Class A orphan", "iuphar_category": "surrogate_only",       "ligand_type": "orphan"},
        {"entry_name": "gpr88_human",    "accession": "Q9GZN0", "name": "GPR88",    "family": "Class A orphan", "iuphar_category": "surrogate_only",       "ligand_type": "orphan"},

        # ── Emerging pharmacology (familyId=1113) — 40 receptors ──────────────
        {"entry_name": "gpr3_human",     "accession": "P46089", "name": "GPR3",     "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr4_human",     "accession": "P46093", "name": "GPR4",     "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr6_human",     "accession": "P46095", "name": "GPR6",     "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr12_human",    "accession": "P47775", "name": "GPR12",    "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr15_human",    "accession": "P49685", "name": "GPR15",    "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr19_human",    "accession": "P49683", "name": "GPR19",    "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr25_human",    "accession": "O00155", "name": "GPR25",    "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr31_human",    "accession": "O00270", "name": "GPR31",    "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr32_human",    "accession": "O75388", "name": "GPR32",    "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr34_human",    "accession": "Q9UN88", "name": "GPR34",    "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr35_human",    "accession": "Q9GZQ4", "name": "GPR35",    "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr37_human",    "accession": "O15146", "name": "GPR37",    "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr37l1_human",  "accession": "O60883", "name": "GPR37L1",  "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr39_human",    "accession": "O43194", "name": "GPR39",    "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr61_human",    "accession": "Q9BZJ8", "name": "GPR61",    "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr63_human",    "accession": "Q9BZJ6", "name": "GPR63",    "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr65_human",    "accession": "Q8IYS5", "name": "GPR65",    "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr68_human",    "accession": "Q8IYS5", "name": "GPR68",    "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr75_human",    "accession": "Q9UJ42", "name": "GPR75",    "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr83_human",    "accession": "Q9UHM6", "name": "GPR83",    "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr87_human",    "accession": "Q9BY21", "name": "GPR87",    "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr101_human",   "accession": "Q9BXB1", "name": "GPR101",   "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr132_human",   "accession": "Q9UNW8", "name": "GPR132",   "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr139_human",   "accession": "Q6DWK9", "name": "GPR139",   "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr142_human",   "accession": "Q7Z5N0", "name": "GPR142",   "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr146_human",   "accession": "Q96CH1", "name": "GPR146",   "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr151_human",   "accession": "Q8TDT7", "name": "GPR151",   "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr160_human",   "accession": "Q9UJ69", "name": "GPR160",   "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr162_human",   "accession": "P28336", "name": "GPR162",   "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr171_human",   "accession": "P59540", "name": "GPR171",   "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr173_human",   "accession": "Q9NS67", "name": "GPR173",   "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr174_human",   "accession": "Q9BXC1", "name": "GPR174",   "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "gpr183_human",   "accession": "P32249", "name": "GPR183",   "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "mas1l_human",    "accession": "P35410", "name": "MAS1L",    "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "mrgprd_human",   "accession": "Q9UKX2", "name": "MRGPRD",   "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "mrgpre_human",   "accession": "Q9UKX1", "name": "MRGPRE",   "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "mrgprx1_human",  "accession": "Q96LB4", "name": "MRGPRX1",  "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "mrgprx2_human",  "accession": "Q96LB3", "name": "MRGPRX2",  "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "mrgprx4_human",  "accession": "Q96LB0", "name": "MRGPRX4",  "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "p2ry8_human",    "accession": "Q86WK7", "name": "P2RY8",    "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},
        {"entry_name": "p2ry10_human",   "accession": "O00398", "name": "P2RY10",   "family": "Class A orphan", "iuphar_category": "emerging_pharmacology", "ligand_type": "orphan"},

        # ── GPR42, GPR84 (familyId=1115) — 2 receptors ────────────────────────
        {"entry_name": "gpr42_human",    "accession": "Q14392", "name": "GPR42",    "family": "Class A orphan", "iuphar_category": "gpr42_gpr84",          "ligand_type": "orphan"},
        {"entry_name": "gpr84_human",    "accession": "Q9NQ94", "name": "GPR84",    "family": "Class A orphan", "iuphar_category": "gpr42_gpr84",          "ligand_type": "orphan"},

        # ── LGR4, LGR5, LGR6 (familyId=1116) — 3 receptors ───────────────────
        {"entry_name": "lgr4_human",     "accession": "Q9BXB1", "name": "LGR4",     "family": "Class A orphan", "iuphar_category": "lgr",                  "ligand_type": "orphan"},
        {"entry_name": "lgr5_human",     "accession": "O75473", "name": "LGR5",     "family": "Class A orphan", "iuphar_category": "lgr",                  "ligand_type": "orphan"},
        {"entry_name": "lgr6_human",     "accession": "Q9UKL3", "name": "LGR6",     "family": "Class A orphan", "iuphar_category": "lgr",                  "ligand_type": "orphan"},

        # ── MAS1, BB3, GPR17 (familyId=1114) — 3 receptors ───────────────────
        {"entry_name": "mas1_human",     "accession": "P04209", "name": "MAS1",     "family": "Class A orphan", "iuphar_category": "mas1_bb3_gpr17",       "ligand_type": "orphan"},
        {"entry_name": "bb3_human",      "accession": "P32247", "name": "BB3 receptor", "family": "Class A orphan", "iuphar_category": "mas1_bb3_gpr17",  "ligand_type": "orphan"},
        {"entry_name": "gpr17_human",    "accession": "Q13304", "name": "GPR17",    "family": "Class A orphan", "iuphar_category": "mas1_bb3_gpr17",       "ligand_type": "orphan"},

        # ── NON-ORPHAN CLASS A — labeled for transfer learning ─────────────────
        {"entry_name": "adrb1_human",    "accession": "P08588", "name": "Beta-1 adrenergic receptor",   "family": "Adrenoceptor",        "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "adrb2_human",    "accession": "P07550", "name": "Beta-2 adrenergic receptor",   "family": "Adrenoceptor",        "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "adrb3_human",    "accession": "P13945", "name": "Beta-3 adrenergic receptor",   "family": "Adrenoceptor",        "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "adra1a_human",   "accession": "P35348", "name": "Alpha-1a adrenergic receptor", "family": "Adrenoceptor",        "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "adra2a_human",   "accession": "P08913", "name": "Alpha-2a adrenergic receptor", "family": "Adrenoceptor",        "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "drd1_human",     "accession": "P21728", "name": "Dopamine D1 receptor",         "family": "Dopamine receptor",   "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "drd2_human",     "accession": "P14416", "name": "Dopamine D2 receptor",         "family": "Dopamine receptor",   "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "drd3_human",     "accession": "P35462", "name": "Dopamine D3 receptor",         "family": "Dopamine receptor",   "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "drd4_human",     "accession": "P21917", "name": "Dopamine D4 receptor",         "family": "Dopamine receptor",   "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "drd5_human",     "accession": "P30519", "name": "Dopamine D5 receptor",         "family": "Dopamine receptor",   "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "5ht1a_human",    "accession": "P08908", "name": "5-HT1A receptor",              "family": "Serotonin receptor",  "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "5ht1b_human",    "accession": "P28222", "name": "5-HT1B receptor",              "family": "Serotonin receptor",  "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "5ht2a_human",    "accession": "P28223", "name": "5-HT2A receptor",              "family": "Serotonin receptor",  "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "5ht2b_human",    "accession": "P41595", "name": "5-HT2B receptor",              "family": "Serotonin receptor",  "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "5ht2c_human",    "accession": "P28335", "name": "5-HT2C receptor",              "family": "Serotonin receptor",  "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "acm1_human",     "accession": "P11229", "name": "Muscarinic M1 receptor",       "family": "Muscarinic receptor", "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "acm2_human",     "accession": "P08172", "name": "Muscarinic M2 receptor",       "family": "Muscarinic receptor", "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "acm3_human",     "accession": "P20309", "name": "Muscarinic M3 receptor",       "family": "Muscarinic receptor", "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "hrh1_human",     "accession": "P35367", "name": "Histamine H1 receptor",        "family": "Histamine receptor",  "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "hrh2_human",     "accession": "P25021", "name": "Histamine H2 receptor",        "family": "Histamine receptor",  "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "oprm_human",     "accession": "P35372", "name": "Mu-opioid receptor",           "family": "Opioid receptor",     "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "oprd_human",     "accession": "P41143", "name": "Delta-opioid receptor",        "family": "Opioid receptor",     "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "oprk_human",     "accession": "P41145", "name": "Kappa-opioid receptor",        "family": "Opioid receptor",     "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "cnr1_human",     "accession": "P21554", "name": "Cannabinoid CB1 receptor",     "family": "Cannabinoid receptor","iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "cnr2_human",     "accession": "P34972", "name": "Cannabinoid CB2 receptor",     "family": "Cannabinoid receptor","iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "aa1r_human",     "accession": "P30542", "name": "Adenosine A1 receptor",        "family": "Adenosine receptor",  "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "aa2ar_human",    "accession": "P29274", "name": "Adenosine A2a receptor",       "family": "Adenosine receptor",  "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "aa2br_human",    "accession": "P29275", "name": "Adenosine A2b receptor",       "family": "Adenosine receptor",  "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "aa3r_human",     "accession": "P33765", "name": "Adenosine A3 receptor",        "family": "Adenosine receptor",  "iuphar_category": "labeled", "ligand_type": "small-molecule"},
        {"entry_name": "ccr1_human",     "accession": "P32246", "name": "C-C chemokine receptor 1",     "family": "Chemokine receptor",  "iuphar_category": "labeled", "ligand_type": "peptide"},
        {"entry_name": "ccr2_human",     "accession": "P41597", "name": "C-C chemokine receptor 2",     "family": "Chemokine receptor",  "iuphar_category": "labeled", "ligand_type": "peptide"},
        {"entry_name": "ccr5_human",     "accession": "P51681", "name": "C-C chemokine receptor 5",     "family": "Chemokine receptor",  "iuphar_category": "labeled", "ligand_type": "peptide"},
        {"entry_name": "cxcr4_human",    "accession": "P61073", "name": "CXCR4",                        "family": "Chemokine receptor",  "iuphar_category": "labeled", "ligand_type": "peptide"},
    ]
    return receptors


def fetch_sequence(uniprot_id):
    url = f"{UNIPROT_BASE_URL}/{uniprot_id}.fasta"
    try:
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        lines = resp.text.strip().split("\n")
        return "".join(lines[1:])
    except Exception as e:
        print(f"  [seq] Could not fetch {uniprot_id}: {e}")
        return None


def fetch_all_sequences(df, force=False):
    cache = DATA_DIR / "sequences.csv"
    if cache.exists() and not force:
        print("[data] Loading sequences from cache.")
        seq_df = pd.read_csv(cache)
        return df.merge(seq_df[["uniprot_id", "sequence"]], on="uniprot_id", how="left")

    print("[data] Fetching sequences from UniProt...")
    seqs = {}
    for uid in tqdm(df["uniprot_id"].unique()):
        if pd.isna(uid) or uid == "":
            continue
        seqs[uid] = fetch_sequence(uid)
        time.sleep(0.2)

    seq_df = pd.DataFrame({"uniprot_id": list(seqs.keys()),
                           "sequence":    list(seqs.values())})
    seq_df.to_csv(cache, index=False)
    df = df.merge(seq_df, on="uniprot_id", how="left")
    df = df[df["sequence"].notna()].reset_index(drop=True)
    print(f"  -> {len(df)} receptors with sequences")
    return df


# NOTE: the prototype's fetch_coupling_labels()/_get_builtin_coupling_labels() (33 hand-typed labels with a
# silent fallback) were REMOVED. Labels now come only from data/fetch_verified_labels.py (GtoPdb, with
# provenance) via data/label_store.py. This module only supplies the IUPHAR orphan list (76 receptors).


ORPHAN_RESOLVED = DATA_DIR / "orphan_list_resolved.csv"


def load_orphan_list() -> list[dict]:
    """
    The 76 IUPHAR Class A orphans. Uses the UniProt-verified accessions from
    data/orphan_list_resolved.csv (written by fetch_verified_labels.resolve_orphans) when present.
    The built-in accessions were typed by hand and are KNOWN to contain errors (two accessions are
    shared by two different receptors), so without the resolved file we refuse duplicate accessions.
    """
    base = [r for r in _get_builtin_class_a_list() if r["ligand_type"] == "orphan"]
    if ORPHAN_RESOLVED.exists():
        res = pd.read_csv(ORPHAN_RESOLVED)
        bad = res[~res["status"].astype(str).str.startswith("ok")]
        if len(bad):
            raise RuntimeError(f"{len(bad)} orphans unresolved in {ORPHAN_RESOLVED}: {bad['entry_name'].tolist()}")
        acc = dict(zip(res["entry_name"], res["accession_uniprot"].fillna("")))
        return [{**r, "accession": acc[r["entry_name"]]} for r in base]
    seen = {}
    for r in base:
        seen.setdefault(r["accession"], []).append(r["entry_name"])
    dup = {a: n for a, n in seen.items() if len(n) > 1}
    if dup:
        raise RuntimeError(f"Built-in orphan list has duplicate UniProt accessions {dup}. "
                           "Run `python -m data.fetch_verified_labels` to resolve accessions from UniProt.")
    return base
