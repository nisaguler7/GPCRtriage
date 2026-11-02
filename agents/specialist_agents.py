"""
agents/specialist_agents.py
Specialist agents called by the LLM orchestrator (drug repurposing REMOVED):
  1. HomologyAgent             - nearest labelled receptors in ESM-2 space + their couplings
  2. ExpressionSimilarityAgent - receptors with the most similar tissue-expression profile
  3. LiteratureAgent           - PubMed search for prior deorphanization evidence
Agents return facts computed from data; the LLM only narrates them.
(Structure / G-protein-interface / ligand-interaction agents are planned, not yet implemented.)
"""

import time
import requests
import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import PUBMED_BASE_URL, PSEUDO_LABEL_SIM_THRESHOLD, GPROTEIN_CLASSES


def _get(url: str, params: dict = None, timeout: int = 20):
    try:
        r = requests.get(url, params=params, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": str(e)}


def _classes(y_row) -> str:
    return "|".join(c for c, v in zip(GPROTEIN_CLASSES, y_row) if v > 0) or "unknown"


class HomologyAgent:
    name = "HomologyAgent"

    def __init__(self, ref_embeddings, ref_names, ref_Y, ref_uniprot=None):
        self.ref_embs, self.ref_names, self.ref_Y = ref_embeddings, ref_names, ref_Y
        self.ref_uniprot = ref_uniprot or [""] * len(ref_names)

    def run(self, orphan_embedding, orphan_name, top_k=3):
        # The same centred cosine the pipeline uses for neighbours and tiers (models/similarity.py): raw
        # cosine of mean-pooled ESM vectors is above 0.9 for almost any pair, so the two would otherwise
        # report different "nearest" receptors for the same orphan.
        from models.similarity import centred_cos
        sims = centred_cos(np.asarray(orphan_embedding)[None, :], self.ref_embs)[0]
        top = np.argsort(-sims)[:top_k]
        neighbors = [{"entry_name": self.ref_names[i], "uniprot_id": self.ref_uniprot[i],
                      "similarity": round(float(sims[i]), 4), "gprotein_class": _classes(self.ref_Y[i]),
                      "is_confident": bool(sims[i] >= PSEUDO_LABEL_SIM_THRESHOLD)} for i in top]
        return {"agent": self.name, "orphan": orphan_name, "similarity": "centred cosine (labelled-set statistics)",
                "neighbors": neighbors,
                "summary": (f"Nearest labelled relative: {neighbors[0]['entry_name']} "
                            f"(centred cosine={neighbors[0]['similarity']:.3f}, "
                            f"G-protein={neighbors[0]['gprotein_class']})")}


class ExpressionSimilarityAgent:
    """Receptor-to-receptor expression-pattern similarity from the feature store.

    Reports a measured negative result: the expression axis scores below its own permutation null and
    is zeroed by the fusion rule. The neighbour it names is context for the reader, not support for
    the prediction - models/expression_similarity.py carries the numbers and why the axis is kept.
    """
    name = "ExpressionSimilarityAgent"

    def __init__(self, S, names, genes, label_idx, Y, coverage=None):
        self.S, self.names, self.genes = S, names, genes
        self.label_idx, self.Y = np.asarray(label_idx), Y
        self.coverage = coverage

    def run(self, receptor_index, top_k=5):
        from models.expression_similarity import ExpressionSimilarity, expression_vote
        if self.S is None or not np.isfinite(self.S[receptor_index]).any() or \
                not np.isfinite(self.S[receptor_index, receptor_index]):
            return {"agent": self.name, "available": False, "neighbors": [],
                    "summary": "No expression profile available for this receptor in the loaded resources."}
        nb = ExpressionSimilarity.neighbours(self.S, receptor_index, self.label_idx, top_k)
        pos = {int(g): j for j, g in enumerate(self.label_idx)}
        neighbors = [{"entry_name": self.names[i], "gene": self.genes[i], "expression_spearman": round(s, 3),
                      "gprotein_class": _classes(self.Y[pos[i]])} for i, s in nb]
        vote = expression_vote(self.S, self.Y, self.label_idx, np.array([receptor_index]), top_k=top_k)[0]
        top = GPROTEIN_CLASSES[int(vote.argmax())]
        return {"agent": self.name, "available": True, "neighbors": neighbors,
                "expression_vote": {c: round(float(v), 3) for c, v in zip(GPROTEIN_CLASSES, vote)},
                "summary": (f"Most similar expression pattern among labelled receptors: "
                            f"{neighbors[0]['entry_name']} (rho={neighbors[0]['expression_spearman']}, "
                            f"{neighbors[0]['gprotein_class']}); expression-weighted vote favours {top}. "
                            "Co-expression did NOT predict coupling in cross-validation - this axis "
                            "scored below its own permutation null and carries fusion weight 0 "
                            "(outputs/cv_summary.json). Treat the neighbour as context, not evidence."
                            if neighbors else "No labelled receptor with a comparable expression profile.")}


class LiteratureAgent:
    name = "LiteratureAgent"

    def _pubmed_search(self, query, max_results=5):
        search_url  = f"{PUBMED_BASE_URL}/esearch.fcgi"
        search_data = _get(search_url, {
            "db": "pubmed", "term": query,
            "retmax": max_results, "retmode": "json"
        })
        if not search_data or "error" in search_data:
            return []

        pmids = search_data.get("esearchresult", {}).get("idlist", [])
        if not pmids:
            return []

        fetch_url = f"{PUBMED_BASE_URL}/efetch.fcgi"
        try:
            resp = requests.get(fetch_url, params={
                "db": "pubmed", "id": ",".join(pmids),
                "retmode": "xml", "rettype": "abstract"
            }, timeout=30)
            resp.raise_for_status()
            return self._parse_xml_abstracts(resp.text, pmids)
        except Exception as e:
            return [{"error": str(e)}]

    def _parse_xml_abstracts(self, xml_text, pmids):
        import re
        title_pat    = re.compile(r"<ArticleTitle>(.*?)</ArticleTitle>",   re.DOTALL)
        abstract_pat = re.compile(r"<AbstractText.*?>(.*?)</AbstractText>", re.DOTALL)
        pmid_pat     = re.compile(r"<PMID Version=\"1\">(.*?)</PMID>")
        clean        = re.compile(r"<.*?>")

        titles    = title_pat.findall(xml_text)
        abstracts = abstract_pat.findall(xml_text)
        pids      = pmid_pat.findall(xml_text)
        articles  = []
        for t, a, p in zip(titles, abstracts, pids):
            articles.append({
                "pmid":     p,
                "title":    clean.sub("", t).strip(),
                "abstract": clean.sub("", a).strip()[:500] + "...",
            })
        return articles

    def run(self, entry_name, gene_name=""):
        # parentheses matter: (receptor name) AND (deorphanization terms)
        query  = (f'("{entry_name}"[Title/Abstract] OR "{gene_name}"[Title/Abstract]) '
                  f'AND ("deorphanization"[Title/Abstract] OR "deorphanisation"[Title/Abstract] '
                  f'OR "orphan GPCR"[Title/Abstract] OR "cognate ligand"[Title/Abstract])')
        papers = self._pubmed_search(query, max_results=5)
        if not papers:
            papers = self._pubmed_search(f'"{gene_name or entry_name}" GPCR ligand', 5)
        return {
            "agent":   self.name,
            "papers":  papers,
            "n_found": len(papers),
            "summary": (
                f"Found {len(papers)} relevant papers. "
                + (f"Top: '{papers[0]['title']}'" if papers else "No papers found.")
            ),
        }


def build_agents(store: dict) -> dict:
    return {
        "HomologyAgent": HomologyAgent(store["no_embs"], store["no_names"], store["Y"],
                                       [store["uniprot"][i] for i in store["label_idx"]]),
        "ExpressionSimilarityAgent": ExpressionSimilarityAgent(
            store.get("S_expr"), store["names"], store["genes"], store["label_idx"], store["Y"]),
        "LiteratureAgent": LiteratureAgent(),
    }
