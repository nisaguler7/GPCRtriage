"""
agents/orchestrator.py
Uncertainty-aware ReAct orchestrator (Groq LLaMA 3.3). Drug repurposing REMOVED.

Anti-hallucination design
  * Numbers, tiers, neighbours and conformal sets come from code, not from the LLM.
  * Report cannot be accepted until HomologyAgent, ExpressionSimilarityAgent and LiteratureAgent
    have returned; missing ones are run by the orchestrator itself.
  * The LLM narrates; the evidence block is appended verbatim from agent observations.
  * Pseudogene-flagged receptors never reach the LLM.
"""

import os
import re
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import GROQ_API_KEY, LLM_MODEL, LLM_MAX_TOKENS, CONFIDENCE_HIGH_THRESHOLD, TIER_LABELS

REQUIRED = ("HomologyAgent", "ExpressionSimilarityAgent", "LiteratureAgent")

SYSTEM_PROMPT = """You are an expert computational pharmacologist specialising in
Class A orphan GPCR deorphanization (predicting which G-protein family an orphan receptor couples to).

Tools: HomologyAgent, ExpressionSimilarityAgent, LiteratureAgent.

MANDATORY WORKFLOW
1. ACTION: HomologyAgent                 (wait for OBSERVATION)
2. ACTION: ExpressionSimilarityAgent     (wait for OBSERVATION)
3. ACTION: LiteratureAgent               (wait for OBSERVATION)
4. FINAL REPORT (only after all three observations)

RULES
- Use ONLY facts present in the model summary and OBSERVATIONs. Never invent ligands, papers,
  PMIDs, receptors or numbers. If an agent reports no data, say so.
- The FLAGGED FAMILIES are the pipeline's primary output. A receptor can be flagged for several,
  which is what the biology does. Lead with them.
- The single "top-1" family is a convenience: it forces one class on a receptor that may couple to
  several, and it can never name G12/13, because no labelled receptor has G12/13 as its only
  coupling. Never present top-1 as the result on its own, and never say a receptor does not couple
  to G12/13 merely because top-1 did not name it.
- The conformal set is the only output with a guarantee, and the guarantee is per receptor: the set
  contains a true coupling about 90% of the time. It is not a per-family statement.
- Co-expression did NOT predict coupling in cross-validation: that axis scored below its own
  permutation null and carries weight 0. Report its neighbour as context, never as support.
- Do not name drugs or propose drug repositioning.

FINAL REPORT FORMAT
FINAL REPORT:
**Flagged families:** [families flagged, or "none"] - the primary output; several may be flagged.
**Top-1 (a convenience):** [family], tier [N]. One forced class; read it beside the flags.
**Conformal set (90%):** [set] - the families that cannot be ruled out.
**Nearest labelled receptor:** [name] (similarity=[x]) couples to [family].
**Supporting evidence:**
- Homology: ...
- Expression similarity: ... (context only; this axis has no cross-validated skill)
- Literature: ...
**Caveats:** [disagreements between the flags, top-1 and the conformal set; conformal-set width;
missing data; anything the agents could not find]
**Conclusion:** Computational hypothesis only; experimental validation is required.
Confidence threshold = {threshold}
""".format(threshold=CONFIDENCE_HIGH_THRESHOLD)


def _evidence_report(p: dict, done: dict) -> str:
    """Report composed from the pipeline numbers and the agent observations, without a language model.
    Used when the model returns no usable text, so that a receptor always gets a report and the report
    can never contain anything the agents did not return."""
    ml = p["ml_output"]
    lines = [f"**Flagged families:** {p.get('family_candidates') or 'none'} "
             f"— the primary output; a receptor can be flagged for several.",
             f"**Per-family scores:** {p.get('family_scores', 'not available')}",
             f"**Conformal set (alpha = 0.1):** {p['conformal_set']} — the calibrated statement, "
             f"per receptor rather than per family.",
             f"**Top-1 (a convenience):** {p['predicted_class']} "
             f"(confidence {p['confidence']:.2f}, tier {p['tier']}). One forced class; it can never "
             f"name G12/13, so its silence about a family means nothing.",
             f"**Fused probabilities:** {p['fused_probs']}",
             f"**Axis votes:** {p['axis_votes']}",
             f"**Nearest labelled receptor:** {ml['nearest_neighbor']} (cosine {ml['neighbor_sim']:.3f}, "
             f"percentile {ml.get('neighbor_sim_percentile')})",
             "", "**Evidence returned by the agents:**"]
    for name in REQUIRED:
        r = done.get(name)
        lines.append(f"- {name}: {(r.get('summary') or r.get('error') or 'no data') if r else 'not run'}")
    lines += ["", "**Caveats:** the co-expression axis scored below its own permutation null in "
              "cross-validation and carries weight 0, so its neighbour is context, not support; "
              "absence of a reported coupling is not evidence of non-coupling.",
              "**Conclusion:** computational hypothesis only; experimental validation is required.",
              "", "*Composed from the agent observations without a language model.*"]
    return "\n".join(lines)


def _default_input(tool_name: str, prediction: dict) -> dict:
    name = prediction.get("entry_name", "")
    return {"HomologyAgent": {"orphan_name": name, "top_k": 3},
            "ExpressionSimilarityAgent": {"receptor_index": prediction.get("global_idx", -1), "top_k": 5},
            "LiteratureAgent": {"entry_name": name, "gene_name": prediction.get("gene", "") or name.split("_")[0].upper()},
            }.get(tool_name, {})


class OGPCROrchestrator:
    MAX_TURNS = 8
    AGENT_NAMES = list(REQUIRED)

    def __init__(self, agents: dict):
        self.agents = agents
        from groq import Groq
        key = os.environ.get("GROQ_API_KEY", GROQ_API_KEY)
        if not key or key == "your-key-here":
            raise RuntimeError("GROQ_API_KEY is not set (environment variable or .env; never commit it).")
        self.client = Groq(api_key=key)
        self.model = LLM_MODEL

    # ── tool dispatch ────────────────────────────────────────────────────────
    def _dispatch_tool(self, tool_name: str, tool_input: dict, prediction: dict) -> dict:
        agent = self.agents.get(tool_name)
        if agent is None:
            return {"error": f"Unknown agent: {tool_name}"}
        try:
            if tool_name == "HomologyAgent":
                return agent.run(prediction.get("orphan_embedding"), tool_input.get("orphan_name", ""),
                                 top_k=tool_input.get("top_k", 3))
            if tool_name == "ExpressionSimilarityAgent":
                return agent.run(int(tool_input.get("receptor_index", -1)), top_k=tool_input.get("top_k", 5))
            if tool_name == "LiteratureAgent":
                return agent.run(tool_input.get("entry_name", ""), tool_input.get("gene_name", ""))
            return {"error": "Unhandled agent"}
        except Exception as e:                                   # noqa: BLE001
            return {"error": str(e)}

    @staticmethod
    def _only_scaffolding(text: str) -> bool:
        """True when the model wrote nothing but its own tool-call lines. Those are protocol, not a
        report, and must never reach the reader as one."""
        body = re.sub(r"(?mi)^\s*(ACTION|TARGET|OBSERVATION)\s*:.*$", "", text)
        return not re.search(r"[A-Za-z]{3}", body)

    def _parse_agent_calls(self, text: str) -> list[str]:
        found = []
        for name in self.AGENT_NAMES:
            pat = re.compile(r"(?:ACTION\s*:\s*(?:Call\s+)?|(?:I will|I'll|Let me|Going to|Will)\s+"
                             r"(?:call|use|invoke)\s+)" + re.escape(name), re.I)
            if pat.search(text):
                found.append(name)
        return found

    def _run_agent(self, name, prediction, done: dict, stream_callback):
        if name in done:
            return None
        res = self._dispatch_tool(name, _default_input(name, prediction), prediction)
        done[name] = res
        summary = res.get("summary") or res.get("error") or json.dumps(res)[:200]
        if stream_callback:
            stream_callback(f"\n[{name}] {summary}\n")
        return {"tool": name, "input": _default_input(name, prediction), "result_summary": summary}

    def _initial_message(self, p: dict) -> str:
        ml, dl = p["ml_output"], p["dl_output"]
        never = p.get("families_never_flagged") or []
        return f"""Analyze orphan GPCR: {p['entry_name']} (UniProt: {p['uniprot_id']})

MODEL OUTPUT (computed, not to be altered)

PRIMARY - per-family, several may apply
Flagged families:      {p.get('family_candidates') or 'none'}
Per-family scores:     {p.get('family_scores', 'not available')}
Flag thresholds:       {p.get('family_thresholds', 'not available')}
Never flagged (no CV signal): {never or 'none'}

CALIBRATED STATEMENT
Conformal set (90%):   {p['conformal_set']}

SECONDARY - one forced class, cannot name G12/13
Top-1:                 {p['predicted_class']} (confidence {p['confidence']:.3f}), tier {p['tier']}
Fused probabilities:   {p['fused_probs']}
Axis votes:            {p['axis_votes']}
DL uncertainty:        {dl['uncertainty']:.3f}

CONTEXT
Nearest labelled:      {ml['nearest_neighbor']} (cos={ml['neighbor_sim']:.3f}, percentile={ml.get('neighbor_sim_percentile')})
Label provenance:      {p['label_provenance']}

Follow the MANDATORY WORKFLOW. Call HomologyAgent first."""

    # ── main loop ────────────────────────────────────────────────────────────
    def run(self, prediction: dict, stream_callback=None) -> dict:
        if prediction.get("status") == "not_predictable":
            return {"report": f"**Not predictable.** {prediction['reason']}.", "agent_calls": [],
                    "tier": None, "tier_label": "not predictable (pseudogene flag)", "n_turns": 0}

        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": self._initial_message(prediction)}]
        done: dict[str, dict] = {}
        agent_calls, final_report, all_text, turn = [], "", [], 0
        # Kept across turns. An agent runs once, so its observation used to appear in one prompt only;
        # from the next turn on the model was asked to continue with nothing in front of it, and it
        # answered the only way it could - by repeating its ACTION lines until the turn budget ran out.
        observations: list[str] = []

        def observe(name):
            r = self._run_agent(name, prediction, done, stream_callback)
            if r:
                agent_calls.append(r)
                observations.append(f"OBSERVATION from {name}: "
                                    f"{json.dumps(done[name], default=str)[:1500]}")

        while turn < self.MAX_TURNS:
            turn += 1
            reply = self.client.chat.completions.create(
                model=LLM_MODEL, max_tokens=LLM_MAX_TOKENS, temperature=0.1, messages=messages
            ).choices[0].message.content or ""
            all_text.append(reply)
            if stream_callback:
                stream_callback(reply)

            for name in self._parse_agent_calls(reply):
                observe(name)

            missing = [a for a in REQUIRED if a not in done]
            if "FINAL REPORT:" in reply:
                if missing:                                         # premature report -> run the rest ourselves
                    messages.append({"role": "assistant", "content": reply.split("FINAL REPORT:")[0]})
                    for name in missing:
                        observe(name)
                    messages.append({"role": "user", "content": "\n".join(observations) +
                                     "\n\nNow write the FINAL REPORT using only these observations."})
                    continue
                final_report = reply.split("FINAL REPORT:", 1)[1].strip()
                break

            messages.append({"role": "assistant", "content": reply})
            if missing and turn >= 2:                               # LLM is not calling tools -> force
                for name in missing:
                    observe(name)
                missing = []
            if not observations:
                nudge = ("Call ACTION: HomologyAgent, then ACTION: ExpressionSimilarityAgent, then "
                         "ACTION: LiteratureAgent.")
            elif missing:
                nudge = (f"Still to call: {', '.join(missing)}. Then write the FINAL REPORT.")
            else:
                # Without this the model is told to "continue" with every agent already spent, and it
                # repeats its ACTION lines - which is how the same three turned up twice in one report.
                nudge = ("All three agents have returned and no further ACTION line will be answered. "
                         "Write the FINAL REPORT now, beginning with the line 'FINAL REPORT:'.")
            messages.append({"role": "user", "content": ("\n".join(observations) + "\n\n" + nudge).strip()})

        # the model may return no usable text (a reasoning model can spend the whole budget before
        # writing any): every agent is run regardless, and the report is then composed from their output.
        for name in [a for a in REQUIRED if a not in done]:
            observe(name)
        written_by_llm = bool(final_report.strip())
        loose = "\n\n".join(x for x in all_text if x.strip()).strip()
        report = final_report.strip() or ("" if self._only_scaffolding(loose) else loose) \
            or _evidence_report(prediction, done)
        tier = prediction["tier"]
        return {"report": report, "agent_calls": agent_calls, "written_by_llm": written_by_llm,
                "agent_results": done, "tier": tier, "tier_label": TIER_LABELS[tier], "n_turns": turn,
                "model": LLM_MODEL}
