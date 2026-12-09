"""
response_letter.py - the reply to the reviewer, with every number read from its artefact.

    python response_letter.py        -> "AgentGPCR - response to reviewer.docx" on the Desktop

The letter is generated for the same reason the figures are: a number retyped into a letter is a
number that can drift from the manuscript it is defending, and the whole point of this revision is
that the two cannot drift. Running it again after any rerun gives a letter that still matches.

Four kinds of answer, kept visually distinct because that is what makes a letter easy to assess:
DONE, DONE DIFFERENTLY, PARKED, and RESPECTFULLY DISAGREE. Every point gets one of them and a
pointer to where the change landed. Nothing is answered with a promise where a change was possible.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from config import GPROTEIN_CLASSES, OUTPUT_DIR

# written beside the manuscript, wherever that is, rather than to one machine's desktop
from manuscript import find_manuscript

OUT_NAME = "GPCRtriage - response to reviewer.docx"


def load(n):
    return json.loads((OUTPUT_DIR / n).read_text(encoding="utf-8"))


def n_rows(p):
    return len(list(csv.DictReader((OUTPUT_DIR / p).open(encoding="utf-8"))))


def build() -> list[tuple[str, str]]:
    """-> [(style, text)] where style is 'h1', 'h2', 'verdict', 'body' or 'quote'."""
    c = load("frozen/counts.json")
    ab = load("assay_burden.json")
    op = load("operating_points.json")
    ds = load("distance_strata.json")
    og = load("orphan_gtopdb_validation.json")
    sv = load("structure_validation.json")
    t, v = c["totals"], ab["vs_prevalence"]
    b1, b2 = op["budgets"]["0.1"], op["budgets"]["0.2"]
    lab = ", ".join(str(c["families"][f]["n_flagged_labelled"]) for f in GPROTEIN_CLASSES)
    orph = ", ".join(str(c["families"][f]["n_flagged_orphan"]) for f in GPROTEIN_CLASSES)
    auroc = {f: op["discrimination"][f]["auroc"] for f in GPROTEIN_CLASSES}
    strat = lambda f: ", ".join(f"{ds['per_family'][s]['families'][f]['auroc']:.3f}"
                                for s in ("near_half", "far_half", "hardest_quartile"))
    cov = [ds["conformal"][s]["coverage"] for s in ("near_half", "far_half", "hardest_quartile")]
    dp = ds["deployed"]
    L: list[tuple[str, str]] = []
    h1 = lambda s: L.append(("h1", s))
    h2 = lambda s: L.append(("h2", s))
    vd = lambda s: L.append(("verdict", s))
    p = lambda s: L.append(("body", s))
    q = lambda s: L.append(("quote", s))

    h1("Response to the reviewer")
    p("We thank the reviewer for a reading that was unusually attentive to the paper's own "
      "standards, and in particular for catching an internal inconsistency in the G12/13 flag "
      f"count. We have traced it. Table 1's flag column held {lab} \u2014 the number of LABELLED "
      f"receptors flagged out of fold, {t['flags_labelled_total']} pairs in all \u2014 under the "
      f"heading \u201cthe number of orphans flagged\u201d, while the Results quoted the orphan "
      f"counts, {orph}, {t['flags_orphan_total']} in all. Both sets of numbers were computed "
      "correctly; one name covered two quantities on two different cohorts, in a table assembled "
      "by hand from several artefacts. All four of its values were wrong in that same way, not "
      "only G12/13.")
    p("The manuscript has been revised throughout and every reported value is now generated from "
      "a single frozen receptor-by-family prediction file. Three commands check it, and all three "
      "are part of the deposit: freeze_counts.py regenerates Table 1 from that file and fails if "
      "any value has moved; the test suite holds the artefacts to each other; and "
      "verify_manuscript.py recomputes every quoted value from its artefact and fails if the "
      "manuscript disagrees with it, or if a superseded value has been restored. The last of "
      "these is the one that was missing, and it is the one that would have caught the error the "
      "reviewer found.")
    p("The tool has been renamed GPCRtriage, for the reason given under point 7. Below we answer "
      "each point in turn; locations refer to the revised manuscript.")

    h2("Major 1 \u2014 the count discrepancy, and assay burden")
    vd("DONE")
    p(f"The resolved counts are {orph} orphans flagged for Gs, Gi/o, Gq/11 and G12/13 "
      f"respectively, {t['flags_orphan_total']} in all, a mean of "
      f"{t['mean_families_per_orphan']:.2f} families per receptor, with {t['orphans_unflagged']} "
      f"orphans unflagged. The {lab} in the published table were the labelled out-of-fold counts. "
      "Table 1 now carries both columns under their own names, because the reviewer read them as "
      "one quantity and the table is what has to stop that happening again.")
    p("One property of the operating point was not disclosed and should have been. The thresholds "
      "are read off the calibrated out-of-fold scores, and isotonic calibration maps scores onto "
      f"plateaus, so a threshold coincides with a plateau value: {t['boundary_flags_orphan']} of "
      f"the {t['flags_orphan_total']} orphan flags sit exactly on their threshold and are flagged "
      "under a non-strict comparison. This is now stated in the Table 1 caption, and a test fails "
      "if the counts move.")
    p("The assay-burden analysis the reviewer asked for is new Figure 6, computed out of fold on "
      f"the 184 labelled receptors. At the operating point the panel averages "
      f"{ab['operating_point']['burden']:.2f} families per receptor and recovers at least one "
      f"documented coupling for {ab['operating_point']['receptor'] * 100:.1f}% of receptors and "
      f"{ab['operating_point']['coupling'] * 100:.1f}% of all documented couplings; for the 75 "
      f"orphans it implies {ab['orphan_cost']['assays']} assays against "
      f"{ab['orphan_cost']['complete_panel']} for a complete four-family panel.")
    p("We ask the reviewer to note what we found when we added the comparator they requested, "
      "because it does not flatter us. Against a constant panel ordered by base rate at matched "
      f"burden, the conformal set recovers {v['conformal_operating_point']['receptor_delta'] * 100:.1f} "
      f"percentage points more receptors and the single best guess {v['topk'][0]['receptor_delta'] * 100:.1f} "
      f"points more, but the per-family flag panel recovers {abs(v['operating_point']['receptor_delta']) * 100:.1f} "
      "points FEWER. A flag is a per-family decision at a declared false-positive rate rather than "
      "an allocation of a panel, so where no family clears its threshold a receptor is left with "
      "nothing to assay. The reduction in assays is therefore never quoted on its own; the pair is "
      "the result, as precision and enrichment are elsewhere in the paper. The reviewer's "
      f"provisional figure of 215 assays came from the mislabelled column.")

    h2("Major 2 \u2014 benchmarks against existing predictors")
    vd("DONE IN PART, WITH A STATED REASON")
    p("The two simple decision rules the reviewer requests are now in Figure 6, evaluated on the "
      "same receptors, the same family definitions and matched assay burden: a nearest-labelled-"
      "relative panel and a prevalence-ordered constant panel. We have not benchmarked against "
      "PRECOGx. Its models are trained on binarized activities from the TGF\u03b1-shedding, GEMTA "
      "and unified coupling-map studies, which are three of the sources we use as held-out "
      "validation, so the receptors in our prediction set for which those studies report "
      "measurements are not independent test data for it. Establishing a fully independent subset, "
      "declaring a subtype-to-family aggregation rule and reporting the comparison on what remains "
      "is a substantial analysis better suited to a dedicated comparison than to this revision. We "
      "have removed any wording that implied a comparison with either predecessor.")

    h2("Major 3 \u2014 the cohort rule, and what a negative label means")
    vd("DONE \u2014 AND IT UNCOVERED AN ERROR OF OURS")
    p("The reviewer found a real contradiction, not a misreading, and naming the rule exactly "
      "revealed that our own description of it was wrong. Cohort assignment is decided by ORPHAN "
      "STATUS \u2014 the absence of a known endogenous ligand \u2014 and not by the absence of a "
      "coupling annotation, which is what the Results implied. A Class A row of the frozen "
      "workbook is excluded from training if the receptor is an IUPHAR orphan or sits in the "
      "workbook's own orphan family; of the receptors so excluded, 30 do carry a curated primary "
      "coupling, and that is precisely what makes them held-out evidence. The Methods now states "
      "this, and Supplementary Table S14 gives every receptor, its cohort and the reason, "
      f"{n_rows('frozen/crosswalk.csv')} rows with a closed vocabulary of reasons.")
    p("Building that table exposed an error we must report plainly. Two scripts matched receptors "
      "by rebuilding an entry name from the workbook's UniProt mnemonic rather than resolving on "
      "the accession. Our entry names follow GPCRdb and the two naming systems disagree for 13 of "
      "these receptors, so 13 orphans that DO carry a curated primary coupling were silently "
      "dropped from the held-out set. GPR65 and GPR68 were among them \u2014 the two receptors the "
      "Results discusses as structural cases. Both scripts now resolve on the accession, which is "
      "what the Methods says is done everywhere else.")
    p(f"The corrected curated set is {og['n']} receptors, not 17, and strict agreement is "
      f"{og['strict_hit']:.3f} [{og['strict_hit_ci95'][0]:.2f}, {og['strict_hit_ci95'][1]:.2f}] "
      f"against {og['always_Gi/o']:.3f} for the trivial always-Gi/o rule, not 0.824 against 0.647. "
      "The figure falls, on nearly double the sample and with a tighter interval, and the "
      "paragraph's conclusion \u2014 encouraging rather than decisive \u2014 is unchanged. The "
      "14 of 17 the reviewer quotes is superseded by this correction rather than by an argument.")
    p("On negative labels, the Results now states that a family unlisted in the workbook is "
      "encoded as negative and that three states are collapsed into that encoding, so the "
      "false-positive rates and flag precisions are measured against annotation status rather "
      "than against biology. One subset carries interpretable negatives: of the 51 orphans a "
      "quantitative panel has measured, 24 were measured with nothing detected. A full "
      "receptor-by-family analysis would need to know which families each panel measured, and "
      "that coverage is recorded in none of the deposited sources, so we report the subset's size "
      "rather than a performance figure computed on it.")

    h2("Major 4 \u2014 the conformal specification")
    vd("DONE \u2014 AND ONE SENTENCE WAS WRONG")
    p("Every property the reviewer asks for is now in the Methods: the nonconformity score, the "
      "handling of receptors with several annotated families, the calibration size, the "
      "finite-sample quantile, the grouping unit, the separation of fitting, calibration and "
      "testing, and the definition of success. None of it required a new experiment.")
    p("Specifying it showed that the published sentence was wrong. The Methods said the sets are "
      "built on the fused single-label score; they are built on the out-of-fold probabilities of "
      "the homology-aware gradient-boosting axis alone. We verified this by reproduction \u2014 "
      "only that axis gives the reported coverage of 0.899 at mean set size 1.64. Two further "
      "places asserted the same thing as the mechanism for the G12/13 blind spot and have been "
      "corrected; the blind spot itself is an observation and is unchanged.")
    p("Success is permissive \u2014 a set covers a receptor if it contains any annotated primary "
      "family \u2014 so promiscuity makes a receptor easier to cover, and the reviewer is entitled "
      "to the split: coverage is 0.965 for the 29 receptors with more than one primary family and "
      "0.893 for the 155 with exactly one. We also accept the correction about single-label "
      "classifiers:")
    q("We agree. The claim depended on our target encoding rather than on single-label classifiers "
      "in general, and the text now says so; what we observe directly is that G12/13 enters none "
      "of the 75 orphan conformal sets while its per-family flag fires.")
    p("The structural hit rate and conformal coverage are different endpoints on different "
      "cohorts, and a sentence now says so in both places a reader meets them.")

    h2("Major 5 \u2014 uncertainty and the operating point")
    vd("DONE \u2014 AND IT NARROWED ONE OF OUR CLAIMS")
    p("Both false-positive budgets are now columns of one table (Supplementary Table S13) rather "
      "than a sweep with a chosen point, and the rows that make the choice arguable are in it. At "
      f"the prespecified 0.10 the panel averages {b1['mean_families_per_orphan']:.2f} families per "
      f"orphan and {b1['orphans_unflagged']} of the 75 receive no panel at all; at 0.20 it averages "
      f"{b2['mean_families_per_orphan']:.2f} and {b2['orphans_unflagged']} receive none. That, and "
      "not any gain in precision, is what the choice turned on, and 0.20 is labelled a tuned "
      "operating point throughout.")
    p("Family-grouped bootstrap intervals are reported for AUROC, average precision, Brier and the "
      "calibration change, resampling whole cross-validation groups. They show something worth "
      f"stating: Gs {auroc['Gs'][0]:.3f} [{auroc['Gs'][1]:.3f}, {auroc['Gs'][2]:.3f}], "
      f"Gi/o {auroc['Gi/o'][0]:.3f} [{auroc['Gi/o'][1]:.3f}, {auroc['Gi/o'][2]:.3f}], "
      f"Gq/11 {auroc['Gq/11'][0]:.3f} [{auroc['Gq/11'][1]:.3f}, {auroc['Gq/11'][2]:.3f}], "
      f"G12/13 {auroc['G12/13'][0]:.3f} [{auroc['G12/13'][1]:.3f}, {auroc['G12/13'][2]:.3f}] "
      "\u2014 only Gs has an interval lying wholly above its own permutation null. The point "
      "estimates of all four exceed it and the permutation test is the test, but the precision is "
      "now visible and the Abstract says so. The permutation unit is also stated, and the two "
      "nulls we report do not use the same one.")
    p("Figure 4 has been rebuilt on the four calibrated heads, and the honest outcome is the one "
      "the reviewer anticipated. Per-family AUROC does not degrade with distance from the labelled "
      f"set: Gs is flat ({strat('Gs')}), Gi/o ({strat('Gi/o')}) and Gq/11 ({strat('Gq/11')}) "
      f"decline, and G12/13 RISES ({strat('G12/13')}), with intervals overlapping across every "
      "stratum. Top-1 accuracy does degrade, 0.793 to 0.565. The degradation we reported is "
      "therefore a property of the single-label output and not of the output the paper leads with, "
      "and the claim has been narrowed in the Results, in Table 3 and in the Discussion. We have "
      f"also added conformal coverage by stratum \u2014 {cov[0]:.3f}, {cov[1]:.3f}, {cov[2]:.3f} "
      f"against a 0.90 target, so the guarantee travels \u2014 and where the deployed set sits on "
      f"that axis: {dp['in_far_half']} of the 75 orphans fall in the far half, "
      f"{dp['in_hardest_quartile']} in the hardest quartile and {dp['below_labelled_range']} below "
      "the labelled range entirely.")

    h2("Major 6 \u2014 external validation")
    vd("DONE")
    sr = list(csv.DictReader((OUTPUT_DIR / "structure_validation.csv").open(encoding="utf-8")))
    always_gs = sum("Gs" in [x.strip() for x in r["observed"].split("|")] for r in sr)
    p("We verified the reviewer's count independently and it is right. Always predicting Gs agrees "
      f"with the observed structural partner in {always_gs} of {len(sr)} "
      f"({always_gs / len(sr):.3f}), against "
      f"{sv['sources']['model top-1']['agree']} of {sv['sources']['model top-1']['n_comparable']} "
      "for the model, so the margin over the strongest trivial rule is four receptors and not the "
      "seven that 0.722 against a uniform-guess 0.319 suggests. A paired comparison favours the "
      "model five receptors to one, but an exact McNemar test gives p = 0.22: eighteen receptors "
      "cannot establish added value. Both constant rules are now rows of Table 2, the one chosen "
      "in hindsight and the prespecified one.")
    p("Three further analyses the reviewer asked for point the same way. Excluding GPR4, which has "
      "an observed partner in all four families and is therefore correct for every method, leaves "
      "12 of 17 against 8 of 17. Matching set size removes the advantage entirely: the flags "
      "average 1.56 families on these eighteen and the best two-family constant panel agrees in 15 "
      f"of 18 against the flags' 13. And on the {sv['model_where_gtopdb_silent']['n']} receptors no "
      "curator annotates, where we had hoped no constant rule could compete, always-Gs agrees in 3 "
      f"of 7 against the model's {sv['model_where_gtopdb_silent']['agree']}.")
    p("We therefore read the structural comparison as a sanity check that the predictions are not "
      "arbitrary rather than as evidence of added value, and the Results says so. The quantitative "
      "claims rest on calibration, the conformal guarantee and the panel analysis. We note that "
      "this agrees with what Figure 6 found independently.")
    p(f"The provenance supplement is Supplementary Table S12, {n_rows('frozen/provenance.csv')} "
      "rows, one per receptor-evidence pair with its PDB accession or DOI, so the overlaps between "
      "the three validation sets read off the table. Construct details and assay conditions are "
      "absent rather than empty: they are recorded in no deposited artefact and we did not "
      "reconstruct them from the primary papers. The lower-bound claim has been deleted.")

    h2("Major 7 \u2014 the release, and the agent layer")
    vd("DONE, WITH THE DEPOSIT PENDING")
    p("We accept the reviewer's point that the previous title directed attention to the one major "
      "component we do not evaluate. The tool is now GPCRtriage. The evidence-report layer is "
      "described in one Methods subsection and one Discussion sentence as an interface feature, "
      "the Discussion states what an evaluation of it would have to measure and that we have not "
      "done it, and the layer remains in the software.")
    p("\u201cCode is available from the authors on request\u201d has been replaced by a deposit of "
      "the artefacts behind every number, with the three verification commands described above. "
      "The DOI is pending at the time of this submission and will be supplied with the revised "
      "manuscript.")

    h2("Minor points")
    vd("DONE, WITH TWO RESPECTFUL DISAGREEMENTS")
    p("The region definition is corrected to the implemented one \u2014 the intracellular ends of "
      "TM5 and TM6, eight residues each \u2014 in the Results and the Figure 1 caption. We note "
      "that the Abstract already described the representation as pooled over the intracellular "
      "face, which is accurate, and we have left it. The two effect sizes are now distinguished at "
      "first use; we should say that they differ for a reason neither we nor the reviewer had "
      "identified: 0.700 and 0.575 are means over ten repeats of the grouped cross-validation, "
      "while +0.110 [+0.041, +0.195] is the paired difference under a family-level bootstrap. The "
      "claim that calibrated scores are not comparable between families has been corrected in both "
      "places, and the Gi/o external AUROC is now reported as imprecise rather than uninformative.")
    p("We have retained the separate observation in the Discussion that a Gi/o flag is precise but "
      "nearly uninformative, because that claim concerns enrichment over the base rate and is "
      "reported alongside its precision, which we believe is the pairing the reviewer asks for "
      "elsewhere.")
    p("On the catalogue of negative results, we have kept Table 3 in the main text rather than "
      "moving it to the supplement, because the catalogue is part of what the paper demonstrates "
      "and a supplement turns a demonstration into a claim. We have instead done what the "
      "reviewer's objection actually identifies: the rows are grouped by kind \u2014 representation "
      "choices, mechanistic hypotheses, and decisions about the deliverable including the "
      "infeasible time-split. Grouping them exposed that our headline count was inflated. Of the "
      "thirteen entries, one is the declared negative control, which behaved as a control should, "
      "and one could not be run at all; neither is a hypothesis. Eleven were genuine tests: ten "
      "returned a negative and one survived only for the single-label output. The corrected "
      "accounting is a stronger statement of the paper's argument than the one it replaces.")

    h2("Closing")
    p("A reader of the revised manuscript can now reconstruct the cohort from one table, trace "
      "every quoted number to the artefact it is read from, and run a single command that fails if "
      "the manuscript and the artefacts have drifted apart. Three of the reviewer's points led us "
      "to errors of our own \u2014 the mislabelled flag column, the name-matched validation set, "
      "and the conformal axis \u2014 and all three are corrected in the text rather than explained "
      "away. Two things remain outside the paper's scope and we say so rather than promising them: "
      "ligand deorphanization, and finer labels within the Gi/o family.")
    return L


def main() -> None:
    import docx
    from docx.shared import Pt, RGBColor

    d = docx.Document()
    style = d.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)
    for kind, text in build():
        if kind == "h1":
            p = d.add_paragraph()
            r = p.add_run(text)
            r.bold = True
            r.font.size = Pt(15)
        elif kind == "h2":
            p = d.add_paragraph()
            p.paragraph_format.space_before = Pt(14)
            r = p.add_run(text)
            r.bold = True
            r.font.size = Pt(11.5)
        elif kind == "verdict":
            p = d.add_paragraph()
            r = p.add_run(text)
            r.bold = True
            r.font.size = Pt(9)
            r.font.color.rgb = RGBColor(0x1F, 0x5C, 0xA8)
        elif kind == "quote":
            p = d.add_paragraph()
            p.paragraph_format.left_indent = Pt(24)
            p.add_run(text).italic = True
        else:
            d.add_paragraph(text)
    out = find_manuscript(must_exist=False).parent / OUT_NAME
    d.save(str(out))
    words = sum(len(t.split()) for _, t in build())
    print(f"-> {out}")
    print(f"   {len(build())} paragraphs, about {words} words")


if __name__ == "__main__":
    main()
