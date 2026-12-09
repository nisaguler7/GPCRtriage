"""
gpcrtriage.py — the GPCRtriage desktop application.

    python gpcrtriage.py

The window DISPLAYS the artefacts the pipeline writes; it computes nothing of its own, so what is on
screen is exactly what is reported in the manuscript:

    outputs/orphan_predictions.csv / .json   per-receptor prediction, tier, per-family score and rank
    outputs/orphan_family_shortlist.csv      ten highest-ranked orphans per G protein family
    outputs/region_ablation.json             representation comparison
    outputs/nested_selection.json            nested evaluation of the selection rule
    outputs/cv_summary.json                  cross-validated model comparison
    outputs/fusion_weights.json              axis weights
    outputs/tier_calibration.json            out-of-fold calibration of the reported confidence
    outputs/external_validation.json         validation on orphans with experimental coupling

A missing artefact is reported in place with the command that produces it, so the application starts
on a fresh checkout. Nothing here needs a GPU, a model download or an internet connection.

The Report page is the one exception: a language model narrates the evidence already computed, so it
needs GROQ_API_KEY in the environment, the feature store on disk and an internet connection. It is
composed on request and no number anywhere else in the window, or in the manuscript, depends on it.

Layout: a sidebar selects the page (Overview, Receptors, Rankings, Method, Validation, Report, Data);
one receptor is selected for the whole window and the Report and Data pages follow it.

Theme: the window follows the system light/dark setting; AGENTGPCR_THEME=light or dark overrides it,
and the sidebar button switches it for the running session.
"""
import html
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd
from PySide6.QtCore import (QAbstractAnimation, QEasingCurve, QParallelAnimationGroup, QPoint, QPointF,
                            QPropertyAnimation, QRectF, Qt, QThread, QTimer, QVariantAnimation, Signal)
from PySide6.QtGui import (QBrush, QColor, QFont, QFontDatabase, QGuiApplication, QPainter,
                           QPainterPath, QPen, QPolygonF, QTextBlockFormat, QTextCursor)
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QComboBox,
                               QCompleter, QFrame, QGraphicsOpacityEffect, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMainWindow, QProgressBar, QPushButton,
                               QScrollArea,
                               QSizePolicy, QStackedWidget, QStyle, QStyledItemDelegate, QTableWidget,
                               QTableWidgetItem, QTextBrowser, QVBoxLayout, QWidget)

sys.path.insert(0, str(Path(__file__).parent))
from config import (DATA_DIR, OUTPUT_DIR, GPROTEIN_CLASSES, LLM_MODEL, TIER_LABELS,
                    FAMILY_FLAG_MAX_FPR, SELECTED_REPR)

APP_NAME = "GPCRtriage"
STRAPLINE = "Orphan GPCR coupling"

RUN_HINT = {
    "orphan_predictions.csv": "python predict_orphans.py",
    "orphan_predictions.json": "python predict_orphans.py",
    "region_ablation.json": "python -m models.region_ablation",
    "nested_selection.json": "python -m models.nested_selection",
    "cv_summary.json": "python train.py",
    "tier_calibration.json": "python -m models.tier_calibration",
    "external_validation.json": "python evaluate_external.py",
}
TIERS = TIER_LABELS
TIER_SHORT = {1: "strong evidence", 2: "moderate evidence", 3: "weak evidence"}

# The evidence axes, named for a reader who has not seen the code.
AXES = {
    "dl": ("Neural network", "MLP ensemble on ESM-2 embeddings"),
    "lr": ("Logistic regression", "linear model on the same embeddings"),
    "maml": ("Meta-learning", "MAML adapted to the 8 nearest labelled receptors"),
    "ml": ("Gradient boosting", "XGBoost with homology features"),
    "expr": ("Tissue co-expression", "receptors with similar expression profiles"),
}

# Two selected palettes, not one flipped into the other: the dark steps were chosen against the dark
# surface. Changing a value here changes it everywhere in the window. `fam` gives every G protein
# family its own colour; it is always shown next to the family name, never in place of it.
LIGHT = {"paper": "#d8deff", "panel": "#b9c4fa", "row": "#eaedff", "ink": "#101a33",
         "ink2": "#26325c", "dim": "#3b477e", "rule": "#9aa8ee", "trule": "#6376c9",
         "accent": "#7a1540", "soft": "#f0d9e2", "onacc": "#ffffff",
         "ckey": "#7a1540", "cstr": "#1d4f91", "cnum": "#6b3fa0",
         "card": "#eaedff", "row2": "#f7f8ff", "alt": "#eef1ff", "track": "#c3ccf8",
         "onfam": "#ffffff",
         # The schematic's own colours. They do not borrow from the surface palette: the membrane
         # has to read as a membrane against the card, and the receptor has to separate from the
         # membrane, which two near-neighbour blues could not do - in dark mode the band vanished.
         # Gold lipid, red receptor: the textbook pairing, and the warm/cool split survives both
         # themes. None of these ever encodes a G protein family; those keep `fam`.
         "rec": "#7a1540", "recedge": "#4a0c26",
         "mem": "#fcf1d8", "memhead": "#edc86a", "memedge": "#a9801f", "memtail": "#ddc795",
         "fam": {"Gs": "#0e6b62", "Gi/o": "#3240a6", "Gq/11": "#9a4d00", "G12/13": "#8c1d6b"}}
DARK = {"paper": "#323971", "panel": "#272d5e", "row": "#3b4383", "ink": "#f0f3ff",
        "ink2": "#ccd2f2", "dim": "#b3bae0", "rule": "#565e9e", "trule": "#6f78bd",
        "accent": "#ff7da2", "soft": "#4a2742", "onacc": "#2b0c1a",
        "ckey": "#ff9ab7", "cstr": "#9fc3ff", "cnum": "#cdaaff",
        "card": "#3b4383", "row2": "#434c90", "alt": "#3f4789", "track": "#2a3068",
        "onfam": "#1b1f45",
        "rec": "#ff9ab7", "recedge": "#7a1540",
        # The tails are DARKER than the body here, as they are in the light palette. They used to be
        # lighter, which worked only while the body was dark; lifting the body past them erased them.
        "mem": "#9d8c52", "memhead": "#e5c46c", "memedge": "#f7e7b8", "memtail": "#7e6e3e",
        "fam": {"Gs": "#62d6c6", "Gi/o": "#aab6ff", "Gq/11": "#ffc46e", "G12/13": "#f7a6dd"}}


# ── artefacts ─────────────────────────────────────────────────────────────────

def load(name):
    """-> parsed artefact, or None when it has not been produced yet."""
    p = OUTPUT_DIR / name
    if not p.exists():
        return None
    return pd.read_csv(p) if name.endswith(".csv") else json.loads(p.read_text())


def missing(name) -> str:
    return (f"outputs/{name} has not been produced yet. Run `{RUN_HINT.get(name, '')}` and start "
            f"the application again.")


# The feature store serves whichever representation AGENTGPCR_REPR names and falls back to the whole
# sequence when it is unset, which would silently search a different space from the one the predictions
# came from. The trained representation is recorded beside the predictions, so it is restored here.
TRAINED_REPR = None
ESM_NAME = "ESM-2"
_rj = OUTPUT_DIR / "representation.json"
if _rj.exists():
    _r = json.loads(_rj.read_text())
    TRAINED_REPR = _r.get("repr")
    ESM_NAME = {"esm2_t33_650M_UR50D": "ESM-2 (650M)"}.get(_r.get("esm_model"), ESM_NAME)
    if TRAINED_REPR:
        os.environ["AGENTGPCR_REPR"] = os.environ.get("AGENTGPCR_REPR") or TRAINED_REPR

# "ICL2+TM5in+TM6in" is exact and says nothing to a reader who does not already know the scheme.
_REGION_WORDS = {"ICL1": "intracellular loop 1", "ICL2": "intracellular loop 2",
                 "ICL3": "intracellular loop 3", "TM3in": "the intracellular half of TM3",
                 "TM5in": "the intracellular half of TM5", "TM6in": "the intracellular half of TM6",
                 "H8C": "the C-terminal half of helix 8", "IC_union": "the whole intracellular face",
                 "EC_union": "the whole extracellular face",
                 "CONTACT": "the positions that contact the G protein in solved structures",
                 "ACTIVATION_CORE": "the ten activation-core positions", "full": "the whole sequence"}


def _repr_in_words(spec: str) -> str:
    parts = [p for p in str(spec or "").split("+") if p]
    words = [_REGION_WORDS.get(p, p) for p in parts]
    joined = words[0] if len(words) < 2 else ", ".join(words[:-1]) + " and " + words[-1]
    return f"{joined} ({spec})" if parts else "the whole sequence"


REPR_IN_WORDS = _repr_in_words(TRAINED_REPR or SELECTED_REPR)

PRED = load("orphan_predictions.csv")
PRED_JSON = load("orphan_predictions.json")
def _natural(name: str):
    """GPR2 before GPR12 before GPR100: digits sort as numbers, so the list reads the way the
    receptors are named rather than the way a plain alphabetical sort would break them up."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


NAMES = sorted(PRED["entry_name"].tolist(), key=_natural) if PRED is not None else []
BY_NAME = {d["entry_name"]: d for d in (PRED_JSON or [])}
N_PRED = int((PRED.status == "predicted").sum()) if PRED is not None else 0


def row_of(name):
    """-> the receptor's row in orphan_predictions.csv, or None."""
    if PRED is None:
        return None
    r = PRED[PRED.entry_name == name]
    return None if r.empty else r.iloc[0]


EVIDENCE = load("evidence_table.csv")
_FAMCAL = load("family_calibration.json")


def flag_worth(fam: str, threshold: float) -> dict | None:
    """What a flag for this family is worth, from the FPR sweep at the budget actually in use.

    'FLAGGED' reads as a verdict unless the reader is told how often it is right. Gi/o flags are
    precise (0.89) and nearly uninformative (enrichment 1.19, because 74% of receptors couple Gi/o
    anyway); G12/13 flags are the opposite - precision 0.45, so most are wrong, but they more than
    double the base rate. Both facts have to travel with the chip.

    The sweep's threshold is checked against the one the prediction was made with, so a stale
    family_calibration.json is ignored rather than mislabelling a flag.
    """
    sweep = ((_FAMCAL or {}).get("fpr_sweep") or {})
    row = (sweep.get(str(FAMILY_FLAG_MAX_FPR)) or sweep.get(f"{FAMILY_FLAG_MAX_FPR:g}") or {}).get(fam)
    # The threshold travels in the prediction file rounded to 4 decimals, so the comparison is made
    # at that precision; a tighter one silently dropped every family whose threshold is not exact.
    if (not row or threshold is None
            or round(float(row.get("threshold", -9)), 4) != round(float(threshold), 4)):
        return None
    return row


def evidence_of(name):
    """-> the receptor's row in evidence_table.csv, or None. What is already known about it from
    GtoPdb, structures and assays - computed by evidence_table.py, never by this window."""
    if EVIDENCE is None:
        return None
    r = EVIDENCE[EVIDENCE.entry_name == name]
    return None if r.empty else r.iloc[0]


def conformal_members(s) -> list:
    """'{Gi/o, Gq/11}' -> ['Gi/o', 'Gq/11']; the empty set (outside the calibrated domain) -> []."""
    inner = str(s).split("}")[0].lstrip("{")
    return [c.strip() for c in inner.split(",") if c.strip() in GPROTEIN_CLASSES]


# Readable names for the representation candidates (data/regions.py defines them).
REGION_NAMES = {
    "whole": "Whole sequence", "ICL1": "Intracellular loop 1", "ICL2": "Intracellular loop 2",
    "ICL3": "Intracellular loop 3", "TM3in": "TM3 intracellular end", "TM5in": "TM5 intracellular end",
    "TM6in": "TM6 intracellular end", "H8C": "Helix 8 + C-terminus", "IC_union": "All intracellular",
    "CONTACT": "G protein contact residues", "whole+IC_union": "Whole + intracellular",
    "EC_union": "Extracellular (control)", "ICL2+TM5in+TM6in": "ICL2 + TM5 + TM6 ends",
    "ACTIVATION_CORE": "Class A activation core (10 nodes)",
}


def json_html(text: str, pal) -> str:
    """Colour a JSON document with the palette; Qt's rich text has no syntax highlighter of its own."""
    tok = re.compile(r'("(?:\\.|[^"\\])*")(\s*:)?|(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)|\b(true|false|null)\b')

    def sub(m):
        if m.group(1):
            col = pal["ckey"] if m.group(2) else pal["cstr"]
            s = f'<span style="color:{col}">{m.group(1)}</span>'
            return s + (f'<span style="color:{pal["dim"]}">{m.group(2)}</span>' if m.group(2) else "")
        return f'<span style="color:{pal["cnum"]}">{m.group(3) or m.group(4)}</span>'

    body = tok.sub(sub, html.escape(text, quote=False))
    return f'<pre style="color:{pal["ink"]}">{body}</pre>'


# ── the evidence report ───────────────────────────────────────────────────────
# A language model narrates evidence the pipeline has already computed. It writes no number of its
# own: every figure it quotes is read from the prediction record, and every number in the manuscript
# is produced with this layer switched off. The report is composed on request, because it needs the
# provider key in GROQ_API_KEY and an internet connection, neither of which the rest of the window
# requires.

SECTIONS = ("Prediction", "Evidence", "Agreement", "Uncertainty", "Caveats", "Verdict",
            "What would settle it", "Confidence")
_ORCH = None


def tidy(md: str) -> str:
    """Put each bold section heading on its own line. A model often writes them without a blank line
    in between, and markdown then swallows them into the preceding bullet. Also drop emphasis markers
    the renderer cannot pair, which otherwise reach the reader as a literal '**'. Markers and
    whitespace only; no word is added, removed or reordered."""
    # ****Flagged families:** - the parser pairs the inner two and prints the outer two verbatim.
    md = re.sub(r"\*{3,}", "**", md)
    for h in SECTIONS:
        md = re.sub(r"[ \t]*\*\*" + re.escape(h) + r":\*\*", "\n\n**" + h + ":**", md)
    # a line of nothing but markers: what the rule above leaves behind, and what a bare '**' was
    md = re.sub(r"(?m)^[ \t]*\*+[ \t]*$\n?", "", md)
    return re.sub(r"\n{3,}", "\n\n", md).strip()


class ReportError(Exception):
    """Carries a message meant for the window rather than a traceback."""


def compose_report(name: str):
    """-> (markdown, actions). Raises ReportError with something the reader can act on."""
    global _ORCH
    full = BY_NAME.get(name)
    if full is None:
        raise ReportError("This receptor is not in outputs/orphan_predictions.json.")
    if full.get("status") != "predicted":
        raise ReportError(f"{name} is not predictable, so no report is composed.")
    if not os.environ.get("GROQ_API_KEY"):
        raise ReportError(
            "GROQ_API_KEY is not set in this environment, so the report layer cannot reach the "
            "provider.\n\n    PowerShell, this session:   $env:GROQ_API_KEY='<key>'\n"
            "    PowerShell, permanently:    setx GROQ_API_KEY \"<key>\"   (then open a new window)\n\n"
            "Start the application again afterwards. `python -m agents.check_llm` reports what is "
            "wrong. Every number in the other tabs is independent of this layer.")
    if _ORCH is None:
        try:
            from agents.specialist_agents import build_agents
            from agents.orchestrator import OGPCROrchestrator
            from data.report_bundle import load_bundle
            try:
                from data.feature_engineering import load_feature_store
                st = load_feature_store()
            except FileNotFoundError:
                # The full feature store is a development artefact; the distributed application
                # carries only the part the agents read.
                st = load_bundle()
        except FileNotFoundError:
            raise ReportError(
                "Neither the feature store nor outputs/report_bundle.npz is on this machine, so the "
                "homology agent has no representations to search. The bundle is written from the "
                "feature store with\n\n    python -m data.report_bundle\n\nThe predictions, rankings, "
                "method and validation tabs do not need either of them.")
        except Exception as e:
            raise ReportError(f"The evidence-report layer is not available: {e}")
        if TRAINED_REPR and st["repr"] != TRAINED_REPR:
            raise ReportError(
                f"The feature store is serving the '{st['repr']}' representation but the models were "
                f"trained on '{TRAINED_REPR}'. The homology agent would search a different space from "
                f"the one the predictions came from, so no report is composed. Set "
                f"$env:AGENTGPCR_REPR='{TRAINED_REPR}' and start the application again.")
        _ORCH = OGPCROrchestrator(build_agents(st))
        _ORCH._store = st
    # orphan_predictions.json omits the embedding (it is large and not a result); the homology agent
    # needs it, so it is taken from the feature store for this receptor only.
    st = getattr(_ORCH, "_store", None)
    if st is not None and full.get("orphan_embedding") is None:
        i = full.get("orphan_idx")
        if isinstance(i, int) and 0 <= i < len(st["o_embs"]):
            full = {**full, "orphan_embedding": st["o_embs"][i]}
    if full.get("orphan_embedding") is None:
        raise ReportError(
            "The receptor embedding could not be matched to the feature store, so the homology agent "
            "cannot run. Check that the feature store and outputs/orphan_predictions.json come from "
            "the same run.")
    res = _ORCH.run(full)
    calls = res.get("agent_calls", [])
    actions = "\n".join(f"ACTION: {c['tool']}" for c in calls) or "No agent returned an observation."
    src = (f"Composed by {res.get('model', LLM_MODEL)} in {res.get('n_turns', 0)} turns from "
           f"{len(calls)} agent observations" if res.get("written_by_llm")
           else f"{res.get('model', LLM_MODEL)} returned no usable text, so this report was composed "
                f"directly from the {len(calls)} agent observations")
    return f"*{src}. The numbers below are the pipeline's.*\n\n" + tidy(res["report"]), actions


class ReportWorker(QThread):
    """Composition takes seconds and talks to a web service, so it does not run on the UI thread."""
    finished_ok = Signal(str, str)
    failed = Signal(str)

    def __init__(self, name):
        super().__init__()
        self.name = name

    def run(self):
        try:
            md, actions = compose_report(self.name)
        except ReportError as e:
            self.failed.emit(str(e))
        except Exception as e:                                  # provider down, network, bad key
            self.failed.emit(f"The report could not be composed: {e}")
        else:
            self.finished_ok.emit(md, actions)


# ── motion ────────────────────────────────────────────────────────────────────
# Shared timings (ms). Motion decelerates on arrival and never overshoots: this is a data display.
# It is switched off when Windows is set not to show animations, or with AGENTGPCR_REDUCED_MOTION=1;
# every animated element then appears directly in its final state.
MOTION = {"fast": 160, "base": 240, "chart": 520, "count": 650}
_REDUCED = None


def reduced_motion() -> bool:
    global _REDUCED
    if _REDUCED is None:
        _REDUCED = os.environ.get("AGENTGPCR_REDUCED_MOTION") == "1"
        if not _REDUCED and sys.platform == "win32":
            try:
                import ctypes
                on = ctypes.c_int(1)
                ctypes.windll.user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(on), 0)  # client-area animation
                _REDUCED = not on.value
            except Exception:
                pass
    return _REDUCED


def fade_in(w: QWidget, rise=8, ms=None):
    """Bring a widget in: opacity 0 -> 1 and a short rise. The effect is removed afterwards, because an
    opacity effect left in place makes Qt repaint the whole subtree through an off-screen buffer."""
    if reduced_motion() or not w.isVisible():
        return
    eff = QGraphicsOpacityEffect(w)
    eff.setOpacity(0.0)
    w.setGraphicsEffect(eff)
    group = QParallelAnimationGroup(w)
    a = QPropertyAnimation(eff, b"opacity", group)
    a.setDuration(ms or MOTION["base"])
    a.setStartValue(0.0)
    a.setEndValue(1.0)
    a.setEasingCurve(QEasingCurve.OutCubic)
    group.addAnimation(a)
    if rise:
        end = w.pos()
        m = QPropertyAnimation(w, b"pos", group)
        m.setDuration(ms or MOTION["base"])
        m.setStartValue(end + QPoint(0, rise))
        m.setEndValue(end)
        m.setEasingCurve(QEasingCurve.OutCubic)
        group.addAnimation(m)
    group.finished.connect(lambda: w.setGraphicsEffect(None))
    group.start(QAbstractAnimation.DeleteWhenStopped)


class _Grow:
    """Mixin for the painted charts: marks grow from the axis when the chart is shown or refilled."""
    _t = 1.0
    _anim = None

    def _grow(self):
        if self._anim is not None:
            self._anim.stop()
        if reduced_motion() or not self.isVisible():
            self._t = 1.0 if reduced_motion() else 0.0
            self.update()
            return
        a = QVariantAnimation(self)
        a.setStartValue(0.0)
        a.setEndValue(1.0)
        a.setDuration(MOTION["chart"])
        a.setEasingCurve(QEasingCurve.OutCubic)
        a.valueChanged.connect(self._tick)
        self._t = 0.0
        self._anim = a
        a.start()

    def _tick(self, v):
        self._t = float(v)
        self.update()

    def showEvent(self, e):
        super().showEvent(e)
        self._grow()


class CountLabel(QLabel):
    """A figure that counts up to its value when shown; the text it settles on is exactly the given
    text, so the animation never shows a number that is not in the artefacts at rest."""
    NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")

    def __init__(self, text, name):
        super().__init__(text)
        self.setObjectName(name)
        self.final = text
        self._anim = None

    def showEvent(self, e):
        super().showEvent(e)
        m = self.NUM.search(self.final)
        if not m or reduced_motion():
            self.setText(self.final)
            return
        s = m.group()
        dec = len(s.split(".")[1]) if "." in s else 0
        plus = s.startswith("+")
        head, tail = self.final[:m.start()], self.final[m.end():]
        if self._anim is not None:
            self._anim.stop()
        a = QVariantAnimation(self)
        a.setStartValue(0.0)
        a.setEndValue(float(s))
        a.setDuration(MOTION["count"])
        a.setEasingCurve(QEasingCurve.OutCubic)
        a.valueChanged.connect(lambda v: self.setText(
            head + (f"{float(v):+.{dec}f}" if plus else f"{float(v):.{dec}f}") + tail))
        a.finished.connect(lambda: self.setText(self.final))
        self._anim = a
        a.start()


def chevron(color: str) -> str:
    """Path of a small chevron SVG in `color` for the combo boxes (Qt style sheets take images only
    from files). Written once per colour to the temp directory."""
    import tempfile
    d = Path(tempfile.gettempdir()) / "gpcrtriage"
    d.mkdir(exist_ok=True)
    f = d / f"chevron_{color.lstrip('#')}.svg"
    if not f.exists():
        f.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 12 12">'
                     f'<path d="M2.5 4.5 L6 8 L9.5 4.5" fill="none" stroke="{color}" stroke-width="1.8" '
                     'stroke-linecap="round" stroke-linejoin="round"/></svg>')
    return f.as_posix()


# ── building blocks ───────────────────────────────────────────────────────────

def label(text, name=None, wrap=False, tip=None) -> QLabel:
    q = QLabel(text)
    if name:
        q.setObjectName(name)
    q.setWordWrap(wrap)
    if tip:
        q.setToolTip(tip)
    return q


def button(text, name) -> QPushButton:
    """Buttons take focus from the keyboard only, so the focus ring marks keyboard navigation and a
    mouse click does not leave one behind."""
    b = QPushButton(text)
    b.setObjectName(name)
    b.setCursor(Qt.PointingHandCursor)
    b.setFocusPolicy(Qt.TabFocus)
    return b


def chip(text, bg, fg, tip=None) -> QLabel:
    """A small rounded label; colour always comes with words, never instead of them."""
    q = QLabel(text)
    q.setStyleSheet(f"background:{bg}; color:{fg}; border-radius:10px; padding:2px 10px; "
                    f"font-weight:700; font-size:12px;")
    q.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
    if tip:
        q.setToolTip(tip)
    return q


def family_chip(fam, pal, tip=None) -> QLabel:
    return chip(fam, pal["fam"].get(fam, pal["dim"]), pal["onfam"], tip=tip)


def tier_chip(tier, pal) -> QLabel:
    bg, fg = {1: (pal["accent"], pal["onacc"]), 2: (pal["ink2"], pal["paper"]),
              3: (pal["track"], pal["ink"])}[tier]
    return chip(f"Tier {tier} · {TIER_SHORT[tier]}", bg, fg, tip=f"Tier {tier}: {TIERS[tier]}")


def clear(layout):
    while layout.count():
        it = layout.takeAt(0)
        w = it.widget()
        if w is not None:
            w.setParent(None)                    # off screen now, not at the next event-loop turn
            w.deleteLater()
        elif it.layout():
            clear(it.layout())


class Card(QFrame):
    """A rounded surface with an optional title and one-line explanation."""

    def __init__(self, title=None, sub=None, tip=None):
        super().__init__()
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 16, 20, 18)
        lay.setSpacing(10)
        if title:
            lay.addWidget(label(title, "cardtitle", tip=tip))
        if sub:
            lay.addWidget(label(sub, "cardsub", wrap=True))
        self.body = lay


def kpi_card(title, value, sub, tip=None) -> Card:
    c = Card()
    c.body.setSpacing(4)
    c.body.addWidget(label(title, "eyebrow", tip=tip))
    c.body.addWidget(CountLabel(value, "kpi"))
    c.body.addWidget(label(sub, "cardsub", wrap=True))
    c.body.addStretch(1)
    return c


def kpi_row(items) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setSpacing(16)
    for it in items:
        row.addWidget(kpi_card(*it), 1)
    return row


def missing_card(name) -> Card:
    """Empty state for an artefact that has not been produced: says what is missing and how to make it."""
    c = Card("Not produced yet", missing(name))
    c.body.itemAt(1).widget().setTextInteractionFlags(Qt.TextSelectableByMouse)
    return c


def legend(*items) -> QLabel:
    """A one-line key under a chart: the symbols are drawn the same way in the chart itself."""
    return label("     ".join(items), "rowsub", wrap=True)


class CouplingDiagram(QWidget):
    """The receptor in the membrane with its candidate G proteins drawn underneath.

    A schematic, not a structure: nothing here is computed from coordinates, and the seven helices
    are drawn in a fixed arrangement for every receptor. What changes between receptors is the only
    thing that carries information - which G proteins are drawn, and how.

    Why several partners rather than one. The obvious figure attaches a single heterotrimer, and it
    would be the same mistake the rest of this window spends its time undoing: top-1 is one forced
    class, and a receptor can couple to more than one G protein. So every candidate is drawn. A
    family in the CONFORMAL SET is solid - those are the families that cannot be ruled out at 90%.
    A family that only cleared its own flag threshold is drawn in outline, because that is a
    per-family decision at a stated false-positive rate and some of those flags are wrong more often
    than they are right. GPR52 comes out looking like the textbook picture (Gs solid). GPR17 comes
    out showing the disagreement, which is the honest result for GPR17.
    """
    MIN_H = 320

    def __init__(self, pal):
        super().__init__()
        self.pal, self.gene, self.cands, self.note = pal, "", [], ""
        self.setMinimumHeight(self.MIN_H)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(self.MIN_H)

    def set_receptor(self, gene: str, candidates: list, note: str = ""):
        """candidates: [(family, in_conformal_set, flagged)] in the order they should be drawn."""
        self.gene, self.cands, self.note = gene, list(candidates), note
        self.update()

    # Geometry, in one place so the three parts stay locked to each other.
    MEM_TOP, MEM_H = 66.0, 92.0
    HEAD_R, HW, GAP = 6.0, 16.0, 17.0        # bilayer head radius; helix width and spacing
    AW, AH, BW, OVER = 72.0, 40.0, 46.0, 13.0  # alpha and beta-gamma, two lobes, slightly overlapped

    # ── drawing helpers ──────────────────────────────────────────────────────
    def _bilayer(self, p, w, y0, y1, pal):
        """Two rows of head groups with their tails between them. A plain band read as a box; this
        is what makes the picture a membrane at a glance."""
        r, mid = self.HEAD_R, (y0 + y1) / 2
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(QColor(pal["mem"])))
        p.drawRect(QRectF(0, y0, w, y1 - y0))
        p.setPen(QPen(QColor(pal["memtail"]), 1.0))
        x = r
        while x < w + r:
            p.drawLine(QPointF(x, y0 + r), QPointF(x, mid - 2))
            p.drawLine(QPointF(x, y1 - r), QPointF(x, mid + 2))
            x += r * 2
        p.setPen(QPen(QColor(pal["memedge"]), 1.0))
        p.setBrush(QBrush(QColor(pal["memhead"])))
        x = r
        while x < w + r:
            p.drawEllipse(QPointF(x, y0), r, r)
            p.drawEllipse(QPointF(x, y1), r, r)
            x += r * 2

    def _receptor(self, p, cx, pal):
        """Seven helices connected by their loops, drawn as one bundle.

        The loops are what make this read as a GPCR rather than a row of tubes, and they alternate
        the way the protein does: TM1-TM2 inside, TM2-TM3 outside, and so on."""
        fill, edge = QColor(pal["rec"]), QColor(pal["recedge"])
        top, bot = self.MEM_TOP - 12, self.MEM_TOP + self.MEM_H + 12
        jit = (3, -3, 2, -2, 1, -4, 3)                  # slight stagger, so it reads as a bundle
        xs = [cx + (i - 3) * self.GAP for i in range(7)]
        ys = [(top + j, bot + j * 0.3) for j in jit]

        p.setPen(QPen(edge, 1.5))
        p.setBrush(Qt.NoBrush)
        for i in range(6):                              # loops first, so the helices cover their ends
            outside = i % 2 == 1                        # ICL1, ECL1, ICL2, ECL2, ICL3, ECL3
            y_a = ys[i][0] if outside else ys[i][1]
            y_b = ys[i + 1][0] if outside else ys[i + 1][1]
            reach = -16 if outside else 16
            path = QPainterPath(QPointF(xs[i], y_a))
            path.cubicTo(QPointF(xs[i], y_a + reach), QPointF(xs[i + 1], y_b + reach),
                         QPointF(xs[i + 1], y_b))
            p.drawPath(path)
        for i, x in enumerate(xs):
            y0, y1 = ys[i]
            p.setBrush(QBrush(fill))
            p.setPen(QPen(edge, 1.5))
            path = QPainterPath()
            path.addRoundedRect(QRectF(x - self.HW / 2, y0, self.HW, y1 - y0),
                                self.HW / 2, self.HW / 2)
            p.drawPath(path)
            p.drawEllipse(QRectF(x - self.HW / 2, y0, self.HW, self.HW * 0.5))
        h8 = QRectF(xs[-1] + 4, ys[-1][1] - 14, 46, 12)  # helix 8, lying along the membrane
        p.setBrush(QBrush(fill))
        p.setPen(QPen(edge, 1.5))
        p.drawRoundedRect(h8, 6, 6)

    def _gprotein(self, p, x, y, fam, solid, pal):
        """Two lobes, slightly overlapped: alpha named for the family, and beta-gamma beside it.

        Beta and gamma travel as one obligate dimer, so they are one shape, not two. Alpha is drawn
        last and therefore in front, because it is the only subunit this pipeline predicts; it
        carries the family colour and the name, and beta-gamma stays neutral."""
        col = QColor(pal["fam"].get(fam, pal["dim"]))
        aw, ah, bw = self.AW, self.AH, self.BW
        line = Qt.SolidLine if solid else Qt.DashLine
        small = QFont(self.font())
        small.setPointSizeF(max(8.0, small.pointSizeF() - 1))

        bg = QRectF(x + aw - self.OVER, y + 2, bw, ah - 4)
        p.setBrush(QBrush(QColor(pal["track"])) if solid else QBrush(QColor(pal["card"])))
        p.setPen(QPen(QColor(pal["trule"]), 1.5, line))
        p.drawRoundedRect(bg, (ah - 4) / 2, (ah - 4) / 2)
        p.setFont(small)
        p.setPen(QColor(pal["ink2"] if solid else pal["dim"]))
        p.drawText(QRectF(x + aw - self.OVER + 10, y + 2, bw - 10, ah - 4), Qt.AlignCenter, "βγ")

        p.setBrush(QBrush(col) if solid else QBrush(QColor(pal["card"])))
        p.setPen(QPen(col.darker(140) if solid else col, 1.7, line))
        p.drawRoundedRect(QRectF(x, y, aw, ah), ah / 2, ah / 2)
        f = QFont(self.font())
        f.setBold(True)
        f.setPointSizeF(max(9.5, f.pointSizeF()))
        p.setFont(f)
        p.setPen(QColor(pal["onfam"]) if solid else col)
        p.drawText(QRectF(x, y, aw, ah), Qt.AlignCenter, fam)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        pal, w = self.pal, self.width()
        mem_top, mem_bot = self.MEM_TOP, self.MEM_TOP + self.MEM_H
        cx = w / 2
        small = QFont(self.font())
        small.setPointSizeF(max(7.5, small.pointSizeF() - 2))

        self._bilayer(p, w, mem_top, mem_bot, pal)
        p.setFont(small)
        p.setPen(QColor(pal["dim"]))
        p.drawText(QRectF(10, mem_top - 24, 240, 16), Qt.AlignLeft, "extracellular")
        p.drawText(QRectF(10, mem_bot + 10, 240, 16), Qt.AlignLeft, "intracellular")

        # The G proteins are seated against the membrane and the receptor is drawn over them, so the
        # picture shows a complex rather than partners hanging from the receptor on wires.
        uw = self.AW + self.BW - self.OVER
        y = mem_bot + 16
        if self.cands:
            span = len(self.cands) * uw + 16 * (len(self.cands) - 1)
            x = cx - span / 2
            for fam, in_set, flagged in self.cands:
                self._gprotein(p, x, y, fam, in_set, pal)
                p.setFont(small)
                p.setPen(QColor(pal["dim"]))
                # In words, under the shape: solid-versus-outline alone cannot say that a family is
                # both in the conformal set AND flagged, which is the strongest thing the model says.
                p.drawText(QRectF(x - 12, y + self.AH + 6, uw + 24, 30),
                           Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap,
                           "cannot be ruled out\nalso flagged" if in_set and flagged else
                           "cannot be ruled out" if in_set else "flagged only")
                x += uw + 16

        self._receptor(p, cx, pal)
        f = QFont(self.font())
        f.setBold(True)
        f.setPointSizeF(max(11.0, f.pointSizeF() + 1))
        p.setFont(f)
        p.setPen(QColor(pal["ink"]))
        p.drawText(QRectF(cx - 150, mem_top - 46, 300, 22), Qt.AlignHCenter, self.gene)

        p.setFont(small)
        p.setPen(QColor(pal["dim"]))
        p.drawText(QRectF(0, y + self.AH + 44, w, 34), Qt.AlignHCenter | Qt.AlignTop,
                   self.note if self.cands else
                   "No family could be named for this receptor.")


class IntervalChart(_Grow, QWidget):
    """Dot (or bar) per row on a shared 0..1 axis, with an optional 95 % interval, an optional second
    marker (hollow diamond), an optional reference tick, labelled reference lines and the value written
    at the right. Every row is labelled in words, so colour is never the only key."""
    ROW = 32

    def __init__(self, pal, lo=0.0, hi=1.0, ticks=(0.0, 0.25, 0.5, 0.75, 1.0), label_w=200,
                 text_w=170, pct=False):
        super().__init__()
        self.pal, self.lo, self.hi, self.ticks = pal, lo, hi, ticks
        self.label_w, self.text_w, self.pct = label_w, text_w, pct
        self.rows, self.refs = [], []
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_data(self, rows, refs=()):
        """rows: dicts with label, value, colour and optionally ci=(lo, hi), kind='dot'|'bar', marker,
        tick, text, bold, muted. refs: (value, caption) drawn as dashed vertical lines."""
        self.rows, self.refs = rows, list(refs)
        self.setFixedHeight(self._top() + len(rows) * self.ROW + 26)
        self._grow()

    def _top(self):
        return 22 if self.refs else 6

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        pal, f = self.pal, QFont(self.font())
        w, top = self.width(), self._top()
        x0, x1 = self.label_w, w - self.text_w - 14
        bottom = top + len(self.rows) * self.ROW

        def X(v):
            return x0 + (min(max(v, self.lo), self.hi) - self.lo) / (self.hi - self.lo) * (x1 - x0)

        small = QFont(f)
        small.setPointSizeF(max(8.0, f.pointSizeF() - 1))
        # grid and axis
        p.setFont(small)
        for t in self.ticks:
            p.setPen(QPen(QColor(pal["track"]), 1))
            p.drawLine(QPointF(X(t), top), QPointF(X(t), bottom))
            p.setPen(QColor(pal["dim"]))
            txt = f"{t:.0%}" if self.pct else f"{t:g}"
            p.drawText(QRectF(X(t) - 30, bottom + 4, 60, 18), Qt.AlignHCenter | Qt.AlignTop, txt)
        for v, cap in self.refs:
            pen = QPen(QColor(pal["ink2"]), 1.2, Qt.DashLine)
            p.setPen(pen)
            p.drawLine(QPointF(X(v), top - 4), QPointF(X(v), bottom))
            p.setPen(QColor(pal["ink2"]))
            p.drawText(QRectF(X(v) - 90, 0, 180, 18), Qt.AlignHCenter | Qt.AlignVCenter, cap)
        for i, r in enumerate(self.rows):
            y = top + i * self.ROW
            cy = y + self.ROW / 2
            col = QColor(r.get("color", pal["accent"]))
            muted = r.get("muted", False)
            # label
            f.setBold(bool(r.get("bold")))
            p.setFont(f)
            p.setPen(QColor(pal["dim"] if muted else pal["ink"]))
            lab = p.fontMetrics().elidedText(r["label"], Qt.ElideRight, self.label_w - 12)
            p.drawText(QRectF(0, y, self.label_w - 12, self.ROW), Qt.AlignVCenter | Qt.AlignLeft, lab)
            # marks: bars grow from the axis, intervals open out from the estimate, points fade in
            t = self._t
            v = r.get("value")
            p.setOpacity(1.0)
            if v is not None and r.get("kind") == "bar":
                p.setPen(Qt.NoPen)
                p.setBrush(col)
                p.drawRoundedRect(QRectF(X(self.lo), cy - 6, max(6.0, (X(v) - X(self.lo)) * t), 12), 6, 6)
            p.setOpacity(min(1.0, t * 1.6))
            ci = r.get("ci")
            if ci:
                c0 = v - (v - ci[0]) * t if v is not None else ci[0]
                c1 = v + (ci[1] - v) * t if v is not None else ci[1]
                p.setPen(QPen(col, 2.2))
                p.drawLine(QPointF(X(c0), cy), QPointF(X(c1), cy))
                p.drawLine(QPointF(X(c0), cy - 5), QPointF(X(c0), cy + 5))
                p.drawLine(QPointF(X(c1), cy - 5), QPointF(X(c1), cy + 5))
            if r.get("tick") is not None:
                p.setPen(QPen(QColor(pal["ink"]), 2))
                p.drawLine(QPointF(X(r["tick"]), cy - 9), QPointF(X(r["tick"]), cy + 9))
            if v is not None and r.get("kind", "dot") == "dot":
                p.setPen(QPen(QColor(pal["card"]), 2))
                p.setBrush(col)
                p.drawEllipse(QPointF(X(v), cy), 6.5, 6.5)
            if r.get("marker") is not None:
                m = X(r["marker"])
                p.setPen(QPen(QColor(pal["ink"]), 1.8))
                p.setBrush(Qt.NoBrush)
                p.drawPolygon(QPolygonF([QPointF(m, cy - 6), QPointF(m + 6, cy), QPointF(m, cy + 6),
                                         QPointF(m - 6, cy)]))
            p.setOpacity(1.0)
            # value text
            f.setBold(bool(r.get("bold")))
            p.setFont(f)
            p.setPen(QColor(pal["dim"] if muted else pal["ink2"]))
            p.drawText(QRectF(w - self.text_w, y, self.text_w, self.ROW),
                       Qt.AlignVCenter | Qt.AlignRight, r.get("text", ""))


class Bars(_Grow, QWidget):
    """Horizontal bars with the label and the value written beside each bar (sorted by the caller)."""
    ROW = 30

    def __init__(self, pal, label_w=70, value_w=60):
        super().__init__()
        self.pal, self.label_w, self.value_w, self.rows = pal, label_w, value_w, []
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_rows(self, rows):
        """rows: (label, fraction 0..1, colour, value text)."""
        self.rows = rows
        self.setFixedHeight(max(1, len(rows)) * self.ROW)
        self._grow()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        f = QFont(self.font())
        w = self.width()
        for i, (lab, frac, col, txt) in enumerate(self.rows):
            y = i * self.ROW
            cy = y + self.ROW / 2
            if self.label_w:
                f.setBold(True)
                p.setFont(f)
                p.setPen(QColor(self.pal["ink"]))
                p.drawText(QRectF(0, y, self.label_w, self.ROW), Qt.AlignVCenter | Qt.AlignLeft, lab)
            x0 = self.label_w + (10 if self.label_w else 0)
            bw = max(0.0, w - self.value_w - 10 - x0)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(self.pal["track"]))
            p.drawRoundedRect(QRectF(x0, cy - 6, bw, 12), 6, 6)
            if frac > 0:
                p.setBrush(QColor(col))
                w_bar = max(12.0 * min(1.0, self._t * 3), bw * min(frac, 1.0) * self._t)
                p.drawRoundedRect(QRectF(x0, cy - 6, w_bar, 12), 6, 6)
            f.setBold(False)
            p.setFont(f)
            p.setPen(QColor(self.pal["ink2"]))
            p.drawText(QRectF(w - self.value_w, y, self.value_w, self.ROW),
                       Qt.AlignVCenter | Qt.AlignRight, txt)


class ScoreDelegate(QStyledItemDelegate):
    """Draws a score cell as a bar with its value, so a ranking can be read at a glance."""

    def __init__(self, pal, parent=None):
        super().__init__(parent)
        self.pal, self.color = pal, pal["accent"]

    def paint(self, painter, option, index):
        v = index.data(Qt.UserRole)
        if v is None:
            return super().paint(painter, option, index)
        painter.save()
        if option.state & QStyle.State_Selected:
            painter.fillRect(option.rect, QColor(self.pal["panel"]))
        r = option.rect.adjusted(10, 0, -10, 0)
        tw = 50
        bar = QRectF(r.left(), r.center().y() - 4, max(0, r.width() - tw - 10), 8)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(self.pal["track"]))
        painter.drawRoundedRect(bar, 4, 4)
        painter.setBrush(QColor(self.color))
        painter.drawRoundedRect(QRectF(bar.left(), bar.top(), max(8.0, bar.width() * float(v)), 8), 4, 4)
        painter.setPen(QColor(self.pal["ink"]))
        painter.drawText(QRectF(r.right() - tw, r.top(), tw, r.height()),
                         Qt.AlignVCenter | Qt.AlignRight, f"{float(v):.3f}")
        painter.restore()


class Table(QTableWidget):
    """A read-only grid. `fit` sizes it to its rows (inside a scrolling page); otherwise it fills the
    space it is given and scrolls inside itself."""

    def __init__(self, pal, fit=True):
        super().__init__(0, 0)
        self.pal, self.fit = pal, fit
        self.stretch = None                   # column that takes the spare width (others fit content)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setAlternatingRowColors(True)
        self.verticalHeader().setVisible(False)
        self.setShowGrid(False)
        self.setWordWrap(False)
        self.setFocusPolicy(Qt.NoFocus)
        self.horizontalHeader().setHighlightSections(False)
        self.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed if fit else QSizePolicy.Expanding)

    def fill(self, d: pd.DataFrame, highlight=None, bar_col=None, colors=None):
        """colors: {column: {value: colour}} writes those cells bold in their colour (e.g. a family)."""
        colors = colors or {}
        self.clear()
        if d is None or len(d) == 0:
            self.setRowCount(0)
            self.setColumnCount(0)
            return
        self.setColumnCount(len(d.columns))
        self.setRowCount(len(d))
        self.setHorizontalHeaderLabels([str(c) for c in d.columns])
        bg, fg = QColor(self.pal["soft"]), QColor(self.pal["accent"])
        bold = QFont(self.font())
        bold.setBold(True)
        for i, (_, r) in enumerate(d.iterrows()):
            hi = bool(highlight(r)) if highlight else False
            for j, (col, v) in enumerate(r.items()):
                it = QTableWidgetItem(self._cell(v))
                it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                if col == bar_col and not pd.isna(v):
                    it.setData(Qt.UserRole, float(v))
                if col in colors and str(v) in colors[col]:
                    it.setForeground(QColor(colors[col][str(v)]))
                    it.setFont(bold)
                if hi:                       # the row the prediction is about, kept legible
                    it.setBackground(bg)
                    it.setForeground(fg)
                    it.setFont(bold)
                self.setItem(i, j, it)
        for i in range(self.rowCount()):
            self.setRowHeight(i, 34)
        self._fit()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()

    def _fit(self):
        if self.columnCount() == 0:
            return
        hdr = self.horizontalHeader()
        content = sum(self.sizeHintForColumn(j) for j in range(self.columnCount()))
        mode = QHeaderView.Stretch if content < self.viewport().width() else QHeaderView.ResizeToContents
        for j in range(self.columnCount()):
            if self.stretch is not None:
                hdr.setSectionResizeMode(j, QHeaderView.Stretch if j == self.stretch
                                         else QHeaderView.ResizeToContents)
            else:
                hdr.setSectionResizeMode(j, mode)
        if self.fit:
            h = hdr.height() + sum(self.rowHeight(i) for i in range(self.rowCount())) + 2 * self.frameWidth()
            if self.height() != h:
                self.setFixedHeight(h)

    @staticmethod
    def _cell(v) -> str:
        if pd.isna(v):
            return ""
        if isinstance(v, float) and float(v).is_integer():
            return str(int(v))          # a rank or a tier is a count, not a measurement
        return str(v)


def scroll_page(inner: QWidget) -> QScrollArea:
    sa = QScrollArea()
    sa.setWidgetResizable(True)
    sa.setFrameShape(QFrame.NoFrame)
    sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    inner.setObjectName("page")
    sa.setWidget(inner)
    sa.viewport().setObjectName("page")
    return sa


# ── Overview ──────────────────────────────────────────────────────────────────

class OverviewPage(QWidget):
    browse = Signal()

    def __init__(self, pal):
        super().__init__()
        self.pal = pal
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 0, 12, 12)
        lay.setSpacing(16)
        outer.addWidget(scroll_page(inner))

        lay.addLayout(kpi_row(self._kpis()))

        row = QHBoxLayout()
        row.setSpacing(16)
        if PRED is not None:
            ok = PRED[PRED.status == "predicted"]
            # Families FLAGGED, not the top-1 class. The top-1 chart read "G12/13: 0", which looks
            # like "no orphan couples to G12/13" when it actually means a single-class output can
            # never emit G12/13 - no receptor has it as its only primary coupling. The flags are the
            # pipeline's primary output and can name several families for one receptor.
            flag_col = ok.get("family_candidates")
            flags = {c: int(flag_col.fillna("").str.contains(c, regex=False).sum())
                     for c in GPROTEIN_CLASSES} if flag_col is not None else {}
            cls = ok["predicted_class"].value_counts()
            mx = max(max(flags.values()) if flags else 0, 1)
            c1 = Card("Families flagged", f"The primary output. Each of the {len(ok)} orphan receptors "
                      f"can be flagged for several families, which is what the biology does.")
            b = Bars(pal)
            b.set_rows([(k, n / mx, pal["fam"].get(k, pal["dim"]), f"{n}")
                        for k, n in sorted(flags.items(), key=lambda t: -t[1])])
            c1.body.addWidget(b)
            c1.body.addWidget(label(
                "Top-1, for comparison: "
                + ", ".join(f"{c} {int(cls.get(c, 0))}" for c in GPROTEIN_CLASSES)
                + ". G12/13 is 0 there because no receptor has it as its ONLY primary coupling, so a "
                  "single-class output can never emit it - not because no orphan couples to it.",
                "cardsub", wrap=True))
            c1.body.addStretch(1)
            tiers = ok["tier"].astype(int).value_counts()
            tm = max(tiers.max(), 1)
            c2 = Card("Strength of evidence", "Tier 1 is the strongest. Hover a tier on the Receptors "
                      "page for its exact definition.")
            b2 = Bars(pal, label_w=60)
            b2.set_rows([(f"Tier {t}", int(tiers.get(t, 0)) / tm,
                          {1: pal["accent"], 2: pal["ink2"], 3: pal["dim"]}[t],
                          f"{int(tiers.get(t, 0))}") for t in (1, 2, 3)])
            c2.body.addWidget(b2)
            c2.body.addStretch(1)
            row.addWidget(c1, 1)
            row.addWidget(c2, 1)
            lay.addLayout(row)

        how = Card("How to read a prediction")
        steps = [("1", "Flagged families — the result",
                  "One independent head per G protein family, so a receptor can be flagged for "
                  "several, which is what the biology does. It is also the only output in which "
                  "G12/13 appears at all. A family is flagged when its calibrated score clears a "
                  "threshold whose cross-validated false-positive rate is controlled."),
                 ("2", "Conformal set — the calibrated statement",
                  "The families that cannot be ruled out at 90 % confidence. This is the only output "
                  "carrying a guarantee, and it is per receptor: the set contains a true coupling "
                  "about 90 % of the time."),
                 ("3", "Top-1 family and tier — a convenience",
                  "The single highest-probability family once the axes are combined, and how much "
                  "the axes agreed. Useful for scanning, but it forces one class on a receptor that "
                  "may couple to several and can never emit G12/13. Do not read it alone.")]
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(12)
        for i, (n, t, d) in enumerate(steps):
            num = label(n, "stepnum")
            num.setAlignment(Qt.AlignCenter)
            num.setFixedSize(28, 28)
            grid.addWidget(num, i, 0, Qt.AlignTop)
            box = QVBoxLayout()
            box.setSpacing(2)
            box.addWidget(label(t, "steptitle"))
            box.addWidget(label(d, "cardsub", wrap=True))
            grid.addLayout(box, i, 1)
        grid.setColumnStretch(1, 1)
        how.body.addLayout(grid)
        foot = QHBoxLayout()
        foot.addWidget(label("These are computational hypotheses; experimental validation is required.",
                             "note", wrap=True), 1)
        go = button("Browse receptors", "primary")
        go.clicked.connect(self.browse.emit)
        foot.addWidget(go)
        how.body.addSpacing(4)
        how.body.addLayout(foot)
        lay.addWidget(how)
        lay.addStretch(1)

    @staticmethod
    def _kpis():
        out = []
        if PRED is not None:
            n_np = int((PRED.status != "predicted").sum())
            # Pseudogenes are excluded from the feature store now rather than carried as
            # "not predictable" rows, so this count is normally 0 and the list is 75, not the 76 of
            # the IUPHAR list - data/raw/excluded_pseudogenes.tsv says who and why.
            out.append(("ORPHAN RECEPTORS", f"{N_PRED}",
                        f"with a prediction · {n_np} not predictable · 1 excluded as a pseudogene"))
        else:
            out.append(("ORPHAN RECEPTORS", "—", "run python predict_orphans.py"))
        # The four cards follow the reporting hierarchy: per-family first, then the strongest
        # validation set, then the primary output's own calibration. Top-1 numbers live beside the
        # chart below, labelled as the convenience they are.
        cv = load("cv_summary.json")
        fam = (cv or {}).get("multilabel", {}).get("families") or {}
        if fam:
            au = {k: v["auroc"] for k, v in fam.items()}
            above = sum(v["auroc"] > v["auroc_null95"] for v in fam.values())
            out.append(("PER-FAMILY AUROC", f"{min(au.values()):.2f}–{max(au.values()):.2f}",
                        f"the primary output · {above} of {len(fam)} families above their own "
                        f"permutation null · G12/13 exists only here"))
        else:
            out.append(("PER-FAMILY AUROC", "—", "run python train.py"))
        sv = load("structure_validation.json")
        if sv and sv.get("sources", {}).get("model top-1"):
            s = sv["sources"]["model top-1"]
            add = sv.get("model_where_gtopdb_silent") or {}
            extra = (f" · {add['agree']}/{add['n']} where GtoPdb is silent" if add else "")
            out.append(("STRUCTURE VALIDATION", f"{s['agree']}/{s['n_comparable']}",
                        f"G protein OBSERVED in a complex, held out from training{extra}"))
        elif (ev := load("external_validation.json")) and "strict_hit" in ev.get("overall", {}):
            o = ev["overall"]
            out.append(("ASSAY VALIDATION", f"{o['strict_hit']:.0%}",
                        f"on {o['n']} orphans with experiments (always-Gi/o: "
                        f"{o['always_Gi/o_strict']:.0%}) · run evaluate_structures.py for the "
                        "stronger set"))
        else:
            out.append(("STRUCTURE VALIDATION", "—", "run python evaluate_structures.py"))
        fc = load("family_calibration.json")
        nest = (fc or {}).get("nested", {}).get("families") or {}
        if nest:
            cal = [v["calibrated"]["ece"] for v in nest.values()]
            raw = [v["raw"]["ece"] for v in nest.values()]
            better = sum(v["ece_improved"] for v in nest.values())
            out.append(("CALIBRATION ERROR", f"{min(cal):.3f}–{max(cal):.3f}",
                        f"per-family ECE, nested · was {min(raw):.2f}–{max(raw):.2f} before "
                        f"calibration · improved in {better} of {len(nest)}"))
        else:
            out.append(("CALIBRATION ERROR", "—",
                        "run python -m models.family_calibration --nested"))
        return out


# ── Receptors ─────────────────────────────────────────────────────────────────

class ReceptorRow(QWidget):
    def __init__(self, r, pal):
        super().__init__()
        h = QHBoxLayout(self)
        h.setContentsMargins(12, 7, 12, 7)
        h.setSpacing(8)
        v = QVBoxLayout()
        v.setSpacing(0)
        v.addWidget(label(str(r["gene"]), "rowgene"))
        v.addWidget(label(str(r["entry_name"]), "rowsub"))
        h.addLayout(v, 1)
        if r["status"] == "predicted":
            h.addWidget(label(f"T{int(r['tier'])}", "rowsub", tip=f"Tier {int(r['tier'])}: "
                              f"{TIER_SHORT[int(r['tier'])]}"))
            # The conformal set leads: it is the only output with a guarantee, and it is a set, so
            # it cannot imply a single coupling. The flags follow it, dimmed, and only where they
            # add a family the set does not already name - a flag is a per-family decision at a
            # stated false-positive rate, and some are worth much less than others.
            #
            # Both are shown because neither covers the other. The conformal set is built from the
            # four-way fused probabilities and so inherits their blind spot: G12/13 appears in 0 of
            # the 75 sets while 19 receptors are flagged for it. Showing the set alone would have
            # put the G12/13 button back to returning nothing.
            cset = conformal_members(r["conformal_set"])
            flags = [c for c in GPROTEIN_CLASSES if c in str(r.get("family_candidates") or "")]
            extra = [c for c in flags if c not in cset]
            shown, budget = [], 3
            for c in cset[:budget]:
                shown.append(c)
                h.addWidget(family_chip(c, pal, tip=f"{c} cannot be ruled out at 90% confidence"))
            for c in extra[:budget - len(shown)]:
                shown.append(c)
                h.addWidget(chip(c, pal["track"], pal["ink"],
                                 tip=f"flagged for {c}, which the conformal set does not contain"))
            rest = [c for c in cset + extra if c not in shown]
            if rest:
                h.addWidget(chip(f"+{len(rest)}", pal["track"], pal["dim"],
                                 tip="also: " + ", ".join(rest)))
            if not shown:
                h.addWidget(chip("none", pal["track"], pal["dim"],
                                 tip="the conformal set is empty and no family passed its flag "
                                     "threshold; this receptor lies outside the calibrated domain"))
            self.setToolTip(
                f"Conformal set (90%): {', '.join(cset) or 'empty'}\n"
                f"Flagged families: {', '.join(flags) or 'none'}\n"
                f"Top-1 (a convenience): {r['predicted_class']}")
        else:
            h.addWidget(chip("n/a", pal["track"], pal["ink"], tip="not predictable"))


class ReceptorList(QFrame):
    selected = Signal(str)

    def __init__(self, pal):
        super().__init__()
        self.pal = pal
        self.setObjectName("card")
        self.setFixedWidth(310)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 14, 14, 10)
        lay.setSpacing(10)

        self.search = QLineEdit()
        self.search.setPlaceholderText("Search gene or entry name…")
        self.search.setClearButtonEnabled(True)
        lay.addWidget(self.search)

        segs = QHBoxLayout()
        segs.setSpacing(4)
        self.fam = QButtonGroup(self)
        for i, t in enumerate(["All"] + GPROTEIN_CLASSES):
            b = button(t, "seg")
            b.setCheckable(True)
            b.setChecked(i == 0)
            self.fam.addButton(b, i)
            segs.addWidget(b)
        segs.addStretch(1)
        lay.addLayout(segs)

        row = QHBoxLayout()
        self.tier = QComboBox()
        self.tier.addItems(["All tiers", "Tier 1", "Tier 2", "Tier 3"])
        self.tier.setCursor(Qt.PointingHandCursor)
        row.addWidget(self.tier)
        row.addStretch(1)
        self.count = label("", "rowsub")
        row.addWidget(self.count)
        lay.addLayout(row)
        lay.addWidget(label(
            "Coloured chips are the conformal set — the families that cannot be ruled out. A grey "
            "chip is a family flagged by its own threshold that the set does not contain. The "
            "buttons above filter on the flags.", "rowsub", wrap=True))

        self.list = QListWidget()
        self.list.setObjectName("rlist")
        self.list.setCursor(Qt.PointingHandCursor)
        self.list.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        lay.addWidget(self.list, 1)
        self.empty = label("No orphan receptor matches these filters. The family buttons filter on "
                           "the flagged families, so a family with no match here simply has no "
                           "receptor above its flag threshold; the Rankings page still ranks every "
                           "receptor by that family's score.", "cardsub", wrap=True)
        self.empty.setAlignment(Qt.AlignTop)
        lay.addWidget(self.empty, 1)
        self.items = {}
        for name in NAMES:
            r = row_of(name)
            it = QListWidgetItem()
            it.setData(Qt.UserRole, name)
            w = ReceptorRow(r, pal)
            it.setSizeHint(w.sizeHint())
            self.list.addItem(it)
            self.list.setItemWidget(it, w)
            self.items[name] = (it, r)

        self.search.textChanged.connect(self.apply)
        self.fam.idClicked.connect(lambda *_: self.apply())
        self.tier.currentIndexChanged.connect(lambda *_: self.apply())
        self.list.currentItemChanged.connect(
            lambda cur, _: cur is not None and self.selected.emit(cur.data(Qt.UserRole)))
        self.apply()

    def apply(self):
        q = self.search.text().strip().lower()
        fam = None if self.fam.checkedId() <= 0 else GPROTEIN_CLASSES[self.fam.checkedId() - 1]
        tier = self.tier.currentIndex() or None
        shown = 0
        for name, (it, r) in self.items.items():
            ok = (not q or q in name.lower() or q in str(r["gene"]).lower())
            if fam:
                # Filter on the FLAGGED families, falling back to top-1 only where the flag column
                # is absent. Filtering on top-1 made the G12/13 button return an empty list, which
                # read as "nothing couples to G12/13" when 19 receptors are flagged for it.
                cand = str(r.get("family_candidates") or "")
                ok = ok and r["status"] == "predicted" and (
                    fam in cand if cand else r["predicted_class"] == fam)
            if tier:
                ok = ok and r["status"] == "predicted" and int(r["tier"]) == tier
            it.setHidden(not ok)
            shown += ok
        self.count.setText(f"{shown} of {len(self.items)}")
        self.list.setVisible(shown > 0)
        self.empty.setVisible(shown == 0)

    def select(self, name):
        if name in self.items:
            it = self.items[name][0]
            if it.isHidden():
                self.search.clear()
                self.fam.button(0).setChecked(True)
                self.tier.setCurrentIndex(0)
                self.apply()
            self.list.setCurrentItem(it)
            self.list.scrollToItem(it)


class ReceptorDetail(QWidget):
    want_report = Signal()
    want_data = Signal()

    def __init__(self, pal):
        super().__init__()
        self.pal = pal
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 12, 12)
        self.lay.setSpacing(16)

    def show_receptor(self, name):
        clear(self.lay)
        r, full, p = row_of(name), BY_NAME.get(name, {}), self.pal
        if r is None:
            return
        hero = Card()
        top = QHBoxLayout()
        title = QVBoxLayout()
        title.setSpacing(2)
        title.addWidget(label(str(r["gene"]), "gene"))
        uni = "" if pd.isna(r["uniprot_id"]) else f'  ·  UniProt {r["uniprot_id"]}'
        title.addWidget(label(f'{r["entry_name"]}{uni}', "meta"))
        top.addLayout(title, 1)
        if r["status"] == "predicted":
            top.addWidget(tier_chip(int(r["tier"]), p), 0, Qt.AlignTop)
        hero.body.addLayout(top)

        if r["status"] != "predicted":
            hero.body.addWidget(label("Not predictable", "bigdim"))
            hero.body.addWidget(label(str(r.get("reason", "")), "cardsub", wrap=True))
            hero.body.addWidget(label(
                "A pseudogene encodes no receptor protein, so a coupling prediction would be computed "
                "from a sequence that is never translated. This is reported as its own category, not "
                "as a weak prediction.", "cardsub", wrap=True))
            self.lay.addWidget(hero)
            self.lay.addStretch(1)
            return

        fam = r["predicted_class"]
        hero.body.addSpacing(4)
        hero.body.addWidget(label("TOP-1 COUPLING (A CONVENIENCE)", "eyebrow"))
        big = label(fam, "big")
        big.setStyleSheet(f"color:{p['fam'].get(fam, p['accent'])};")
        hero.body.addWidget(big)
        conf = float(r["confidence"])
        cm = Bars(p, label_w=0, value_w=120)
        cm.set_rows([("", conf, p["fam"].get(fam, p["accent"]), f"confidence {conf:.2f}")])
        hero.body.addWidget(cm)
        # Top-1 is the pipeline's weakest output and is shown as a convenience, not as the result:
        # it forces one class where receptors couple to several (29 of 184 labelled receptors have
        # more than one primary coupling) and it cannot express G12/13 at all. The per-family table
        # further down is the primary output - see the README's reporting hierarchy.
        hero.body.addWidget(label(
            "One class, forced. Receptors couple to several G proteins, and G12/13 can never appear "
            "here. The per-family scores below are the primary result; the conformal set is the "
            "calibrated statement.", "cardsub", wrap=True))
        t = int(r["tier"])
        hero.body.addWidget(label(f"Tier {t} means: {TIERS[t]}.", "cardsub", wrap=True))
        # Every number on this page comes from one sequence. Saying so, and naming the regions,
        # is what separates it from a structure-based reading of the same receptor.
        hero.body.addWidget(label(
            f"Sequence only. The receptor's amino-acid sequence is embedded with {ESM_NAME} and "
            f"pooled over {REPR_IN_WORDS}. No structure, no ligand and no experiment enters this "
            f"prediction.", "cardsub", wrap=True))
        acts = QHBoxLayout()
        b1 = button("Compose evidence report", "primary")
        b1.clicked.connect(self.want_report.emit)
        b2 = button("View raw record", "secondary")
        b2.clicked.connect(self.want_data.emit)
        acts.addWidget(b1)
        acts.addWidget(b2)
        acts.addStretch(1)
        hero.body.addSpacing(4)
        hero.body.addLayout(acts)
        self.lay.addWidget(hero)

        # The primary result. The hero promised "the per-family scores below" and there were none:
        # the only chart on the page was the FUSED probability, which belongs to the top-1 path. A
        # reader comparing a G12/13 flag against a 0.81 Gq/11 bar was comparing two different models.
        scores = full.get("family_scores") or {c: float(r.get(f"fam_p_{c}", 0)) for c in GPROTEIN_CLASSES}
        thr = full.get("family_thresholds") or {}
        never = set(full.get("families_never_flagged") or [])
        flagged = [c for c in GPROTEIN_CLASSES if c in str(r.get("family_candidates") or "")]

        # The same two outputs the list rows carry, drawn. A single attached heterotrimer would be
        # the textbook picture and would say the one thing this pipeline cannot: that there is one
        # partner. Every candidate is drawn, and each says in words what it is.
        cset = conformal_members(r["conformal_set"])
        cands = [(c, True, c in flagged)
                 for c in sorted(cset, key=lambda k: -float(scores.get(k, 0)))]
        cands += [(c, False, True) for c in flagged if c not in cset]
        dg = Card("Predicted coupling", "A schematic: the helices are drawn the same way for every "
                  "receptor, and only the G proteins below carry information.")
        diagram = CouplingDiagram(p)
        diagram.set_receptor(str(r["gene"]), cands,
                             "Solid: in the 90% conformal set.   "
                             "Outline: cleared its own flag threshold only.")
        dg.body.addWidget(diagram)
        self.lay.addWidget(dg)

        fc = Card("Per-family flags — the primary result",
                  f"Each family has its own threshold, set so that at most {FAMILY_FLAG_MAX_FPR:.0%} of "
                  f"non-coupling receptors clear it. The scores are calibrated probabilities and mean "
                  f"the same thing in every row; the thresholds do not, so read each score against its "
                  f"own family's. A flag is a decision about one family, never a ranking across them.",
                  tip="Calibrated out-of-fold score from the per-family logistic heads (isotonic "
                      "calibration), against the FPR-controlled threshold learned in cross-validation.")
        g = QGridLayout()
        g.setHorizontalSpacing(14)
        g.setVerticalSpacing(7)
        for i, c in enumerate(sorted(GPROTEIN_CLASSES, key=lambda k: -float(scores.get(k, 0)))):
            s, t = float(scores.get(c, 0)), thr.get(c)
            g.addWidget(family_chip(c, p), i, 0, Qt.AlignVCenter)
            g.addWidget(label(f"score {s:.2f}", "rowsub"), i, 1, Qt.AlignVCenter)
            if c in never:
                g.addWidget(label("no threshold — this family never reached its permutation null "
                                  "in cross-validation, so it is never flagged", "rowsub"), i, 2)
            elif t is None:
                g.addWidget(label("threshold not recorded in this prediction file", "rowsub"), i, 2)
            else:
                d = s - float(t)
                verdict = (f"FLAGGED — clears by {d:.2f}" if c in flagged else
                           f"not flagged — short by {abs(d):.2f}")
                w = label(f"threshold {float(t):.2f}   ·   {verdict}", "rowsub")
                if c in flagged:
                    w.setStyleSheet(f"color:{p['ink']}; font-weight:700;")
                g.addWidget(w, i, 2)
                worth = flag_worth(c, t) if c in flagged else None
                if worth:
                    # Without this, "FLAGGED" reads as a verdict. It is an operating point, and the
                    # four are worth very different amounts.
                    pr, en = float(worth["precision"]), float(worth["enrichment"])
                    g.addWidget(label(
                        f"{pr:.0%} of flagged receptors really couple {c} ({en:.1f}× the base rate)",
                        "rowsub"), i, 3)
        g.setColumnStretch(2, 1)
        g.setColumnStretch(3, 1)
        fc.body.addLayout(g)
        if not flagged:
            fc.body.addWidget(label(
                "No family clears its threshold. That is a statement about confidence, not about the "
                "receptor: it couples to something, and the conformal set below is the calibrated "
                "statement of what that could be.", "cardsub", wrap=True))
        else:
            best = max(GPROTEIN_CLASSES, key=lambda k: float(scores.get(k, 0)))
            if best not in flagged:
                # GPR17 is the clearest case: Gi/o scores highest and misses, G12/13 scores lowest of
                # the three and is flagged because its threshold is the lowest.
                fc.body.addWidget(label(
                    f"Worth reading twice: {best} scores highest here and is not flagged, while "
                    f"{' and '.join(flagged)} is. Nothing is wrong — {best} needs a higher score to "
                    f"clear its own threshold. Compare each score with the threshold on its own row, "
                    f"never with the other rows.", "cardsub", wrap=True))
        self.lay.addWidget(fc)

        # What is already known, from outputs/evidence_table.csv. The page used to show only what the
        # model thinks, so a flag that contradicts a solved structure looked exactly like one that
        # does not. None of this is computed here; evidence_table.py builds it.
        ev = evidence_of(name)
        if ev is not None:
            def _txt(col):
                v = ev.get(col)
                return "" if v is None or pd.isna(v) or not str(v).strip() else str(v).strip()

            def _fams(s):
                return [c for c in GPROTEIN_CLASSES if c in s]

            gp, gs = _txt("gtopdb_primary"), _txt("gtopdb_secondary")
            st, pdb = _txt("structure_observed"), _txt("structure_pdb")
            known = set(_fams(gp) + _fams(gs) + _fams(st))
            if known:
                kc = Card("What is already known",
                          "Independent of the model: the IUPHAR/BPS annotation, the G proteins seen "
                          "in a solved structure, and published assays.")
                kg = QGridLayout()
                kg.setHorizontalSpacing(14)
                kg.setVerticalSpacing(7)
                rows = []
                if gp or gs:
                    rows.append(("GtoPdb", ", ".join(filter(None, [
                        f"{gp} (primary)" if gp else "", f"{gs} (secondary)" if gs else ""]))))
                if st:
                    rows.append(("Structure", f"{st}   ·   PDB {pdb.split(':')[-1].strip()}"
                                 if pdb else st))
                status = _txt("assay_status")
                if status:
                    n = _txt("assay_n_measurements")
                    rows.append(("Assays", status.replace("_", " ")
                                 + (f" ({n} measurements)" if n and n != "0" else "")))
                for i, (k, v) in enumerate(rows):
                    kg.addWidget(label(k, "steptitle"), i, 0, Qt.AlignTop)
                    kg.addWidget(label(v, "rowsub", wrap=True), i, 1)
                kg.setColumnStretch(1, 1)
                kc.body.addLayout(kg)
                if flagged and not (set(flagged) & known):
                    def _and(xs):
                        xs = list(xs)
                        return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]

                    kn = sorted(known)
                    kc.body.addWidget(label(
                        (f"The flagged family ({_and(flagged)}) does not appear here"
                         if len(flagged) == 1 else
                         f"None of the flagged families ({_and(flagged)}) appears here")
                        + f", while {_and(kn)} {'does' if len(kn) == 1 else 'do'}. On this receptor "
                        f"the flag is one of the ones that are wrong — which the precision above "
                        f"says to expect. The conformal set is the output to read when they "
                        f"disagree.", "cardsub", wrap=True))
                self.lay.addWidget(kc)

        # probability on the left; the two single-figure cards stacked on the right
        row1 = QHBoxLayout()
        row1.setSpacing(16)
        probs = full.get("fused_probs") or {c: float(r.get(f"p_{c}", 0)) for c in GPROTEIN_CLASSES}
        pc = Card("Probability by family (behind the top-1)",
                  "Combined across the model axes, each weighted by its cross-validated skill. These "
                  "four sum to 1 and feed the top-1 above; they are a different model from the "
                  "per-family scores, so the two need not agree.")
        bars = Bars(p)
        bars.set_rows([(c, float(v), p["fam"].get(c, p["dim"]), f"{float(v):.2f}")
                       for c, v in sorted(probs.items(), key=lambda kv: -float(kv[1]))])
        pc.body.addWidget(bars)
        pc.body.addStretch(1)
        row1.addWidget(pc, 3)
        col = QVBoxLayout()
        col.setSpacing(16)
        row1.addLayout(col, 2)

        ml = full.get("ml_output", {})
        nn = ml.get("nearest_neighbor", r.get("nearest_labelled", ""))
        pct = ml.get("neighbor_sim_percentile")
        nc = Card("Nearest labelled receptor", "The most similar receptor with a known coupling.",
                  tip="Centred cosine similarity in the protein language-model (ESM-2) space.")
        nc.body.addWidget(label(str(nn), "mid"))
        nc.body.addWidget(label(
            f'similarity {float(r["nearest_sim"]):.3f}'
            + (f'  ·  closer than {float(pct):.0%} of labelled pairs' if pct is not None else ""),
            "cardsub", wrap=True))
        col.addWidget(nc)

        members = conformal_members(r["conformal_set"])
        cc = Card("Conformal set (90 %)", "Families that cannot be ruled out at 90 % confidence.",
                  tip="Split-conformal prediction calibrated on the labelled receptors (alpha = 0.1).")
        chips = QHBoxLayout()
        chips.setSpacing(6)
        if members:
            for c in members:
                chips.addWidget(family_chip(c, p))
        else:
            chips.addWidget(chip("empty", p["track"], p["ink"]))
        chips.addStretch(1)
        cc.body.addLayout(chips)
        cc.body.addWidget(label(
            "One family: the prediction is unambiguous." if len(members) == 1 else
            f"{len(members)} families remain possible; treat the top family as the most likely of them."
            if members else "The receptor lies outside the calibrated domain; no family can be "
                            "guaranteed.", "cardsub", wrap=True))
        col.addWidget(cc)
        self.lay.addLayout(row1)

        votes, weights = full.get("axis_votes", {}), full.get("weights", {})
        n_agree = sum(votes.get(a) == fam for a in votes if a != "expr")
        n_sup = sum(1 for a in votes if a != "expr")
        ac = Card("Do the models agree?", f"{n_agree} of {n_sup} supervised axes predict {fam}. "
                  f"Co-expression is shown but never counts as a vote.")
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        for i, a in enumerate(votes):
            nm, desc = AXES.get(a, (a, ""))
            box = QVBoxLayout()
            box.setSpacing(0)
            box.addWidget(label(nm, "steptitle"))
            box.addWidget(label(desc, "rowsub"))
            grid.addLayout(box, i, 0)
            grid.addWidget(family_chip(votes[a], p), i, 1, Qt.AlignVCenter)
            w = float(weights.get(a, 0))
            grid.addWidget(label(f"weight {w:.0%}" if w > 0 else "not used", "rowsub",
                                 tip="Share of the fused prediction; an axis that does not beat the "
                                     "permutation null gets no weight."), i, 2)
            if a != "expr":
                same = votes[a] == fam
                grid.addWidget(label("agrees" if same else "differs", "agree" if same else "differ"), i, 3)
        grid.setColumnStretch(0, 1)
        grid.setColumnMinimumWidth(2, 80)
        grid.setColumnMinimumWidth(3, 60)
        ac.body.addLayout(grid)
        self.lay.addWidget(ac)

        rc = Card(f"Where it ranks among the {N_PRED} predictable orphans",
                  "Family scores saturate near 1.0 at the top of a ranking, so the rank is the "
                  "quantity to use. The flag marks a score above the cross-validated threshold.")
        fam_df = pd.DataFrame({
            "family": GPROTEIN_CLASSES,
            "score": [round(float(r[f"fam_p_{c}"]), 4) for c in GPROTEIN_CLASSES],
            "rank": [int(r[f"rank_{c}"]) for c in GPROTEIN_CLASSES],
            "percentile": [round(float(r[f"pct_{c}"]), 1) for c in GPROTEIN_CLASSES],
            "flagged": ["yes" if c in str(r["family_candidates"]).split("|") else ""
                        for c in GPROTEIN_CLASSES],
        }).sort_values("rank")
        tb = Table(p)
        tb.fill(fam_df, lambda x: x["family"] == fam)
        rc.body.addWidget(tb)
        self.lay.addWidget(rc)
        self.lay.addStretch(1)


class ReceptorsPage(QWidget):
    def __init__(self, pal):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(16)
        self.list = ReceptorList(pal)
        lay.addWidget(self.list)
        self.detail = ReceptorDetail(pal)
        lay.addWidget(scroll_page(self.detail), 1)


# ── Rankings ──────────────────────────────────────────────────────────────────

class RankingsPage(QWidget):
    open_receptor = Signal(str)

    def __init__(self, pal):
        super().__init__()
        self.pal = pal
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 0, 12, 12)
        lay.setSpacing(16)
        outer.addWidget(scroll_page(inner))

        bar = Card()
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(label("G protein family", "steptitle"))
        row.addSpacing(6)
        self.fam = QButtonGroup(self)
        for i, t in enumerate(GPROTEIN_CLASSES):
            b = button(t, "seg")
            b.setCheckable(True)
            b.setChecked(i == 0)
            c = pal["fam"][t]          # the selected family wears its own colour
            b.setStyleSheet(f"QPushButton#seg:checked {{ background:{c}; color:{pal['onfam']}; "
                            f"border-color:{c}; }}")
            self.fam.addButton(b, i)
            row.addWidget(b)
        row.addStretch(1)
        self.only = QCheckBox("Top 10 only (the manuscript shortlist)")
        self.only.setChecked(True)
        self.only.setCursor(Qt.PointingHandCursor)
        row.addWidget(self.only)
        bar.body.addLayout(row)
        lay.addWidget(bar)

        self.kpis = QHBoxLayout()
        self.kpis.setSpacing(16)
        lay.addLayout(self.kpis)

        card = Card()
        self.head = label("", "cardtitle")
        card.body.addWidget(self.head)
        self.note = label("", "cardsub", wrap=True)
        card.body.addWidget(self.note)
        self.table = Table(pal)
        self.delegate = ScoreDelegate(pal, self.table)
        self.table.setCursor(Qt.PointingHandCursor)
        card.body.addWidget(self.table)
        card.body.addWidget(label("Double-click a row to open that receptor.", "rowsub"))
        lay.addWidget(card)
        lay.addStretch(1)

        self.fam.idClicked.connect(lambda *_: self.show())
        self.only.toggled.connect(lambda *_: self.show())
        self.table.cellDoubleClicked.connect(self._open)
        self.show()

    def _open(self, row, _col):
        cols = [self.table.horizontalHeaderItem(j).text() for j in range(self.table.columnCount())]
        it = self.table.item(row, cols.index("entry")) if "entry" in cols else None
        if it:
            self.open_receptor.emit(it.text())

    def show(self):
        if PRED is None:
            self.note.setText(missing("orphan_predictions.csv"))
            return
        fam = GPROTEIN_CLASSES[max(self.fam.checkedId(), 0)]
        d = PRED[PRED.status == "predicted"].copy()
        out = (d[[f"rank_{fam}", "gene", "entry_name", f"fam_p_{fam}", f"pct_{fam}",
                  "predicted_class", "tier", "family_candidates"]]
               .rename(columns={f"rank_{fam}": "rank", f"fam_p_{fam}": "score",
                                f"pct_{fam}": "percentile", "entry_name": "entry",
                                "predicted_class": "top-1 prediction"})
               .sort_values("rank"))
        out["flagged"] = out["family_candidates"].fillna("").apply(
            lambda s: "yes" if fam in s.split("|") else "")
        n_flag = int((out["flagged"] == "yes").sum())
        out = out.drop(columns=["family_candidates"])
        out["score"] = out["score"].round(4)
        if self.only.isChecked():
            out = out.head(10)

        clear(self.kpis)
        ext = load("external_validation.json")
        e = (ext or {}).get("families", {}).get(fam)
        if e and e.get("auroc") is not None:
            ci = e.get("auroc_ci95") or [float("nan")] * 2
            self.kpis.addWidget(kpi_card(
                "AUROC ON UNSEEN ORPHANS", f'{e["auroc"]:.2f}',
                f'95 % CI {ci[0]:.2f}–{ci[1]:.2f} on {e["n"]} orphans with experiments · 0.5 is chance',
                tip="Never used for development; see the Validation page."), 1)
        tk = (e or {}).get("top_k", {}).get("10")
        if tk:
            self.kpis.addWidget(kpi_card(
                "TOP 10 CONFIRMED", f'{tk["hits"]} / 10',
                f'detected experimentally · {tk["expected_by_chance"]:.1f} expected by chance'), 1)
        self.kpis.addWidget(kpi_card(
            "FLAGGED CANDIDATES", f"{n_flag}",
            f"of {len(d)} orphans score above the cross-validated {fam} threshold"), 1)

        self.head.setText(f"{fam} candidates, strongest first")
        self.note.setText(f"Orphan receptors ordered by their {fam} family score. Scores saturate near "
                          f"1.0 at the top, so read the rank rather than the score.")
        self.delegate.color = self.pal["fam"].get(fam, self.pal["accent"])
        # No row highlight here: in several families every shortlisted receptor carries the flag, and
        # a table highlighted throughout marks nothing. The column states it.
        j = list(out.columns).index("score")
        self.table.stretch = j
        self.table.setItemDelegateForColumn(j, self.delegate)
        self.table.fill(out, bar_col="score", colors={"top-1 prediction": self.pal["fam"]})


# ── Method and Validation ─────────────────────────────────────────────────────

class _ScrollPage(QWidget):
    """A page whose content scrolls; subclasses add cards to self.lay."""

    def __init__(self):
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        inner = QWidget()
        self.lay = QVBoxLayout(inner)
        self.lay.setContentsMargins(0, 0, 12, 12)
        self.lay.setSpacing(16)
        outer.addWidget(scroll_page(inner))


class MethodPage(_ScrollPage):
    def __init__(self, pal):
        super().__init__()
        p = pal
        ab, ns, cv = load("region_ablation.json"), load("nested_selection.json"), load("cv_summary.json")
        fw = load("fusion_weights.json") or {}
        nested = (ns or {}).get("results", {}).get("nested")
        gain = (ns or {}).get("results", {}).get("whole", {}).get("nested_minus_this")

        kp = []
        if nested:
            kp.append(("HEADLINE MACRO-F1", f'{nested["macro_f1_mean"]:.2f}',
                       f'± {nested["macro_f1_sd"]:.2f} · nested CV, the figure reported for the method'))
        if gain:
            kp.append(("GAIN FROM REGION CHOICE", f'{gain["mean"]:+.2f}',
                       f'± {gain["sd"]:.2f} · nested procedure vs pooling the whole sequence'))
        if cv:
            cc = cv.get("class_counts", {})
            kp.append(("LABELLED RECEPTORS", f'{cv["n_labelled"]}',
                       " · ".join(f"{k} {v}" for k, v in sorted(cc.items(), key=lambda t: -t[1]))))
            used = sum(1 for k in cv.get("axes", {}) if fw.get(k, 0) > 0)
            kp.append(("EVIDENCE AXES USED", f'{used} of {len(cv.get("axes", {}))}',
                       "an axis that does not beat a permutation null gets no weight"))
        if kp:
            self.lay.addLayout(kpi_row(kp))

        # how a prediction is made
        sel = REGION_NAMES.get(ab["selected"], ab["selected"]) if ab else "the selected regions"
        how = Card("How a prediction is made")
        steps = [("Embed the sequence",
                  f"The ESM-2 protein language model reads each receptor; its vectors are averaged over "
                  f"the intracellular residues that meet the G protein ({sel})."),
                 ("Score with independent models",
                  "A neural network, logistic regression, meta-learning and gradient boosting each "
                  "give a probability for every family."),
                 ("Flag each family — the result",
                  "One calibrated head per family, so a receptor can be flagged for several. A flag "
                  "is raised only where the cross-validated false-positive rate is controlled, and "
                  "only for families whose AUROC beats their own permutation null."),
                 ("Fuse into one class — a convenience",
                  "The four models above are weighted by how far each beats a label-shuffled "
                  "(permutation) null, giving a single top-1 family. It forces one class and can "
                  "never emit G12/13, so read it beside the flags, not instead of them."),
                 ("State the uncertainty",
                  "A 90 % conformal set of the families that cannot be ruled out — the only output "
                  "with a guarantee — and a tier from how far the models agreed.")]
        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(6)
        for i, (t, d) in enumerate(steps):
            head = QHBoxLayout()
            head.setContentsMargins(0, 0, 0, 0)
            head.setSpacing(10)          # the default left the number touching the title
            num = label(str(i + 1), "stepnum")
            num.setAlignment(Qt.AlignCenter)
            num.setFixedSize(28, 28)
            head.addWidget(num, 0, Qt.AlignTop)     # top-aligned, so a wrapped title still lines up
            head.addWidget(label(t, "steptitle", wrap=True), 1)
            grid.addLayout(head, 0, i)
            txt = label(d, "cardsub", wrap=True)
            txt.setAlignment(Qt.AlignTop | Qt.AlignLeft)
            grid.addWidget(txt, 1, i)
            grid.setColumnStretch(i, 1)
        how.body.addLayout(grid)
        self.lay.addWidget(how)

        # which region carries the signal
        if ab:
            c = ab["candidates"]
            whole = c.get("whole", {}).get("macro_f1_mean")
            rows = []
            for k in sorted(c, key=lambda k: -(c[k]["macro_f1_mean"] or 0)):
                v = c[k]
                is_sel, is_ctl = k == ab["selected"], bool(v.get("control"))
                rows.append({"label": REGION_NAMES.get(k, k), "value": v["macro_f1_mean"],
                             "ci": v.get("macro_f1_boot95"), "bold": is_sel, "muted": is_ctl,
                             "color": p["accent"] if is_sel else p["dim"] if is_ctl else p["ink2"],
                             "text": f'{v["macro_f1_mean"]:.2f}'
                                     + ("  · selected" if is_sel else "  · control" if is_ctl else "")})
            card = Card("Which part of the receptor carries the coupling signal?",
                        "The same models trained on ESM-2 vectors averaged over different parts of the "
                        "receptor. Further right is better. The extracellular regions are a negative "
                        "control: they never touch the G protein.")
            ch = IntervalChart(p, lo=0.3, hi=0.9, ticks=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9))
            ch.set_data(rows, refs=[(whole, "whole sequence")] if whole else [])
            card.body.addWidget(ch)
            card.body.addWidget(legend("●  mean macro-F1 over 10 CV repeats",
                                       "─  95 % interval, whole families resampled",
                                       "┆  whole-sequence baseline"))
            card.body.addWidget(label(f'Selection rule, fixed before the analysis: {ab["rule"]}. '
                                      f'Outcome: {ab["selection_reason"]}.', "cardsub", wrap=True))
            self.lay.addWidget(card)
        else:
            self.lay.addWidget(missing_card("region_ablation.json"))

        # nested
        if ns:
            r = ns["results"]
            spec = [("nested", "Selection procedure (nested)", p["accent"], True, False),
                    ("whole", "Whole sequence", p["ink2"], False, False),
                    ("TM5in", "TM5 intracellular end", p["ink2"], False, False),
                    (ab["selected"] if ab else "", "Selected region (optimistic)", p["dim"], False, True)]
            rows = [{"label": lab, "value": r[k]["macro_f1_mean"], "color": col, "bold": b, "muted": m,
                     "ci": (r[k]["macro_f1_mean"] - r[k]["macro_f1_sd"],
                            r[k]["macro_f1_mean"] + r[k]["macro_f1_sd"]),
                     "text": f'{r[k]["macro_f1_mean"]:.3f} ± {r[k]["macro_f1_sd"]:.3f}'}
                    for k, lab, col, b, m in spec if k in r]
            card = Card("An honest performance estimate",
                        "Choosing the best region on the same receptors that score it flatters the "
                        "result. Re-running the whole choice inside every training fold removes that "
                        "bias; the nested figure is the one reported for the method.")
            ch = IntervalChart(p, lo=0.4, hi=0.8, ticks=(0.4, 0.5, 0.6, 0.7, 0.8))
            ch.set_data(rows)
            card.body.addWidget(ch)
            card.body.addWidget(legend("●  mean over outer repeats", "─  ± 1 SD"))
            self.lay.addWidget(card)
        else:
            self.lay.addWidget(missing_card("nested_selection.json"))

        # model comparison
        if cv:
            s = sum(v for v in fw.values() if v > 0) or 1.0
            rows = []
            for k, v in sorted(cv.get("axes", {}).items(), key=lambda kv: -kv[1].get("macro_f1", 0)):
                w = max(fw.get(k, 0.0), 0.0) / s
                ok = bool(v.get("significant_vs_null"))
                rows.append({"label": AXES.get(k, (k,))[0], "kind": "bar", "value": v.get("macro_f1"),
                             "tick": v.get("null95_macro_f1"), "muted": not ok,
                             "color": p["accent"] if ok else p["track"],
                             "text": f'{v.get("macro_f1", 0):.2f}  · '
                                     + (f"weight {w:.0%}" if w > 0 else "not used")})
            names = {"majority": "commonest family", "knn3_cosine": "3 nearest neighbours",
                     "logreg": "plain logistic regression"}
            for k, v in cv.get("baselines", {}).items():
                rows.append({"label": f"Baseline: {names.get(k, k)}", "kind": "bar",
                             "value": v.get("macro_f1"), "muted": True, "color": p["rule"],
                             "text": f'{v.get("macro_f1", 0):.2f}'})
            card = Card("How each model axis performs",
                        "Family-grouped cross-validation on the selected representation. The short "
                        "vertical tick is the permutation null: an axis whose bar passes it beats chance and "
                        "earns fusion weight. These receptors also chose the representation, so the "
                        "figures are optimistic; the nested estimate above is the headline.")
            ch = IntervalChart(p, label_w=230)
            ch.set_data(rows)
            card.body.addWidget(ch)
            card.body.addWidget(legend("▬  macro-F1", "│  permutation null, 95th percentile"))
            self.lay.addWidget(card)
        else:
            self.lay.addWidget(missing_card("cv_summary.json"))
        self.lay.addStretch(1)


class ValidationPage(_ScrollPage):
    def __init__(self, pal):
        super().__init__()
        p = pal
        ev, tc = load("external_validation.json"), load("tier_calibration.json")
        # tc stays for the tier/confidence section further down, which is about the FUSED top-1
        # confidence. The headline calibration KPI now reports the primary output's own per-family
        # ECE instead, from family_calibration.json.
        sv, gv, fc = (load("structure_validation.json"), load("orphan_gtopdb_validation.json"),
                      load("family_calibration.json"))
        o = (ev or {}).get("overall", {})

        kp = []
        # Strongest set first: in a complex structure the partner is observed, not inferred.
        if sv and sv.get("sources", {}).get("model top-1"):
            s = sv["sources"]["model top-1"]
            add = sv.get("model_where_gtopdb_silent") or {}
            kp.append(("G PROTEIN SEEN IN A STRUCTURE", f'{s["agree"]}/{s["n_comparable"]}',
                       f'model top-1 matches the observed partner · '
                       + (f'{add["agree"]}/{add["n"]} where GtoPdb says nothing' if add else "")))
        if gv and "strict_hit" in gv:
            ci = gv.get("strict_hit_ci95", [0, 0])
            kp.append(("GtoPdb ORPHAN ANNOTATION", f'{gv["strict_hit"]:.0%}',
                       f'{gv["n"]} orphans GtoPdb annotates though they stay orphans · '
                       f'95 % CI {ci[0]:.0%}–{ci[1]:.0%} · always-Gi/o {gv["always_Gi/o"]:.0%}'))
        if o:
            ci = o.get("strict_hit_ci95", [0, 0])
            kp.append(("PRIMARY FAMILY MATCHED", f'{o["strict_hit"]:.0%}',
                       f'{o["n"]} orphans · 95 % CI {ci[0]:.0%}–{ci[1]:.0%} · '
                       f'always-Gi/o {o["always_Gi/o_strict"]:.0%}'))
            ci = o.get("lenient_hit_ci95", [0, 0])
            kp.append(("ANY MEASURED FAMILY", f'{o["lenient_hit"]:.0%}',
                       f'95 % CI {ci[0]:.0%}–{ci[1]:.0%} · always-Gi/o {o["always_Gi/o_hit"]:.0%}'))
            kp.append(("CONFORMAL SET HITS", f'{o["conformal_overlap"]:.0%}',
                       f'contain a measured family · {o["mean_conformal_size"]:.2f} families per set'))
        nest = (fc or {}).get("nested", {}).get("families") or {}
        if nest:
            cal = [v["calibrated"]["ece"] for v in nest.values()]
            raw = [v["raw"]["ece"] for v in nest.values()]
            kp.append(("CALIBRATION ERROR", f"{min(cal):.3f}–{max(cal):.3f}",
                       f"per-family ECE of the primary output, nested · was "
                       f"{min(raw):.2f}–{max(raw):.2f} before calibration · lower is better"))
        if kp:
            self.lay.addLayout(kpi_row(kp))

        if sv and sv.get("sources"):
            rows = []
            for lab, v in sv["sources"].items():
                if not v["n_comparable"]:
                    continue
                rows.append({"label": f'{lab} (n={v["n_comparable"]})', "value": v["rate"],
                             "ci": v.get("ci95"), "bold": lab.startswith("model"),
                             "color": p["accent"] if lab.startswith("model") else p["ink2"],
                             "text": f'{v["agree"]}/{v["n_comparable"]} = {v["rate"]:.0%}'})
            card = Card(f'Against the G protein OBSERVED in a structure · {sv["n"]} orphan receptors',
                        "The strongest evidence here: a receptor-G protein complex shows the partner "
                        "directly. These receptors are orphans, so they were never trained on.")
            ch = IntervalChart(p, label_w=200, text_w=130, pct=True)
            ch.set_data(rows, refs=[(sv.get("chance_single_guess", 0.0), "chance")])
            card.body.addWidget(ch)
            card.body.addWidget(label(
                "These rates are NOT a ranking: GtoPdb and the assays are scored only where they "
                "have something to say, the model everywhere. Where GtoPdb speaks it is right every "
                "time, and it speaks for half of them — the figure that measures what the model adds "
                "is its agreement on the receptors GtoPdb leaves blank. And a structure shows one "
                "complex that was engineered to form, so an observed partner means it CAN bind, not "
                "that it is the only one: GPR4 shows all four families across 25 structures.",
                "cardsub", wrap=True))
            self.lay.addWidget(card)

        if ev:
            inf = ev.get("informative_<=2_detected", {})

            def pair(name, hit, ci, base, n=None):
                tag = f" (n={n})" if n else ""
                return [{"label": f"{name}{tag} — framework", "value": hit, "ci": ci, "bold": True,
                         "color": p["accent"], "text": f"{hit:.0%}  [{ci[0]:.0%}–{ci[1]:.0%}]"},
                        {"label": f"{name} — always Gi/o", "value": base, "muted": True,
                         "color": p["dim"], "text": f"{base:.0%}"}]
            rows = (pair("Primary family", o["strict_hit"], o["strict_hit_ci95"], o["always_Gi/o_strict"])
                    + pair("Any measured family", o["lenient_hit"], o["lenient_hit_ci95"],
                           o["always_Gi/o_hit"]))
            if inf.get("strict_hit") is not None:
                rows += pair("Informative subset", inf["strict_hit"], inf["strict_hit_ci95"],
                             inf["always_Gi/o_strict"], inf.get("n"))
            card = Card(f'Does it beat a naive rule? · {o["n"]} orphan receptors with experiments',
                        "Gi/o is the commonest family, so always predicting it is the bar to beat. "
                        "These receptors were used once, after every development decision was fixed; "
                        "never for training, region selection or thresholds.")
            ch = IntervalChart(p, label_w=290, text_w=130, pct=True)
            ch.set_data(rows)
            card.body.addWidget(ch)
            card.body.addWidget(legend("●  share of receptors predicted correctly", "─  95 % interval",
                                       "informative subset: receptors coupling to at most two families"))
            self.lay.addWidget(card)

            rows = []
            for c, v in ev.get("families", {}).items():
                if v.get("auroc") is None:
                    continue
                tk = v.get("top_k", {}).get("10")
                rows.append({"label": c, "value": v["auroc"], "ci": v.get("auroc_ci95"), "bold": True,
                             "color": p["fam"].get(c, p["accent"]),
                             "text": f'{v["auroc"]:.2f}' + (f'  · top 10: {tk["hits"]}/10 '
                                                            f'({tk["expected_by_chance"]:.1f} by chance)'
                                                            if tk else "")})
            card = Card("Does each family ranking find the real couplers?",
                        "AUROC of the family score on the same orphans: the chance that a receptor "
                        "measured to couple ranks above one that was not. 0.5 is chance, 1 is perfect.")
            ch = IntervalChart(p, label_w=90, text_w=260)
            ch.set_data(rows, refs=[(0.5, "chance")])
            card.body.addWidget(ch)
            card.body.addWidget(legend("●  AUROC", "─  95 % bootstrap interval", "┆  chance (0.5)"))
            self.lay.addWidget(card)
        else:
            self.lay.addWidget(missing_card("external_validation.json"))

        if tc:
            rows = []
            for k, v in tc["by_agreement"].items():
                if v["n"]:
                    k = k.replace("<=", "≤")
                    rows.append({"label": f'{k[0].upper() + k[1:]} (n={v["n"]})', "value": v["hit"],
                                 "ci": v["hit_ci95"], "marker": v["mean_confidence"],
                                 "color": p["accent"],
                                 "text": f'{v["hit"]:.0%} observed · {v["mean_confidence"]:.0%} stated'})
            for k, v in tc["by_confidence"].items():
                if v["n"]:
                    rng = v.get("confidence_range")
                    rng = f", {rng[0]:.2f}–{rng[1]:.2f}" if rng else ""
                    rows.append({"label": f'{k[0].upper() + k[1:]} confidence (n={v["n"]}{rng})',
                                 "value": v["hit"], "ci": v["hit_ci95"],
                                 "marker": v["mean_confidence"], "color": p["ink2"],
                                 "text": f'{v["hit"]:.0%} observed · {v["mean_confidence"]:.0%} stated'})
            hi, gap = tc["by_confidence"].get("high", {}), ""
            if hi.get("n") and hi.get("hit") is not None:
                d = hi["mean_confidence"] - hi["hit"]
                if d > 0.02:
                    gap = (f' In the highest tercile the stated confidence exceeds the observed accuracy '
                           f'by {d:.3f}, so the system is somewhat overconfident at the top of its range.')
                elif d < -0.02:
                    gap = (f' In the highest tercile the observed accuracy exceeds the stated confidence '
                           f'by {-d:.3f}, so the system understates its accuracy at the top of its range.')
            ov = tc["overall"]
            card = Card("Can the stated confidence be taken at face value?",
                        f'Out-of-fold predictions for the {ov["n"]} labelled receptors, fused with the '
                        f'deployed weights. When confidence is honest, each diamond sits on its dot. '
                        f'More agreement between the axes should mean higher accuracy.')
            ch = IntervalChart(p, label_w=290, text_w=190, pct=True)
            ch.set_data(rows)
            card.body.addWidget(ch)
            card.body.addWidget(legend("●  observed accuracy", "─  95 % interval",
                                       "◇  mean stated confidence"))
            card.body.addWidget(label(
                f'Overall {ov["hit"]:.0%} correct at a mean stated confidence of '
                f'{ov["mean_confidence"]:.0%}; expected calibration error {tc["ece_tertiles"]:.3f}.{gap}',
                "cardsub", wrap=True))
            self.lay.addWidget(card)
        else:
            self.lay.addWidget(missing_card("tier_calibration.json"))

        if ev:
            card = Card("Read these numbers with care")
            for t in ("24 of the 28 receptors were characterised in one laboratory with a single assay "
                      "format.",
                      "The Gi/o ranking figure rests on five negative receptors and is not informative.",
                      "No detected coupling in an assay is not proof of non-coupling, so 23 further "
                      "orphan receptors with assay data but no detected coupling cannot be scored "
                      "either way."):
                row = QHBoxLayout()
                dot = label("•", "differ")
                dot.setAlignment(Qt.AlignTop)
                row.addWidget(dot)
                row.addWidget(label(t, "cardsub", wrap=True), 1)
                card.body.addLayout(row)
            self.lay.addWidget(card)
        self.lay.addStretch(1)


# ── data and report pages ─────────────────────────────────────────────────────


class DataPage(QWidget):
    def __init__(self, pal):
        super().__init__()
        self.pal = pal
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        card = Card()
        self.head = label("", "cardtitle")
        card.body.addWidget(self.head)
        card.body.addWidget(label("The receptor's entry in outputs/orphan_predictions.json, exactly as "
                                  "the pipeline wrote it.", "cardsub"))
        self.view = QTextBrowser()
        self.view.setFont(mono_font())
        card.body.addWidget(self.view, 1)
        lay.addWidget(card)

    def show_receptor(self, name):
        full = BY_NAME.get(name)
        self.head.setText(name)
        if full is None:
            self.view.setHtml("")
            return
        text = json.dumps({k: v for k, v in full.items() if k != "orphan_embedding"},
                          indent=2, default=str)
        self.view.setHtml(json_html(text, self.pal))


# The report is composed in these steps; the first three are the agents the orchestrator runs.
REPORT_STEPS = [("Homology", "HomologyAgent", "nearest labelled relatives in ESM-2 space"),
                ("Co-expression", "ExpressionSimilarityAgent", "receptors with similar tissue expression"),
                ("Literature", "LiteratureAgent", "PubMed search for prior deorphanization evidence"),
                ("Narration", None, "a language model writes the summary from the observations")]


class ReportPage(QWidget):
    change_receptor = Signal()
    EMPTY, WORKING, RESULT, ERROR = range(4)

    def __init__(self, pal):
        super().__init__()
        self.pal = pal
        self.name = NAMES[0] if NAMES else ""
        self.worker = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(16)

        head = Card()
        top = QHBoxLayout()
        info = QVBoxLayout()
        info.setSpacing(2)
        self.gene = label("", "mid")
        self.meta = label("", "meta")
        info.addWidget(self.gene)
        info.addWidget(self.meta)
        top.addLayout(info, 1)
        self.chips = QHBoxLayout()
        self.chips.setSpacing(6)
        top.addLayout(self.chips)
        top.addSpacing(14)
        self.change = button("Change receptor", "secondary")
        self.change.clicked.connect(self.change_receptor.emit)
        top.addWidget(self.change)
        self.button = button("Compose report", "primary")
        self.button.clicked.connect(self.compose)
        top.addWidget(self.button)
        head.body.addLayout(top)

        steps = QHBoxLayout()
        steps.setSpacing(8)
        self.steps = []
        for i, (t, _, d) in enumerate(REPORT_STEPS):
            s = QLabel(f"{i + 1}   {t}")
            s.setToolTip(d)
            steps.addWidget(s)
            self.steps.append(s)
            if i < len(REPORT_STEPS) - 1:
                steps.addWidget(label("→", "rowsub"))
        steps.addStretch(1)
        head.body.addLayout(steps)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)                  # indeterminate: the agents report no progress
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(4)
        self.progress.setVisible(False)
        head.body.addWidget(self.progress)
        lay.addWidget(head)

        self.body = QStackedWidget()
        empty = Card("No report yet",
                     "Compose a plain-language summary of the evidence for this receptor. Three agents "
                     "look up its nearest labelled relatives, receptors with similar tissue expression "
                     "and the PubMed literature; a language model then narrates what they found.")
        empty.body.addSpacing(4)
        empty.body.addWidget(label("WHAT IT NEEDS", "eyebrow"))
        self.req = QVBoxLayout()
        self.req.setSpacing(6)
        empty.body.addLayout(self.req)
        empty.body.addSpacing(10)
        empty.body.addWidget(label("WHAT THE REPORT COVERS", "eyebrow"))
        # the sections the orchestrator asks the model for (agents/orchestrator.py, SYSTEM_PROMPT)
        for t, d in (("Hypothesis", "the predicted family and its tier"),
                     ("Nearest labelled receptor", "the closest receptor with a known coupling"),
                     ("Supporting evidence", "homology, co-expression and literature, as the agents "
                                             "returned them"),
                     ("Caveats", "where the axes disagree, how wide the conformal set is, what is "
                                 "missing"),
                     ("Conclusion", "a computational hypothesis that needs experimental validation")):
            row = QHBoxLayout()
            row.setSpacing(10)
            t_lab = label(t, "steptitle")
            t_lab.setFixedWidth(190)
            row.addWidget(t_lab)
            row.addWidget(label(d, "cardsub", wrap=True), 1)
            empty.body.addLayout(row)
        empty.body.addStretch(1)
        work = Card("Composing the report…",
                    "Running the three agents and the language model. This usually takes 5 to 30 "
                    "seconds; the rest of the window stays usable.")
        work.body.addStretch(1)
        res = Card()
        self.src = label("", "rowsub", wrap=True)
        res.body.addWidget(self.src)
        self.view = QTextBrowser()
        self.view.setOpenExternalLinks(True)
        res.body.addWidget(self.view, 1)
        err = Card("The report could not be composed")
        self.err = label("", "cardsub", wrap=True)
        self.err.setTextInteractionFlags(Qt.TextSelectableByMouse)
        err.body.addWidget(self.err)
        err.body.addStretch(1)
        for w in (empty, work, res, err):
            self.body.addWidget(w)
        lay.addWidget(self.body, 1)
        lay.addWidget(label("The language model writes no number of its own: every figure it quotes "
                            "comes from the prediction record, and every number on the other pages is "
                            "produced without it.", "rowsub", wrap=True))
        self.set_receptor(self.name)

    # ── state ──
    def _step(self, i, state):
        p = self.pal
        bg, fg, bd, mark = {"idle": ("transparent", p["dim"], p["rule"], ""),
                            "active": (p["row2"], p["accent"], p["accent"], ""),
                            "done": (p["accent"], p["onacc"], p["accent"], "✓ ")}[state]
        t = REPORT_STEPS[i][0]
        self.steps[i].setText(f"{mark or str(i + 1) + '   '}{t}")
        self.steps[i].setStyleSheet(f"background:{bg}; color:{fg}; border:1px solid {bd}; "
                                    f"border-radius:13px; padding:4px 12px; font-weight:600;")

    def _steps(self, state):
        for i in range(len(self.steps)):
            self._step(i, state)

    def _requirements(self, r):
        clear(self.req)
        p = self.pal
        key = bool(os.environ.get("GROQ_API_KEY"))
        store = (DATA_DIR / "feature_store.h5").exists() or (OUTPUT_DIR / "report_bundle.npz").exists()
        items = [("Groq API key (GROQ_API_KEY)", key, "set" if key else "not set"),
                 ("Receptor representations (feature store or report bundle)", store,
                  "found" if store else "missing — run python -m data.report_bundle"),
                 ("Internet connection", None, "needed; checked when you compose")]
        if r is not None and r["status"] != "predicted":
            items.insert(0, ("A predictable receptor", False, "this one is a pseudogene"))
        for text, ok, note in items:
            row = QHBoxLayout()
            row.setSpacing(10)
            bg, fg, word = ((p["accent"], p["onacc"], "ready") if ok else
                            (p["track"], p["ink"], "check") if ok is None else
                            (p["soft"], p["accent"], "missing"))
            c = chip(word, bg, fg)
            c.setMinimumWidth(66)
            c.setAlignment(Qt.AlignCenter)
            row.addWidget(c)
            row.addWidget(label(text, "steptitle"))
            row.addWidget(label(note, "cardsub"), 1)
            self.req.addLayout(row)
        if not key:
            hint = label('Start the application with the key set, in PowerShell:\n'
                         '$env:GROQ_API_KEY="<key>"; .venv\\Scripts\\python.exe gpcrtriage.py',
                         "cardsub", wrap=True)
            hint.setFont(mono_font())
            hint.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.req.addSpacing(6)
            self.req.addWidget(hint)

    def busy(self) -> bool:
        return bool(self.worker and self.worker.isRunning())

    def set_receptor(self, name):
        if self.busy():
            return
        self.name = name
        r = row_of(name)
        self.gene.setText(str(r["gene"]) if r is not None else (name or "No receptor selected"))
        self.meta.setText(f"Evidence report · {name}" if name else "")
        clear(self.chips)
        if r is not None and r["status"] == "predicted":
            self.chips.addWidget(family_chip(r["predicted_class"], self.pal))
            self.chips.addWidget(tier_chip(int(r["tier"]), self.pal))
        self._requirements(r)
        self._steps("idle")
        self.view.clear()
        self.body.setCurrentIndex(self.EMPTY)
        self.button.setText("Compose report")
        self.button.setEnabled(r is not None and r["status"] == "predicted")

    def compose(self):
        if not self.name or self.busy() or not self.button.isEnabled():
            return
        self.button.setEnabled(False)
        self.change.setEnabled(False)
        self.button.setText("Composing…")
        self._steps("active")
        self._pulse(True)
        self.progress.setVisible(True)
        self.body.setCurrentIndex(self.WORKING)
        self.worker = ReportWorker(self.name)
        self.worker.finished_ok.connect(self.ok)
        self.worker.failed.connect(self.fail)
        self.worker.finished.connect(self.reset)
        self.worker.start()

    def ok(self, md, actions):
        head, _, rest = md.partition("\n\n")
        self.src.setText(head.strip("*"))
        self.view.setMarkdown(rest or md)
        # markdown arrives without paragraph spacing; open it up so the sections read separately
        cur = QTextCursor(self.view.document())
        cur.select(QTextCursor.Document)
        fmt = QTextBlockFormat()
        fmt.setBottomMargin(8)
        fmt.setLineHeight(145, QTextBlockFormat.LineHeightTypes.ProportionalHeight.value)
        cur.mergeBlockFormat(fmt)
        ran = {ln.replace("ACTION:", "").strip() for ln in actions.splitlines()}
        for i, (_, agent, _) in enumerate(REPORT_STEPS):
            self._step(i, "done" if agent is None or agent in ran else "idle")
        self.body.setCurrentIndex(self.RESULT)

    def fail(self, message):
        self._steps("idle")
        self.err.setText(message)
        self.body.setCurrentIndex(self.ERROR)

    def _pulse(self, on):
        """While the agents run, the step pills breathe in a wave from left to right, so the wait reads
        as work in progress; they stop, at full strength, when the report or an error arrives."""
        import math
        if getattr(self, "_wave", None) is not None:
            self._wave.stop()
            self._wave = None
        for s in self.steps:
            s.setGraphicsEffect(None)
        if not on or reduced_motion():
            return
        effs = []
        for s in self.steps:
            e = QGraphicsOpacityEffect(s)
            s.setGraphicsEffect(e)
            effs.append(e)
        a = QVariantAnimation(self)
        a.setStartValue(0.0)
        a.setEndValue(1.0)
        a.setDuration(1400)
        a.setLoopCount(-1)
        a.valueChanged.connect(lambda v: [
            e.setOpacity(0.45 + 0.55 * (0.5 + 0.5 * math.cos(2 * math.pi * (float(v) - i * 0.18))))
            for i, e in enumerate(effs)])
        self._wave = a
        a.start()

    def reset(self):
        self._pulse(False)
        self.progress.setVisible(False)
        self.button.setEnabled(True)
        self.change.setEnabled(True)
        self.button.setText("Compose again" if self.body.currentIndex() == self.RESULT
                            else "Compose report")


# ── window ────────────────────────────────────────────────────────────────────

def ui_font() -> QFont:
    for name in ("Segoe UI Variable Text", "Segoe UI", "IBM Plex Sans", "Inter", "Helvetica Neue",
                 "Noto Sans"):
        if name in QFontDatabase.families():
            return QFont(name, 10)
    return QFont(QApplication.font().family(), 10)


def mono_font() -> QFont:
    for name in ("Cascadia Mono", "Consolas", "IBM Plex Mono", "Menlo", "DejaVu Sans Mono",
                 "Courier New"):
        if name in QFontDatabase.families():
            return QFont(name, 9)
    f = QFont()
    f.setStyleHint(QFont.Monospace)
    return f


def palette() -> dict:
    """System setting decides, AGENTGPCR_THEME overrides."""
    forced = os.environ.get("AGENTGPCR_THEME", "").lower()
    if forced in ("light", "dark"):
        return LIGHT if forced == "light" else DARK
    try:
        from PySide6.QtCore import Qt as _Qt
        return DARK if QGuiApplication.styleHints().colorScheme() == _Qt.ColorScheme.Dark else LIGHT
    except Exception:
        return LIGHT


def stylesheet(p: dict) -> str:
    return f"""
QMainWindow, QWidget#root {{ background: {p['paper']}; }}
QWidget#page {{ background: transparent; }}
QWidget {{ color: {p['ink']}; font-size: 13px; }}
QToolTip {{ background: {p['ink']}; color: {p['paper']}; border: none; padding: 6px 8px; }}

QFrame#sidebar {{ background: {p['panel']}; border: none; }}
QLabel#brand {{ font-size: 20px; font-weight: 800; }}
QLabel#brandsub {{ color: {p['ink2']}; font-size: 12px; }}
QLabel#side {{ color: {p['dim']}; font-size: 11px; font-weight: 700; }}
QComboBox#sidecombo {{ font-size: 14px; font-weight: 700; padding: 6px 30px 6px 10px; }}
QComboBox#sidecombo QLineEdit {{ background: transparent; border: none; padding: 0;
                                 font-size: 14px; font-weight: 700; }}
QPushButton#nav {{ text-align: left; padding: 9px 14px; border: none; border-radius: 8px;
                   background: transparent; color: {p['ink2']}; font-weight: 600; font-size: 14px; }}
QPushButton#nav:hover {{ background: {p['row']}; color: {p['ink']}; }}
QPushButton#nav:checked, QPushButton#nav:checked:hover {{ background: transparent; color: {p['accent']}; }}
QFrame#navpill {{ background: {p['paper']}; border: none; border-left: 3px solid {p['accent']};
                  border-radius: 8px; }}
QPushButton#ghost {{ text-align: left; padding: 7px 14px; border: 1px solid {p['rule']};
                     border-radius: 8px; background: transparent; color: {p['ink2']}; }}
QPushButton#ghost:hover {{ background: {p['row']}; color: {p['ink']}; }}

QLabel#pagetitle {{ font-size: 24px; font-weight: 800; }}
QLabel#pagesub {{ color: {p['ink2']}; font-size: 13px; }}

QFrame#card {{ background: {p['card']}; border: 1px solid {p['rule']}; border-radius: 12px; }}
QLabel#cardtitle {{ font-size: 15px; font-weight: 700; }}
QLabel#cardsub, QLabel#note {{ color: {p['ink2']}; }}
QLabel#eyebrow {{ color: {p['dim']}; font-size: 11px; font-weight: 700; }}
QLabel#kpi {{ font-size: 30px; font-weight: 800; color: {p['accent']}; }}
QLabel#gene {{ font-size: 26px; font-weight: 800; }}
QLabel#meta {{ color: {p['dim']}; }}
QLabel#big {{ font-size: 40px; font-weight: 800; }}
QLabel#bigdim {{ font-size: 26px; font-weight: 800; color: {p['ink2']}; }}
QLabel#mid {{ font-size: 19px; font-weight: 700; }}
QLabel#steptitle {{ font-weight: 700; }}
QLabel#stepnum {{ background: {p['accent']}; color: {p['onacc']}; border-radius: 14px;
                  font-weight: 800; }}
QLabel#agree {{ color: {p['ink']}; font-weight: 700; }}
QLabel#differ {{ color: {p['accent']}; font-weight: 700; }}
QLabel#rowgene {{ font-weight: 700; }}
QLabel#rowsub {{ color: {p['dim']}; font-size: 11px; }}

QLineEdit {{ background: {p['row2']}; border: 1px solid {p['rule']}; border-radius: 8px;
             padding: 7px 10px; selection-background-color: {p['accent']}; selection-color: {p['onacc']}; }}
QLineEdit:focus {{ border: 2px solid {p['accent']}; padding: 6px 9px; }}
QPushButton#seg {{ background: transparent; border: 1px solid {p['rule']}; border-radius: 13px;
                   padding: 4px 10px; color: {p['ink2']}; font-weight: 600; font-size: 12px; }}
QPushButton#seg:hover:!checked {{ background: {p['row2']}; color: {p['ink']}; }}
QPushButton#seg:checked {{ background: {p['accent']}; color: {p['onacc']}; border-color: {p['accent']}; }}
QPushButton#primary {{ background: {p['accent']}; color: {p['onacc']}; border: none;
                       border-radius: 8px; padding: 9px 18px; font-weight: 700; }}
QPushButton#primary:hover {{ background: {p['ink2']}; color: {p['paper']}; }}
QPushButton#primary:disabled {{ background: {p['track']}; color: {p['dim']}; }}
QPushButton#secondary {{ background: transparent; color: {p['ink']}; border: 1px solid {p['trule']};
                         border-radius: 8px; padding: 8px 16px; font-weight: 600; }}
QPushButton#secondary:hover {{ background: {p['row2']}; }}
QPushButton:focus {{ outline: none; }}
QPushButton#primary:focus, QPushButton#secondary:focus, QPushButton#nav:focus,
QPushButton#seg:focus, QPushButton#ghost:focus {{ border: 2px solid {p['ink']}; }}

QComboBox {{ background: {p['row2']}; color: {p['ink']}; border: 1px solid {p['rule']};
             border-radius: 8px; padding: 5px 30px 5px 10px; min-width: 90px; }}
QComboBox:hover {{ border-color: {p['trule']}; }}
QComboBox:focus, QComboBox:on {{ border: 1px solid {p['accent']}; }}
QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: center right; width: 28px;
             border: none; background: transparent; }}
QComboBox::down-arrow {{ image: url("{chevron(p['ink2'])}"); width: 12px; height: 12px; }}
QComboBox::down-arrow:on {{ image: url("{chevron(p['accent'])}"); }}
QListView {{ background: {p['row2']}; color: {p['ink']}; border: 1px solid {p['rule']}; outline: none;
             selection-background-color: {p['accent']}; selection-color: {p['onacc']}; }}
QComboBox QAbstractItemView {{ background: {p['row2']}; color: {p['ink']};
             selection-background-color: {p['accent']}; selection-color: {p['onacc']};
             border: 1px solid {p['rule']}; outline: none; }}
QCheckBox {{ color: {p['ink2']}; spacing: 8px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid {p['trule']};
             border-radius: 4px; background: {p['row2']}; }}
QCheckBox::indicator:checked {{ background: {p['accent']}; border-color: {p['accent']}; }}

QListWidget#rlist {{ background: transparent; border: none; outline: none; }}
QListWidget#rlist::item {{ border-radius: 8px; margin: 1px 0; }}
QListWidget#rlist::item:hover {{ background: {p['row2']}; }}
QListWidget#rlist::item:selected {{ background: {p['panel']}; }}

QHeaderView::section {{ background: {p['panel']}; color: {p['ink']}; font-weight: 700;
             padding: 8px 10px; border: none; }}
QTableWidget {{ background: {p['row2']}; alternate-background-color: {p['alt']};
             border: 1px solid {p['rule']}; border-radius: 8px; gridline-color: {p['rule']};
             selection-background-color: {p['panel']}; selection-color: {p['ink']}; }}
QTableWidget::item {{ padding: 4px 10px; }}

QTextBrowser {{ background: transparent; color: {p['ink']}; border: none; }}
QProgressBar {{ background: {p['track']}; border: none; border-radius: 2px; }}
QProgressBar::chunk {{ background: {p['accent']}; border-radius: 2px; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {p['rule']}; border-radius: 4px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: {p['trule']}; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {p['rule']}; border-radius: 4px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
"""


PAGES = [
    ("Overview", "What the pipeline predicts for the Class A orphan receptors, and how far to trust it."),
    ("Receptors", "Pick an orphan receptor to see its predicted G protein family and the evidence "
                  "behind it."),
    ("Rankings", "Which orphan receptors are the strongest candidates for a given G protein family?"),
    ("Method", "How the representation and the models were chosen."),
    ("Validation", "How the predictions hold up against experiments never used in development."),
    ("Report", "A plain-language evidence summary for the selected receptor, written by a language "
               "model from the computed numbers."),
    ("Data", "The full prediction record for the selected receptor."),
]
_WINDOWS = []                     # keeps the window alive across a theme switch


class Window(QMainWindow):
    def __init__(self, pal, state=None):
        super().__init__()
        self.pal = pal
        self.name = ""
        self.setWindowTitle(APP_NAME)
        self.resize(1280, 820)
        self.setMinimumSize(1080, 680)

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # sidebar
        side = QFrame()
        side.setObjectName("sidebar")
        side.setFixedWidth(232)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(16, 22, 16, 18)
        sl.setSpacing(4)
        sl.addWidget(label(APP_NAME, "brand"))
        sl.addWidget(label(STRAPLINE, "brandsub"))
        sl.addSpacing(22)
        # The current page is marked by one pill that slides behind the buttons, so the eye follows
        # the move from page to page rather than seeing one highlight vanish and another appear.
        self.pill = QFrame(side)
        self.pill.setObjectName("navpill")
        self.pill.lower()
        self.nav = QButtonGroup(self)
        for i, (t, _) in enumerate(PAGES):
            b = button(t, "nav")
            b.setCheckable(True)
            self.nav.addButton(b, i)
            sl.addWidget(b)
        sl.addStretch(1)
        sl.addWidget(label("SELECTED RECEPTOR", "side"))
        sl.addSpacing(2)
        # A second way to choose the one selected receptor: pick from the list or type to filter. It
        # drives the Receptors list, so every page follows the same choice.
        self.side_combo = QComboBox()
        self.side_combo.setObjectName("sidecombo")
        self.side_combo.setEditable(True)
        self.side_combo.setInsertPolicy(QComboBox.NoInsert)
        self.side_combo.setMaxVisibleItems(16)
        self.side_combo.setCursor(Qt.PointingHandCursor)
        self.side_combo.setToolTip("Choose a receptor, or type part of its name")
        for n in NAMES:
            r = row_of(n)
            self.side_combo.addItem(str(r["gene"]) if r is not None else n, n)
        comp = self.side_combo.completer()
        comp.setFilterMode(Qt.MatchContains)
        comp.setCaseSensitivity(Qt.CaseInsensitive)
        comp.setCompletionMode(QCompleter.PopupCompletion)
        # A pick from the completer's popup only rewrites the text, not the combo's index, so it is
        # turned into a selection here; otherwise the box would name one receptor and the pages another.
        comp.activated[str].connect(self._side_text)
        self.side_combo.currentIndexChanged.connect(self._side_pick)
        self.side_combo.lineEdit().editingFinished.connect(self._side_restore)
        sl.addWidget(self.side_combo)
        sl.addSpacing(4)
        self.side_chip = QHBoxLayout()
        self.side_chip.setSpacing(6)
        sl.addLayout(self.side_chip)
        sl.addSpacing(14)
        theme = button("Switch to dark theme" if pal is LIGHT else "Switch to light theme", "ghost")
        theme.clicked.connect(self.toggle_theme)
        sl.addWidget(theme)
        sl.addSpacing(8)
        sl.addWidget(label("Displays the pipeline's outputs; computes nothing of its own.",
                           "rowsub", wrap=True))
        outer.addWidget(side)

        # main area
        main = QWidget()
        ml = QVBoxLayout(main)
        ml.setContentsMargins(28, 24, 16, 16)
        ml.setSpacing(4)
        self.title = label("", "pagetitle")
        self.sub = label("", "pagesub", wrap=True)
        ml.addWidget(self.title)
        ml.addWidget(self.sub)
        ml.addSpacing(16)
        self.stack = QStackedWidget()
        ml.addWidget(self.stack, 1)
        outer.addWidget(main, 1)

        self.overview = OverviewPage(pal)
        self.receptors = ReceptorsPage(pal)
        self.rankings = RankingsPage(pal)
        self.report = ReportPage(pal)
        self.data = DataPage(pal)
        for w in (self.overview, self.receptors, self.rankings, MethodPage(pal), ValidationPage(pal),
                  self.report, self.data):
            self.stack.addWidget(w)

        self.nav.idClicked.connect(self.go)
        self.overview.browse.connect(lambda: self.go(1))
        # One receptor is selected for the whole window: the Report and Data pages follow the choice
        # made on the Receptors page rather than offering a second, disagreeing selector.
        self.receptors.list.selected.connect(self.select)
        self.receptors.detail.want_report.connect(self._report_now)
        self.receptors.detail.want_data.connect(lambda: self.go(6))
        self.rankings.open_receptor.connect(self._open)
        self.report.change_receptor.connect(lambda: self.go(1))

        state = state or {}
        first = state.get("name") or (NAMES[0] if NAMES else "")
        if first:
            self.receptors.list.select(first)
        self.go(state.get("page", 0))
        root.setFocusPolicy(Qt.ClickFocus)    # no control starts with a focus ring
        root.setFocus()

    def go(self, i):
        changed = i != self.stack.currentIndex()
        self.nav.button(i).setChecked(True)
        self.stack.setCurrentIndex(i)
        self.title.setText(PAGES[i][0])
        self.sub.setText(PAGES[i][1])
        self._move_pill(animate=True)
        if changed:
            fade_in(self.stack.currentWidget())

    def _move_pill(self, animate):
        b = self.nav.checkedButton()
        if b is None or not b.isVisible():
            return
        target = b.geometry()
        self.pill.show()
        if animate and not reduced_motion() and self.pill.geometry().height() > 0:
            a = QPropertyAnimation(self.pill, b"geometry", self.pill)
            a.setDuration(MOTION["base"])
            a.setStartValue(self.pill.geometry())
            a.setEndValue(target)
            a.setEasingCurve(QEasingCurve.OutCubic)
            a.start(QAbstractAnimation.DeleteWhenStopped)
        else:
            self.pill.setGeometry(target)

    def showEvent(self, e):
        super().showEvent(e)
        QTimer.singleShot(0, lambda: self._move_pill(animate=False))     # once the layout has settled

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._move_pill(animate=False)

    def select(self, name):
        self.name = name
        self.receptors.detail.show_receptor(name)
        fade_in(self.receptors.detail, rise=0, ms=MOTION["fast"])
        self.report.set_receptor(name)
        self.data.show_receptor(name)
        r = row_of(name)
        self.side_combo.blockSignals(True)          # mirror the choice without choosing again
        self.side_combo.setCurrentIndex(self.side_combo.findData(name))
        self.side_combo.blockSignals(False)
        clear(self.side_chip)
        if r is not None and r["status"] == "predicted":
            # The same convention as the list rows: the conformal set, then the tier. The badge used
            # to show top-1, which is the one output that cannot name G12/13.
            cand = [c for c in GPROTEIN_CLASSES if c in str(r.get("family_candidates") or "")]
            cset = conformal_members(r["conformal_set"])
            tip = (f"Conformal set (90%): {', '.join(cset) or 'empty'}\n"
                   f"Flagged families: {', '.join(cand) or 'none above threshold'}\n"
                   f"Top-1 (a convenience): {r['predicted_class']}")
            for c in (cset[:2] or [r["predicted_class"]]):
                ch = family_chip(c, self.pal)
                ch.setToolTip(tip)
                self.side_chip.addWidget(ch)
            t = int(r["tier"])
            self.side_chip.addWidget(label(f"Tier {t} · {TIER_SHORT[t]}", "rowsub",
                                           tip=f"Tier {t}: {TIERS[t]}"))
        elif r is not None:
            self.side_chip.addWidget(label("not predictable", "rowsub"))
        self.side_chip.addStretch(1)

    def _side_pick(self, i):
        name = self.side_combo.itemData(i)
        if name and name != self.name:
            self.receptors.list.select(name)

    def _side_text(self, text):
        i = self.side_combo.findText(text, Qt.MatchFixedString)
        if i >= 0:
            self._side_pick(i)

    def _side_restore(self):
        """On Enter or leaving the box: text that names a receptor selects it (Enter in the completer
        popup arrives here before the completer reports its pick); any other text is put back to the
        current selection."""
        j = self.side_combo.findText(self.side_combo.currentText().strip(), Qt.MatchFixedString)
        if j >= 0:
            self._side_pick(j)
            return
        i = self.side_combo.findData(self.name)
        if i >= 0 and self.side_combo.currentText() != self.side_combo.itemText(i):
            self.side_combo.blockSignals(True)
            self.side_combo.setCurrentIndex(i)
            self.side_combo.setEditText(self.side_combo.itemText(i))
            self.side_combo.blockSignals(False)

    def _open(self, name):
        self.receptors.list.select(name)
        self.go(1)

    def _report_now(self):
        self.go(5)
        self.report.compose()

    def toggle_theme(self):
        if self.report.busy():          # a running report thread must not lose its window
            return
        pal = DARK if self.pal is LIGHT else LIGHT
        QApplication.instance().setStyleSheet(stylesheet(pal))
        w = Window(pal, {"name": self.name, "page": self.stack.currentIndex()})
        w.setGeometry(self.geometry())
        w.show()
        _WINDOWS.append(w)
        self.close()
        if self in _WINDOWS:
            _WINDOWS.remove(self)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setFont(ui_font())
    pal = palette()
    app.setStyleSheet(stylesheet(pal))
    if PRED is None:
        print("outputs/orphan_predictions.csv not found — run `python predict_orphans.py` first.")
    w = Window(pal)
    w.show()
    _WINDOWS.append(w)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
