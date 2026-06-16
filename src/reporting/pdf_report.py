"""Generate a PDF evaluation report with ReportLab.

Produces a clean, printable summary: run metadata, headline highlights, a model
leaderboard, a per-category breakdown and a short metric glossary. Available
both as a file (:func:`build_pdf_report`) and as in-memory bytes
(:func:`build_pdf_bytes`) for Streamlit download buttons.
"""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import List, Optional

from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .. import config
from ..schemas import EvaluationResult, ModelSummary
from ..utils import safe_mean

logger = config.get_logger(__name__)

ACCENT = HexColor("#F59E0B")
DARK = HexColor("#0D1117")
LIGHT_ROW = HexColor("#F3F4F6")


def _fmt(value: Optional[float], decimals: int = 3) -> str:
    """Format a metric value, using an em dash for missing values."""
    if value is None or not isinstance(value, (int, float)):
        return "—"
    return f"{value:.{decimals}f}"


def _highlights(summaries: List[ModelSummary]) -> List[str]:
    """Compute headline one-liners (best overall, fastest, most faithful)."""
    lines: List[str] = []
    scored = [s for s in summaries if s.avg_overall_score is not None]
    if scored:
        best = max(scored, key=lambda s: s.avg_overall_score or 0.0)
        lines.append(
            f"Best overall: <b>{best.model_name}</b> "
            f"(score {_fmt(best.avg_overall_score)})"
        )
    timed = [s for s in summaries if s.avg_latency is not None]
    if timed:
        fastest = min(timed, key=lambda s: s.avg_latency or 9e9)
        lines.append(
            f"Fastest: <b>{fastest.model_name}</b> "
            f"({_fmt(fastest.avg_latency, 2)}s avg latency)"
        )
    faithful = [s for s in summaries if s.avg_faithfulness is not None]
    if faithful:
        best_faith = max(faithful, key=lambda s: s.avg_faithfulness or 0.0)
        lines.append(
            f"Most faithful: <b>{best_faith.model_name}</b> "
            f"({_fmt(best_faith.avg_faithfulness)})"
        )
    return lines or ["No scored results available."]


def _leaderboard_table(summaries: List[ModelSummary]) -> Table:
    header = [
        "Rank",
        "Model",
        "Overall",
        "Faithful.",
        "Relevancy",
        "Instr.",
        "Latency(s)",
    ]
    ordered = sorted(summaries, key=lambda s: (s.overall_rank or 9999))
    data = [header]
    for s in ordered:
        data.append(
            [
                str(s.overall_rank or "—"),
                s.model_name,
                _fmt(s.avg_overall_score),
                _fmt(s.avg_faithfulness),
                _fmt(s.avg_relevancy),
                _fmt(s.avg_instruction_following),
                _fmt(s.avg_latency, 2),
            ]
        )
    table = Table(data, hAlign="LEFT", repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("ALIGN", (2, 1), (-1, -1), "CENTER"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_ROW]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def _category_table(result: EvaluationResult) -> Optional[Table]:
    """Build a model x category average-overall-score matrix, if categories vary."""
    categories = sorted({qr.category for qr in result.question_results if qr.category})
    models = sorted({qr.model_name for qr in result.question_results})
    if len(categories) < 2 or not models:
        return None

    header = ["Model"] + [c.title() for c in categories]
    data = [header]
    for model in models:
        row = [model]
        for category in categories:
            scores = [
                qr.overall_score
                for qr in result.question_results
                if qr.model_name == model
                and qr.category == category
                and qr.overall_score is not None
            ]
            row.append(_fmt(safe_mean(scores)))
        data.append(row)

    table = Table(data, hAlign="LEFT", repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), DARK),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_ROW]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def _build_story(result: EvaluationResult) -> list:
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleAmber",
        parent=styles["Title"],
        textColor=DARK,
        fontSize=22,
        spaceAfter=4,
    )
    h2 = ParagraphStyle(
        "H2Amber", parent=styles["Heading2"], textColor=HexColor("#B45309")
    )
    body = styles["BodyText"]

    run = result.run
    story: list = [
        Paragraph("LLM Evaluation Report", title_style),
        Paragraph(
            f"Dataset: <b>{run.dataset_name}</b> &nbsp;|&nbsp; "
            f"Questions: <b>{run.num_questions}</b> &nbsp;|&nbsp; "
            f"Models: <b>{len(run.models_evaluated)}</b>",
            body,
        ),
        Paragraph(
            f"Run #{run.id if run.id is not None else '-'} &nbsp;|&nbsp; "
            f"{run.timestamp} &nbsp;|&nbsp; "
            f"Consistency test: {'on' if run.consistency_enabled else 'off'}",
            body,
        ),
        Spacer(1, 0.4 * cm),
        Paragraph("Highlights", h2),
    ]
    for line in _highlights(result.model_summaries):
        story.append(Paragraph(f"• {line}", body))

    story += [Spacer(1, 0.4 * cm), Paragraph("Model Leaderboard", h2)]
    story.append(_leaderboard_table(result.model_summaries))

    category_table = _category_table(result)
    if category_table is not None:
        story += [
            Spacer(1, 0.4 * cm),
            Paragraph("Average Overall Score by Category", h2),
            category_table,
        ]

    story += [
        Spacer(1, 0.4 * cm),
        Paragraph("Metric Glossary", h2),
        Paragraph(
            "<b>Faithfulness / Relevancy / Context Precision</b> (RAGAS): how "
            "grounded, on-topic and well-supported the answer is. "
            "<b>Instruction Following</b>: regex + LLM-as-judge format adherence. "
            "<b>Length</b>: penalises too-short/too-long answers. "
            "<b>Consistency</b>: stability across repeated generations. "
            "<b>Overall</b>: weighted mean of the quality metrics. "
            "<b>Latency</b>: seconds per response.",
            body,
        ),
        Spacer(1, 0.6 * cm),
        Paragraph(
            f"<font size=8 color='#6B7280'>Generated by LLM Evaluation Pipeline "
            f"on {datetime.now().strftime('%Y-%m-%d %H:%M')}.</font>",
            body,
        ),
    ]
    return story


def build_pdf_report(
    result: EvaluationResult, path: Optional[Path] = None
) -> Path:
    """Render the report to a PDF file and return its path."""
    if path is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_part = f"run{result.run.id}_" if result.run.id is not None else ""
        path = config.RESULTS_DIR / f"{run_part}report_{stamp}.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        title="LLM Evaluation Report",
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )
    doc.build(_build_story(result))
    logger.info("Wrote PDF report: %s", path)
    return path


def build_pdf_bytes(result: EvaluationResult) -> bytes:
    """Render the report to in-memory PDF bytes (for download buttons)."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        title="LLM Evaluation Report",
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )
    doc.build(_build_story(result))
    return buffer.getvalue()
