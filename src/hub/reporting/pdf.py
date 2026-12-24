"""The two-page executive brief, rendered with ReportLab.

One layout, two producers: the reference retailer's brief (built from ``reports/*.json``) and
a client brief (built from ``hub.onboarding.analyse`` on an uploaded export). Both carry a
version stamp and a data-as-of date on every page, because a PDF outlives the context it was
generated in and gets forwarded to people who never saw the dashboard.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

INK = colors.HexColor("#14213d")
ACCENT = colors.HexColor("#2a9d8f")
MUTED = colors.HexColor("#5c6475")
RULE = colors.HexColor("#e3e6ec")
TILE = colors.HexColor("#f4f6f9")

PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN = 16 * mm
CONTENT_WIDTH = PAGE_WIDTH - 2 * MARGIN


@dataclass
class Kpi:
    label: str
    value: str
    note: str = ""


@dataclass
class ReportContext:
    title: str
    subtitle: str
    data_as_of: str
    version: str
    kpis: list[Kpi]
    insights: list[str]
    actions: list[str]
    table: pd.DataFrame | None = None
    table_title: str = ""
    images: list[tuple[Path, str]] = field(default_factory=list)
    methodology: str = ""
    assumptions: dict[str, str] = field(default_factory=dict)


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("title", parent=base["Title"], fontName="Helvetica-Bold",
                                fontSize=20, leading=24, textColor=INK, alignment=TA_LEFT,
                                spaceAfter=2),
        "subtitle": ParagraphStyle("subtitle", parent=base["Normal"], fontSize=9.5,
                                   textColor=MUTED, spaceAfter=10),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName="Helvetica-Bold",
                             fontSize=12, leading=15, textColor=INK, spaceBefore=8, spaceAfter=4),
        "body": ParagraphStyle("body", parent=base["Normal"], fontSize=9.2, leading=12.6,
                               textColor=INK),
        "bullet": ParagraphStyle("bullet", parent=base["Normal"], fontSize=9.2, leading=12.6,
                                 textColor=INK, leftIndent=10, bulletIndent=0, spaceAfter=3),
        "kpi_value": ParagraphStyle("kpi_value", parent=base["Normal"], fontName="Helvetica-Bold",
                                    fontSize=15, leading=18, textColor=INK),
        "kpi_label": ParagraphStyle("kpi_label", parent=base["Normal"], fontSize=7.6,
                                    leading=9.5, textColor=MUTED),
        "small": ParagraphStyle("small", parent=base["Normal"], fontSize=7.4, leading=9.6,
                                textColor=MUTED),
        "caption": ParagraphStyle("caption", parent=base["Normal"], fontSize=7.6, leading=9.6,
                                  textColor=MUTED, spaceAfter=6),
    }  # fmt: skip


def _text(value: object) -> str:
    """Plain text for a ReportLab Paragraph, which parses its input as markup.

    Store names, segment labels and warnings can come from a client's own file; a name such as
    "Tom & Jerry's <b>Shop" would otherwise break the PDF or change its formatting.
    """
    return escape(str(value))


def _kpi_row(kpis: list[Kpi], styles: dict[str, ParagraphStyle]) -> Table:
    cells = [
        [
            Paragraph(_text(kpi.value), styles["kpi_value"]),
            Paragraph(_text(kpi.label.upper()), styles["kpi_label"]),
            Paragraph(_text(kpi.note), styles["small"]),
        ]
        for kpi in kpis
    ]
    width = CONTENT_WIDTH / len(kpis)
    table = Table([cells], colWidths=[width] * len(kpis))
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), TILE),
                ("LINEABOVE", (0, 0), (-1, 0), 2, ACCENT),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LINEAFTER", (0, 0), (-2, -1), 4, colors.white),
            ]
        )
    )
    return table


def _data_table(frame: pd.DataFrame, styles: dict[str, ParagraphStyle]) -> Table:
    header = [Paragraph(f"<b>{_text(column)}</b>", styles["small"]) for column in frame.columns]
    rows = [[Paragraph(_text(value), styles["small"]) for value in row] for row in frame.to_numpy()]
    first = CONTENT_WIDTH * 0.24
    rest = (CONTENT_WIDTH - first) / max(len(frame.columns) - 1, 1)
    table = Table(
        [header, *rows], colWidths=[first] + [rest] * (len(frame.columns) - 1), repeatRows=1
    )
    table.setStyle(
        TableStyle(
            [
                ("LINEBELOW", (0, 0), (-1, 0), 1, INK),
                ("LINEBELOW", (0, 1), (-1, -1), 0.4, RULE),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return table


def _image(path: Path, width: float, max_height: float) -> Image:
    image = Image(str(path))
    ratio = image.imageHeight / image.imageWidth
    height = min(width * ratio, max_height)
    image.drawWidth, image.drawHeight = height / ratio, height
    return image


def build_pdf(context: ReportContext, path: Path) -> Path:
    styles = _styles()
    path.parent.mkdir(parents=True, exist_ok=True)

    def frame_page(canvas, document) -> None:  # noqa: ANN001 - ReportLab callback signature
        canvas.saveState()
        canvas.setFillColor(INK)
        canvas.rect(0, PAGE_HEIGHT - 7 * mm, PAGE_WIDTH, 7 * mm, stroke=0, fill=1)
        canvas.setFillColor(ACCENT)
        canvas.rect(0, PAGE_HEIGHT - 7 * mm, 42 * mm, 7 * mm, stroke=0, fill=1)
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 8)
        canvas.drawString(MARGIN, PAGE_HEIGHT - 4.8 * mm, "INTELLIGENCE HUB")
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(MUTED)
        canvas.drawString(
            MARGIN, 9 * mm, f"Data as of {context.data_as_of}  ·  Model {context.version}"
        )
        canvas.drawRightString(PAGE_WIDTH - MARGIN, 9 * mm, f"Page {document.page}")
        canvas.restoreState()

    document = SimpleDocTemplate(
        str(path), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=14 * mm, bottomMargin=16 * mm, title=_text(context.title),
        author="E-Commerce Intelligence Hub",
    )  # fmt: skip
    story = [
        Paragraph(_text(context.title), styles["title"]),
        Paragraph(_text(context.subtitle), styles["subtitle"]),
        _kpi_row(context.kpis, styles),
        Spacer(1, 6 * mm),
        Paragraph("What the data says", styles["h2"]),
        *[Paragraph(_text(text), styles["bullet"], bulletText="•") for text in context.insights],
    ]
    if context.images:
        image_path, caption = context.images[0]
        story += [
            Spacer(1, 3 * mm),
            KeepTogether(
                [
                    _image(image_path, CONTENT_WIDTH, 78 * mm),
                    Paragraph(_text(caption), styles["caption"]),
                ]
            ),
        ]
    story.append(PageBreak())
    story += [
        Paragraph("Recommended actions", styles["h2"]),
        *[
            Paragraph(_text(text), styles["bullet"], bulletText=f"{n}.")
            for n, text in enumerate(context.actions, 1)
        ],
    ]
    if context.table is not None and not context.table.empty:
        story += [
            Paragraph(_text(context.table_title), styles["h2"]),
            _data_table(context.table, styles),
        ]
    for image_path, caption in context.images[1:3]:
        story += [
            Spacer(1, 3 * mm),
            KeepTogether(
                [
                    _image(image_path, CONTENT_WIDTH * 0.82, 62 * mm),
                    Paragraph(_text(caption), styles["caption"]),
                ]
            ),
        ]
    if context.assumptions:
        listed = "; ".join(f"{key}: {value}" for key, value in context.assumptions.items())
        story += [
            Paragraph("Assumptions", styles["h2"]),
            Paragraph(_text(listed), styles["small"]),
        ]
    if context.methodology:
        story += [
            Paragraph("How these numbers were made", styles["h2"]),
            Paragraph(_text(context.methodology), styles["small"]),
        ]
    document.build(story, onFirstPage=frame_page, onLaterPages=frame_page)
    return path
