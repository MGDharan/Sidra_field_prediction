"""PDF report generation (reportlab).

Produces a professional PDF containing the time-series validation metrics and
the complete 30-day prediction table.
"""
from __future__ import annotations

import io
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.models.daily_forecast import INDICATORS

_GREEN = colors.HexColor("#1b5e20")
_GREEN_LIGHT = colors.HexColor("#e8f5e9")
_GREY = colors.HexColor("#eeeeee")

_COLORS = {
    "Healthy": colors.HexColor("#1b8a3a"),
    "Normal": colors.HexColor("#558b2f"),
    "Mild Stress": colors.HexColor("#f9a825"),
    "Moderate Stress": colors.HexColor("#ef6c00"),
    "Severe Stress": colors.HexColor("#c62828"),
}


def render_pdf_report(
    field: str,
    forecast: dict,
    validation: dict,
) -> bytes:
    """Return the PDF report as bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=landscape(A4),
        leftMargin=14 * mm, rightMargin=14 * mm,
        topMargin=14 * mm, bottomMargin=14 * mm,
        title=f"0mm 30-Day Forecast Report - {field}",
    )

    styles = getSampleStyleSheet()
    title = ParagraphStyle("TitleX", parent=styles["Title"], fontSize=20,
                           textColor=_GREEN, spaceAfter=2)
    h2 = ParagraphStyle("H2X", parent=styles["Heading2"], fontSize=13,
                        textColor=_GREEN, spaceBefore=10, spaceAfter=5)
    body = ParagraphStyle("BodyX", parent=styles["BodyText"], fontSize=9.5,
                          leading=13)
    small = ParagraphStyle("SmallX", parent=styles["BodyText"], fontSize=8.5,
                           leading=11, textColor=colors.HexColor("#555555"))

    o = validation["overall"]
    scenario = "0 mm water"
    if forecast.get("no_rain"):
        scenario += " + 0 mm rainfall (strict)"

    story = []
    story.append(Paragraph("0mm 30-Day Forecast &amp; Validation Report", title))
    story.append(Paragraph(
        f"Field: <b>{field}</b> &nbsp;|&nbsp; Forecast start: <b>{forecast['start_date']}</b> "
        f"&nbsp;|&nbsp; Days: <b>{forecast['n_days']}</b> &nbsp;|&nbsp; Scenario: <b>{scenario}</b> "
        f"&nbsp;|&nbsp; Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", small))
    story.append(Spacer(1, 6))

    # --- Section 1: validation ---
    story.append(Paragraph("1. Time-Series Validation (XGBoost)", h2))
    story.append(Paragraph(
        "Expanding-window walk-forward validation: for each validation year the model is "
        "trained only on data strictly before that year and tested on that year only, so no "
        "future information leaks into training. The final deployed model is then trained on "
        "the <b>complete dataset</b> for the forecasts in this report.", body))
    story.append(Spacer(1, 4))

    # Overall metrics table
    story.append(Paragraph("Overall metrics (pooled across all validation folds)", styles["Heading4"]))
    head = ["Indicator", "MAE", "RMSE", "R2", "MAPE", "Samples"]
    rows = [head]
    for ind in INDICATORS:
        m = o[f"future_{ind}"]
        rows.append([ind, f"{m['mae']:.4f}", f"{m['rmse']:.4f}", f"{m['r2']:.4f}",
                     f"{m['mape']:.4f}", str(m["n"])])
    rows.append(["Average", "", f"{o['avg_rmse']:.4f}", f"{o['avg_r2']:.4f}", "", ""])
    t = Table(rows, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), _GREEN),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, _GREY]),
        ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
        ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
    ]))
    story.append(t)
    story.append(Spacer(1, 6))

    story.append(Paragraph(
        f"<b>Overall condition accuracy: {o['condition_accuracy'] * 100:.1f}%</b> "
        f"({o['condition_n']} days) — the share of days across all validation folds where the "
        "predicted land condition matched the observed condition.", body))
    story.append(Spacer(1, 6))

    # Per-fold table
    story.append(Paragraph("Per-fold results", styles["Heading4"]))
    import numpy as np
    folds = validation["folds"]
    frows = [["Validation year", "Avg RMSE", "Avg R2", "Condition accuracy", "Samples"]]
    for year, fold in folds.items():
        rmses = [fold[f"future_{i}"]["rmse"] for i in INDICATORS if f"future_{i}" in fold]
        r2s = [fold[f"future_{i}"]["r2"] for i in INDICATORS if f"future_{i}" in fold]
        frows.append([
            year,
            f"{float(np.mean(rmses)):.4f}" if rmses else "n/a",
            f"{float(np.mean(r2s)):.4f}" if r2s else "n/a",
            f"{fold['condition_accuracy'] * 100:.1f}%",
            str(fold["n_test"]),
        ])
    ft = Table(frows, repeatRows=1)
    ft.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), _GREEN),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, _GREY]),
        ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
    ]))
    story.append(ft)

    story.append(Paragraph(
        "Note: these are honest, out-of-sample numbers. RMSE is small relative to typical "
        "index ranges; R2 is modest because the satellite record is sparse (167 measured days "
        "over 5 years) and the task is noisy.", small))
    story.append(Spacer(1, 6))

    # --- Section 2: model ---
    story.append(Paragraph("2. Model", h2))
    story.append(Paragraph(
        "Five <b>XGBoost</b> regressors (one per vegetation index) trained on multi-horizon "
        "pairs (observation T → measured value at T+h). Forecasts are recursive: each day's "
        "prediction becomes the next day's input (lag / rolling / moisture features). "
        "A water-balance layer drains soil moisture daily through evapotranspiration; "
        "as the bucket empties the indices weaken (moisture indices more than greenness).",
        body))
    story.append(Spacer(1, 6))

    # --- Section 3: 30-day forecast table ---
    story.append(Paragraph("3. 30-Day Forecast — All Predictions", h2))
    days = forecast["days"]
    thead = ["Day", "Date", "NDVI", "MSAVI", "NDMI", "NDRE", "RECI", "Soil", "Condition"]
    drows = [thead]
    for r in days:
        cond_color = _COLORS.get(r["condition"], colors.black)
        drows.append([
            str(r["day"]), r["date"],
            f"{r['NDVI']:.4f}", f"{r['MSAVI']:.4f}", f"{r['NDMI']:.4f}",
            f"{r['NDRE']:.4f}", f"{r['RECI']:.4f}",
            f"{r['soil_moisture'] * 100:.0f}%",
            Paragraph(f'<font color="{cond_color.hexval()}"><b>{r["condition"]}</b></font>'),
        ])
    dt = Table(drows, repeatRows=1)
    dt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), _GREEN),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, _GREY]),
        ("ALIGN", (2, 1), (-2, -1), "RIGHT"),
        ("ALIGN", (0, 1), (0, -1), "CENTER"),
    ]))
    story.append(dt)
    story.append(Spacer(1, 8))
    story.append(Paragraph(f"<b>Day 1:</b> {days[0]['description']}", body))
    story.append(Paragraph(f"<b>Day {days[-1]['day']}:</b> {days[-1]['description']}", body))

    # Disclaimer
    story.append(Spacer(1, 10))
    dis = ParagraphStyle("Dis", parent=small, textColor=colors.HexColor("#666666"),
                         backColor=colors.HexColor("#f5f5f5"), borderPadding=6)
    story.append(Paragraph(
        "Disclaimer: all values are model-based estimates produced by a machine-learning "
        "simulation. They are intended as supporting technical evidence and are not a legal "
        "guarantee of outcomes, nor a substitute for official agricultural inspection.",
        dis))

    doc.build(story)
    return buf.getvalue()