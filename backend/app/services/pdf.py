"""Prescription PDF (ReportLab Platypus). The AI section is visually separate and labelled."""

from __future__ import annotations

from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.config import get_settings

INK = colors.HexColor("#1d1d1b")
MUTED = colors.HexColor("#6f6b63")
RULE = colors.HexColor("#d9d4ca")
ACCENT = colors.HexColor("#b4432b")


def render(rx: dict, patient: dict, doctor: dict, appt: dict) -> bytes:
    s = get_settings()
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                            bottomMargin=16 * mm, title=f"Prescription {rx['code']}", author=doctor["full_name"])
    ss = getSampleStyleSheet()
    h = ParagraphStyle("h", parent=ss["Title"], fontName="Times-Bold", fontSize=20, textColor=INK, alignment=0,
                       spaceAfter=2)
    small = ParagraphStyle("s", parent=ss["Normal"], fontSize=8.5, textColor=MUTED, leading=11)
    body = ParagraphStyle("b", parent=ss["Normal"], fontSize=10, textColor=INK, leading=14)
    label = ParagraphStyle("l", parent=small, fontName="Helvetica-Bold", textColor=MUTED, spaceBefore=8,
                           spaceAfter=2)
    e = lambda v: escape(str(v or ""))  # noqa: E731

    story = [Paragraph(e(s.clinic_name), h), Paragraph(e(s.clinic_address), small), Spacer(1, 4),
             HRFlowable(width="100%", color=INK, thickness=1.2), Spacer(1, 6)]
    meta = [
        [Paragraph(f"<b>Patient</b><br/>{e(patient['full_name'])} · {patient['sex']} · "
                   f"{rx['patient_age']} y<br/>{e(patient['code'])}", body),
         Paragraph(f"<b>Prescription</b><br/>{e(rx['code'])}<br/>{rx['created_local']}", body),
         Paragraph(f"<b>Doctor</b><br/>{e(doctor['full_name'])}<br/>{e(doctor.get('specialty') or '')}", body)],
    ]
    t = Table(meta, colWidths=[62 * mm, 50 * mm, 62 * mm])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    story += [t, Spacer(1, 8)]

    story += [Paragraph("DIAGNOSIS", label), Paragraph(e(rx["diagnosis"]), body)]
    story += [Paragraph("MEDICATIONS", label)]
    if rx["medications"]:
        rows = [["Medicine", "Dose", "Frequency", "Duration", "Notes"]]
        rows += [[Paragraph(e(m["name"]), body), e(m.get("dose")), e(m.get("frequency")), e(m.get("duration")),
                  Paragraph(e(m.get("notes")), small)] for m in rx["medications"]]
        mt = Table(rows, colWidths=[50 * mm, 25 * mm, 32 * mm, 25 * mm, 42 * mm], repeatRows=1)
        mt.setStyle(TableStyle([
            ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.5), ("TEXTCOLOR", (0, 0), (-1, 0), MUTED),
            ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK), ("LINEBELOW", (0, 1), (-1, -1), 0.4, RULE),
            ("FONTSIZE", (0, 1), (-1, -1), 9.5), ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 2), ("TOPPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(mt)
    else:
        story.append(Paragraph("None", body))
    if rx.get("advice"):
        story += [Paragraph("ADVICE", label), Paragraph(e(rx["advice"]).replace("\n", "<br/>"), body)]
    if rx.get("follow_up_days"):
        story += [Paragraph("FOLLOW-UP", label), Paragraph(f"In {rx['follow_up_days']} days", body)]

    story += [Spacer(1, 22), HRFlowable(width=60 * mm, color=INK, thickness=0.6, hAlign="RIGHT"),
              Paragraph(f"{e(doctor['full_name'])}", ParagraphStyle("sig", parent=small, alignment=2))]

    ai = (appt.get("intake") or {}).get("result")
    if ai:
        top = ", ".join(f"{d['condition']}" for d in ai["differential"][:3])
        story += [Spacer(1, 18), HRFlowable(width="100%", color=RULE, thickness=0.6),
                  Paragraph("AI INTAKE (DECISION SUPPORT, NOT PART OF THE PRESCRIPTION)",
                            ParagraphStyle("ai", parent=label, textColor=ACCENT)),
                  Paragraph(f"Model differential before the visit: {e(top)}. Triage: {e(ai['triage']['level'])}. "
                            "Research model trained on the synthetic DDXPlus dataset; not a diagnosis.", small)]
    doc.build(story)
    return buf.getvalue()
