from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak


ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"


def create_academic_report_pdf():
    output = REPORTS / "academic_report.pdf"
    markdown = (REPORTS / "academic_report.md").read_text(encoding="utf-8")
    styles = getSampleStyleSheet()
    document = SimpleDocTemplate(
        str(output), pagesize=A4,
        rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36,
    )
    story = []
    for line in markdown.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("# "):
            story.append(Paragraph(line[2:], styles["Title"]))
            story.append(Spacer(1, 12))
        elif line.startswith("## "):
            story.append(Paragraph(line[3:], styles["Heading2"]))
        elif line.startswith("- "):
            story.append(Paragraph(line, styles["Bullet"]))
        else:
            story.append(Paragraph(line, styles["BodyText"]))
        story.append(Spacer(1, 4))
    document.build(story)
    print(output)


def create_presentation_pdf():
    output = REPORTS / "LankaPrice_AI_3_Minute_Presentation.pdf"
    slides = [
        ("LankaPrice AI", "Predicting weekly food retail prices in Sri Lanka\nCM4371 – Machine Learning & Pattern Recognition"),
        ("Sri Lankan Data", "Department of Census and Statistics\n237 official Colombo PDF reports\n4,933 processed observations"),
        ("Data and Methodology", "Cleaning and unit validation\nLag/rolling time-series features\nChronological 70/15/15 split"),
        ("Model Results", "Naive MAE: 35.78 LKR\nExtra Trees MAE: 39.65 LKR\nNaive persistence remained strongest"),
        ("Application Demo", "Streamlit dashboard\nNext-week prediction\nHistorical trends and model explanations"),
        ("Conclusion", "Real dataset and working local application\nMain limitation: Colombo-only coverage\nFuture: broader geography and external variables"),
    ]
    c = canvas.Canvas(str(output), pagesize=landscape(A4))
    width, height = landscape(A4)
    for index, (title, body) in enumerate(slides, start=1):
        c.setFillColor(colors.HexColor("#174b35"))
        c.rect(0, 0, width, height, fill=1, stroke=0)
        c.setFillColor(colors.HexColor("#f7faf5"))
        c.setFont("Helvetica-Bold", 28)
        c.drawString(0.8 * inch, height - 1.1 * inch, title)
        c.setFont("Helvetica", 18)
        y = height - 2 * inch
        for line in body.split("\n"):
            c.drawString(1 * inch, y, line)
            y -= 0.55 * inch
        c.setFillColor(colors.HexColor("#b8d3c2"))
        c.setFont("Helvetica", 10)
        c.drawRightString(width - 0.5 * inch, 0.45 * inch, f"{index} / {len(slides)}")
        c.showPage()
    c.save()
    print(output)


if __name__ == "__main__":
    REPORTS.mkdir(parents=True, exist_ok=True)
    create_academic_report_pdf()
    create_presentation_pdf()
