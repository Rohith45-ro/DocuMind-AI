from io import BytesIO
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, PageBreak
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle


def create_report(summary: str, messages: list, quiz_result: dict | None = None) -> bytes:
    output = BytesIO()
    styles = getSampleStyleSheet()
    title = ParagraphStyle("ReportTitle", parent=styles["Title"], alignment=TA_CENTER)
    story = [Paragraph("DocuMind AI Report", title), Spacer(1, 0.25 * inch)]
    story.append(Paragraph("Document Summary", styles["Heading2"]))
    story.append(Paragraph(summary or "No summary generated.", styles["BodyText"]))
    story.append(Spacer(1, 0.15 * inch))
    story.append(Paragraph("Chat History", styles["Heading2"]))
    for message in messages:
        content = message["content"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        story.append(Paragraph(f"<b>{message['role'].title()}:</b> {content}", styles["BodyText"]))
        story.append(Spacer(1, 0.08 * inch))
    if quiz_result:
        story.append(PageBreak())
        story.append(Paragraph(f"Quiz Score: {quiz_result['score']} / {quiz_result['total']}", styles["Heading2"]))
    SimpleDocTemplate(output, pagesize=letter, rightMargin=0.65 * inch, leftMargin=0.65 * inch).build(story)
    return output.getvalue()