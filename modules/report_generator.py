import io
import re
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def strip_markdown_bold(text: str) -> str:
    """Mengubah **teks** menjadi tag HTML <b>teks</b> untuk ReportLab."""
    text = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*(.*?)\*", r"<i>\1</i>", text)
    return text


def format_rupiah(value: float) -> str:
    return f"Rp {value:,.0f}".replace(",", ".")


def generate_pdf_report(kpis: dict, insights: list, metrics_df=None) -> bytes:
    """
    Membuat dokumen PDF ringkasan eksekutif UMKM Insight AI dan mengembalikannya dalam bentuk bytes.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=0.7 * inch,
        leftMargin=0.7 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleStyle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#1B365D"),
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "SubtitleStyle",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#4B5563"),
        spaceAfter=14,
    )
    heading_style = ParagraphStyle(
        "HeadingStyle",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#2C5E8A"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyStyle",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        spaceAfter=6,
    )

    story = []
    story.append(Paragraph("UMKM Insight AI — Laporan Analitik Bisnis", title_style))
    story.append(Paragraph("Ringkasan Eksekutif Performa Penjualan, Prediksi, dan Rekomendasi Berbasis Data", subtitle_style))

    # Tabel KPI Utama
    story.append(Paragraph("1. Ringkasan KPI Utama", heading_style))
    kpi_data = [
        ["Indikator Kinerja", "Nilai"],
        ["Total Pendapatan (Selesai)", format_rupiah(kpis.get("total_revenue", 0))],
        ["Total Transaksi Selesai", f"{kpis.get('total_orders', 0):,}".replace(",", ".")],
        ["Total Unit Terjual", f"{kpis.get('total_qty', 0):,}".replace(",", ".")],
        ["Rata-rata Nilai Transaksi (AOV)", format_rupiah(kpis.get("aov", 0))],
    ]
    kpi_table = Table(kpi_data, colWidths=[3.3 * inch, 3.3 * inch])
    kpi_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
    ]))
    story.append(kpi_table)
    story.append(Spacer(1, 12))

    # Tabel Evaluasi Model Forecasting (jika ada)
    if metrics_df is not None and not metrics_df.empty:
        story.append(Paragraph("2. Evaluasi Model Sales Forecasting", heading_style))
        m_data = [list(metrics_df.columns)] + metrics_df.values.tolist()
        m_table = Table(m_data, colWidths=[2.0 * inch, 1.5 * inch, 1.5 * inch, 1.6 * inch])
        m_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2C5E8A")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
        ]))
        story.append(m_table)
        story.append(Spacer(1, 12))

    # Daftar Insight Bisnis
    story.append(Paragraph("3. Insight & Rekomendasi Bisnis", heading_style))
    for idx, item in enumerate(insights, 1):
        clean_text = strip_markdown_bold(item)
        story.append(Paragraph(f"{idx}. {clean_text}", body_style))

    story.append(Spacer(1, 16))
    story.append(Paragraph(
        "<i>Catatan: Laporan ini dihasilkan secara otomatis menggunakan perhitungan statistik deterministik. "
        "Deteksi anomali hanya menandai penyimpangan nilai transaksi dan bukan bukti otomatis kecurangan.</i>",
        ParagraphStyle("Foot", parent=styles["Normal"], fontSize=8.5, textColor=colors.grey),
    ))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()