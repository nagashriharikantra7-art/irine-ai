"""CSV and PDF export builders for explicitly logged inspections."""

from __future__ import annotations

import csv
import io

from backend.schemas import SessionExportRecord


def build_csv(records: list[SessionExportRecord]) -> bytes:
    stream = io.StringIO(newline="")
    columns = list(SessionExportRecord.model_fields)
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(record.model_dump() for record in records)
    return stream.getvalue().encode("utf-8")


def build_pdf(records: list[SessionExportRecord]) -> bytes:
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Irine AI - Session Measurements", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=9)
    for row in records:
        item = row.model_dump()
        lines = [
            f"{item['timestamp']} | {item['object_class']}",
            f"Actual: {item['length']:.2f} x {item['width']:.2f} {item['unit']} | Precision: +/- {item['precision_margin_mm'] if item['precision_margin_mm'] is not None else 'N/A'} mm",
            f"Deformation: {item['deformation_status']} | Package: {item['packaging_tier']} ({item['packaging_dimensions']})",
        ]
        for line in lines:
            pdf.multi_cell(pdf.epw, 5, line.encode("latin-1", "replace").decode("latin-1"))
        pdf.ln(2)
    output = pdf.output()
    return output.encode("latin-1") if isinstance(output, str) else bytes(output)
