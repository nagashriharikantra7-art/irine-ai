from backend.exports import build_csv, build_pdf
from backend.schemas import SessionExportRecord


def _record() -> SessionExportRecord:
    return SessionExportRecord(
        timestamp="2026-12-10T12:00:00Z",
        object_class="glass bottle",
        length=120,
        width=50,
        unit="mm",
        precision_margin_mm=0.5,
        deformation_status="Normal",
        packaging_tier="Small Box",
        packaging_dimensions="140 × 70 mm",
    )


def test_csv_export_contains_logged_session_fields() -> None:
    output = build_csv([_record()]).decode("utf-8")
    assert "timestamp,object_class,length,width,unit" in output
    assert "glass bottle" in output
    assert "Small Box" in output


def test_pdf_export_returns_valid_pdf_bytes() -> None:
    output = build_pdf([_record()])
    assert output.startswith(b"%PDF-")

