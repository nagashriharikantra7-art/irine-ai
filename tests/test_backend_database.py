from pathlib import Path

from backend import database


def test_inspections_can_be_saved_and_loaded(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "output" / "inspections.db")
    database.initialize_database()

    saved = database.save_inspection(
        {
            "object_class": "widget",
            "length": 100.0,
            "width": 50.0,
            "height": None,
            "unit": "mm",
            "status": "PASS",
        }
    )
    history = database.list_inspections()

    assert saved["id"] == history[0]["id"]
    assert history[0]["object_class"] == "widget"
    assert history[0]["height"] is None
    assert history[0]["status"] == "PASS"
