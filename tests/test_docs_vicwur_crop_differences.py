"""The user documentation lists how vicwur_crop differs from WOFOST 7.2."""
import pathlib

DOCS = pathlib.Path(__file__).resolve().parents[1] / "docs" / "connectors"


def test_vicwur_doc_lists_differences():
    t = " ".join((DOCS / "vicwur.md").read_text().split())
    assert "How `vicwur_crop` differs from WOFOST 7.2" in t
    for word in ("RDRRTB", "RDRSTB", "min(NutrientStress, WaterStress)",
                 "accumulate the N demand"):
        assert word in t


def test_crop_doc_points_to_it():
    assert "vicwur.md#how-vicwur_crop-differs-from-wofost-72" in (DOCS / "crop.md").read_text()
