#!/usr/bin/env python3
"""Unit and API tests for ReefVision single-image and bulk DOCX summary exports."""

import io
import re
import sys
import unittest
import zipfile
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import state
from app.main import app
from core.docx_export import build_bulk_survey_summary_docx, build_single_image_summary_docx

FORBIDDEN_MODEL_PATTERN = re.compile(
    r"(CoralSCOP|\bSAM\b|ViT-B|BioCLIP|ReefNet|YOLO|NOAA|ONNX|OpenCLIP|Hugging\s*Face)",
    re.IGNORECASE,
)


def _extract_docx_text(docx_bytes: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(docx_bytes)) as zf:
        parts = []
        for name in zf.namelist():
            if name.startswith("word/") and name.endswith(".xml"):
                parts.append(zf.read(name).decode("utf-8", errors="ignore"))
        return "\n".join(parts)


def _make_sample_mask(h: int, w: int, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


class TestDocxExport(unittest.TestCase):
    def test_single_image_docx_populated_and_model_agnostic(self):
        pil_img = Image.new("RGB", (320, 240), color=(30, 100, 120))
        masks = [
            {
                "id": 1,
                "mask": _make_sample_mask(240, 320, 20, 20, 100, 100),
                "area_px": 6400,
                "area_pct": 8.33,
                "bbox": [20, 20, 80, 80],
                "centroid": [60, 60],
                "predicted_iou": 0.912,
                "taxonomy": {
                    "genus": "Acropora",
                    "primary_label": "Acropora (Staghorn Coral)",
                    "growth_form": "Branching",
                    "confidence_pct": 78.4,
                    "color": (218, 112, 214),
                },
                "bleaching": {
                    "is_bleached": False,
                    "status": "Healthy",
                    "confidence_pct": 84.2,
                },
            },
            {
                "id": 2,
                "mask": _make_sample_mask(240, 320, 140, 80, 220, 160),
                "area_px": 6400,
                "area_pct": 8.33,
                "bbox": [140, 80, 80, 80],
                "centroid": [180, 120],
                "predicted_iou": 0.845,
                "taxonomy": {
                    "genus": "Porites",
                    "primary_label": "Porites (Massive / Lobe Coral)",
                    "growth_form": "Massive",
                    "confidence_pct": 66.1,
                    "color": (255, 204, 0),
                },
                "bleaching": {
                    "is_bleached": True,
                    "status": "Bleached",
                    "confidence_pct": 72.5,
                },
            },
        ]
        full_eval = {
            "taxonomy": {"genus": "Acropora", "growth_form": "Branching", "confidence_pct": 74.0},
            "bleaching": {"status": "Healthy", "is_bleached": False, "confidence_pct": 61.0, "bleached_pct": 39.0},
        }
        docx_bytes = build_single_image_summary_docx(
            image_name="reef_unit_test.jpg",
            pil_image=pil_img,
            masks_info=masks,
            full_image_eval=full_eval,
            health_summary={"dominant_genus": "Acropora", "dominant_taxon": "Acropora (Staghorn Coral)"},
            min_area_px=100,
        )
        xml_text = _extract_docx_text(docx_bytes)
        self.assertIn("Coral Detection Summary Report", xml_text)
        self.assertIn("reef_unit_test.jpg", xml_text)
        self.assertIn("Acropora", xml_text)
        self.assertIn("Porites", xml_text)
        self.assertEqual(FORBIDDEN_MODEL_PATTERN.findall(xml_text), [])

    def test_single_image_docx_empty_masks(self):
        pil_img = Image.new("RGB", (200, 150), color=(20, 80, 90))
        docx_bytes = build_single_image_summary_docx(
            image_name="empty_reef.png",
            pil_image=pil_img,
            masks_info=[],
            min_area_px=100,
        )
        xml_text = _extract_docx_text(docx_bytes)
        self.assertIn("empty_reef.png", xml_text)
        self.assertIn("0 colonies", xml_text)
        self.assertEqual(FORBIDDEN_MODEL_PATTERN.findall(xml_text), [])

    def test_bulk_survey_docx_gallery_cap_and_model_agnostic(self):
        image_store = {}
        items = []
        for i in range(8):
            name = f"transect_{i + 1:02d}.jpg"
            image_store[name] = Image.new("RGB", (320, 240), color=(40 + i * 10, 90, 110))
            items.append({
                "image_name": name,
                "width": 320,
                "height": 240,
                "masks_info": [],
                "segments": [
                    {
                        "id": 1,
                        "genus": "Galaxea" if i % 2 == 0 else "Porites",
                        "growth_form": "Massive",
                        "condition": "Bleached" if i < 2 else "Healthy",
                        "area_px": 1200,
                        "area_pct": 1.56,
                    }
                ],
                "corals_count": 1,
                "coverage_pct": 12.5 + i,
                "bleaching_prevalence_pct": 100.0 if i < 2 else 0.0,
                "health_summary": {},
                "scene_eval": {},
            })

        docx_bytes = build_bulk_survey_summary_docx(items, image_store)
        xml_text = _extract_docx_text(docx_bytes)
        self.assertIn("Bulk Coral Survey Summary Report", xml_text)
        self.assertIn("8 image(s)", xml_text)
        self.assertIn("Showing 6 highlighted frames", xml_text)
        self.assertEqual(FORBIDDEN_MODEL_PATTERN.findall(xml_text), [])

    def test_fastapi_docx_endpoints(self):
        img_name = "docx_api_smoke_test.png"
        pil_img = Image.new("RGB", (240, 180), color=(25, 95, 115))
        state._IMAGE_STORE[img_name] = pil_img
        state._ENRICH_CACHE[f"{img_name}_16_0.5_0.5_100"] = (
            [
                {
                    "id": 1,
                    "mask": _make_sample_mask(180, 240, 10, 10, 70, 70),
                    "area_px": 3600,
                    "area_pct": 8.33,
                    "bbox": [10, 10, 60, 60],
                    "centroid": [40, 40],
                    "predicted_iou": 0.90,
                    "taxonomy": {
                        "genus": "Montipora",
                        "primary_label": "Montipora (Plate / Encrusting Coral)",
                        "growth_form": "Foliose / Encrusting",
                        "confidence_pct": 71.0,
                    },
                    "bleaching": {"is_bleached": False, "status": "Healthy", "confidence_pct": 88.0},
                }
            ],
            {},
            {"dominant_genus": "Montipora", "bleaching_prevalence_pct": 0.0},
        )
        try:
            client = TestClient(app)
            r1 = client.post("/api/analysis/export/docx", json={"image_name": img_name, "min_area_px": 100})
            self.assertEqual(r1.status_code, 200, r1.text)
            self.assertIn("wordprocessingml.document", r1.headers.get("content-type", ""))
            self.assertEqual(FORBIDDEN_MODEL_PATTERN.findall(_extract_docx_text(r1.content)), [])

            r2 = client.get(f"/api/batch/export/summary-docx?image_name={img_name}")
            self.assertEqual(r2.status_code, 200, r2.text)
            self.assertIn("wordprocessingml.document", r2.headers.get("content-type", ""))
            self.assertEqual(FORBIDDEN_MODEL_PATTERN.findall(_extract_docx_text(r2.content)), [])
        finally:
            state._IMAGE_STORE.pop(img_name, None)
            state._ENRICH_CACHE.pop(f"{img_name}_16_0.5_0.5_100", None)


if __name__ == "__main__":
    unittest.main()
