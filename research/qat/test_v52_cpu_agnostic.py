"""Unit tests for V5.2 CPU-agnostic preprocessing, bezel crop, and router label logic."""
from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "adaptive-pipeline"))

from research.qat.crop_views import margin_box, margin_box_adaptive
import train_w4_router_v5 as rw4


class TestV52CpuAgnostic(unittest.TestCase):
    """Verify V5.2 Python router/preprocessing parity with Rust."""

    def test_margin_box_adaptive_peels_dark_scanner_bezel(self) -> None:
        """Dark scanner bezel + white paper moat peels cleanly while `margin_box` stays uncropped."""
        w, h = 800, 1000
        arr = np.full((h, w, 3), 245, dtype=np.uint8)
        # Outer 28px dark scanner lid bezel on left/top/right.
        arr[:28, :, :] = 25
        arr[:, :28, :] = 25
        arr[:, w - 28 :, :] = 25
        # Central text block well inside wide white margins.
        arr[220:760, 180:620, :] = 20
        pil = Image.fromarray(arr, mode="RGB")

        self.assertIsNone(margin_box(pil, pad=24))
        box = margin_box_adaptive(pil, pad=24)
        self.assertIsNotNone(box)
        assert box is not None
        x0, y0, x1, y1 = box
        self.assertEqual((x0, y0, x1, y1), (180 - 24, 220 - 24, 620 + 24, 760 + 24))

    def test_margin_box_adaptive_preserves_clean_and_rejects_inverted(self) -> None:
        """Clean paper matches `margin_box` identically; inverted dark pages return `None`."""
        w, h = 800, 1000
        clean = np.full((h, w, 3), 250, dtype=np.uint8)
        clean[200:780, 160:640, :] = 30
        pil_clean = Image.fromarray(clean, mode="RGB")
        self.assertEqual(margin_box_adaptive(pil_clean, pad=24), margin_box(pil_clean, pad=24))

        inverted = np.full((h, w, 3), 20, dtype=np.uint8)
        inverted[200:780, 160:640, :] = 240
        pil_inv = Image.fromarray(inverted, mode="RGB")
        self.assertIsNone(margin_box_adaptive(pil_inv, pad=24))

    def test_default_halo_prune_matches_rust_router_guards(self) -> None:
        """`default_halo_prune_py` matches `router::default_halo_prune` across paper, scan, slide, and dark regimes."""
        feats = [0.0] * 30
        feats[0], feats[1], feats[2] = 1100.0, 1536.0, 1100.0 / 1536.0

        # Clean white paper -> 'safe'
        feats[4], feats[8] = 240.0, 2.0
        self.assertEqual(rw4.default_halo_prune_py(feats), "safe")

        # Gray-shaded scan -> 'scan-safe'
        feats[4] = 150.0
        self.assertEqual(rw4.default_halo_prune_py(feats), "scan-safe")

        # Non-tabular colorful slide -> 'scan-safe'
        feats[4], feats[2], feats[8] = 230.0, 1.35, 25.0
        self.assertEqual(rw4.default_halo_prune_py(feats), "scan-safe")

        # Colored slide table -> None
        feats[27], feats[28] = 0.04, 0.02
        self.assertIsNone(rw4.default_halo_prune_py(feats))

        # Inverted dark page -> None
        feats[4], feats[2], feats[8], feats[27], feats[28] = 60.0, 0.72, 2.0, 0.0, 0.0
        self.assertIsNone(rw4.default_halo_prune_py(feats))

    def test_evaluate_page_tiers_penalizes_length_truncation_vs_eos_dense(self) -> None:
        """Candidate views hitting `finish_reason == 'length'` fail `stop_ok` when `1536_dense` finished at `eos`."""
        base_text = "Revenue in 2024 was 125.4 million and 2025 was 142.8 million with 12.1% growth."
        views = {
            "1536_dense": {"text": base_text, "finish_reason": "eos", "output_tokens": 30},
            "768_safe": {"text": base_text, "finish_reason": "length", "output_tokens": 6144},
            "1024_aggr": {"text": base_text, "finish_reason": "eos", "output_tokens": 30},
            "1024_safe": {"text": base_text, "finish_reason": "repetition", "output_tokens": 400},
            "1280_aggr": {"text": base_text, "finish_reason": "eos", "output_tokens": 30},
            "1280_safe": {"text": base_text, "finish_reason": "eos", "output_tokens": 30},
            "1536_safe": {"text": base_text, "finish_reason": "eos", "output_tokens": 30},
        }
        tiers = rw4.evaluate_page_tiers("nonexistent_dir/page.png", views, cer_tol=0.015, num_tol=0.015)
        self.assertIsNotNone(tiers)
        assert tiers is not None
        self.assertEqual(tiers["768_safe"]["ok"], 0)
        self.assertFalse(tiers["768_safe"]["stop_ok"])
        self.assertTrue(tiers["768_safe"]["cand_loop"])
        self.assertEqual(tiers["1024_safe"]["ok"], 0)
        self.assertEqual(tiers["1024_aggr"]["ok"], 1)
        self.assertEqual(tiers["1536_safe"]["ok"], 1)


if __name__ == "__main__":
    unittest.main()
