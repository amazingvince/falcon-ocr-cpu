"""Unit tests for V5.2 CPU-agnostic preprocessing, bezel crop, and router label logic."""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "adaptive-pipeline"))

from research.qat.crop_views import margin_box, margin_box_adaptive
import train_w4_router_v5 as rw4


class TestV52CpuAgnostic(unittest.TestCase):
    """Verify V5.2 Python router/preprocessing parity with Rust."""

    def test_resweep_discards_truncated_label_and_all_tier_copies_before_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            path = str(root / "page.png")
            page = {"id": "page", "path": path}
            features = {"page": {"capped_dims": (100, 100)}}
            tiers = root / "tiers"
            tiers.mkdir()
            stale = {"path": path, "finish_reason": "length", "text": "old"}
            other = {**stale, "path": str(root / "untouched.png")}
            views = {vn: {"finish_reason": "eos"} for vn, *_ in rw4.ALL_VIEWS}
            views["1536_dense"] = stale
            labels = root / "labels.jsonl"
            labels.write_text(json.dumps({**page, "views": views}) + "\n")
            for suffix in ["", ".d1536"]:
                (tiers / f"1536_dense{suffix}.jsonl").write_text(
                    json.dumps(stale) + "\n" + json.dumps(other) + "\n"
                )

            def decode(cmd, check, stdout):
                self.assertEqual(cmd[1:4], ["--no-config", "eval", "batch"])
                self.assertNotIn("--resume", cmd)
                out = pathlib.Path(cmd[cmd.index("--records") + 1])
                for tier in tiers.glob("*.jsonl"):
                    self.assertEqual([json.loads(line) for line in tier.read_text().splitlines()], [other])
                self.assertEqual(labels.read_text(), "")
                with out.open("a") as f:
                    f.write(json.dumps({**stale, "finish_reason": "eos", "text": "refreshed"}) + "\n")
                return rw4.subprocess.CompletedProcess(cmd, 0)

            with patch.object(rw4.subprocess, "run", side_effect=decode) as call:
                results, _ = rw4.step_b_rust_sweep(
                    [page], features, pathlib.Path(sys.executable), root, root, labels,
                    8192, "1", 0.01, 0.01, True, False, 1, resweep_truncated=True,
                )
            call.assert_called_once()
            self.assertEqual(results["1536_dense"]["page"]["text"], "refreshed")

    def test_interrupted_resweep_finishes_before_an_ordinary_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            page = {"id": "p", "path": str(root / "p.png")}
            features = {"p": {"capped_dims": [100, 100]}}
            labels = root / "labels.jsonl"
            tiers = root / "tiers"
            tiers.mkdir()
            stale = {"path": page["path"], "finish_reason": "length", "text": "stale"}
            views = {vn: {"path": page["path"], "finish_reason": "eos"} for vn, *_ in rw4.ALL_VIEWS}
            views["1536_dense"] = stale
            for vn, row in views.items():
                (tiers / f"{vn}.jsonl").write_text(json.dumps(row) + "\n")
            labels.write_text(json.dumps({**page, "views": views}) + "\n")
            args = ([page], features, pathlib.Path(sys.executable), root, root, labels,
                    8192, "1", 0.01, 0.01, True, False, 1)
            replace = pathlib.Path.replace

            def interrupt(src, dest):
                if pathlib.Path(dest) == labels and (root / "resweep-pending.json").exists():
                    raise InterruptedError
                return replace(src, dest)

            with patch.object(pathlib.Path, "replace", interrupt), self.assertRaises(InterruptedError):
                rw4.step_b_rust_sweep(*args, resweep_truncated=True)
            self.assertIn("stale", labels.read_text())
            self.assertEqual((tiers / "1536_dense.jsonl").read_text(), "")

            def refresh(cmd, check, stdout):
                self.assertEqual(labels.read_text(), "")
                out = pathlib.Path(cmd[cmd.index("--records") + 1])
                out.write_text(json.dumps({**stale, "finish_reason": "eos", "text": "fresh"}) + "\n")
                return rw4.subprocess.CompletedProcess(cmd, 0)

            with patch.object(rw4.subprocess, "run", side_effect=refresh) as call:
                records, _ = rw4.step_b_rust_sweep(*args)
            call.assert_called_once()
            self.assertEqual(records["1536_dense"]["p"]["text"], "fresh")
            self.assertFalse((root / "resweep-pending.json").exists())

    def test_refresh_records_crop_and_prune_on_tiers_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            page = {"id": "p", "path": str(root / "p.png")}
            fc = {"crop_box": [0, 0, 96, 96], "legacy_crop_box": None, "halo_prune": "scan-safe",
                  "crop_dims": [96, 96], "capped_dims": [100, 100], "crop_path": str(root / "crop.png")}
            labels = root / "labels.jsonl"
            args = ([page], {"p": fc}, pathlib.Path(sys.executable), root, root, labels,
                    8192, "1", 0.01, 0.01, True, False, 1)
            def decode(cmd, check, stdout):
                out = pathlib.Path(cmd[cmd.index("--records") + 1])
                path = pathlib.Path(cmd[cmd.index("--list") + 1]).read_text().strip()
                with out.open("a") as f:
                    f.write(json.dumps({"path": path, "finish_reason": "eos", "text": "fresh"}) + "\n")
                return rw4.subprocess.CompletedProcess(cmd, 0)
            with patch.object(rw4.subprocess, "run", side_effect=decode) as call:
                rw4.step_b_rust_sweep(*args, resweep_truncated=True)
                self.assertEqual(call.call_count, 7)
                call.reset_mock()
                rw4.step_b_rust_sweep(*args, resweep_truncated=True)
                call.assert_not_called()
                labels.unlink()  # An interrupted sweep may have only tier records.
                rw4.step_b_rust_sweep(*args, resweep_truncated=True)
                call.assert_not_called()
                fc["halo_prune"] = "safe"
                rw4.step_b_rust_sweep(*args, resweep_truncated=True)
                self.assertEqual(call.call_count, sum(mode == "safe" for _, _, _, mode in rw4.ALL_VIEWS))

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

        from types import SimpleNamespace
        import torch
        from research.qat import train_qat_v3_sparse as v3, train_qat_v52 as v52

        images = []

        def process_batch(tokenizer, config, pairs, **kwargs):
            images.append(np.asarray(pairs[0][0]))
            return {"tokens": torch.zeros((1, 3), dtype=torch.long)}

        with tempfile.TemporaryDirectory() as tmp:
            source = pathlib.Path(tmp) / "bezel.png"
            pil.save(source)
            records = [{"id": "bezel", "path": source, "token_ids": [1] * 8}]
            view = v52.AdaptiveMultiViewV52Dataset(
                records, SimpleNamespace(process_batch=process_batch), SimpleNamespace(max_seq_len=32),
                None, 32, 8, fixed_view="1280-scansafe",
            )
            with (
                patch(f"{__name__}.resize_image_if_necessary", side_effect=lambda image, *_: image, create=True),
                patch.object(v3, "pack_sparse_view"),
            ):
                self.assertIsNotNone(view[0])
        np.testing.assert_array_equal(images[0], arr)
        np.testing.assert_array_equal(images[1], arr[y0:y1, x0:x1])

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

        # Full-bleed dark reverse-video title banner at top is preserved (not peeled as bezel).
        banner = np.full((h, w, 3), 245, dtype=np.uint8)
        banner[:50, :, :] = 25
        for col in range(120, 420, 24):
            banner[14:38, col : col + 10, :] = 240
        banner[240:780, 180:620, :] = 20
        pil_banner = Image.fromarray(banner, mode="RGB")
        banner_box = margin_box_adaptive(pil_banner, pad=24)
        if banner_box is not None:
            self.assertEqual(banner_box[1], 0)

    def test_default_halo_prune_matches_rust_router_guards(self) -> None:
        """`default_halo_prune_py` matches `router::default_halo_prune` across paper, scan, slide, and dark regimes."""
        feats = [0.0] * 30
        feats[0], feats[1], feats[2] = 1100.0, 1536.0, 1100.0 / 1536.0

        # Clean white low-saturation paper -> 'safe'
        feats[4], feats[8] = 240.0, 2.0
        self.assertEqual(rw4.default_halo_prune_py(feats), "safe")

        # Portrait colorful document (`saturation > 15`) -> chroma-aware 'scan-safe'
        feats[8] = 25.0
        self.assertEqual(rw4.default_halo_prune_py(feats), "scan-safe")

        # Gray-shaded scan (`85 <= gray_mean < 200`) -> 'scan-safe'
        feats[4], feats[8] = 88.0, 2.0
        self.assertEqual(rw4.default_halo_prune_py(feats), "scan-safe")

        # Landscape colorful slide (`aspect > 1.15 and saturation > 15`) -> None (unpruned)
        feats[4], feats[2], feats[8] = 230.0, 1.35, 25.0
        self.assertIsNone(rw4.default_halo_prune_py(feats))

        # Inverted dark page (`gray_mean < 85`) -> None
        feats[4], feats[2], feats[8], feats[27], feats[28] = 80.0, 0.72, 2.0, 0.0, 0.0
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

    def test_promote_tier_for_min_patch_side_truncates_like_bounded_dimensions(self) -> None:
        """`(1536, 31)` at `768` truncates `int(31 * (768 / 1536)) == 15 < 16` and promotes to `1024`."""
        self.assertEqual(rw4.promote_tier_for_min_patch_side(768, 1536, 31), 1024)
        self.assertEqual(rw4.promote_tier_for_min_patch_side(768, 31, 1536), 1024)
        self.assertEqual(rw4.promote_tier_for_min_patch_side(768, 1536, 32), 768)
        self.assertEqual(rw4.promote_tier_for_min_patch_side(768, 1536, 20), 1280)
        self.assertEqual(rw4.promote_tier_for_min_patch_side(768, 1536, 16), 1536)
        self.assertEqual(rw4.promote_tier_for_min_patch_side(768, 1100, 1536), 768)

    def test_router_decontamination_catches_overlapping_page_id_and_sha256(self) -> None:
        """`verify_decontamination` catches overlapping canonical page IDs and image SHA-256 digests."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            eval_bytes = b"protected-eval-page-image-bytes-v1"
            eval_sha = hashlib.sha256(eval_bytes).hexdigest()
            clean_img = tmp_p / "clean_page.png"
            clean_img.write_bytes(b"disjoint-training-page-image-bytes")
            sneaky_copy = tmp_p / "renamed_copy.png"
            sneaky_copy.write_bytes(eval_bytes)

            protected_json = tmp_p / "eval-lock.json"
            protected_json.write_text(
                json.dumps(
                    {
                        "pages": [
                            {
                                "id": "omnidocbench:eval_doc_001.png",
                                "source_sha256": eval_sha,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            # 1. Disjoint page passes cleanly.
            stats = rw4.verify_decontamination(
                [{"id": "corpus/clean_doc_001.png", "path": clean_img}],
                [protected_json],
            )
            self.assertEqual(stats["checked_pages"], 1)

            # 2. Overlapping canonical page ID (`:` vs `/`) raises ValueError.
            with self.assertRaisesRegex(ValueError, "overlaps protected manifest"):
                rw4.verify_decontamination(
                    [{"id": "omnidocbench/eval_doc_001.png", "path": clean_img}],
                    [protected_json],
                )

            # 3. Overlapping image SHA-256 under a different ID/filename raises ValueError.
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                rw4.verify_decontamination(
                    [{"id": "corpus/totally_renamed_id.png", "path": sneaky_copy}],
                    [protected_json],
                )


if __name__ == "__main__":
    unittest.main()
