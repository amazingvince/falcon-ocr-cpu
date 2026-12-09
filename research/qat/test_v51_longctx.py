"""Unit and regression tests for the V5.1 long-context QAT, drafter, router, and slim W4 packer."""
from __future__ import annotations

import json
import pathlib
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from safetensors import safe_open
import torch
from torch import nn

from research.qat import build_longctx_teacher_index as blti
from research.qat import pack_draft_head
from research.qat import pack_w4_v51
from research.qat import train_draft_qat as draft
from research.qat import eagle_head
from research.qat import train_eagle_v5 as ev5
from research.qat import train_eagle_v52 as ev52
from research.qat import train_qat_v2 as v2
from research.page_files import file_sha256
from research.qat import train_qat_v3_sparse as v3
from research.qat import train_qat_v51_longctx as v51


class V51LongCtxTests(unittest.TestCase):
    def test_fingerprint_cache_rechecks_replaced_and_missing_sources(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            image, cache = root / "page.png", root / "fingerprints.jsonl"
            paths = [str(image)]
            Image.new("RGB", (64, 64), "red").save(image)
            original = blti.load_or_compute_fingerprints(paths, cache)
            Image.new("RGB", (128, 64), "blue").save(image)
            replaced = blti.load_or_compute_fingerprints(paths, cache)
            self.assertNotEqual(original[str(image)][0], replaced[str(image)][0])
            image.unlink()
            self.assertEqual(blti.load_or_compute_fingerprints(paths, cache), {})

    def test_retranscriptions_must_match_a_currently_eligible_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            cache = root / "retranscribed_8k.jsonl"
            src = str(root / "current.png")
            candidates = [{"id": pid, "path": src} for pid in ("legacy", "rebound", "changed", "good")]
            teacher = {"model.safetensors": "current"}
            rows = [
                {"id": "protected", "path": src, "image_sha256": "current", "teacher": teacher},
                {"id": "rebound", "path": str(root / "old.png"), "image_sha256": "current", "teacher": teacher},
                {"id": "changed", "path": src, "image_sha256": "old", "teacher": teacher},
                {"id": "legacy", "path": src, "image_sha256": "current"},
                {"id": "good", "path": src, "image_sha256": "current", "teacher": teacher},
            ]
            cache.write_text("".join(json.dumps(row) + "\n" for row in rows))
            eligible = blti.eligible_transcriptions(cache, candidates, {src: ("current", ())}, teacher)
            self.assertEqual(set(eligible), {"good"})

    def test_teacher_changes_invalidate_cached_transcripts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            files = (
                "model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json",
                "modeling_falcon_ocr.py", "processing_falcon_ocr.py", "attention.py", "rope.py",
            )
            for name in files:
                (root / name).write_bytes(b"original")
            src = str(root / "page.png")
            candidates = [{"id": "page", "path": src}]
            fingerprints = {src: ("bytes", ())}
            identity = blti.teacher_identity(root)
            cache = root / "retranscribed_8k.jsonl"
            row = {**candidates[0], "image_sha256": "bytes", "teacher": identity}
            cache.write_text(json.dumps(row) + "\n")
            self.assertEqual(blti.eligible_transcriptions(cache, candidates, fingerprints, identity), {"page": row})
            for name in files:
                (root / name).write_bytes(b"changed")
                self.assertEqual(
                    blti.eligible_transcriptions(cache, candidates, fingerprints, blti.teacher_identity(root)), {},
                    name,
                )
                (root / name).write_bytes(b"original")

    def test_protected_manifest_changes_invalidate_the_blocklist_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            manifest, cache = root / "protected.json", root / "cache.json"
            for pid in ["old", "new"]:
                manifest.write_text(json.dumps([{"id": pid}]))
                protected = blti.DecontamBlocklist.build(cache_path=cache, protected_manifests=[manifest])
                self.assertEqual(protected.blocked_ids, {pid})

    def test_decontam_blocklist_exact_and_nondegenerate_dhash_matching(self):
        # 1. Non-degenerate hash (popcount 24) matches fuzzy hamming <= 3, while
        #    near-blank degenerate hash (popcount 2) only matches exact ham == 0.
        nondeg_hash = (1 << 24) - 1  # popcount = 24
        deg_hash = 0b11              # popcount = 2
        bl = blti.DecontamBlocklist(
            blocked_ids={"corpus/blocked_doc"},
            blocked_dir_keys={"9a3e3580dd0428be"},
            blocked_basenames={"unique_long_page_name_001.png"},
            blocked_paths={"/mnt/e/protected/img.png"},
            blocked_shas={"deadbeef"},
            blocked_dhashes=np.array([nondeg_hash, deg_hash], dtype=np.uint64),
        )
        self.assertEqual(bl.match_metadata({"id": "corpus/blocked_doc", "path": "/a/b.png"}), "id")
        self.assertEqual(bl.match_metadata({"id": "v2/9a3e3580dd0428be", "path": "/a/source.png"}), "dir_key_id")
        self.assertIsNone(bl.match_metadata({"id": "v25/clean", "path": "/data/page_0001.png"}))

        fps = [
            ("deadbeef", (123456, 123456, 123456, 123456)),                 # exact sha256
            ("cafebabe", (nondeg_hash ^ 0b101, 0, 0, 0)),                   # ham == 2 on nondeg -> blocked
            ("feedface", (0b111, 0b111, 0b111, 0b111)),                     # ham == 1 on deg (popcount 3) -> NOT blocked
            ("01020304", (deg_hash, 999999, 999999, 999999)),               # exact ham == 0 -> blocked
        ]
        reasons = bl.match_fingerprints_batch(fps, hamming_thresh=3)
        self.assertEqual(reasons[0], "sha256")
        self.assertEqual(reasons[1], "dhash_ham<=3")
        self.assertIsNone(reasons[2])
        self.assertEqual(reasons[3], "dhash_exact")

    def test_v51_sampling_weights_and_tail_anchors(self):
        num_mask = torch.zeros(32, dtype=torch.bool)
        records = [
            {"id": "short/1", "token_ids": [1] * 512},
            {"id": "mid/1", "token_ids": [1] * 2500},
            {"id": "long3k/1", "token_ids": [1] * 3600},
            {"id": "long5k/1", "token_ids": [1] * 5000},
        ]
        weights, stats = v51.build_v51_sampling_weights(records, num_mask, vocab_size=32)
        self.assertAlmostEqual(weights[1] / weights[0], 3.5)
        self.assertAlmostEqual(weights[2] / weights[0], 8.0)
        self.assertAlmostEqual(weights[3] / weights[0], 16.0)
        self.assertEqual(stats["cnt_2049_3072"], 1)
        self.assertEqual(stats["cnt_gt_3072"], 2)
        self.assertEqual(stats["cnt_gt_4096"], 1)

        rng = random.Random(7)
        anchors = v51._sample_tail_anchors(n_y=4200, num_rollouts=3, rollout_len=8, rng=rng)
        self.assertEqual(len(anchors), 3)
        self.assertTrue(any(a >= 2800 for a in anchors))
        self.assertTrue(all(0 <= a <= 4200 - 16 for a in anchors))

    def test_v51_mode_seeking_loss_tail_eos_boost_and_row_cycle_unlikelihood(self):
        torch.manual_seed(19)
        vocab, dim = 16, 8
        fp32_w = torch.randn(vocab, dim, dtype=torch.float32)
        teacher = SimpleNamespace(
            fp32_output_weight=fp32_w,
            model=SimpleNamespace(output=SimpleNamespace(weight=fp32_w)),
        )
        student = SimpleNamespace(model=SimpleNamespace(output=SimpleNamespace(weight=fp32_w)))
        # Create a 24-token sequence with an exact period-8 table-row cycle [1..8, 1..8, ...].
        sh = torch.randn(24, dim, dtype=torch.bfloat16, requires_grad=True)
        th = torch.randn(24, dim, dtype=torch.bfloat16)
        dec_prefix = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8] * 3, dtype=torch.long)
        num_mask = torch.zeros(vocab, dtype=torch.bool)
        term_mask = torch.zeros(vocab, dtype=torch.bool)
        term_mask[11] = True
        loss, fkl_s, ul_val, _, flips, n, _, _ = v3.mode_seeking_loss(
            student,
            teacher,
            sh,
            th,
            num_mask=num_mask,
            term_mask=term_mask,
            stop_ids=(11, 12),
            stop_boost=2.0,
            cycle_periods=v51.CYCLE_PERIODS,
            dec_prefix=dec_prefix,
            unlikelihood_w=0.20,
            chunk=16,
        )
        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreater(ul_val, 0.0)
        self.assertEqual(n, 24)
        loss.backward()
        self.assertIsNotNone(sh.grad)
        self.assertTrue(torch.isfinite(sh.grad).all().item())

    def test_pack_w4_v51_i8g64_bf16_and_omit_screen_cache(self):
        torch.manual_seed(31)
        vocab, dim = 32, 64
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            model_dir = tmp_p / "stock"
            model_dir.mkdir()
            (model_dir / "config.json").write_text(
                json.dumps({"n_layers": 1, "vocab_size": vocab, "dim": dim}),
                encoding="utf-8",
            )
            from safetensors.torch import save_file

            stock_tensors = {
                "tok_embeddings.weight": torch.randn(vocab, dim, dtype=torch.float32),
                "img_projector.weight": torch.ones(dim, 16, dtype=torch.float32),
                "norm.weight": torch.ones(dim, dtype=torch.float32),
                "output.weight": torch.randn(vocab, dim, dtype=torch.float32),
                "freqs_cis_golden": torch.randn(16, 32, dtype=torch.float32),
                "layers.0.attention.sinks": torch.zeros(2, dtype=torch.float32),
            }
            stock_path = model_dir / "model.safetensors"
            save_file(stock_tensors, str(stock_path))
            stock_sha = file_sha256(stock_path)

            # Master overrides img_projector.weight and norm.weight.
            master_path = tmp_p / "master.safetensors"
            save_file(
                {
                    "img_projector.weight": torch.full((dim, 16), 2.5, dtype=torch.float32),
                    "norm.weight": torch.full((dim,), 1.25, dtype=torch.float32),
                    "layers.0.attention.sinks": torch.full((2,), -0.5, dtype=torch.float32),
                },
                str(master_path),
            )

            ov_tensors = {}
            for suffix in pack_w4_v51.BODY_MATRICES:
                prefix = f"layers.0.{suffix}"
                ov_tensors[f"{prefix}.qweight"] = torch.randint(0, 255, (dim, 2, 16), dtype=torch.uint8)
                ov_tensors[f"{prefix}.scales"] = torch.full((dim, 2), 0.05, dtype=torch.bfloat16)
                ov_tensors[f"{prefix}.zeros"] = torch.full((dim, 2), -0.2, dtype=torch.bfloat16)
            ov_path = tmp_p / "overlay.safetensors"
            save_file(ov_tensors, str(ov_path), metadata={"source_sha256": stock_sha})

            # Default `--embed-dtype` is `bf16` and verified provenance succeeds when hashes match.
            out_default_bf16 = tmp_p / "packed_default_bf16.safetensors"
            with (
                patch.object(pack_w4_v51, "WEIGHTS_SHA256", stock_sha),
                patch.object(
                    sys,
                    "argv",
                    [
                        "pack_w4_v51.py",
                        "--model-dir",
                        str(model_dir),
                        "--overlay",
                        str(ov_path),
                        "--master",
                        str(master_path),
                        "--output",
                        str(out_default_bf16),
                    ],
                ),
            ):
                pack_w4_v51.main()

            with safe_open(str(out_default_bf16), framework="pt") as f:
                self.assertIn("tok_embeddings.weight", f.keys())
                self.assertNotIn("tok_embeddings.qweight", f.keys())
                self.assertEqual(f.metadata().get("source_sha256"), stock_sha)

            out_i8 = tmp_p / "packed_i8.safetensors"
            with patch.object(
                sys,
                "argv",
                [
                    "pack_w4_v51.py",
                    "--model-dir",
                    str(model_dir),
                    "--overlay",
                    str(ov_path),
                    "--master",
                    str(master_path),
                    "--embed-dtype",
                    "i8g64",
                    "--head-dtype",
                    "bf16",
                    "--allow-unverified-weights",
                    "--output",
                    str(out_i8),
                ],
            ):
                pack_w4_v51.main()

            with safe_open(str(out_i8), framework="pt") as f:
                self.assertIn("tok_embeddings.qweight", f.keys())
                self.assertIn("tok_embeddings.scales", f.keys())
                self.assertIn("output.__screen_codes", f.keys())
                self.assertIn("screen_kappa", f.metadata())
                self.assertTrue(torch.allclose(f.get_tensor("img_projector.weight"), torch.full((dim, 16), 2.5)))
                self.assertTrue(torch.allclose(f.get_tensor("norm.weight"), torch.full((dim,), 1.25)))

            out_slim = tmp_p / "packed_slim.safetensors"
            with patch.object(
                sys,
                "argv",
                [
                    "pack_w4_v51.py",
                    "--model-dir",
                    str(model_dir),
                    "--overlay",
                    str(ov_path),
                    "--master",
                    str(master_path),
                    "--embed-dtype",
                    "bf16",
                    "--head-dtype",
                    "bf16",
                    "--omit-screen-cache",
                    "--allow-unverified-weights",
                    "--output",
                    str(out_slim),
                ],
            ):
                pack_w4_v51.main()

            with safe_open(str(out_slim), framework="pt") as f:
                self.assertIn("tok_embeddings.weight", f.keys())
                self.assertNotIn("output.__screen_codes", f.keys())
                self.assertNotIn("screen_kappa", f.metadata())
                self.assertLess(out_slim.stat().st_size, out_i8.stat().st_size + vocab * dim)

    def test_pack_w4_v51_provenance_and_u4g32_sz_overflow_guards(self):
        torch.manual_seed(37)
        vocab, dim = 32, 64
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            model_dir = tmp_p / "stock"
            model_dir.mkdir()
            (model_dir / "config.json").write_text(
                json.dumps({"n_layers": 1, "vocab_size": vocab, "dim": dim}),
                encoding="utf-8",
            )
            stock_path = model_dir / "model.safetensors"
            save_file(
                {
                    "tok_embeddings.weight": torch.randn(vocab, dim, dtype=torch.float32),
                    "img_projector.weight": torch.ones(dim, 16, dtype=torch.float32),
                    "norm.weight": torch.ones(dim, dtype=torch.float32),
                    "output.weight": torch.randn(vocab, dim, dtype=torch.float32),
                    "freqs_cis_golden": torch.randn(16, 32, dtype=torch.float32),
                    "layers.0.attention.sinks": torch.zeros(2, dtype=torch.float32),
                },
                str(stock_path),
            )
            stock_sha = file_sha256(stock_path)

            base_ov = {}
            for suffix in pack_w4_v51.BODY_MATRICES:
                prefix = f"layers.0.{suffix}"
                base_ov[f"{prefix}.qweight"] = torch.randint(0, 255, (dim, 2, 16), dtype=torch.uint8)
                base_ov[f"{prefix}.scales"] = torch.full((dim, 2), 0.05, dtype=torch.bfloat16)
                base_ov[f"{prefix}.zeros"] = torch.full((dim, 2), -0.2, dtype=torch.bfloat16)

            ov_no_sha = tmp_p / "ov_no_sha.safetensors"
            save_file(base_ov, str(ov_no_sha))
            ov_bad_sha = tmp_p / "ov_bad_sha.safetensors"
            save_file(base_ov, str(ov_bad_sha), metadata={"source_sha256": "0" * 64})
            out_path = tmp_p / "out.safetensors"

            # 1. Unverified stock checkpoint rejected without --allow-unverified-weights.
            with patch.object(
                sys,
                "argv",
                ["pack_w4_v51.py", "--model-dir", str(model_dir), "--overlay", str(ov_no_sha), "--output", str(out_path)],
            ):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    pack_w4_v51.main()

            # 2. Missing or mismatched overlay source_sha256 rejected without --allow-unverified-weights.
            for bad_ov in (ov_no_sha, ov_bad_sha):
                with (
                    patch.object(pack_w4_v51, "WEIGHTS_SHA256", stock_sha),
                    patch.object(
                        sys,
                        "argv",
                        [
                            "pack_w4_v51.py",
                            "--model-dir",
                            str(model_dir),
                            "--overlay",
                            str(bad_ov),
                            "--output",
                            str(out_path),
                        ],
                    ),
                ):
                    with self.assertRaisesRegex(ValueError, "overlay source_sha256 mismatch"):
                        pack_w4_v51.main()

            # 3. Overflowing W4G32 (scale, zero) where `15 * s` is finite (`3.0e38`) but `15 * s + z = inf` is rejected.
            ov_overflow = dict(base_ov)
            ov_overflow["layers.0.attention.wqkv.scales"] = torch.full((dim, 2), 2.0e37, dtype=torch.bfloat16)
            ov_overflow["layers.0.attention.wqkv.zeros"] = torch.full((dim, 2), 1.0e38, dtype=torch.bfloat16)
            ov_overflow_path = tmp_p / "ov_overflow.safetensors"
            save_file(ov_overflow, str(ov_overflow_path), metadata={"source_sha256": stock_sha})
            with patch.object(
                sys,
                "argv",
                [
                    "pack_w4_v51.py",
                    "--model-dir",
                    str(model_dir),
                    "--overlay",
                    str(ov_overflow_path),
                    "--allow-unverified-weights",
                    "--output",
                    str(out_path),
                ],
            ):
                with self.assertRaisesRegex(ValueError, "W4G32 scale/zero"):
                    pack_w4_v51.main()

            # Negative scale is also rejected.
            with self.assertRaisesRegex(ValueError, "W4G32 scale/zero"):
                pack_w4_v51.check_u4g32_sz(
                    "layers.0.attention.wo",
                    torch.full((4, 2), -0.05, dtype=torch.bfloat16),
                    torch.zeros((4, 2), dtype=torch.bfloat16),
                )

    def test_pack_draft_head_preserves_draft_window_metadata(self):
        embed = torch.randn(4, draft.DIM)
        norm = torch.ones(draft.DIM)
        ids = torch.tensor([0, 1, 2])
        model = draft.DraftHead(ids, embed, embed, image=False, final_norm=norm)
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "draft.safetensors"
            dst = pathlib.Path(tmp) / "draft-w4.safetensors"
            eagle_head.export_draft_safetensors(model, src, {"draft_window": "1024"}, pack_w4=False)
            pack_draft_head.pack(src, dst)
            with safe_open(str(dst), framework="pt") as f:
                self.assertEqual(f.metadata().get("draft_window"), "1024")
                self.assertEqual(f.metadata().get("format"), "falcon-ocr-draft-head-w4g32-v1")

    def test_pack_draft_head_refuses_window_metadata_the_loader_refuses(self):
        # What src/draft_head.rs accepts: no window, a window alone, and a
        # window with at most half of it as sink tokens.
        for meta in (
            {},
            {"draft_window": "0", "draft_sink_tokens": "0"},
            {"draft_window": "2", "draft_sink_tokens": "1"},
            {"draft_window": "1024"},
            {"draft_window": "1024", "draft_sink_tokens": "512"},
        ):
            pack_draft_head.check_draft_window(meta)
        for meta, message in (
            ({"draft_sink_tokens": "4"}, "requires draft_window > 0"),
            ({"draft_window": "1"}, "invalid draft_window / draft_sink_tokens"),
            ({"draft_window": "64", "draft_sink_tokens": "40"}, "invalid draft_window / draft_sink_tokens"),
            ({"draft_window": "-8"}, "invalid draft_window metadata"),
            ({"draft_window": "64", "draft_sink_tokens": "four"}, "invalid draft_sink_tokens metadata"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                pack_draft_head.check_draft_window(meta)

    def test_eagle_v52_exports_the_effective_window_and_sink_count(self):
        embed = torch.randn(4, eagle_head.DIM)
        ids = torch.tensor([0, 2])
        norm = torch.ones(eagle_head.DIM)
        with self.assertRaisesRegex(ValueError, "draft_window must be 0 or at least 2"):
            ev52.EagleV52Head(ids, embed, embed, norm, draft_window=1)
        with tempfile.TemporaryDirectory() as tmp:
            for window, sinks in ((0, 0), (2, 1)):
                with self.subTest(window=window):
                    head = ev52.EagleV52Head(ids, embed, embed, norm, draft_window=window)
                    self.assertEqual(head.draft_sink_tokens, sinks)
                    path = pathlib.Path(tmp) / f"window-{window}.safetensors"
                    eagle_head.export_draft_safetensors(head, path, {}, pack_w4=True)
                    packed = path.with_name(f"{path.stem}-w4.safetensors")
                    with safe_open(str(packed), framework="pt") as f:
                        self.assertEqual(int(f.metadata()["draft_window"]), window)
                        self.assertEqual(int(f.metadata().get("draft_sink_tokens", "0")), sinks)

    def test_eagle_warm_starts_from_v1_and_v2_block_keys(self):
        names = ("qkv", "o", "w13", "w2")
        matrix = lambda: nn.Linear(2, 2, bias=False)
        block = SimpleNamespace(vis_xattn=False, **{name: matrix() for name in names})
        head = SimpleNamespace(
            blocks=[block], num_layers=1, fc=matrix(), vis_kv=None,
            norm=nn.RMSNorm(2), head=matrix(),
        )
        vocab_ids = torch.tensor([0, 1])
        for version, prefix in ((1, ""), (2, "blocks.0.")):
            state = {"fc.weight": torch.eye(2), "head.weight": torch.eye(2), "norm.weight": torch.ones(2)}
            for i, name in enumerate(names):
                state[f"{prefix}{name}.weight"] = torch.full((2, 2), float(i + version))
            for load in (
                lambda: eagle_head.EagleLabHead.warm_start_from_v1(head, state),
                lambda: ev52.warm_start_refreshed_head(head, state, vocab_ids, vocab_ids, torch.eye(2)),
            ):
                with self.subTest(version=version):
                    with torch.no_grad():
                        for name in names:
                            getattr(block, name).weight.zero_()
                    load()
                    for name in names:
                        torch.testing.assert_close(getattr(block, name).weight, state[f"{prefix}{name}.weight"])

    def test_eagle_lab_export_preserves_legacy_metadata(self):
        embed = torch.randn(4, eagle_head.DIM)
        ids = torch.tensor([0, 2])
        head = eagle_head.EagleLabHead(ids, embed, embed, torch.ones(eagle_head.DIM))
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "lab.safetensors"
            eagle_head.export_draft_safetensors(head, path, {}, pack_w4=False, lab_metadata=True)
            with safe_open(str(path), framework="pt") as f:
                self.assertEqual(f.metadata()["n_feat_layers"], "3")
                self.assertNotIn("draft_window", f.metadata())
            self.assertFalse(path.with_name("lab-w4.safetensors").exists())

    def test_eagle_sparse_features_follow_requested_layer_order(self):
        weights = SimpleNamespace(weight=torch.eye(2))
        attention = SimpleNamespace(wqkv=weights, wo=weights, sinks=None)
        ffn = SimpleNamespace(w13=weights, w2=weights)
        model = SimpleNamespace(
            config=SimpleNamespace(n_layers=3, img_id=1, image_cls_token_id=0, img_end_id=2, norm_eps=1e-5),
            layers={str(i): SimpleNamespace(attention=attention, feed_forward=ffn) for i in range(3)},
            freqs_cis=None, freqs_cis_golden=None, img_projector=weights,
            tok_embeddings=nn.Embedding.from_pretrained(torch.zeros(4, 2)),
            norm=nn.RMSNorm(2),
        )
        student = SimpleNamespace(model=model, kv_q8_layers=set(), rot_mats_t=None, rot_mats=None)
        tokens = torch.tensor([[0, 1, 2, 3]])
        item = {
            "tokens": tokens,
            "pos_t": torch.arange(4).reshape(1, -1),
            "pos_hw": torch.zeros(1, 4, 2),
            "valid_patches": torch.zeros(1, 2),
            "prompt_len": 3,
            "targets": torch.tensor([3]),
        }
        with (
            patch.object(ev5.tq, "precompute_rope_real", return_value=(None, None)),
            patch.object(ev5.tq, "_compiled_student_layer_split", side_effect=lambda h, *_: h + 1),
        ):
            text, image, _, _, _ = ev5.extract_student_features_sparse(
                student, None, item, (2, 0, 1), torch.tensor([0]), torch.eye(2), torch.device("cpu"),
                need_probs=False, need_img_feats=True,
            )
        expected = torch.tensor([[3., 3., 1., 1., 2., 2.]])
        torch.testing.assert_close(text, expected)
        torch.testing.assert_close(image, expected)

    def test_eagle_v5_v2_metadata_and_pack_draft_head_3layer_v2_and_duplicate_layers(self):
        from safetensors.torch import load_file, save_file

        embed = torch.randn(8, eagle_head.DIM)
        norm = torch.ones(eagle_head.DIM)
        ids = torch.tensor([0, 2, 5])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)

            # 1. 3-layer v2 head (`feature_layers=(0, 10, 21)`, `draft_sink_tokens=4`):
            #    The exporter stamps `n_feat_layers="3"` & `draft_sink_tokens="4"`,
            #    and pack_draft_head preserves `falcon-ocr-draft-head-w4g32-v2`.
            head_v2_3l = ev52.EagleV52Head(
                ids,
                embed,
                embed,
                norm,
                feature_layers=(0, 10, 21),
                num_layers=1,
                vis_mode="none",
                draft_window=1024,
                draft_sink_tokens=4,
            )
            fp32_3l = tmp_p / "v2-3l.safetensors"
            eagle_head.export_draft_safetensors(head_v2_3l, fp32_3l, {}, pack_w4=True)
            with safe_open(str(fp32_3l), framework="pt") as f:
                meta_fp32 = f.metadata()
                self.assertEqual(meta_fp32.get("format"), "falcon-ocr-draft-head-v2")
                self.assertEqual(meta_fp32.get("layers"), "0,10,21")
                self.assertEqual(meta_fp32.get("n_feat_layers"), "3")
                self.assertEqual(meta_fp32.get("draft_window"), "1024")
                self.assertEqual(meta_fp32.get("draft_sink_tokens"), "4")

            packed_3l = tmp_p / "v2-3l-w4.safetensors"
            self.assertTrue(packed_3l.exists())
            with safe_open(str(packed_3l), framework="pt") as f:
                meta_w4 = f.metadata()
                self.assertEqual(meta_w4.get("format"), "falcon-ocr-draft-head-w4g32-v2")
                self.assertEqual(meta_w4.get("n_feat_layers"), "3")
                self.assertEqual(meta_w4.get("draft_sink_tokens"), "4")
                self.assertIn("qkv.qweight", f.keys())

            # 2. 4-layer v2 head with `draft_sink_tokens=0` stamps `n_feat_layers="4"` and omits `draft_sink_tokens`.
            head_v2_4l = eagle_head.EagleLabHead(
                ids,
                embed,
                embed,
                norm,
                feature_layers=(2, 11, 19, 21),
                num_layers=1,
                vis_mode="none",
                draft_window=0,
            )
            fp32_4l = tmp_p / "v2-4l.safetensors"
            eagle_head.export_draft_safetensors(head_v2_4l, fp32_4l, {}, pack_w4=True)
            with safe_open(str(fp32_4l), framework="pt") as f:
                self.assertEqual(f.metadata().get("n_feat_layers"), "4")
                self.assertNotIn("draft_sink_tokens", f.metadata())

            # 3. Duplicate layers, empty layers, and mismatched n_feat_layers are rejected by pack_draft_head.
            state_3l = load_file(str(fp32_3l))
            dup_src = tmp_p / "dup.safetensors"
            save_file(
                state_3l,
                str(dup_src),
                metadata={"format": "falcon-ocr-draft-head-v2", "image": "false", "layers": "2,11,11", "n_feat_layers": "3"},
            )
            with self.assertRaisesRegex(ValueError, "duplicate"):
                pack_draft_head.pack(dup_src, tmp_p / "dup-w4.safetensors")

            mismatch_src = tmp_p / "mismatch.safetensors"
            save_file(
                state_3l,
                str(mismatch_src),
                metadata={"format": "falcon-ocr-draft-head-v2", "image": "false", "layers": "0,10,21", "n_feat_layers": "4"},
            )
            with self.assertRaisesRegex(ValueError, "n_feat_layers"):
                pack_draft_head.pack(mismatch_src, tmp_p / "mismatch-w4.safetensors")

            empty_src = tmp_p / "empty.safetensors"
            save_file(
                state_3l,
                str(empty_src),
                metadata={"format": "falcon-ocr-draft-head-v2", "image": "false", "layers": ""},
            )
            with self.assertRaisesRegex(ValueError, "at least one feature layer"):
                pack_draft_head.pack(empty_src, tmp_p / "empty-w4.safetensors")

    def test_manifest_only_corpus_hash_matches_rotated_candidate(self):
        from PIL import Image

        # Corpus hashes put the top-left comparison in the high bit.
        # The only descending edge is in the second row, third column.
        image = Image.new("L", (9, 8))
        image.putpixel((2, 1), 255)
        with tempfile.TemporaryDirectory() as tmp:
            manifest = pathlib.Path(tmp) / "protected.json"
            manifest.write_text(json.dumps([{"difference_hash_64": "0020000000000000"}]))
            protected = blti.DecontamBlocklist.build(protected_manifests=[manifest])
            hashes = blti.compute_4rot_dhashes(image.transpose(Image.Transpose.ROTATE_90))
            self.assertEqual(protected.match_fingerprints_batch([("other", hashes)]), ["dhash_exact"])

    def test_finished_teacher_loop_between_periodic_probes(self):
        # At token 128 the last repeat is incomplete. EOS follows it before
        # the next probe, so the final scan must check the odd start offset.
        for repeats, looped in [(31, False), (32, True)]:
            tokens = [401] + [45, 46, 47, 48] * repeats + [263]
            self.assertEqual(blti.evaluate_loop_status(tokens, finished=True, early_looped=False), looped)


if __name__ == "__main__":
    unittest.main()
