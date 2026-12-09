"""Regression checks for the Falcon QAT train/export/validation paths."""
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import load_file

from research.qat import train_qat as tq, train_qat_v2 as v2, train_qat_v3_sparse as sp, train_draft_qat as draft
from research.qat import eagle_head, trim_draft_vocab
from research.qat.crop_views import paired_split, margin_box
from research.qat import paired_run
from research.qat.pack_draft_head import pack
from eagle3 import q8_prefix_row
from PIL import Image, ImageDraw


class QatRegressions(unittest.TestCase):
    def test_paired_resume_restores_optimizer_and_remaining_views(self):
        model = nn.Linear(3, 2)
        opt = torch.optim.AdamW(model.parameters(), lr=.01)
        schedule = torch.optim.lr_scheduler.StepLR(opt, 1, gamma=.8)
        x = torch.full((4, 3), 1.)
        def update():
            opt.zero_grad()
            model(x).sum().backward()
            opt.step()
            schedule.step()
        update()
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "state.pt"
            paired_run.save(checkpoint, model, opt, schedule, "fixture", 1, 4, .01)
            update()
            expected = model.weight.detach().clone()
            self.assertEqual(paired_run.restore(checkpoint, model, opt, schedule, "fixture"), (1, 4, .01))
            update()
            self.assertTrue(torch.equal(expected, model.weight))
        order = paired_run.view_order(11, 42, 0)
        self.assertEqual(paired_run.view_order(11, 42, 4), order[4:])
        self.assertCountEqual(order, range(11))

    def test_frozen_fp32_head_streams_the_full_kl_gradient(self):
        torch.manual_seed(23)
        teacher_w = torch.randn(17, 5)
        student_w = torch.randn(17, 5)
        teacher = SimpleNamespace(head_logits=lambda x: x @ teacher_w.T)
        student = SimpleNamespace(model=SimpleNamespace(output=SimpleNamespace(weight=student_w)))
        h = torch.randn(7, 5, requires_grad=True)
        target_h = torch.randn_like(h)
        loss, _, flips, n = tq.frozen_head_kl(student, teacher, h, target_h, 3)
        actual = torch.autograd.grad(loss, h)[0]
        a, b = h @ student_w.T, teacher.head_logits(target_h)
        expected = torch.nn.functional.kl_div(a.log_softmax(-1), b.softmax(-1), reduction="batchmean")
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(actual, torch.autograd.grad(expected, h)[0])
        self.assertEqual((flips, n), (int((a.argmax(-1) != b.argmax(-1)).sum()), len(h)))

    def test_whole_page_holdout_and_both_training_views(self):
        records = [dict(id=f"{name}/{i}") for name in ("a", "b", "c") for i in range(5)]
        train, val = paired_split(records, 5, 42)
        self.assertEqual((train, val), paired_split(records, 5, 42))
        self.assertEqual(len(val), 5)
        remaining = {r["id"] for r in records} - {r["id"] for r in val}
        self.assertCountEqual([(r["id"], r["crop_view"]) for r in train],
                              [(i, crop) for i in remaining for crop in (False, True)])
        image = Image.new("RGB", (256, 200), "white")
        self.assertIsNone(margin_box(image))
        ImageDraw.Draw(image).rectangle((65, 56, 185, 144), fill="black")
        self.assertEqual(margin_box(image), (41, 32, 210, 169))

    def test_draft_qat_grids_and_verified_kv_have_straight_through_gradients(self):
        kv = torch.tensor([[127., 0.5, -0.5], [0., 0., 0.]], requires_grad=True)
        qkv = q8_prefix_row(kv)
        self.assertEqual(qkv.tolist(), [[127., 1., -1.], [0., 0., 0.]])
        qkv.sum().backward()
        self.assertTrue(torch.equal(kv.grad, torch.ones_like(kv)))
        for inputs in (32, 65):
            layer = nn.Linear(inputs, 2, bias=False)
            net = nn.Sequential(layer)
            qat = draft.DraftQAT(net)
            before = layer.weight.detach().clone()
            qat.refresh()
            x = torch.randn(3, inputs)
            def probe(model, feats, tokens, image, start, width, steps, *, q8_prefix):
                self.assertTrue(q8_prefix)
                return model(feats)
            with patch.object(draft, "unroll", side_effect=probe):
                y = qat.quantized_forward(x, None, 0, 3, 1)
                torch.testing.assert_close(y, x @ draft.deployment_weight(before).T)
                y.sum().backward()
            self.assertTrue(torch.equal(before, layer.weight))
            torch.testing.assert_close(layer.weight.grad, x.sum(0).expand(2, -1))

    def test_end_marker_is_causal_for_both_masks(self):
        seq = torch.tensor([10, 91, 12, 12, 92, 13])
        i = torch.arange(len(seq))
        expected = (i[:, None] >= i) | (((i >= 1) & (i < 4))[:, None] & ((i >= 1) & (i < 4)))
        with patch.object(tq, "create_block_mask", side_effect=lambda predicate, **kwargs: predicate):
            for make in (tq.make_full_mask, tq.make_prefill_mask):
                predicate = make(seq, 91, 92, seq.device)
                self.assertTrue(torch.equal(expected, predicate(0, 0, i[:, None], i)))

    def test_full_verifier_argmax_and_conditional_shortlist(self):
        hidden = torch.eye(2)
        output = torch.tensor([[2., 1.], [3., 0.], [0., 2.], [3., 1.]])
        vocab = torch.tensor([2, 0])
        ids, probs = draft.verifier_targets(hidden, output, vocab, need_probs=True, chunk_size=1)
        self.assertEqual(ids.tolist(), [1, 2])  # OOV winner and global tie order
        torch.testing.assert_close(probs, (hidden @ output.T)[:, vocab].softmax(-1).bfloat16())
        self.assertIsNone(draft.verifier_targets(hidden, output, vocab, need_probs=False)[1])

    def test_acceptance_stops_after_departing_from_recorded_prefix(self):
        model = nn.Module()
        model.embedding = nn.Embedding(2, 1)
        model.register_buffer("vocab_ids", torch.tensor([0, 1]))
        n, steps = 9, 3
        cache = [(torch.zeros(n, 1), torch.zeros(n, dtype=torch.long), torch.ones(n, dtype=torch.long))]
        def propose(model, features, tokens, image, start, width, depth, *, q8_prefix):
            self.assertTrue(q8_prefix)
            logits = torch.tensor([[0., 8.]]).expand(width, -1)
            return [logits] * depth, None
        with patch.object(draft, "unroll", side_effect=propose):
            acc, accepted, gated = draft.evaluate_draft(model, cache, steps, torch.device("cpu"))
        self.assertEqual(acc, [1.] * steps)
        self.assertEqual(accepted, 1.)
        self.assertEqual(gated["confidence_0.45"]["verified_per_base"], 1.)
        self.assertEqual(gated["confidence_0.45"]["proposed_per_base"], 21/8)

    def test_draft_safetensors_round_trip(self):
        embed = torch.randn(5, draft.DIM)
        norm = torch.ones(draft.DIM)
        ids = torch.tensor([4, 0, 2])
        model = draft.DraftHead(ids, embed, embed, image=False, final_norm=norm)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "head.safetensors"
            for factored in (False, True):
                if factored:
                    model.head = nn.Sequential(nn.Linear(draft.DIM, 64, bias=False), nn.Linear(64, 3, bias=False))
                eagle_head.export_draft_safetensors(model, path, {}, pack_w4=False)
                state = load_file(str(path))
                packed = Path(tmp) / "draft-w4.safetensors"
                pack(path, packed)
                with safe_open(str(packed), framework="pt") as f:
                    self.assertTrue(torch.equal(f.get_tensor("vocab_ids"), state["vocab_ids"]))
                    self.assertIn("head_down.qweight" if factored else "head.qweight", f.keys())
                loaded = draft.restore_head(state, embed, embed, norm)
                for key, value in model.state_dict().items():
                    self.assertTrue(torch.equal(value, loaded.state_dict()[key]), key)
            state["vocab_ids"] = torch.tensor([2, 2, 4])
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                draft.restore_head(state, embed, embed, norm)

    def test_per_projection_lsq_export_and_resume(self):
        model = nn.Module()
        model.config = SimpleNamespace(n_layers=1)
        layer = nn.Module()
        layer.attention = nn.Module()
        layer.feed_forward = nn.Module()
        for suffix in v2.BODY_MATRIX_NAMES:
            parent, name = suffix.split(".")
            setattr(getattr(layer, parent), name, nn.Linear(64, 64, bias=False))
        layer.attention.sinks = nn.Parameter(torch.zeros(2))
        model.layers = nn.ModuleDict({"0": layer})
        model.img_projector = nn.Linear(2, 64, bias=False)
        model.norm = nn.RMSNorm(64)
        policy = v2.matrix_policy(1, set(), "layers.0.attention.wo")
        bank = v2.LSQQuantBank(model, set(), w8_matrices=policy)
        with torch.no_grad():
            bank.scales["L0_wqkv"].mul_(1.012345)
        student = v2.QATFalconV2(model, None, set(), {0}, torch.eye(32)[None], bank, w8_matrices=policy)
        self.assertEqual(student.weight_modes[0], (1, 3, 1, 1))
        with tempfile.TemporaryDirectory() as tmp:
            master, overlay = (Path(tmp) / name for name in ("best_model.safetensors", "best_w4_mixed.safetensors"))
            v2.save_student_fp32(student, master, {"lsq": "true"})
            v2.save_mixed_overlay(student, overlay)
            with safe_open(str(overlay), framework="pt") as src:
                self.assertEqual(src.metadata()["w8_matrices"], "layers.0.attention.wo")
                self.assertEqual(src.metadata()["kv_q8_layers"], "0")
                # No digest was given, so none is recorded: the Rust loader
                # then refuses the overlay on a verified load.
                self.assertNotIn("source_sha256", src.metadata())
            stamped = Path(tmp) / "stamped_w4_mixed.safetensors"
            v2.save_mixed_overlay(student, stamped, "abc123def456")
            with safe_open(str(stamped), framework="pt") as src_stamped:
                self.assertEqual(src_stamped.metadata().get("source_sha256"), "abc123def456")
            with safe_open(str(overlay), framework="pt") as src:
                self.assertIn("layers.0.attention.wo.w8_codes", src.keys())
                self.assertNotIn("layers.0.attention.wo.qweight", src.keys())
                packed = src.get_tensor("layers.0.attention.wqkv.qweight").view(64, 2, 16)
                q = torch.cat([packed & 15, packed >> 4], -1).float()
                s, z = (src.get_tensor("layers.0.attention.wqkv." + key).float().unsqueeze(-1)
                        for key in ("scales", "zeros"))
                expected = v2.fake_quant_w4g32_lsq(layer.attention.wqkv.weight, bank.scales["L0_wqkv"], bank.zeros["L0_wqkv"])
                torch.testing.assert_close((q * s + z).reshape_as(expected), expected, atol=1e-7, rtol=0)
            with safe_open(str(master), framework="pt") as src:
                meta = src.metadata()
            for resume_meta in (meta, {"lsq": "true"}):
                restored = v2.LSQQuantBank(model, set())
                v2.restore_lsq(restored, master, resume_meta, policy)
                expected = bank.scales["L0_wqkv"]
                if "lsq_sha256" not in resume_meta:
                    expected = expected.bfloat16().float()
                self.assertTrue(torch.equal(restored.scales["L0_wqkv"], expected))
            with self.assertRaisesRegex(ValueError, "does not match"):
                v2.restore_lsq(restored, master, {**meta, "lsq_sha256": "incorrect"}, policy)
            old_scales = bank.scales["L0_wqkv"].detach().clone()
            with torch.no_grad():
                bank.scales["L0_wqkv"].add_(1)
            v2.save_student_fp32(student, master, {"lsq": "true"})
            with safe_open(str(master), framework="pt") as src:
                newer = src.metadata()
            self.assertNotEqual(newer["lsq_slot"], meta["lsq_slot"])
            v2.restore_lsq(restored, master, newer, policy)
            self.assertTrue(torch.equal(restored.scales["L0_wqkv"], bank.scales["L0_wqkv"]))
            v2.restore_lsq(restored, master, meta, policy)
            self.assertTrue(torch.equal(restored.scales["L0_wqkv"], old_scales))

    def test_blank_patch_keep_mask_matches_rust_histogram_and_halo_rules(self):
        import numpy as np

        def make_pv_pm(rgb_u8: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
            h, w, _ = rgb_u8.shape
            # Match Rust `preprocess/mod.rs` normalization: `(f32(f64(v)/255.0) - 0.5) / 0.5`.
            scaled = (rgb_u8.astype(np.float64) / 255.0).astype(np.float32)
            norm = (scaled - 0.5) / 0.5
            pv = torch.from_numpy(norm)[None, None]
            pm = torch.ones((1, 1, h, w), dtype=torch.bool)
            return pv, pm

        # 1. Exact float32 round-trip at `bg = 255` boundary (`255 - 23 = 232` is NOT ink;
        #    truncating `254.99998 -> 254` or miscomputing percentile would shift the threshold).
        page_boundary = np.full((64, 64, 3), 255, dtype=np.uint8)
        page_boundary[20, 36] = 232  # contrast 23 < 24 -> no ink; only stride anchors kept
        pv_b, pm_b = make_pv_pm(page_boundary)
        mask_b = sp.compute_keep_patch_mask_from_pv(pv_b, pm_b, "safe")
        expected_b = [i == 0 for i in range(16)]  # only (0, 0) anchor on 4x4 grid with stride=4
        self.assertEqual(mask_b.tolist(), expected_b)

        # 2. Deterministic 64x64 (4x4 patches) page with single ink patch at (py=1, px=2):
        #    Matches the exact synthetic grid tested in Rust `preprocess::tests`.
        page = np.full((64, 64, 3), 245, dtype=np.uint8)
        page[20, 36] = 20
        pv, pm = make_pv_pm(page)
        safe_mask = sp.compute_keep_patch_mask_from_pv(pv, pm, "safe")
        expected_safe = [
            True, True, True, True,
            False, True, True, True,
            False, True, True, True,
            False, False, False, False,
        ]
        self.assertEqual(safe_mask.tolist(), expected_safe)

        aggr_mask = sp.compute_keep_patch_mask_from_pv(pv, pm, "aggr")
        expected_aggr = [
            True, False, False, True,
            False, False, True, False,
            False, False, False, False,
            True, False, False, True,
        ]
        self.assertEqual(aggr_mask.tolist(), expected_aggr)

        # 3. Sparse anchor-only page (< 15% kept: 4 / 36 = 11.1% on 96x96 pure-white page).
        white_96 = np.full((96, 96, 3), 255, dtype=np.uint8)
        pv_w, pm_w = make_pv_pm(white_96)
        sparse_mask = sp.compute_keep_patch_mask_from_pv(pv_w, pm_w, "safe")
        self.assertIsNotNone(sparse_mask)
        self.assertEqual(int(sparse_mask.sum()), 4)
        expected_sparse = [(r % 4 == 0 and c % 4 == 0) for r in range(6) for c in range(6)]
        self.assertEqual(sparse_mask.tolist(), expected_sparse)

        # 4. Dark background (`bg < 160`) and fully dense pages return `None`.
        dark = np.full((64, 64, 3), 40, dtype=np.uint8)
        self.assertIsNone(sp.compute_keep_patch_mask_from_pv(*make_pv_pm(dark), "safe"))
        dense = np.full((32, 32, 3), 245, dtype=np.uint8)
        for py in range(2):
            for px in range(2):
                dense[py * 16 + 2, px * 16 + 2] = 10
        self.assertIsNone(sp.compute_keep_patch_mask_from_pv(*make_pv_pm(dense), "safe"))

    def test_pack_sparse_view_keeps_coords_paired_and_rejects_mismatch(self):
        import numpy as np

        cfg = SimpleNamespace(temporal_patch_size=1, spatial_patch_size=16, img_id=99)
        raw = np.full((32, 32, 3), 255, dtype=np.uint8)
        pv = torch.from_numpy(((raw.astype(np.float32) / 255.0) - 0.5) / 0.5)[None, None]
        pm = torch.ones((1, 1, 32, 32), dtype=torch.bool)
        tokens = torch.tensor([[1, 99, 99, 99, 99, 2]], dtype=torch.long)
        pos_t = torch.tensor([[0, 1, 1, 1, 1, 2]], dtype=torch.long)
        pos_hw = torch.tensor([[[float("nan"), float("nan")], [-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0], [float("nan"), float("nan")]]])
        batch = {"tokens": tokens, "pos_t": pos_t, "pos_hw": pos_hw, "pixel_values": pv, "pixel_mask": pm}
        out = sp.pack_sparse_view(cfg, batch, [7, 8], "safe")
        # On 2x2 pure white with safe (stride=4), only patch (0,0) at [-1, -1] is kept.
        self.assertEqual(out["valid_patches"].shape[0], 1)
        self.assertEqual(out["tokens"][0, : out["prompt_len"]].tolist(), [1, 99, 2])
        self.assertEqual(out["pos_hw"][0, 1].tolist(), [-1.0, -1.0])

        bad_batch = dict(batch, tokens=torch.tensor([[1, 99, 99, 2]], dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "img_id count"):
            sp.pack_sparse_view(cfg, bad_batch, [7], "safe")

    def test_mode_seeking_loss_uses_frozen_fp32_head_and_trim_vocab_handles_none_meta(self):
        import json
        import sys
        from safetensors.numpy import save_file as save_np
        import numpy as np

        torch.manual_seed(7)
        fp32_w = torch.randn(11, 4, dtype=torch.float32)
        bf16_corrupted = torch.zeros(11, 4, dtype=torch.bfloat16)
        teacher = SimpleNamespace(
            fp32_output_weight=fp32_w,
            model=SimpleNamespace(output=SimpleNamespace(weight=bf16_corrupted)),
        )
        student = SimpleNamespace(model=SimpleNamespace(output=SimpleNamespace(weight=fp32_w)))
        sh = torch.randn(5, 4, dtype=torch.bfloat16, requires_grad=True)
        th = torch.randn(5, 4, dtype=torch.bfloat16)
        loss, fkl_s, _, _, flips, n, _, _ = sp.mode_seeking_loss(
            student, teacher, sh, th, fkl_w=0.5, rkl_w=0.3, hard_ce_w=0.2, chunk=2
        )
        t_lg = th.float() @ fp32_w.T
        s_lg = sh.float() @ fp32_w.T
        t_lp = t_lg.log_softmax(-1)
        s_lp = s_lg.log_softmax(-1)
        expected = (
            0.5 * (t_lp.exp() * (t_lp - s_lp)).sum(-1)
            + 0.3 * (s_lp.exp() * (s_lp - t_lp)).sum(-1)
            + 0.2 * torch.nn.functional.cross_entropy(s_lg, t_lg.argmax(-1), reduction="none")
        ).mean()
        torch.testing.assert_close(loss, expected)
        self.assertEqual(n, 5)
        self.assertEqual(flips, int((s_lg.argmax(-1) != t_lg.argmax(-1)).sum()))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            head_p = tmp_p / "head.safetensors"
            idx_p = tmp_p / "index.jsonl"
            out_dir = tmp_p / "trimmed"
            save_np(
                {
                    "vocab_ids": np.array([10, 20, 30, 40], dtype=np.int32),
                    "head.weight": np.arange(16, dtype=np.float32).reshape(4, 4),
                },
                str(head_p),
                metadata=None,
            )
            idx_p.write_text(json.dumps({"token_ids": [30, 30, 10, 40, 40, 40]}) + "\n", encoding="utf-8")
            with patch.object(sys, "argv", ["trim_draft_vocab.py", "--head", str(head_p), "--index", str(idx_p), "--out", str(out_dir), "--sizes", "2"]):
                trim_draft_vocab.main()
            with safe_open(str(out_dir / "draft-2.safetensors"), framework="np") as trimmed:
                self.assertEqual(trimmed.get_tensor("vocab_ids").tolist(), [30, 40])
                self.assertEqual(trimmed.metadata()["draft_vocab"], "2")

    def test_v4_adaptive_fp32_head_tier_promotion_and_router_exclusions(self):
        import json
        import research.qat.train_qat_v4_adaptive as v4_mod

        # 1. Exact parity with Rust `router::promote_tier_for_min_patch_side`.
        self.assertEqual(v4_mod.promote_tier_for_min_patch_side(768, 1536, 31), 1024)
        self.assertEqual(v4_mod.promote_tier_for_min_patch_side(768, 1536, 32), 768)
        self.assertEqual(v4_mod.promote_tier_for_min_patch_side(768, 1536, 20), 1280)
        self.assertEqual(v4_mod.promote_tier_for_min_patch_side(1024, 1536, 20), 1280)
        self.assertEqual(v4_mod.promote_tier_for_min_patch_side(768, 1536, 16), 1536)
        self.assertEqual(v4_mod.promote_tier_for_min_patch_side(768, 1100, 1536), 768)

        # 2. `weighted_mode_seeking_loss` uses frozen FP32 `fp32_output_weight`.
        torch.manual_seed(11)
        fp32_w = torch.randn(9, 4, dtype=torch.float32)
        bf16_zero = torch.zeros(9, 4, dtype=torch.bfloat16)
        teacher = SimpleNamespace(
            fp32_output_weight=fp32_w,
            model=SimpleNamespace(output=SimpleNamespace(weight=bf16_zero)),
        )
        student = SimpleNamespace(model=SimpleNamespace(output=SimpleNamespace(weight=fp32_w)))
        sh = torch.randn(4, 4, dtype=torch.bfloat16, requires_grad=True)
        th = torch.randn(4, 4, dtype=torch.bfloat16)
        num_mask = torch.tensor([True, False, True, False, False, False, False, False, False])
        loss, _, _, _, flips, n, _, _ = sp.mode_seeking_loss(
            student, teacher, sh, th, num_mask, digit_boost=2.0, chunk=2
        )
        self.assertTrue(torch.isfinite(loss).item())
        self.assertEqual(n, 4)
        t_arg = (th.float() @ fp32_w.T).argmax(-1)
        s_arg = (sh.float() @ fp32_w.T).argmax(-1)
        self.assertEqual(flips, int((s_arg != t_arg).sum().item()))

        # 3. `train_w4_router.load_excluded_ids` parses both JSONL and JSON array manifests.
        import importlib.util
        import sys

        for mod_name in ("sklearn", "sklearn.ensemble", "sklearn.metrics", "router_features", "train_trees"):
            sys.modules.setdefault(
                mod_name,
                SimpleNamespace(
                    HistGradientBoostingClassifier=object,
                    roc_auc_score=lambda *a, **k: 0.5,
                    CAP=1536,
                    FEATURES=[],
                    export=lambda *a: {},
                    raw_score=lambda *a: 0.0,
                ),
            )
        router_script = Path(__file__).resolve().parents[1] / "adaptive-pipeline" / "train_w4_router.py"
        spec = importlib.util.spec_from_file_location("train_w4_router_mod", router_script)
        router_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(router_mod)
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "qat.jsonl"
            p2 = Path(tmp) / "dev.json"
            p1.write_text(json.dumps({"id": "doc/p1", "path": "/data/img_01.png"}) + "\n", encoding="utf-8")
            p2.write_text(json.dumps([{"id": "doc/p2", "path": "/data/img_02.png"}]), encoding="utf-8")
            excl = router_mod.load_excluded_ids([p1, p2])
            self.assertEqual(excl, {"doc/p1", "img_01.png", "doc/p2", "img_02.png"})



if __name__ == "__main__":
    unittest.main()
