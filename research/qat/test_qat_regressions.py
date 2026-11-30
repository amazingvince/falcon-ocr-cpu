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

from research.qat import train_qat as tq, train_qat_v2 as v2, train_draft_qat as draft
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
                draft.export_safetensors(model, path, {})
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


if __name__ == "__main__":
    unittest.main()
