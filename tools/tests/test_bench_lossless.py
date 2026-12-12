"""Tests for parity checks and slot timing summaries without model weights."""

import unittest
from copy import deepcopy

from tools.bench_lossless import summarize, verify


class Comparison(unittest.TestCase):
    def setUp(self):
        self.row = {
            "path": "test.png",
            "mode": "fast",
            "route": {"safety_net": {"finish_reason": "length", "total_ms": 1}},
            "escalated_from": {"mode": "w4", "total_ms": 3},
            "token_ids": [1, 2],
            "output_tokens": 2,
            "finish_reason": "eos",
            "timings": {"total_ms": 20, "time_to_first_token_ms": 4, "decode_ms": 12, "prefill_ms": 4},
        }

    def test_timing_is_ignored_but_decisions_are_not(self):
        candidate = deepcopy(self.row)
        candidate["route"]["safety_net"]["total_ms"] = 2
        verify([self.row], [candidate])
        candidate["route"]["safety_net"]["finish_reason"] = "repetition"
        with self.assertRaisesRegex(ValueError, "route"):
            verify([self.row], [candidate])
        for key, changed in (("token_ids", [1, 3]), ("finish_reason", "length"), ("escalated_from", None)):
            with self.assertRaisesRegex(ValueError, key):
                verify([self.row], [dict(self.row, **{key: changed})])
        with self.assertRaises(ValueError):
            verify([self.row], [])

    def test_slot_percentiles_keep_prior_and_safety_net_separate(self):
        second = deepcopy(self.row)
        second["timings"]["total_ms"] = 40
        del second["escalated_from"]
        del second["route"]
        timing = summarize([self.row, second])
        self.assertEqual(timing["page_ms"], {"n": 2, "p50": 30, "p95": 40})
        self.assertEqual(timing["prior_w4_ms"]["n"], 1)
        self.assertEqual(timing["safety_net_ms"]["p50"], 1)
