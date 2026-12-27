"""Bit and layout regressions for directed BF16 rounding."""
import unittest

import torch
from torch_reference import bf16_outward


class Bf16Rounding(unittest.TestCase):
    def test_directions_preserve_bits_and_layout(self):
        # Input, magnitude-outward, toward +inf, toward -inf.
        cases = (
            (0x00000000, 0x00000000, 0x00000000, 0x00000000),
            (0x80000000, 0x80000000, 0x80000000, 0x80000000),
            (0x3F800000, 0x3F800000, 0x3F800000, 0x3F800000),
            (0x3F800001, 0x3F810000, 0x3F810000, 0x3F800000),
            (0xBF800001, 0xBF810000, 0xBF800000, 0xBF810000),
            (0x00000001, 0x00010000, 0x00010000, 0x00000000),
            (0x80000001, 0x80010000, 0x80000000, 0x80010000),
            (0x7F800000, 0x7F800000, 0x7F800000, 0x7F800000),
            (0xFF800000, 0xFF800000, 0xFF800000, 0xFF800000),
            (0x7FC00001, 0x7FC10000, 0x7FC00000, 0x7FC00000),
            (0xFFC00001, 0xFFC10000, 0xFFC00000, 0xFFC00000),
        )
        signed = [row[0] if row[0] < 0x80000000 else row[0] - 0x100000000 for row in cases]
        values = torch.tensor(signed, dtype=torch.int32, device="cpu").view(torch.float32)
        for layout, source, repeats in (("contiguous", values, 1), ("transposed", values.repeat(2, 1).t(), 2)):
            for column, direction in enumerate((None, True, False), 1):
                with self.subTest(layout=layout, up=direction):
                    result = bf16_outward(source, direction)
                    self.assertEqual(result.dtype, torch.float32)
                    expected = [row[column] if row[column] < 0x80000000 else row[column] - 0x100000000
                                for row in cases for _ in range(repeats)]
                    self.assertEqual(result.view(torch.int32).reshape(-1).tolist(), expected)
                    self.assertEqual(result.shape, source.shape)
                    stride = (2, 1) if repeats == 2 and direction is None else source.stride()
                    self.assertEqual(result.stride(), stride)


if __name__ == "__main__":
    unittest.main()
