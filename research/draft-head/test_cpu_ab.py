"""Regression checks for the speculative drafter comparison's result handling."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("cpu_ab", Path(__file__).with_name("cpu_ab.py"))
assert SPEC is not None and SPEC.loader is not None
cpu_ab = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cpu_ab)


class CpuAb(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.pages = self.root / "pages.txt"
        self.pages.write_text("first.png\nsecond.png\n", encoding="utf-8")
        self.out = self.root / "out"
        self.stderr = io.StringIO()
        self.commands: list[list[str]] = []

    def _run(self, *, baseline_code=0, baseline_pages=None, arm_code=0, extra=()) -> int:
        written: dict[str, int] = {}
        page = {"token_ids": [1], "output_tokens": 1, "timings": {"decode_ms": 1.0, "total_ms": 2.0}}

        def call(command, *, stdout, stderr):
            self.commands.append(command)
            baseline = Path(stdout.name).name.startswith("nospec-")
            code = baseline_code if baseline else arm_code
            inputs = command[command.index("run") + 1:command.index("--max-new-tokens")]
            count = 0 if code else len(inputs)
            key = str(stdout.name)
            if baseline and baseline_pages is not None:
                count = min(count, max(0, baseline_pages - written.get(key, 0)))
            written[key] = written.get(key, 0) + count
            for _ in range(count):
                stdout.write(json.dumps(page) + "\n")
            return code

        args = ["--pages", str(self.pages), "--head", "unused", "--out", str(self.out),
                "--rounds", "1", "--arm", "alternative=--speculate 0", *extra]
        with patch.object(cpu_ab.subprocess, "call", side_effect=call), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(self.stderr):
            return cpu_ab.main(args)

    def test_unusable_run_cannot_report_token_identity(self) -> None:
        cases = [
            ("failed baseline", {"baseline_code": 1}, "nospec"),
            ("empty baseline", {"baseline_pages": 0}, "0 of 2 pages"),
            ("short baseline", {"baseline_pages": 1}, "1 of 2 pages"),
            ("failed comparison", {"arm_code": 1}, "alternative"),
        ]
        for name, options, message in cases:
            with self.subTest(name=name):
                self.stderr = io.StringIO()
                self.assertEqual(self._run(**options), 1)
                self.assertIn(message, self.stderr.getvalue())
                self.assertFalse((self.out / "summary.json").exists())

    def test_valid_runs_compare_all_pages(self) -> None:
        self.assertEqual(self._run(), 0)
        summary = json.loads((self.out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(set(summary), {"nospec", "alternative"})
        self.assertTrue(all(row["tokens_identical_to_nospec"] for row in summary.values()))
        self.assertTrue(all(row["tokens"] == 2 for row in summary.values()))

    def test_current_and_legacy_commands(self) -> None:
        for name, legacy in (("current", False), ("legacy", True)):
            with self.subTest(name=name):
                self.setUp()
                binary = str(self.root / "legacy")
                extra = ("--arm", f"alternative=@@{binary} --speculate 0") if legacy else ()
                self.assertEqual(self._run(extra=extra), 0)
                commands = [command for command in self.commands if command[0] == binary] if legacy else self.commands
                self.assertEqual(len(commands), 1 if legacy else 4)
                for command in commands:
                    if legacy:
                        self.assertIn("--document-drafts=false", command)
                        self.assertNotIn("--no-config", command)
                        self.assertNotIn("--json", command)
                    else:
                        self.assertNotIn("--document-drafts=false", command)
                        self.assertIn("--no-config", command)
                        self.assertIn("--json", command)
                    inputs = command[command.index("run") + 1:command.index("--max-new-tokens")]
                    if legacy:
                        self.assertEqual(inputs, ["first.png", "second.png"])
                    else:
                        self.assertEqual(len(inputs), 1)

    def test_current_arm_stops_at_its_first_failed_image(self) -> None:
        self.assertEqual(self._run(arm_code=1), 1)
        self.assertEqual(len(self.commands), 3)

    def test_zero_rounds_are_a_usage_error(self) -> None:
        with self.assertRaises(SystemExit) as error:
            self._run(extra=("--rounds", "0"))
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.commands)

    def test_empty_page_list_is_a_usage_error(self) -> None:
        self.pages.write_text("\n", encoding="utf-8")
        with self.assertRaises(SystemExit) as error:
            self._run()
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.commands)


if __name__ == "__main__":
    unittest.main()
