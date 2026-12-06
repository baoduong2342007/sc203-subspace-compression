"""Optional reference-tool checks; core CI needs no SciPy/sklearn."""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

validator = None
if importlib.util.find_spec("scipy") and importlib.util.find_spec("sklearn"):
    spec = importlib.util.spec_from_file_location(
        "validate_metrics", Path(__file__).resolve().parents[1] / "scripts/validate_metrics.py"
    )
    validator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validator)


@unittest.skipIf(validator is None, "Optional metric references require SciPy and scikit-learn")
class ValidationScriptTests(unittest.TestCase):
    def test_invalid_prediction_contracts(self):
        base = next(validator.fixtures())[1]
        for field, value in (
            ("image_ids", np.array(["duplicate", "duplicate"])),
            ("image_ids", np.array(["", "other"])),
            ("image_scores", np.array([np.nan, 1])),
            ("maps", np.zeros((2, 3, 3))),
            ("labels", np.array([0, 2])),
            ("labels", np.array([0, 0])),
            ("masks", np.full((2, 2, 2), 2)),
        ):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                validator.validate_prediction({**base, field: value})
        with self.assertRaises(ValueError):
            validator.validate_prediction({"labels": [0, 1]})

    def test_undefined_comparisons_remain_null(self):
        rows = []
        self.assertTrue(validator.check(rows, "undefined", "auroc", None, None))
        self.assertIsNone(rows[0]["actual"])
        self.assertFalse(validator.check(rows, "mismatch", "auroc", 0.5, None))

    def test_cli_mismatch_saves_replay_and_preserves_output(self):
        name, data = next(validator.fixtures())
        original = validator.evaluate

        def wrong(*args):
            return {**original(*args), "image_auroc": 0.25}

        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "result"
            argv = ["validate_metrics.py", "--out", str(output)]
            with (
                patch("sys.argv", argv),
                patch.object(validator, "fixtures", return_value=iter([(name, data)])),
                patch.object(validator, "evaluate", wrong),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(validator.main(), 1)
            self.assertEqual(json.loads((output / "summary.json").read_text())["failed"], 1)
            with np.load(output / f"failure_{name}.npz", allow_pickle=False) as replay:
                np.testing.assert_array_equal(replay["masks"], data["masks"])
            previous = (output / "summary.json").read_bytes()
            with patch("sys.argv", argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    validator.main()
            self.assertEqual(raised.exception.code, 2)
            self.assertEqual((output / "summary.json").read_bytes(), previous)

    def test_cli_invalid_archive_records_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            archive = Path(temp) / "invalid.npz"
            np.savez(archive, labels=[0, 1])
            output = Path(temp) / "result"
            argv = ["validate_metrics.py", "--out", str(output), "--predictions", str(archive)]
            with (
                patch("sys.argv", argv),
                patch.object(validator, "fixtures", return_value=iter([])),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(validator.main(), 1)
            rows = json.loads((output / "comparisons.json").read_text())
            self.assertIn("Missing prediction fields", rows[-1]["reason"])
