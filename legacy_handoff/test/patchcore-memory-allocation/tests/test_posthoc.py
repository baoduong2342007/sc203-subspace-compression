"""Storage audit and post-hoc oracle: integrity checks and isolation from selection."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from patchcore_budget import oracle as oracle_module
from patchcore_budget.audit import audit_run
from patchcore_budget.cache import FeatureCache
from patchcore_budget.cli import main
from patchcore_budget.io import sha256
from patchcore_budget.oracle import oracle_run
from patchcore_budget.runner import run_experiment
from patchcore_budget.selection import ExperimentConfig
from patchcore_budget.synthetic import make_demo


class PostHocTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cache = make_demo(self.root / "cache")
        self.config = ExperimentConfig(
            dimensions=[4, 8, 12], fixed_dimension=8, budgets_bytes=[4096, 8192], max_bank_pool=256
        )
        self.run = self.root / "run"
        run_experiment(
            self.cache / "build.npz",
            self.cache / "calibration.npz",
            self.cache / "test.npz",
            self.run,
            self.config,
        )

    def tearDown(self):
        self.temp.cleanup()

    def oracle(self, cache=None):
        cache = cache or self.cache
        return oracle_run(
            self.run, cache / "build.npz", cache / "calibration.npz", cache / "test.npz"
        )

    def test_audit_passes_and_reports_limits(self):
        result = audit_run(self.run)
        self.assertEqual(result["status"], "pass")
        summary = result["summary"]
        self.assertEqual(summary["pool_bound"] + summary["budget_bound"], summary["feasible"])
        self.assertGreater(summary["pool_bound"], 0)  # max_bank_pool=256 binds at 8192 bytes
        self.assertIn("Limited by", (self.run / "audit.md").read_text(encoding="utf-8"))

    def test_audit_detects_tampered_model(self):
        model = next((self.run / "models").glob("joint__*.npz"))
        model.write_bytes(model.read_bytes() + b"\0" * 8192)
        result = audit_run(self.run)
        self.assertEqual(result["status"], "fail")
        self.assertTrue(any("exceeds budget" in f for f in result["failures"]))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(["audit", "--run", str(self.run)]), 1)

    def test_oracle_covers_every_feasible_candidate_without_touching_selection(self):
        protected = {
            path: sha256(path)
            for path in [self.run / "selected_configs.json", self.run / "metrics.json"]
            + sorted((self.run / "models").glob("*.npz"))
        }
        candidates, gaps = self.oracle()
        feasible = sum(row["feasible"] == "True" for row in _csv(self.run / "candidates.csv"))
        self.assertEqual(len(candidates), feasible)
        for row in gaps:
            for metric in ("image_auroc", "pixel_auroc", "aupro_0_3"):
                if row[f"gap_{metric}"] is not None:
                    self.assertGreaterEqual(row[f"gap_{metric}"], 0)
                    self.assertGreaterEqual(row[f"best_any_{metric}"], row[f"oracle_{metric}"])
        self.assertEqual({p: sha256(p) for p in protected}, protected)
        written = {p.name for p in (self.run / "oracle").iterdir()}
        self.assertEqual(written, {"candidate_metrics.csv", "oracle_gap.csv", "oracle.json"})

    def test_oracle_opens_test_only_after_reproducing_selection(self):
        events = []
        original_select, original_load = oracle_module.select_models, FeatureCache.load

        def select(*args, **kwargs):
            events.append("select")
            return original_select(*args, **kwargs)

        def load(path, split):
            events.append(split)
            return original_load(path, split)

        with (
            patch.object(oracle_module, "select_models", side_effect=select),
            patch.object(FeatureCache, "load", side_effect=load),
        ):
            self.oracle()
        self.assertLess(events.index("select"), events.index("test"))

    def test_oracle_rejects_changed_grid_before_loading_any_cache(self):
        config_path = self.run / "config.json"
        config = json.loads(config_path.read_text())
        config["dimensions"].append(2)
        config_path.write_text(json.dumps(config))
        with patch.object(FeatureCache, "load", side_effect=AssertionError("cache opened")):
            with self.assertRaisesRegex(ValueError, "config.json changed"):
                self.oracle()

    def test_oracle_rejects_changed_candidate_record_and_missing_provenance(self):
        candidates = self.run / "candidates.csv"
        original = candidates.read_bytes()
        candidates.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "candidates.csv changed"):
            self.oracle()
        candidates.write_bytes(original)
        provenance = self.run / "provenance.json"
        data = json.loads(provenance.read_text())
        del data["config_sha256_before_test"]
        provenance.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "lacks pre-test"):
            self.oracle()

    def test_oracle_rejects_changed_unselected_model_before_test(self):
        original_select, original_load = oracle_module.select_models, FeatureCache.load

        def changed(*args, **kwargs):
            result = original_select(*args, **kwargs)
            chosen = {r["candidate_key"] for r in result.selections if r["status"] == "selected"}
            key = next(k for k in result.candidate_models if k not in chosen)
            result.candidate_models[key].bank = result.candidate_models[key].bank + 1
            return result

        def load(path, split):
            if split == "test":
                raise AssertionError("Test opened before verifying all candidates")
            return original_load(path, split)

        with (
            patch.object(oracle_module, "select_models", side_effect=changed),
            patch.object(FeatureCache, "load", side_effect=load),
        ):
            with self.assertRaisesRegex(RuntimeError, "Candidate .* did not reproduce"):
                self.oracle()

    def test_oracle_refuses_other_caches_reruns_and_incomplete_runs(self):
        other = make_demo(self.root / "other", seed=1)
        with self.assertRaises(ValueError):
            self.oracle(other)
        self.oracle()
        with self.assertRaises(ValueError):
            self.oracle()
        status = self.run / "status.json"
        status.write_text(json.dumps({"status": "running"}), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.oracle()

    def test_oracle_refuses_when_selection_does_not_reproduce(self):
        config = json.loads((self.run / "config.json").read_text(encoding="utf-8"))
        config["seed"] = 7  # different bank pool, so recorded hashes cannot match
        (self.run / "config.json").write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "config.json changed"):
            self.oracle()


def _csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


if __name__ == "__main__":
    unittest.main()
