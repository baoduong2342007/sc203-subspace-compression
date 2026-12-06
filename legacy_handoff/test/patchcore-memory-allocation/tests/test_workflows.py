import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from patchcore_budget.analysis import build_study_report
from patchcore_budget.cache import FeatureCache, check_compatible
from patchcore_budget.cli import main
from patchcore_budget.datasets import prepare_mvtec, resolve_dataset_path
from patchcore_budget.report import build_report
from patchcore_budget.runner import reevaluate_predictions, run_experiment
from patchcore_budget.selection import ExperimentConfig
from patchcore_budget.synthetic import make_demo


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cache = make_demo(self.root / "cache")
        self.config = ExperimentConfig(dimensions=[4, 8], fixed_dimension=8, budgets_bytes=[4096])

    def tearDown(self):
        self.temp.cleanup()

    def run_model(self, out="run"):
        return run_experiment(
            self.cache / "build.npz",
            self.cache / "calibration.npz",
            self.cache / "test.npz",
            self.root / out,
            self.config,
        )

    def test_selection_persisted_before_test_open(self):
        original = FeatureCache.load

        def monitored(path, split):
            if split == "test":
                self.assertTrue((self.root / "run" / "selected_configs.json").is_file())
                self.assertTrue((self.root / "run" / "models").is_dir())
            return original(path, split)

        with patch.object(FeatureCache, "load", side_effect=monitored):
            rows = self.run_model()
        self.assertEqual(len(rows), 7)
        saved = json.loads((self.root / "run" / "provenance.json").read_text())
        self.assertTrue(saved["test_opened_after_selection"])

    def test_posthoc_candidates_persist_before_test_and_preserve_choices(self):
        baseline = self.run_model("baseline")
        original = FeatureCache.load

        def monitored(path, split):
            if split == "test":
                manifest = self.root / "posthoc" / "candidate_manifest.json"
                self.assertTrue(manifest.is_file())
                self.assertTrue(json.loads(manifest.read_text()))
            return original(path, split)

        with patch.object(FeatureCache, "load", side_effect=monitored):
            rows = run_experiment(
                self.cache / "build.npz",
                self.cache / "calibration.npz",
                self.cache / "test.npz",
                self.root / "posthoc",
                self.config,
                evaluate_all_candidates=True,
            )
        for before, after in zip(baseline, rows, strict=True):
            for field in (
                "method",
                "candidate_key",
                "model_sha256",
                "image_auroc",
                "pixel_auroc",
                "aupro_0_3",
            ):
                self.assertEqual(before[field], after[field])
        candidates = json.loads((self.root / "posthoc/candidate_metrics.json").read_text())
        for row in rows:
            match = next(c for c in candidates if c["candidate_key"] == row["candidate_key"])
            self.assertEqual(match["aupro_0_3"], row["aupro_0_3"])
        self.assertEqual(
            len(candidates),
            len(json.loads((self.root / "posthoc/candidate_manifest.json").read_text())),
        )
        summary = build_study_report([self.root / "posthoc"], self.root / "analysis")
        self.assertEqual(len(summary), 6)
        self.assertTrue((self.root / "analysis/oracle_gaps.csv").is_file())
        sensitivity = json.loads((self.root / "analysis/alpha_sensitivity.json").read_text())
        endpoints = {0: "coverage", 0.5: "joint", 1: "reconstruction"}
        for choice in sensitivity:
            if choice["reconstruction_weight"] in endpoints:
                stored = next(
                    r for r in rows if r["method"] == endpoints[choice["reconstruction_weight"]]
                )
                self.assertEqual(choice["candidate_key"], stored["candidate_key"])
        with (self.root / "posthoc/selected_configs.json").open("a") as stream:
            stream.write(" ")
        with self.assertRaisesRegex(ValueError, "manifest was changed"):
            build_study_report([self.root / "posthoc"], self.root / "tampered_analysis")

    def test_predictions_reevaluate_and_reports(self):
        rows = self.run_model()
        predictions = self.root / "run" / "predictions" / f"{rows[0]['key']}.npz"
        result = reevaluate_predictions(predictions)
        self.assertEqual(result["image_auroc"], rows[0]["image_auroc"])
        summary = build_report([self.root / "run"], self.root / "report")
        self.assertEqual(len(summary), 7)
        self.assertIn("SYNTHETIC", (self.root / "report" / "report.md").read_text())
        self.assertTrue(list((self.root / "report").glob("*.svg")))

    def test_existing_runs_are_not_overwritten(self):
        self.run_model()
        with self.assertRaises(ValueError):
            self.run_model()

    def test_duplicate_report_inputs_are_rejected(self):
        self.run_model()
        with self.assertRaises(ValueError):
            build_report([self.root / "run", self.root / "run"], self.root / "report")

    def test_wrong_split_and_overlapping_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            FeatureCache.load(self.cache / "test.npz", "build")
        a = FeatureCache.load(self.cache / "build.npz", "build")
        b = FeatureCache.load(self.cache / "calibration.npz", "calibration")
        b.image_ids[0] = a.image_ids[0]
        with self.assertRaises(ValueError):
            check_compatible(a, b)

    def test_feature_signature_mismatch_is_rejected(self):
        a = FeatureCache.load(self.cache / "build.npz", "build")
        b = FeatureCache.load(self.cache / "calibration.npz", "calibration")
        b.metadata["feature_signature"] = "other"
        with self.assertRaises(ValueError):
            check_compatible(a, b)

    def test_training_cache_rejects_labels(self):
        cache = FeatureCache.load(self.cache / "build.npz", "build")
        cache.labels = np.zeros(len(cache.features))
        with self.assertRaises(ValueError):
            cache.validate()

    def test_different_category_cache_is_rejected(self):
        a = FeatureCache.load(self.cache / "build.npz", "build")
        b = FeatureCache.load(self.cache / "calibration.npz", "calibration")
        b.metadata["category"] = "wrong_category"
        with self.assertRaises(ValueError):
            check_compatible(a, b)

    def test_failed_test_load_preserves_choices_and_marks_failed(self):
        with self.assertRaises(FileNotFoundError):
            run_experiment(
                self.cache / "build.npz",
                self.cache / "calibration.npz",
                self.root / "missing.npz",
                self.root / "failed",
                self.config,
            )
        self.assertTrue((self.root / "failed" / "selected_configs.json").exists())
        self.assertEqual(
            json.loads((self.root / "failed" / "status.json").read_text())["status"], "failed"
        )

    def test_cli_demo_and_invalid_config(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["demo", "--out", str(self.root / "cli")]), 0)
        config = self.root / "bad.json"
        config.write_text('{"typo": 1}')
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(
                main(
                    [
                        "run",
                        "--cache",
                        str(self.cache),
                        "--config",
                        str(config),
                        "--out",
                        str(self.root / "bad"),
                    ]
                ),
                2,
            )


class ManifestTests(unittest.TestCase):
    def test_disjoint_seeded_split_and_missing_masks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for rel in (
                "bottle/train/good/0.png",
                "bottle/train/good/1.png",
                "bottle/train/good/2.png",
                "bottle/test/good/0.png",
            ):
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"placeholder")
            a = prepare_mvtec(root, "bottle", root / "a.json", seed=4)
            b = prepare_mvtec(root, "bottle", root / "b.json", seed=4)
            self.assertEqual(a, b)
            self.assertEqual(len({r["image_id"] for r in a["records"]}), 4)
            bad = root / "bottle/test/crack/0.png"
            bad.parent.mkdir(parents=True)
            bad.write_bytes(b"placeholder")
            with self.assertRaises(ValueError):
                prepare_mvtec(root, "bottle", root / "c.json")

    def test_paths_cannot_escape_root(self):
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            resolve_dataset_path(directory, "../outside.png")
