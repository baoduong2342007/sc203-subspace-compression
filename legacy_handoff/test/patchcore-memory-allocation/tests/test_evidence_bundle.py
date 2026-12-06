"""Release evidence must retain the same pre-test byte hashes after checkout."""

import hashlib
import json
import unittest
from pathlib import Path


class EvidenceBundleTests(unittest.TestCase):
    def test_published_pretest_hashes_and_metric_hashes_survive_checkout(self):
        bundle = Path(__file__).resolve().parents[1] / "results/pilot_v2_summary_20261105"
        runs = sorted(bundle.glob("runs/*/seed_*"))
        self.assertEqual(len(runs), 9)
        for run in runs:
            provenance = json.loads((run / "provenance.json").read_text())
            for filename, field in (
                ("selected_configs.json", "selection_sha256_before_test"),
                ("candidate_manifest.json", "candidate_manifest_sha256_before_test"),
            ):
                with self.subTest(run=run, filename=filename):
                    self.assertEqual(
                        hashlib.sha256((run / filename).read_bytes()).hexdigest(), provenance[field]
                    )
        inputs = json.loads((bundle / "analysis/analysis_inputs.json").read_text())["inputs"]
        self.assertEqual(len(inputs), 9)
        for record in inputs:
            category, seed = record["run"].replace("\\", "/").split("/")[-2:]
            for filename, field in (
                ("metrics.json", "metrics_sha256"),
                ("candidate_metrics.json", "candidate_metrics_sha256"),
            ):
                path = bundle / "runs" / category / seed / filename
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), record[field])
