import unittest

from patchcore_budget.analysis import alpha_sensitivity, oracle_gaps, paired_differences


class AnalysisTests(unittest.TestCase):
    def row(self, method="joint", **changes):
        return dict(
            dataset="test",
            category="a",
            seed=0,
            budget_bytes=2048,
            method=method,
            candidate_key="pca__d2__b2048",
            dimension=2,
            image_auroc=0.7,
            pixel_auroc=0.8,
            aupro_0_3=0.6,
            **changes,
        )

    def test_pairing_rejects_missing_and_duplicate_coverage(self):
        joint, fixed = self.row(), self.row("fixed")
        self.assertEqual(paired_differences([joint, fixed])[0]["aupro_0_3_delta"], 0)
        for rows in ([joint], [joint, joint, fixed], [joint, {**fixed, "seed": 1}]):
            with self.assertRaises(ValueError):
                paired_differences(rows)

    def test_oracle_excludes_helper_dimensions_and_other_geometry(self):
        selected = self.row()
        base = {**selected, "selector_candidate": True, "variant": "pca", "artifact_bytes": 2000}
        candidates = [
            base,
            {**base, "dimension": 4, "candidate_key": "grid4", "aupro_0_3": 0.8},
            {
                **base,
                "dimension": 3,
                "candidate_key": "helper",
                "selector_candidate": False,
                "aupro_0_3": 0.99,
            },
            {**base, "variant": "whitened", "candidate_key": "whitened", "aupro_0_3": 1.0},
        ]
        gap = next(r for r in oracle_gaps([selected], candidates) if r["metric"] == "aupro_0_3")
        self.assertEqual(gap["oracle_dimension"], 4)
        self.assertAlmostEqual(gap["regret"], 0.2)
        self.assertEqual(gap["eligible_candidates"], 2)
        raw = {**base, "variant": "raw", "dimension": 6, "candidate_key": "raw", "aupro_0_3": 0.95}
        included = next(
            r
            for r in oracle_gaps([selected], [*candidates, raw], include_raw=True)
            if r["metric"] == "aupro_0_3"
        )
        self.assertEqual(included["oracle_dimension"], 6)

    def test_undefined_metric_is_not_zero(self):
        selected = {**self.row(), "aupro_0_3": None}
        candidate = {
            **selected,
            "selector_candidate": True,
            "variant": "pca",
            "artifact_bytes": 2000,
        }
        gap = next(r for r in oracle_gaps([selected], [candidate]) if r["metric"] == "aupro_0_3")
        self.assertIsNone(gap["regret"])

    def test_alpha_counterfactual_uses_only_normal_losses(self):
        selected = self.row()
        base = {
            **selected,
            "selector_candidate": True,
            "variant": "pca",
            "artifact_bytes": 2000,
            "bank_count": 20,
            "reconstruction": 0.1,
            "coverage": 0.4,
        }
        other = {
            **base,
            "candidate_key": "other",
            "dimension": 4,
            "reconstruction": 0.4,
            "coverage": 0.1,
        }
        before = alpha_sensitivity([selected], [base, other], weights=(0.25, 0.75))
        after = alpha_sensitivity(
            [selected], [{**base, "aupro_0_3": 1}, {**other, "aupro_0_3": 0}], weights=(0.25, 0.75)
        )
        self.assertEqual([r["candidate_key"] for r in before], ["other", selected["candidate_key"]])
        self.assertEqual([r["candidate_key"] for r in before], [r["candidate_key"] for r in after])
