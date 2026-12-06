"""Independent checks for allocation: hand-computed losses, ties, accounting, prefix reuse."""

import json
import unittest
from pathlib import Path

import numpy as np

from patchcore_budget.model import BudgetMemory, fit_budget_bank, max_bank_count
from patchcore_budget.numerics import bank_order
from patchcore_budget.selection import ExperimentConfig, choose, select_models

# Build points lie on the axes, so PCA components are the coordinate axes with
# eigenvalues 32/5 > 8/5 > 2/5 and mean zero. The scale S is the mean squared build norm:
# (2*16 + 2*4 + 2*1) / 6 = 7.
BUILD = np.array(
    [[4, 0, 0], [-4, 0, 0], [0, 2, 0], [0, -2, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float32
)
CALIBRATION = np.array([[3, 1, 0.5], [0, 0, 2]], dtype=np.float32)
S = 7.0

# Hand calculation; the budget is large enough for all six build patches (N = 6).
# D=1, z = x-coordinate. c1: residual (0,1,.5) -> 1.25; nearest bank value 4 -> 1.
#                        c2: residual (0,0,2) -> 4;    nearest bank value 0 -> 0.
# D=2, z = (x, y).       c1: residual 0.25; nearest (4,0) -> 1 + 1 = 2.
#                        c2: residual 4;    nearest (0,0) -> 0.
# D=3, no residual.      c1: nearest (4,0,0) -> 1 + 1 + 0.25 = 2.25.
#                        c2: nearest (0,0,1) -> 1.
EXPECTED = {
    1: {"reconstruction": (1.25 + 4) / 2 / S, "coverage": (1 + 0) / 2 / S},
    2: {"reconstruction": (0.25 + 4) / 2 / S, "coverage": (2 + 0) / 2 / S},
    3: {"reconstruction": 0.0, "coverage": (2.25 + 1) / 2 / S},
}


def config(**overrides):
    values = {
        "dimensions": [1, 2],
        "budgets_bytes": [100_000],
        "methods": ["joint", "reconstruction", "coverage"],
    }
    values.update(overrides)
    return ExperimentConfig(**values)


def by_key(rows, key):
    """Candidate rows use candidate_key (pca_d1__b...); selection rows use key (joint__b...)."""
    field = "candidate_key" if key.split("_d")[0] in ("pca", "raw", "whitened") else "key"
    return next(r for r in rows if r[field] == key)


class HandCalculatedSelectorTests(unittest.TestCase):
    def test_losses_match_hand_calculation(self):
        result = select_models(BUILD, CALIBRATION, config(dimensions=[1, 2, 3]))
        for dim, expected in EXPECTED.items():
            row = by_key(result.candidates, f"pca_d{dim}__b100000")
            self.assertEqual(row["bank_count"], 6)
            self.assertAlmostEqual(row["reconstruction"], expected["reconstruction"], places=6)
            self.assertAlmostEqual(row["coverage"], expected["coverage"], places=6)
            joint = 0.5 * expected["reconstruction"] + 0.5 * expected["coverage"]
            self.assertAlmostEqual(row["joint"], joint, places=6)

    def test_joint_half_weight_is_full_space_distance(self):
        # With alpha = 0.5, R + C is the squared distance from each calibration patch to the
        # reconstruction of its nearest bank entry, in the original feature space.
        result = select_models(BUILD, CALIBRATION, config(dimensions=[1, 2, 3]))
        for row in result.candidates:
            self.assertAlmostEqual(
                2 * row["joint"], row["reconstruction"] + row["coverage"], places=9
            )

    def test_exact_tie_uses_fewer_bytes_then_smaller_dimension(self):
        # D=1 and D=2 both give joint = 3.125 / 14; the smaller artifact (D=1) wins.
        result = select_models(BUILD, CALIBRATION, config())
        joint = by_key(result.selections, "joint__b100000")
        self.assertEqual(joint["dimension"], 1)
        self.assertEqual(joint["tied_candidates"], 2)
        self.assertEqual(joint["eligible_candidates"], 2)

    def test_single_loss_ablations(self):
        result = select_models(BUILD, CALIBRATION, config(dimensions=[1, 2, 3]))
        self.assertEqual(by_key(result.selections, "joint__b100000")["dimension"], 3)
        self.assertEqual(by_key(result.selections, "reconstruction__b100000")["dimension"], 3)
        self.assertEqual(by_key(result.selections, "coverage__b100000")["dimension"], 1)

    def test_raw_candidate_only_enters_joint_when_enabled(self):
        off = select_models(BUILD, CALIBRATION, config(dimensions=[1, 2, 3]))
        self.assertFalse(any(r["variant"] == "raw" for r in off.candidates))
        on = select_models(
            BUILD, CALIBRATION, config(dimensions=[1, 2, 3], include_raw_in_joint=True)
        )
        raw = by_key(on.candidates, "raw_d3__b100000")
        self.assertEqual(raw["reconstruction"], 0.0)
        self.assertAlmostEqual(raw["coverage"], EXPECTED[3]["coverage"], places=6)
        # Raw ties PCA D=3 on the same scale but stores no transform, so it wins the tie.
        joint = by_key(on.selections, "joint__b100000")
        self.assertEqual(joint["variant"], "raw")
        self.assertEqual(joint["tied_candidates"], 2)
        # The whitened variant never receives the raw candidate.
        whitened = select_models(
            BUILD,
            CALIBRATION,
            config(dimensions=[1, 2], methods=["whitened_joint"], include_raw_in_joint=True),
        )
        self.assertEqual(
            by_key(whitened.selections, "whitened_joint__b100000")["variant"], "whitened"
        )

    def test_choose_tolerance(self):
        rows = [
            {"joint": 1.0, "artifact_bytes": 200, "dimension": 4},
            {"joint": 1.0 + 1e-9, "artifact_bytes": 100, "dimension": 8},
            {"joint": 1.1, "artifact_bytes": 50, "dimension": 2},
        ]
        self.assertEqual(choose(rows, "joint", 1e-6)[0]["artifact_bytes"], 100)
        self.assertEqual(choose(rows, "joint", 0.0)[0]["artifact_bytes"], 200)
        for bad in (-1e-9, 0.5, float("nan"), True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                config(tie_tolerance=bad).validate()
        with self.assertRaises(ValueError):
            config(include_raw_in_joint=1).validate()


class AccountingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.mean = rng.normal(size=12).astype(np.float32)
        self.forward = rng.normal(size=(12, 5)).astype(np.float32)

    def size(self, count):
        bank = np.zeros((count, 5), np.float32)
        return len(BudgetMemory(bank, self.mean, self.forward).to_bytes())

    def test_max_count_is_exact_at_the_boundary(self):
        for count in (1, 9, 10, 99, 100, 1000):
            budget = self.size(count)
            self.assertEqual(max_bank_count(5, self.mean, self.forward, budget), count)
            if count == 1:
                with self.assertRaises(ValueError):
                    max_bank_count(5, self.mean, self.forward, budget - 1)
            else:
                self.assertEqual(max_bank_count(5, self.mean, self.forward, budget - 1), count - 1)

    def test_max_count_respects_available_pool(self):
        budget = self.size(500)
        self.assertEqual(max_bank_count(5, self.mean, self.forward, budget, available=40), 40)
        with self.assertRaises(ValueError):
            max_bank_count(5, self.mean, self.forward, self.size(1) - 1)

    def test_identity_model_has_no_transform_bytes(self):
        empty_mean, empty_projection = np.empty(0, np.float32), np.empty((0, 0), np.float32)
        count = max_bank_count(7, empty_mean, empty_projection, 4096)
        model = BudgetMemory(np.zeros((count, 7), np.float32), empty_mean, empty_projection)
        storage = model.storage()
        self.assertEqual(storage["mean_bytes"] + storage["projection_bytes"], 0)
        self.assertLessEqual(storage["artifact_bytes"], 4096)


class PrefixReuseTests(unittest.TestCase):
    def test_orders_are_prefix_consistent(self):
        x = np.random.default_rng(1).normal(size=(300, 6)).astype(np.float32)
        for sampler in ("coreset", "random"):
            full = bank_order(x, 200, seed=4, method=sampler)
            for count in (1, 17, 120):
                with self.subTest(sampler=sampler, count=count):
                    np.testing.assert_array_equal(
                        bank_order(x, count, seed=4, method=sampler), full[:count]
                    )

    def test_wide_copy_and_block_casting_give_same_order(self):
        # The one-off float64 copy (small pools) and per-block casting (large pools) must agree.
        x = np.random.default_rng(8).normal(size=(500, 40)).astype(np.float32)
        np.testing.assert_array_equal(
            bank_order(x, 300, seed=1), bank_order(x, 300, seed=1, max_float64_bytes=0)
        )

    def test_shared_order_matches_independent_fit_per_budget(self):
        rng = np.random.default_rng(5)
        build = rng.normal(size=(400, 10)).astype(np.float32)
        calibration = rng.normal(size=(50, 10)).astype(np.float32)
        budgets = [1500, 3000, 6000, 40_000]
        for sampler in ("coreset", "random"):
            cfg = ExperimentConfig(
                dimensions=[2, 4, 8],
                budgets_bytes=budgets,
                methods=["raw", "joint", "whitened_joint"],
                max_bank_pool=300,
                sampler=sampler,
                seed=2,
            )
            result = select_models(build, calibration, cfg)
            pool = build[np.sort(np.random.default_rng(3).choice(400, 300, replace=False))]
            for row in result.candidates:
                if not row["feasible"]:
                    continue
                model = result.candidate_models[row["candidate_key"]]
                reference_input = pool
                if row["variant"] != "raw":
                    reference_input = (pool - model.mean) @ model.projection
                reference = fit_budget_bank(
                    reference_input, model.mean, model.projection, row["budget_bytes"], 2, sampler
                )
                with self.subTest(sampler=sampler, key=row["candidate_key"]):
                    np.testing.assert_array_equal(model.bank, reference.bank)

    def test_diagnostic_columns(self):
        rng = np.random.default_rng(6)
        build = rng.normal(size=(200, 10)).astype(np.float32)
        calibration = rng.normal(size=(40, 10)).astype(np.float32)
        cfg = ExperimentConfig(
            dimensions=[2, 4], budgets_bytes=[1600, 100_000], methods=["joint"], max_bank_pool=64
        )
        result = select_models(build, calibration, cfg)
        for row in result.candidates:
            with self.subTest(key=row["candidate_key"]):
                self.assertTrue(row["feasible"])
                self.assertEqual(row["unused_bytes"], row["budget_bytes"] - row["artifact_bytes"])
                self.assertGreaterEqual(row["unused_bytes"], 0)
                total = row["bank_fraction"] + row["transform_fraction"] + row["container_fraction"]
                self.assertAlmostEqual(total, row["artifact_bytes"] / row["budget_bytes"])
                large = row["budget_bytes"] == 100_000
                self.assertEqual(row["binding_limit"], "pool" if large else "budget")
                self.assertEqual(row["pool_saturated"], large)
                self.assertEqual(row["bank_count"], 64 if large else row["budget_max_count"])


class ConfigFileTests(unittest.TestCase):
    root = Path(__file__).resolve().parents[1] / "configs"

    def load(self, path):
        return json.loads(path.read_text(encoding="utf-8"))

    def test_every_config_validates(self):
        for path in sorted(self.root.rglob("*.json")):
            with self.subTest(path=path.name):
                ExperimentConfig.from_dict(self.load(path))

    def test_sensitivity_configs_change_one_field_of_v2(self):
        base = self.load(self.root / "mvtec_pilot_v2.json")
        for path in sorted((self.root / "sensitivity").glob("*.json")):
            changed = {k for k, v in self.load(path).items() if base.get(k) != v}
            with self.subTest(path=path.name):
                self.assertEqual(len(changed), 1)


if __name__ == "__main__":
    unittest.main()
