import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from patchcore_budget.model import BudgetMemory, fit_budget_bank
from patchcore_budget.numerics import bank_order, nearest
from patchcore_budget.projection import PCAFit
from patchcore_budget.selection import ExperimentConfig, select_models


class NumericalTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(11)
        self.build = self.rng.normal(size=(40, 8)).astype(np.float32)
        self.calibration = self.rng.normal(size=(9, 8)).astype(np.float32)

    def test_blockwise_nearest_matches_brute_force(self):
        actual, ids = nearest(self.calibration, self.build, query_block=3, bank_block=7)
        brute = ((self.calibration[:, None].astype(float) - self.build.astype(float)) ** 2).sum(2)
        np.testing.assert_allclose(actual, brute.min(1), atol=1e-10)
        np.testing.assert_array_equal(ids, brute.argmin(1))

    def test_nearest_ties_choose_first_bank_row(self):
        distances, ids = nearest([[0, 0]], [[1, 0], [-1, 0]], bank_block=1)
        self.assertEqual(ids.tolist(), [0])
        self.assertEqual(distances.tolist(), [1])

    def test_invalid_features_rejected(self):
        for bad in ([], [[np.nan]], [[np.inf]], [1, 2]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                nearest(bad, [[1]])

    def test_coreset_unique_even_for_identical_features(self):
        ids = bank_order(np.zeros((7, 2)), 7, seed=2)
        self.assertEqual(len(set(ids.tolist())), 7)
        np.testing.assert_array_equal(ids, bank_order(np.zeros((7, 2)), 7, seed=2))

    def test_random_sampler_is_seeded(self):
        np.testing.assert_array_equal(
            bank_order(self.build, 10, 4, "random"), bank_order(self.build, 10, 4, "random")
        )

    def test_pca_roundtrip_and_whitened_distance_decomposition(self):
        pca = PCAFit.fit(self.build)
        forward, inverse = pca.transform_for(4, whiten=True)
        z = (self.calibration - pca.mean) @ forward
        bank = (self.build[:4] - pca.mean) @ forward
        _, ix = nearest(z, bank)
        residual = self.calibration - (z @ inverse + pca.mean)
        coverage = (z - bank[ix]) @ inverse
        original = self.calibration - (bank[ix] @ inverse + pca.mean)
        np.testing.assert_allclose(
            (original**2).sum(1), (residual**2).sum(1) + (coverage**2).sum(1), rtol=2e-6, atol=2e-6
        )

    def test_pca_fitted_mean_uses_build_only(self):
        pca = PCAFit.fit(self.build)
        np.testing.assert_allclose(pca.mean, self.build.mean(0), atol=1e-6)
        self.assertGreater(np.linalg.norm((self.calibration + 100).mean(0) - pca.mean), 100)

    def test_pca_rank_limit(self):
        pca = PCAFit.fit(self.build[:3])
        with self.assertRaises(ValueError):
            pca.transform_for(3)

    def test_constant_pca_is_finite(self):
        pca = PCAFit.fit(np.ones((10, 8)))
        self.assertEqual(pca.variance_dimension(0.95), 1)
        forward, _ = pca.transform_for(2, whiten=True)
        self.assertTrue(np.isfinite(forward).all())

    def test_serialized_budget_includes_transform_and_container(self):
        pca = PCAFit.fit(self.build)
        forward, _ = pca.transform_for(3)
        model = fit_budget_bank((self.build - pca.mean) @ forward, pca.mean, forward, 1600)
        storage = model.storage()
        self.assertLessEqual(storage["artifact_bytes"], 1600)
        self.assertEqual(
            storage["artifact_bytes"],
            sum(
                storage[k]
                for k in ("bank_bytes", "mean_bytes", "projection_bytes", "container_bytes")
            ),
        )
        self.assertGreater(storage["container_bytes"], 0)
        # The budget is saturated unless the whole available pool already fits.
        self.assertTrue(len(model.bank) == len(self.build) or 1600 - storage["artifact_bytes"] < 12)

    def test_save_load_scores_and_file_size(self):
        model = fit_budget_bank(self.build, np.empty(0), np.empty((0, 0)), 1500)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            size = model.save(path, 1500)
            self.assertEqual(size, path.stat().st_size)
            np.testing.assert_allclose(
                model.score(self.calibration), BudgetMemory.load(path).score(self.calibration)
            )

    def test_insufficient_budget_and_save_guard(self):
        with self.assertRaises(ValueError):
            fit_budget_bank(self.build, np.empty(0), np.empty((0, 0)), 1)
        model = BudgetMemory(self.build, np.empty(0), np.empty((0, 0)))
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            model.save(Path(directory) / "model.npz", 10)

    def test_unknown_model_version_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            np.savez(
                path,
                bank=self.build,
                mean=np.empty(0),
                projection=np.empty((0, 0)),
                format_version=[2],
            )
            with self.assertRaises(ValueError):
                BudgetMemory.load(path)

    def test_pickle_archive_is_never_loaded(self):
        stream = io.BytesIO()
        np.savez(
            stream,
            bank=np.array([object()], dtype=object),
            mean=[],
            projection=[],
            format_version=[1],
        )
        stream.seek(0)
        with self.assertRaises(ValueError):
            BudgetMemory.load(stream)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(9)
        self.build = rng.normal(size=(24, 6)).astype(np.float32)
        self.calibration = rng.normal(size=(8, 6)).astype(np.float32)
        self.config = ExperimentConfig(dimensions=[2, 4], fixed_dimension=4, budgets_bytes=[1400])

    def test_all_methods_fit_or_report_infeasible(self):
        result = select_models(self.build, self.calibration, self.config)
        self.assertEqual(len(result.selections), 7)
        self.assertTrue(all(r["status"] in ("selected", "infeasible") for r in result.selections))
        self.assertTrue(all(len(model.to_bytes()) <= 1400 for model in result.models.values()))

    def test_selection_is_reproducible(self):
        a = select_models(self.build, self.calibration, self.config)
        b = select_models(self.build, self.calibration, self.config)
        for key in a.models:
            np.testing.assert_array_equal(a.models[key].bank, b.models[key].bank)

    def test_no_fallback_for_infeasible_fixed_dimension(self):
        self.config.fixed_dimension = 999
        result = select_models(self.build, self.calibration, self.config)
        fixed = next(r for r in result.selections if r["method"] == "fixed")
        self.assertEqual(fixed["status"], "infeasible")

    def test_all_infeasible_is_explicit(self):
        self.config.budgets_bytes = [1]
        result = select_models(self.build, self.calibration, self.config)
        self.assertFalse(result.models)
        self.assertTrue(all(r["status"] == "infeasible" for r in result.selections))

    def test_config_rejects_typos_and_bad_values(self):
        for config in (
            {"typo": 1},
            {"dimensions": [0]},
            {"budgets_bytes": [True]},
            {"reconstruction_weight": 2},
            {"seed": -1},
            {"methods": ["unknown"]},
            {"dimensions": [2, 2]},
            {"map_smoothing_sigma": -1},
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                ExperimentConfig.from_dict(config)
