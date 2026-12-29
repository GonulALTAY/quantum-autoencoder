"""Unit checks with synthetic values only; no study data or models are used."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
from scipy.stats import t, beta

ROOT = Path(__file__).resolve().parents[1] / "statistics"

def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

primary = load("qae_vs_classical_bayesian_paired_8model")
additional = load("qae_vs_additional_baselines_bayesian_paired_v1")

class PosteriorTests(unittest.TestCase):
    def test_reference_posterior(self):
        differences = np.array([0.04, -0.03, 0.01, 0.08, 0.02])
        mean = differences.mean()
        scale = differences.std(ddof=1) / np.sqrt(len(differences))
        low, high = t.interval(0.95, df=4, loc=mean, scale=scale)
        prob = t.sf(0.0, df=4, loc=mean, scale=scale)
        for module in (primary, additional):
            result = module.posterior_mean_difference_normal_reference(differences)
            self.assertEqual(result["posterior_df"], 4)
            self.assertAlmostEqual(result["posterior_location_mean_difference"], mean)
            self.assertAlmostEqual(result["credible_interval_low"], low)
            self.assertAlmostEqual(result["credible_interval_high"], high)
            self.assertAlmostEqual(result["posterior_probability_mean_difference_gt_0"], prob)

    def test_sign_symmetry(self):
        values = [0.1, 0.2, -0.1, 0.05, 0.01]
        for module in (primary, additional):
            positive = module.posterior_mean_difference_normal_reference(values)
            negative = module.posterior_mean_difference_normal_reference(-np.array(values))
            self.assertAlmostEqual(positive["posterior_probability_mean_difference_gt_0"],
                                   negative["posterior_probability_mean_difference_lt_0"])

    def test_rope_probabilities(self):
        result = primary.posterior_mean_difference_normal_reference(
            [0.04, -0.03, 0.01, 0.08, 0.02], rope=0.01
        )
        total = sum(result[k] for k in (
            "posterior_probability_classical_better_than_rope",
            "posterior_probability_practical_equivalence",
            "posterior_probability_qae_better_than_rope",
        ))
        self.assertAlmostEqual(total, 1.0)

    def test_direction_model(self):
        result = primary.posterior_direction_beta_binomial(4, 1, 0)
        self.assertEqual(result["direction_posterior_alpha"], 5)
        self.assertEqual(result["direction_posterior_beta"], 2)
        self.assertAlmostEqual(result["posterior_mean_seed_win_probability"], 5/7)
        self.assertAlmostEqual(result["posterior_probability_seed_win_rate_gt_0_5"], beta.sf(0.5, 5, 2))

    def test_invalid_differences(self):
        for module in (primary, additional):
            for values in ([1], [0, np.nan], [[0, 1], [2, 3]]):
                with self.assertRaises(ValueError):
                    module.posterior_mean_difference_normal_reference(values)

    def test_constant_values_convention(self):
        for module in (primary, additional):
            result = module.posterior_mean_difference_normal_reference([0.0]*5)
            self.assertEqual(result["posterior_scale"], 0)
            self.assertEqual(result["posterior_probability_mean_difference_gt_0"], 0.5)

if __name__ == "__main__":
    unittest.main()
