import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from model.continual_metrics import (
    compute_continual_metrics,
    load_random_init_baselines,
)


class ContinualMetricTests(unittest.TestCase):
    def test_paper_equations_use_target_level_f1_matrix(self):
        matrix = np.asarray(
            [
                [0.70, 0.40, np.nan],
                [0.65, 0.60, 0.50],
                [0.62, 0.55, 0.80],
            ]
        )
        result = compute_continual_metrics(
            matrix, stage=2, random_baselines={1: 0.10, 2: 0.20}
        )
        self.assertAlmostEqual(result["average_f1"], (0.62 + 0.55 + 0.80) / 3)
        self.assertAlmostEqual(result["average_forgetting"], (0.08 + 0.05) / 2)
        self.assertAlmostEqual(result["backward_transfer"], (-0.08 - 0.05) / 2)
        self.assertAlmostEqual(result["forward_transfer"], 0.30)

    def test_missing_pretraining_cell_does_not_create_partial_fwt(self):
        matrix = np.asarray(
            [
                [0.70, np.nan, np.nan],
                [0.65, 0.60, 0.50],
                [0.62, 0.55, 0.80],
            ]
        )
        result = compute_continual_metrics(
            matrix, stage=2, random_baselines={1: 0.10, 2: 0.20}
        )
        self.assertIsNone(result["forward_transfer"])
        self.assertIsNone(result["fwt_by_domain"][1])

    def test_for_is_not_clamped_when_final_performance_improves(self):
        matrix = np.asarray([[0.70, 0.40], [0.75, 0.80]])
        result = compute_continual_metrics(
            matrix, stage=1, random_baselines={1: 0.10}
        )
        self.assertAlmostEqual(result["average_forgetting"], -0.05)
        self.assertAlmostEqual(result["backward_transfer"], 0.05)

    def test_random_baseline_json_is_seed_specific(self):
        payload = {
            "results": [
                {"seed": 7, "domain_id": 1, "fixed_F1_obj": 0.1},
                {"seed": 42, "domain_id": 1, "fixed_F1_obj": 0.2},
                {"seed": 42, "domain_id": 2, "fixed_F1_obj": 0.3},
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "baseline.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(load_random_init_baselines(path, seed=42), {1: 0.2, 2: 0.3})


if __name__ == "__main__":
    unittest.main()
