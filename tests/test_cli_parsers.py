import unittest
from pathlib import Path

from model.parse_args_cp_dvcd import parse_args as parse_train
from model.parse_args_eval import parse_args as parse_eval


class PublicCLIParserTests(unittest.TestCase):
    def test_training_defaults_match_public_example(self):
        args = parse_train([])
        self.assertEqual(args.seed, 2027)
        self.assertEqual(args.stage, 1)
        self.assertEqual(args.domain_id, 0)
        self.assertEqual(args.domain_order, ["land", "space", "air"])
        self.assertEqual(args.epochs, 200)
        self.assertEqual(args.train_batch_size, 16)
        self.assertEqual(args.replay_batch_size, 16)
        self.assertEqual(args.memory_size, 500)
        self.assertAlmostEqual(args.lr, 0.05)
        self.assertAlmostEqual(args.min_lr, 1e-5)
        self.assertAlmostEqual(args.kd_weight, 0.1)
        self.assertAlmostEqual(args.tdvcd_weight, 1.0)
        self.assertEqual(args.tdvcd_layers, ["pool1", "pool2", "pool3", "pool4"])
        self.assertTrue(args.enable_strs)

    def test_stage_is_publicly_one_based(self):
        args = parse_train(["--stage", "3", "--domain-order", "space", "air", "land"])
        self.assertEqual(args.domain_id, 2)
        self.assertEqual(args.dataset, "land")

    def test_strs_can_be_disabled_independently(self):
        args = parse_train(["--disable-strs"])
        self.assertFalse(args.enable_strs)
        self.assertEqual(args.tdvcd_weight, 1.0)

    def test_evaluation_resolves_stage_checkpoint(self):
        args = parse_eval(
            [
                "--stage",
                "3",
                "--run-dir",
                "outputs/example",
                "--eval-domains",
                "land",
                "space",
                "air",
            ]
        )
        self.assertEqual(args.domain_id, 2)
        self.assertEqual(args.eval_domains, ["0", "1", "2"])
        self.assertEqual(
            Path(args.model_dir),
            Path("outputs/example/checkpoints/DNANet_air_domain2_best.pth"),
        )

    def test_evaluation_can_fill_next_domain_fwt_cell(self):
        args = parse_eval(
            [
                "--stage",
                "1",
                "--run-dir",
                "outputs/example",
                "--eval-domains",
                "land",
                "space",
                "--fwt-baseline-json",
                "outputs/random_init_bj_seed42_summary.json",
            ]
        )
        self.assertEqual(args.eval_domains, ["0", "1"])
        self.assertEqual(
            args.fwt_baseline_json,
            Path("outputs/random_init_bj_seed42_summary.json"),
        )


if __name__ == "__main__":
    unittest.main()
