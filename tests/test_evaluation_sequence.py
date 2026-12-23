import unittest
from pathlib import Path

from scripts.evaluate_sequence import build_evaluation_command, parse_args


class EvaluationSequenceTests(unittest.TestCase):
    def test_next_domain_cells_and_final_baseline_are_wired(self):
        args = parse_args(
            [
                "--domain-order",
                "land",
                "space",
                "air",
                "--data-root",
                "dataset",
                "--run-dir",
                "outputs/main",
                "--fwt-baseline-json",
                "outputs/random.json",
                "--dry-run",
            ]
        )
        stage1 = build_evaluation_command(args, 1)
        stage2 = build_evaluation_command(args, 2)
        stage3 = build_evaluation_command(args, 3)

        def option_values(command, option, count):
            start = command.index(option) + 1
            return command[start:start + count]

        self.assertEqual(option_values(stage1, "--eval-domains", 2), ["land", "space"])
        self.assertEqual(
            option_values(stage2, "--eval-domains", 3), ["land", "space", "air"]
        )
        for command in (stage1, stage2, stage3):
            entrypoint = Path(command[1])
            self.assertEqual(entrypoint.name, "test_cp_dvcd.py")
            self.assertTrue(entrypoint.is_file())
            self.assertEqual(option_values(command, "--seed", 1), ["2027"])
        self.assertNotIn("--fwt-baseline-json", stage1)
        self.assertNotIn("--fwt-baseline-json", stage2)
        self.assertIn("--fwt-baseline-json", stage3)


if __name__ == "__main__":
    unittest.main()
