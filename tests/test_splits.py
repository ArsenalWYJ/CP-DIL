import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPLIT_ROOT = ROOT / "data" / "splits" / "irstd_cp" / "seed_42"


def read_ids(path):
    return [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


class FixedSplitTests(unittest.TestCase):
    def test_counts_uniqueness_and_disjointness(self):
        for domain in ("land", "space", "air"):
            with self.subTest(domain=domain):
                folder = SPLIT_ROOT / domain
                splits = {
                    name: read_ids(folder / (name + ".txt"))
                    for name in ("train", "val", "test")
                }
                self.assertEqual(len(splits["train"]), 1000)
                self.assertEqual(len(splits["val"]), 140)
                self.assertEqual(len(splits["test"]), 290)
                for values in splits.values():
                    self.assertEqual(len(values), len(set(values)))
                self.assertFalse(set(splits["train"]) & set(splits["val"]))
                self.assertFalse(set(splits["train"]) & set(splits["test"]))
                self.assertFalse(set(splits["val"]) & set(splits["test"]))
                self.assertEqual(len(set().union(*map(set, splits.values()))), 1430)

    def test_unused_target_positive_lists_are_preserved(self):
        expected = {"land": 169, "space": 703, "air": 14}
        for domain, count in expected.items():
            values = read_ids(SPLIT_ROOT / domain / "unused_target_positive.txt")
            self.assertEqual(len(values), count)
            self.assertEqual(len(values), len(set(values)))


if __name__ == "__main__":
    unittest.main()

