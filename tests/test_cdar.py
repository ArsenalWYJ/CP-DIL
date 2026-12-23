import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None, "PyTorch is required")
class CDARTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from model.buffer_image_replay import ImageReplayBuffer
        from model.continual_image_replay_utils import (
            allocate_Bi_from_alpha,
            allocate_Bid_from_level_domain,
            allocate_quota_with_caps,
        )

        cls.Buffer = ImageReplayBuffer
        cls.allocate_levels = staticmethod(allocate_Bi_from_alpha)
        cls.allocate_domains = staticmethod(allocate_Bid_from_level_domain)
        cls.allocate_capped = staticmethod(allocate_quota_with_caps)

    @staticmethod
    def sample(index, domain=0, level=0, score=0.5):
        return (
            torch.full((3, 2, 2), float(index)),
            torch.zeros(1, 2, 2, dtype=torch.uint8),
            domain,
            level,
            score,
            float(level),
            "sample-{}".format(index),
        )

    def test_memory_capacity_is_500(self):
        memory = self.Buffer(max_size=500)
        memory.reset_from_samples([self.sample(i) for i in range(600)])
        self.assertEqual(len(memory), 500)

    def test_minimum_quota_branch_is_executable(self):
        allocation = self.allocate_capped(
            {0: 3.0, 1: 2.0, 2: 1.0},
            {0: 5, 1: 5, 2: 5},
            total=2,
            min_each=1,
        )
        self.assertEqual(sum(allocation.values()), 2)
        self.assertEqual(allocation[0], 1)
        self.assertEqual(allocation[1], 1)

    def test_complexity_and_domain_quotas_respect_capacity(self):
        level_quota = self.allocate_levels({0: 1.0, 1: 2.0, 2: 3.0, 3: 4.0}, 500)
        self.assertEqual(sum(level_quota.values()), 500)
        self.assertGreater(level_quota[3], level_quota[0])

        candidates = []
        index = 0
        for level in range(4):
            for domain, score in ((0, 0.8), (1, 0.4), (2, 0.2)):
                for _ in range(60):
                    candidates.append(self.sample(index, domain, level, score))
                    index += 1
        bid, _, actual = self.allocate_domains(
            candidates,
            level_quota,
            alpha_by_level={0: 1.0, 1: 2.0, 2: 3.0, 3: 4.0},
            min_per_domain=1,
            strategy="difficulty",
        )
        self.assertLessEqual(sum(actual.values()), 500)
        for level, quotas in bid.items():
            self.assertEqual(sum(quotas.values()), actual[level])
            self.assertTrue(all(value <= 60 for value in quotas.values()))
            self.assertGreaterEqual(quotas[2], quotas[0])


if __name__ == "__main__":
    unittest.main()
