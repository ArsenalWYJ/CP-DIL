import unittest

try:
    import torch
except ImportError:  # The static package checks can run without the training stack.
    torch = None


@unittest.skipUnless(torch is not None, "PyTorch is required")
class TDVCDTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from train_cp_dvcd import (
            _select_kmeans_covariance_mask,
            _select_topq_covariance_mask,
            multilayer_tdvcd_loss,
            tdvcd_loss,
        )

        cls.select_kmeans = staticmethod(_select_kmeans_covariance_mask)
        cls.select_topq = staticmethod(_select_topq_covariance_mask)
        cls.multilayer_loss = staticmethod(multilayer_tdvcd_loss)
        cls.loss = staticmethod(tdvcd_loss)

    def setUp(self):
        torch.manual_seed(42)

    def test_off_diagonal_mask_never_selects_diagonal(self):
        variation = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        offdiag = ~torch.eye(4, dtype=torch.bool)
        mask = self.select_topq(variation, offdiag, q=0.5)
        self.assertTrue(torch.equal(torch.diag(mask), torch.zeros(4)))
        self.assertEqual(int(mask.sum()), 6)

    def test_kmeans_degeneracy_falls_back_to_topq(self):
        variation = torch.ones(4, 4)
        offdiag = ~torch.eye(4, dtype=torch.bool)
        expected = self.select_topq(variation, offdiag, q=0.25)
        actual = self.select_kmeans(variation, offdiag, k=3, fallback_q=0.25)
        self.assertTrue(torch.equal(actual, expected))

    def test_cross_domain_loss_has_finite_gradient(self):
        features = torch.randn(6, 5, 8, 8, requires_grad=True)
        domains = torch.tensor([0, 0, 0, 1, 1, 1])
        value = self.loss(features, domains, q=0.5, kmeans_k=3)
        self.assertTrue(torch.isfinite(value))
        value.backward()
        self.assertIsNotNone(features.grad)
        self.assertTrue(torch.isfinite(features.grad).all())

    def test_single_domain_is_zero(self):
        features = torch.randn(4, 4, 4, 4, requires_grad=True)
        value = self.loss(features, torch.zeros(4, dtype=torch.long))
        self.assertEqual(float(value), 0.0)

    def test_strs_switch_is_a_real_computation_path(self):
        features = torch.randn(6, 5, 8, 8)
        features[:, 0].zero_()
        features[:, 0, 3, 3] = 12.0
        domains = torch.tensor([0, 0, 0, 1, 1, 1])
        with_strs = self.loss(
            features, domains, q=1.0, select_mode="topq", enable_strs=True
        )
        without_strs = self.loss(
            features, domains, q=1.0, select_mode="topq", enable_strs=False
        )
        self.assertTrue(torch.isfinite(with_strs))
        self.assertTrue(torch.isfinite(without_strs))
        self.assertFalse(torch.isclose(with_strs, without_strs, atol=1e-7, rtol=0.0))

    def test_single_and_multi_layer_configuration(self):
        domains = torch.tensor([0, 0, 1, 1])
        features = {
            "x1_0": torch.randn(4, 4, 8, 8),
            "x2_0": torch.randn(4, 6, 4, 4),
        }
        one = self.multilayer_loss(
            features, domains, {"x1_0": 1.0}, q=0.5, select_mode="topq"
        )
        expected = self.loss(features["x1_0"], domains, q=0.5, select_mode="topq")
        self.assertTrue(torch.allclose(one, expected))
        multi = self.multilayer_loss(
            features,
            domains,
            {"x1_0": 0.5, "x2_0": 0.5},
            q=0.5,
            select_mode="topq",
        )
        self.assertTrue(torch.isfinite(multi))


if __name__ == "__main__":
    unittest.main()

