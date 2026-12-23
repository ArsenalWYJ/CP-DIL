import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None, "PyTorch is required")
class SyntheticBatchSmokeTest(unittest.TestCase):
    def test_one_training_and_evaluation_batch(self):
        from model.load_param_data import load_param
        from model.loss import SoftIoULoss
        from model.model_DNANet import DNANet, Res_CBAM_block

        torch.manual_seed(42)
        filters, blocks = load_param("three", "resnet_18")
        model = DNANet(
            num_classes=1,
            input_channels=3,
            block=Res_CBAM_block,
            num_blocks=blocks,
            nb_filter=filters,
            deep_supervision=True,
        )
        optimizer = torch.optim.Adagrad(model.parameters(), lr=0.05)
        images = torch.rand(2, 3, 32, 32)
        masks = (torch.rand(2, 1, 32, 32) > 0.98).float()

        model.train()
        optimizer.zero_grad()
        outputs = model(images)
        loss = sum(SoftIoULoss(item, masks) for item in outputs) / len(outputs)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            prediction = model(images)[-1]
        self.assertEqual(tuple(prediction.shape), tuple(masks.shape))
        self.assertTrue(torch.isfinite(prediction).all())


if __name__ == "__main__":
    unittest.main()

