"""Run these checks on a machine with PyTorch installed."""
import importlib.util
import unittest

HAVE_TORCH = importlib.util.find_spec('torch') is not None
if HAVE_TORCH:
    import torch
    from parsr.tokenizer import MultiScaleQuantizer, Tokenizer, tokenizer_loss
    from parsr.autoregressive import NextScaleTransformer
    from parsr.diffusion import ResidualDenoiser, ResidualDiffusion, local_loss
    from parsr.engine import stage2_step


@unittest.skipUnless(HAVE_TORCH, 'PyTorch is not installed')
class ModelTests(unittest.TestCase):
    def test_dry_token_and_vq_gradient(self):
        torch.manual_seed(1)
        q = MultiScaleQuantizer([1, 2], vocab=4, channels=4)
        feature = torch.randn(2, 4, 2, 2, requires_grad=True)
        mask = torch.zeros(2, 1, 8, 8); mask[0, :, 0, 0] = 1
        quantized, indices, loss = q(feature, mask)
        self.assertGreater(int(indices[0][0, 0]), 0)
        self.assertTrue((indices[1][1] == 0).all())
        self.assertGreater(int(indices[1][0, 0]), 0)
        self.assertTrue((indices[1][0, 1:] == 0).all())
        (loss + quantized.square().mean()).backward()
        self.assertIsNotNone(q.embedding.weight.grad)
        self.assertTrue(torch.isfinite(feature.grad).all())
        with torch.no_grad():
            self.assertTrue(torch.allclose(q.decode_indices(indices), quantized, atol=1e-6))

    def test_masked_vq_applies_across_all_scales(self):
        torch.manual_seed(4)
        feature = torch.randn(2, 4, 3, 3)
        dry_mask = torch.zeros(2, 1, 12, 12)
        q_masked = MultiScaleQuantizer([1, 2, 3], vocab=4, channels=4, masked_vq=True)
        q_unmasked = MultiScaleQuantizer([1, 2, 3], vocab=4, channels=4, masked_vq=False)
        q_unmasked.load_state_dict(q_masked.state_dict())
        _, _, masked_loss = q_masked(feature, dry_mask)
        _, _, unmasked_loss = q_unmasked(feature, dry_mask)
        self.assertEqual(masked_loss.item(), 0.0)
        self.assertGreater(unmasked_loss.item(), 0.0)

    def test_teacher_forcing_blocks_future(self):
        torch.manual_seed(2)
        model = NextScaleTransformer([1, 2, 3], vocab=8, latent=4, width=16, depth=1, heads=4).eval()
        cond = torch.randn(2, 3, 8, 8)
        x = [torch.randn(2, 4, 4), torch.randn(2, 9, 4)]
        with torch.no_grad():
            a = model(x, cond)
            b = model([x[0], x[1] + 3], cond)
        self.assertTrue(torch.allclose(a[0], b[0], atol=1e-6))
        self.assertTrue(torch.allclose(a[1], b[1], atol=1e-6))

    def test_local_block_loss_and_invalid(self):
        y = torch.ones(1, 1, 26, 26)
        p = 2*y
        valid = torch.ones_like(y)
        self.assertAlmostEqual(local_loss(p, y, valid).item(), 1, places=5)
        valid[:, :, :13, :13] = 0
        self.assertAlmostEqual(local_loss(p, y, valid).item(), 1, places=5)
        valid.zero_()
        with self.assertRaises(ValueError): local_loss(p, y, valid)

    def test_two_stage_gradients_and_sampling(self):
        torch.manual_seed(3)
        config = {'gamma': .001, 'alpha': .5, 'lambda_phys': .01}
        tokenizer = Tokenizer(scales=[1, 2, 3], vocab=8, channels=4, width=32)
        hr = torch.rand(2, 1, 48, 48)
        terrain = torch.rand(2, 2, 48, 48)
        valid = torch.ones_like(hr)
        reconstruction, _, vq = tokenizer(hr, terrain)
        loss, _ = tokenizer_loss(reconstruction, hr, valid, vq, .001, .5)
        self.assertTrue(torch.isfinite(loss)); loss.backward()
        tokenizer.requires_grad_(False).eval()
        ar = NextScaleTransformer([1, 2, 3], vocab=8, latent=4, width=16, depth=1, heads=4)
        diff = ResidualDiffusion(ResidualDenoiser(width=8))
        batch = {'hr': hr, 'lr': torch.rand(2, 1, 16, 16), 'terrain_hr': terrain,
                 'terrain_lr': torch.rand(2, 2, 16, 16), 'valid': valid}
        loss2, _ = stage2_step(tokenizer, ar, diff, batch, config)
        self.assertTrue(torch.isfinite(loss2)); loss2.backward()
        self.assertTrue(any(p.grad is not None for p in ar.parameters()))
        self.assertTrue(any(p.grad is not None for p in diff.parameters()))
        with torch.no_grad():
            condition = torch.cat((batch['lr'], batch['terrain_lr']), 1)
            ids = ar.sample(condition, tokenizer, temperature=0)
            pre = tokenizer.decode(tokenizer.quantizer.decode_indices(ids))
            self.assertEqual(tuple(diff.sample(pre, condition, 2).shape), tuple(hr.shape))
            self.assertTrue(torch.equal(diff.sample(pre, condition, 0), pre))


if __name__ == '__main__':
    unittest.main()
