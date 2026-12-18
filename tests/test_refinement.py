import unittest

import torch

from pc_gd_gnn import refine_beams
from pc_gd_gnn._ops import communication_physics, physical_sensing_ratio


class TestRefinement(unittest.TestCase):
    def test_zero_response_and_utility_gate(self):
        w = torch.tensor([[[1, 0]]], dtype=torch.complex64)
        g = torch.tensor([[[0, 2j]]], dtype=w.dtype)
        rewards = torch.ones(1, 1)
        x = refine_beams(w, w, g, rewards, rewards, 0.1, 1.0)
        self.assertAlmostEqual(float(x.abs()[0, 0, 1]), 0.5, places=5)
        self.assertGreaterEqual(float(physical_sensing_ratio(x, g)), 1.0)
        for gain, reward in [(0.4, 1.0), (1.0, 0.0), (1.0, 0.001)]:
            result = refine_beams(w, w, g * gain, rewards, rewards * reward, 0.1, 1.0)
            self.assertTrue(torch.equal(result, w))

    def test_protected_and_competing_targets(self):
        w = torch.tensor([[[1, 0]]], dtype=torch.complex128)
        g = torch.eye(2, dtype=w.dtype)[None]
        c, s = torch.zeros(1, 1, dtype=torch.double), torch.ones(1, 2, dtype=torch.double)
        out = refine_beams(w, w, g * 1.2, c, s, 1.0, 1.0)
        self.assertTrue(torch.equal(out, w))
        out = refine_beams(w, w, g * 2, c, s, 1.0, 1.0)
        self.assertTrue((physical_sensing_ratio(out, g * 2) >= 1).all())
        w = torch.zeros(1, 1, 2, dtype=w.dtype)
        s[:, 1] = 3
        out = refine_beams(w, w, g * 1.2, c, s, 1.0, 1.0)
        self.assertEqual((physical_sensing_ratio(out, g * 1.2) >= 1).tolist(), [[False, True]])

    def test_joint_projection_keeps_a_binding_echo_constraint(self):
        w = torch.tensor([[[0.4**0.5, 0, 0.6**0.5]]], dtype=torch.complex128)
        g = torch.tensor([[[0.35**-0.5, 0, 0], [0, 0.36**-0.5, 0]]], dtype=w.dtype)
        c = torch.zeros(1, 1, dtype=torch.double)
        s = torch.ones(1, 2, dtype=torch.double)
        x = refine_beams(w, w, g, c, s, 1.0, 1.0)
        expected = torch.tensor([[[0.35, 0.36, 0.29]]], dtype=torch.double)
        torch.testing.assert_close(x.abs().square(), expected, atol=1e-6, rtol=0)
        self.assertTrue((physical_sensing_ratio(x, g) >= 1).all())

    def check_batch(self, device):
        torch.manual_seed(21)
        w = torch.randn(12, 3, 6, device=device, dtype=torch.complex64)
        power = torch.linspace(0.4, 1.6, 12, device=device)
        w *= power.sqrt()[:, None, None] / w.norm(dim=(-2, -1), keepdim=True)
        g = torch.randn(12, 4, 6, device=device, dtype=w.dtype)
        h = torch.randn_like(w)
        c = torch.rand(12, 3, device=device)
        s = 2 * torch.rand(12, 4, device=device)
        s[0] = 0
        g[1] = 0
        g[2, 1] = g[2, 0]
        x = refine_beams(w, h, g, c, s, 0.1, power, queue_lengths=c)

        def score(b):
            served = communication_physics(b, h, 0.1, c, 1.0, 1e-8)["served_packets"]
            success = (physical_sensing_ratio(b, g) >= 1) & (s > 0)
            return (c * served).sum(1) + (s * success).sum(1), success

        old, before = score(w)
        new, after = score(x)
        self.assertTrue((new >= old - 1e-6).all())
        self.assertTrue((~before | after).all())
        self.assertTrue((x.abs().square().sum((-2, -1)) <= power + 1e-6).all())
        self.assertTrue(torch.equal(w[:2], x[:2]))
        self.assertTrue((new > old).any())

    def test_batch(self):
        self.check_batch("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda(self):
        self.check_batch("cuda")
