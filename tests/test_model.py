import unittest

import torch

from pc_gd_gnn import PCGDGNN, PCGDGNNConfig, fold_constant_sc_input
from pc_gd_gnn._ops import communication_physics, physical_sensing_ratio


class TestModel(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.model = PCGDGNN(PCGDGNNConfig(num_layers=2))
        self.h = torch.randn(3, 2, 5, dtype=torch.complex64)
        self.g = torch.randn(3, 4, 5, dtype=torch.complex64)
        self.g /= self.g.norm(dim=-1, keepdim=True)
        self.threshold = torch.full((3, 4), 0.25)
        self.args = (self.h, self.g, torch.ones(3, 2), torch.ones(3, 4), self.threshold, 0.1)

    def test_features_and_backward(self):
        layer = self.model.layers[0]
        self.assertEqual(layer.cc_attention.physics_encoder[0].in_features, 4)
        self.assertEqual(layer.sc_attention.physics_encoder[0].in_features, 3)
        seen = []
        hook = layer.sc_attention.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
        out = self.model(*self.args)
        hook.remove()
        query = self.h / self.h.norm(dim=(-2, -1), keepdim=True)
        y = query @ (self.g / self.threshold.sqrt()[..., None]).mH
        ratio = y.abs().square().sum(1, keepdim=True)
        z = y / ratio.clamp_min(1).sqrt()
        expected = torch.stack((z.real, z.imag, ratio.log1p().expand_as(z.real)), -1)
        torch.testing.assert_close(seen[0], expected)
        out["rate"].sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.model.parameters()))
        with self.assertRaisesRegex(ValueError, "inference"):
            self.model(*self.args, refine=True)

    def test_constant_feature_folding(self):
        state = {key: value.clone() for key, value in self.model.state_dict().items()}
        for i in range(2):
            key = f"layers.{i}.sc_attention.physics_encoder.0.weight"
            state[key] = torch.randn(64, 4)
        new = fold_constant_sc_input(state, self.g, self.threshold, 1.0)
        self.model.load_state_dict(new, strict=True)
        x = torch.randn(10, 3)
        old = torch.cat([x, torch.full((10, 1), torch.log1p(torch.tensor(0.25)))], 1)
        for i, layer in enumerate(self.model.layers):
            prefix = f"layers.{i}.sc_attention.physics_encoder.0."
            expected = old @ state[prefix + "weight"].T + state[prefix + "bias"]
            torch.testing.assert_close(layer.sc_attention.physics_encoder[0](x), expected)
        self.threshold[1, 2] = 0.5
        with self.assertRaisesRegex(ValueError, "varies"):
            fold_constant_sc_input(state, self.g, self.threshold, 1.0)

    def test_physical_outputs_use_final_beams(self):
        self.model.eval()
        q = torch.full((3, 2), 0.7)
        scale = torch.tensor([1.0, 2.0, 3.0])
        power = torch.tensor([0.5, 0.9, 1.2])
        out = self.model(*self.args, total_power=power, queue_lengths=q,
                         packet_rate_scale=scale, refine=True)
        w = out["beams"]
        ratio = physical_sensing_ratio(w, self.g / self.threshold.sqrt()[..., None])
        torch.testing.assert_close(out["sensing_ratio"], ratio)
        torch.testing.assert_close(out["hard_schedule"], (ratio >= 1).float())
        torch.testing.assert_close(out["total_power"], w.abs().square().sum((-2, -1)))
        self.assertTrue((out["total_power"] <= power + 1e-6).all())
        for key, value in communication_physics(w, self.h, 0.1, q, scale, 1e-8).items():
            torch.testing.assert_close(out[key], value)
