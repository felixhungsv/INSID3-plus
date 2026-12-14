"""CPU regression checks with no model downloads."""
import unittest
from unittest.mock import patch

import torch

import models
import opts
from models.local_matching import _refine, cycle_semantic_mask, local_mask


class CycleSemanticTests(unittest.TestCase):
    def test_opt_in_preset(self):
        parser = opts.get_args_parser()
        with patch.object(models, "_build_encoder", return_value=torch.nn.Identity()), \
                patch.object(models.INSID3, "_build_positional_basis", return_value=None):
            base = models.build_insid3_from_args(parser.parse_args(["--device", "cpu"]))
            preset = models.build_insid3_from_args(
                parser.parse_args(["--device", "cpu", "--cycle-semantic"])
            )
        self.assertFalse(base.cycle_semantic)
        self.assertIsNone(base.tau_ensemble)
        self.assertEqual(base.self_support, 0.0)
        self.assertEqual(preset.tau_ensemble, [0.5, 0.6, 0.7, 0.8])
        self.assertEqual(preset.self_support, 0.5)
        self.assertAlmostEqual(preset.ss_max_ref_drop, 0.1)

    def test_localization_and_odd_grid(self):
        fg = torch.zeros(5, 7, dtype=torch.bool)
        fg[:, :3] = True
        features = torch.stack([fg, ~fg]).float()
        target = features.flip(-1)
        expected = fg.flip(-1)
        mg = expected.clone()
        mg[0, 0] = True
        mg[-1, -1] = False
        self.assertTrue(torch.equal(local_mask(features, target, fg), expected))
        self.assertTrue(torch.equal(cycle_semantic_mask(features, target, fg, mg), expected))

    def test_several_references(self):
        torch.manual_seed(0)
        fg = torch.zeros(6, 8, dtype=torch.bool)
        fg[:, :3] = True
        ref, target, mg = torch.randn(5, 6, 8), torch.randn(5, 6, 8), torch.rand(6, 8) > 0.5
        one = cycle_semantic_mask(ref, target, fg, mg)
        # Repeating a reference, or adding one with an empty mask, must not change the result.
        self.assertTrue(torch.equal(cycle_semantic_mask(ref[None], target, fg[None], mg), one))
        self.assertTrue(torch.equal(cycle_semantic_mask(torch.stack([ref] * 3), target, torch.stack([fg] * 3), mg), one))
        more, masks = torch.stack([ref, torch.randn(5, 6, 8)]), torch.stack([fg, torch.zeros_like(fg)])
        self.assertTrue(torch.equal(cycle_semantic_mask(more, target, masks, mg), one))

    def test_semantic_disagreements(self):
        mg = torch.tensor([[True, True, False, False]])
        choice = torch.tensor([[True, False, True, False]])
        target = torch.tensor([[[1., 1., 1., 0.]], [[0., 0., 0., 1.]]])
        expected = torch.tensor([[True, True, True, False]])
        self.assertTrue(torch.equal(_refine(target, mg, choice), expected))

    def test_missing_consensus_only_edits_boundary(self):
        mg = torch.tensor([[True, True, True, False, False, False]])
        expected = torch.tensor([[True, True, False, True, False, False]])
        self.assertTrue(torch.equal(_refine(torch.zeros(2, 1, 6), mg, ~mg), expected))

    def test_degenerate_masks_keep_mg(self):
        x = torch.ones(2, 4, 4)
        mg = torch.eye(4, dtype=torch.bool)
        for mask in (torch.zeros_like(mg), torch.ones_like(mg)):
            self.assertTrue(torch.equal(cycle_semantic_mask(x, x, mask, mg), mg))
            self.assertTrue(torch.equal(cycle_semantic_mask(x, x, mg, mask), mask))
            self.assertIsNone(local_mask(x, x, mask))


if __name__ == "__main__":
    unittest.main()
