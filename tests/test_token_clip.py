import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "opsd_es"))
import eggroll_opsd_shared_rollout_population_scaled_train as shared
from eggroll_opsd_train_population_scaled import clipped_forward_kl


class TokenClipTest(unittest.TestCase):
    def test_zero_matches_full_kl_and_positive_clip_caps_each_term(self):
        teacher = torch.tensor([[0.8, 0.2], [0.1, 0.9]])
        student = torch.tensor([[0.5, 0.5], [0.7, 0.3]])
        terms = teacher * (teacher.log() - student.log())
        full = terms.sum(-1).mean().item()
        capped = terms.clamp(max=0.05).sum(-1).mean().item()

        for clip, expected in [(0, full), (float("inf"), full), (0.05, capped)]:
            with self.subTest(clip=clip):
                opts = dict(temperature=1.0, token_clip=clip, chunk_tokens=1)
                args = student.log(), teacher.log()
                self.assertAlmostEqual(clipped_forward_kl(*args, **opts), expected, places=6)
                for score in (shared.divergence_from_logits, shared.divergence_from_cpu_teacher_cache):
                    loss, true_kl = score(*args, **opts)
                    self.assertAlmostEqual(loss, expected, places=6)
                    self.assertAlmostEqual(true_kl, full, places=6)
                losses, true_kls = shared.tensorized_divergence_from_cpu_teacher_cache(
                    torch.stack([student, teacher]).log(), teacher.log(), **opts
                )
                torch.testing.assert_close(losses, torch.tensor([expected, 0.0]))
                torch.testing.assert_close(true_kls, torch.tensor([full, 0.0]))
