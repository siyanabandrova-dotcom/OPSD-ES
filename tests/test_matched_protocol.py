import importlib.util
from pathlib import Path
import sys
import json
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import run
import report
import cost


def value(cmd, key):
    return cmd[cmd.index(key) + 1]


class ProtocolTests(unittest.TestCase):
    def command(self, size, method, seed=42, *extra):
        a = run.parser().parse_args(["--size", size, "--method", method, "--seed", str(seed), *extra])
        run.validate(a)
        model, folder = run.paths(a)
        return a, run.train_command(a, model, folder)

    def test_all_methods_have_same_sampling_and_32_prompts(self):
        for size in ("1.7b", "4b"):
            for method in ("eggroll", "es", "es-no-clip", "gradient"):
                a, cmd = self.command(size, method)
                direct = "--pairs" in cmd
                for key, expected in (("max-completion-length", "1024"), ("temperature", "1.1"),
                                      ("top-p", "0.95"), ("top-k", "20")):
                    flag = "--" + (key if direct else key.replace("-", "_"))
                    self.assertEqual(value(cmd, flag), expected, (size, method, flag))
                if direct:
                    self.assertEqual(value(cmd, "--pairs"), "512")
                    self.assertEqual(value(cmd, "--prompt-groups"), "32")
                else:
                    batch = int(value(cmd, "--per_device_train_batch_size"))
                    accum = int(value(cmd, "--gradient_accumulation_steps"))
                    self.assertEqual(batch * accum * a.gpus * a.nodes, 32)

    def test_clip_pair_changes_only_clip_and_output_location(self):
        for size in ("1.7b", "4b"):
            _, clipped = self.command(size, "es")
            _, unclipped = self.command(size, "es-no-clip")
            differences = [(a, b) for a, b in zip(clipped, unclipped) if a != b]
            self.assertEqual(len(clipped), len(unclipped))
            self.assertEqual(len(differences), 2)
            self.assertIn(("0.05", "0"), differences)

    def test_seed_controls_data_and_es_noise_and_output(self):
        for size in ("1.7b", "4b"):
            for method in ("eggroll", "es", "es-no-clip", "gradient"):
                a, cmd = self.command(size, method, 43)
                self.assertEqual(value(cmd, "--seed"), "43")
                self.assertIn("seed-43", str(run.paths(a)[1]))
                if "--use_es" in cmd:
                    self.assertEqual(value(cmd, "--es_seed"), "43")
                if "--data_seed" in cmd:
                    self.assertEqual(value(cmd, "--data_seed"), "43")

    def test_gradient_is_fixed_teacher_lora(self):
        _, cmd = self.command("4b", "gradient")
        self.assertIn("--fixed_teacher", cmd)
        self.assertEqual(value(cmd, "--lora_r"), "64")
        self.assertEqual(value(cmd, "--lora_alpha"), "128")
        self.assertEqual(value(cmd, "--learning_rate"), "5e-6")
        self.assertEqual(value(cmd, "--optim"), "adamw_torch")

    def test_reject_invalid_effective_batch_and_benchmark_eval(self):
        for flags in (["--gpus", "3"], ["--skip-save"], ["--nodes", "2"]):
            with self.assertRaises(ValueError):
                self.command("1.7b", "es", 42, *flags)

    def test_fixed_checkpoint_is_not_replaced_by_best_test_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for step, pct in ((25, 70), (100, 50)):
                (folder / f"aime24-avg12-checkpoint-{step}-summary.json").write_text(json.dumps({
                    "num_problems": 30, "total_solutions": 360, "val_n": 12, "average_at_n_pct": pct}))
            self.assertEqual(report.score(folder, "aime24", [100], False), 50)
            self.assertEqual(report.score(folder, "aime24", [25, 100], True), 70)
            record = folder / "aime24-avg12-checkpoint-100-summary.json"
            data = json.loads(record.read_text())
            data["num_problems"] = 2
            record.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                report.score(folder, "aime24", [100], False)

    def test_budget_counts_base_once_and_keeps_training_when_reducing_eval(self):
        data = json.loads(cost.DATA.read_text())
        full = cost.estimate(data, cost.SCENARIOS["middle"], checkpoints=4)
        final = cost.estimate(data, cost.SCENARIOS["middle"], checkpoints=1)
        self.assertEqual(full["training_runs"], 16)
        self.assertEqual(full["dataset_evaluations"], 198)
        self.assertEqual(final["dataset_evaluations"], 54)
        self.assertEqual(full["training_gpu_hours"], final["training_gpu_hours"])
        self.assertAlmostEqual(full["evaluation_gpu_hours"] / final["evaluation_gpu_hours"], 198 / 54)


class UnclippedLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        sys.path.insert(0, str(ROOT / "opsd_es"))
        import eggroll_opsd_shared_rollout_population_scaled_train as loss
        cls.loss = loss

    def test_zero_disables_clip_in_all_active_loss_paths(self):
        t = self.torch
        student = t.tensor([[5., -4., 1.], [2., -3., 1.]])
        teacher = t.tensor([[-2., 4., 1.], [-3., 4., 2.]])
        cache = t.log_softmax(teacher, dim=-1)
        expected = t.nn.functional.kl_div(t.log_softmax(student, dim=-1), cache,
                                         log_target=True, reduction="sum").item() / 2
        unclip, true = self.loss.divergence_from_logits(student, teacher, temperature=1., token_clip=0)
        self.assertAlmostEqual(unclip, expected, places=5)
        self.assertAlmostEqual(true, expected, places=5)
        cached, _ = self.loss.divergence_from_cpu_teacher_cache(student, cache, temperature=1., token_clip=0)
        self.assertAlmostEqual(cached, expected, places=5)
        batched, _ = self.loss.tensorized_divergence_from_cpu_teacher_cache(
            student.unsqueeze(0).repeat(2, 1, 1), cache, temperature=1., token_clip=0)
        t.testing.assert_close(batched, t.full_like(batched, expected))
        clipped, _ = self.loss.divergence_from_logits(student, teacher, temperature=1., token_clip=.05)
        self.assertLess(clipped, unclip)


if __name__ == "__main__":
    unittest.main()
