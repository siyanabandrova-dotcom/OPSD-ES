import importlib.util
from pathlib import Path
import sys
import json
import tempfile
import unittest
from unittest.mock import patch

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
                    "num_problems": 30, "total_solutions": 360, "val_n": 12, "average_at_n_pct": pct,
                    "average_at_n": pct * 360 // 100, "seed": 1234, "dataset": "aime24",
                    "enable_thinking": True, "temperature": 1.0, "top_p": .95, "top_k": -1,
                    "min_p": 0, "presence_penalty": 0, "max_new_tokens": 38912}))
            self.assertEqual(report.score(folder, "aime24", [100], False), 50)
            self.assertEqual(report.score(folder, "aime24", [25, 100], True), 70)
            record = folder / "aime24-avg12-checkpoint-100-summary.json"
            data = json.loads(record.read_text())
            for key, bad in (("num_problems", 2), ("seed", 42), ("average_at_n", 300),
                             ("temperature", 1.1), ("dataset", "aime25")):
                record.write_text(json.dumps({**data, key: bad}))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    report.score(folder, "aime24", [100], False)

    def test_eggroll_eval_uses_saved_directory_names_and_correct_final_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            for size in ("1.7b", "4b"):
                folder = Path(tmp) / size / "eggroll" / "seed-42"
                names = ["checkpoint-0025", "checkpoint-0050", "checkpoint-0075", "final-model"]
                for name in names:
                    (folder / name).mkdir(parents=True)
                    (folder / name / "config.json").write_text("{}")
                    (folder / name / "model.safetensors").write_bytes(b"fixture")
                (folder / "experiment.json").write_text(json.dumps({"command": ["--steps", "100", "--model", "Qwen/Qwen3-" + size.upper()]}))
                (folder / "train-rank0.complete.json").write_text('{"complete":true}')
                flags = ["--run-root", tmp, "--size", size, "--method", "eggroll",
                         "--phase", "eval", "--eval-datasets", "aime24"]
                with patch.object(run, "execute") as launch:
                    run.main(flags)
                    calls = [c.args[0] for c in launch.call_args_list if "--base_model" in c.args[0]]
                    self.assertEqual([Path(value(c, "--base_model")).name for c in calls], names)
                    with self.assertRaisesRegex(ValueError, "Training used"):
                        run.main(flags + ["--steps", "25", "--eval-steps", "25"])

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

    def test_boxed_reward_handles_unparseable_exact_and_missing_answers(self):
        source = ROOT / "eggroll_baseline" / "eggroll_opsd_train_population_scaled.py"
        spec = importlib.util.spec_from_file_location("baseline_reward", source)
        reward = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reward)
        self.assertTrue(reward.grade_answer(r"BG \perp FG", r"BG \perp FG"))
        self.assertFalse(reward.grade_answer("", ""))
        self.assertFalse(reward.grade_answer("4", "5"))
        self.assertTrue(reward.grade_answer("0.5", r"\frac{1}{2}"))
        self.assertEqual(reward.ground_truth_from_solution(r"Reasoning \boxed{", "66"), "66")
        self.assertEqual(reward.ground_truth_from_solution(r"Reasoning \boxed{ }", ""), "")
        self.assertEqual(reward.ground_truth_from_solution(r"Reasoning \boxed{0}", "1"), "0")

    def test_prompt_padding_and_completion_masks_match_teacher_and_student(self):
        from generation_utils import build_distillation_inputs
        t = self.torch
        batch = {"student_prompt_length": 3,
                 "student_prompts": t.tensor([[1, 0, 0], [1, 2, 3]]),
                 "teacher_prompts": t.tensor([[4, 5], [6, 0]])}
        for role in ("student", "teacher"):
            batch[role + "_prompt_attention_mask"] = batch[role + "_prompts"].ne(0).long()
        ids = t.tensor([[1, 0, 0, 7, 0, 0], [1, 2, 3, 8, 9, 0]])
        # A first stop token can have the same ID as padding (row 0).
        mask = t.tensor([[1, 0, 0, 1, 1, 0], [1, 1, 1, 1, 1, 0]])
        build_distillation_inputs(batch, ids, mask, 0)
        self.assertEqual(batch["student_input_ids"][:, 2].tolist(), [1, 3])
        self.assertEqual(batch["teacher_input_ids"][:, 1].tolist(), [5, 6])
        self.assertEqual(batch["labels"].tolist(), [[-100]*3+[7, 0, -100], [-100]*3+[8, 9, -100]])
        t.testing.assert_close(batch["student_attention_mask"][:, 3:], batch["teacher_attention_mask"][:, 2:])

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
