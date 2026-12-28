"""Small CPU-only checks. No pretrained weights or network access required."""
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "opsd_es")]
import run
import report


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_clip_pair_matches_all_other_settings(self):
        for size in ["1.7b", "4b"]:
            def manifest(method, *opts):
                args = run.parser().parse_args(["--method", method, "--size", size, *opts])
                return {"command": run.train_command(args, *run.paths(args))}
            clip = manifest("es")
            run.check_clip_pair(clip, manifest("es-no-clip"))
            for key, val in [("--wave-members", "4"), ("--seed", "43"), ("--steps", "99")]:
                with self.assertRaisesRegex(ValueError, "Clipping pair"):
                    run.check_clip_pair(clip, manifest("es-no-clip", key, val))

    def test_trainer_parsers_accept_real_launch_arguments(self):
        from opsd_train import TrlParser, CustomScriptArguments, GOLDConfig, ModelConfig
        for size in ("1.7b", "4b"):
            for method in ("eggroll", "es", "gradient", "es-no-clip"):
                args = run.parser().parse_args(["--method", method, "--size", size, "--seed", "43"])
                cmd = run.train_command(args, *run.paths(args))
                idx = next(i for i, item in enumerate(cmd) if item.endswith(".py"))
                if "--pairs" in cmd:
                    src = Path(cmd[idx]).parent
                    helper = load_module("rollout_helper", src / "eggroll_opsd_train_population_scaled.py")
                    with patch.dict(sys.modules, {"eggroll_opsd_train_population_scaled": helper}), \
                         patch.object(sys, "argv", cmd[idx:]):
                        direct = load_module("rollout_parser", cmd[idx]).parse_args()
                    self.assertEqual((direct.seed, direct.steps, direct.prompt_groups, direct.pairs),
                                     (43, 100, 32, 512))
                    self.assertEqual(direct.token_clip, 0 if method == "es-no-clip" else .05)
                    training = direct
                else:
                    parser = TrlParser((CustomScriptArguments, GOLDConfig, ModelConfig))
                    script, training, model = parser.parse_args_and_config(args=cmd[idx+1:] + ["--use_cpu", "True"])
                    self.assertEqual((training.seed, training.data_seed, training.max_steps, training.save_steps,
                                      training.gradient_accumulation_steps), (43, 43, 100, 25, 4))
                    self.assertEqual((script.fixed_teacher, model.use_peft), (method == "gradient",)*2)
                    self.assertEqual(script.use_es, method != "gradient")
                    self.assertEqual(script.jsd_token_clip, 0 if method == "es-no-clip" else .05)
                self.assertEqual((training.top_p, training.top_k, training.temperature,
                                  training.max_completion_length), (.95, 20, 1.1, 1024))

    def test_steps_and_real_es_updates(self):
        for size, method in [("4b", "es"), ("1.7b", "es"), ("4b", "eggroll"), ("4b", "gradient")]:
            args = run.parser().parse_args(["--size", size, "--method", method, "--steps", "2"])
            log = self.root / ("train-metrics.jsonl" if size == "1.7b" or method == "eggroll" else "step-timings.jsonl")
            phases = self.root / "es-phase-timings.jsonl"
            def line(i):
                return json.dumps(dict(step=i, prompts=32, population=1024, population_members=1024,
                                       members_per_prompt=32, member_rollouts=i*1024, center_rollouts=i*32)) + "\n"
            log.write_text(line(1) + line(2))
            phases.write_text(line(1) + line(2))
            (self.root / "train-summary.json").write_text(json.dumps({"status":"complete", "last_metrics":{"step":2}}))
            run.verify_training(args, self.root)
            if method == "es" and size == "4b":
                phases.write_text(line(1))
                with self.assertRaisesRegex(ValueError, "ES update"):
                    run.verify_training(args, self.root)
            log.write_text(line(1) + line(1))
            with self.assertRaisesRegex(ValueError, "consecutive"):
                run.verify_training(args, self.root)

    def test_incomplete_or_wrong_adapter_cannot_be_reused(self):
        folder = self.root / "4b/gradient/seed-42"
        folder.mkdir(parents=True)
        args = ["--size", "4b", "--method", "gradient", "--run-root", str(self.root), "--phase", "eval"]
        (folder / "experiment.json").write_text(json.dumps({"command": ["--max_steps", "100",
                                                            "--model_name_or_path", "Qwen/Qwen3-4B"]}))
        with self.assertRaisesRegex(ValueError, "completion record"):
            run.main(args)
        (folder / "train-rank0.complete.json").write_text('{"complete":true}')
        adapter = folder / "checkpoint-25"
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text("{}")
        with self.assertRaisesRegex(FileNotFoundError, "LoRA"):
            run.main(args)

    def test_incomplete_training_does_not_replace_provenance(self):
        folder = self.root / "4b/gradient/seed-42"
        folder.mkdir(parents=True)
        (folder / "train-rank0.log").write_text("interrupted")
        (folder / "packages.txt").write_text("old versions")
        with patch.object(run.subprocess, "run") as process, self.assertRaisesRegex(ValueError, "Incomplete"):
            run.main(["--size", "4b", "--method", "gradient", "--run-root", str(self.root), "--phase", "train"])
        process.assert_not_called()
        self.assertEqual((folder / "packages.txt").read_text(), "old versions")
        self.assertFalse((folder / "experiment.json").exists())

    def test_missing_and_empty_weight_shards(self):
        (self.root / "config.json").write_text("{}")
        index = {"weight_map": {"layer1": "a.safetensors", "layer2": "b.safetensors"}}
        (self.root / "model.safetensors.index.json").write_text(json.dumps(index))
        (self.root / "a.safetensors").write_bytes(b"fixture")
        for missing in (True, False):
            if not missing:
                (self.root / "b.safetensors").touch()
            with self.assertRaisesRegex(FileNotFoundError, "incomplete checkpoint"):
                run.verify_checkpoint(self.root)
        (self.root / "b.safetensors").write_bytes(b"fixture")
        run.verify_checkpoint(self.root)

    def test_stripping_shards_preserves_original_and_handles_stale_destinations(self):
        import torch
        from safetensors.torch import save_file, load_file
        from fix_eggroll_checkpoint_for_vllm import strip_master_weights
        src = self.root / "checkpoint-25"
        src.mkdir()
        shard = self.root / "original.safetensors"
        tensor = torch.arange(8).to(torch.bfloat16)
        save_file({"layer.weight": tensor, "layer.master_weight": tensor.float()}, shard)
        (src / "a.safetensors").symlink_to(shard)
        save_file({"other.master_weight": tensor.float()}, src / "b.safetensors")
        index = {"metadata": {"total_size": 80}, "weight_map": {"layer.weight": "a.safetensors",
                 "layer.master_weight": "a.safetensors", "other.master_weight": "b.safetensors"}}
        (src / "model.safetensors.index.json").write_text(json.dumps(index))
        out = strip_master_weights(src)
        self.assertEqual(out, strip_master_weights(src))
        self.assertIn("layer.master_weight", load_file(shard))
        self.assertEqual(load_file(out / "b.safetensors"), {})
        result = load_file(out / "a.safetensors")
        self.assertEqual(list(result), ["layer.weight"])
        torch.testing.assert_close(result["layer.weight"], tensor)
        index = json.loads((out / "model.safetensors.index.json").read_text())
        self.assertEqual(index, {"metadata": {"total_size": 16}, "weight_map": {"layer.weight":"a.safetensors"}})
        (src / "config.json").write_text("{}")
        with self.assertRaises(FileExistsError):
            strip_master_weights(src)
        self.assertTrue((out / "a.safetensors").exists())
        (out / ".vllm_stripped").unlink()
        with self.assertRaises(FileExistsError):
            strip_master_weights(src)
        self.assertTrue((out / "a.safetensors").exists())

    def test_both_direct_generators_keep_the_first_model_eos(self):
        import torch
        es = load_module("direct_es", "opsd_es/eggroll_opsd_train_population_scaled.py")
        egg = load_module("direct_egg", "eggroll_baseline/eggroll_opsd_train_population_scaled.py")
        ids = torch.tensor([[2, 1], [3, 5]])
        batch = SimpleNamespace(input_ids=ids, attention_mask=torch.ones_like(ids))
        class Tokenizer:
            padding_side = "right"
            eos_token_id = 9
            pad_token_id = 0
            def __call__(self, *args, **kwargs):
                return batch
        def generate(**kwargs):
            self.assertEqual(sorted(kwargs["eos_token_id"]), [0, 9])
            return torch.tensor([[2, 1, 0, 0, 0], [3, 5, 6, 9, 0]])
        model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[9, 0]), generate=generate)
        tok = Tokenizer()
        opts = dict(temperature=1.1, top_k=20, top_p=.95, max_completion_length=3, sample_seed=42)
        with patch.object(torch.cuda, "manual_seed"), patch.object(torch.cuda, "manual_seed_all"):
            for result in (es.generate_student_batch(model, tok, ["a", "b"], max_prompt_length=2,
                                                     device="cpu", **opts),
                           egg.generate_student_from_ids(model, tok, ids, batch.attention_mask, **opts)):
                self.assertEqual([x.tolist() for x in result], [[0], [6, 9]])

    def test_qwen_window_preserves_logits_gradients_and_unequal_prompts(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from generation_utils import completion_logits
        import eggroll_opsd_shared_rollout_population_scaled_train as direct
        config = Qwen3Config(vocab_size=32, hidden_size=16, num_hidden_layers=1,
                              intermediate_size=24, num_attention_heads=2,
                              num_key_value_heads=1, head_dim=8, pad_token_id=0)
        model = Qwen3ForCausalLM(config).cpu().eval()
        ids = torch.tensor([[1, 2, 3, 4, 5], [0, 0, 3, 5, 6]])
        mask = ids.ne(0).long()
        full = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, 2:-1]
        short = completion_logits(model, ids, mask, 3)
        torch.testing.assert_close(full, short)
        for parameter in [model.lm_head.weight, model.model.layers[0].self_attn.q_proj.weight]:
            def grad(logits):
                return torch.autograd.grad(logits.square().sum(), parameter, retain_graph=True)[0]
            torch.testing.assert_close(grad(full), grad(short))
        prompts = [torch.tensor([1, 3, 7]), torch.tensor([2])]
        completions = [torch.tensor([4, 5]), torch.tensor([3, 6, 9])]
        common = dict(completions=completions, temperature=1.1, pad_token_id=0, device="cpu")
        caches = direct.cache_privileged_teacher_distributions(model, teacher_prompt_ids=prompts,
                                                               microbatch_size=2, **common)
        for p, c, cache in zip(prompts, completions, caches):
            ref = model(input_ids=torch.cat([p, c])[None], use_cache=False).logits[0, len(p)-1:-1]
            torch.testing.assert_close(cache, torch.log_softmax(ref / 1.1, -1))
        clipped, total = direct.tensorized_policy_divergences_from_cache(
            model, student_prompt_ids=prompts, teacher_log_probs=caches, member_count=2, token_clip=.05,
            prompt_microbatch_size=2, **common)
        for value in (clipped, total):
            torch.testing.assert_close(value, torch.zeros(2, 2), atol=1e-6, rtol=0)

    def test_frozen_teacher_and_clipping_with_real_lora_adapter(self):
        import torch
        from peft import get_peft_model, LoraConfig
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from opsd_trainer import OPSDTrainer
        torch.manual_seed(7)
        config = Qwen3Config(vocab_size=32, hidden_size=16, num_hidden_layers=1,
                             intermediate_size=24, num_attention_heads=2,
                             num_key_value_heads=1, head_dim=8, pad_token_id=0)
        model = Qwen3ForCausalLM(config).cpu().eval()
        teacher = torch.tensor([[2, 3, 5, 6, 9]])
        student = torch.tensor([[1, 4, 6, 9]])
        with torch.no_grad():
            initial = model(teacher).logits[:, 2:-1]
        model = get_peft_model(model, LoraConfig(r=2, target_modules=["q_proj", "v_proj"],
                                                init_lora_weights=False, task_type="CAUSAL_LM")).eval()
        self.assertFalse(torch.allclose(initial, model(teacher).logits[:, 2:-1]))
        inputs = dict(student_input_ids=student, teacher_input_ids=teacher,
                      student_attention_mask=torch.ones_like(student),
                      teacher_attention_mask=torch.ones_like(teacher),
                      labels=student, student_prompt_length=2, teacher_prompt_length=3)
        trainer = SimpleNamespace(fixed_teacher=True, use_ema_teacher=False, use_thinking_machines_loss=False,
                                  accelerator=SimpleNamespace(unwrap_model=lambda model: model),
                                  generalized_jsd_loss=OPSDTrainer.generalized_jsd_loss,
                                  temperature=1.1, beta=0, top_k_loss=None, jsd_token_clip=.05)
        for clip in (0, .05):
            trainer.jsd_token_clip = clip
            loss = OPSDTrainer.compute_loss(trainer, model, inputs)
            student_logits = model(student).logits[:, 1:-1]
            t = torch.log_softmax(initial / 1.1, -1)
            s = torch.log_softmax(student_logits / 1.1, -1)
            pointwise = t.exp() * (t - s)
            expected = (pointwise.clamp(max=clip) if clip else pointwise).sum(-1).mean()
            torch.testing.assert_close(loss, expected)
            es = OPSDTrainer.kl_per_sequence(student_logits, initial, temperature=1.1, token_clip=clip)
            torch.testing.assert_close(es.mean(), expected)
            self.assertTrue(loss.requires_grad)

    def test_evaluation_contract_and_truncated_record(self):
        dummy = SimpleNamespace(LLM=None, SamplingParams=SimpleNamespace)
        with patch.dict(sys.modules, {"vllm": dummy}):
            ev = load_module("evaluate_math", "opsd_es/eval/evaluate_math.py")
        ev.load_dataset = lambda *a, **k: [dict(id=i, problem=f"test{i}", answer="3") for i in range(30)]
        engine = SimpleNamespace(model_config=SimpleNamespace(dtype="bf16", quantization=None),
                                 cache_config=SimpleNamespace(cache_dtype="auto"))
        samples = [SimpleNamespace(index=i, token_ids=[1], finish_reason="stop", text=r"\boxed{3}")
                   for i in range(12)]
        llm = SimpleNamespace(llm_engine=engine, generate=lambda *a, **k: [SimpleNamespace(outputs=samples)]*30)
        tokenizer = SimpleNamespace(apply_chat_template=lambda *a, **k: "prompt")
        folder = self.root / "4b/gradient/seed-42"
        folder.mkdir(parents=True)
        out = folder / "aime25-avg12-checkpoint-25.json"
        summary = folder / (out.stem + "-summary.json")
        adapter = str(folder / "checkpoint-25")
        command = ["--base_model", "Qwen/Qwen3-4B", "--checkpoint_dir", adapter,
                   "--dataset", "aime25", "--output_file", str(out), "--seed", "1234"]
        (folder / (out.stem + "-command.json")).write_text(json.dumps(command))
        def evaluate():
            with redirect_stdout(io.StringIO()):
                ev.evaluate_math500(llm, tokenizer, 38912, temperature=1., top_k=-1,
                    output_file=str(out), dataset_name="aime25", base_model_name="Qwen/Qwen3-4B",
                    lora_request=SimpleNamespace(lora_path=adapter), val_n=12)
        samples[-1].finish_reason = "abort"
        with self.assertRaisesRegex(ValueError, "Unfinished"):
            evaluate()
        self.assertFalse(summary.exists())
        samples[-1].finish_reason = "length"
        samples[-1].index = 0
        with self.assertRaisesRegex(ValueError, "duplicated"):
            evaluate()
        samples[-1].index = 11
        evaluate()
        self.assertEqual(report.validated_score(summary, "aime25", 1234), 100.)
        data = json.loads(summary.read_text())
        summary.write_text(json.dumps(dict(data, adapter_path=adapter + "0")))
        with self.assertRaisesRegex(ValueError, "Wrong model"):
            report.validated_score(summary, "aime25", 1234)
        invocation = folder / (out.stem + "-command.json")
        invocation.write_text(json.dumps([adapter + "0" if flag == adapter else flag for flag in command]))
        with self.assertRaisesRegex(ValueError, "Wrong checkpoint step"):
            report.validated_score(summary, "aime25", 1234)
        invocation.write_text(json.dumps(command))
        summary.write_text(json.dumps(data))
        out.write_text("{}")
        with self.assertRaisesRegex(ValueError, "truncated"):
            report.validated_score(summary, "aime25", 1234)
