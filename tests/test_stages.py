from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import cost
import run_suite
import table1


class StageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = ["--run-root", tmp.name]
        self.report = self.root / "table1.md"

    def simulate(self, *args):
        buf = StringIO()
        with redirect_stdout(buf):
            run_suite.main([*self.args, "--dry-run", *args])
        return buf.getvalue()

    def counts(self, text):
        return text.count(" -m torch.distributed.run "), text.count("/eval/evaluate_math.py ")

    def test_a100_wrapper(self):
        project = Path(__file__).resolve().parents[1]
        env = dict(os.environ, RUN_ROOT=str(self.root), CUDA_VISIBLE_DEVICES="", EVAL_WORKERS="4")
        def commands(*args):
            return subprocess.check_output(["bash", "run_all.sh", *args, "--dry-run"],
                                           cwd=project, env=env, text=True)
        for stage, counts in [("probe", (2, 0)), ("main", (10, 102)), ("ablations", (8, 96)),
                              ("gradient", (4, 48)), ("clipping", (4, 48))]:
            self.assertEqual(self.counts(commands(stage)), counts)
        output = commands()
        self.assertEqual(output, commands("all"))
        first, follow_up = output.split("[dry-run] Check 102")
        self.assertEqual(self.counts(first), (10, 102))
        self.assertEqual(self.counts(follow_up), (8, 96))
        second, third = follow_up.split("[dry-run] Check 48 gradient")
        self.assertIn("table1.md", second)
        self.assertEqual(self.counts(second), (4, 48))
        self.assertNotIn("/es-no-clip/", second)
        self.assertIn("table2.md", third)
        self.assertEqual(self.counts(third), (4, 48))
        self.assertNotIn("/gradient/", third)
        self.assertTrue(third.rstrip().endswith("table3.md"))
        self.assertEqual(self.counts(output), (18, 198))
        for pair in ("0,1", "2,3", "4,5", "6,7"):
            self.assertIn(f"CUDA_VISIBLE_DEVICES={pair}", output)
        jobs = [shlex.split(line) for line in output.splitlines() if " -m torch.distributed.run " in line]
        for i, job in enumerate(jobs):
            def value(flag):
                return job[job.index(flag) + 1]
            direct = "--pairs" in job
            self.assertEqual(value("--steps" if direct else "--max_steps"), "1" if i < 2 else "100")
            if i < 2:
                self.assertIn("Qwen/Qwen3-4B", job)
                self.assertIn("--skip-save" if direct else "--skip_final_save", job)
                self.assertIn("/probe/4b/", value("--output-dir" if direct else "--output_dir"))
            if direct:
                self.assertEqual(value("--tensorized-members-per-wave-per-gpu"), "8")
                opsd = Path(value("--standalone")).parent.name == "opsd_es"
                micro = "1" if "Qwen/Qwen3-4B" in job else ("2" if opsd else "4")
                self.assertEqual(value("--tensorized-prompt-microbatch-size"), micro)
                self.assertEqual(value("--score-microbatch-size"), "1")
                self.assertEqual(value("--pairs"), "512")
                self.assertEqual(value("--prompt-groups"), "32")
                self.assertNotIn("--generate-microbatch-size", job)
            else:
                self.assertEqual(value("--per_device_train_batch_size"), "1")
                self.assertEqual(value("--gradient_accumulation_steps"), "4")
                if "--use_es" in job:
                    self.assertEqual(value("--es_wave_size"), "8")
                    self.assertEqual(value("--es_population"), "1024")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_parallel_eval_uses_disjoint_devices_and_propagates_errors(self):
        run = run_suite.run
        args = run.parser().parse_args(["--method", "es", "--size", "4b", "--eval-workers", "4"])
        env = {"CUDA_VISIBLE_DEVICES": "4,5,6,7,0,1,2,3"}
        groups = run.evaluation_groups(args, env)
        self.assertEqual(groups, ["4,5", "6,7", "0,1", "2,3"])
        for invalid in ("", "0,1", "0,1,2,3,4,5,6,0"):
            with self.assertRaises(ValueError):
                run.evaluation_groups(args, {"CUDA_VISIBLE_DEVICES": invalid})
        barrier = threading.Barrier(4, timeout=5)
        seen = []
        def fake(cmd, folder, name, gpus, dry, local):
            seen.append((name, local["CUDA_VISIBLE_DEVICES"], gpus))
            barrier.wait()
        jobs = [([], f"job{i}") for i in range(12)]
        with redirect_stdout(StringIO()), patch.object(run, "execute", side_effect=fake):
            run.evaluate_jobs(jobs, args, self.root, env, groups)
        self.assertCountEqual(seen, [(f"job{i}", groups[i % 4], 2) for i in range(12)])
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "4,5,6,7,0,1,2,3")
        with redirect_stdout(StringIO()), patch.object(run, "execute", side_effect=RuntimeError("failed")):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                run.evaluate_jobs(jobs, args, self.root, env, groups)

    def test_failed_probe_stops_before_main(self):
        project = Path(__file__).resolve().parents[1]
        launcher = self.root / "run_all.sh"
        launcher.write_bytes((project / "run_all.sh").read_bytes())
        fake = self.root / ".venv/bin/python"
        fake.parent.mkdir(parents=True)
        fake.write_text('#!/bin/sh\necho "$*" >> called.log\nexit 19\n')
        fake.chmod(0o700)
        proc = subprocess.run(["bash", str(launcher)], cwd=self.root, capture_output=True)
        self.assertEqual(proc.returncode, 19)
        calls = (self.root / "called.log").read_text().splitlines()
        self.assertEqual(len(calls), 1)
        self.assertIn("--steps 1 --skip-save", calls[0])

    def test_default_and_split_commands(self):
        text = self.simulate()
        first, last = text.split("[dry-run] Check 102")
        self.assertEqual(self.counts(first), (8, 102))
        self.assertEqual(self.counts(last), (8, 96))
        outputs = [line.split("--output_file ")[1] for line in text.splitlines()
                   if "/eval/evaluate_math.py " in line]
        self.assertEqual(len(set(outputs)), 198)
        self.assertEqual(self.counts(self.simulate("--stage", "main")), (8, 102))
        self.assertEqual(self.counts(self.simulate("--phase", "train")), (8, 0))
        self.assertEqual(self.counts(self.simulate("--phase", "eval")), (0, 102))
        for stage in ("gradient", "clipping"):
            for phase, counts in [("train", (4, 0)), ("eval", (0, 48))]:
                output = self.simulate("--stage", stage, "--phase", phase)
                self.assertTrue(output.startswith("[dry-run] Check 102"))
                self.assertEqual("table2.md" in output, stage == "clipping" or phase == "eval")
                self.assertEqual(self.counts(output), counts)
        self.assertEqual(list(self.root.iterdir()), [])

    def fake_run(self, argv):
        a = run_suite.run.parser().parse_args(argv)
        self.calls.append((a.size, a.method, a.seed))
        if a.method in ("gradient", "es-no-clip"):
            self.assertTrue(self.report.is_file())
        if a.method == "es-no-clip":
            self.assertTrue((self.root / "table2.md").is_file())
            self.assertEqual(len(list(self.root.glob("*/gradient/*/*-summary.json"))), 48)
        _, path = run_suite.run.paths(a)
        path.mkdir(parents=True)
        if a.method.startswith("es"):
            cmd = run_suite.run.train_command(a, *run_suite.run.paths(a))
            (path / "experiment.json").write_text(json.dumps({"command": cmd}))
            (path / "dataset.json").write_text('{"fingerprint":"fixture"}')
            (path / "resolved-arguments.json").write_text('{"dataset":{"fingerprint":"fixture"}}')
        for step in ([None] if a.method == "base" else a.eval_steps):
            tag = "base" if step is None else f"checkpoint-{step}"
            correct = {25: {42: 252, 43: 144}, 100: {42: 180, 43: 216}}.get(step, {}).get(a.seed, 108)
            for dataset in a.eval_datasets:
                out = path / f"{dataset}-avg12-{tag}.json"
                out.write_text('{"fixture":true}')
                base = f"Qwen/Qwen3-{a.size.upper()}"
                adapter = None
                if a.method == "gradient":
                    adapter = str(path / tag)
                elif step:
                    base = str(run_suite.run.evaluation_checkpoint(a, path, step))
                command = ["--base_model", base, "--dataset", dataset, "--output_file", str(out),
                           "--seed", str(a.eval_seed)]
                if adapter:
                    command.extend(["--checkpoint_dir", adapter])
                (path / f"{out.stem}-command.json").write_text(json.dumps(command))
                data = dict(dataset=dataset, seed=a.eval_seed, num_problems=30, total_solutions=360,
                            base_model=base, adapter_path=adapter, record_bytes=out.stat().st_size,
                            val_n=12, enable_thinking=True, temperature=1.0, top_p=0.95, top_k=-1,
                            min_p=0, presence_penalty=0, max_new_tokens=38912,
                            average_at_n=correct, average_at_n_pct=correct / 360 * 100)
                (path / f"{dataset}-avg12-{tag}-summary.json").write_text(json.dumps(data))

    def test_order_and_report(self):
        self.calls = []
        with patch.object(run_suite.run, "main", side_effect=self.fake_run):
            run_suite.main(self.args)
        self.assertEqual([m for _, m, _ in self.calls],
                         ["base", "eggroll", "eggroll", "es", "es"] * 2
                         + ["gradient"] * 4 + ["es-no-clip"] * 4)
        self.assertEqual(len(list(self.root.rglob("*-summary.json"))), 198)
        second = (self.root / "table2.md").read_text()
        third = (self.root / "table3.md").read_text()
        self.assertIn("| OPSD-ES |", second)
        self.assertIn("| Gradient OPSD |", second)
        self.assertNotIn("no clip", second)
        self.assertIn("| OPSD-ES clip |", third)
        self.assertIn("| OPSD-ES no clip |", third)
        self.assertNotIn("Gradient OPSD", third)
        for comparison in (second, third):
            self.assertNotIn("EGGROLL", comparison)
            self.assertEqual(comparison.split("## All checkpoints")[1].count("| Qwen3-"), 32)
        text = self.report.read_text()
        self.assertIn("55.00 ± 7.07", text)
        self.assertIn("65.00 ± 7.07", text)
        self.assertEqual(text.split("## All checkpoints")[1].count("| Qwen3-"), 32)

    def test_stale_table_does_not_unlock_ablations(self):
        self.calls = []
        with patch.object(run_suite.run, "main", side_effect=self.fake_run):
            run_suite.main([*self.args, "--stage", "main"])
        self.assertTrue(self.report.exists())
        with patch.object(run_suite.run, "main") as launch:
            with self.assertRaisesRegex(SystemExit, "expected seed"):
                run_suite.main([*self.args, "--stage", "ablations", "--eval-seed", "2345"])
            (self.root / "4b/es/seed-43/hmmt25-avg12-checkpoint-75-summary.json").unlink()
            with self.assertRaisesRegex(SystemExit, "hmmt25-avg12-checkpoint-75"):
                run_suite.main([*self.args, "--stage", "gradient", "--phase", "train"])
            launch.assert_not_called()
            with self.assertRaisesRegex(SystemExit, "Follow-up runs blocked"):
                run_suite.main(self.args)
            self.assertEqual(launch.call_count, 10)

    def test_incomplete_gradient_blocks_clipping_even_with_old_table(self):
        self.calls = []
        with patch.object(run_suite.run, "main", side_effect=self.fake_run):
            run_suite.main([*self.args, "--stage", "main"])
            run_suite.main([*self.args, "--stage", "gradient"])
        self.assertTrue((self.root / "table2.md").exists())
        self.assertFalse((self.root / "table3.md").exists())
        missing = self.root / "4b/gradient/seed-43/hmmt25-avg12-checkpoint-75-summary.json"
        missing.unlink()
        with patch.object(run_suite.run, "main") as launch:
            with self.assertRaisesRegex(SystemExit, "Table 2.*hmmt25-avg12-checkpoint-75"):
                run_suite.main([*self.args, "--stage", "clipping", "--phase", "train"])
            launch.assert_not_called()
            with self.assertRaisesRegex(SystemExit, "Table 2"):
                run_suite.main([*self.args, "--stage", "ablations"])
            self.assertEqual(launch.call_count, 4)
            for call in launch.call_args_list:
                self.assertIn("gradient", call.args[0])

    def test_stage_costs_add_up(self):
        data = json.loads(cost.DATA.read_text())
        for scenario in cost.SCENARIOS.values():
            first, last, full = [cost.estimate(data, scenario, stage=s)
                                 for s in ("main", "ablations", "all")]
            self.assertEqual((first["dataset_evaluations"], last["dataset_evaluations"]), (102, 96))
            for key in ("training_runs", "dataset_evaluations", "total_gpu_hours"):
                self.assertAlmostEqual(first[key] + last[key], full[key])
            main, follow, total = [cost.estimate(data, scenario, stage=s, single_node=True)
                                   for s in ("main", "ablations", "all")]
            self.assertGreater(main["evaluation_gpu_hours"], first["evaluation_gpu_hours"])
            self.assertGreater(main["probe_gpu_hours"], 0)
            self.assertEqual(follow["probe_gpu_hours"], 0)
            gradient, clipping = [cost.estimate(data, scenario, stage=s, single_node=True)
                                  for s in ("gradient", "clipping")]
            for result in (gradient, clipping):
                self.assertEqual(result["training_runs"], 4)
                self.assertEqual(result["dataset_evaluations"], 48)
                self.assertEqual(result["probe_gpu_hours"], 0)
            self.assertAlmostEqual(gradient["total_gpu_hours"] + clipping["total_gpu_hours"],
                                   follow["total_gpu_hours"])
            self.assertAlmostEqual(main["total_gpu_hours"] + follow["total_gpu_hours"], total["total_gpu_hours"])
