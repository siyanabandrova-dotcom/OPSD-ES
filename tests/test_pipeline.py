"""Run the real suite and reports with file-producing doubles for GPU processes."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import run
import run_suite
import report
import report_best_avg12


class PipelineTest(unittest.TestCase):
    def invoke(self, cmd, **opts):
        def arg(flag):
            return cmd[cmd.index(flag) + 1]

        if "torch.distributed.run" in cmd:
            direct = "--pairs" in cmd
            folder = Path(arg("--output-dir" if direct else "--output_dir"))
            method = folder.parent.name
            self.trainings.append((folder.parents[1].name, method, folder.name))
            if method == "gradient":
                self.assertTrue((self.root / "table1.md").exists())
            if method == "es-no-clip":
                self.assertTrue((self.root / "table2.md").exists())
            steps = int(arg("--steps" if direct else "--max_steps"))
            rows = [dict(step=i, prompts=32, population=1024, population_members=1024,
                         members_per_prompt=32, member_rollouts=i*1024, center_rollouts=i*32)
                    for i in range(1, steps + 1)]
            lines = "".join(json.dumps(r) + "\n" for r in rows)
            if direct:
                (folder / "dataset.json").write_text('{"fingerprint":"fixture"}')
                (folder / "train-metrics.jsonl").write_text(lines)
                (folder / "train-summary.json").write_text(json.dumps(dict(status="complete", last_metrics=rows[-1])))
            else:
                (folder / "resolved-arguments.json").write_text('{"dataset":{"fingerprint":"fixture"}}')
                (folder / "step-timings.jsonl").write_text(lines)
                if method != "gradient":
                    (folder / "es-phase-timings.jsonl").write_text(lines)
            for i in range(25, steps + 1, 25):
                name = f"checkpoint-{i:04d}" if method == "eggroll" else f"checkpoint-{i}"
                if direct and i == steps:
                    name = "final-model"
                checkpoint = folder / name
                checkpoint.mkdir()
                if method == "gradient":
                    (checkpoint / "adapter_config.json").write_text("{}")
                    (checkpoint / "adapter_model.safetensors").write_bytes(b"fixture")
                else:
                    (checkpoint / "config.json").write_text("{}")
                    (checkpoint / "model.safetensors").write_bytes(b"fixture")
        elif cmd[1].endswith("fix_eggroll_checkpoint_for_vllm.py"):
            target = Path(cmd[2] + "_vllm")
            target.mkdir(exist_ok=True)
            (target / "config.json").write_text("{}")
            (target / "model.safetensors").write_bytes(b"fixture")
        elif cmd[1].endswith("evaluate_math.py"):
            path = Path(arg("--output_file"))
            self.evals.append(path)
            adapter = arg("--checkpoint_dir") if "--checkpoint_dir" in cmd else None
            if path.parent.name != "base":
                self.assertTrue(Path(adapter or arg("--base_model")).is_dir())
            data = dict(base_model=arg("--base_model"), adapter_path=adapter, dataset=arg("--dataset"),
                        seed=int(arg("--seed")), val_n=int(arg("--val_n")), temperature=float(arg("--temperature")),
                        top_p=float(arg("--top_p")), top_k=int(arg("--top_k")), min_p=float(arg("--min_p")),
                        max_new_tokens=int(arg("--max_new_tokens")), presence_penalty=float(arg("--presence_penalty")),
                        enable_thinking=True, num_problems=30, total_solutions=360, average_at_n=180,
                        average_at_n_pct=50.0)
            path.write_text(json.dumps(data))
            data["record_bytes"] = path.stat().st_size
            path.with_name(path.stem + "-summary.json").write_text(json.dumps(data))
        elif cmd[1].endswith("report_best_avg12.py"):
            with patch.object(sys, "argv", cmd[1:]), self.assertRaises(SystemExit) as completed:
                report_best_avg12.main()
            self.assertEqual(completed.exception.code, 0)
        elif cmd[1:] != ["-m", "pip", "freeze"]:
            self.fail(f"Unexpected call {cmd}")
        return subprocess.CompletedProcess(cmd, 0)

    def test_complete_relaunch_and_repair_missing_eval(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
             patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"}), \
             patch.object(run.subprocess, "run", side_effect=self.invoke), \
             patch.object(run.subprocess, "check_output", return_value="fixture"):
            self.root = Path(tmp)
            self.trainings, self.evals = [], []
            args = ["--run-root", tmp, "--eval-workers", "4"]
            run_suite.main(args)
            self.assertEqual(len(self.trainings), 16)
            self.assertEqual(len(set(self.evals)), 198)
            self.assertEqual(len(self.evals), 198)
            self.assertEqual(len(list(self.root.rglob("best-checkpoint-table.md"))), 16)
            reports = [(self.root / f"table{i}.md").read_text() for i in (1, 2, 3)]
            for flag in ([], ["--best"]):
                with patch.object(sys, "argv", ["report.py", tmp, *flag]):
                    report.main()
            self.evals.clear()
            self.trainings.clear()
            run_suite.main(args)
            self.assertEqual((self.trainings, self.evals), ([], []))
            missing = self.root / "4b/gradient/seed-43/aime25-avg12-checkpoint-75-summary.json"
            missing.unlink()
            run_suite.main(args)
            self.assertEqual(self.trainings, [])
            self.assertEqual(self.evals, [missing.with_name("aime25-avg12-checkpoint-75.json")])
            self.assertEqual(reports, [(self.root / f"table{i}.md").read_text() for i in (1, 2, 3)])
            dataset = self.root / "4b/es-no-clip/seed-43/resolved-arguments.json"
            dataset.write_text('{"dataset":{"fingerprint":"other"}}')
            with self.assertRaisesRegex(SystemExit, "training datasets"):
                run_suite.main(args)
