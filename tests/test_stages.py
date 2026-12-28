from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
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
        for phase, counts in [("train", (8, 0)), ("eval", (0, 96))]:
            output = self.simulate("--stage", "ablations", "--phase", phase)
            self.assertTrue(output.startswith("[dry-run] Check 102"))
            self.assertEqual(self.counts(output), counts)
        self.assertEqual(list(self.root.iterdir()), [])

    def fake_run(self, argv):
        a = run_suite.run.parser().parse_args(argv)
        self.calls.append((a.size, a.method, a.seed))
        if a.method in ("gradient", "es-no-clip"):
            self.assertTrue(self.report.is_file())
            return
        _, path = run_suite.run.paths(a)
        path.mkdir(parents=True)
        for step in ([None] if a.method == "base" else a.eval_steps):
            tag = "base" if step is None else f"checkpoint-{step}"
            correct = {25: {42: 252, 43: 144}, 100: {42: 180, 43: 216}}.get(step, {}).get(a.seed, 108)
            for dataset in a.eval_datasets:
                data = dict(dataset=dataset, seed=a.eval_seed, num_problems=30, total_solutions=360,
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
        self.assertEqual(len(list(self.root.rglob("*-summary.json"))), 102)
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
                run_suite.main([*self.args, "--stage", "ablations", "--phase", "train"])
            launch.assert_not_called()
            with self.assertRaisesRegex(SystemExit, "Follow-up runs blocked"):
                run_suite.main(self.args)
            self.assertEqual(launch.call_count, 10)

    def test_stage_costs_add_up(self):
        data = json.loads(cost.DATA.read_text())
        for scenario in cost.SCENARIOS.values():
            first, last, full = [cost.estimate(data, scenario, stage=s)
                                 for s in ("main", "ablations", "all")]
            self.assertEqual((first["dataset_evaluations"], last["dataset_evaluations"]), (102, 96))
            for key in ("training_runs", "dataset_evaluations", "total_gpu_hours"):
                self.assertAlmostEqual(first[key] + last[key], full[key])
