#!/usr/bin/env python3
"""Report each seed, sample SD across seeds, and paired clipping differences."""
import argparse
import json
import math
from pathlib import Path
import statistics

DATASETS = ("aime24", "aime25", "hmmt25")
METHODS = ("eggroll", "es", "es-no-clip", "gradient")


def verify_record(path, data):
    """Verify saved outputs against the evaluator invocation even on a separate stage."""
    stem = path.name.removesuffix("-summary.json")
    command = json.loads(path.with_name(stem + "-command.json").read_text())
    detail = path.with_name(stem + ".json")
    if not detail.is_file() or detail.stat().st_size != data.get("record_bytes") or not detail.stat().st_size:
        raise ValueError(f"Missing or truncated generation record: {detail}")
    def option(flag):
        if flag not in command or command.index(flag) + 1 >= len(command):
            raise ValueError(f"Missing {flag} in command for {path}")
        return command[command.index(flag) + 1]

    # Allow moving the whole archive, retaining size/method/seed/file.
    if Path(option("--output_file")).parts[-4:] != detail.parts[-4:]:
        raise ValueError(f"Evaluation output belongs to a different run: {path}")
    adapter = option("--checkpoint_dir") if "--checkpoint_dir" in command else None
    if (data.get("base_model") != option("--base_model") or data.get("adapter_path") != adapter
            or bool(adapter) != (path.parent.parent.name == "gradient")
            or data["dataset"] != option("--dataset") or str(data["seed"]) != option("--seed")
            or "--num_samples" in command):
        raise ValueError(f"Wrong model, adapter or evaluation command for {path}")
    folder = path.parent
    method = folder.parent.name
    if method in METHODS:
        weights = Path(adapter or data["base_model"])
        if weights.parent.parts[-3:] != folder.parts[-3:]:
            raise ValueError(f"Checkpoint belongs to another run: {path}")
        step = int(stem.rsplit("-checkpoint-", 1)[1])
        expected = f"checkpoint-{step:04d}" if method == "eggroll" else f"checkpoint-{step}"
        if weights.name == "final-model" and (method == "eggroll" or
                (folder.parents[1].name == "1.7b" and method.startswith("es"))):
            manifest = folder / "experiment.json"
            if manifest.exists():
                training = json.loads(manifest.read_text())["command"]
                if int(training[training.index("--steps") + 1]) != step:
                    raise ValueError(f"Final model labeled with an earlier step: {path}")
        elif weights.name != expected and not (
                method.startswith("es") and folder.parents[1].name == "4b"
                and weights.name == expected + "_vllm"):
            raise ValueError(f"Wrong checkpoint step: {path}")


def validated_score(path, dataset, eval_seed):
    d = json.loads(path.read_text())
    expected = {"dataset": dataset, "seed": eval_seed, "num_problems": 30,
                "total_solutions": 360, "val_n": 12, "enable_thinking": True,
                "temperature": 1.0, "top_p": 0.95, "top_k": -1, "min_p": 0,
                "presence_penalty": 0, "max_new_tokens": 38912}
    for key, value in expected.items():
        if d.get(key) != value:
            raise ValueError(f"{path}: expected {key}={value}, got {d.get(key)}")
    correct = d.get("average_at_n")
    if type(correct) is not int or not 0 <= correct <= 360:
        raise ValueError(f"Invalid correct answer count: {path}")
    pct = correct / 360 * 100
    if not math.isclose(pct, float(d["average_at_n_pct"]), abs_tol=1e-6):
        raise ValueError(f"Avg@12 disagrees with the number correct: {path}")
    if path.parent.name == "base" or path.parent.name.startswith("seed-"):
        verify_record(path, d)
    return pct


def score(run, dataset, steps, best, eval_seed=1234):
    rows = []
    for step in steps:
        p = run / f"{dataset}-avg12-checkpoint-{step}-summary.json"
        rows.append((validated_score(p, dataset, eval_seed), step))
    return max(rows)[0] if best else rows[-1][0]


def base_score(run, dataset, eval_seed=1234):
    p = run / f"{dataset}-avg12-base-summary.json"
    return validated_score(p, dataset, eval_seed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_root", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    p.add_argument("--eval-seed", type=int, default=1234)
    p.add_argument("--sizes", nargs="+", default=["1.7b", "4b"])
    p.add_argument("--steps", type=int, nargs="+", default=[25, 50, 75, 100])
    p.add_argument("--best", action="store_true", help="Exploratory: select best checkpoint separately on each test dataset")
    a = p.parse_args()
    if len(set(a.seeds)) != len(a.seeds):
        p.error("training seeds must be distinct")
    steps = a.steps if a.best else [a.steps[-1]]
    print("Best checkpoint per test dataset (exploratory)" if a.best else f"Fixed checkpoint {steps[-1]}")
    print("\n| Model | Method | Seed | AIME24 | AIME25 | HMMT25 | Avg |\n|---|---|---|---:|---:|---:|---:|")
    values = {}
    missing = []
    for size in a.sizes:
        try:
            base = [base_score(a.run_root / size / "base" / "base", d, a.eval_seed) for d in DATASETS]
            base.append(statistics.mean(base))
            print(f"| {size} | base | evaluated once | " + " | ".join(f"{v:.2f}" for v in base) + " |")
        except FileNotFoundError as e:
            missing.append(str(e.filename))
        for method in METHODS:
            rows = []
            for seed in a.seeds:
                try:
                    cells = [score(a.run_root / size / method / f"seed-{seed}", d, steps, a.best, a.eval_seed) for d in DATASETS]
                except FileNotFoundError as e:
                    missing.append(str(e.filename))
                    continue
                cells.append(statistics.mean(cells))
                rows.append(cells)
                values[size, method, seed] = cells
                print(f"| {size} | {method} | {seed} | " + " | ".join(f"{v:.2f}" for v in cells) + " |")
            if len(rows) == len(a.seeds):
                summary = [f"{statistics.mean(v):.2f} ± {statistics.stdev(v):.2f}" if len(v) > 1 else f"{v[0]:.2f}"
                           for v in zip(*rows)]
                print(f"| {size} | {method} | mean ± sample SD | " + " | ".join(summary) + " |")
    print("\nPaired clipping differences (clip minus no-clip; percentage points):")
    for size in a.sizes:
        for seed in a.seeds:
            clip = values.get((size, "es", seed))
            no = values.get((size, "es-no-clip", seed))
            if clip and no:
                print(f"- {size}, seed {seed}: " + ", ".join(f"{d}: {x-y:+.2f}" for d, x, y in zip((*DATASETS, "Avg"), clip, no)))
    if missing:
        print("\nINCOMPLETE: " + "\n".join(missing))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
