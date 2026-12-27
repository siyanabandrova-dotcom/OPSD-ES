#!/usr/bin/env python3
"""Report each seed, sample SD across seeds, and paired clipping differences."""
import argparse
import json
from pathlib import Path
import statistics

DATASETS = ("aime24", "aime25", "hmmt25")
METHODS = ("eggroll", "es", "es-no-clip", "gradient")


def score(run, dataset, steps, best):
    rows = []
    for step in steps:
        p = run / f"{dataset}-avg12-checkpoint-{step}-summary.json"
        d = json.loads(p.read_text())
        if d["num_problems"] != 30 or d["total_solutions"] != 360 or d["val_n"] != 12:
            raise ValueError(f"Not a complete Avg@12 evaluation: {p}")
        rows.append((float(d["average_at_n_pct"]), step))
    return max(rows)[0] if best else rows[-1][0]


def base_score(run, dataset):
    p = run / f"{dataset}-avg12-base-summary.json"
    d = json.loads(p.read_text())
    if d["num_problems"] != 30 or d["total_solutions"] != 360 or d["val_n"] != 12:
        raise ValueError(f"Not a complete Avg@12 evaluation: {p}")
    return float(d["average_at_n_pct"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_root", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    p.add_argument("--sizes", nargs="+", default=["1.7b", "4b"])
    p.add_argument("--steps", type=int, nargs="+", default=[25, 50, 75, 100])
    p.add_argument("--best", action="store_true", help="Exploratory: select best checkpoint separately on each test dataset")
    a = p.parse_args()
    steps = a.steps if a.best else [a.steps[-1]]
    print("Best checkpoint per test dataset (exploratory)" if a.best else f"Fixed checkpoint {steps[-1]}")
    print("\n| Model | Method | Seed | AIME24 | AIME25 | HMMT25 | Avg |\n|---|---|---|---:|---:|---:|---:|")
    values = {}
    missing = []
    for size in a.sizes:
        try:
            base = [base_score(a.run_root / size / "base" / "base", d) for d in DATASETS]
            base.append(statistics.mean(base))
            print(f"| {size} | base | evaluated once | " + " | ".join(f"{v:.2f}" for v in base) + " |")
        except FileNotFoundError as e:
            missing.append(str(e.filename))
        for method in METHODS:
            rows = []
            for seed in a.seeds:
                try:
                    cells = [score(a.run_root / size / method / f"seed-{seed}", d, steps, a.best) for d in DATASETS]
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
