#!/usr/bin/env python3
"""Check all 102 main evaluations and write Table 1 before follow-up runs."""
import argparse
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile

from report import DATASETS, base_score, validated_score

SIZES = ("1.7b", "4b")
SEEDS = (42, 43)
STEPS = (25, 50, 75, 100)
MAIN = ("eggroll", "es")
LABELS = {"eggroll": "EGGROLL", "es": "OPSD-ES"}


def write_table(root, eval_seed=1234):
    """Read every main result on each invocation, even if an old table exists."""
    fixed, best, details = [], [], []
    for size in SIZES:
        model = f"Qwen3-{size.upper()} Instruct"
        base = [base_score(root / size / "base" / "base", d, eval_seed) for d in DATASETS]
        base_row = [model, "Base", *(f"{v:.2f}" for v in [*base, mean(base)])]
        fixed.append(base_row)
        best.append(base_row)
        for method in MAIN:
            paired = []
            for seed in SEEDS:
                folder = root / size / method / f"seed-{seed}"
                rows = []
                for step in STEPS:
                    cells = [validated_score(folder / f"{d}-avg12-checkpoint-{step}-summary.json",
                                             d, eval_seed) for d in DATASETS]
                    rows.append(cells)
                    details.append([model, LABELS[method], str(seed), str(step),
                                    *(f"{v:.2f}" for v in [*cells, mean(cells)])])
                paired.append(rows)
            # Original per-dataset selection is applied independently within
            # each seed. Always average both seeds, never select the better seed.
            for table, select in ((fixed, lambda scores: scores[-1]), (best, max)):
                per_seed = [[select(column) for column in zip(*rows)] for rows in paired]
                stats = [f"{mean(col):.2f} ± {stdev(col):.2f}"
                         for col in zip(*([*row, mean(row)] for row in per_seed))]
                table.append([model, LABELS[method], *stats])

    def markdown(rows, extra=()):
        headers = ["Model", "Method", *extra, "AIME24", "AIME25", "HMMT25", "Avg"]
        data = [headers, ["---", "---"] + ["---:"] * (len(headers) - 2), *rows]
        return "\n".join("| " + " | ".join(row) + " |" for row in data)

    text = f"""# Table 1. Avg@12 (%) on competition mathematics benchmarks

Training seeds 42 and 43, mean ± sample SD. Each base model was evaluated once.
Evaluation seed {eval_seed}. Avg is the mean across the three benchmarks.

## Fixed checkpoint at step 100

{markdown(fixed)}

## Best checkpoint per test dataset (exploratory)

For each seed and each dataset, select the highest score among steps 25, 50,
75 and 100. Then average the two seeds. Selection on test scores can be optimistic.

{markdown(best)}

## All checkpoints by training seed

{markdown(details, ("Seed", "Step"))}
"""
    output = root / "table1.md"
    with NamedTemporaryFile(mode="w", dir=root, encoding="utf-8", delete=False) as pending:
        pending.write(text)
    Path(pending.name).replace(output)
    print(f"Table 1 complete (102 evaluations) — {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--eval-seed", type=int, default=1234)
    args = parser.parse_args()
    write_table(args.run_root, args.eval_seed)
