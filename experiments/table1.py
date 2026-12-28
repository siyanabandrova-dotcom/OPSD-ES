#!/usr/bin/env python3
"""Validate the evaluations for a comparison and atomically publish its table."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile

from report import DATASETS, base_score, validated_score
from run import check_clip_pair

SIZES = ("1.7b", "4b")
SEEDS = (42, 43)
STEPS = (25, 50, 75, 100)
MAIN = ("eggroll", "es")
TABLES = {
    1: ("Main comparison", MAIN),
    2: ("OPSD-ES vs. Gradient OPSD", ("es", "gradient")),
    3: ("OPSD-ES with and without clipping", ("es", "es-no-clip")),
}
LABELS = {"eggroll": "EGGROLL", "es": "OPSD-ES", "gradient": "Gradient OPSD",
          "es-no-clip": "OPSD-ES no clip"}


def verify_ablation(root, size, seed):
    folders = [root / size / method / f"seed-{seed}" for method in ("es", "es-no-clip")]
    check_clip_pair(*(json.loads((f / "experiment.json").read_text()) for f in folders))
    def dataset(folder):
        if size == "1.7b":
            return json.loads((folder / "dataset.json").read_text())
        return json.loads((folder / "resolved-arguments.json").read_text())["dataset"]
    clipped, unclipped = map(dataset, folders)
    if not clipped.get("fingerprint") or clipped != unclipped:
        raise ValueError(f"Different or unverified training datasets for {size}, seed {seed}")


def write_table(root, eval_seed=1234, number=1):
    """Recheck all inputs, including the clipped results shared across tables."""
    title, methods = TABLES[number]
    fixed, best, details = [], [], []
    for size in SIZES:
        model = f"Qwen3-{size.upper()} Instruct"
        if number == 1:
            base = [base_score(root / size / "base" / "base", d, eval_seed) for d in DATASETS]
            base_row = [model, "Base", *(f"{v:.2f}" for v in [*base, mean(base)])]
            fixed.append(base_row)
            best.append(base_row)
        for method in methods:
            label = "OPSD-ES clip" if number == 3 and method == "es" else LABELS[method]
            paired = []
            for seed in SEEDS:
                folder = root / size / method / f"seed-{seed}"
                if number == 3 and method == "es-no-clip":
                    verify_ablation(root, size, seed)
                rows = []
                for step in STEPS:
                    cells = [validated_score(folder / f"{d}-avg12-checkpoint-{step}-summary.json",
                                             d, eval_seed) for d in DATASETS]
                    rows.append(cells)
                    details.append([model, label, str(seed), str(step),
                                    *(f"{v:.2f}" for v in [*cells, mean(cells)])])
                paired.append(rows)
            # Original per-dataset selection is applied independently within
            # each seed. Always average both seeds, never select the better seed.
            for table, select in ((fixed, lambda scores: scores[-1]), (best, max)):
                per_seed = [[select(column) for column in zip(*rows)] for rows in paired]
                stats = [f"{mean(col):.2f} ± {stdev(col):.2f}"
                         for col in zip(*([*row, mean(row)] for row in per_seed))]
                table.append([model, label, *stats])

    def markdown(rows, extra=()):
        headers = ["Model", "Method", *extra, "AIME24", "AIME25", "HMMT25", "Avg"]
        data = [headers, ["---", "---"] + ["---:"] * (len(headers) - 2), *rows]
        return "\n".join("| " + " | ".join(row) + " |" for row in data)

    note = ("Each base model was evaluated once." if number == 1 else
            "Clipped OPSD-ES results are reused from Table 1.")
    text = f"""# Table {number}. {title} — Avg@12 (%)

Training seeds 42 and 43, mean ± sample SD. {note}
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
    output = root / f"table{number}.md"
    with NamedTemporaryFile(mode="w", dir=root, encoding="utf-8", delete=False) as pending:
        pending.write(text)
    Path(pending.name).replace(output)
    print(f"Table {number} complete — {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--eval-seed", type=int, default=1234)
    parser.add_argument("--table", type=int, choices=TABLES, default=1)
    args = parser.parse_args()
    write_table(args.run_root, args.eval_seed, args.table)
