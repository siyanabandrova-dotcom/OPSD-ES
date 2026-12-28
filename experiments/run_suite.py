#!/usr/bin/env python3
"""Run the main comparison first, then Gradient OPSD and the clipping ablation."""
import argparse

import run
import table1

FOLLOW_UP = ("gradient", "es-no-clip")
STAGES = {"main": table1.MAIN, "gradient": ("gradient",), "clipping": ("es-no-clip",),
          "ablations": FOLLOW_UP, "all": table1.MAIN + FOLLOW_UP}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--stage", choices=STAGES,
                   help="Default: all for combined runs, main for separate train/eval phases")
    p.add_argument("--seeds", type=int, nargs="+", default=table1.SEEDS)
    p.add_argument("--sizes", nargs="+", choices=table1.SIZES, default=table1.SIZES)
    p.add_argument("--methods", nargs="+", choices=table1.MAIN + FOLLOW_UP)
    p.add_argument("--phase", choices=["train", "eval", "both"], default="both")
    p.add_argument("--skip-base", action="store_true")
    args, shared = p.parse_known_args(argv)
    if any(x.split("=")[0] in ("--size", "--method", "--seed") for x in shared):
        p.error("Use --sizes, --methods and --seeds with the suite")
    if len(set(args.seeds)) != len(args.seeds):
        p.error("training seeds must be distinct")
    if len(set(args.sizes)) != len(args.sizes):
        p.error("model sizes must be distinct")
    if len(set(args.sizes)) > 1 and any(x == "--model" or x.startswith("--model=") for x in shared):
        p.error("Use --model with one --sizes entry so both sizes cannot use the same weights")
    stage = args.stage or ("all" if args.phase == "both" or args.methods else "main")
    methods = STAGES[stage]
    if args.methods:
        if not set(args.methods).issubset(methods):
            p.error("--methods includes a method outside the requested stage")
        methods = tuple(m for m in methods if m in args.methods)

    # Read the same defaults and forwarded options as the single-run driver.
    single = run.parser()
    single.allow_abbrev = False
    opts = single.parse_args(["--size", args.sizes[0], "--method", methods[0], *shared])
    primary = [m for m in methods if m in table1.MAIN]
    follow_up = [m for m in methods if m in FOLLOW_UP]
    full_eval = (set(args.sizes) == set(table1.SIZES) and set(args.seeds) == set(table1.SEEDS)
                 and args.phase != "train"
                 and opts.steps == 100 and set(opts.eval_steps) == set(table1.STEPS)
                 and set(opts.eval_datasets) == set(table1.DATASETS) and opts.eval_num_samples is None)
    full_main = full_eval and tuple(primary) == table1.MAIN
    if primary and follow_up and not full_main:
        p.error("Use --stage main for separate training or a partial main run. "
                "The full suite needs both sizes, seeds 42/43 and all four checkpoints.")
    if len(follow_up) == 2 and not full_eval:
        p.error("Use --stage gradient for separate training or partial runs. "
                "Complete gradient evaluation before --stage clipping.")
    if opts.nodes > 1 and args.phase != "train":
        p.error("Use --phase train on each node, then --phase eval on one node")

    def launch(size, method, seed):
        run.main(["--size", size, "--method", method, "--seed", str(seed),
                  "--phase", "eval" if method == "base" else args.phase, *shared])

    for size in args.sizes:
        if primary and not args.skip_base and args.phase != "train":
            launch(size, "base", args.seeds[0])
        for method in primary:
            for seed in args.seeds:
                launch(size, method, seed)

    def publish(number):
        if opts.dry_run:
            check = {1: "102 main", 2: "48 gradient and 48 clipped", 3: "48 no-clip and 48 clipped"}[number]
            print(f"[dry-run] Check {check} evaluations and write {opts.run_root / f'table{number}.md'}", flush=True)
        else:
            try:
                table1.write_table(opts.run_root, opts.eval_seed, number)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                raise SystemExit(f"Table {number} is incomplete or invalid. Follow-up runs blocked. {exc}") from exc

    if full_main or follow_up:
        publish(1)
    if "gradient" in follow_up:
        for size in args.sizes:
            for seed in args.seeds:
                launch(size, "gradient", seed)
    if "es-no-clip" in follow_up or ("gradient" in follow_up and full_eval):
        publish(2)
    if "es-no-clip" in follow_up:
        for size in args.sizes:
            for seed in args.seeds:
                launch(size, "es-no-clip", seed)
        if full_eval:
            publish(3)


if __name__ == "__main__":
    main()
