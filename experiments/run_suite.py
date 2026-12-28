#!/usr/bin/env python3
"""Sequential two-seed suite. Run train and eval separately to release spare nodes."""
import argparse
import subprocess
import sys
from pathlib import Path

RUN = Path(__file__).with_name("run.py")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    p.add_argument("--sizes", nargs="+", choices=["1.7b", "4b"], default=["1.7b", "4b"])
    p.add_argument("--methods", nargs="+", choices=["eggroll", "es", "es-no-clip", "gradient"],
                   default=["eggroll", "es", "es-no-clip", "gradient"])
    p.add_argument("--phase", choices=["train", "eval", "both"], default="both")
    p.add_argument("--skip-base", action="store_true")
    args, shared = p.parse_known_args()
    if len(set(args.seeds)) != len(args.seeds):
        p.error("training seeds must be distinct")
    if len(set(args.sizes)) > 1 and any(x == "--model" or x.startswith("--model=") for x in shared):
        p.error("Use --model with one --sizes entry so both sizes cannot use the same weights")
    for size in args.sizes:
        if not args.skip_base and args.phase != "train":
            subprocess.run([sys.executable, str(RUN), "--size", size, "--method", "base", "--phase", "eval", *shared], check=True)
        for method in args.methods:
            for seed in args.seeds:
                subprocess.run([sys.executable, str(RUN), "--size", size, "--method", method,
                                "--seed", str(seed), "--phase", args.phase, *shared], check=True)


if __name__ == "__main__":
    main()
