#!/usr/bin/env python3
"""Planning scenarios, NOT an A100 benchmark or a guaranteed cost ceiling."""
import argparse
import json
from pathlib import Path
import statistics

DATA = Path(__file__).with_name("radicho-measurements.json")
# Unmeasured components are explicit assumptions; replace them after an A100 pilot.
SCENARIOS = {
    "optimistic": dict(speedup=1.8, es4_update_seconds=30, egg4_factor=1.0,
                       gradient17_gpu_hours_per_run=5, gradient4_gpu_hours_per_run=12.5),
    "middle": dict(speedup=1.4, es4_update_seconds=120, egg4_factor=1.25,
                   gradient17_gpu_hours_per_run=10, gradient4_gpu_hours_per_run=25),
    "cautious": dict(speedup=1.0, es4_update_seconds=300, egg4_factor=1.5,
                     gradient17_gpu_hours_per_run=20, gradient4_gpu_hours_per_run=50),
}


def estimate(data, scenario, checkpoints=4, seeds=2, training_gpus=8, reserve=.20, stage="all",
             single_node=False):
    """100 updates; N=1024, 32 prompts. GPU-hours count occupied GPUs."""
    s = scenario["speedup"]
    g = training_gpus
    steps = 100
    es17 = data["es_1_7b"]
    egg17 = data["eggroll_1_7b"]
    es4 = data["es_4b"]
    # Rollouts shard over GPUs; teacher caches and updates are replicated.
    es17_seconds = (es17["rollout_seconds"] * 2 / g + es17["teacher_seconds"]
                    + es17["scoring_seconds"] * (1024 / 64) * 2 / g
                    + es17["update_seconds"] * (1024 / 64)) / s
    egg17_seconds = (egg17["rollout_seconds"] * (1024 / 256) * 2 / g
                     + egg17["update_seconds"] * (1024 / 256)) / s
    phases = es4["phases"]
    teacher = statistics.mean(p["teacher_seconds"] for p in phases)
    scoring = statistics.mean(p["scoring_seconds"] for p in phases)
    rollout_other = statistics.mean(t["step_seconds"] - p["teacher_seconds"]
                                   - p["scoring_seconds"] - p["update_seconds"]
                                   for t, p in zip(es4["steps"], phases))
    es4_seconds = (rollout_other * (32 / 4) / g + teacher * (32 / 4)
                   + scoring * (1024 / 8) * (32 / 4) / g) / s
    # CPU copies, pair reconstruction and checksums do NOT get the BF16 speedup.
    es4_seconds += scenario["es4_update_seconds"]
    egg4 = data["eggroll_4b_partial"]
    egg4_seconds = (egg4["seconds_for_completed_rollouts"] * 1024
                    / egg4["completed_rollouts"] / g / s * scenario["egg4_factor"])
    to_hours = steps * g / 3600
    training = {
        "1.7b/eggroll": egg17_seconds * to_hours * seeds,
        "1.7b/es": es17_seconds * to_hours * seeds,
        "1.7b/es-no-clip": es17_seconds * to_hours * seeds,
        "1.7b/gradient": scenario["gradient17_gpu_hours_per_run"] * seeds,
        "4b/eggroll": egg4_seconds * to_hours * seeds,
        "4b/es": es4_seconds * to_hours * seeds,
        "4b/es-no-clip": es4_seconds * to_hours * seeds,
        "4b/gradient": scenario["gradient4_gpu_hours_per_run"] * seeds,
    }
    if stage != "all":
        methods = {"main": {"eggroll", "es"}, "ablations": {"gradient", "es-no-clip"},
                   "gradient": {"gradient"}, "clipping": {"es-no-clip"}}[stage]
        training = {key: v for key, v in training.items() if key.split("/")[1] in methods}
    # Both base evaluations belong to the main stage and are reused later.
    includes_main = stage in ("all", "main")
    models_evaluated_per_size = len(training) // 2 * seeds * checkpoints + int(includes_main)
    eval_4090 = sum(v["wall_seconds"] * v["gpus"] / 3600
                    for v in data["historical_evaluation"].values())
    evaluation = eval_4090 * models_evaluated_per_size / s
    probes = 0.0
    if single_node:
        if training_gpus != 8 or checkpoints != 4 or seeds != 2:
            raise ValueError("run_all.sh uses eight GPUs, four checkpoints and two seeds")
        # 12 jobs per run split evenly among four pairs. Each pair gets all three
        # datasets. Base has only three jobs, so charge through the slowest one.
        if includes_main:
            probes = (es4_seconds + egg4_seconds) * g / 3600
            longest = sum(v["longest_dataset_seconds"] for v in data["historical_evaluation"].values())
            evaluation += (g * longest / 3600 - eval_4090) / s
    subtotal = sum(training.values()) + evaluation + probes
    return {"training_gpu_hours": training, "evaluation_gpu_hours": evaluation,
            "probe_gpu_hours": probes,
            "reserve_gpu_hours": subtotal * reserve, "total_gpu_hours": subtotal * (1 + reserve),
            "training_runs": len(training) * seeds,
            "dataset_evaluations": 2 * 3 * models_evaluated_per_size}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["main", "gradient", "clipping", "ablations", "all"], default="all")
    p.add_argument("--single-node", action="store_true", help="Model run_all.sh with four simultaneous TP=2 jobs")
    p.add_argument("--checkpoints", type=int, choices=[1, 4], default=4)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--training-gpus", type=int, choices=[1, 2, 4, 8, 16, 32], default=8)
    p.add_argument("--reserve", type=float, default=.20)
    p.add_argument("--price", type=float, default=1.10)
    p.add_argument("--price-high", type=float, default=2.20)
    p.add_argument("--speedup", type=float, help="Override assumed A100/4090 GPU phase speedup")
    p.add_argument("--es4-update-seconds", type=float, help="Override replicated update time per A100 step")
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    if a.single_node and (a.training_gpus, a.checkpoints, a.seeds) != (8, 4, 2):
        p.error("--single-node requires eight GPUs, four checkpoints and two seeds")
    if a.seeds < 1 or a.reserve < 0 or min(a.price, a.price_high) <= 0:
        p.error("seeds/prices must be positive and reserve nonnegative")
    if a.speedup is not None and a.speedup <= 0:
        p.error("speedup must be positive")
    if a.es4_update_seconds is not None and a.es4_update_seconds < 0:
        p.error("update seconds must be nonnegative")
    data = json.loads(DATA.read_text())
    rows = {}
    for name, defaults in SCENARIOS.items():
        assumptions = dict(defaults)
        if a.speedup is not None:
            assumptions["speedup"] = a.speedup
        if a.es4_update_seconds is not None:
            assumptions["es4_update_seconds"] = a.es4_update_seconds
        result = estimate(data, assumptions, a.checkpoints, a.seeds, a.training_gpus, a.reserve, a.stage,
                          single_node=a.single_node)
        result["assumptions"] = assumptions
        result["cost_low"] = result["total_gpu_hours"] * a.price
        result["cost_high"] = result["total_gpu_hours"] * a.price_high
        rows[name] = result
    if a.json:
        print(json.dumps(rows, indent=2))
        return
    print("Unvalidated planning scenarios; the cautious scenario is NOT an upper bound.")
    if a.single_node:
        print("Single node, four GPU pairs. Training includes applicable probes. Assumes balanced checkpoint jobs.")
    print(f"{a.stage} stage, {a.seeds} seeds, {a.checkpoints} checkpoint(s), 100 training steps, {a.reserve:.0%} reserve")
    print(f"\n| Scenario | Training GPU-h | Evaluation GPU-h | With reserve | ${a.price:.2f}/h | ${a.price_high:.2f}/h |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, r in rows.items():
        print(f"| {name} | {sum(r['training_gpu_hours'].values()) + r['probe_gpu_hours']:.0f} | {r['evaluation_gpu_hours']:.0f} | "
              f"{r['total_gpu_hours']:.0f} | ${r['cost_low']:.0f} | ${r['cost_high']:.0f} |")


if __name__ == "__main__":
    main()
