#!/usr/bin/env python3
"""Run one matched experiment; --dry-run prints commands without loading a model."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("eggroll", "es", "es-no-clip", "gradient", "base")
DATASETS = ("aime24", "aime25", "hmmt25")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", choices=("1.7b", "4b"), required=True)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", help="Override the starting checkpoint (also recorded in config.json)")
    p.add_argument("--run-root", type=Path, default=ROOT / "runs" / "matched")
    p.add_argument("--phase", choices=("train", "eval", "both"), default="both")
    p.add_argument("--gpus", type=int, default=8, help="Training processes per node")
    p.add_argument("--nodes", type=int, default=1)
    p.add_argument("--node-rank", type=int, default=0)
    p.add_argument("--master-addr", default=os.environ.get("MASTER_ADDR"))
    p.add_argument("--master-port", type=int, default=29511)
    p.add_argument("--eval-gpus", type=int, default=2, help="vLLM tensor parallel size on one node")
    p.add_argument("--eval-workers", type=int, default=1, help="Concurrent evaluations on disjoint GPU groups")
    p.add_argument("--eval-seed", type=int, default=1234, help="Fixed across methods and training seeds")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--eval-steps", type=int, nargs="+", default=[25, 50, 75, 100])
    p.add_argument("--population", type=int, default=1024)
    p.add_argument("--prompts", type=int, default=32)
    p.add_argument("--completion-length", type=int, default=1024)
    p.add_argument("--prompt-microbatch", type=int, help="Memory knob; does not change prompts per update")
    p.add_argument("--generate-microbatch", type=int, help="Shared rollout batch for direct 1.7B OPSD-ES")
    p.add_argument("--teacher-microbatch", type=int, default=1)
    p.add_argument("--wave-members", type=int, default=8)
    p.add_argument("--per-device-batch", type=int, default=1)
    p.add_argument("--attn", choices=("flash_attention_2", "sdpa"), default="flash_attention_2")
    p.add_argument("--eval-memory", type=float, default=0.75)
    p.add_argument("--eval-num-samples", type=int, help="Benchmark only: limit problems per dataset")
    p.add_argument("--eval-datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--skip-save", action="store_true", help="Benchmark only; requires --phase train")
    p.add_argument("--dry-run", action="store_true")
    return p


def validate(a):
    if min(a.gpus, a.nodes, a.steps, a.prompts, a.per_device_batch, a.teacher_microbatch, a.completion_length) < 1:
        raise ValueError("GPU counts, steps, lengths and batches must be positive")
    if a.population < 2 or a.population % 2:
        raise ValueError("population must be even and >= 2")
    if a.save_every < 1 or a.eval_gpus < 1 or not 0 < a.eval_memory < 1:
        raise ValueError("save-every/eval-gpus must be positive; eval-memory must be in (0, 1)")
    if a.eval_workers < 1 or (a.eval_workers > 1 and a.eval_workers * a.eval_gpus > a.gpus):
        raise ValueError("Parallel evaluation needs eval-workers × eval-gpus devices on one node")
    if len(set(a.eval_steps)) != len(a.eval_steps) or len(set(a.eval_datasets)) != len(a.eval_datasets):
        raise ValueError("Duplicate evaluation steps or datasets would overwrite the same output")
    if a.eval_num_samples is not None and a.eval_num_samples < 1:
        raise ValueError("eval-num-samples must be positive")
    if a.prompt_microbatch is not None and a.prompt_microbatch < 1:
        raise ValueError("prompt-microbatch must be positive")
    if a.generate_microbatch is not None and a.generate_microbatch < 1:
        raise ValueError("generate-microbatch must be positive")
    world = a.gpus * a.nodes
    if a.method in ("eggroll", "es", "es-no-clip") and (a.population // 2) % world:
        raise ValueError("antithetic pairs must divide over training GPUs")
    if a.method in ("eggroll", "es", "es-no-clip") and (a.wave_members < 2 or a.wave_members % 2):
        raise ValueError("wave-members must be even and >= 2")
    if a.prompts % world or a.prompts % (world * a.per_device_batch):
        raise ValueError("prompts must divide by world size x per-device batch")
    if not 0 <= a.node_rank < a.nodes:
        raise ValueError("node-rank must be in [0, nodes)")
    if a.nodes > 1 and not a.master_addr:
        raise ValueError("multi-node training requires --master-addr and shared run-root")
    if a.skip_save and a.phase != "train":
        raise ValueError("--skip-save requires --phase train")
    if a.method == "base" and a.phase == "train":
        raise ValueError("base has no training; use --phase eval")
    direct = a.method == "eggroll" or (a.size == "1.7b" and a.method.startswith("es"))
    if direct:
        micro = a.prompt_microbatch or (1 if a.size == "4b" else (4 if a.method == "eggroll" else 2))
        if a.prompts % micro:
            raise ValueError("prompt-microbatch must divide prompt count")
        if a.method == "eggroll":
            if a.population % a.prompts or (a.population // a.prompts) % a.wave_members:
                raise ValueError("EggRoll members per prompt must divide into complete waves")
            if (a.prompts // world) % micro:
                raise ValueError("EggRoll prompt-microbatch must divide local prompt count")
        elif (a.population // world) % a.wave_members:
            raise ValueError("local ES population must divide into complete waves")
    if a.phase != "train" and not a.skip_save and a.method != "base":
        for step in a.eval_steps:
            if step > a.steps or step < 1 or (step % a.save_every and step != a.steps):
                raise ValueError("eval steps must correspond to saved checkpoints")


def paths(a):
    model = a.model or f"Qwen/Qwen3-{a.size.upper()}"
    run = a.run_root.resolve() / a.size / a.method / ("base" if a.method == "base" else f"seed-{a.seed}")
    return model, run


def evaluation_checkpoint(a, run, step):
    """Resolve the trainer's on-disk name. Never relabel a different final model."""
    direct = a.method == "eggroll" or (a.size == "1.7b" and a.method.startswith("es"))
    if direct and step == a.steps:
        return run / "final-model"
    if a.method == "eggroll":
        return run / f"checkpoint-{step:04d}"
    return run / f"checkpoint-{step}"


def verify_checkpoint(checkpoint, *, adapter=False):
    """Check all expected weight files before starting the evaluation workers."""
    def present(path):
        return path.is_file() and path.stat().st_size > 0

    if adapter:
        if not present(checkpoint / "adapter_config.json") or not any(
                present(checkpoint / name) for name in ("adapter_model.safetensors", "adapter_model.bin")):
            raise FileNotFoundError(f"Missing LoRA checkpoint: {checkpoint}")
        return
    index = checkpoint / "model.safetensors.index.json"
    shards = (set(json.loads(index.read_text())["weight_map"].values()) if index.exists()
              else {"model.safetensors"})
    if not present(checkpoint / "config.json") or not shards or not all(
            present(checkpoint / name) for name in shards):
        raise FileNotFoundError(f"Missing or incomplete checkpoint: {checkpoint}")


def source_hash():
    digest = hashlib.sha256()
    for folder in ("experiments", "opsd_es", "eggroll_baseline"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            digest.update(str(path.relative_to(ROOT)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def verify_training(a, folder):
    """A zero exit code alone is insufficient to mark an entire run complete."""
    direct = a.method == "eggroll" or (a.size == "1.7b" and a.method.startswith("es"))
    log = folder / ("train-metrics.jsonl" if direct else "step-timings.jsonl")
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    if [row["step"] for row in rows] != list(range(1, a.steps + 1)):
        raise ValueError(f"Expected exactly {a.steps} consecutive training steps in {log}")
    if direct:
        summary = json.loads((folder / "train-summary.json").read_text())
        if summary["status"] != "complete" or summary["last_metrics"]["step"] != a.steps:
            raise ValueError(f"Invalid training summary at {folder}")
        if any(row["population_members"] != a.population for row in rows):
            raise ValueError(f"Unexpected population in {log}")
        if a.method == "eggroll":
            valid = all(row["members_per_prompt"] * a.prompts == a.population
                        and row["member_rollouts"] == row["step"] * a.population for row in rows)
        else:
            valid = all(row["center_rollouts"] == row["step"] * a.prompts for row in rows)
        if not valid:
            raise ValueError(f"Unexpected rollout count in {log}")
    elif a.method.startswith("es"):
        phases = folder / "es-phase-timings.jsonl"
        updates = [json.loads(line) for line in phases.read_text().splitlines() if line.strip()]
        if [(r["step"], r["population"], r["prompts"]) for r in updates] != [
                (step, a.population, a.prompts) for step in range(1, a.steps + 1)]:
            raise ValueError(f"Missing or mismatched ES update in {phases}")


def check_clip_pair(clipped, unclipped):
    """Compare actual launch manifests, ignoring only output location and clipping."""
    def normalized(manifest, expected):
        cmd = list(manifest["command"])
        direct = "--pairs" in cmd
        flag = "--token-clip" if direct else "--jsd_token_clip"
        out = "--output-dir" if direct else "--output_dir"
        pos = cmd.index(flag) + 1
        if float(cmd[pos]) != expected:
            raise ValueError(f"Unexpected clipping threshold for {flag}, expected {expected}")
        cmd[pos] = "<clip>"
        cmd[cmd.index(out) + 1] = "<output>"
        return {**manifest, "command": cmd}

    if normalized(clipped, .05) != normalized(unclipped, 0):
        raise ValueError("Clipping pair differs beyond output directory and clipping threshold")


def train_command(a, model, run):
    world = a.gpus * a.nodes
    launch = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={a.gpus}"]
    if a.nodes == 1:
        launch += ["--standalone"]
    else:
        launch += [f"--nnodes={a.nodes}", f"--node_rank={a.node_rank}",
                   f"--master_addr={a.master_addr}", f"--master_port={a.master_port}"]
    direct = a.method == "eggroll" or (a.size == "1.7b" and a.method in ("es", "es-no-clip"))
    clip = 0 if a.method == "es-no-clip" else 0.05
    if direct:
        folder = "eggroll_baseline" if a.method == "eggroll" else "opsd_es"
        micro = a.prompt_microbatch or (1 if a.size == "4b" else (4 if a.method == "eggroll" else 2))
        cmd = launch + [str(ROOT / folder / "eggroll_opsd_shared_rollout_population_scaled_train.py"),
            "--model", model, "--output-dir", str(run), "--steps", str(a.steps),
            "--prompt-groups", str(a.prompts), "--pairs", str(a.population // 2),
            "--score-microbatch-size", str(a.teacher_microbatch),
            "--tensorized-prompt-microbatch-size", str(micro),
            "--tensorized-members-per-wave-per-gpu", str(a.wave_members),
            "--sigma", "0.001", "--learning-rate", "0.2", "--noise-rank", "1",
            "--seed", str(a.seed), "--max-completion-length", str(a.completion_length),
            "--max-prompt-length", "18976", "--temperature", "1.1", "--top-p", "0.95", "--top-k", "20",
            "--kl-temperature", "1.1", "--token-clip", str(clip),
            "--checkpoint-every", str(a.save_every), "--attn-implementation", a.attn]
        if a.method != "eggroll" and a.generate_microbatch is not None:
            cmd += ["--generate-microbatch-size", str(a.generate_microbatch)]
        if a.skip_save:
            cmd += ["--skip-save"]
        return cmd
    cmd = launch + [str(ROOT / "opsd_es" / "opsd_train.py"),
        "--model_name_or_path", model, "--output_dir", str(run), "--run_config", run.name,
        "--max_steps", str(a.steps), "--save_steps", str(a.save_every), "--logging_steps", "1",
        "--per_device_train_batch_size", str(a.per_device_batch),
        "--gradient_accumulation_steps", str(a.prompts // (world * a.per_device_batch)),
        "--seed", str(a.seed), "--data_seed", str(a.seed),
        "--max_completion_length", str(a.completion_length), "--max_length", "18976",
        "--torch_dtype", "bfloat16", "--bf16", "True", "--attn_implementation", a.attn,
        "--temperature", "1.1", "--top_p", "0.95", "--top_k", "20", "--beta", "0", "--lmbda", "1",
        "--jsd_token_clip", str(clip), "--student_thinking", "False", "--teacher_thinking", "True",
        "--use_vllm", "False", "--report_to", "none", "--wandb_project", "OPSD",
        "--dataloader_num_workers", "0", "--ddp_find_unused_parameters", "False"]
    if a.method == "gradient":
        cmd += ["--learning_rate", "5e-6", "--max_grad_norm", "0.1", "--optim", "adamw_torch",
                "--gradient_checkpointing", "True", "--use_peft", "--lora_r", "64", "--lora_alpha", "128",
                "--lora_target_modules", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                "--fixed_teacher"]
    else:
        cmd += ["--use_es", "--learning_rate", "0.2", "--es_lr_scale", "0.2", "--es_sigma", "0.001",
                "--es_rank", "1", "--es_population", str(a.population), "--es_prompts_per_step", str(a.prompts),
                "--es_wave_size", str(a.wave_members), "--es_seed", str(a.seed)]
    if a.skip_save:
        cmd += ["--save_strategy", "no", "--skip_final_save"]
    return cmd


def execute(cmd, run, name, gpus, dry=False, env=None):
    print(shlex.join(cmd), flush=True)
    if dry:
        return
    start = time.time()
    with (run / f"{name}.log").open("w") as log:
        result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    record = {"command": cmd, "seconds": time.time() - start, "gpus": gpus,
              "returncode": result.returncode}
    record["gpu_hours"] = record["seconds"] * gpus / 3600
    (run / f"{name}-timing.json").write_text(json.dumps(record, indent=2) + "\n")
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}); see {run / (name + '.log')}")
    if name.startswith("eval-") and "--num_samples" not in cmd:
        from report import validated_score
        out = Path(cmd[cmd.index("--output_file") + 1])
        validated_score(out.with_name(out.stem + "-summary.json"), cmd[cmd.index("--dataset") + 1],
                        int(cmd[cmd.index("--seed") + 1]))


def evaluation_groups(a, env):
    """Keep the caller's device ordering, including scheduler-provided GPU UUIDs."""
    if a.eval_workers == 1:
        return [None]
    required = a.eval_workers * a.eval_gpus
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if visible is None or (not visible and a.dry_run):
        devices = [str(i) for i in range(required)]
    else:
        devices = [d.strip() for d in visible.split(",")][:required]
    if len(set(devices)) != required or any(d in ("", "-1") for d in devices):
        raise ValueError(f"Expected {required} distinct visible GPUs for evaluation")
    return [",".join(devices[i:i+a.eval_gpus]) for i in range(0, required, a.eval_gpus)]


def evaluate_jobs(jobs, a, run, env, groups):
    """Run tasks serially per device group and join all workers before reporting."""
    stopped = threading.Event()

    def worker(index):
        local = env.copy()
        devices = groups[index]
        if devices is not None:
            local["CUDA_VISIBLE_DEVICES"] = devices
        for cmd, name in jobs[index::len(groups)]:
            if stopped.is_set():
                return
            if devices is not None:
                print(f"{name} on CUDA_VISIBLE_DEVICES={devices}", flush=True)
            try:
                execute(cmd, run, name, a.eval_gpus, a.dry_run, local)
            except Exception:
                stopped.set()
                raise

    if a.dry_run or len(groups) == 1:
        for index in range(len(groups)):
            worker(index)
    else:
        with ThreadPoolExecutor(max_workers=len(groups)) as pool:
            list(pool.map(worker, range(len(groups))))


def main(argv=None):
    a = parser().parse_args(argv)
    validate(a)
    model, run = paths(a)
    config = run / "experiment.json"
    done = run / f"train-rank{a.node_rank}.complete.json"
    clip_config = run.parents[1] / "es" / run.name / "experiment.json"
    env = dict(os.environ)
    groups = evaluation_groups(a, env) if a.phase != "train" else []
    env["WANDB_MODE"] = "disabled"
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    env["ES_TEACHER_MICROBATCH"] = str(a.teacher_microbatch)
    env["ES_PROMPT_MICROBATCH"] = str(a.prompt_microbatch or 1)
    if not a.dry_run:
        run.mkdir(parents=True, exist_ok=True)
    if a.method != "base" and a.phase in ("train", "both"):
        cmd = train_command(a, model, run)
        manifest = {"command": cmd, "teacher_microbatch": env["ES_TEACHER_MICROBATCH"],
                    "prompt_microbatch": env["ES_PROMPT_MICROBATCH"], "source_sha256": source_hash()}
        # Node ranks have different rendezvous arguments but the same experiment.
        stable = {**manifest, "command": [c for c in cmd if not c.startswith("--node_rank=")]}
        if not a.dry_run:
            log = run / f"train-rank{a.node_rank}.log"
            if not done.exists() and log.exists():
                raise ValueError(f"Incomplete previous run at {run}; preserve it and use a new --run-root")
            if a.method == "es-no-clip" and clip_config.exists():
                check_clip_pair(json.loads(clip_config.read_text()), stable)
            if config.exists() and json.loads(config.read_text()) != stable:
                raise ValueError(f"Configuration differs from {config}; use a fresh --run-root")
            if not config.exists() and any((run / name).exists() for name in
                                           ("train-metrics.jsonl", "step-timings.jsonl", done.name, "train-rank0.log")):
                raise ValueError("Existing untracked run; choose a fresh --run-root")
            if a.node_rank == 0 and not done.exists():
                pending = config.with_suffix(".json.tmp")
                pending.write_text(json.dumps(stable, indent=2) + "\n")
                pending.replace(config)
                with (run / "packages.txt").open("w") as packages:
                    subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=packages, check=True)
                if (ROOT / ".git").exists():
                    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
                else:
                    # Source archives may be unpacked inside an unrelated checkout.
                    revision = ROOT / "REVISION"
                    rev = revision.read_text().strip() if revision.exists() else "source-sha256:" + stable["source_sha256"]
                (run / "revision.txt").write_text(rev + "\n")
        if not a.dry_run and done.exists():
            if json.loads(done.read_text()).get("complete") is not True:
                raise ValueError(f"Invalid completion record: {done}")
            if a.node_rank == 0:
                verify_training(a, run)
            print(f"Training already complete: {run}")
        else:
            execute(cmd, run, f"train-rank{a.node_rank}", a.gpus * a.nodes, a.dry_run, env)
            if not a.dry_run:
                if a.node_rank == 0:
                    verify_training(a, run)
                pending = done.with_suffix(".tmp")
                pending.write_text(json.dumps({"complete": True}) + "\n")
                pending.replace(done)
    if a.node_rank != 0 or a.phase == "train":
        return
    if not a.dry_run and a.method != "base" and config.exists():
        manifest = json.loads(config.read_text())
        training = manifest["command"]
        if not done.exists() or json.loads(done.read_text()).get("complete") is not True:
            raise ValueError(f"Training has no valid completion record: {run}")
        if a.method == "es-no-clip" and clip_config.exists():
            check_clip_pair(json.loads(clip_config.read_text()), manifest)
        step_flag = "--steps" if "--steps" in training else "--max_steps"
        model_flag = "--model" if "--model" in training else "--model_name_or_path"
        trained_steps = int(training[training.index(step_flag) + 1])
        if a.steps != trained_steps:
            raise ValueError(f"Training used --steps {trained_steps}, got {a.steps}. Select checkpoints with --eval-steps.")
        if training[training.index(model_flag) + 1] != model:
            raise ValueError("Evaluation must use the same starting --model as training")
    steps = [None] if a.method == "base" else a.eval_steps
    jobs = []
    for step in steps:
        base = model
        extra = []
        if a.method != "base":
            checkpoint = evaluation_checkpoint(a, run, step)
            if not a.dry_run:
                verify_checkpoint(checkpoint, adapter=a.method == "gradient")
            if a.method == "gradient":
                extra = ["--checkpoint_dir", str(checkpoint)]
            else:
                if (a.size == "4b" and a.method.startswith("es")
                        and (a.dry_run or not (checkpoint / ".vllm_stripped").is_file())):
                    execute([sys.executable, str(ROOT / "opsd_es/fix_eggroll_checkpoint_for_vllm.py"), str(checkpoint)],
                            run, f"prepare-{step}", 0, a.dry_run, env)
                    checkpoint = checkpoint.with_name(checkpoint.name + "_vllm")
                    if not a.dry_run:
                        verify_checkpoint(checkpoint)
                base = str(checkpoint)
        for dataset in a.eval_datasets:
            tag = "base" if step is None else f"checkpoint-{step}"
            out = run / f"{dataset}-avg12-{tag}.json"
            summary = out.with_name(out.stem + "-summary.json")
            cmd = [sys.executable, str(ROOT / "opsd_es/eval/evaluate_math.py"), "--base_model", base,
                *extra, "--dataset", dataset, "--val_n", "12", "--temperature", "1.0", "--top_p", "0.95",
                "--top_k", "-1", "--min_p", "0", "--presence_penalty", "0", "--max_new_tokens", "38912",
                "--tensor_parallel_size", str(a.eval_gpus), "--gpu_memory_utilization", str(a.eval_memory),
                "--seed", str(a.eval_seed), "--output_file", str(out)]
            if a.eval_num_samples:
                cmd += ["--num_samples", str(a.eval_num_samples)]
            eval_config = out.with_name(out.stem + "-command.json")
            if not a.dry_run and summary.exists():
                if not eval_config.exists() or json.loads(eval_config.read_text()) != cmd:
                    raise ValueError(f"Evaluation config differs: {summary}; use a new --run-root")
                if not out.is_file() or not out.stat().st_size:
                    raise ValueError(f"Missing generation record for {summary}")
                if a.eval_num_samples is None:
                    from report import validated_score
                    validated_score(summary, dataset, a.eval_seed)
                print(f"Evaluation already complete: {summary}")
                continue
            if not a.dry_run:
                if eval_config.exists() and json.loads(eval_config.read_text()) != cmd:
                    raise ValueError(f"Evaluation command differs from {eval_config}")
                pending = eval_config.with_suffix(".tmp")
                pending.write_text(json.dumps(cmd, indent=2) + "\n")
                pending.replace(eval_config)
            jobs.append((cmd, f"eval-{dataset}-{tag}"))
    evaluate_jobs(jobs, a, run, env, groups)
    if a.method != "base" and a.eval_num_samples is None:
        execute([sys.executable, str(ROOT / "report_best_avg12.py"), str(run), *a.eval_datasets,
                 "--", *map(str, a.eval_steps)], run, "report", 0, a.dry_run, env)


if __name__ == "__main__":
    main()
