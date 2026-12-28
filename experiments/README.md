# Matched two-seed experiments

This protocol trains Qwen3-1.7B and Qwen3-4B Instruct with four methods and
seeds **42 and 43**: **16 training runs**, plus two base-model evaluations.
The main reported checkpoint is step 100. The original best-of-25/50/75/100
table is also available, explicitly as selection on the test benchmarks.
See [BENCHMARKS.md](BENCHMARKS.md) for measured radicho timings and the A100
budget scenarios. The full suite has not been established to fit within $2,000.

## Shared training settings

| Setting | All trained configurations |
|---|---|
| Dataset | `siyanzhao/Openthoughts_math_30k_opsd`, train |
| Updates / prompts per update | 100 / 32 |
| Maximum completion length | 1024 |
| Maximum prompt length | 18976 (prompt + completion at most 20000) |
| Temperature / top-p / top-k | 1.1 / 0.95 / 20 |
| Student thinking | Off |
| Teacher, where used | Frozen initial policy, reference solution provided, thinking on |
| Training seeds | 42, 43 (including the separate ES noise seed) |
| Checkpoints | 25, 50, 75, 100 |

| Method | Population | Generations per prompt | Update | Clipping |
|---|---:|---:|---|---|
| EggRoll | 1024 | 32, from distinct perturbed members | ES scale 0.2, sigma 0.001, rank 1 | Not applicable to correctness reward |
| OPSD-ES | 1024 | 1, shared across all members | ES scale 0.2, sigma 0.001, rank 1 | 0.05 |
| OPSD-ES no clip | 1024 | 1, shared across all members | Same as OPSD-ES | Disabled |
| Gradient OPSD | Not applicable | 1 | AdamW 5e-6; LoRA rank 64, alpha 128; max grad norm 0.1 | 0.05 |

All methods use 32 tasks per update. Population size is not effective batch size.
Gradient OPSD trains the `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj`
LoRA adapters. Its teacher disables the adapters. ES updates the corresponding
full Linear weights. The methods have different computation costs and trainable
parameterizations; this is not an isolated comparison of optimizers or an
equal-compute experiment. Different trainers can order/sample data differently
even with the same seed. The clip/no-clip pair uses the same trainer and settings.

Clipping caps each vocabulary contribution to the forward KL before summing
over the vocabulary. A threshold of zero disables the cap. A clipped score
can be negative because individual contributions can be negative.

EggRoll checks the last boxed reference answer, with the dataset's `Answer`
field as a fallback for malformed or empty boxes. If neither is usable, all
members for that task receive zero reward. The task stays in the original order
and is counted in `prompts_without_target`. Both reward and benchmark grading
accept nonempty exact matches before mathematical equivalence checking.
An audit of the cached training split for seeds 42 and 43 found one missing
target per 3,200 selected tasks for each seed. The previous grader rejected
38 self-matches per seed, including that empty target. Regrading 2,160 stored
base-model generations from both sizes changed zero correctness labels.
These checks do not establish how many earlier training rewards were affected.

The gradient settings above match the local canonical gradient launchers (including
`--fixed_teacher`); they are explicit settings for these new runs, not proof of
the provenance of previously published numbers. Training uses Hugging Face
generation rather than colocated vLLM to leave memory for 4B on 40 GB GPUs.

## Environment

Use Python 3.11 and a CUDA driver compatible with the selected PyTorch/vLLM wheels:

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-matched.txt
.venv/bin/pip install flash-attn==2.8.3 --no-build-isolation
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -v
```

Use a fresh environment: this DDP protocol does not require DeepSpeed. An unrelated
broken DeepSpeed installation can prevent Accelerate from starting.

Flash Attention installation may require a CUDA toolkit. `--attn sdpa` is an
alternative; benchmark it before budgeting. All runs must use the same chosen
backend. A100 timing has not been measured on the radicho server (which has
RTX 4090 GPUs). Do not treat a successful 24 GB benchmark at smaller workload
as verification of every full 40 GB configuration.

Reserve ample host RAM for teacher caches and CPU master weights; for an
8-GPU 4B ES node, 512 GB is a prudent starting allocation to verify in the pilot.
Allow roughly 1 TB of disk for the suite and converted evaluation checkpoints,
depending on checkpoint contents. `*-timing.json` records compute time, not
storage or idle instance billing.

## Single node A100 40 GB

Use the repository root and the environment above on a machine with eight
visible GPUs. The launcher prefers `.venv/bin/python`, then `python` on PATH.
Choose a fresh persistent directory. The default is `runs/a100-40gb-standard`.
Set a provider spending limit before starting. The launcher cannot stop billing
or release a rented machine. Terminate idle rentals at the end of each stage.

```bash
export RUN_ROOT=/storage/opsd-a100-40gb-standard
bash run_all.sh --dry-run
python experiments/cost.py --single-node --stage all
```

Choose **one** command for the intended scope.

| Command | Work scheduled |
|---|---|
| `bash run_all.sh probe` | One full-size 4B EggRoll update and one clipped 4B OPSD-ES update, then stop |
| `bash run_all.sh` or `bash run_all.sh all` | Run the checks, Table 1, gradient OPSD and no-clip in order. May exceed $2,000 |
| `bash run_all.sh main` | Run the checks and stop after Table 1 |
| `bash run_all.sh gradient` | After Table 1, run gradient OPSD and write Table 2 |
| `bash run_all.sh clipping` | After Table 2, run no-clip and write Table 3 and the final reports |
| `bash run_all.sh ablations` | After Table 1, run the gradient and clipping stages in order |

Both checks use seed 42, population 1024 and 32 prompts. They write separate
logs under `$RUN_ROOT/probe`, skip saving weights and never count as results.
The first failed command stops the launcher. Compatible completed jobs are
skipped on rerun. An interrupted training job needs manual recovery. A single
successful update cannot guarantee memory for later prompts, checkpoint
writes, gradient training or evaluation. No A100 runs have been verified.

Use a new `RUN_ROOT` when switching from an earlier release. Keep the same
root, code and environment when rerunning this release. The driver validates
step logs and ES rollout counts, model shards or LoRA weights, evaluation
commands and the size of each generation file. Keep the command files and
training metadata with the results. Rebuilding Table 3 also checks the
training commands and dataset fingerprints for the two clipping settings.
Earlier summaries lack some of these fields and cannot be reused directly.

The CPU tests include a randomly initialized miniature Qwen3 with a LoRA
adapter and a simulation of the three-stage suite. The simulation substitutes
local files for GPU results and checks reruns, missing evaluations and
inconsistent metadata. It does not measure throughput or VRAM.

The launcher uses the original wave of eight members. EggRoll uses prompt
microbatches of four for 1.7B and one for 4B. OPSD-ES uses two for 1.7B and
one for 4B. Direct 1.7B OPSD-ES generates up to four rollouts together.
Teacher microbatch and HF per-device batch stay at one. These settings carry
a higher risk of running out of memory, particularly on 4B EggRoll.

Each checkpoint evaluation still uses two GPUs. Four independent processes
can run concurrently on disjoint pairs, with three processes for Base.
The launcher waits for all evaluations before starting the next training.
The caller's visible GPU ordering is preserved. To run evaluations serially
use `EVAL_WORKERS=1 bash run_all.sh`. This may leave six billed GPUs idle.

The [budget scenarios](BENCHMARKS.md#single-node-estimates) assume balanced
evaluation times and include the two checks. The launcher writes each table
as soon as its results are complete. After Table 3 it writes `summary.md`
and `summary-best.md` for all methods.

## Run Table 1 first

The default suite completes Table 1 for both sizes before any follow-up training.
Use the same persistent `--run-root` for all commands. Inspect the complete plan
with `--dry-run` before allocating GPUs.

```bash
.venv/bin/python experiments/run_suite.py --stage all --gpus 8 --eval-gpus 2 --dry-run
```

For automatic execution on a single machine, remove `--dry-run`. Use
`--stage main` to stop after Table 1 and review the remaining budget.
With training and evaluation combined, the order is as follows.

1. For 1.7B, evaluate Base once. Train EggRoll with seeds 42 and 43, then
   clipped OPSD-ES with seeds 42 and 43. Evaluate each run immediately
   after training at steps 25, 50, 75 and 100 on AIME24, AIME25 and HMMT25.
2. Repeat for 4B. This makes eight training runs and 102 dataset evaluations
   across both sizes, including six Base evaluations.
3. Validate all 102 summaries and write `table1.md` under the run root.
   It contains the step-100 table, the exploratory best-per-dataset table
   and all 32 checkpoint rows by seed. The exploratory table selects each
   dataset's best checkpoint within each seed before averaging the two seeds.
4. Train gradient OPSD on both sizes and seeds, evaluating all four checkpoints
   after each run. Validate the 48 new results against the same protocol as
   the 48 clipped OPSD-ES results from Table 1. Write `table2.md` comparing
   OPSD-ES and gradient OPSD before any no-clip training starts.
5. Train OPSD-ES without clipping on both sizes and seeds. Evaluate all four
   checkpoints after each run. Validate those 48 results and write `table3.md`
   comparing clipped and unclipped OPSD-ES. Reuse the clipped results again.
   The full suite still has 16 training runs and 198 dataset evaluations.

The suite rechecks prerequisite summaries even when a stage runs separately.
An old Markdown report cannot override a missing or invalid evaluation.
Each table includes step 100, best per dataset and all checkpoints by seed.
Rebuild any report from saved results without launching GPU work.

```bash
.venv/bin/python experiments/table1.py /storage/matched
.venv/bin/python experiments/table1.py /storage/matched --table 2
.venv/bin/python experiments/table1.py /storage/matched --table 3
```

## Separate allocations to reduce idle GPU charges

Direct calls to `run_suite.py` default to one evaluation at a time.
If renting GPUs separately, use the six commands below in order. Release each
allocation before switching and keep the same storage and environment paths.
Run each training command with eight visible GPUs and each evaluation command
with two. Check the first report and the budget before renting more GPUs.

```bash
# Stage 1. Train on eight GPUs, then evaluate on two GPUs.
.venv/bin/python experiments/run_suite.py --stage main --phase train --gpus 8 --run-root /storage/matched
.venv/bin/python experiments/run_suite.py --stage main --phase eval --eval-gpus 2 --run-root /storage/matched

# Stage 2. Complete Table 2 before training without clipping.
.venv/bin/python experiments/run_suite.py --stage gradient --phase train --gpus 8 --run-root /storage/matched
.venv/bin/python experiments/run_suite.py --stage gradient --phase eval --eval-gpus 2 --run-root /storage/matched

# Stage 3. Complete the clipping comparison.
.venv/bin/python experiments/run_suite.py --stage clipping --phase train --gpus 8 --run-root /storage/matched
.venv/bin/python experiments/run_suite.py --stage clipping --phase eval --eval-gpus 2 --run-root /storage/matched
```

Without a stage or method filter, `--phase train` or `--phase eval` covers only
the main comparison. The combined default `--phase both` covers all three stages.

Default evaluation is the original protocol: thinking on, Avg@12, temperature
1.0, top-p 0.95, top-k disabled, 38,912 maximum new tokens, all three datasets.
Evaluation seed 1234 is fixed across all methods and training seeds. Base models
are evaluated once each, not retrained or duplicated for each training seed.
If overriding `--eval-seed`, pass it to all stages, `table1.py` and `report.py`. The report
checks each summary against the expected seed, dataset, generation parameters,
sample counts and correctness percentage. Incomplete generations cannot
produce a completion marker.

Monitor each run's `train-rank0.log` and `eval-*.log`. The driver prints the exact
command; subprocess output is stored in these files. Each run also records
`experiment.json`, the git revision, package versions, training arguments and
wall-clock/GPU-hour timing. Completed compatible phases are skipped. A failed
or mismatched training run is not silently overwritten: use a new run root and
retain the failed run's logs. There is no automatic training resume in this driver.

To run a single configuration:

```bash
.venv/bin/python experiments/run.py --size 1.7b --method es --seed 42 \
  --gpus 8 --eval-gpus 2 --run-root /path/to/experiment-storage/matched
```

Methods: `eggroll`, `es`, `es-no-clip`, `gradient`; sizes: `1.7b`, `4b`.
Clip and no-clip must have the same seed, hardware, microbatches and all other
settings. `--token-clip 0` now disables clipping in the direct trainer; older
versions of the direct trainer incorrectly clipped at zero with that argument.
When evaluating separately, keep `--steps` equal to the original training
length. Select individual checkpoints with `--eval-steps`. For gradient runs
use the same base model identifier in both phases.

## Two-node 4B training (optional)

Use the same shared output filesystem on both nodes. Start the same single-run
command on each, changing only `--node-rank`. For example:

```bash
# First node; use --node-rank 1 on the second node.
.venv/bin/python experiments/run.py --size 4b --method es --seed 42 \
  --phase train --nodes 2 --gpus 8 --node-rank 0 --master-addr FIRST_NODE_IP \
  --run-root /shared/matched
```

After both nodes finish, release the second rented node and evaluate on the first:

```bash
.venv/bin/python experiments/run.py --size 4b --method es --seed 42 \
  --phase eval --eval-gpus 2 --run-root /shared/matched
```

If GPU peer-to-peer or InfiniBand is unavailable, set `NCCL_P2P_DISABLE=1` and
`NCCL_IB_DISABLE=1`. Do not disable fast interconnects on hardware that supports
them. Timing recorded on rank 0 already counts all training GPUs; do not sum
the per-node timing files again.

## Pilot and reporting

Small training probe, without checkpoint writes or evaluation:

```bash
.venv/bin/python experiments/run.py --size 1.7b --method es --gpus 2 \
  --population 64 --prompts 32 --wave-members 4 --prompt-microbatch 2 \
  --steps 2 --phase train --skip-save --run-root /path/to/pilot
```

This reduced population is for timing only. Production remains 1024. Benchmark
the production population and long examples on A100 before committing to all runs.
Keep pilot outputs under a separate root. Evaluation probes can use
`--eval-num-samples 2 --eval-datasets aime24`; do not include these partial
evaluations in result tables.

```bash
.venv/bin/python experiments/report.py /path/to/experiment-storage/matched
.venv/bin/python experiments/report.py /path/to/experiment-storage/matched --best
```

The full report requires all three stages. It prints each seed, mean ± sample standard deviation, and the paired
clip-minus-no-clip difference. Two seeds give limited evidence about variance.
Both reports fail with an explicit incomplete message when required results are
missing. Partial evaluation probes are rejected. Compare accuracy alongside
GPU-hours; neither the sample counts nor the learning rates are numerically
equalized between different algorithms.

## Partial runs

Use `--stage main` with filters such as `--sizes 1.7b` or `--eval-steps 100`
for a subset. Run the full main evaluation command to fill the missing results
after all eight trainings. Final-only evaluations cannot unlock the second stage.
Use `experiments/run.py` only for individual jobs or pilots. It operates
independently of the suite's table checks.
