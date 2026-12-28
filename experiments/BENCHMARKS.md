# Timing evidence and A100 40 GB planning

The `run_all.sh` wrapper uses the original training batch sizes, two 4B
checks and parallel evaluation. See [single-node estimates](#single-node-estimates)
for the expected charges on an eight-GPU rental.

Measured on **radicho, RTX 4090 24 GB**, on December 27–28, 2026 (Europe/Sofia). No A100 has been
measured. These short probes validate only the paths/workloads listed below.
The source measurements are in [radicho-measurements.json](radicho-measurements.json).

## Completed probes

| Workload | GPUs | Population / prompts | Measured step time | Peak allocated VRAM per measured rank |
|---|---:|---|---:|---:|
| EggRoll 1.7B | 2 | 256 / 8 | 155.78 s | 13.96 GB |
| OPSD-ES 1.7B | 2 | 64 / 32 | 127.70 s | 18.34 GB |
| OPSD-ES 4B | 1 | 8 / 4 | 87.26 s, 79.35 s | 23.36 GB |

All used 1,024 completion tokens, temperature 1.1, top-p 0.95, top-k 20,
seed 42 and Flash Attention 2. Memory is allocated tensor memory (decimal GB),
not the entire CUDA process reservation. Runs skipped checkpoint writes.

EggRoll 4B on one 24 GB GPU completed 96 rollouts in approximately 223 s,
then ran out of memory on a later prompt with a wave of eight members.
This is **an incomplete probe, not a measured full step**. Its completed prefix
is only a provisional throughput input. Long prompts could be slower.
The new gradient path, full evaluation path, multi-node execution, and production
N=1024 on A100 remain untested. When work resumed on December 28, both radicho
GPUs were occupied by other users, so further GPU probes were not started.

The two successful ES 4B steps used only four prompts and eight members. They
do not establish full-population cost or 40 GB memory safety for long prompts.

Reproduce the successful probe shapes in separate output roots (set `--model`
to a local copy if needed, and expose only the GPUs intended for the probe):

```bash
python experiments/run.py --size 1.7b --method eggroll --gpus 2 \
  --population 256 --prompts 8 --prompt-microbatch 4 --wave-members 8 \
  --steps 1 --phase train --skip-save --run-root /storage/probe-egg17
python experiments/run.py --size 1.7b --method es --gpus 2 \
  --population 64 --prompts 32 --prompt-microbatch 2 --wave-members 4 \
  --steps 1 --phase train --skip-save --run-root /storage/probe-es17
python experiments/run.py --size 4b --method es --gpus 1 \
  --population 8 --prompts 4 --prompt-microbatch 1 --wave-members 2 \
  --steps 2 --phase train --skip-save --run-root /storage/probe-es4
```

## Historical full evaluation measurements

The original October 26–27 radicho logs contain full base-model evaluations
with thinking on, Avg@12 and 38,912 maximum new tokens:

| Model | Execution | AIME24 wall seconds | AIME25 | HMMT25 | Total GPU-hours for all three |
|---|---|---:|---:|---:|---:|
| 1.7B | Two independent one-GPU shards | 6,845 | 6,693 | 7,036 | 11.43 |
| 4B | Tensor parallel, two GPUs | 7,863 | 10,511 | 11,115 | 16.38 |

Wall times use each successful EVAL_START to EVAL_OK, including model startup.
The 4B generation-only times are slightly smaller: 7,801 / 10,480 / 11,083 s.
Training can change completion lengths, so these base-model timings are proxies.
The new driver uses TP=2 by default for both sizes; its 1.7B execution differs
from the historical independent shards. This adds uncertainty rather than
justifying a claim of linear speedup with more GPUs.

Two seeds × two models × four methods means **16 training runs**. Four
checkpoints × three datasets gives **192 trained-checkpoint evaluations**,
plus six base-model evaluations. Only step 100 gives 48 + six evaluations.

## How the projection works

Run the calculator without a GPU:

```bash
python experiments/cost.py --stage main
python experiments/cost.py --stage ablations
python experiments/cost.py
python experiments/cost.py --checkpoints 1
python experiments/cost.py --json
```

Training is projected for eight GPUs, 100 updates, 32 prompts and N=1024.
Generation and population scoring are scaled by workload and GPU count;
teacher caches and weight reconstruction are replicated per GPU. GPU-hours
are wall hours multiplied by occupied GPUs. More GPUs reduce elapsed time
only to the extent that the workload scales; they do not divide GPU-hours.

For example, the ES 4B scoring phase averaged 6.70 s at N=8 and four prompts
on one 4090. At N=1024, 32 prompts and eight GPUs the linear-work assumption
gives `6.70 × (1024/8) × (32/4) / 8 ≈ 857 s` per step before any A100 speedup.
This alone is about 106–191 A100 GPU-hours per 100-step run at an assumed
1.8×–1.0× speedup. There are four such runs across the two seeds and clipping
settings. Generation, teacher computation and updates are additional.

The difficult unmeasured part is the 4B update: every GPU reconstructs all
512 antithetic pairs and transfers FP32 master weights to/from CPU. The
eight-member probe had 16.89 s and 7.51 s update phases, including checksum
and transfer overhead. Multiplying the whole phase by 128 would also multiply
fixed overhead and is not a defensible estimate. Instead, the calculator
exposes an explicit **unmeasured assumption** of 30 / 120 / 300 s per full
update in its three scenarios. Replace it with a production-size pilot.

The other explicit assumptions are:

| Assumption | Optimistic | Middle | Cautious |
|---|---:|---:|---:|
| A100/4090 speedup for GPU phases | 1.8× | 1.4× | 1.0× |
| Extra factor on incomplete EggRoll 4B throughput projection | 1.0× | 1.25× | 1.5× |
| Gradient 1.7B allowance per training run, GPU-hours | 5 | 10 | 20 |
| Gradient 4B allowance per training run, GPU-hours | 12.5 | 25 | 50 |
| Setup/checkpoints/retries reserve | 20% | 20% | 20% |

Gradient allowances are not new measurements. An older 1.7B gradient run
took 8,465.54 s on two 4090s (4.70 GPU-hours), but used vLLM generation and
different configuration. The new HF generation path can be much slower.

NVIDIA lists A100 40 GB bandwidth of 1,555 GB/s and dense BF16 throughput
of 312 TFLOPS. For 4090, the corresponding figures are 1,008 GB/s and
165.2 TFLOPS with FP32 accumulation. The peak ratios are approximately
1.54× and 1.89×. **They are not application speed measurements.** CPU work,
FP32 kernels, communication and generation batch shapes can eliminate that
advantage or make A100 slower. Sources: [A100 datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf)
and [Ada architecture whitepaper, specifications](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf).

## Single-node estimates

The default `bash run_all.sh` runs all three stages automatically. Set a provider spending
limit before starting and release the rental when finished. The script does
not enforce billing limits. Use these commands for the eight-GPU wrapper.

```bash
python experiments/cost.py --single-node --stage main
python experiments/cost.py --single-node --stage gradient
python experiments/cost.py --single-node --stage clipping
python experiments/cost.py --single-node --stage all
```

| Middle scenario with 20% reserve | GPU-hours | $1.10/h | $2.20/h |
|---|---:|---:|---:|
| Through Table 1 | 1,120 | $1,232 | $2,464 |
| Through Table 2 including gradient OPSD | 1,395 | $1,534 | $3,069 |
| Through Table 3 including no-clip | 2,085 | $2,294 | $4,588 |

The table gives cumulative totals. The calculator reports only the selected
stage. Both comparisons reuse the clipped OPSD-ES results from Table 1.

This model adds one training step for each 4B main method. It assigns twelve
checkpoint evaluations per training run to four pairs of GPUs. Each pair gets
one job per dataset. For Base, three pairs run concurrently and the node is
billed through the longest dataset in each size. The estimate assumes comparable
checkpoint lengths, no slowdown from concurrent execution and no idle time
between jobs. Longer generations, shared storage contention, setup and retries
could exceed the reserve. The A100 throughput and parallel evaluations are
unverified. A $2,000 budget could run out before Table 1 is complete.

## Separate allocations including 20% reserve

| Evaluation plan | Scenario | A100 GPU-hours | At $1.10/GPU-h | At $2.20/GPU-h |
|---|---|---:|---:|---:|
| 25/50/75/100 | Optimistic | 1,498 | $1,648 | $3,297 |
| 25/50/75/100 | Middle | 2,072 | $2,279 | $4,558 |
| 25/50/75/100 | Cautious | 3,131 | $3,444 | $6,889 |
| Only 100 | Optimistic | 1,053 | $1,159 | $2,318 |
| Only 100 | Middle | 1,500 | $1,650 | $3,299 |
| Only 100 | Cautious | 2,330 | $2,563 | $5,127 |

These are **planning scenarios, not a confidence interval or a cost ceiling**.
Do not commit to all runs based on them. The 4B update, EggRoll 4B memory,
new gradient runs and A100 transfer factor need real measurements. Persistent
storage, taxes and idle rented GPUs are not included. Release unneeded GPUs
between training and evaluation; if an eight-GPU instance stays rented while
only two GPUs evaluate, those idle GPUs still cost money.

A $2,000 cap buys 1,818 GPU-hours at $1.10, or 909 GPU-hours at $2.20.
The full suite could exceed that cap. Use the first stage as a budget
checkpoint. These middle projections assume four checkpoints, a 20% reserve
and separate allocations for training and evaluation.

| Stage | Runs | Dataset evaluations | GPU-hours | $1.10/h | $2.20/h |
|---|---:|---:|---:|---:|---:|
| Table 1 including Base | 8 | 102 | 1,107 | $1,217 | $2,435 |
| Table 2 gradient OPSD | 4 | 48 | 275 | $302 | $604 |
| Table 3 no-clip | 4 | 48 | 690 | $760 | $1,519 |
| Total | 16 | 198 | 2,072 | $2,279 | $4,558 |

The one-checkpoint calculator option is for comparison only. The suite requires
all four main checkpoints before starting follow-up experiments.

## A100 pilot before the full suite

Use the intended rented topology. Run three production-size training steps for
EggRoll and clipped OPSD-ES at both sizes with N=1024 and 32 prompts. Keep the first step but
use subsequent timings to assess warmup. Also probe long examples for memory.
For example, on eight A100s:

```bash
python experiments/run.py --size 4b --method es --gpus 8 --steps 3 \
  --phase train --skip-save --run-root /storage/pilot-es4
```

Check saving, loading and evaluation of the direct and HF ES checkpoints.
Time a representative evaluation sample with the original 38,912 token cap.
A two-problem sample checks functionality but gives a weak timing estimate.
Update the projection before launching the eight main runs.

After Table 1, probe gradient OPSD including its LoRA checkpoint format.
After Table 2, verify no-clip timing at each size before scheduling the remaining runs.
