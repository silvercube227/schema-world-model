# schema-world-model

A working JEPA world-model baseline: the smallest experiment from
**LeWorldModel** ([arXiv 2603.19312](https://arxiv.org/abs/2603.19312)), TwoRoom, set up on an
M-series Mac. The goal is a baseline that can be trusted and extended, not an improvement on the paper.

LeWM trains an image encoder and a latent predictor end to end from pixels with two loss terms: a
next-embedding prediction loss and SIGReg, which pushes the embeddings toward an isotropic Gaussian
so they cannot collapse. Planning is CEM in latent space toward the embedding of a goal image.

## Status

| Part | State |
|---|---|
| Authors' checkpoint through our environment, planner and probes | done; 500-episode planning and both probes are within 10% of the paper |
| Training step at 224 px, check 1: authors' weights through our batches and loss | done; passes |
| Training step at 224 px, check 2: continue training the authors' checkpoint with our loop | done; planning, the probe and the embedding statistics hold. The prediction loss falls: two thirds of that is the small training set's action normalisation, the remaining 17 to 31% on held-out episodes is not explained |
| Smoke test of training from scratch (112 px, 2 epochs) | done; the loop runs and does not collapse. Too short to show planning |
| Training from scratch to the paper's number | done for the 10-epoch schedule, one seed: 86.2% planning success on 500 episodes against the paper's 87% (`configs/paper_10ep.yaml`, one L40S, 2026-12-20). The released 100-epoch schedule has not been run |

One model trained from scratch by this repo has been compared with the paper: a single seed on the
10-epoch schedule. The first table below is that model; the second uses the authors' weights.

## Results against the paper

### The model trained here (10 epochs, one seed)

`configs/paper_10ep.yaml` with seed 3072, trained on a RunPod L40S on 2026-12-20: 10,000 generated
episodes with the target constraint, 51,750 steps. The final checkpoint is evaluated as released
(stored BatchNorm statistics, 30 CEM iterations). The last column is the authors' checkpoint on
the same data, episodes and code.

| Measure | Paper | Model trained here | Authors' checkpoint |
|---|---|---|---|
| Planning success, 500 episodes | 87% on 50 episodes (error bar about ±2.5) | **86.2%** | 83.8% |
| Planning success, 50 episodes | 87% | 94% | 92% |
| Linear probe of agent position | MSE 0.008 ± 0.018, r 0.996 | MSE 0.004 ± 0.008, r 0.998 | MSE 0.007 ± 0.015, r 0.996 |
| MLP probe of agent position | MSE 0.000 ± 0.000, r 1.000 | MSE 0.0004 ± 0.0011, r 0.9999 | MSE 0.0007 ± 0.0011, r 0.9998 |

- The 500-episode figure is the one compared with the paper. Its standard error is 1.5 points, so
  86.2% is within one standard error of 87%. It is one seed.
- The default draw of 50 episodes is an easy one on this data: both models score about 8 points
  more on it than on 500 episodes.
- The 500-episode figure and the probe were computed on the pod. On the Mac only the 50-episode
  figure was computed, from the fetched checkpoint.
- The linear probe's error is half the paper's and half the authors' checkpoint's. Not investigated.
- Planning success logged after each epoch (the same 50 start and goal pairs, refreshed BatchNorm
  statistics) was 98, 94, 94, 92, 94, 88, 92, 94, 90 and 90%, while the prediction loss on
  validation clips fell from 0.021 to 0.006. On this draw planning did not improve after the first
  epoch. Whether that holds on 500 episodes has not been checked; all ten checkpoints are kept.
- At the end of the schedule the stored BatchNorm statistics fit the weights: the validation
  prediction loss is 0.0068 with them and 0.0063 with re-estimated ones (`lewm.check_bn`).
- Curves: `docs/figures/paper_10ep_curves.png`.

### The authors' checkpoint

All rows use the authors' released TwoRoom checkpoint (`quentinll/lewm-tworooms`), evaluated by the
code in this repo on data generated in this repo.

| Measure | Paper | Released environment's data (`paper_released_env.yaml`) | Data with the target constraint (`paper.yaml`) |
|---|---|---|---|
| Planning success, 500 episodes, 30 CEM iterations | not reported | 84.8% | 83.8% |
| Planning success, 500 episodes, 10 CEM iterations | not reported | 85.6% | 83.8% |
| Planning success, 50 episodes, 30 CEM iterations | 87% (error bar about ±2.5) | 76%; five other draws of 50: 78–90% | 92% |
| Planning success, 50 episodes, 10 CEM iterations | | 84% | 90% |
| Linear probe of agent position | MSE 0.008 ± 0.018, r 0.996 | MSE 0.007 ± 0.018, r 0.996 | MSE 0.007 ± 0.015, r 0.996 |
| MLP probe of agent position | MSE 0.000 ± 0.000, r 1.000 | MSE 0.0008 ± 0.0015, r 0.9998 | MSE 0.0007 ± 0.0011, r 0.9998 |
| Floor: uniformly random actions, 500 episodes | not reported | 21.4% | 21.8% |

- The paper's 87% is not stated in its text; it is read off the bar chart in the arXiv source.
- The released solver runs 30 CEM iterations; the paper text says 10. Both are reported.
- One 50-episode evaluation has a standard error of about 5 points, a 500-episode one about 1.6.
  The default 50 episodes gave 76%, more than 10% below the paper. Five other draws of 50
  (`--seed 0` to `4`) gave 90, 82, 78, 86 and 88%, so that is the draw, not the model. The
  500-episode figure is the one to compare future models against.
- The floor is high because a goal is the state 25 expert steps later, 42 px away on average, and
  9% of episodes start within the 16 px success radius. Run `lewm.plan` without `--weights` for it.
- The two data columns are explained in the next section.

## Which data: two candidates, and which is used for what

The paper says TwoRoom episodes average 92 steps. The released environment produces 62-step
episodes, because its "target in the other room, at least 25 steps away" constraint is commented
out. Switching that constraint back on gives 91.6 steps. The two choices give different data, and
the authors' checkpoint fits the released environment's data:

| | Released environment as is | With the target constraint |
|---|---|---|
| Mean episode length, 10,000 episodes | 62.0 steps | 91.6 steps (paper: 92) |
| Mean vertical action in the data | −0.052 | −0.077 |
| Vertical action offset the authors' model prefers, in standard deviations | 0.00 | −0.03 |
| Authors' model, prediction loss in eval mode | 0.065 | 0.085 |
| Authors' model, prediction loss with batch statistics (one-off, 768 clips each, batches of 128) | 0.017 | 0.039 |
| Authors' model, planning success on 500 episodes (paper: 87%) | 85.6% | 83.8% |

A model that was trained with one action normalisation and is fed another has a non-zero preferred
offset. The authors' model has none on the released environment's data, and the offset it prefers
on the constrained data implies a training mean of about −0.05, the released environment's value.
In the environment's git history the constraint is active in the versions of 2026-02-01 and
2026-02-02 and commented out from 2026-02-13 on; the authors' dataset was uploaded on 2026-03-26.

What each config uses (decided 2026-12-20):

- **Training from scratch** (`paper.yaml`, `paper_10ep.yaml`, `smoke.yaml`) uses the constrained
  data (`data.target_other_room: true`), the episode length the paper describes. This departs from
  the released environment, and from the data the authors' checkpoint appears to have been trained
  on. It is to be revisited only if the from-scratch result misses the paper's number.
- **Checks against the authors' checkpoint** (`paper_released_env.yaml`, `continue_official.yaml`)
  use the released environment's data, which that checkpoint fits.

The evidence in the table is inferred from the checkpoint: the authors' dataset itself (a 3.4 GB
download) was not inspected.

## Checks of the training step at 224 px

Training from scratch at the paper's settings does not fit on the Mac, so the training step is
checked against the authors' weights instead.

**Check 1: the authors' weights through our batches and our loss, no training**
(`python -m lewm.check_loss --config configs/paper_released_env.yaml`, 1,024 clips, eval mode).

| Input to the loss | Prediction loss |
|---|---|
| As this repo builds it | 0.065 |
| Actions one dataset row early / late | 0.96 / 0.95 |
| Actions one block (5 rows) early / late | 1.53 / 1.56 |
| Actions shuffled across clips | 1.63 |
| Actions not normalised | 0.18 |
| Actions scaled by 0.9 / 1.1 | 0.12 / 0.12 |
| Horizontal action offset by −0.1 / +0.1 | 0.17 / 0.17 |
| Vertical action offset by −0.1 / +0.1 | 0.20 / 0.23 |
| Predict "no change" | 1.36 |

Every change to the input makes the loss worse, so clip indexing, the alignment of actions to
frames, and the action normalisation are what the authors' model was trained with.

**Check 2: continue training the authors' checkpoint with our loop**
(`configs/continue_official.yaml`, batch 64, peak learning rate 5e-5; the constrained-data column is
the same config with `data.target_other_room: true`).

| | Released-environment data, 194 steps | Constrained data, 310 steps |
|---|---|---|
| Training prediction loss, first 10 steps → last 44 (110) steps | 0.031 → 0.017 | 0.040 → 0.017 |
| Training SIGReg loss (a true Gaussian scores about 1.05) | 1.04 → 1.04 | 1.03 → 1.04 |
| Embedding standard deviation | 0.98 → 0.98 | 0.98 → 0.98 |
| Planning success, 500 episodes, 10 CEM iterations | 85.6% → 85.2% | 83.8% → 84.4% |
| Planning success, 50 episodes, 10 CEM iterations | 84% → 76% | 90% → 92% |
| Linear probe, Pearson r | 0.996 → 0.997 | 0.996 → 0.997 |
| Eval-mode prediction loss on clips from the 10,000-episode set | 0.065 → 0.014 | 0.085 → 0.011 |

The released-environment run again, measured on 300 episodes it never saw (2,048 clips in batches
of 64; one-off scripts, not in the repo). Step 0 is the authors' weights, the end is the weights
after the 194 steps.

| On held-out episodes | Step 0 | End |
|---|---|---|
| Embedding standard deviation, batch statistics (as the training log computes it) | 0.9835 | 0.9834 |
| Embedding standard deviation, eval mode with re-estimated statistics | 0.9865 | 0.9878 |
| Smallest standard deviation of any embedding dimension | 0.83 | 0.82 |
| SIGReg loss, batch statistics | 1.021 | 1.017 |
| SIGReg loss, eval mode with re-estimated statistics | 1.257 | 1.259 |
| "Predict no change" loss | 1.38 | 1.36 |
| Prediction loss, train mode as the loop computes it (batch statistics, dropout) | 0.031 | 0.019 |
| Prediction loss, batch statistics, no dropout | 0.025 | 0.014 |
| Prediction loss, eval mode, BatchNorm statistics re-estimated on our data | 0.020 | 0.008 |
| Prediction loss, eval mode, statistics stored in the checkpoint | 0.073 | 0.008 |

What held: the embedding distribution. Its spread, its narrowest dimension, the SIGReg term and the
distance between consecutive frames are unchanged on held-out episodes, under every BatchNorm
treatment. So the falling loss is not a collapse, and not the prediction term outweighing the
regulariser. Planning on 500 episodes and the position probe are unchanged within noise. The
50-episode planning figure moved by four episodes on one dataset and one on the other, which is
inside its ±10 point noise.

Why the prediction loss fell: about two thirds is action normalisation, one third is real. Actions
are z-scored with the statistics of the training set, as released. Check 2 trains on 300 episodes,
whose mean vertical action differs from the 10,000-episode set's by 0.018 standard deviations
(−0.068 against −0.052). The prediction loss is very sensitive to that offset, and the continuation
re-fits it. Repeating the 194 steps with the 10,000-episode statistics throughout:

| Held-out prediction loss, eval mode with re-estimated statistics | Authors' weights | After 194 steps |
|---|---|---|
| Check 2 as run: actions normalised with the 300-episode statistics | 0.020 | 0.008 |
| Repeat: actions normalised with the 10,000-episode statistics | 0.011 | 0.008 |
| Check 2's final weights, scored with the 10,000-episode statistics | | 0.014 |

In train mode the first two rows read 0.031 → 0.019 and 0.023 → 0.019, and the repeat's logged
training loss starts at 0.026 where check 2 started at 0.035. So with the normalisation the
checkpoint was trained with, 194 steps improve the held-out loss by 17% in train mode and 31% in
eval mode, not 1.6 to 2.6 times. That remainder is **not explained**. Ruled out by one-off tests:
bf16 against full precision (same loss at the authors' weights) and JPEG compression of the
training frames (makes the fit worse). Candidates: a small difference between the authors' data and
ours, which the checkpoint's stored BatchNorm statistics also suggest (next section), or a
checkpoint not trained to convergence. An earlier version of this README listed action
normalisation as ruled out. That was wrong: check 1 tested the 10,000-episode statistics, not the
300-episode ones that check 2 trains with.

A checkpoint has to be scored with the action statistics of the data it was trained on: a
different sample of the same distribution is enough to move the loss (0.018 standard deviations
of the mean: 1.8 times in eval mode). `lewm.train` therefore computes the statistics over every
row of its dataset, as released, and stores them in each checkpoint. `lewm.plan` and `lewm.probe`
use the stored ones whatever dataset their config loads. The authors' weights carry none, so
they get the statistics of the config's dataset, and both tools say so when that happens.
`lewm.check_loss` and `lewm.check_bn` still take them from the config's dataset.

**Why check 1 reports 0.065 and check 2 starts at 0.031 for the same weights: BatchNorm mode.**
Check 1 runs in eval mode, which normalises with the running statistics stored in the checkpoint.
The training loop normalises with the statistics of each batch. One factor at a time, at the
authors' weights:

| Condition | Prediction loss |
|---|---|
| Check 1 as run: eval mode, stored statistics, 1,024 clips of the 10,000-episode set | 0.065 |
| The same on check 2's training clips (the 300-episode set) | 0.073 |
| BatchNorm switched to batch statistics, batches of 64 (batches of 128: 0.022) | 0.025 |
| Dropout switched on: train mode, what the loop logs | 0.031 |
| The loop's first ten logged steps | 0.031 |

Replaying the loop's set-up reproduces its first logged value exactly (0.0331 at step 1). The
300-episode set's action statistics add 0.008 and the batch size moves it by 0.003; the stored
statistics cost a factor of 3 on our data.

## BatchNorm statistics in mid-training checkpoints

The projector and the predictor head each contain a BatchNorm layer. Training normalises with the
statistics of the batch. Eval mode (validation, planning, probes) uses running statistics, which
trail the weights while the weights are moving. `lewm.check_bn` computes a checkpoint's validation
prediction loss three ways:

| Checkpoint | Eval mode, stored statistics | Eval mode, statistics re-estimated at the same weights | Batch statistics | Stored mean off by (median, in standard deviations) |
|---|---|---|---|---|
| Smoke run, epoch 1 of 2 (mid-schedule) | 24.76 | 0.56 | 0.56 | 4.4 |
| Smoke run, epoch 2 of 2 (learning rate at zero) | 0.52 | 0.52 | 0.52 | 0.07 |
| Authors' checkpoint | 0.074 | 0.020 | 0.025 | 0.20 |

- Early in training, eval-mode numbers are meaningless: 44 times the true loss at the smoke run's
  midpoint. They recover as the learning rate decays.
- The authors' checkpoint row uses `configs/continue_official.yaml`, so the 300-episode set's
  action statistics and batches of 64. The action statistics are why its batch-statistics loss is
  0.025 here against 0.017 in the data table above (check 2); the batch size matters little.
- The authors' checkpoint's stored statistics do not fit our data: refreshing them, with no
  training, lowers its eval-mode loss 3.7 times (about 5.7 times with the 10,000-episode action
  statistics, 0.065 to 0.011). Either the checkpoint was saved while its weights
  were still moving, or its statistics come from data that differs from ours; at the end of our
  smoke schedule the same residue is 0.07 standard deviations and 1% of the loss. I cannot tell
  which. Planning is not sensitive to it: after check 2, which also refreshes the statistics,
  success on 500 episodes was unchanged.
- Logs written during training therefore use re-estimated statistics. Before each validation and
  planning evaluation, `lewm.train` re-estimates the running statistics from 32 training batches,
  logs under `val_bn_refreshed/` and `eval_bn_refreshed/`, and then puts the stored statistics
  back. Checkpoints are saved with the stored statistics, untouched. The released evaluation does
  not do this, so these numbers are for watching a run, not for comparison with the paper.
- The final checkpoint is evaluated exactly as released, with its stored statistics
  (`python -m lewm.plan`). That is the only number compared with the paper's 87%.

## How to run

```bash
uv sync                      # Python 3.12, PyTorch; picks cuda > mps > cpu at run time
uv run pytest                # 24 tests, 10 to 30 seconds

# Authors' checkpoint (72 MB) and the results table
uv run huggingface-cli download quentinll/lewm-tworooms weights.pt config.json \
    --local-dir checkpoints/official_tworoom
W=checkpoints/official_tworoom/weights.pt
C=configs/paper_released_env.yaml       # configs/paper.yaml for the constrained-data column
uv run python -m lewm.plan  --config $C --weights $W --episodes 50 500   # --cem-steps 10 for the paper's setting
uv run python -m lewm.probe position --config $C --weights $W --out runs/official/probes
uv run python -m lewm.probe small    --config $C --weights $W --out runs/official/probes
uv run python -m lewm.probe colour   --config $C --weights $W --out runs/official/probes

# Checks of the training step
uv run python -m lewm.check_loss --config $C --weights $W
uv run python -m lewm.train --config configs/continue_official.yaml --init $W            # about 7 min on an M4 Pro
uv run python -m lewm.plan  --config $C --episodes 500 --cem-steps 10 \
    --weights checkpoints/continue_official/epoch_1.pt

# Training from scratch
uv run python -m lewm.train --config configs/smoke.yaml                                  # about 7 min on an M4 Pro
uv run python -m lewm.check_bn --config configs/smoke.yaml --weights checkpoints/smoke/epoch_1.pt
uv run tensorboard --logdir runs
uv run python -m lewm.plot_run runs/smoke                                                # the same curves as a PNG
```

The TwoRoom dataset is generated on first use (10,000 episodes in 40 to 90 s, 10 to 15 MB) and
cached in `data/`. `data/`, `checkpoints/` and `runs/` are git-ignored. The Python environment takes
1.5 GB, and each training run leaves about 280 MB in `checkpoints/` (weights, plus a `last.pt` for
`--resume`).

### Smoke test

`configs/smoke.yaml`: 112 px, 300 episodes with the target constraint, 2 epochs (310 steps), about
7 minutes on an M4 Pro. Curves: `docs/figures/smoke_curves.png`.

| Step | Prediction loss | SIGReg loss | Embedding standard deviation (target 1) |
|---|---|---|---|
| 10 | 0.38 | 18.5 | 0.54 |
| 50 | 0.61 | 9.0 | 0.76 |
| 100 | 0.59 | 6.2 | 0.83 |
| 200 | 0.57 | 5.9 | 0.85 |
| 310 | 0.52 | 5.5 | 0.86 |

- No collapse: the embedding spread rises toward 1 and SIGReg falls 3.4 times.
- The prediction loss rises while the embeddings spread out and then falls slowly; 310 steps is
  0.06% of the released schedule.
- Validation prediction loss with refreshed BatchNorm statistics is 0.56 after epoch 1 and 0.52
  after epoch 2. The saved epoch-1 checkpoint, with its stored statistics, scores 24.8, and
  `lewm.check_bn` on it returns the same 0.56 once the statistics are re-estimated.
- Planning success on 50 episodes: 24% in the loop (refreshed statistics), 30% for the final
  checkpoint evaluated as released, 12% for random actions on the same 50. That is not a planning
  result.

### First GPU run: 10 epochs on RunPod (run on 2026-12-20)

`configs/paper_10ep.yaml` is `paper.yaml` (224 px, batch 128, bf16, 10,000 episodes with the target
constraint) on the 10-epoch schedule the paper text describes: 51,750 steps. After every epoch,
planning success on 50 episodes is logged with refreshed BatchNorm statistics and a checkpoint is
saved (`epoch_1.pt` to `epoch_10.pt`, 72 MB each). `paper.yaml` itself keeps the released 100-epoch
schedule (517,500 steps), with planning logged and a checkpoint saved every 10 epochs.

`--seed N` trains with another seed for the initialisation, batch order and dropout, and writes to
`runs/<name>_seed<N>` and `checkpoints/<name>_seed<N>`. The dataset and the train/val split stay
those of the config. The seed is printed in the first log line, written to TensorBoard and stored
in every checkpoint; without the option it is the config's 3072.

Pod: one L40S (48 GB), a PyTorch template, 30 GB container disk, a 20 GB volume at `/workspace`,
SSH over exposed TCP. The run uses about 8 GB of the volume: 6.6 GB of Python packages (unpacked
sizes read from the wheels in `uv.lock`), 1.3 GB of checkpoints, 15 MB of data. uv keeps a second
copy of the packages in its cache on the container disk, and `uv sync` may warn that it copies
instead of hard-linking; that is harmless.

The dataset is not tracked, so it is copied. `lewm.train` would collect it when the file is missing
(81 s on the M4), and collection is seeded: collecting it twice on the Mac gives the same file,
byte for byte. Whether another CPU and operating system reproduce every float has not been
checked, so the pod gets the Mac's file and its checksum is verified there.

```bash
# 1. On the Mac, in the repository: send the tracked files and the dataset (15 MB)
git archive --format=tar.gz -o /tmp/schema-world-model.tar.gz tworoom-baseline
scp -P <port> /tmp/schema-world-model.tar.gz data/tworoom_10000ep_seed3072_otherroom.npz root@<pod-ip>:/workspace/

# 2. On the pod: set up, then check the GPU path (about 15 min)
cd /workspace && mkdir schema-world-model && tar -xzf schema-world-model.tar.gz -C schema-world-model
cd schema-world-model && mkdir data && mv ../tworoom_10000ep_seed3072_otherroom.npz data/
echo "95360f71c8e571eb9c4d10756f70e3be27b865cf257e2a18e173110ed4a02f46  data/tworoom_10000ep_seed3072_otherroom.npz" \
    | sha256sum -c                                             # must print OK
curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env
uv sync
nvidia-smi --query-gpu=name,driver_version --format=csv
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # must print True
uv run pytest                                                  # 23 passed, 1 skipped (no authors' checkpoint on the pod)
uv run python -m lewm.train --config configs/smoke.yaml        # must print device=cuda seed=3072

# Everything from here runs inside tmux, so a dropped SSH connection stops nothing.
# Detach with Ctrl-b d. After a drop: log in again, then  tmux attach -t lewm
command -v tmux || (apt-get update && apt-get install -y tmux)
tmux new -s lewm

# 3. The run (inside tmux). Each log line prints frames/s: training hours = 7,360 / frames per second
uv run python -m lewm.train --config configs/paper_10ep.yaml 2>&1 | tee train_10ep.log   # --resume continues a stopped run

# 4. The final checkpoint (inside tmux), exactly as released: stored BatchNorm statistics, 30 CEM iterations
W=checkpoints/paper_10ep/epoch_10.pt
uv run python -m lewm.plan --config configs/paper_10ep.yaml --weights $W --episodes 500 \
    --out runs/paper_10ep/plan_500.json
uv run python -m lewm.check_bn --config configs/paper_10ep.yaml --weights $W | tee runs/paper_10ep/check_bn.log
uv run python -m lewm.probe position --config configs/paper_10ep.yaml --weights $W --out runs/paper_10ep/probes

# 5. On the Mac: fetch the results, then terminate the pod (a stopped pod still bills for its disk)
scp -P <port> -r root@<pod-ip>:/workspace/schema-world-model/runs/paper_10ep runs/
scp -P <port> root@<pod-ip>:/workspace/schema-world-model/train_10ep.log runs/paper_10ep/
mkdir -p checkpoints/paper_10ep                                # ten checkpoints, 720 MB
scp -P <port> "root@<pod-ip>:/workspace/schema-world-model/checkpoints/paper_10ep/epoch_*.pt" checkpoints/paper_10ep/
```

Stop points:

- **Checksum (step 2).** If `sha256sum -c` does not print `OK`, stop: the dataset is missing or is
  not the Mac's file, and `lewm.train` would silently collect its own.
- **GPU (step 2).** If `torch.cuda.is_available()` prints `False`, stop and take another pod. The
  lockfile installs PyTorch 2.15 with CUDA 13 libraries on Linux, which need a recent NVIDIA driver
  on the host, and the code would otherwise fall back to the CPU.
- **Speed (step 3).** If the log shows fewer than 1,000 frames per second, training alone would
  pass 7 hours: stop and look at why.

The number to compare with the paper's 87% is `success_rate` in `runs/paper_10ep/plan_500.json`.

Time and cost. The estimate was made before the run from published ViT-Tiny training speeds
(1,500 to 3,500 frames per second on this class of card). The measured column is from the run's log.

| Stage | Estimate | Measured |
|---|---|---|
| Setup, tests, smoke run | 0.25 h | not recorded |
| Training, 51,750 steps of 512 frames | 2.1 to 4.9 h | 3.0 h at 2,469 frames per second |
| Validation and planning logs after each epoch | 0.4 to 0.8 h | 0.3 h |
| Final evaluation on 500 episodes, `check_bn`, position probe | 0.3 to 0.5 h | 284 s for the 500 episodes; the rest not recorded |
| Total | about 3 to 6.5 h | not recorded |

At the L40S rates third-party trackers listed in December 2026, $1.09 per hour on Secure Cloud and
$0.79 on Community Cloud, that is $3.30 to $7.10 or $2.40 to $5.10. Check the current rate on
RunPod's pricing page.

## What the two probes show (authors' checkpoint)

Both probes test the authors' model outside its training distribution: it was trained on one
agent size (a soft dot with a 7 px standard deviation) and one colour (red). They show what the
representation does not give for free, not what a model trained on varied objects would do.

**Small moving objects** (`python -m lewm.probe small`, `docs/figures/official_small_objects.png`).

| Agent size (px) | Latent distance to the empty room (1 = two random frames) | Position error, linear probe refitted at that size (px) | Pearson r | Position error, probe fitted at the trained size (px) |
|---|---|---|---|---|
| 7 (trained) | 1.00 | 3.6 | 0.996 | 3.6 |
| 5 | 0.91 | 8.0 | 0.982 | 21 |
| 3.5 | 0.74 | 15.2 | 0.934 | 44 |
| 2.5 | 0.55 | 23.9 | 0.828 | 57 |
| 1.5 | 0.34 | 31.3 | 0.676 | 66 |
| 1 | 0.23 | 34.5 | 0.585 | 70 |

- A smaller agent does not vanish from the latent, but its position does: at half the trained
  size the best linear read-out is 4 times worse, and at 1 px it explains a third of the variance.
- A probe fitted at the trained size fails much faster (21 px error at 5 px), so the position code
  is tied to the appearance the model was trained on.
- Small motion: a 1 px shift changes the latent by 0.6 of the predictor's own one-step error, a
  2 px shift by 1.2. Movements under about 2 px per frame are below what the predictor resolves.

**Colour, an appearance-only change** (`python -m lewm.probe colour`,
`docs/figures/official_colour.png`). 100 expert trajectories of 90 steps; at step 50 the agent
either changes colour and stays that colour, or is teleported. Surprise is the one-step prediction
error summed over latent dimensions.

| | Before | At the change | Afterwards (steps 55 to 90) |
|---|---|---|---|
| No change | 12 | 12 | 12 |
| Teleport | 12 | 394 | 12 |
| Red to yellow (the paper's example) | 12 | 222 | 196 |
| Red to blue | 12 | 394 | 201 |

| New colour | Latent shift, as the agent displacement that moves the latent as far | Position error with the probe fitted on red |
|---|---|---|
| Red (trained) | 0 | 3.6 px |
| Orange | 5 px | 27 px |
| Magenta | 8 px | 28 px |
| Yellow | 10 px | 41 px |
| Black | 15 px | 65 px |
| Green | 57 px | 80 px |
| Blue | 64 px | 81 px |

- This model does not treat colour as appearance only. A recolour moves the embedding as far as
  moving the agent 5 to 64 px, breaks position read-out, and keeps the prediction error about 16
  times above baseline for as long as the new colour lasts. A teleport is a one-step spike.
- **This disagrees with the paper.** Its Fig. 8 shows a weak, non-significant colour effect on
  TwoRoom. Here red-to-yellow raises surprise 18 times at the change (paired test over 100
  trajectories, t = 49). I could not resolve the difference. The paper does not give its surprise
  formula or trajectory count, and its figure file is named after an `epoch_80` checkpoint, which
  may not be the released one.
- The trajectories for this test use the "target in the other room" constraint so that each is
  long enough to perturb at step 50.

## Deviations from the paper

Where the paper text and the released code (`lucas-maes/le-wm` at `8edfeb3`,
`stable-worldmodel` 0.1.1) disagree, this repo follows the released code, with one exception: the
training data (first row).

| Item | Paper | Here | Source of our choice |
|---|---|---|---|
| Episodes | 92 steps on average | 91.6 steps for training from scratch; 62 for the checks against the authors' checkpoint | the paper for training, by decision; the released environment gives 62 and the authors' checkpoint fits that; see "Which data" |
| Epochs | 10 | 100 in `paper.yaml`, 10 in `paper_10ep.yaml` | released config default; the paper's own TwoRoom figure file is named `epoch_80` |
| SIGReg weight | 0.1 | 0.09 | released config |
| SIGReg integration | nodes on [0.2, 4] | 17 nodes on [0, 3] | released code |
| TwoRoom history length | 1 | 3 | released config and released TwoRoom checkpoint |
| CEM iterations | 10 | 30 (10 also reported) | released solver config |
| Predictor | "ViT-S" | 6 layers, 16 heads of 64, width 192, MLP 2048, dropout 0.1 | released config (10.8M parameters) |
| Optimiser, schedule | not stated | AdamW, lr 5e-5, weight decay 1e-3, clip 1.0, 1% linear warmup then cosine to zero, stepped every optimizer step | released config, and how stable-pretraining actually steps the scheduler |

Our own departures from the released pipeline:

| Item | Released pipeline | Here | Why |
|---|---|---|---|
| Training framework | Lightning + stable-pretraining | plain PyTorch loop, same step | fewer dependencies; one file to read |
| Target constraint in the environment | commented out | switched on for the training data | gives the paper's episode length; see "Which data" |
| Evaluation during training | eval mode with the stored BatchNorm statistics | statistics re-estimated first, logged as `*_bn_refreshed`; the final checkpoint is evaluated as released | the stored statistics lag the weights mid-training; see "BatchNorm statistics" |
| Precision | bf16 | bf16 on CUDA, full precision on MPS and CPU | bf16 was not tried on MPS |
| Dataset | authors' download (3.4 GB compressed) | regenerated with the official environment and scripted policy, our own collection loop and seeds | no large download |
| Frames | stored as pixels | positions stored, frames drawn on demand | 10 MB instead of about 95 GB raw; pixel-identical on CPU, at most 1 grey level on 0.04% of pixels on MPS |
| Planner | `CEMSolver` + `WorldModelPolicy` + `World.evaluate` | 40-line re-implementation, official `get_cost` for the cost | fewer dependencies; checked against the paper through the authors' checkpoint |
| Evaluation episodes and action statistics | from the authors' dataset | from our regenerated dataset | we do not have theirs; check 1 shows the statistics agree |
| Action statistics at evaluation | fitted on the dataset loaded at evaluation | stored in the checkpoint at training time and reused | another sample's statistics move the loss; see check 2 |
| Evaluation size | 50 episodes | 50 and 500 | 50 is too noisy for a 10% tolerance |
| `transformers` | version at release time | pinned to 4.x | 5.x renames ViT parameters and the checkpoint no longer loads |
| Probing protocol | not specified | 20,000 train and 5,000 test frames from disjoint episodes, standardised targets, least-squares linear probe, 2x256 MLP | ours |
| Surprise metric | formula not given | one-step prediction error, summed over dimensions | ours; magnitudes are not comparable with the paper's figure |

The released collection script passes `action_repeat_prob=0.05` to the scripted policy, but the
released policy never uses it, so actions are never repeated here either.

`configs/smoke.yaml` additionally uses 112 px images (area-averaged from 224), 300 episodes and 2
epochs. `configs/continue_official.yaml` uses 300 episodes of the released environment's data, 1
epoch and batch 64.

## Layout

```
configs/paper.yaml              faithful config: released-code values, data with the target constraint
configs/paper_10ep.yaml         the same on the paper text's 10-epoch schedule; the first GPU run
configs/paper_released_env.yaml the same on the released environment's data; for the authors' checkpoint
configs/continue_official.yaml  check 2: continue the authors' checkpoint
configs/smoke.yaml              few-minute loop check
lewm/upstream/                  jepa.py and module.py, copied unchanged from the official repo (MIT)
lewm/model.py                   builds the model as the released config does; the loss
lewm/tworoom.py                 data collection, batched renderer, training clips
lewm/train.py                   training loop, TensorBoard logging
lewm/plan.py                    CEM planner and success-rate evaluation
lewm/probe.py                   position, small-object and colour probes
lewm/check_loss.py              check 1: a checkpoint through our batches and loss
lewm/check_bn.py                eval-mode loss against BatchNorm running statistics
lewm/plot_run.py                TensorBoard scalars to a PNG
tests/                          24 tests
```
