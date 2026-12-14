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
| Training step at 224 px, check 2: continue training the authors' checkpoint with our loop | done; planning and probe hold, but the loss keeps falling (open question below) |
| Smoke test of training from scratch (112 px, 2 epochs) | done; the loop runs and does not collapse. Too short to show planning |
| Training from scratch to the paper's number | **not done.** Needs a CUDA GPU (`configs/paper.yaml`). The CUDA and bf16 path has never been executed |

No model trained from scratch by this repo has been compared with the paper. Everything below that
matches the paper uses the authors' weights.

## Results against the paper

All rows use the authors' released TwoRoom checkpoint (`quentinll/lewm-tworooms`), evaluated by the
code in this repo on data generated in this repo.

| Measure | Paper | This repo (`paper.yaml`) | With the target constraint (`paper_otherroom.yaml`) |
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

## Which data: the released environment, not the paper's episode length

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

`configs/paper.yaml` therefore follows the released environment (`data.target_other_room: false`).
`configs/paper_otherroom.yaml` keeps the constrained variant. This is inferred from the checkpoint:
the authors' dataset itself (a 3.4 GB download) was not inspected.

## Checks of the training step at 224 px

Training from scratch at the paper's settings does not fit on the Mac, so the training step is
checked against the authors' weights instead.

**Check 1: the authors' weights through our batches and our loss, no training**
(`python -m lewm.check_loss`, 1,024 clips, eval mode).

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
(`configs/continue_official.yaml`, batch 64, peak learning rate 5e-5).

| | Released-environment data, 194 steps | Constrained data, 310 steps |
|---|---|---|
| Training prediction loss, first 10 steps → last 44 (110) steps | 0.031 → 0.017 | 0.040 → 0.017 |
| Training SIGReg loss (a true Gaussian scores about 1.05) | 1.04 → 1.04 | 1.03 → 1.04 |
| Embedding standard deviation | 0.98 → 0.98 | 0.98 → 0.98 |
| Planning success, 500 episodes, 10 CEM iterations | 85.6% → 85.2% | 83.8% → 84.4% |
| Planning success, 50 episodes, 10 CEM iterations | 84% → 76% | 90% → 92% |
| Linear probe, Pearson r | 0.996 → 0.997 | 0.996 → 0.997 |
| Eval-mode prediction loss on clips from the 10,000-episode set | 0.065 → 0.014 | 0.085 → 0.011 |

What held: the embedding distribution stays at the Gaussian level, and planning on 500 episodes and
the position probe are unchanged within noise. The 50-episode planning figure moved by four
episodes on one dataset and one on the other, which is inside its ±10 point noise.

What did not match my expectation: the prediction loss kept falling, nearly twofold in 194 steps,
and the improvement carries over to episodes the run never saw. So the released checkpoint is not
at a minimum of this objective on this data. Part of the larger drop on the constrained data is the
data mismatch described above. The rest is **unexplained**. Ruled out by one-off tests: the action
normalisation and alignment (check 1), bf16 against full precision (same loss at the authors'
weights), and JPEG compression of the training frames (makes the fit worse). One reading that fits
is that the checkpoint was not trained to convergence; I have no direct evidence for that. Only a
from-scratch run, or the authors' training logs, can settle it.

## BatchNorm statistics in mid-training checkpoints

The projector and the predictor head each contain a BatchNorm layer. Training normalises with the
statistics of the batch. Eval mode (validation, planning, probes) uses running statistics, which
trail the weights while the weights are moving. `lewm.check_bn` computes a checkpoint's validation
prediction loss three ways:

| Checkpoint | Eval mode, stored statistics | Eval mode, statistics re-estimated at the same weights | Batch statistics | Stored mean off by (median, in standard deviations) |
|---|---|---|---|---|
| Smoke run, epoch 1 of 2 (mid-schedule) | 58.95 | 0.58 | 0.58 | 7.1 |
| Smoke run, epoch 2 of 2 (learning rate at zero) | 0.59 | 0.58 | 0.58 | 0.16 |
| Authors' checkpoint | 0.074 | 0.020 | 0.025 | 0.20 |

- Early in training, eval-mode numbers are meaningless: 100 times the true loss at the smoke run's
  midpoint. They recover as the learning rate decays.
- The authors' checkpoint row uses `configs/continue_official.yaml`, so batches of 64; smaller
  batches give noisier batch statistics, hence 0.025 here against 0.017 with batches of 128 above.
- The authors' checkpoint carries a small residue of the same effect. Refreshing its statistics,
  with no training, lowers its eval-mode loss 3.7 times. A residue of that size is also left at the
  end of our short smoke schedule, so it does not say when the checkpoint was saved. Planning is
  not sensitive to it: after check 2, which also refreshes the statistics, success on 500 episodes
  was unchanged.
- For the GPU run: `eval/success_rate` is computed in eval mode with the stored statistics, as the
  released evaluation does, so expect it to read low while the learning rate is high. This repo
  does not re-estimate the statistics before evaluating, because that would depart from the
  released evaluation.

## How to run

```bash
uv sync                      # Python 3.12, PyTorch; picks cuda > mps > cpu at run time
uv run pytest                # 17 tests, a few seconds

# Authors' checkpoint (72 MB) and the results table
uv run huggingface-cli download quentinll/lewm-tworooms weights.pt config.json \
    --local-dir checkpoints/official_tworoom
W=checkpoints/official_tworoom/weights.pt
uv run python -m lewm.plan  --config configs/paper.yaml --weights $W --episodes 50 500   # --cem-steps 10 for the paper's setting
uv run python -m lewm.probe position --config configs/paper.yaml --weights $W --out runs/official/probes
uv run python -m lewm.probe small    --config configs/paper.yaml --weights $W --out runs/official/probes
uv run python -m lewm.probe colour   --config configs/paper.yaml --weights $W --out runs/official/probes

# Checks of the training step
uv run python -m lewm.check_loss --config configs/paper.yaml --weights $W
uv run python -m lewm.train --config configs/continue_official.yaml --init $W            # about 7 min on an M4 Pro
uv run python -m lewm.plan  --config configs/paper.yaml --episodes 500 --cem-steps 10 \
    --weights checkpoints/continue_official/epoch_1.pt

# Training from scratch
uv run python -m lewm.train --config configs/smoke.yaml                                  # under 10 min on an M4 Pro
uv run python -m lewm.check_bn --config configs/smoke.yaml --weights checkpoints/smoke/epoch_1.pt
uv run tensorboard --logdir runs
uv run python -m lewm.plot_run runs/smoke                                                # the same curves as a PNG
```

The TwoRoom dataset is generated on first use (10,000 episodes in about 40 s, 10 MB) and cached in
`data/`. `data/`, `checkpoints/` and `runs/` are git-ignored. The Python environment takes 1.5 GB,
and each training run leaves about 280 MB in `checkpoints/` (weights, plus a `last.pt` for `--resume`).
Use `--config configs/paper_otherroom.yaml` for the constrained-data column.

### Smoke test

`configs/smoke.yaml`: 112 px, 300 episodes, 2 epochs (194 steps), under 10 minutes on an M4 Pro.
Curves: `docs/figures/smoke_curves.png`.

| Step | Prediction loss | SIGReg loss | Embedding standard deviation (target 1) |
|---|---|---|---|
| 10 | 0.40 | 17.1 | 0.56 |
| 50 | 0.62 | 8.6 | 0.76 |
| 100 | 0.56 | 6.9 | 0.81 |
| 150 | 0.58 | 6.4 | 0.83 |
| 190 | 0.55 | 6.6 | 0.84 |

- No collapse: the embedding spread rises toward 1 and SIGReg falls 2.6 times.
- The prediction loss rises while the embeddings spread out and has barely started to fall; 194
  steps is 0.06% of the released schedule.
- Planning success is 36% on 50 episodes, against 28% for random actions on the same 50. That is
  not evidence of planning.
- Validation loss in eval mode is 58.95 at the end of epoch 1 and 0.59 at the end of epoch 2. See
  the BatchNorm section above.

### Faithful run on a rented GPU

```bash
uv sync
uv run python -m lewm.train --config configs/paper.yaml          # add --resume to continue a stopped run
```

`paper.yaml` follows the released code: 224 px, batch 128, 10,000 episodes, 100 epochs (318,400
steps on the released environment's data). Planning success on 50 episodes is logged every 10
epochs as `eval/success_rate`, and a checkpoint is saved every 10 epochs. Set `train.epochs: 10` for
the schedule the paper text describes. This config has not been run. The paper says a few hours for
10 epochs on one unnamed GPU, and on the Mac the same batch needs about 30 GB at full precision, so
expect to need a card with 24 GB or more and bf16. Run `lewm.check_bn` on a mid-training checkpoint
before trusting its planning number.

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
`stable-worldmodel` 0.1.1) disagree, this repo follows the released code.

| Item | Paper | Here | Source of our choice |
|---|---|---|---|
| Episodes | 92 steps on average | 62 steps on average | released environment; see "Which data" |
| Epochs | 10 | 100 in `paper.yaml` | released config default; the paper's own TwoRoom figure file is named `epoch_80` |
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
| Precision | bf16 | bf16 on CUDA, full precision on MPS and CPU | bf16 was not tried on MPS |
| Dataset | authors' download (3.4 GB compressed) | regenerated with the official environment and scripted policy, our own collection loop and seeds | no large download |
| Frames | stored as pixels | positions stored, frames drawn on demand | 10 MB instead of about 95 GB raw; pixel-identical on CPU, at most 1 grey level on 0.04% of pixels on MPS |
| Planner | `CEMSolver` + `WorldModelPolicy` + `World.evaluate` | 40-line re-implementation, official `get_cost` for the cost | fewer dependencies; checked against the paper through the authors' checkpoint |
| Evaluation episodes and action statistics | from the authors' dataset | from our regenerated dataset | we do not have theirs; check 1 shows the statistics agree |
| Evaluation size | 50 episodes | 50 and 500 | 50 is too noisy for a 10% tolerance |
| `transformers` | version at release time | pinned to 4.x | 5.x renames ViT parameters and the checkpoint no longer loads |
| Probing protocol | not specified | 20,000 train and 5,000 test frames from disjoint episodes, standardised targets, least-squares linear probe, 2x256 MLP | ours |
| Surprise metric | formula not given | one-step prediction error, summed over dimensions | ours; magnitudes are not comparable with the paper's figure |

The released collection script passes `action_repeat_prob=0.05` to the scripted policy, but the
released policy never uses it, so actions are never repeated here either.

`configs/smoke.yaml` additionally uses 112 px images (area-averaged from 224), 300 episodes and 2
epochs. `configs/continue_official.yaml` uses 300 episodes, 1 epoch and batch 64.

## Layout

```
configs/paper.yaml              faithful config (released-code values)
configs/paper_otherroom.yaml    the same on data with the target constraint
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
tests/                          17 tests
```
