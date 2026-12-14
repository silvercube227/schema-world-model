# schema-world-model

A working JEPA world-model baseline: the smallest experiment from
**LeWorldModel** ([arXiv 2603.19312](https://arxiv.org/abs/2603.19312)), TwoRoom, reproduced on an
M-series Mac. The goal is a baseline that can be trusted and extended, not an improvement on the paper.

LeWM trains an image encoder and a latent predictor end to end from pixels with two loss terms: a
next-embedding prediction loss and SIGReg, which pushes the embeddings toward an isotropic Gaussian
so they cannot collapse. Planning is CEM in latent space toward the embedding of a goal image.

## Status

| Part | State |
|---|---|
| Authors' checkpoint through our environment, planner and probes | done, matches the paper (below) |
| Smoke test of our training loop | done |
| Scaled-down local training run (`configs/local.yaml`) | **not run yet** |
| Faithful run on a CUDA GPU (`configs/paper.yaml`) | config ready, **never executed**; the CUDA path is untested |
| Colour probe with the paper's red-to-yellow change | **not run yet** (a red-to-blue run exists, see below) |

## Results against the paper

All rows use the authors' released TwoRoom checkpoint (`quentinll/lewm-tworooms`) evaluated by the
code in this repo on data generated in this repo. They test everything except our training loop.

| Measure | Paper | This repo | Notes |
|---|---|---|---|
| Planning success, 50 episodes | 87% (error bar about ±2.5) | 92% | 30 CEM iterations (released default) |
| | | 90% | 10 CEM iterations (paper text) |
| Planning success, 500 episodes | not reported | 83.8% | same at 10 and 30 iterations; binomial s.e. 1.6 points |
| Linear probe of agent position | MSE 0.008 ± 0.018, r 0.996 | MSE 0.007 ± 0.015, r 0.996 | paper Tab. 3 |
| MLP probe of agent position | MSE 0.000 ± 0.000, r 1.000 | MSE 0.0007 ± 0.0011, r 0.9998 | paper Tab. 3 |

The paper's 87% is not stated in its text; it is read off the bar chart in the arXiv source. With 50
episodes one evaluation is only good to roughly ±10 points, so the 500-episode figure is the one to
compare future models against.

## How to run

```bash
uv sync                      # Python 3.12, PyTorch; picks cuda > mps > cpu at run time
uv run pytest                # 16 tests, a few seconds

# Authors' checkpoint (72 MB) and the checks above
uv run huggingface-cli download quentinll/lewm-tworooms weights.pt config.json \
    --local-dir checkpoints/official_tworoom
uv run python -m lewm.plan  --config configs/paper.yaml \
    --weights checkpoints/official_tworoom/weights.pt --episodes 50 500
uv run python -m lewm.probe position --config configs/paper.yaml \
    --weights checkpoints/official_tworoom/weights.pt --out runs/official/probes

# Our own training
uv run python -m lewm.train --config configs/smoke.yaml    # about 10 min on an M4 Pro
uv run python -m lewm.train --config configs/local.yaml    # ~45 min on an M4 Pro (estimate)
uv run tensorboard --logdir runs
uv run python -m lewm.plot_run runs/local                  # same curves as a PNG
```

The TwoRoom dataset is generated on first use (10,000 episodes in about 85 s, 15 MB) and cached in
`data/`. `data/`, `checkpoints/` and `runs/` are git-ignored.

### Faithful run on a rented GPU

```bash
uv sync
uv run python -m lewm.train --config configs/paper.yaml          # add --resume to continue a stopped run
```

`paper.yaml` follows the released code: 224 px, batch 128, 10,000 episodes, 100 epochs (about
513,000 steps). Planning success on 50 episodes is logged every 10 epochs as `eval/success_rate`.
Set `train.epochs: 10` for the schedule the paper text describes. This config has not been run: the
paper says a few hours for 10 epochs on one unnamed GPU, and on the Mac the same batch needs about
30 GB at full precision, so expect to need a 24 GB or larger card with bf16.

## What the two probes show (authors' checkpoint)

**Small moving objects** (`python -m lewm.probe small`, figure in `docs/figures/official_small_objects.png`).
The agent is a soft dot with a 7 px standard deviation; the model was only ever trained at that size.

| Agent size (px) | Latent distance to the empty room (1 = two random frames) | Position RMSE, probe refitted at that size (px) | Pearson r |
|---|---|---|---|
| 7 (trained) | 1.01 | 3.2 | 0.996 |
| 5 | 0.93 | 7.2 | 0.981 |
| 3.5 | 0.75 | 14.4 | 0.924 |
| 2.5 | 0.56 | 22.4 | 0.805 |
| 1.5 | 0.35 | 28.4 | 0.659 |
| 1 | 0.24 | 31.2 | 0.565 |

- The agent does not vanish from the latent as it shrinks, but its position does: at half the
  trained size the best linear read-out is already 4.5 times worse.
- A probe fitted at the trained size fails much faster (20 px error at 5 px), so the code for
  position is tied to the appearance it was trained on.
- Motion: a 1 px shift changes the latent by 0.58 of the predictor's own one-step error, a 2 px
  shift by 1.14. Movements under about 2 px per frame are below what the predictor can resolve.
- This is out-of-distribution testing of a model trained on one object size. It says the
  representation does not generalise to smaller objects for free; it does not say what a model
  trained on small objects would do.

**Colour / appearance-only changes** (`python -m lewm.probe colour`). First result, with the agent
turning from red to blue at step 50 of 100 expert trajectories:

| | Surprise before | At the change | 5 steps later |
|---|---|---|---|
| No change | 17 | 18 | 17 |
| Teleport | 17 | 381 | 17 |
| Red to blue | 17 | 394 | 197 (stays high) |

A blue agent lands as far from the red one in latent space as a different frame altogether (the
recolour moves the embedding as much as moving the agent 60 px), and the position probe fitted on
red reads it with 70 px error. So for this model a strong colour change is not "appearance only":
it is as surprising as a teleport and it breaks position read-out. This disagrees with the paper's
Fig. 8, which shows a weak, non-significant colour effect. Two differences are known: the paper's
example recolours to yellow, not blue, and the paper does not give its surprise formula (ours is the
one-step prediction error, summed over latent dimensions, every 5 steps). The yellow run is pending.

## Deviations from the paper

Where the paper text and the released code (`lucas-maes/le-wm` at `8edfeb3`) disagree, this repo
follows the released code.

| Item | Paper | Here | Source of our choice |
|---|---|---|---|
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
| Training framework | Lightning + stable-pretraining | plain PyTorch loop, same step | CUDA-only wrappers; one file to read |
| Precision | bf16 | bf16 on CUDA, full precision on MPS and CPU | bf16 was not tried on MPS |
| Dataset | authors' download (3.4 GB compressed) | regenerated with the official env and scripted policy | no large download |
| Target sampling | target constraint commented out in the released env | env's own `_constrain_target_by_min_steps` re-applied | gives the paper's 92-step episodes (91.6); without it episodes average 64 |
| Episode rows | not verified | states s_0..s_L, last action NaN (mapped to 0) | our collection loop |
| Frames | stored as pixels | positions stored, frames drawn on demand | 15 MB instead of ~138 GB raw; pixel-identical on CPU, at most 1 grey level on 0.04% of pixels on MPS |
| Planner | `CEMSolver` + `WorldModelPolicy` + `World.evaluate` | 40-line re-implementation, official `get_cost` for the cost | fewer dependencies; checked against the paper via the authors' checkpoint |
| Action normalisation at evaluation | statistics of the authors' dataset | statistics of our regenerated dataset | we do not have theirs |
| Evaluation size | 50 episodes | 50 and 500 | 50 is too noisy for a 10% tolerance |
| `transformers` | version at release time | pinned to 4.x | 5.x renames ViT parameters and the checkpoint no longer loads |
| Probing protocol | not specified | 20,000 train and 5,000 test frames from disjoint episodes, standardised targets, least-squares linear probe, 2x256 MLP | ours |
| Surprise metric | formula not given | one-step prediction error, summed over dimensions | ours; magnitudes are not comparable with the paper's figure |

`configs/local.yaml` (scaled-down run) additionally changes: 112 px images (area-averaged from 224),
1,500 episodes, 3 epochs.

## Known behaviour worth knowing

In the smoke test, validation loss at the end of epoch 1 (learning rate still high) was about 40
times the training loss, and matched it at the end of epoch 2 (learning rate at zero). The suspected
cause is the projector's BatchNorm running statistics lagging the weights; this is **not yet
verified**. If it holds, planning success logged mid-training will read low.

## Layout

```
configs/paper.yaml      faithful config (released-code values)
configs/local.yaml      scaled-down run; lists only its deviations from paper.yaml
configs/smoke.yaml      few-minute loop check
lewm/upstream/          jepa.py and module.py, copied unchanged from the official repo (MIT)
lewm/model.py           builds the model as the released config does; the loss
lewm/tworoom.py         data collection, batched renderer, training clips
lewm/train.py           training loop, TensorBoard logging
lewm/plan.py            CEM planner and success-rate evaluation
lewm/probe.py           position, small-object and colour probes
lewm/plot_run.py        TensorBoard scalars to a PNG
tests/                  16 tests
```
