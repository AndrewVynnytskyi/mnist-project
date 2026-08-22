# MNIST Project

MNIST digit classification with an MLP, FGSM adversarial robustness, Integrated Gradients
interpretability, and a data-efficiency (few-shot) study. Phase 1 of a larger learning roadmap
(MNIST → CIFAR-10 → CIFAR-100), built around a "thin notebook, thick script" workflow: model,
training, and experiment logic live in `src/`; notebooks orchestrate and visualise.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

Everything is driven from the notebooks — there is no CLI entry point. Config is loaded directly
with `OmegaConf.load("../configs/train.yaml")` inside each notebook and overridden as needed
(e.g. `cfg.data.root`, `cfg.wandb.enabled`). W&B logging requires `wandb login` first (see
[Weights & Biases](#weights--biases) below).

## Project structure

```
src/
  model.py                       MNISTnet — MLP classifier
  train.py                       Trainer, TrainerState, build_dataloaders
  experiments/
    adversarial_fgsm.py          FGSM attack + robustness evaluation
    gradcam.py                   Integrated Gradients attribution
    few_shot.py                  Class-stratified subsampling
notebooks/
  01_baseline_training.ipynb     Train MNISTnet, plot loss/accuracy
  02_fgsm_experiment.ipynb       Adversarial robustness vs. epsilon
  03_gradcam_experiment.ipynb    Pixel-space attribution per digit
  04_few_shot_experiment.ipynb   Accuracy vs. training-set size
tests/
  test_model.py                  Shape, parameter-count, embedding tests
```

## Why Integrated Gradients instead of Grad-CAM

`03_gradcam_experiment.ipynb` was originally scoped as a Grad-CAM notebook. Grad-CAM's core
assumption — that spatial position in a late feature map corresponds to spatial position in the
input — only holds for convolutional models. `MNISTnet` is a plain MLP with a flat 500-unit
hidden layer and no spatial structure, so a hook-based Grad-CAM heatmap here wouldn't be grounded
in anything spatial. Integrated Gradients attributes directly in pixel space instead, which is the
right granularity for a model with no intermediate spatial structure. See the notebook's first
markdown cell for the full reasoning; hook-based Grad-CAM is a better fit for the CIFAR-10 phase,
where the model actually has convolutional feature maps.

## Results

All numbers below are from `checkpoints/*/best.pth`, produced by a full `Restart & Run All` of
each notebook (`MNISTnet`, 500 hidden units, 398,510 parameters, Adam + cosine LR, 10 epochs).

### Baseline (`01_baseline_training.ipynb`)

| Metric | Value |
|---|---|
| Test accuracy | 98.34% |

![Baseline training curves](assets/baseline_training_curves.png)

[View live run on W&B →](https://wandb.ai/nikoljavin-/mnist-mlp/runs/cpli6q9n)

### FGSM adversarial robustness (`02_fgsm_experiment.ipynb`)

| ε (perturbation magnitude) | Test accuracy |
|---|---|
| 0.00 | 98.34% |
| 0.05 | 96.43% |
| 0.10 | 92.74% |
| 0.15 | 85.92% |
| 0.20 | 73.61% |
| 0.30 | 36.51% |
| 0.40 | 12.88% |

![FGSM robustness curve](assets/fgsm_robustness_curve.png)

Accuracy degrades smoothly and substantially with perturbation size — by ε=0.30 the model is
already worse than random-adjacent, despite the perturbation being visually subtle at that scale.

[View live run (curve + example images) on W&B →](https://wandb.ai/nikoljavin-/mnist-fgsm/runs/z7gwquda)

### Integrated Gradients interpretability (`03_gradcam_experiment.ipynb`)

Attribution is tightly localised (2-3 hotspots on a single dominant stroke) for digits **1** and
**7**. It's diffuse (spread across the whole loop/curve) for digits **0**, **6**, and **8** — the
digits that share strokes with the most visual neighbours.

![Integrated Gradients attribution, one digit per class](assets/integrated_gradients_grid.png)

[View live run (heatmap grid) on W&B →](https://wandb.ai/nikoljavin-/mnist-interpretability/runs/v4ydgpt5)

### Data efficiency / few-shot (`04_few_shot_experiment.ipynb`)

| Samples / class | Test accuracy |
|---|---|
| 50 | 87.60% |
| 100 | 90.77% |
| 250 | 92.81% |
| 500 | 94.42% |
| 1000 | 96.14% |
| all (~6000) | 98.30% |

![Data efficiency curve](assets/few_shot_data_efficiency.png)

Knee at ~100-250 samples/class: the 50→100 jump gains +3.2pts, and each doubling after that gains
progressively less (100→250: +2.0pts, 250→500: +1.6pts) before ticking back up toward the full
dataset (1000→all: +2.2pts) — a gradual climb rather than a hard plateau.

[View runs (one per `n`) on W&B →](https://wandb.ai/nikoljavin-/mnist-few-shot)

## Weights & Biases

Each experiment logs to its own W&B project (linked above, per section): `mnist-mlp`,
`mnist-fgsm`, `mnist-interpretability`, `mnist-few-shot`, all under the `nikoljavin-` entity.
Enable/disable per notebook via `cfg.wandb.enabled`; requires `wandb login` once per machine.

## Known limitations

- No CLI / `@hydra.main` entry point — deliberate, since this workflow is notebook-only.
- The few-shot sweep (`04_few_shot_experiment.ipynb`) trains 6 models in one loop, each with its
  own `wandb.init`/`finish` cycle. Earlier attempts without explicit cleanup between iterations
  (leftover `DataLoader` workers, unreleased torch/wandb state) stalled for 10+ minutes on the 3rd
  sub-run specifically — fixed by adding `del trainer, model, loader, subset; gc.collect()` and
  `num_workers=0` at the end of each iteration (the full 6-run sweep now completes in under a
  minute). The `mnist-few-shot` W&B project still contains orphaned partial runs from the earlier
  failed attempts, left in place since bulk-deleting W&B runs wasn't authorized.
