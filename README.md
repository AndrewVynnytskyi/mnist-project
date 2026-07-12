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
(e.g. `cfg.wandb.enabled = False`).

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
| Test accuracy | 98.32% |

### FGSM adversarial robustness (`02_fgsm_experiment.ipynb`)

| ε (perturbation magnitude) | Test accuracy |
|---|---|
| 0.00 | 98.32% |
| 0.05 | 96.46% |
| 0.10 | 92.65% |
| 0.15 | 86.04% |
| 0.20 | 73.63% |
| 0.30 | 37.36% |
| 0.40 | 13.51% |

Accuracy degrades smoothly and substantially with perturbation size — by ε=0.30 the model is
already worse than random-adjacent, despite the perturbation being visually subtle at that scale.

### Integrated Gradients interpretability (`03_gradcam_experiment.ipynb`)

Attribution is tightly localised (2-3 hotspots on a single dominant stroke) for digits **1** and
**7**. It's diffuse (spread across the whole loop/curve) for digits **0**, **6**, and **8** — the
digits that share strokes with the most visual neighbours. Full reasoning and the heatmap grid are
in the notebook.

### Data efficiency / few-shot (`04_few_shot_experiment.ipynb`)

| Samples / class | Test accuracy |
|---|---|
| 50 | 87.29% |
| 100 | 89.47% |
| 250 | 93.03% |
| 500 | 94.24% |
| 1000 | 96.00% |
| all (~6000) | 98.30% |

Knee at ~250-500 samples/class: the steepest per-doubling gains (50→100: +2.2pts, 100→250:
+3.6pts) are mostly spent by 250/class, after which returns diminish (250→500: +1.2pts) — though
accuracy keeps climbing gradually all the way to the full dataset rather than hard-plateauing.

## Known limitations

- No CLI / `@hydra.main` entry point — deliberate, since this workflow is notebook-only.
- W&B logging is wired through `Trainer.fit()` (gated on `cfg.wandb.enabled`) but disabled in
  every notebook (`cfg.wandb.enabled = False`) — no runs have been logged externally yet.
- The Dockerfile's builder stage copies only `pyproject.toml` before running
  `pip install ".[dev]"`; since packaging now requires the actual `src/` sources to build, the
  image needs its `COPY` order fixed before it will build successfully. Not exercised by the
  notebook workflow above.
