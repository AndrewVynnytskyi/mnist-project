import logging
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812
from matplotlib import pyplot as plt

from src.train import MNIST_MEAN, MNIST_STD

log = logging.getLogger(__name__)

# The dataloaders feed the model *normalised* images (mean=0.1307, std=0.3081),
# not raw [0, 1] pixels. FGSM must clamp to the valid range in that same
# normalised space, otherwise clamp(x + delta, 0, 1) corrupts every image
# regardless of epsilon (background pixels ~-0.42 get crushed to 0, etc.).
_PIXEL_MIN = (0.0 - MNIST_MEAN) / MNIST_STD
_PIXEL_MAX = (1.0 - MNIST_MEAN) / MNIST_STD


def fgsm_attack(
    image: torch.Tensor,
    epsilon: float,
    gradient: torch.Tensor,
) -> torch.Tensor:
    """Apply a single FGSM perturbation.

    δ = ε · sign(∇_x J(θ, x, y))
    x_adv = clamp(x + δ,  min, max)

    `epsilon` is interpreted in *normalised* pixel units, and the clamp bounds
    are the normalised equivalents of raw [0, 1] (see `_PIXEL_MIN`/`_PIXEL_MAX`)
    since the model always sees normalised input, never raw pixels.

    Args:
        image:    Clean, normalised image tensor (B, C, H, W).
        epsilon:  Perturbation magnitude, in normalised pixel units.
        gradient: Gradient of the loss w.r.t. input.

    Returns:
        Adversarial image, clamped to the valid normalised pixel range.
    """
    perturbation = epsilon * gradient.sign()
    return torch.clamp(image + perturbation, _PIXEL_MIN, _PIXEL_MAX)


def evaluate_robustness(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    epsilon: float,
    device: torch.device,
) -> tuple[float, list[tuple]]:
    """Evaluate model accuracy under FGSM attack at given ε.

    Returns:
        (accuracy, list of (clean_img, adv_img, pred, label) for visualisation)
    """
    model.eval()
    correct = 0
    total = 0
    examples: list = []  # store a few for visualisation

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        images.requires_grad_(True)

        # Forward pass on clean images
        logits = model(images)
        loss = F.cross_entropy(logits, labels)

        # Compute gradients w.r.t. input
        model.zero_grad()
        loss.backward()
        grad = images.grad.data  # (B, 1, 28, 28)

        # Craft adversarial examples
        adv_images = fgsm_attack(images, epsilon, grad)

        # Evaluate on adversarial examples
        with torch.no_grad():
            adv_logits = model(adv_images)
            preds = adv_logits.argmax(dim=1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)

            # Collect a few examples for the plot (only first batch)
            if len(examples) < 5:
                for i in range(min(5 - len(examples), images.size(0))):
                    examples.append(
                        (
                            images[i].detach().cpu(),
                            adv_images[i].detach().cpu(),
                            preds[i].item(),
                            labels[i].item(),
                        )
                    )

    return correct / total, examples


def plot_robustness_curve(
    epsilons: list[float],
    accuracies: list[float],
    save_path: Path,
) -> None:
    """Plot test accuracy (%) vs FGSM perturbation magnitude and save to `save_path`."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epsilons, [a * 100 for a in accuracies], "o-", linewidth=2, color="#4C72B0")
    ax.set_xlabel("Perturbation magnitude ε", fontsize=13)
    ax.set_ylabel("Test accuracy (%)", fontsize=13)
    ax.set_title("FGSM Adversarial Robustness on MNIST", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 105)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    log.info("Saved robustness curve → %s", save_path)

    plt.show()

    plt.close(fig)


def plot_adversarial_examples(
    examples: list[tuple],
    epsilon: float,
    save_path: Path,
) -> None:
    """Plot a clean-vs-adversarial image grid (from `evaluate_robustness`'s `examples`
    output) at a given epsilon, with prediction correctness colour-coded, and save it."""
    n = len(examples)
    fig, axes = plt.subplots(2, n, figsize=(2.5 * n, 5))
    fig.suptitle(f"ε = {epsilon:.2f}  — clean (top) vs adversarial (bottom)", fontsize=13)

    for i, (clean, adv, pred, label) in enumerate(examples):
        axes[0, i].imshow(clean.squeeze(), cmap="gray")
        axes[0, i].set_title(f"GT: {label}", fontsize=10)
        axes[0, i].axis("off")

        axes[1, i].imshow(adv.squeeze(), cmap="gray")
        color = "green" if pred == label else "red"
        axes[1, i].set_title(f"Pred: {pred}", fontsize=10, color=color)
        axes[1, i].axis("off")

    plt.show()

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
