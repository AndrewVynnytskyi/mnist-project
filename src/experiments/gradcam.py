import torch
from numpy import ndarray
from torch import nn


def generate_integrated_gradients(
    model: nn.Module,
    test_image: torch.Tensor,
    target_class: int,
    device: torch.device,
    steps: int = 50,
) -> ndarray:
    """
    Compute Integrated Gradients attribution for one image.

    Args:
        model: trained MNIST model.
        test_image: shape (1, 28, 28)
        target_class: digit to explain.
        device: cpu/cuda/mps.
        steps: number of interpolation steps.

    Returns:
        heatmap: numpy array (28, 28)
    """

    model.eval()

    image = test_image.unsqueeze(0).to(device)

    # Black image as baseline
    baseline = torch.zeros_like(image)

    accumulated_gradients = torch.zeros_like(image)

    for alpha in torch.linspace(0, 1, steps, device=device):
        interpolated = baseline + alpha * (image - baseline)
        interpolated.requires_grad_(True)

        logits = model(interpolated)
        score = logits[0, target_class]

        model.zero_grad()
        score.backward()

        accumulated_gradients += interpolated.grad.detach()

    average_gradients = accumulated_gradients / steps

    integrated_gradients = (image - baseline) * average_gradients

    heatmap = integrated_gradients.abs().squeeze().cpu().numpy()

    heatmap -= heatmap.min()

    if heatmap.max() > 0:
        heatmap /= heatmap.max()

    return heatmap
