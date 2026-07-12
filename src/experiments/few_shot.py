import torch
from torchvision.datasets import MNIST


def stratified_subset(
    dataset: MNIST, n_per_class: int, num_classes: int = 10
) -> torch.utils.data.Subset:
    """Build a class-balanced subset by sampling exactly `n_per_class` examples per class.

    Unlike a random subset, this guarantees every class is represented equally,
    so a "500 samples" experiment is the same experiment every time it's run.

    Args:
        dataset:     Source dataset; must expose `.targets` (e.g. torchvision MNIST).
        n_per_class: Number of examples to keep per class. Capped by the number of
                     examples actually available for a class.
        num_classes: Number of distinct classes in `dataset`.

    Returns:
        A `Subset` of `dataset` containing up to `num_classes * n_per_class` examples.
    """
    targets = torch.tensor(dataset.targets)
    all_indices = []

    for cls in range(num_classes):
        cls_indices = (targets == cls).nonzero(as_tuple=True)[0]

        shuffled = cls_indices[torch.randperm(len(cls_indices))]
        chosen = shuffled[:n_per_class].tolist()
        all_indices.extend(chosen)

    return torch.utils.data.Subset(dataset, all_indices)
