import torch
from torchvision.datasets import MNIST


def stratified_subset(
    dataset: MNIST, num_classes: int = 10, n_per_class: int = 500
) -> torch.utils.data.Subset:
    targets = torch.tensor(dataset.targets)
    all_indicis = []

    for cls in range(num_classes):
        cls_indices = (targets == cls).nonzero(as_tuple=True)[0]

        shuffled = cls_indices[torch.randperm(len(cls_indices))]
        chosen = shuffled[:n_per_class].tolist()
        all_indicis.extend(chosen)

    return torch.utils.data.Subset(dataset, all_indicis)
