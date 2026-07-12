import logging
from dataclasses import dataclass, field
from pathlib import Path

import torch
import wandb
from omegaconf import DictConfig, ListConfig, OmegaConf
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from src.model import MNISTnet

log = logging.getLogger(__name__)

# MNIST normalisation statistics, shared with src/experiments/adversarial_fgsm.py
# (needed there to clamp perturbed images to the valid *normalised* pixel range).
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


@dataclass
class TrainerState:
    """Mutable training history, returned by `Trainer.fit` so callers can inspect
    results without reaching into the Trainer's internals."""

    best_acc: float = 0.0
    epoch: int = 0
    train_losses: list[float] = field(default_factory=list)
    test_accs: list[float] = field(default_factory=list)


class Trainer:
    """Owns model/optimizer/scheduler wiring and runs the train/eval loop.

    Configuration (model, optimizer, scheduler) is fixed at construction time;
    results accumulate in a separate `TrainerState`, returned by `fit()`.
    """

    def __init__(
        self, model: MNISTnet, device: torch.device, cfg: DictConfig | ListConfig, out_dir: Path
    ) -> None:
        self.device = device
        self.model = model.to(self.device)
        self.criterion = torch.nn.CrossEntropyLoss()
        self.output_dir = out_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=cfg.training.epochs
        )
        self.state = TrainerState()
        self.cfg = cfg

    def _train_one_epoch(self, loader: DataLoader) -> float:
        """Run one training epoch and return the mean loss over all batches."""
        self.model.train()
        total_loss = 0.0

        for step, (images, labels) in enumerate(loader, 1):
            images, labels = images.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            out = self.model(images)
            loss = self.criterion(out, labels)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()

            if step % self.cfg.training.log_every == 0:
                log.info(
                    "Epoch [%d] Step [%d/%d] loss=%.4f",
                    self.state.epoch,
                    step,
                    len(loader),
                    loss.item(),
                )

        self.scheduler.step()
        return total_loss / len(loader)

    @torch.no_grad()
    def _evaluate(self, loader: DataLoader) -> float:
        """Run evaluation and return accuracy as a fraction in [0, 1] (not a percentage)."""
        self.model.eval()
        correct = 0
        total = 0

        for step, (images, labels) in enumerate(loader, 1):
            images, labels = images.to(self.device), labels.to(self.device)

            out = self.model(images)

            preds = out.argmax(dim=1)
            correct += preds.eq(labels).sum().item()
            total += out.size(0)

        return correct / total

    def _save_checkpoint(self, filename: str) -> None:
        """Persist model weights + optimiser state."""
        ckpt_path = self.output_dir / filename
        torch.save(
            {
                "epoch": self.state.epoch,
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "best_acc": self.state.best_acc,
                "cfg": OmegaConf.to_container(self.cfg),
            },
            ckpt_path,
        )
        log.info("Checkpoint saved → %s", ckpt_path)

    def fit(self, train_loader: DataLoader, test_loader: DataLoader) -> TrainerState:
        """Run the full training schedule, evaluating and checkpointing every epoch.

        Returns:
            The `TrainerState` accumulated over training, for plotting/inspection.
        """
        for epoch in tqdm(range(1, self.cfg.training.epochs + 1), desc="Epochs", unit="epoch"):
            self.state.epoch = epoch

            loss = self._train_one_epoch(train_loader)
            acc = self._evaluate(test_loader)

            self.state.train_losses.append(loss)
            self.state.test_accs.append(acc)

            if acc > self.state.best_acc:
                self.state.best_acc = acc
                self._save_checkpoint("best.pth")

            if self.cfg.wandb.enabled and wandb.run is not None:
                wandb.log({"train/loss": loss, "eval/accuracy": acc}, step=epoch)

        return self.state


def build_dataloaders(
    data_dir: str | Path, batch_size: int, num_workers: int = 4, pin_memory: bool = False
) -> tuple[DataLoader, DataLoader]:
    """Download (if needed) and return train/test DataLoaders.

    Args:
        data_dir:    Root directory for the MNIST dataset.
        batch_size:  Mini-batch size.
        num_workers: Parallel data-loading workers.
        pin_memory:  Whether to pin memory for faster GPU transfer.

    Returns:
        (train_loader, test_loader)
    """
    # Normalise to zero mean / unit variance (MNIST statistics)
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
        ]
    )

    train_ds = datasets.MNIST(data_dir, train=True, transform=transform, download=True)
    test_ds = datasets.MNIST(data_dir, train=False, transform=transform, download=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    log.info("Dataset sizes — train: %d  test: %d", len(train_ds), len(test_ds))
    return train_loader, test_loader
