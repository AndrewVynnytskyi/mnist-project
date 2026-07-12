import torch

from src.model import MNISTnet


def test_forward_shape() -> None:
    model = MNISTnet()
    out = model(torch.randn(4, 1, 28, 28))
    assert out.shape == (4, 10)


def test_forward_shape_batch_size_one() -> None:
    # BatchNorm1d requires eval() mode for a batch of size 1 (can't compute
    # batch statistics from a single sample in train mode).
    model = MNISTnet().eval()
    out = model(torch.randn(1, 1, 28, 28))
    assert out.shape == (1, 10)


def test_parameter_count() -> None:
    model = MNISTnet(hidden_layer=500)
    n_params = sum(p.numel() for p in model.parameters())
    # 784*500 + 500 (fc1 + bias) + 500*2 (BN weight+bias) + 500*10 + 10 (fc2 + bias)
    expected = (784 * 500 + 500) + (500 * 2) + (500 * 10 + 10)
    assert n_params == expected


def test_get_embeddings_shape_and_normalisation() -> None:
    model = MNISTnet(hidden_layer=500).eval()
    embeddings = model.get_embeddings(torch.randn(4, 1, 28, 28))
    assert embeddings.shape == (4, 500)
    norms = embeddings.norm(dim=1)
    assert torch.allclose(norms, torch.ones(4), atol=1e-5)
