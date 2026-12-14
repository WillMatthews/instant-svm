import numpy as np
import pytest
import torch

from experiments.v3_train import mixture_batch, ranking_loss


def test_mixture():
    rng = np.random.default_rng(42)
    bounds = (15, 55)
    rows = mixture_batch(rng, 80, bounds, (0.20, 0.55, 0.25), 100000)
    assert rows.min() == 0 and rows.max() == 79
    counts = np.histogram(rows, [0, *bounds, 80])[0]
    np.testing.assert_allclose(counts / len(rows), [0.2, 0.55, 0.25], atol=0.005)
    assert mixture_batch(rng, 80, bounds, (0, 0.75, 0.25)).min() >= 15
    with pytest.raises(ValueError):
        mixture_batch(rng, 80, (15, 15), (0.2, 0.55, 0.25))


def test_ranking():
    w = torch.tensor([[1.0, 0.0]], requires_grad=True)
    delta = torch.zeros_like(w)
    x = torch.tensor([[[1.0, 1.0], [2.0, 0.0], [0.0, 0.0], [-1.0, 1.0]]])
    loss = ranking_loss(w, delta, x)
    loss.backward()
    assert w.grad[0, 0] < 0
    assert loss < ranking_loss(w, delta, x.flip(1))
    torch.testing.assert_close(loss, ranking_loss(w, delta, x + 3))
