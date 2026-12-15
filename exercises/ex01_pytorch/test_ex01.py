import math

import torch


def test_standardize(mod):
    x = torch.randn(500, 3) * torch.tensor([1.0, 5.0, 0.1]) + torch.tensor([2.0, -1.0, 7.0])
    z = mod.standardize(x)
    assert torch.allclose(z.mean(0), torch.zeros(3), atol=1e-5)
    assert torch.allclose(z.std(0, unbiased=False), torch.ones(3), atol=1e-4)


def test_pairwise(mod):
    a, b = torch.randn(5, 4), torch.randn(7, 4)
    d = mod.pairwise_sq_distances(a, b)
    assert d.shape == (5, 7)
    assert torch.allclose(d, torch.cdist(a, b) ** 2, atol=1e-4)


def test_rotation(mod):
    th = torch.tensor([0.0, math.pi / 2, 1.234])
    R = mod.rotation_2d(th)
    assert R.shape == (3, 2, 2)
    eye = torch.eye(2).expand(3, 2, 2)
    assert torch.allclose(R @ R.transpose(1, 2), eye, atol=1e-6)  # R^T R = I
    assert torch.allclose(torch.linalg.det(R), torch.ones(3), atol=1e-6)  # det = 1
    v = R[1] @ torch.tensor([1.0, 0.0])
    assert torch.allclose(v, torch.tensor([0.0, 1.0]), atol=1e-6)


def test_grads_match(mod):
    torch.manual_seed(0)
    X, y, w = torch.randn(50, 4), torch.randn(50), torch.randn(4)
    g1 = mod.linear_regression_grad_manual(X, y, w)
    g2 = mod.linear_regression_grad_autograd(X, y, w)
    assert torch.allclose(g1, g2, atol=1e-5)


def test_mlp_shapes(mod):
    m = mod.MLP(3, 16, 5)
    assert m(torch.randn(8, 3)).shape == (8, 5)
    assert sum(isinstance(l, torch.nn.Linear) for l in m.modules()) == 3


def test_train_spirals(mod):
    X, y = mod.make_spirals()
    acc = mod.train_classifier(mod.standardize(X), y)
    assert acc > 0.95


def test_swiglu(mod):
    torch.manual_seed(0)
    layer = mod.SwiGLU(8, 16)
    x = torch.randn(2, 3, 8)
    out = layer(x)
    ref = layer.w_out(torch.nn.functional.silu(layer.w_gate(x)) * layer.w_up(x))
    assert out.shape == x.shape and torch.allclose(out, ref)
