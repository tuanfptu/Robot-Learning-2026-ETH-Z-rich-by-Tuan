import numpy as np
import pytest
import torch


@pytest.fixture(scope="module")
def tok(mod):
    return mod.WordTokenizer(mod.ALL_TEXTS)


@pytest.fixture(scope="module")
def bc_model(mod, tok):
    texts, obs, acts = mod.collect_demos(100)
    return mod.train_bc(tok, texts, obs, acts, steps=800)


def test_tokenizer(mod, tok):
    ids = tok.encode(["đi tới khối đỏ", "từ_lạ khối"], max_len=5)
    assert ids.shape == (2, 5) and ids.dtype == torch.long
    assert ids[0, :4].tolist() == [tok.vocab[w] for w in "đi tới khối đỏ".split()] and ids[0, 4] == 0
    assert ids[1, 0] == 1 and ids[1, 1] == tok.vocab["khối"] and ids[1, 2:].tolist() == [0, 0, 0]
    long = tok.encode([" ".join(["khối"] * 20)], max_len=8)
    assert long.shape == (1, 8) and torch.all(long != 0)


def test_language_embedding_ignores_padding(mod, tok):
    torch.manual_seed(0)
    model = mod.TinyVLA(len(tok.vocab))
    a = tok.encode(["đi tới khối đỏ"], max_len=4)
    b = tok.encode(["đi tới khối đỏ"], max_len=10)
    assert torch.allclose(model.language(a), model.language(b), atol=1e-6)
    manual = model.emb(a[0]).mean(0)
    assert torch.allclose(model.language(a)[0], manual, atol=1e-6)
    assert model(b, torch.zeros(1, 8)).shape == (1, len(mod.ACTIONS))


def test_bc_learns_language_grounding(mod, tok, bc_model):
    assert mod.success_rate(bc_model, tok) > 0.4  # ngẫu nhiên chỉ ~0.05


def test_best_of_n_scales(mod, tok, bc_model):
    env, g = mod.BlockWorld(7), torch.Generator().manual_seed(0)
    tasks = env.sample_tasks(60)
    s1 = np.mean([mod.best_of_n(bc_model, tok, env, t, 1, generator=g) for t in tasks])
    s8 = np.mean([mod.best_of_n(bc_model, tok, env, t, 8, generator=g) for t in tasks])
    assert s8 > s1 + 0.1


def test_group_advantages(mod):
    A = mod.group_advantages(torch.tensor([1.0, 0.0, 0.0, 1.0]))
    assert torch.allclose(A, torch.tensor([1.0, -1.0, -1.0, 1.0]), atol=1e-4)
    assert torch.allclose(mod.group_advantages(torch.ones(5)), torch.zeros(5))
    A = mod.group_advantages(torch.tensor([3.0, 1.0, 2.0]))
    assert abs(A.mean()) < 1e-6 and A[0] > A[2] > A[1]


def test_grpo_loss(mod):
    lp1 = torch.tensor([-1.0, -3.0], requires_grad=True)
    lp2 = torch.tensor([-2.0], requires_grad=True)
    A = torch.tensor([1.0, -1.0])
    loss = mod.grpo_loss([lp1, lp2], A)
    # -mean(1 * mean(-1,-3), -1 * (-2)) = -mean(-2, 2) = 0
    assert torch.isclose(loss, torch.tensor(0.0))
    loss.backward()
    assert torch.all(lp1.grad < 0) and torch.all(lp2.grad > 0)  # giảm loss = tăng logp của quỹ đạo tốt
    assert torch.allclose(lp1.grad, torch.tensor([-0.25, -0.25]))


@pytest.mark.slow
def test_grpo_improves_policy(mod, tok):
    texts, obs, acts = mod.collect_demos(100)
    model = mod.train_bc(tok, texts, obs, acts, steps=800)
    before = mod.success_rate(model, tok, greedy=False)
    mod.train_grpo(model, tok)
    assert mod.success_rate(model, tok, greedy=False) > before + 0.05
