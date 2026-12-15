import numpy as np
import pytest
import torch


def test_rewards_to_go(mod):
    r = torch.tensor([1.0, 1.0, 1.0])
    out = mod.rewards_to_go(r, 0.5)
    assert torch.allclose(out, torch.tensor([1.75, 1.5, 1.0]))


def test_reinforce_loss_sign_and_detach(mod):
    logp = torch.tensor([-1.0, -2.0], requires_grad=True)
    G = torch.tensor([2.0, 0.0], requires_grad=True)
    loss = mod.reinforce_loss(logp, G, baseline=1.0)
    # -mean([-1*(2-1), -2*(0-1)]) = -mean([-1, 2]) = -0.5
    assert torch.isclose(loss, torch.tensor(-0.5))
    loss.backward()
    assert G.grad is None or torch.all(G.grad == 0)  # không truyền gradient qua returns
    # gradient tăng log-prob của hành động có advantage dương
    assert logp.grad[0] < 0 and logp.grad[1] > 0


def test_gae_special_cases(mod):
    torch.manual_seed(0)
    T, gamma = 6, 0.9
    r = torch.randn(T)
    v = torch.randn(T)
    nv = torch.cat([v[1:], torch.randn(1)])
    dones = torch.tensor([0, 0, 1, 0, 0, 0], dtype=torch.float32)
    # lam = 0  -> A_t = delta_t (TD error)
    adv0, _ = mod.compute_gae(r, v, nv, dones, gamma, lam=0.0)
    delta = r + gamma * nv * (1 - dones) - v
    assert torch.allclose(adv0, delta, atol=1e-6)
    # lam = 1  -> A_t = (lợi nhuận Monte Carlo có bootstrap ở cuối) - V(s_t), reset tại done
    adv1, ret1 = mod.compute_gae(r, v, nv, dones, gamma, lam=1.0)
    mc = torch.zeros(T)
    g = nv[-1]
    for t in reversed(range(T)):
        g = r[t] + gamma * g * (1 - dones[t])
        mc[t] = g
    assert torch.allclose(adv1, mc - v, atol=1e-5)
    assert torch.allclose(ret1, mc, atol=1e-5)


def test_ppo_clip_loss(mod):
    old = torch.zeros(4)
    new = torch.log(torch.tensor([1.5, 1.5, 0.5, 0.5]))
    A = torch.tensor([1.0, -1.0, 1.0, -1.0])
    # A>0, r=1.5 -> bị cắt ở 1.2 ; A<0, r=1.5 -> min(-1.5, -1.2) = -1.5
    # A>0, r=0.5 -> min(0.5, 0.8) = 0.5 ; A<0, r=0.5 -> min(-0.5, -0.8) = -0.8
    expected = -torch.tensor([1.2, -1.5, 0.5, -0.8]).mean()
    assert torch.isclose(mod.ppo_clip_loss(new, old, A, 0.2), expected)
    # tại r = 1 thì giống surrogate thường
    assert torch.isclose(mod.ppo_clip_loss(old, old, A, 0.2), -A.mean())


def test_ppo_clip_zero_grad_outside_region(mod):
    new = torch.log(torch.tensor([1.5])).requires_grad_()
    mod.ppo_clip_loss(new, torch.zeros(1), torch.tensor([1.0]), 0.2).backward()
    assert torch.allclose(new.grad, torch.zeros(1))  # đã vượt 1+eps với A>0: không đẩy thêm


@pytest.mark.slow
def test_ppo_solves_cartpole(mod):
    _, hist = mod.train_ppo(total_steps=100_000)
    assert np.mean(hist[-20:]) > 150
