import math

import pytest
import torch


@pytest.fixture(scope="module")
def data(mod):
    return mod.make_bimodal_data()


def test_sinusoidal_embedding(mod):
    e = mod.sinusoidal_embedding(torch.tensor([0.0, 0.5]), 32)
    assert e.shape == (2, 32)
    assert torch.allclose(e[0, :16], torch.zeros(16)) and torch.allclose(e[0, 16:], torch.ones(16))
    assert torch.isclose(e[1, 0], torch.tensor(math.sin(500.0)), atol=1e-4)


def test_schedule(mod):
    s = mod.DDPMSchedule(K=50)
    assert s.betas.shape == (50,)
    assert torch.all(s.alpha_bars[1:] < s.alpha_bars[:-1])  # giảm dần
    assert s.alpha_bars[-1] < 0.01  # cuối chuỗi gần như nhiễu thuần
    assert torch.isclose(s.alpha_bars[0], 1 - s.betas[0])


def test_q_sample_statistics(mod):
    s = mod.DDPMSchedule(K=50)
    a0 = torch.full((20000, 1), 2.0)
    k = torch.full((20000,), 10)
    x = mod.q_sample(s, a0, k, torch.randn(20000, 1))
    abar = s.alpha_bars[10]
    assert abs(x.mean() - 2 * abar.sqrt()) < 0.03
    assert abs(x.var() - (1 - abar)) < 0.03


def test_losses_are_scalars_with_grad(mod, data):
    s, a = data
    model = mod.DenoiseMLP()
    l1 = mod.ddpm_loss(model, mod.DDPMSchedule(), s[:64], a[:64])
    l2 = mod.flow_matching_loss(model, s[:64], a[:64])
    for l in (l1, l2):
        assert l.dim() == 0 and l.requires_grad
    # mạng chưa học: dự đoán ≈ 0 nên ddpm loss ≈ E[eps^2] = 1
    assert 0.5 < l1.item() < 2.0


def test_flow_sample_exact_with_oracle_velocity(mod):
    # Nếu mạng trả về đúng vận tốc của đường thẳng tới đích c thì Euler cho kết quả chính xác.
    class Oracle(torch.nn.Module):
        def forward(self, obs, a, t):
            return (3.0 - a) / (1 - t[:, None]).clamp_min(1e-6)

    out = mod.flow_sample(Oracle(), torch.zeros(5, 1), n_steps=4)
    assert torch.allclose(out, torch.full((5, 1), 3.0), atol=1e-4)


def test_mse_collapses_but_generative_covers_both_modes(mod, data):
    s, a = data
    s_test = torch.linspace(-1, 1, 500)[:, None]
    g = torch.Generator().manual_seed(1)
    mse = mod.train_mse(s, a, steps=1000)
    with torch.no_grad():
        near, _ = mod.mode_coverage(s_test, mse(s_test))
    assert near < 0.2  # dự đoán trung bình, rơi vào giữa hai mode

    sched = mod.DDPMSchedule()
    ddpm = mod.train_generative("ddpm", s, a, steps=4000, sched=sched)
    near, upper = mod.mode_coverage(s_test, mod.ddpm_sample(ddpm, sched, s_test, g))
    assert near > 0.85 and 0.3 < upper < 0.7

    flow = mod.train_generative("flow", s, a, steps=4000)
    near, upper = mod.mode_coverage(s_test, mod.flow_sample(flow, s_test, 10, g))
    assert near > 0.85 and 0.3 < upper < 0.7
