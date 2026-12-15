import numpy as np
import pytest
import torch


@pytest.fixture(scope="module")
def trained(mod):
    S, A, S2 = mod.collect_random_data(n_episodes=150)
    return mod.train_dynamics(S, A, S2, epochs=20)


def test_predict_and_loss_consistent(mod):
    S, A, S2 = mod.collect_random_data(n_episodes=20, T=10)
    model = mod.DynamicsModel()
    model.set_normalizer(S, S2)
    loss = mod.dynamics_loss(model, S, A, S2)
    assert loss.dim() == 0 and loss.requires_grad
    # predict phải đảo ngược đúng phép chuẩn hóa mà loss dùng
    with torch.no_grad():
        err_norm = ((model(S, A) - ((S2 - S) - model.d_mean) / model.d_std) ** 2).mean()
        assert torch.isclose(err_norm, loss.detach())
        pred = model.predict(S, A)
        manual = S + model(S, A) * model.d_std + model.d_mean
        assert torch.allclose(pred, manual)


def test_learned_model_accurate(mod, trained):
    errs = mod.multistep_error(trained.predict, torch.zeros(32, 4), torch.rand(10, 32, 2) * 2 - 1)
    assert errs[0] < 0.01 and errs[-1] < 0.05
    assert errs[-1] > errs[0]  # lỗi tích lũy theo số bước


def test_evaluate_sequences(mod):
    goal = torch.tensor([1.0, 0.0])
    s0 = torch.zeros(1, 4)
    seqs = torch.stack([torch.ones(5, 2) * torch.tensor([1.0, 0.0]), -torch.ones(5, 2) * torch.tensor([1.0, 0.0])])
    scores = mod.evaluate_sequences(mod.true_step, s0, seqs, goal)
    assert scores.shape == (2,) and scores[0] > scores[1]
    s = s0
    manual = 0.0
    for h in range(5):
        s = mod.true_step(s, seqs[:1, h])
        manual += mod.reward_fn(s, goal).item()
    assert np.isclose(scores[0].item(), manual, atol=1e-5)


def test_cem_moves_toward_goal(mod):
    g = torch.Generator().manual_seed(0)
    plan = mod.cem_plan(mod.true_step, torch.zeros(4), torch.tensor([2.0, -2.0]), generator=g)
    assert plan.shape == (15, 2)
    assert plan[:5, 0].mean() > 0.5 and plan[:5, 1].mean() < -0.5


def test_mpc_with_learned_model_reaches_goal(mod, trained):
    env = mod.PointMassEnv(horizon=40)
    assert mod.run_mpc(env, trained.predict) < 0.1
    assert mod.run_random(mod.PointMassEnv(horizon=40)) > 0.5
