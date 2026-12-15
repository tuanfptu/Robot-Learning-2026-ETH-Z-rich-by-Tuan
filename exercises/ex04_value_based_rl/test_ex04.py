import numpy as np
import pytest
import torch


@pytest.fixture(scope="module")
def env(mod):
    return mod.CliffWalking()


def test_value_iteration_optimal(mod, env):
    V, pi = mod.value_iteration(env, gamma=1.0)
    assert np.isclose(V[env.start], -13.0)  # đường ngắn nhất 13 bước, mỗi bước -1
    assert len(mod.greedy_path(env, pi)) - 1 == 13


def test_policy_iteration_matches_vi(mod, env):
    V1, _ = mod.value_iteration(env, gamma=0.9)
    V2, pi2, iters = mod.policy_iteration(env, gamma=0.9)
    assert np.allclose(V1, V2, atol=1e-5)
    assert iters < 50


def test_policy_evaluation_simple(mod, env):
    # policy "luôn đi lên": từ start không bao giờ tới đích, V = sum gamma^t (-1) = -1/(1-gamma)
    V = mod.policy_evaluation(env, np.zeros(env.n_states, dtype=int), gamma=0.5)
    assert np.isclose(V[env.start], -2.0, atol=1e-5)


def test_q_learning_vs_sarsa(mod, env):
    Qq, rq = mod.td_learning(env, "q_learning", episodes=500, seed=0)
    Qs, rs = mod.td_learning(env, "sarsa", episodes=500, seed=0)
    path_q = mod.greedy_path(env, Qq.argmax(1))
    path_s = mod.greedy_path(env, Qs.argmax(1))
    assert path_q[-1] == env.goal and path_s[-1] == env.goal
    assert len(path_q) - 1 == 13, "Q-learning học đường tối ưu sát vực"
    assert len(path_s) - 1 > 13, "SARSA học đường an toàn xa vực"
    assert rs[-100:].mean() > rq[-100:].mean(), "khi còn khám phá, SARSA ít rơi vực hơn"


def test_replay_buffer(mod):
    buf = mod.ReplayBuffer(100)
    for i in range(150):
        buf.add(np.full(4, i, np.float32), i % 2, 1.0, np.zeros(4, np.float32), 0.0)
    assert len(buf) == 100
    s, a, r, s2, d = buf.sample(32)
    assert s.shape == (32, 4) and s2.shape == (32, 4)
    assert a.dtype == torch.long and a.shape == (32,)
    assert r.shape == (32,) and d.shape == (32,)
    assert s.min() >= 50  # 50 phần tử cũ nhất đã bị đẩy ra


class _Fixed(torch.nn.Module):
    def __init__(self, table):
        super().__init__()
        self.table = torch.tensor(table, dtype=torch.float32)

    def forward(self, x):
        return self.table[: x.shape[0]]


def test_dqn_targets_double_vs_vanilla(mod):
    online = _Fixed([[1.0, 5.0], [3.0, 0.0]])
    target = _Fixed([[2.0, 4.0], [10.0, 7.0]])
    r = torch.tensor([1.0, 1.0])
    s2 = torch.zeros(2, 4)
    done = torch.tensor([0.0, 1.0])
    y_v = mod.dqn_targets(online, target, r, s2, done, gamma=0.5, double=False)
    y_d = mod.dqn_targets(online, target, r, s2, done, gamma=0.5, double=True)
    assert torch.allclose(y_v, torch.tensor([1 + 0.5 * 4.0, 1.0]))
    assert torch.allclose(y_d, torch.tensor([1 + 0.5 * 4.0, 1.0]))
    online2 = _Fixed([[9.0, 0.0], [0.0, 0.0]])  # online chọn a=0, target đánh giá 2.0
    y_d2 = mod.dqn_targets(online2, target, r, s2, torch.zeros(2), gamma=0.5, double=True)
    assert torch.isclose(y_d2[0], torch.tensor(1 + 0.5 * 2.0))


def test_dqn_loss_has_no_grad_through_target(mod):
    torch.manual_seed(0)
    q, qt = mod.QNetwork(4, 2), mod.QNetwork(4, 2)
    batch = (torch.randn(8, 4), torch.randint(0, 2, (8,)), torch.randn(8), torch.randn(8, 4), torch.zeros(8))
    loss = mod.dqn_loss(q, qt, batch)
    loss.backward()
    assert all(p.grad is None for p in qt.parameters())
    assert any(p.grad is not None for p in q.parameters())


@pytest.mark.slow
def test_dqn_cartpole(mod):
    _, ret = mod.train_dqn(total_steps=40_000)
    assert ret > 150
