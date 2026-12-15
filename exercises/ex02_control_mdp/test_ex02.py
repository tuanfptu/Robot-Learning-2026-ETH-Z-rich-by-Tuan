import numpy as np
import pytest


def test_fk_known_poses(mod):
    assert np.allclose(mod.fk([0, 0]), [1.8, 0.0])
    assert np.allclose(mod.fk([np.pi / 2, 0]), [0.0, 1.8], atol=1e-9)
    assert np.allclose(mod.fk([0, np.pi / 2]), [1.0, 0.8], atol=1e-9)


def test_jacobian_matches_finite_difference(mod):
    rng = np.random.default_rng(0)
    for _ in range(5):
        q = rng.uniform(-np.pi, np.pi, 2)
        J = mod.jacobian(q)
        eps = 1e-6
        num = np.stack([(mod.fk(q + eps * np.eye(2)[i]) - mod.fk(q - eps * np.eye(2)[i])) / (2 * eps)
                        for i in range(2)], axis=1)
        assert np.allclose(J, num, atol=1e-5)


def test_ik_reaches_targets(mod):
    rng = np.random.default_rng(1)
    for _ in range(10):
        # tránh cấu hình gập sát (q2 ~ ±pi) và duỗi thẳng (q2 ~ 0) gần điểm kỳ dị
        q_true = np.array([rng.uniform(-2.5, 2.5), rng.choice([-1, 1]) * rng.uniform(0.4, 2.3)])
        target = mod.fk(q_true)
        q, iters, err = mod.ik_dls(target, [0.2, 0.4])
        assert err < 1e-3
        assert np.allclose(mod.fk(q), target, atol=1e-3)


def test_quintic_boundary_conditions(mod):
    f = mod.quintic_time_scaling
    assert np.isclose(f(0.0), 0) and np.isclose(f(1.0), 1)
    h = 1e-5
    for s in (0.0 + h, 1.0 - h):
        assert abs((f(s + h) - f(s - h)) / (2 * h)) < 1e-3  # vận tốc ~ 0 ở hai đầu


def test_quintic_smoother_than_linear(mod):
    qs = mod.quintic_trajectory([0, 0], [1, -1], duration=1.0, freq=100)
    ql = mod.linear_trajectory([0, 0], [1, -1], duration=1.0, freq=100)
    assert qs.shape == (101, 2)
    assert np.allclose(qs[0], [0, 0]) and np.allclose(qs[-1], [1, -1])
    acc_q = np.abs(np.diff(qs, 2, axis=0)).max()
    vel_l = np.diff(ql, axis=0)
    # LERP nhảy vận tốc từ 0 lên max ngay bước đầu; quintic bắt đầu với vận tốc gần 0
    assert np.abs(np.diff(qs, axis=0)[0]).max() < 0.01 * np.abs(vel_l[0]).max() + 1e-12
    assert acc_q < 1e-3


def test_pid_integral_removes_steady_state_error(mod):
    q_p = mod.simulate_joint(mod.PID(20, 0, 1, 1e-3), 1.0, steps=4000)
    q_pid = mod.simulate_joint(mod.PID(20, 40, 1, 1e-3), 1.0, steps=4000)
    assert abs(q_p[-1] - 1.0) > 0.015          # chỉ P: còn sai số do trọng lực (0.5/20)
    assert abs(q_pid[-1] - 1.0) < 0.005        # thêm I: triệt tiêu


def test_pid_first_step_no_derivative(mod):
    c = mod.PID(2.0, 0.0, 5.0, 0.1)
    assert np.isclose(c.step(1.0), 2.0)
    assert np.isclose(c.step(1.0), 2.0)  # sai số không đổi -> D = 0


def test_returns(mod):
    r = [1.0, 0.0, 2.0]
    assert np.isclose(mod.discounted_return(r, 0.5), 1 + 0 + 2 * 0.25)
    assert np.allclose(mod.rewards_to_go(r, 0.5), [1.5, 1.0, 2.0])


def test_traj_logprob_and_reward(mod):
    lp = mod.trajectory_log_prob(np.log(0.5), np.log([0.2, 0.4]), np.log([1.0, 0.5]))
    assert np.isclose(lp, np.log(0.5 * 0.2 * 0.4 * 1.0 * 0.5))
    assert np.isclose(mod.reach_reward([0, 0], [3, 4], [1, 1], 0.1), -5.2)
