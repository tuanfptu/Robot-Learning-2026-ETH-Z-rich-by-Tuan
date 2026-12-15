"""Ex03: Imitation Learning: Behavior Cloning, sai số tích lũy, DAgger (L03, homework 3 ETH).

Môi trường giữ làn đường (lane keeping) đơn giản:
    quan sát o = (y, theta, kappa): lệch ngang, lệch hướng, độ cong đường
    hành động a = góc lái u trong [-2, 2]
    động lực:  y' = y + v dt sin(theta);  theta' = theta + dt (u - v kappa) + nhiễu
    thất bại nếu |y| > 1 (ra khỏi làn).
Chuyên gia là bộ điều khiển phản hồi: u* = v kappa - k1 y - k2 theta.

Demo chuyên gia được thu KHÔNG nhiễu, xuất phát đúng giữa làn: dữ liệu chỉ phủ
một "sợi chỉ" quanh y = theta = 0. Lúc chạy có nhiễu → BC gặp trạng thái lạ → trôi.
Chạy thử:  python solution.py
"""
import numpy as np
import torch
import torch.nn as nn

V, DT, T = 1.0, 0.05, 300
K1, K2 = 4.0, 4.0


class LaneEnv:
    def __init__(self, noise: float = 0.0, seed: int = 0):
        self.noise = noise
        self.rng = np.random.default_rng(seed)

    def reset(self, y0: float = 0.0, th0: float = 0.0):
        self.t = 0
        self.phase = self.rng.uniform(0, 2 * np.pi)
        self.y, self.th = y0, th0
        return self._obs()

    def _kappa(self):
        return 0.8 * np.sin(0.05 * self.t + self.phase)

    def _obs(self):
        return np.array([self.y, self.th, self._kappa()], dtype=np.float32)

    def step(self, u: float):
        u = float(np.clip(u, -2.0, 2.0))
        kappa = self._kappa()
        self.y += V * DT * np.sin(self.th)
        self.th += DT * (u - V * kappa) + self.noise * self.rng.standard_normal()
        self.t += 1
        failed = abs(self.y) > 1.0
        done = failed or self.t >= T
        return self._obs(), failed, done


def expert(obs) -> float:
    y, th, kappa = obs
    return V * kappa - K1 * y - K2 * th


def rollout(env: LaneEnv, policy, y0: float = 0.0, th0: float = 0.0):
    """Chạy một episode. Trả về (danh sách quan sát, thành công?)."""
    obs, done, failed, traj = env.reset(y0, th0), False, False, []
    while not done:
        traj.append(obs)
        obs, failed, done = env.step(policy(obs))
    return np.array(traj), not failed


def collect_expert_demos(n_demos: int, seed: int = 0):
    """Demo sạch: không nhiễu, xuất phát giữa làn. Trả về (obs (N,3), act (N,1))."""
    env = LaneEnv(noise=0.0, seed=seed)
    obs = np.concatenate([rollout(env, expert)[0] for _ in range(n_demos)])
    acts = np.array([[expert(o)] for o in obs], dtype=np.float32)
    return obs.astype(np.float32), acts


class Policy(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x)

    def act(self, obs) -> float:
        with torch.no_grad():
            return float(self(torch.as_tensor(obs, dtype=torch.float32)[None])[0, 0])


def train_bc(obs, acts, epochs: int = 300, lr: float = 3e-3, seed: int = 0, policy=None) -> Policy:
    """Behavior Cloning: hồi quy MSE từ quan sát sang hành động (minibatch 256, Adam)."""
    torch.manual_seed(seed)
    policy = policy or Policy()
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    X, Y = torch.as_tensor(obs), torch.as_tensor(acts)
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 256):
            idx = perm[i:i + 256]
            # BEGIN SOLUTION: loss = MSE(policy(X[idx]), Y[idx]); zero_grad, backward, step
            loss = ((policy(X[idx]) - Y[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            # END SOLUTION
    return policy


def success_rate(policy_fn, n: int = 30, noise: float = 0.03, seed: int = 123) -> float:
    """Đánh giá có nhiễu và lệch ban đầu ngẫu nhiên."""
    env = LaneEnv(noise=noise, seed=seed)
    rng = np.random.default_rng(seed)
    wins = [rollout(env, policy_fn, rng.uniform(-0.3, 0.3), rng.uniform(-0.2, 0.2))[1] for _ in range(n)]
    return float(np.mean(wins))


def dagger(n_init_demos: int = 3, iterations: int = 6, rollouts_per_iter: int = 5,
           noise: float = 0.03, seed: int = 0):
    """DAgger (Ross et al. 2011).

    D <- demo chuyên gia; lặp: huấn luyện BC trên D; chạy policy học được (có nhiễu, lệch đầu
    ngẫu nhiên) để thu quan sát; chuyên gia gán nhãn expert(o); gộp vào D.
    Trả về (policy cuối, danh sách tỉ lệ thành công sau mỗi vòng).
    """
    obs, acts = collect_expert_demos(n_init_demos, seed)
    env = LaneEnv(noise=noise, seed=seed + 1)
    rng = np.random.default_rng(seed + 2)
    history = []
    policy = None
    for it in range(iterations):
        policy = train_bc(obs, acts, epochs=150, seed=seed + it)
        history.append(success_rate(policy.act, noise=noise))
        # BEGIN SOLUTION: chạy policy.act từ lệch ban đầu ngẫu nhiên, gán nhãn bằng expert, nối vào obs/acts
        new_obs = [rollout(env, policy.act, rng.uniform(-0.3, 0.3), rng.uniform(-0.2, 0.2))[0]
                   for _ in range(rollouts_per_iter)]
        new_obs = np.concatenate(new_obs).astype(np.float32)
        new_acts = np.array([[expert(o)] for o in new_obs], dtype=np.float32)
        obs = np.concatenate([obs, new_obs])
        acts = np.concatenate([acts, new_acts])
        # END SOLUTION
    policy = train_bc(obs, acts, epochs=150, seed=seed + iterations)
    history.append(success_rate(policy.act, noise=noise))
    return policy, history


# ---------------------------------------------------------------------------
# Phần phụ: thất bại đa mode của MSE (mở đầu cho ex06)
# ---------------------------------------------------------------------------
def bimodal_dataset(n: int = 2000, seed: int = 0):
    """Vật cản ở giữa: một nửa demo vòng TRÁI (a = -1), nửa vòng PHẢI (a = +1), cùng quan sát."""
    rng = np.random.default_rng(seed)
    obs = rng.uniform(-1, 1, size=(n, 1)).astype(np.float32)
    acts = (rng.choice([-1.0, 1.0], size=(n, 1)) + 0.05 * rng.standard_normal((n, 1))).astype(np.float32)
    return obs, acts


def mse_prediction_on_bimodal() -> float:
    """Huấn luyện hồi quy MSE trên dữ liệu hai mode, trả về |dự đoán| trung bình (≈ 0 = đâm vào vật cản)."""
    obs, acts = bimodal_dataset()
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    X, Y = torch.as_tensor(obs), torch.as_tensor(acts)
    for _ in range(300):
        loss = ((net(X) - Y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return float(net(X).abs().mean())


if __name__ == "__main__":
    print("Chuyên gia:", success_rate(expert))
    obs, acts = collect_expert_demos(3)
    bc = train_bc(obs, acts)
    print(f"BC trên {len(obs)} mẫu demo sạch: {success_rate(bc.act):.2f}")
    _, hist = dagger()
    print("DAgger theo vòng:", [f"{h:.2f}" for h in hist])
    print(f"MSE trên dữ liệu hai mode dự đoán |a| ≈ {mse_prediction_on_bimodal():.2f} (dữ liệu có |a| ≈ 1)")
