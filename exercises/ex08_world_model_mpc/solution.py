"""Ex08: World model + MPC: học mô hình động lực rồi lập kế hoạch bằng CEM (L08).

Môi trường: chất điểm 2D có lực cản bậc hai, trạng thái s = (x, y, vx, vy), hành động a = lực (ax, ay) ∈ [-1, 1]^2.
Mục tiêu: tới điểm đích g. Đây là phiên bản thu nhỏ của PETS / PlaNet / TD-MPC:
    1) thu dữ liệu ngẫu nhiên  2) học f_theta(s, a) ≈ s' - s  3) MPC: tối ưu chuỗi hành động trong mô hình bằng CEM.

Chạy thử (~30 giây):  python solution.py
"""
import numpy as np
import torch
import torch.nn as nn

DT, DRAG = 0.1, 0.5


# ---------------------------------------------------------------------------
# Môi trường (có bản batch bằng torch để CEM dùng "mô hình thật" làm đối chứng)
# ---------------------------------------------------------------------------
def true_step(s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """(B, 4), (B, 2) -> (B, 4). Lực cản bậc hai làm động lực phi tuyến."""
    a = a.clamp(-1, 1)
    pos, vel = s[..., :2], s[..., 2:]
    acc = a - DRAG * vel * vel.norm(dim=-1, keepdim=True)
    vel = vel + DT * acc
    pos = pos + DT * vel
    return torch.cat([pos, vel], dim=-1)


class PointMassEnv:
    def __init__(self, goal=(1.5, -1.0), horizon: int = 60, seed: int = 0):
        self.goal = torch.tensor(goal, dtype=torch.float32)
        self.horizon = horizon
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.t = 0
        self.s = torch.tensor(np.r_[self.rng.uniform(-0.3, 0.3, 2), 0, 0], dtype=torch.float32)
        return self.s.clone()

    def step(self, a):
        self.s = true_step(self.s[None], torch.as_tensor(a, dtype=torch.float32)[None])[0]
        self.t += 1
        r = -float((self.s[:2] - self.goal).norm())
        return self.s.clone(), r, self.t >= self.horizon


def reward_fn(s: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    """Phần thưởng đã biết (như trong PETS): -khoảng cách tới đích. s: (..., 4)."""
    return -(s[..., :2] - goal).norm(dim=-1)


def collect_random_data(n_episodes: int = 200, T: int = 30, seed: int = 0):
    """Khởi tạo vị trí/vận tốc ngẫu nhiên rộng để phủ không gian, hành động ngẫu nhiên đều."""
    g = torch.Generator().manual_seed(seed)
    S, A, S2 = [], [], []
    s = torch.cat([torch.rand(n_episodes, 2, generator=g) * 5 - 2.5, torch.rand(n_episodes, 2, generator=g) * 3 - 1.5], -1)
    for _ in range(T):
        a = torch.rand(n_episodes, 2, generator=g) * 2 - 1
        s2 = true_step(s, a)
        S.append(s), A.append(a), S2.append(s2)
        s = s2
    return torch.cat(S), torch.cat(A), torch.cat(S2)


# ---------------------------------------------------------------------------
# Phần 1: Mô hình động lực học
# ---------------------------------------------------------------------------
class DynamicsModel(nn.Module):
    """Dự đoán độ thay đổi trạng thái Δs đã chuẩn hóa; tự lưu thống kê chuẩn hóa."""

    def __init__(self, s_dim: int = 4, a_dim: int = 2, hidden: int = 200):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(s_dim + a_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, s_dim))
        for name in ("s_mean", "s_std", "d_mean", "d_std"):
            self.register_buffer(name, torch.zeros(s_dim) if "mean" in name else torch.ones(s_dim))

    def set_normalizer(self, S, S2):
        D = S2 - S
        self.s_mean, self.s_std = S.mean(0), S.std(0) + 1e-6
        self.d_mean, self.d_std = D.mean(0), D.std(0) + 1e-6

    def forward(self, s, a):
        """Trả về Δs đã chuẩn hóa (dùng cho loss)."""
        return self.net(torch.cat([(s - self.s_mean) / self.s_std, a], dim=-1))

    def predict(self, s, a):
        """Trả về s' dự đoán (đơn vị thật)."""
        # BEGIN SOLUTION: s + (Δs chuẩn hóa) * d_std + d_mean
        return s + self.forward(s, a) * self.d_std + self.d_mean
        # END SOLUTION


def dynamics_loss(model: DynamicsModel, s, a, s2):
    """MSE giữa Δs dự đoán và Δs thật, cả hai trong không gian đã chuẩn hóa."""
    # BEGIN SOLUTION: target = ((s2 - s) - d_mean) / d_std
    target = ((s2 - s) - model.d_mean) / model.d_std
    return ((model(s, a) - target) ** 2).mean()
    # END SOLUTION


def train_dynamics(S, A, S2, epochs: int = 30, lr: float = 1e-3, seed: int = 0):
    torch.manual_seed(seed)
    model = DynamicsModel()
    model.set_normalizer(S, S2)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        perm = torch.randperm(len(S))
        for i in range(0, len(S), 256):
            idx = perm[i:i + 256]
            loss = dynamics_loss(model, S[idx], A[idx], S2[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def multistep_error(step_fn, s0, actions):
    """Cuộn mô hình k bước (open-loop) và so với động lực thật. actions: (k, B, 2).
    Trả về sai số vị trí trung bình tại từng bước (k,) để thấy lỗi tích lũy (compounding error)."""
    s_model, s_true, errs = s0.clone(), s0.clone(), []
    for a in actions:
        s_model, s_true = step_fn(s_model, a), true_step(s_true, a)
        errs.append((s_model[:, :2] - s_true[:, :2]).norm(dim=-1).mean().item())
    return np.array(errs)


# ---------------------------------------------------------------------------
# Phần 2: Lập kế hoạch bằng CEM (Cross-Entropy Method)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_sequences(step_fn, s0, action_seqs, goal):
    """action_seqs: (N, H, 2). Cuộn từ s0 qua step_fn, trả về tổng phần thưởng (N,)."""
    N, H, _ = action_seqs.shape
    s = s0.expand(N, -1)
    total = torch.zeros(N)
    # BEGIN SOLUTION: với mỗi bước h: s = step_fn(s, a_h); total += reward_fn(s, goal)
    for h in range(H):
        s = step_fn(s, action_seqs[:, h])
        total += reward_fn(s, goal)
    # END SOLUTION
    return total


@torch.no_grad()
def cem_plan(step_fn, s0, goal, H: int = 15, n_samples: int = 300, n_elite: int = 30, iters: int = 4,
             init_mean=None, generator=None):
    """Trả về chuỗi hành động tốt nhất theo CEM (H, 2).
    Lặp: lấy mẫu N chuỗi ~ N(mean, std) rồi kẹp vào [-1, 1]; chọn n_elite tốt nhất; cập nhật mean/std theo elites."""
    mean = torch.zeros(H, 2) if init_mean is None else init_mean.clone()
    std = torch.ones(H, 2) * 0.7
    # BEGIN SOLUTION: vòng iters
    for _ in range(iters):
        seqs = (mean + std * torch.randn(n_samples, H, 2, generator=generator)).clamp(-1, 1)
        scores = evaluate_sequences(step_fn, s0[None], seqs, goal)
        elites = seqs[scores.topk(n_elite).indices]
        mean, std = elites.mean(0), elites.std(0) + 1e-3
    # END SOLUTION
    return mean


def run_mpc(env: PointMassEnv, step_fn, H: int = 15, seed: int = 0):
    """MPC vòng kín: mỗi bước lập kế hoạch, thực thi hành động ĐẦU TIÊN, warm-start bằng kế hoạch dịch 1 bước.
    Trả về khoảng cách tới đích cuối episode."""
    g = torch.Generator().manual_seed(seed)
    s, done, plan = env.reset(), False, None
    while not done:
        init = None if plan is None else torch.cat([plan[1:], torch.zeros(1, 2)])
        plan = cem_plan(step_fn, s, env.goal, H=H, init_mean=init, generator=g)
        s, r, done = env.step(plan[0])
    return -r


def run_random(env: PointMassEnv, seed: int = 0):
    rng = np.random.default_rng(seed)
    s, done = env.reset(), False
    while not done:
        s, r, done = env.step(rng.uniform(-1, 1, 2))
    return -r


if __name__ == "__main__":
    S, A, S2 = collect_random_data()
    model = train_dynamics(S, A, S2)
    s0 = torch.zeros(64, 4)
    acts = torch.rand(20, 64, 2) * 2 - 1
    errs = multistep_error(model.predict, s0, acts)
    print("sai số vị trí open-loop tại bước 1/5/10/20:", np.round(errs[[0, 4, 9, 19]], 4))
    env = PointMassEnv()
    print(f"ngẫu nhiên          : khoảng cách cuối {run_random(env):.3f}")
    print(f"MPC + động lực thật : khoảng cách cuối {run_mpc(env, true_step):.3f}")
    print(f"MPC + world model   : khoảng cách cuối {run_mpc(env, model.predict):.3f}")
