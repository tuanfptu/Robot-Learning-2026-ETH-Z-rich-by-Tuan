"""Ex06: Policy sinh (generative policy): MSE vs DDPM (diffusion) vs Flow Matching (L06).

Bài toán: cho quan sát s ~ U(-1, 1), chuyên gia chọn MỘT trong hai hành động
    a = 0.5 s + 0.7   hoặc   a = 0.5 s - 0.7   (xác suất 50/50, nhiễu nhỏ)
giống tình huống "vòng qua chướng ngại vật bên trái hay bên phải" trong bài giảng.
- Hồi quy MSE học ra trung bình (≈ 0.5 s): hành động đâm thẳng vào chướng ngại vật.
- Diffusion / flow matching học cả phân phối và lấy mẫu ra một trong hai mode.

Chạy thử (~30 giây):  python solution.py
"""
import math

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Dữ liệu
# ---------------------------------------------------------------------------
MODE_OFFSET = 0.7


def make_bimodal_data(n: int = 4000, noise: float = 0.03, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    s = torch.rand(n, 1, generator=g) * 2 - 1
    sign = torch.randint(0, 2, (n, 1), generator=g).float() * 2 - 1
    a = 0.5 * s + MODE_OFFSET * sign + noise * torch.randn(n, 1, generator=g)
    return s, a


def mode_coverage(s: torch.Tensor, a: torch.Tensor, tol: float = 0.2):
    """Trả về (tỉ lệ mẫu nằm gần một mode, tỉ lệ mẫu thuộc mode trên)."""
    d = a - 0.5 * s
    near = (torch.abs(d.abs() - MODE_OFFSET) < tol).float().mean().item()
    upper = (d > 0).float().mean().item()
    return near, upper


# ---------------------------------------------------------------------------
# Mạng: MLP nhận (obs, a_t, t) -> vector cùng chiều hành động
# ---------------------------------------------------------------------------
def sinusoidal_embedding(t: torch.Tensor, dim: int = 32) -> torch.Tensor:
    """Nhúng t (B,) liên tục trong [0, 1] thành (B, dim) bằng sin/cos ở nhiều tần số
    (giống positional encoding của Transformer). Tần số: exp(-ln(1000) * k / (dim/2)) * 1000, k=0..dim/2-1."""
    half = dim // 2
    # BEGIN SOLUTION: freqs (half,), args = t[:,None] * freqs[None]; nối [sin, cos]
    freqs = 1000.0 * torch.exp(-math.log(1000.0) * torch.arange(half, dtype=torch.float32) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    # END SOLUTION


class DenoiseMLP(nn.Module):
    def __init__(self, obs_dim: int = 1, act_dim: int = 1, hidden: int = 128, t_dim: int = 32):
        super().__init__()
        self.t_dim = t_dim
        self.net = nn.Sequential(nn.Linear(obs_dim + act_dim + t_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, act_dim))

    def forward(self, obs, a_t, t):
        return self.net(torch.cat([obs, a_t, sinusoidal_embedding(t, self.t_dim)], dim=-1))


# ---------------------------------------------------------------------------
# Phần 1: Hồi quy MSE (baseline)
# ---------------------------------------------------------------------------
def train_mse(s, a, steps: int = 2000, lr: float = 1e-3, seed: int = 0):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(1, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(steps):
        idx = torch.randint(0, len(s), (256,))
        loss = ((net(s[idx]) - a[idx]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


# ---------------------------------------------------------------------------
# Phần 2: DDPM
# ---------------------------------------------------------------------------
class DDPMSchedule:
    """Lịch nhiễu tuyến tính: beta_k từ beta_start đến beta_end, k = 0..K-1."""

    def __init__(self, K: int = 50, beta_start: float = 1e-4, beta_end: float = 0.2):
        self.K = K
        # BEGIN SOLUTION: betas (linspace), alphas = 1 - betas, alpha_bars = tích lũy của alphas
        self.betas = torch.linspace(beta_start, beta_end, K)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        # END SOLUTION


def q_sample(sched: DDPMSchedule, a0, k, eps):
    """Quá trình thuận dạng đóng: a_k = sqrt(abar_k) a0 + sqrt(1 - abar_k) eps.  k: (B,) chỉ số nguyên."""
    # BEGIN SOLUTION: lấy abar = sched.alpha_bars[k][:, None]
    abar = sched.alpha_bars[k][:, None]
    return abar.sqrt() * a0 + (1 - abar).sqrt() * eps
    # END SOLUTION


def ddpm_loss(model, sched: DDPMSchedule, obs, a0):
    """Bốc k ngẫu nhiên, thêm nhiễu, bắt mạng dự đoán eps. Thời gian đưa vào mạng: k / K."""
    B = len(a0)
    k = torch.randint(0, sched.K, (B,))
    eps = torch.randn_like(a0)
    # BEGIN SOLUTION: a_k = q_sample(...); MSE giữa model(obs, a_k, k/K) và eps
    a_k = q_sample(sched, a0, k, eps)
    return ((model(obs, a_k, k.float() / sched.K) - eps) ** 2).mean()
    # END SOLUTION


@torch.no_grad()
def ddpm_sample(model, sched: DDPMSchedule, obs, generator=None):
    """Lấy mẫu ngược k = K-1..0:
        a_{k-1} = 1/sqrt(alpha_k) * (a_k - beta_k / sqrt(1 - abar_k) * eps_hat) + sigma_k z,
        sigma_k = sqrt(beta_k), và không thêm nhiễu ở bước cuối (k = 0)."""
    a = torch.randn(len(obs), 1, generator=generator)
    for k in reversed(range(sched.K)):
        kk = torch.full((len(obs),), k)
        eps_hat = model(obs, a, kk.float() / sched.K)
        # BEGIN SOLUTION: công thức trên
        alpha, beta, abar = sched.alphas[k], sched.betas[k], sched.alpha_bars[k]
        a = (a - beta / (1 - abar).sqrt() * eps_hat) / alpha.sqrt()
        if k > 0:
            a = a + beta.sqrt() * torch.randn(a.shape, generator=generator)
        # END SOLUTION
    return a


# ---------------------------------------------------------------------------
# Phần 3: Flow matching (rectified flow)
# ---------------------------------------------------------------------------
def flow_matching_loss(model, obs, a1):
    """Đường thẳng giữa nhiễu a0 ~ N(0, I) (t=0) và dữ liệu a1 (t=1):
        a_t = (1 - t) a0 + t a1,   vận tốc mục tiêu u = a1 - a0.
    Mạng dự đoán vận tốc v(obs, a_t, t); loss = MSE(v, u)."""
    t = torch.rand(len(a1))
    a0 = torch.randn_like(a1)
    # BEGIN SOLUTION: nội suy, vận tốc mục tiêu, MSE
    a_t = (1 - t[:, None]) * a0 + t[:, None] * a1
    return ((model(obs, a_t, t) - (a1 - a0)) ** 2).mean()
    # END SOLUTION


@torch.no_grad()
def flow_sample(model, obs, n_steps: int = 10, generator=None):
    """Tích phân Euler từ t=0 (nhiễu) tới t=1:  a <- a + dt * v(obs, a, t)."""
    a = torch.randn(len(obs), 1, generator=generator)
    dt = 1.0 / n_steps
    # BEGIN SOLUTION: vòng lặp i = 0..n_steps-1, t = i * dt
    for i in range(n_steps):
        t = torch.full((len(obs),), i * dt)
        a = a + dt * model(obs, a, t)
    # END SOLUTION
    return a


# ---------------------------------------------------------------------------
# Huấn luyện chung
# ---------------------------------------------------------------------------
def train_generative(kind: str, s, a, steps: int = 4000, lr: float = 1e-3, seed: int = 0, sched=None):
    """kind in {"ddpm", "flow"}."""
    torch.manual_seed(seed)
    model = DenoiseMLP()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        idx = torch.randint(0, len(s), (256,))
        if kind == "ddpm":
            loss = ddpm_loss(model, sched, s[idx], a[idx])
        else:
            loss = flow_matching_loss(model, s[idx], a[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        lr_sched.step()
    return model


if __name__ == "__main__":
    s, a = make_bimodal_data()
    s_test = torch.linspace(-1, 1, 1000)[:, None]
    g = torch.Generator().manual_seed(1)

    mse = train_mse(s, a)
    with torch.no_grad():
        print("MSE      : gần mode %.2f, mode trên %.2f" % mode_coverage(s_test, mse(s_test)))

    sched = DDPMSchedule()
    ddpm = train_generative("ddpm", s, a, sched=sched)
    print("DDPM     : gần mode %.2f, mode trên %.2f" % mode_coverage(s_test, ddpm_sample(ddpm, sched, s_test, g)))

    flow = train_generative("flow", s, a)
    for n in (1, 2, 10):
        cov = mode_coverage(s_test, flow_sample(flow, s_test, n, g))
        print(f"Flow ({n:2d} bước Euler): gần mode %.2f, mode trên %.2f" % cov)
