"""Ex07: Transformer cho policy: attention, token hóa hành động, action chunking (L07).

Phần 1: attention từ đầu (so với torch.nn.functional.scaled_dot_product_attention).
Phần 2: token hóa hành động kiểu RT-2 (256 bin mỗi chiều) và kiểm tra sai số lượng tử hóa.
Phần 3: một Transformer nhỏ kiểu ACT dự đoán một chunk H hành động; temporal ensembling khi chạy.

Chạy thử (~20 giây):  python solution.py
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Phần 1: Attention
# ---------------------------------------------------------------------------
def causal_mask(T: int) -> torch.Tensor:
    """Mặt nạ bool (T, T): True = ĐƯỢC nhìn. Vị trí i chỉ nhìn j <= i."""
    # BEGIN SOLUTION: tam giác dưới
    return torch.tril(torch.ones(T, T, dtype=torch.bool))
    # END SOLUTION


def attention(q, k, v, mask=None):
    """softmax(q k^T / sqrt(d)) v.   q: (..., Tq, d), k, v: (..., Tk, d); mask bool (Tq, Tk), True = được nhìn.
    Trả về (output (..., Tq, d_v), trọng số attention (..., Tq, Tk))."""
    # BEGIN SOLUTION: scores, gán -inf chỗ mask False, softmax theo chiều cuối
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    w = scores.softmax(dim=-1)
    return w @ v, w
    # END SOLUTION


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.dk = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        # BEGIN SOLUTION: tách đầu (B, h, T, dk), gọi attention, gộp lại (B, T, D), qua self.out
        split = lambda t: t.view(B, T, self.h, self.dk).transpose(1, 2)
        o, _ = attention(split(q), split(k), split(v), mask)
        return self.out(o.transpose(1, 2).reshape(B, T, D))
        # END SOLUTION


class Block(nn.Module):
    """Pre-norm Transformer block: x + MHSA(LN(x)); x + MLP(LN(x))."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

    def forward(self, x, mask=None):
        x = x + self.attn(self.ln1(x), mask)
        return x + self.mlp(self.ln2(x))


# ---------------------------------------------------------------------------
# Phần 2: Token hóa hành động (RT-1/RT-2/OpenVLA: 256 bin đều mỗi chiều)
# ---------------------------------------------------------------------------
class UniformActionTokenizer:
    """Chia mỗi chiều hành động thành n_bins khoảng đều giữa phân vị 1% và 99% của dữ liệu
    (cắt ngoại lai như OpenVLA). Token của một giá trị = chỉ số bin; giải mã = tâm bin."""

    def __init__(self, n_bins: int = 256):
        self.n_bins = n_bins

    def fit(self, actions: np.ndarray):
        self.low = np.quantile(actions, 0.01, axis=0)
        self.high = np.quantile(actions, 0.99, axis=0)
        return self

    def encode(self, actions: np.ndarray) -> np.ndarray:
        # BEGIN SOLUTION: clip vào [low, high], chuẩn hóa về [0, 1], nhân n_bins, floor, kẹp vào [0, n_bins-1]
        x = (np.clip(actions, self.low, self.high) - self.low) / (self.high - self.low)
        return np.clip(np.floor(x * self.n_bins), 0, self.n_bins - 1).astype(np.int64)
        # END SOLUTION

    def decode(self, tokens: np.ndarray) -> np.ndarray:
        # BEGIN SOLUTION: tâm bin: low + (token + 0.5) / n_bins * (high - low)
        return self.low + (tokens + 0.5) / self.n_bins * (self.high - self.low)
        # END SOLUTION


# ---------------------------------------------------------------------------
# Phần 3: Action chunking + temporal ensembling (ACT, Zhao et al. 2023)
# ---------------------------------------------------------------------------
def reference_trajectory(phase: torch.Tensor) -> torch.Tensor:
    """Quỹ đạo hình số 8 của đầu robot 2D theo pha (radian). (B,) -> (B, 2)."""
    return torch.stack([torch.sin(phase), torch.sin(2 * phase) / 2], dim=-1)


def make_chunk_dataset(n: int = 4000, H: int = 8, dphase: float = 0.1, seed: int = 0):
    """obs = (vị trí hiện tại, sin/cos pha) ; mục tiêu = H vị trí kế tiếp (chunk) dạng (n, H, 2)."""
    g = torch.Generator().manual_seed(seed)
    phase = torch.rand(n, generator=g) * 2 * math.pi
    pos = reference_trajectory(phase)
    obs = torch.cat([pos, torch.sin(phase)[:, None], torch.cos(phase)[:, None]], dim=-1)
    steps = torch.arange(1, H + 1) * dphase
    chunk = reference_trajectory((phase[:, None] + steps[None]).reshape(-1)).reshape(n, H, 2)
    return obs, chunk


class ChunkTransformer(nn.Module):
    """Token 0 = nhúng quan sát; H token truy vấn học được (giống "action queries" của ACT/DETR).
    Đầu ra ở H token truy vấn -> H hành động."""

    def __init__(self, obs_dim: int = 4, act_dim: int = 2, H: int = 8, d_model: int = 64, n_heads: int = 4,
                 n_layers: int = 2):
        super().__init__()
        self.H = H
        self.obs_proj = nn.Linear(obs_dim, d_model)
        self.queries = nn.Parameter(torch.randn(H, d_model) * 0.02)
        self.pos = nn.Parameter(torch.randn(H + 1, d_model) * 0.02)
        self.blocks = nn.ModuleList([Block(d_model, n_heads) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, act_dim)

    def forward(self, obs):
        B = obs.shape[0]
        # BEGIN SOLUTION: ghép [obs_token, queries] (B, H+1, d), cộng pos, qua blocks + ln, head trên H token cuối
        x = torch.cat([self.obs_proj(obs)[:, None], self.queries.expand(B, -1, -1)], dim=1) + self.pos
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln(x)[:, 1:])
        # END SOLUTION


def train_chunk_model(steps: int = 1500, H: int = 8, seed: int = 0):
    torch.manual_seed(seed)
    obs, chunk = make_chunk_dataset(H=H)
    model = ChunkTransformer(H=H)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(steps):
        idx = torch.randint(0, len(obs), (128,))
        loss = F.l1_loss(model(obs[idx]), chunk[idx])  # ACT dùng L1
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return model, losses


def temporal_ensemble(predictions: list, m: float = 0.1) -> np.ndarray:
    """predictions: danh sách các dự đoán cho CÙNG một bước thời gian hiện tại, xếp từ CŨ nhất (chunk được
    dự đoán sớm nhất) đến MỚI nhất. Trọng số w_i = exp(-m * i), i = 0 là cũ nhất, chuẩn hóa tổng = 1.
    Trả về trung bình có trọng số."""
    # BEGIN SOLUTION: stack, trọng số, chuẩn hóa, tổng có trọng số
    P = np.stack(predictions)
    w = np.exp(-m * np.arange(len(P)))
    w = w / w.sum()
    return np.tensordot(w, P, axes=1)
    # END SOLUTION


def rollout(model, T: int = 120, dphase: float = 0.1, mode: str = "ensemble", obs_noise: float = 0.0, seed: int = 0):
    """Bám quỹ đạo: mỗi bước có quan sát (có thể nhiễu), robot đi tới vị trí hành động chọn ra.
    mode: "chunk" (thực thi hết H hành động rồi mới hỏi lại), "step" (chỉ dùng hành động đầu),
          "ensemble" (hỏi mỗi bước, kết hợp mọi chunk chồng lên bằng temporal_ensemble).
    Trả về sai số bám trung bình và độ giật (trung bình |a_t - 2a_{t-1} + a_{t-2}|)."""
    rng = np.random.default_rng(seed)
    H = model.H
    phase = 0.0
    executed, errors = [], []
    pending = {}  # t -> danh sách dự đoán cho bước t
    plan = []
    for t in range(T):
        pos = reference_trajectory(torch.tensor([phase]))[0].numpy()
        o = np.concatenate([pos, [math.sin(phase), math.cos(phase)]]) + obs_noise * rng.standard_normal(4)
        if mode != "chunk" or not plan:
            with torch.no_grad():
                pred = model(torch.as_tensor(o, dtype=torch.float32)[None])[0].numpy()
            if mode == "chunk":
                plan = list(pred)
            for i in range(H):
                pending.setdefault(t + i, []).append(pred[i])
        if mode == "chunk":
            a = plan.pop(0)
        elif mode == "step":
            a = pending[t][-1]
        else:
            a = temporal_ensemble(pending[t])
        pending.pop(t, None)
        phase += dphase
        target = reference_trajectory(torch.tensor([phase]))[0].numpy()
        errors.append(np.linalg.norm(a - target))
        executed.append(a)
    A = np.array(executed)
    jerk = np.abs(A[2:] - 2 * A[1:-1] + A[:-2]).sum(-1).mean()
    return float(np.mean(errors)), float(jerk)


if __name__ == "__main__":
    q = torch.randn(2, 5, 8)
    mine, _ = attention(q, q, q, causal_mask(5))
    ref = F.scaled_dot_product_attention(q, q, q, is_causal=True)
    print("attention khớp PyTorch:", torch.allclose(mine, ref, atol=1e-6))

    acts = np.random.default_rng(0).normal(size=(10000, 7))
    tok = UniformActionTokenizer().fit(acts)
    err = np.abs(tok.decode(tok.encode(acts)) - np.clip(acts, tok.low, tok.high)).max()
    print(f"sai số lượng tử hóa tối đa: {err:.4f} (nửa độ rộng bin {((tok.high - tok.low) / 512).max():.4f})")

    model, losses = train_chunk_model()
    print(f"L1 loss: đầu {np.mean(losses[:50]):.3f} -> cuối {np.mean(losses[-50:]):.4f}")
    for mode in ("step", "chunk", "ensemble"):
        e, j = rollout(model, mode=mode, obs_noise=0.05)
        print(f"{mode:8s}: sai số bám {e:.4f}, độ giật {j:.4f}")
