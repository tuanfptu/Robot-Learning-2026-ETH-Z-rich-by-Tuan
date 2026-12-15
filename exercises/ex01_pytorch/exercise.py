"""BÀI TẬP: điền vào các chỗ TODO. Lời giải mẫu ở solution.py (đừng mở vội!).

Ex01: PyTorch cơ bản (tương ứng homework 1 của ETH).

Mục tiêu: thành thạo tensor, broadcasting, autograd, nn.Module, vòng lặp huấn luyện,
và cài một lớp GLU/SwiGLU (biến thể feed-forward dùng trong LLM/VLA hiện đại).
Chạy thử:  python solution.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Phần 1: Tensor và broadcasting
# ---------------------------------------------------------------------------
def standardize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Chuẩn hóa từng cột (feature) của x có shape (N, D) về mean 0, std 1.

    Đây là bước bắt buộc trước khi huấn luyện policy (chuẩn hóa quan sát/hành động).
    Dùng std với unbiased=False.
    """
    # TODO: tính mean, std theo dim=0 (keepdim=True) rồi (x - mean) / (std + eps)
    raise NotImplementedError("TODO: tính mean, std theo dim=0 (keepdim=True) rồi (x - mean) / (s")


def pairwise_sq_distances(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Khoảng cách Euclid bình phương giữa mọi cặp hàng: a (N, D), b (M, D) -> (N, M).

    Không dùng vòng lặp Python; dùng broadcasting.
    """
    # TODO: a[:, None, :] - b[None, :, :] rồi bình phương, tổng theo chiều cuối
    raise NotImplementedError("TODO: a[:, None, :] - b[None, :, :] rồi bình phương, tổng theo chi")


def rotation_2d(theta: torch.Tensor) -> torch.Tensor:
    """Ma trận quay 2D cho một batch góc theta (B,) -> (B, 2, 2). Xem SO(2) ở L02."""
    # TODO: xếp [[cos, -sin], [sin, cos]] bằng torch.stack
    raise NotImplementedError("TODO: xếp [[cos, -sin], [sin, cos]] bằng torch.stack")


# ---------------------------------------------------------------------------
# Phần 2: Autograd
# ---------------------------------------------------------------------------
def linear_regression_grad_manual(X, y, w):
    """Gradient của L(w) = mean((X @ w - y)^2) theo w, tính TAY (không dùng autograd).

    X: (N, D), y: (N,), w: (D,). Kết quả (D,).  Gợi ý: dL/dw = 2/N * X^T (Xw - y).
    """
    # TODO: dùng công thức 2/N * X^T (Xw - y)
    raise NotImplementedError("TODO: dùng công thức 2/N * X^T (Xw - y)")


def linear_regression_grad_autograd(X, y, w):
    """Cùng gradient như trên nhưng dùng autograd (requires_grad + backward)."""
    # TODO: clone w, đặt requires_grad_(True), tính loss, loss.backward(), trả về grad
    raise NotImplementedError("TODO: clone w, đặt requires_grad_(True), tính loss, loss.backward(")


# ---------------------------------------------------------------------------
# Phần 3: nn.Module và huấn luyện
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    """MLP: in_dim -> hidden -> hidden -> out_dim, kích hoạt ReLU giữa các tầng."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        # TODO: tạo self.net = nn.Sequential(Linear, ReLU, Linear, ReLU, Linear)
        raise NotImplementedError("TODO: tạo self.net = nn.Sequential(Linear, ReLU, Linear, ReLU, Lin")

    def forward(self, x):
        return self.net(x)


def make_spirals(n_per_class: int = 300, noise: float = 0.15, seed: int = 0):
    """Bộ dữ liệu 2 vòng xoắn (phân loại nhị phân phi tuyến)."""
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0.25, 3.5 * torch.pi, n_per_class)
    xs, ys = [], []
    for k in range(2):
        r = t
        ang = t + k * torch.pi
        pts = torch.stack([r * torch.cos(ang), r * torch.sin(ang)], dim=1) / (3.5 * torch.pi)
        pts = pts + noise * 0.1 * torch.randn(pts.shape, generator=g)
        xs.append(pts)
        ys.append(torch.full((n_per_class,), k))
    return torch.cat(xs), torch.cat(ys)


def train_classifier(X, y, epochs: int = 300, lr: float = 1e-2, seed: int = 0) -> float:
    """Huấn luyện MLP(2, 64, 2) bằng Adam + cross-entropy (full batch). Trả về độ chính xác train."""
    torch.manual_seed(seed)
    model = MLP(X.shape[1], 64, int(y.max()) + 1)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    # TODO: vòng lặp: zero_grad, logits = model(X), loss = F.cross_entropy, backward, step
    raise NotImplementedError("TODO: vòng lặp: zero_grad, logits = model(X), loss = F.cross_entro")
    with torch.no_grad():
        return (model(X).argmax(-1) == y).float().mean().item()


# ---------------------------------------------------------------------------
# Phần 4: GLU (Shazeer 2020, "GLU Variants Improve Transformer")
# ---------------------------------------------------------------------------
class SwiGLU(nn.Module):
    """Feed-forward kiểu SwiGLU:  out = W_out( silu(x W_gate) * (x W_up) ).

    Ba tầng Linear không bias: w_gate (dim->hidden), w_up (dim->hidden), w_out (hidden->dim).
    Đây là khối MLP trong LLaMA, PaliGemma/Gemma, nên cũng có trong nhiều VLA.
    """

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden, bias=False)
        self.w_up = nn.Linear(dim, hidden, bias=False)
        self.w_out = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        # TODO: F.silu(self.w_gate(x)) * self.w_up(x), rồi qua self.w_out
        raise NotImplementedError("TODO: F.silu(self.w_gate(x)) * self.w_up(x), rồi qua self.w_out")


if __name__ == "__main__":
    X, y = make_spirals()
    print("độ chính xác trên vòng xoắn:", train_classifier(standardize(X), y))
    x = torch.randn(4, 10, 32)
    print("SwiGLU output shape:", SwiGLU(32, 64)(x).shape)
