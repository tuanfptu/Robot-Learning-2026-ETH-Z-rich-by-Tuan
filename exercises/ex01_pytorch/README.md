# Ex01. PyTorch cơ bản

> Tương ứng homework 1 của ETH (PyTorch tutorial + bài GLU). Làm trong tuần 0–1.

## Bạn sẽ làm
| Phần | Hàm/lớp | Kiến thức |
|---|---|---|
| 1 | `standardize`, `pairwise_sq_distances`, `rotation_2d` | tensor, broadcasting, SO(2) (L02) |
| 2 | `linear_regression_grad_manual`, `..._autograd` | đạo hàm tay vs autograd |
| 3 | `MLP`, `train_classifier` | `nn.Module`, Adam, cross-entropy, vòng lặp huấn luyện |
| 4 | `SwiGLU` | khối feed-forward của LLaMA/Gemma (và nhiều VLA) |

## Lý thuyết cần nhớ
- **Broadcasting**: hai chiều tương thích nếu bằng nhau hoặc một bên bằng 1. `a[:, None, :] - b[None, :, :]` cho mọi cặp hiệu.
- **Autograd**: tensor có `requires_grad=True` ghi lại đồ thị tính toán; `loss.backward()` tính gradient vào `.grad`. Nhớ `optimizer.zero_grad()` mỗi bước vì gradient cộng dồn.
- **GLU** (Gated Linear Unit): $`\text{GLU}(x) = (xW)\odot\sigma(xV)`$. SwiGLU thay σ bằng SiLU (Swish): $`\text{silu}(z) = z\,\sigma(z)`$. Cổng nhân giúp mạng biểu đạt tương tác bậc hai, thực nghiệm tốt hơn ReLU-MLP cùng số tham số.

## Chạy
```bash
pytest exercises/ex01_pytorch            # chấm bài của bạn
SOLUTION=1 pytest exercises/ex01_pytorch # chấm lời giải
python exercises/ex01_pytorch/solution.py
```

## Mở rộng (giống phần video của homework gốc)
1. Vẽ đường loss train/test khi huấn luyện MLP trên MNIST (`torchvision.datasets.MNIST`).
2. Thay khối MLP trong một ViT nhỏ bằng SwiGLU; chạy 3 seed mỗi biến thể, báo cáo mean ± std. Khác biệt có ý nghĩa thống kê không?
