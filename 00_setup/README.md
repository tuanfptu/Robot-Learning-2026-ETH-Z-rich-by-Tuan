# 00. Cài đặt và ôn kiến thức nền

## 1. Cài môi trường

Cần Python 3.10+ (đã thử với 3.12 và 3.13). Toàn bộ bài tập chạy trên CPU trong vài phút.

```bash
git clone https://github.com/tuanfptu/Robot-Learning-2026-ETH-Z-rich-by-Tuan.git
cd Robot-Learning-2026-ETH-Z-rich-by-Tuan

# Cách 1: uv (nhanh)
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt

# Cách 2: pip thường
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Kiểm tra: toàn bộ lời giải mẫu phải pass
SOLUTION=1 pytest exercises -q
```

Muốn chạy simulation robot thật như bài tập gốc của ETH (MuJoCo, cánh tay SO-100/SO-101) thì cài thêm `pip install mujoco` và làm theo [repo gốc](https://github.com/mees-robot-learning-course/ethz-course-2026).

## 2. Kiến thức nền cần có (và ôn ở đâu)

| Chủ đề | Cần biết đến mức | Ôn nhanh |
|---|---|---|
| Đại số tuyến tính | ma trận, nghịch đảo, giả nghịch đảo, trị riêng, phép quay 2D/3D | 3Blue1Brown "Essence of Linear Algebra" |
| Giải tích | đạo hàm riêng, gradient, quy tắc chuỗi, Jacobian | bất kỳ giáo trình Giải tích 2 |
| Probability | kỳ vọng, variance, Gaussian, log-likelihood, KL divergence, Bayes | chương 2–3 sách *Deep Learning* (Goodfellow) |
| Machine learning | regression, classification, overfitting, train/val/test, SGD/Adam | [ex01](../exercises/ex01_pytorch/) |
| PyTorch | tensor, autograd, `nn.Module`, vòng lặp train | [ex01](../exercises/ex01_pytorch/) |

## 3. Năm công thức dùng đi dùng lại trong cả khóa

1. **Maximum likelihood (MLE)**: học tham số θ sao cho dữ liệu có probability cao nhất
   $`\theta^* = \arg\max_\theta \sum_i \log p_\theta(y_i \mid x_i)`$.
   Với Gaussian variance cố định, MLE ⇔ tối thiểu MSE. Với distribution rời rạc, MLE ⇔ cross-entropy.
2. **Kỳ vọng và Monte Carlo estimate**: $`\mathbb{E}_{x\sim p}[f(x)] \approx \frac1N\sum_i f(x_i)`$.
3. **Log-derivative trick** (cốt lõi của policy gradient):
   $`\nabla_\theta \mathbb{E}_{x\sim p_\theta}[f(x)] = \mathbb{E}_{x\sim p_\theta}[f(x)\nabla_\theta \log p_\theta(x)]`$.
4. **Phương trình Bellman**: $`Q(s,a) = r(s,a) + \gamma\, \mathbb{E}_{s'}[\max_{a'} Q(s',a')]`$.
5. **KL divergence**: $`D_{KL}(p\Vert q) = \mathbb{E}_p[\log p - \log q] \ge 0`$, dùng trong VAE, PPO/TRPO, RLHF.

Nếu bạn hiểu cả năm dòng trên, bạn đã sẵn sàng.
