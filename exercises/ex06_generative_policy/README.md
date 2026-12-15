# Ex06. Policy sinh: MSE vs Diffusion (DDPM) vs Flow Matching

> Tương ứng [L06](../../lectures/L06_generative_models.md). Không có bài tương ứng trong homework ETH; bài này là phiên bản thu nhỏ của Diffusion Policy (Chi et al., 2023) và action expert flow matching của π0.

## Bài toán
Quan sát `s ∈ [-1, 1]`. Chuyên gia chọn **một trong hai** hành động `a = 0.5 s ± 0.7` (vòng trái hay vòng phải). Trung bình của hai lựa chọn (`0.5 s`) là hành động tồi nhất: đâm thẳng vào chướng ngại vật. Đây là lý do cốt lõi khiến robot learning hiện đại dùng mô hình sinh cho policy.

## Bạn sẽ làm
| Phần | Hàm | Kiến thức |
|---|---|---|
| 0 | `sinusoidal_embedding` | nhúng thời gian/bước khử nhiễu |
| 2 | `DDPMSchedule`, `q_sample` | lịch β, ᾱ, quá trình thuận dạng đóng |
| 2 | `ddpm_loss`, `ddpm_sample` | dự đoán ε, lấy mẫu ngược (Ho et al., 2020) |
| 3 | `flow_matching_loss`, `flow_sample` | đường thẳng nhiễu → dữ liệu, vận tốc, tích phân Euler |

## Kết quả mong đợi (`python solution.py`, ~20 giây)
```
MSE      : gần mode 0.00, mode trên 0.62     <- sụp về trung bình
DDPM     : gần mode 0.98, mode trên 0.50     <- đúng 2 mode, chia đều
Flow ( 1 bước Euler): gần mode 0.00          <- 1 bước = dự đoán trung bình!
Flow ( 2 bước Euler): gần mode 0.22
Flow (10 bước Euler): gần mode 0.97
```
Chú ý dòng "1 bước": vận tốc tại t=0 là E[a1 − a0] nên một bước Euler cho đúng nghiệm của hồi quy MSE. Đây là trực giác cho việc vì sao cần nhiều bước (hoặc distillation / consistency model) để lấy mẫu đa mode.

## Chạy
```bash
pytest exercises/ex06_generative_policy      # ~15 giây
```

## Câu hỏi suy nghĩ
1. Giảm `K` của DDPM xuống 10 rồi 5. Chất lượng mẫu thay đổi thế nào? So sánh với flow matching cùng số bước.
2. Thêm DDIM (lấy mẫu tất định, bỏ bước) cho mô hình DDPM đã huấn luyện. Cần sửa gì trong `ddpm_sample`?
3. Đổi bài toán thành dự đoán một **chunk** 8 hành động liên tiếp (`act_dim=8`). Mạng và loss có cần thay đổi gì không?
4. Thêm classifier-free guidance: huấn luyện với `obs` bị che (đặt 0) 10% thời gian, khi lấy mẫu dùng `v = v_uncond + w (v_cond − v_uncond)`. Thử `w = 0, 1, 3`.
5. Thay MSE bằng hỗn hợp Gauss (GMM, 2 thành phần). Có giải quyết được đa mode không? Khi nào GMM không đủ?
