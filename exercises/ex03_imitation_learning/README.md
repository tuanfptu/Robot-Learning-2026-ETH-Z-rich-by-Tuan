# Ex03. Imitation Learning: BC, compounding error, DAgger

> Tương ứng [L03](../../lectures/L03_imitation_learning.md) và homework 3 của ETH (teleop SO-101, BC với action chunking, DAgger).

## Môi trường
Giữ làn đường: observation `(y, θ, κ)` = lệch ngang, lệch hướng, độ cong; action = góc lái. Expert là controller phản hồi $`u^* = v\kappa - k_1 y - k_2\theta`$.

Demo expert được thu **không noise, bắt đầu giữa làn**, nên dữ liệu chỉ là một "sợi chỉ" quanh $`y=\theta=0`$. Khi đánh giá có noise và lệch ban đầu, policy gặp state chưa từng thấy. Đây chính là **covariate shift** ở dạng thuần nhất.

## Bạn sẽ làm
1. `train_bc`: vòng lặp regression MSE (minibatch).
2. `dagger`: phần thu dữ liệu: chạy policy học được, nhờ expert gán label, gộp dữ liệu.

## Kết quả mong đợi (reference solution)
```
Chuyên gia: 1.0
BC trên 900 mẫu demo sạch: ~0.07
DAgger theo vòng: 0.00 → 1.00 → 1.00 …
MSE trên dữ liệu hai mode dự đoán |a| ≈ 0.05 (dữ liệu có |a| ≈ 1)
```
Dòng cuối là lý do thất bại #3 (multi-modal): MSE lấy trung bình hai cách vòng qua vật cản. Bạn sẽ sửa nó ở [ex06](../ex06_generative_policy/).

## Câu hỏi suy nghĩ
1. BC khớp training data gần như hoàn hảo (test 1) mà vẫn thất bại. Vì sao loss validation không phải thước đo tốt?
2. Thử thu demo **có noise** (`LaneEnv(noise=0.03)`) cho BC. Success rate thay đổi thế nào? Liên hệ với mẹo 3 camera của NVIDIA và DART.
3. DAgger cần expert trả lời trên *mọi* state. Hãy cài HG-DAgger: expert chỉ can thiệp khi $`|y| > 0.5`$.

## Chạy
```bash
pytest exercises/ex03_imitation_learning     # ~30 giây
python exercises/ex03_imitation_learning/solution.py
```
