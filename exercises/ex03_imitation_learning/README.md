# Ex03. Imitation Learning: BC, sai số tích lũy, DAgger

> Tương ứng [L03](../../lectures/L03_imitation_learning.md) và homework 3 của ETH (teleop SO-101, BC với action chunking, DAgger).

## Môi trường
Giữ làn đường: quan sát `(y, θ, κ)` = lệch ngang, lệch hướng, độ cong; hành động = góc lái. Chuyên gia là bộ điều khiển phản hồi $`u^* = v\kappa - k_1 y - k_2\theta`$.

Demo chuyên gia được thu **không nhiễu, bắt đầu giữa làn**, nên dữ liệu chỉ là một "sợi chỉ" quanh $`y=\theta=0`$. Khi đánh giá có nhiễu và lệch ban đầu, policy gặp trạng thái chưa từng thấy. Đây chính là **covariate shift** ở dạng thuần nhất.

## Bạn sẽ làm
1. `train_bc`: vòng lặp hồi quy MSE (minibatch).
2. `dagger`: phần thu dữ liệu: chạy policy học được, nhờ chuyên gia gán nhãn, gộp dữ liệu.

## Kết quả mong đợi (lời giải mẫu)
```
Chuyên gia: 1.0
BC trên 900 mẫu demo sạch: ~0.07
DAgger theo vòng: 0.00 → 1.00 → 1.00 …
MSE trên dữ liệu hai mode dự đoán |a| ≈ 0.05 (dữ liệu có |a| ≈ 1)
```
Dòng cuối là lý do thất bại #3 (đa mode): MSE lấy trung bình hai cách vòng qua vật cản. Bạn sẽ sửa nó ở [ex06](../ex06_generative_policy/).

## Câu hỏi suy nghĩ
1. BC khớp dữ liệu huấn luyện gần như hoàn hảo (test 1) mà vẫn thất bại. Vì sao loss validation không phải thước đo tốt?
2. Thử thu demo **có nhiễu** (`LaneEnv(noise=0.03)`) cho BC. Tỉ lệ thành công thay đổi thế nào? Liên hệ với mẹo 3 camera của NVIDIA và DART.
3. DAgger cần chuyên gia trả lời trên *mọi* trạng thái. Hãy cài HG-DAgger: chuyên gia chỉ can thiệp khi $`|y| > 0.5`$.

## Chạy
```bash
pytest exercises/ex03_imitation_learning     # ~30 giây
python exercises/ex03_imitation_learning/solution.py
```
