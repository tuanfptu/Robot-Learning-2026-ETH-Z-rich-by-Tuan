# Ex08. World model + MPC: học dynamics rồi planning bằng CEM

> Tương ứng [L08](../../lectures/L08_world_models.md). Phiên bản thu nhỏ của vòng lặp "học model → planning trong model" (PETS, PlaNet, TD-MPC, Dreamer). Thay vì ảnh và latent space, ta dùng state thấp chiều để chạy nhanh trên CPU; ý tưởng giữ nguyên.

## Bài toán
Chất điểm 2D có **lực cản bậc hai** (động lực phi tuyến, policy không biết công thức). Action là lực trong `[-1, 1]^2`, mục tiêu là tới đích `(1.5, -1.0)` trong 60 bước.

## Bạn sẽ làm
| Phần | Hàm | Kiến thức |
|---|---|---|
| 1 | `DynamicsModel.predict`, `dynamics_loss` | dự đoán Δs thay vì s', chuẩn hóa input/output |
| 1 | (đọc) `multistep_error` | compounding error khi cuộn model nhiều bước |
| 2 | `evaluate_sequences`, `cem_plan` | "tưởng tượng" trong model, Cross-Entropy Method |
| 2 | (đọc) `run_mpc` | receding horizon: chỉ thực thi action đầu, warm-start |

## Kết quả mong đợi (`python solution.py`, ~6 giây)
```
sai số vị trí open-loop tại bước 1/5/10/20: [0.0006 0.0012 0.0039 0.0142]
ngẫu nhiên          : khoảng cách cuối 1.42
MPC + động lực thật : khoảng cách cuối 0.001
MPC + world model   : khoảng cách cuối 0.002
```
Model học được gần như tốt bằng model thật trên bài dễ này. Hãy làm câu hỏi 1–2 để thấy khi nào nó **không** còn tốt.

## Chạy
```bash
pytest exercises/ex08_world_model_mpc       # ~10 giây
```

## Câu hỏi suy nghĩ
1. Thu dữ liệu chỉ quanh gốc tọa độ (vị trí trong `[-0.5, 0.5]`). MPC + world model còn tới được đích ở `(1.5, -1.0)` không? Đây là vấn đề **distribution dữ liệu** của model-based RL. Sửa bằng cách lặp: chạy MPC, thêm dữ liệu mới, train lại (vòng lặp DAgger cho model).
2. Tăng `H` lên 40 và giảm dữ liệu còn 20 episode. Observation mối liên hệ giữa compounding error và chất lượng kế hoạch.
3. Training 5 model với seed khác nhau (ensemble như PETS). Dùng độ lệch giữa các model làm estimate độ bất định. Nó lớn ở đâu?
4. Thay CEM bằng "random shooting" (1 vòng lặp, chọn chuỗi tốt nhất). Cần bao nhiêu sample để đạt kết quả tương đương?
5. So sánh với bốn họ world model trong L08: bài này thuộc họ nào? Cần thay đổi gì để thành Dreamer (latent + học policy trong tưởng tượng)?
