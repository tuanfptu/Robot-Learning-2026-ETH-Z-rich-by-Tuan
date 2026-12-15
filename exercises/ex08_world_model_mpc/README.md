# Ex08. World model + MPC: học động lực học rồi lập kế hoạch bằng CEM

> Tương ứng [L08](../../lectures/L08_world_models.md). Phiên bản thu nhỏ của vòng lặp "học mô hình → lập kế hoạch trong mô hình" (PETS, PlaNet, TD-MPC, Dreamer). Thay vì ảnh và không gian ẩn, ta dùng trạng thái thấp chiều để chạy nhanh trên CPU; ý tưởng giữ nguyên.

## Bài toán
Chất điểm 2D có **lực cản bậc hai** (động lực phi tuyến, policy không biết công thức). Hành động là lực trong `[-1, 1]^2`, mục tiêu là tới đích `(1.5, -1.0)` trong 60 bước.

## Bạn sẽ làm
| Phần | Hàm | Kiến thức |
|---|---|---|
| 1 | `DynamicsModel.predict`, `dynamics_loss` | dự đoán Δs thay vì s', chuẩn hóa đầu vào/đầu ra |
| 1 | (đọc) `multistep_error` | lỗi tích lũy khi cuộn mô hình nhiều bước |
| 2 | `evaluate_sequences`, `cem_plan` | "tưởng tượng" trong mô hình, Cross-Entropy Method |
| 2 | (đọc) `run_mpc` | receding horizon: chỉ thực thi hành động đầu, warm-start |

## Kết quả mong đợi (`python solution.py`, ~6 giây)
```
sai số vị trí open-loop tại bước 1/5/10/20: [0.0006 0.0012 0.0039 0.0142]
ngẫu nhiên          : khoảng cách cuối 1.42
MPC + động lực thật : khoảng cách cuối 0.001
MPC + world model   : khoảng cách cuối 0.002
```
Mô hình học được gần như tốt bằng mô hình thật trên bài dễ này. Hãy làm câu hỏi 1–2 để thấy khi nào nó **không** còn tốt.

## Chạy
```bash
pytest exercises/ex08_world_model_mpc       # ~10 giây
```

## Câu hỏi suy nghĩ
1. Thu dữ liệu chỉ quanh gốc tọa độ (vị trí trong `[-0.5, 0.5]`). MPC + world model còn tới được đích ở `(1.5, -1.0)` không? Đây là vấn đề **phân phối dữ liệu** của model-based RL. Sửa bằng cách lặp: chạy MPC, thêm dữ liệu mới, huấn luyện lại (vòng lặp DAgger cho mô hình).
2. Tăng `H` lên 40 và giảm dữ liệu còn 20 episode. Quan sát mối liên hệ giữa lỗi tích lũy và chất lượng kế hoạch.
3. Huấn luyện 5 mô hình với seed khác nhau (ensemble như PETS). Dùng độ lệch giữa các mô hình làm ước lượng độ bất định. Nó lớn ở đâu?
4. Thay CEM bằng "random shooting" (1 vòng lặp, chọn chuỗi tốt nhất). Cần bao nhiêu mẫu để đạt kết quả tương đương?
5. So sánh với bốn họ world model trong L08: bài này thuộc họ nào? Cần thay đổi gì để thành Dreamer (latent + học policy trong tưởng tượng)?
