# Thuật ngữ Anh–Việt

| Tiếng Anh | Tiếng Việt / giải thích ngắn |
|---|---|
| Action | Hành động: lệnh gửi cho robot (vị trí khớp, vận tốc, mô-men, tư thế end-effector) |
| Action chunking | Dự đoán một chuỗi H hành động tương lai cùng lúc thay vì từng bước |
| Advantage $`A(s,a)`$ | Lợi thế: $`Q(s,a)-V(s)`$, hành động a tốt hơn trung bình bao nhiêu |
| Behavior Cloning (BC) | Nhân bản hành vi: học có giám sát từ cặp (quan sát, hành động) của chuyên gia |
| Bellman equation | Phương trình Bellman: giá trị hiện tại = thưởng + giá trị chiết khấu của bước sau |
| Compounding error | Sai số tích lũy: lệch nhỏ đưa robot đến trạng thái lạ, càng lệch thêm |
| Covariate shift | Dịch chuyển phân phối đầu vào giữa lúc huấn luyện và lúc chạy |
| DAgger | Dataset Aggregation: hỏi chuyên gia gán nhãn trên trạng thái do chính policy sinh ra |
| Degrees of freedom (DoF) | Bậc tự do: số khớp độc lập |
| Diffusion model | Mô hình khuếch tán: học khử nhiễu dần để sinh mẫu |
| Discount factor $`\gamma`$ | Hệ số chiết khấu, ưu tiên thưởng gần |
| Embodiment | Thân thể robot cụ thể (cánh tay, humanoid, xe) |
| End-effector (EE) | Đầu công tác: bàn kẹp ở cuối cánh tay |
| Episode / rollout / trajectory | Một lượt chạy từ đầu đến khi kết thúc; chuỗi $`(s_0,a_0,r_0,s_1,\dots)`$ |
| Exploration / exploitation | Khám phá / khai thác |
| Flow matching | Học trường vận tốc biến nhiễu thành dữ liệu theo đường thẳng |
| Forward / Inverse kinematics (FK/IK) | Động học thuận/ngược: góc khớp ↔ vị trí đầu công tác |
| Foundation model | Mô hình nền tảng, huấn luyện trên dữ liệu rất lớn, dùng cho nhiều tác vụ |
| Generalist policy | Policy tổng quát: một mô hình cho nhiều tác vụ/robot |
| Jacobian $`J(q)`$ | Ma trận đạo hàm vị trí EE theo góc khớp: $`\dot x = J\dot q`$ |
| MDP | Quá trình quyết định Markov $`(S,A,P,R,\gamma)`$ |
| MPC | Điều khiển dự báo: tối ưu chuỗi hành động trên mô hình, thực thi bước đầu, lặp lại |
| Off-policy / On-policy | Học từ dữ liệu của policy khác / chỉ của policy hiện tại |
| Offline RL | Học RL chỉ từ bộ dữ liệu cố định, không tương tác thêm |
| Policy $`\pi(a\mid s)`$ | Chính sách: hàm chọn hành động |
| Proprioception | Cảm nhận bản thể: góc khớp, vận tốc khớp, lực kẹp |
| Reward shaping | Thiết kế hàm thưởng phụ để học nhanh hơn |
| Sim-to-real | Chuyển từ mô phỏng sang robot thật |
| Teleoperation | Điều khiển từ xa để thu thập demo |
| Test-time scaling | Dùng thêm tính toán lúc suy luận (lấy nhiều mẫu, suy nghĩ lâu hơn) để tăng chất lượng |
| Tokenization | Biến dữ liệu (ảnh, hành động) thành chuỗi token rời rạc |
| Value function $`V(s)`$, $`Q(s,a)`$ | Hàm giá trị: tổng thưởng kỳ vọng từ trạng thái/cặp trạng thái–hành động |
| VLA | Vision-Language-Action model: VLM được tinh chỉnh để xuất hành động |
| VLM | Vision-Language Model: mô hình hiểu ảnh + ngôn ngữ |
| World model | Mô hình thế giới: dự đoán quan sát/trạng thái tương lai từ hành động |
