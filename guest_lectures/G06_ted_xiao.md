# G06. Ted Xiao: Ba kỷ nguyên của Robot Learning

> **Tuần 7** · Ted Xiao (đồng sáng lập Project Prometheus; trước ở Google Brain/DeepMind) · [Video](https://youtu.be/VS7Ulaugevg) · Đọc kèm: [L01](../lectures/L01_introduction.md), [L07](../lectures/L07_sequence_modeling_transformers.md), [L09](../lectures/L09_generalist_policies_vla.md)

Lịch sử mười năm nhìn từ bên trong Google (ông nói rõ ví dụ nghiêng về nơi mình làm).

## Kỷ nguyên 1: Bằng chứng tồn tại (~2015–2021)
DQN và AlphaGo cho thấy học hoạt động trong trò chơi; phần cứng manipulation di động đã có (demo dọn phòng bằng teleop của Stanford). Nút thắt là trí tuệ. Google Brain mua cả chục robot, đặt chung phòng: **"trang trại tay robot"** KUKA tự gắp vật từ thùng.
- **QT-Opt**: Q-learning cho robot, >500.000 lần gắp thật, action liên tục, observation pixel.
- **RL-CycleGAN**: dùng GAN biến ảnh simulation thành thật để đánh giá.
- **BC-Z**: dữ liệu teleop lớn + BC điều kiện ngôn ngữ; **MT-Opt**: QT-Opt đa task; **learning from play**.
- Cuối kỷ nguyên: làm lại từ đầu với robot mới, đội thu dữ liệu lớn, hướng tới **hàng trăm/hàng nghìn task** trong ~18 tháng.

## Kỷ nguyên 2: Foundation model (~2021–2024)
Song song GPT-3, PaLM, ChatGPT. Các thành phần: coi mọi thứ là token; dùng biểu diễn/model pretraining; dùng foundation model như linh kiện; chuyển từ thu on-policy đắt sang **học offline trên dữ liệu BC lớn**.
- **RT-1**: encoder ảnh mạnh + FiLM + TokenLearner + transformer; ảnh + ngôn ngữ vào, token action rời rạc ra; **35M tham số, 3 Hz**, hàng trăm task.
- **SayCan**: LLM đề xuất bước, **value function trên RT-1** cho biết bước nào khả thi ⇒ kế hoạch bám vào năng lực thật.
- **Gán lại label bằng VLM**: dữ liệu RT-1 (87.000 trajectory) nghèo lệnh; VLM sinh thêm mô tả hợp lệ ⇒ distribution ngôn ngữ giàu hơn.
- **RT-2**: dùng foundation model *làm xương sống*: dự đoán action như VQA, co-fine-tune ~50/50 với dữ liệu internet ⇒ hiểu vật mới, reasoning thường thức, đọc chữ.
- **Open X-Embodiment**: 30+ lab gộp dữ liệu.

## Kỷ nguyên 3: Quy mô (~2024–nay)
Gemini thay PaLM; nền tảng **ALOHA** tăng chất lượng và thông lượng dữ liệu. **Gemini Robotics**: khéo léo, post-training sang thân thể mới, tổng quát tổ hợp. **Gemini Robotics 1.5**: thêm **suy nghĩ** (chain-of-thought trước khi action) và **chuyển giao chuyển động** (train mọi thân thể trong action space chung).

Ngoài Alphabet: π0.6, Generalist, Dyna. **Đánh giá quy mô lớn** là nút thắt (cần hàng nghìn lượt thử thật cho A/B có ý nghĩa thống kê) ⇒ đánh giá simulation, RoboArena phi tập trung. Các "cược" về dữ liệu: găng UMI distribution toàn cầu; bỏ găng, chỉ quay tay người; dữ liệu triển khai thực.

"Con voi trong phòng": tất cả ở trên là manipulation; còn locomotion, thăng bằng, điều khiển toàn thân tiến bộ nhờ **RL sim-to-real**, không phải imitation. Hợp nhất hai mô thức là câu hỏi mở.

## Hỏi–đáp đáng nhớ
Teleop chất lượng cao từng là "tiêu chuẩn vàng" vì chất lượng dữ liệu khó định lượng. Ông kỳ vọng kim tự tháp dữ liệu (internet + simulation + video ở đáy, một lớp mỏng dữ liệu fine-tuning ở đỉnh), nhưng **thời gian** mới là ẩn số.

## Câu hỏi tự suy nghĩ
1. Mỗi kỷ nguyên giải quyết nút thắt nào của kỷ nguyên trước?
2. Vì sao locomotion đi theo RL còn manipulation đi theo imitation?
