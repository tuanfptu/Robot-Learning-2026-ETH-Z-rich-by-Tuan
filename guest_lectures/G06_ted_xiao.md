# G06. Ted Xiao: Ba kỷ nguyên của Robot Learning

> **Tuần 7** · Ted Xiao (đồng sáng lập Project Prometheus; trước ở Google Brain/DeepMind) · [Video](https://youtu.be/VS7Ulaugevg) · Đọc kèm: [L01](../lectures/L01_introduction.md), [L07](../lectures/L07_sequence_modeling_transformers.md), [L09](../lectures/L09_generalist_policies_vla.md)

Lịch sử mười năm nhìn từ bên trong Google (ông nói rõ ví dụ nghiêng về nơi mình làm).

## Kỷ nguyên 1: Bằng chứng tồn tại (~2015–2021)
DQN và AlphaGo cho thấy học hoạt động trong trò chơi; phần cứng thao tác di động đã có (demo dọn phòng bằng teleop của Stanford). Nút thắt là trí tuệ. Google Brain mua cả chục robot, đặt chung phòng: **"trang trại tay robot"** KUKA tự gắp vật từ thùng.
- **QT-Opt**: Q-learning cho robot, >500.000 lần gắp thật, hành động liên tục, quan sát pixel.
- **RL-CycleGAN**: dùng GAN biến ảnh mô phỏng thành thật để đánh giá.
- **BC-Z**: dữ liệu teleop lớn + BC điều kiện ngôn ngữ; **MT-Opt**: QT-Opt đa tác vụ; **learning from play**.
- Cuối kỷ nguyên: làm lại từ đầu với robot mới, đội thu dữ liệu lớn, hướng tới **hàng trăm/hàng nghìn tác vụ** trong ~18 tháng.

## Kỷ nguyên 2: Foundation model (~2021–2024)
Song song GPT-3, PaLM, ChatGPT. Các thành phần: coi mọi thứ là token; dùng biểu diễn/mô hình tiền huấn luyện; dùng foundation model như linh kiện; chuyển từ thu on-policy đắt sang **học offline trên dữ liệu BC lớn**.
- **RT-1**: encoder ảnh mạnh + FiLM + TokenLearner + transformer; ảnh + ngôn ngữ vào, token hành động rời rạc ra; **35M tham số, 3 Hz**, hàng trăm tác vụ.
- **SayCan**: LLM đề xuất bước, **hàm giá trị trên RT-1** cho biết bước nào khả thi ⇒ kế hoạch bám vào năng lực thật.
- **Gán lại nhãn bằng VLM**: dữ liệu RT-1 (87.000 quỹ đạo) nghèo lệnh; VLM sinh thêm mô tả hợp lệ ⇒ phân phối ngôn ngữ giàu hơn.
- **RT-2**: dùng foundation model *làm xương sống*: dự đoán hành động như VQA, co-fine-tune ~50/50 với dữ liệu internet ⇒ hiểu vật mới, suy luận thường thức, đọc chữ.
- **Open X-Embodiment**: 30+ lab gộp dữ liệu.

## Kỷ nguyên 3: Quy mô (~2024–nay)
Gemini thay PaLM; nền tảng **ALOHA** tăng chất lượng và thông lượng dữ liệu. **Gemini Robotics**: khéo léo, hậu huấn luyện sang thân thể mới, tổng quát tổ hợp. **Gemini Robotics 1.5**: thêm **suy nghĩ** (chain-of-thought trước khi hành động) và **chuyển giao chuyển động** (huấn luyện mọi thân thể trong không gian hành động chung).

Ngoài Alphabet: π0.6, Generalist, Dyna. **Đánh giá quy mô lớn** là nút thắt (cần hàng nghìn lượt thử thật cho A/B có ý nghĩa thống kê) ⇒ đánh giá mô phỏng, RoboArena phi tập trung. Các "cược" về dữ liệu: găng UMI phân phối toàn cầu; bỏ găng, chỉ quay tay người; dữ liệu triển khai thực.

"Con voi trong phòng": tất cả ở trên là thao tác; còn locomotion, thăng bằng, điều khiển toàn thân tiến bộ nhờ **RL sim-to-real**, không phải imitation. Hợp nhất hai mô thức là câu hỏi mở.

## Hỏi–đáp đáng nhớ
Teleop chất lượng cao từng là "tiêu chuẩn vàng" vì chất lượng dữ liệu khó định lượng. Ông kỳ vọng kim tự tháp dữ liệu (internet + mô phỏng + video ở đáy, một lớp mỏng dữ liệu tinh chỉnh ở đỉnh), nhưng **thời gian** mới là ẩn số.

## Câu hỏi tự suy nghĩ
1. Mỗi kỷ nguyên giải quyết nút thắt nào của kỷ nguyên trước?
2. Vì sao locomotion đi theo RL còn manipulation đi theo imitation?
