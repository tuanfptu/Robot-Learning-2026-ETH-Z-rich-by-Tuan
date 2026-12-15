# G05. Cheng Chi: Robotics vượt ra ngoài thuật toán

> **Tuần 6** · Cheng Chi (đồng sáng lập & CTO Sunday Robotics; tác giả Diffusion Policy và UMI) · [Video](https://youtu.be/tvFvIEOBKfM) · Đọc kèm: [L06](../lectures/L06_generative_models.md), [L11](../lectures/L11_frontier_open_problems.md)

## Ý chính
Bài nói gần như không có thuật toán, và cố ý như vậy: những điều ông ước được học trước khi lập công ty. Hệ robot hiện đại = policy + một lớp phần mềm robotics cổ điển (PID → SLAM); "dù ai cũng nói end-to-end, chưa bao giờ thật sự end-to-end". Trường đại học dạy hai lớp đó vì dễ ra bài tập. **Phần cứng và dữ liệu quyết định không kém, nhưng không ai dạy.** UMI "là dự án phần cứng nhiều hơn phần mềm", code giống hệt Diffusion Policy.

## Phần cứng, qua ví dụ làm một camera
- Camera = ống kính + sensor + ISP + mạch + cáp.
- `requirements.txt` ↔ **BOM (bill of materials)**; `pip install` ↔ **mua hàng**, khó hơn nhiều vì nhiều nhà cung cấp, hết hàng.
- **Bán lẻ là một lớp cache**: UMI chạy trơn vì cả BOM có trên Amazon. Đổi linh kiện hoặc đặt số lượng lớn ⇒ "cache miss", phải đi tới nhà cung cấp của nhà cung cấp: **cây cung ứng** chứ không phải chuỗi. Quản lý chuỗi cung ứng là việc toàn thời gian, và nó **quyết định mua hay tự làm**. Lỗi hay gặp của nhà nghiên cứu: muốn tự làm mọi thứ.

## Sản xuất găng tay thu kỹ năng (phát triển từ UMI)
Lắp tay cần **SOP** nhiều trang, chia trạm. Vấn đề muôn thuở: **nhất quán giữa các đơn vị**. Giải pháp: mỗi găng có mã QR, theo dõi linh kiện trong cơ sở dữ liệu; **hiệu chỉnh + kiểm tra chất lượng bằng phần mềm** (đeo vào, chạy qua các động tác, ghi min/max từng khớp, phát hiện lỗi). Toàn bộ là **FATP** (lắp ráp cuối, kiểm tra, đóng gói), đó mới là "nhà máy".

Bài học về phần mềm: metadata của từng găng (ai lắp, lúc nào, hiệu chỉnh ra sao) được mang **đến tận data loader train**, nghi một batch găng thì loại bằng một dòng config. "**Nhiều khi tồn tại lời giải phần mềm cho vấn đề phần cứng và ngược lại**, và chúng không nằm cùng một miền."

## Thu dữ liệu là vận hành, vận hành là con người
Từ 20 người thu dữ liệu (gõ cửa, đăng Craigslist) → 200 (trưởng vận hành chuyên nghiệp) → hàng nghìn (người từng dẫn dắt đội gán label của Tesla Autopilot). "Nếu phần con người không đúng, không phần mềm nào lấp được." Một người thu dữ liệu tự phát hiện **dán giấy note lên tường trắng** giúp tracking ổn định hơn.

## Hỏi–đáp đáng nhớ
- Sản phẩm đầu dùng đế bánh xe: **ổn định thụ động**, mất điện không ngã, an toàn hơn humanoid trong nhà.
- Thiết kế găng: **đơn giản, vì mỗi độ phức tạp phần cứng nhân probability hỏng**; ~100–150 vòng CAD.
- Chất lượng dữ liệu: lọc quan trọng, nhưng **căn chỉnh hiểu biết của người thu** quan trọng hơn.

## Câu hỏi tự suy nghĩ
1. Kể một "vấn đề phần cứng có lời giải phần mềm" bạn từng gặp.
2. Vì sao metadata phần cứng cần đi đến tận data loader?
