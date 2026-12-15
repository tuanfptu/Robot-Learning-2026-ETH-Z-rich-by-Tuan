# G09. Archit Sharma: Mở rộng test-time compute ở biên giới

> **Tuần 10** · Archit Sharma (Google DeepMind; dẫn dắt Gemini Deep Think, đồng tác giả DPO) · [Video](https://youtu.be/oBEkY6NeE_o) · Đọc kèm: [L10](../lectures/L10_embodied_reasoning_test_time.md)

## Ý chính
Đến 2024, tiến bộ LLM đến từ mở rộng **tính toán tiền huấn luyện**. Cuối 2024–đầu 2025: **mô hình suy luận** dành thời gian suy nghĩ, gọi công cụ trước khi trả lời. Trục mới là **test-time compute**, và hiệu năng tăng **dự đoán được** theo nó (Gemini 2.5: AIME 2025 tăng >20 điểm phần trăm khi nghĩ lâu hơn; LiveCodeBench, GPQA cũng vậy).

Định nghĩa: mạng nơ-ron thường dùng lượng tính toán **cố định** mỗi đầu vào; hệ test-time compute chạy một **tìm kiếm** và có thể tiêu nhiều hơn hẳn một lượt chạy.

## Ví dụ và cơ chế
- **AlphaGo**: mạng thô ~3000 Elo; thêm tìm kiếm (giới hạn 5 giây) cùng mô hình ~5000 Elo. Chênh 100 Elo ≈ thắng 64%; chênh 2000 thì bên yếu gần như không bao giờ thắng.
- **Chain-of-thought**: ép trả lời ngay thì sai, khuyến khích từng bước thì đúng.
- **GRPO / RLVR**: khởi động để mô hình biết suy luận, rồi RL với thưởng kiểm chứng được (toán có đáp án, code có unit test) ⇒ suy luận **tự nổi lên**, độ dài câu trả lời tự tăng, độ chính xác huấn luyện từ ~15–25% lên ~75–80%.
- Các trục khác: suy luận song song, tự tinh chỉnh lặp, công cụ (tìm web, chạy code), tự kiểm chứng ⇒ hệ suy luận tổng quát (Deep Think) và harness chuyên biệt (Codex, Deep Research, Claude Code).

**Deep Think**: bài chứng minh cấp IMO, độ đúng tăng từ ~40% lên ~90% khi tăng tính toán (thang log), làm việc hàng giờ; hệ đầu tiên đạt **chuẩn huy chương vàng IMO**. Lợi ích lan cả sang miền **không kiểm chứng được** (sinh cảnh voxel HTML chi tiết hơn hẳn).

## Vấn đề mở ông nêu
1. Hiệu quả: dùng token và công cụ khéo léo.
2. Test-time scaling cũng là tăng **độ sâu tính toán**; cách thêm độ sâu hiệu quả nhất là gì?
3. Tác tử tầm dài (ngày, tuần): giữ tiến độ, đo tiến độ, an toàn.
4. **Khám phá tri thức**: biết bài toán nào đáng giải ("phép thử Einstein").
5. **Cải thiện từ kinh nghiệm**: tác tử làm lại cùng suy luận đắt đỏ mỗi lần; bộ nhớ và kỹ năng là bản sửa sơ khai.

## Hỏi–đáp đáng nhớ
Suy luận trong không gian ẩn liên tục có thể hiệu quả hơn token. Mở rộng RLVR bị giới hạn bởi hạ tầng (lệch huấn luyện/suy luận gây phân kỳ), cạn bài toán (bài dễ hết tín hiệu), và kiểm chứng (chứng minh khó chấm, dễ bị hack thưởng). Tác tử kẹt thì nên biết hỏi tác tử khác hoặc người.

## Câu hỏi tự suy nghĩ
1. Với robot, "bộ kiểm chứng" có thể là gì? (gợi ý: value function, VLM phát hiện thành công, world model)
2. Vì sao miền không kiểm chứng được vẫn hưởng lợi từ test-time compute?
