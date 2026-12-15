# G08. Quan Vuong: π0.7, một mô hình tổng quát với năng lực nổi lên

> **Tuần 9** · Quan Vuong (đồng sáng lập Physical Intelligence) · [Video](https://youtu.be/pzolgvyWEFY) · Đọc kèm: [L06](../lectures/L06_generative_models.md), [L09](../lectures/L09_generalist_policies_vla.md)

## Ý chính
Đột phá chính: **một mô hình duy nhất làm nhiều tác vụ ở mức rất cao**. Trước đây muốn giỏi một tác vụ phải hậu huấn luyện mô hình tiền huấn luyện "tầm thường" cho riêng tác vụ đó. Một checkpoint duy nhất thì mở rộng được: ít mô hình phải quản lý, không phải chọn checkpoint/siêu tham số cho từng tác vụ.

**Nhiều dữ liệu hơn không có nghĩa mô hình tốt hơn**: huấn luyện trên mọi dữ liệu robot thường *thua* specialist tinh chỉnh kỹ.

Một quan sát bất ngờ: policy học từ teleop **chậm hơn chính dữ liệu nó học**; sau RL trực tuyến thì **nhanh hơn người**.

## Kiến trúc (gần như giữ nguyên từ π0.5/π0.6)
LLM + encoder ảnh tiền huấn luyện + **action expert** gắn vào để "dạy mô hình nói ngôn ngữ của robot". Đầu vào: lệnh ("dọn bếp"), tùy chọn **subtask**, và **metadata về tốc độ/chất lượng của episode huấn luyện**. Mới ở π0.7: **điều kiện mục tiêu**, giúp tổng quát hóa tốt hơn nhiều. Một thành phần cấp cao (người, policy cấp cao hoặc world model) cung cấp kế hoạch.

Tác vụ thử các trục khác nhau từ một checkpoint: gấp đồ (không gian trạng thái vô hạn), vặn ốc nhỏ (chính xác), gấp hộp (phối hợp hai tay), đổ rác (tầm xa).

## Kết quả
- Khớp hoặc thắng **specialist RL** và **specialist SFT** cho từng tác vụ. Vì sao? "**Trong đánh giá robot quy mô lớn, mọi đánh giá đều là đánh giá tổng quát hóa**": luôn có gì đó thay đổi, và mô hình tổng quát bền hơn.
- **Kết quả metadata (đáng nhớ nhất)**: thêm dần dữ liệu chất lượng thấp. **Không** có metadata: thêm 20% dữ liệu tệ nhất làm **giảm** hiệu năng. **Có** metadata chất lượng/tốc độ: cùng lượng dữ liệu đó cho **bước nhảy lớn**. Biểu diễn thông tin đúng cách giúp hưởng lợi từ dữ liệu vốn có hại.
- **Chuyển giao môi trường**: gấp áo trên một trạm hai tay UR5 mà **không có dữ liệu gấp áo nào từ trạm đó**.
- **Huấn luyện bằng lời**: người hướng dẫn bằng ngôn ngữ để làm việc ở môi trường lạ, vật lạ (nồi chiên không dầu + khoai lang).

## Triển khai và mã nguồn mở
π0, π0.5 mở mã nguồn, checkpoint công bố **chính là checkpoint nội bộ dùng hằng ngày**. Đối tác thật: gấp đồ ở tiệm giặt (Weave Robotics), đóng gói vào túi mềm cả ngày gần như tự động. Thước đo kinh tế: **tỉ lệ can thiệp từ xa**.

## Hỏi–đáp đáng nhớ
- Bàn tay nhiều ngón: rẻ, bền, dễ bảo trì, hiện chỉ được 2/3; với hàng nghìn tác vụ thực tế, kẹp hai ngón thường đủ.
- Robot gia đình chưa đến vì gần như "AI vật lý hoàn chỉnh", kinh tế tiêu dùng khắc nghiệt; nút thắt là năng lực mô hình.
- Kích thước mô hình: hiện vài tỷ, kỳ vọng lên hàng chục tỷ.

## Câu hỏi tự suy nghĩ
1. Vì sao metadata chất lượng biến dữ liệu "độc" thành dữ liệu "bổ"? (gợi ý: giống Decision Transformer điều kiện theo return, L07)
2. Bạn sẽ thiết kế metadata nào cho dữ liệu SO-101 của mình?
