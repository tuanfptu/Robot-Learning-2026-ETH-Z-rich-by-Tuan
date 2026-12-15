# G04. Andrew Wagenmaker: Robot học từ kinh nghiệm

> **Tuần 5** · Andrew Wagenmaker (UC Berkeley) · [Video](https://youtu.be/CPmTpXA5azw) · Đọc kèm: [L05](../lectures/L05_reinforcement_learning_2.md), [L06](../lectures/L06_generative_models.md)

## Ý chính
Học là ủi áo: xem video, rồi **tự thử**, lần đầu chẳng giỏi. Mỗi nguồn dữ liệu trước (mô phỏng, video internet, demo người) đều thiếu. **Trở ngại cốt lõi là khám phá**: khám phá RL thông thường ("từ trạng thái bất kỳ, làm hành động bất kỳ") không bao giờ tìm ra "cầm bình xịt" sau một triệu lần trên robot thật. Người khám phá có cấu trúc: từ trạng thái này, một trong khoảng ba việc hợp lý.

## DSRL: khám phá trong không gian nhiễu
Policy BC diffusion/flow là ánh xạ **nhiễu Gauss → hành động giống người demo**. Với các mẫu nhiễu khác nhau, nó đã sinh ra một *tập nhỏ hành động hợp lý*. Vậy: **chuyển khám phá từ không gian hành động sang không gian nhiễu.** Học một **noise policy** và **noise critic** trên nền policy BC đóng băng; mỗi bước lấy nhiễu, đẩy qua BC, thực thi.

Hệ quả:
- Khám phá có cấu trúc, giống người **ngay từ episode đầu**.
- **Né rào cản RL cho diffusion policy** (không cần đạo hàm qua chuỗi khử nhiễu hay tính likelihood) vì BC không bao giờ bị đạo hàm.

Kết quả: tác vụ đặt nấm lên khăn từ <50% → khóa đúng hành vi sau **25 episode**; nhiều diffusion policy và VLA từ <50% → 90–100% trong **30–90 phút** RL trực tuyến. ByteDance tái hiện độc lập trên tác vụ hai tay chính xác.

## Nửa sau: BC có phải tiền huấn luyện đúng cho RL?
Nếu demo chưa từng có "cầm bình xịt" thì BC không bao giờ biểu đạt hành vi đó. Thêm nhiễu kiểu ε-greedy tạo **đánh đổi**: khám phá nhiều thì đa dạng nhưng hiệu năng giảm; khám phá ít thì giữ hiệu năng nhưng không thêm gì. Giải pháp Bayes: **ước lượng bất định về hành vi người demo và khám phá tỉ lệ thuận với nó**: chắc chắn ở đâu thì khóa lại, không chắc ở đâu thì mở rộng. Cùng hiệu năng ban đầu với BC, nhưng sau RL đạt ~75% so với <50%.

## Câu hỏi tự suy nghĩ
1. Vì sao khám phá trong không gian nhiễu "an toàn" hơn trong không gian hành động?
2. DSRL có điều kiện tiên quyết gì về policy BC?
3. Liên hệ với vấn đề mở số 8 ở L11 (phá trần imitation).
