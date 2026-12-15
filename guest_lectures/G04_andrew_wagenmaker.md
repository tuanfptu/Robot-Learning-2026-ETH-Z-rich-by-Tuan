# G04. Andrew Wagenmaker: Robot học từ kinh nghiệm

> **Tuần 5** · Andrew Wagenmaker (UC Berkeley) · [Video](https://youtu.be/CPmTpXA5azw) · Đọc kèm: [L05](../lectures/L05_reinforcement_learning_2.md), [L06](../lectures/L06_generative_models.md)

## Ý chính
Học là ủi áo: xem video, rồi **tự thử**, lần đầu chẳng giỏi. Mỗi nguồn dữ liệu trước (simulation, video internet, demo người) đều thiếu. **Trở ngại cốt lõi là exploration**: exploration RL thông thường ("từ state bất kỳ, làm action bất kỳ") không bao giờ tìm ra "cầm bình xịt" sau một triệu lần trên robot thật. Người exploration có cấu trúc: từ state này, một trong khoảng ba việc hợp lý.

## DSRL: exploration trong không gian noise
Policy BC diffusion/flow là ánh xạ **noise Gauss → action giống người demo**. Với các sample noise khác nhau, nó đã sinh ra một *tập nhỏ action hợp lý*. Vậy: **chuyển exploration từ action space sang không gian noise.** Học một **noise policy** và **noise critic** trên nền policy BC đóng băng; mỗi bước lấy noise, đẩy qua BC, thực thi.

Hệ quả:
- Exploration có cấu trúc, giống người **ngay từ episode đầu**.
- **Né rào cản RL cho diffusion policy** (không cần đạo hàm qua chuỗi denoising hay tính likelihood) vì BC không bao giờ bị đạo hàm.

Kết quả: task đặt nấm lên khăn từ <50% → khóa đúng hành vi sau **25 episode**; nhiều diffusion policy và VLA từ <50% → 90–100% trong **30–90 phút** RL trực tuyến. ByteDance tái hiện độc lập trên task hai tay chính xác.

## Nửa sau: BC có phải pretraining đúng cho RL?
Nếu demo chưa từng có "cầm bình xịt" thì BC không bao giờ biểu đạt hành vi đó. Thêm noise kiểu ε-greedy tạo **đánh đổi**: exploration nhiều thì đa dạng nhưng hiệu năng giảm; exploration ít thì giữ hiệu năng nhưng không thêm gì. Giải pháp Bayes: **estimate bất định về hành vi người demo và exploration tỉ lệ thuận với nó**: chắc chắn ở đâu thì khóa lại, không chắc ở đâu thì mở rộng. Cùng hiệu năng ban đầu với BC, nhưng sau RL đạt ~75% so với <50%.

## Câu hỏi tự suy nghĩ
1. Vì sao exploration trong không gian noise "an toàn" hơn trong action space?
2. DSRL có điều kiện tiên quyết gì về policy BC?
3. Liên hệ với vấn đề mở số 8 ở L11 (phá trần imitation).
