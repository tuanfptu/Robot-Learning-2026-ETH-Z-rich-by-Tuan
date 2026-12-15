# G10. Lucas Beyer: Thị giác trong thời đại LLM

> **Tuần 11** · Lucas Beyer (Meta Superintelligence Labs; đồng tác giả ViT, SigLIP, PaliGemma) · [Video](https://youtu.be/0XB7fNS_ONg) · Đọc kèm: [L07](../lectures/L07_sequence_modeling_transformers.md), [L09](../lectures/L09_generalist_policies_vla.md)

"Có lẽ là bài ít robotics nhất trong khóa robot learning", nhưng là **tiền sử của mọi VLA**: VLA xây trên VLM, nhiều cái trên chính **PaliGemma**. Mục tiêu dài hạn của ông: một robot mà người không biết kỹ thuật cũng dạy được mọi việc, không cần lập trình, và nhận thức tổng quát bền vững vẫn là chìa khóa.

**Đo nhận thức tổng quát**: VTAB: tiền huấn luyện tùy ý, rồi thích nghi với danh sách dài tác vụ đa dạng, mỗi tác vụ vài ví dụ, lấy trung bình.

Công thức tổng thể: **pre-train → mid-train → fine-tune → RL-tune**.

## Tiền huấn luyện
- Tái hiện nhiều phương pháp tự giám sát: **không phương pháp nào thắng nhất quán**, nhưng **mô hình lớn hơn luôn tốt hơn**. Hiệu năng tiền huấn luyện và hiệu năng downstream **gần như không tương quan giữa các phương pháp**: bài học nên mang sang robot.
- Muốn chọn mô hình phải đánh giá; đánh giá cần ví dụ có nhãn; vậy sao không đưa ít ví dụ có nhãn vào tiền huấn luyện? ⇒ chuyển sang **tiền huấn luyện có giám sát quy mô lớn**.
- **Biểu đồ BiT**: mở rộng mô hình trên ImageNet-1M gần như vô ích; tăng dữ liệu 15× rồi 20× nữa thì khác hẳn. Cần **cả ba**: mô hình lớn hơn, dữ liệu lớn hơn, **huấn luyện lâu hơn**, mỗi cái hàng bậc độ lớn. Thiếu một thì được ít; chỉ một thì gần như không gì (ResNet-50 trên dữ liệu gấp 10 với lịch cũ còn tệ hơn).
- **Biểu đồ yêu thích**: 8 tuần-GPU đầu đường cong phẳng lì, ai hợp lý cũng sẽ dừng; nhìn tới 8 tháng-GPU thì vẫn đang tăng. "May mà chúng tôi không hợp lý."

## CLIP, SigLIP và chống lọc dữ liệu
- SigLIP đơn giản hóa CLIP thành **quyết định nhị phân từng cặp** (sigmoid).
- Lọc dữ liệu theo tiếng Anh/ImageNet làm số đẹp hơn nhưng mô hình nhầm tháp Milad (Tehran) thành tháp CN (Toronto). Họ vận động **ngừng lọc** để giữ khái niệm toàn cầu.
- **CLIP không học quan hệ** ("bên trái", "đang ngồi") vì trong batch chỉ cần đủ để chọn đúng cặp. Sửa: **thêm mất mát chú thích (captioning)**. SigLIP 2 có, nên dùng SigLIP 2.
- **Bài học số một: HÃY NHÌN DỮ LIỆU.** Benchmark quan hệ ("con ngựa ăn cỏ" vs "cỏ ăn con ngựa") giải được mà không cần ảnh; một mô hình chú thích *mù* cũng đạt điểm cao.

## Mid-training (PaliGemma)
Ghép encoder ảnh + LLM, cài các **kỹ năng cốt lõi** mà tiền huấn luyện không cho: chú thích, **OCR**, hỏi có/không vật, đảo hỏi–đáp, phát hiện, phân đoạn, chú thích vùng (nhiều cái thêm vào để hợp tác vụ robot). Biến mọi tác vụ thành chữ: bounding box thành token tọa độ (~1024 bin); mặt nạ phân đoạn thành token **VQ-VAE**. Đây cũng là nơi mở rộng độ phân giải, độ dài video.

## Fine-tuning và kết luận
Tinh chỉnh trên hỗn hợp tác vụ ⇒ **chuyển giao kỹ năng** (học phân đoạn ảnh thường + hỏi–đáp ảnh vệ tinh ⇒ phân đoạn được ảnh vệ tinh).

"Công thức này **phần nào đã giải quyết nhận thức**." Các paper "VLM bị mù" (đếm giao điểm đường kẻ): chỉ cần sinh **128 ví dụ**, tinh chỉnh PaliGemma đạt 95–96%. 128 ví dụ không dạy được kỹ năng, nhưng đủ dạy **người dùng muốn gì**. Lời khuyên: với mọi tác vụ *nhận thức*, dành một buổi chiều thu vài trăm ví dụ, tinh chỉnh VLM tốt, chỉnh learning rate là chạy.

Công thức **không** giải quyết: **suy luận** và **lập kế hoạch** ("robot, pha cho tôi cappuccino"). Đó là phần robot learning phải làm.

## Hỏi–đáp đáng nhớ
Augmentation chỉ mua được ~1 bậc độ lớn dữ liệu; có thể thì hãy lấy thêm dữ liệu. Luôn **khử trùng lặp** dữ liệu đánh giá khỏi tiền huấn luyện.

## Câu hỏi tự suy nghĩ
1. "Cần cả ba trục" áp dụng cho robot thế nào? Trục nào robot đang thiếu nhất?
2. Bạn sẽ "nhìn dữ liệu" robot của mình theo cách nào trước khi huấn luyện?
