# G10. Lucas Beyer: Vision trong thời đại LLM

> **Tuần 11** · Lucas Beyer (Meta Superintelligence Labs; đồng tác giả ViT, SigLIP, PaliGemma) · [Video](https://youtu.be/0XB7fNS_ONg) · Đọc kèm: [L07](../lectures/L07_sequence_modeling_transformers.md), [L09](../lectures/L09_generalist_policies_vla.md)

"Có lẽ là bài ít robotics nhất trong khóa robot learning", nhưng là **tiền sử của mọi VLA**: VLA xây trên VLM, nhiều cái trên chính **PaliGemma**. Mục tiêu dài hạn của ông: một robot mà người không biết kỹ thuật cũng dạy được mọi việc, không cần lập trình, và nhận thức tổng quát bền vững vẫn là chìa khóa.

**Đo nhận thức tổng quát**: VTAB: pretraining tùy ý, rồi thích nghi với danh sách dài task đa dạng, mỗi task vài ví dụ, lấy trung bình.

Công thức tổng thể: **pre-train → mid-train → fine-tune → RL-tune**.

## Pretraining
- Tái hiện nhiều phương pháp self-supervised: **không phương pháp nào thắng nhất quán**, nhưng **model lớn hơn luôn tốt hơn**. Hiệu năng pretraining và hiệu năng downstream **gần như không tương quan giữa các phương pháp**: bài học nên mang sang robot.
- Muốn chọn model phải đánh giá; đánh giá cần ví dụ có label; vậy sao không đưa ít ví dụ có label vào pretraining? ⇒ chuyển sang **pretraining có giám sát quy mô lớn**.
- **Biểu đồ BiT**: mở rộng model trên ImageNet-1M gần như vô ích; tăng dữ liệu 15× rồi 20× nữa thì khác hẳn. Cần **cả ba**: model lớn hơn, dữ liệu lớn hơn, **train lâu hơn**, mỗi cái hàng bậc độ lớn. Thiếu một thì được ít; chỉ một thì gần như không gì (ResNet-50 trên dữ liệu gấp 10 với lịch cũ còn tệ hơn).
- **Biểu đồ yêu thích**: 8 tuần-GPU đầu đường cong phẳng lì, ai hợp lý cũng sẽ dừng; nhìn tới 8 tháng-GPU thì vẫn đang tăng. "May mà chúng tôi không hợp lý."

## CLIP, SigLIP và chống lọc dữ liệu
- SigLIP đơn giản hóa CLIP thành **quyết định nhị phân từng cặp** (sigmoid).
- Lọc dữ liệu theo tiếng Anh/ImageNet làm số đẹp hơn nhưng model nhầm tháp Milad (Tehran) thành tháp CN (Toronto). Họ vận động **ngừng lọc** để giữ khái niệm toàn cầu.
- **CLIP không học quan hệ** ("bên trái", "đang ngồi") vì trong batch chỉ cần đủ để chọn đúng cặp. Sửa: **thêm loss chú thích (captioning)**. SigLIP 2 có, nên dùng SigLIP 2.
- **Bài học số một: HÃY NHÌN DỮ LIỆU.** Benchmark quan hệ ("con ngựa ăn cỏ" vs "cỏ ăn con ngựa") giải được mà không cần ảnh; một model chú thích *mù* cũng đạt điểm cao.

## Mid-training (PaliGemma)
Ghép encoder ảnh + LLM, cài các **kỹ năng cốt lõi** mà pretraining không cho: chú thích, **OCR**, hỏi có/không vật, đảo hỏi–đáp, phát hiện, phân đoạn, chú thích vùng (nhiều cái thêm vào để hợp task robot). Biến mọi task thành chữ: bounding box thành token tọa độ (~1024 bin); mask phân đoạn thành token **VQ-VAE**. Đây cũng là nơi mở rộng độ phân giải, độ dài video.

## Fine-tuning và kết luận
Fine-tuning trên hỗn hợp task ⇒ **chuyển giao kỹ năng** (học phân đoạn ảnh thường + hỏi–đáp ảnh vệ tinh ⇒ phân đoạn được ảnh vệ tinh).

"Công thức này **phần nào đã giải quyết nhận thức**." Các paper "VLM bị mù" (đếm giao điểm đường kẻ): chỉ cần sinh **128 ví dụ**, fine-tuning PaliGemma đạt 95–96%. 128 ví dụ không dạy được kỹ năng, nhưng đủ dạy **người dùng muốn gì**. Lời khuyên: với mọi task *nhận thức*, dành một buổi chiều thu vài trăm ví dụ, fine-tuning VLM tốt, chỉnh learning rate là chạy.

Công thức **không** giải quyết: **reasoning** và **planning** ("robot, pha cho tôi cappuccino"). Đó là phần robot learning phải làm.

## Hỏi–đáp đáng nhớ
Augmentation chỉ mua được ~1 bậc độ lớn dữ liệu; có thể thì hãy lấy thêm dữ liệu. Luôn **khử trùng lặp** dữ liệu đánh giá khỏi pretraining.

## Câu hỏi tự suy nghĩ
1. "Cần cả ba trục" áp dụng cho robot thế nào? Trục nào robot đang thiếu nhất?
2. Bạn sẽ "nhìn dữ liệu" robot của mình theo cách nào trước khi training?
