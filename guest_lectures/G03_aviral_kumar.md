# G03. Aviral Kumar: Tái hiện công thức LLM trong Robot Learning

> **Tuần 4** · Aviral Kumar (CMU & Google DeepMind) · [Video](https://youtu.be/fHHLmTu9sFk) · Đọc kèm: [L03](../lectures/L03_imitation_learning.md), [L04](../lectures/L04_reinforcement_learning_1.md), [L05](../lectures/L05_reinforcement_learning_2.md), [L10](../lectures/L10_embodied_reasoning_test_time.md)

## Ý chính
Công thức LLM là **pre-train → mid-train → post-train**; robot mới làm một bản "biếm họa" của nó.

| | LLM | Robot hiện nay |
|---|---|---|
| Pre-train | sinh văn bản internet bất kỳ (không phải policy tối ưu) | BC trên demo expert, thật ra giống *instruction tuning*, tức là post-training |
| Mid-train | dạy hành vi giúp tự cải thiện về sau (chuỗi reasoning dài, tìm kiếm, quay lui) | **không có tương đương** |
| Post-train | RL từ rollout tự động | fine-tuning trên thêm demo người |

Theo ông, **pretraining robot hiện chưa làm đúng**: VLA nên modeling nhiều mode hành vi, không chỉ lát cắt hẹp của expert.

## Mid-training cho robot = dữ liệu phục hồi và sửa lỗi
Demo expert chỉ cho thấy lời giải tối ưu, kém cho generalization. Giao thức: train policy gốc, triển khai, người can thiệp theo cấu trúc **phục hồi rồi sửa**: kéo tay robot lùi về state tốt trước đó, rồi mới chỉ động tác đúng (tương tự LLM quay lui và tự sửa).

**Vì sao hiệu quả (lập luận thể tích):** từ state ngoài distribution, tập state tốt để *lùi về* rất rộng, còn tập state từ đó vẫn hoàn thành được task thì hẹp. Bắt chước phục hồi dễ hơn hẳn bắt chước sửa lỗi. Robot thử lại ⇒ giảm compounding error.

**Test-time scaling cho robot**: trục x là số lần phục hồi trong một rollout, trục y là success rate, tăng tuyến tính, giống biểu đồ "nghĩ lâu hơn" của OpenAI o1, nhưng trong **action space** thay vì token.

Số liệu: đạt tỉ lệ treo áo ngang ALOHA Unleashed với **5 giờ** dữ liệu so với **89 giờ** demo expert; khác HG-DAgger ở chỗ HG-DAgger giải tiếp *từ chỗ robot đang đứng*, không quay lui.

## Post-training: Policy-Agnostic RL (PA-RL)
Khó làm RL với diffusion/flow/transformer policy (không đạo hàm dễ qua chuỗi denoising, action được sampling). Giải pháp tách hai bước:
1. **Tối ưu chính các "hạt" action** theo Q: lấy K action, giữ M có Q cao nhất, rồi leo gradient theo $`\nabla_a Q(s,a)`$.
2. **Chưng cất** các action đã tối ưu trở lại policy bằng loss maximum likelihood thông thường.
RL diễn ra trên action, không trên policy ⇒ không phụ thuộc loại policy. Kết quả: **fine-tuning OpenVLA tự động trên WidowX thật trong 40 phút**, không demo.

## Câu hỏi tự suy nghĩ
1. Vì sao "phục hồi" dễ bắt chước hơn "sửa lỗi"? Vẽ hình phễu state.
2. PA-RL liên hệ thế nào với CEM và QT-Opt ở L04?
3. Theo bạn, "pretraining đúng" cho robot nên trông thế nào?
