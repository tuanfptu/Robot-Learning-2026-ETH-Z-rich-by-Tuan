# G02. Danfei Xu: Dữ liệu người làm nền móng cho Robot Learning

> **Tuần 3** · Danfei Xu (Georgia Tech & NVIDIA) · [Video](https://youtu.be/qvTP6T5oq1w) · Đọc kèm: [L03](../lectures/L03_imitation_learning.md), [L09](../lectures/L09_generalist_policies_vla.md)

## Ý chính
Giả thuyết: **năng lực robot có thể mở rộng bằng dữ liệu kinh nghiệm của con người**, vì LLM/VLM thành công nhờ dữ liệu tự nhiên, còn robot vẫn sống bằng teleop.

**Tam giác robot learning**: nguồn dữ liệu – thuật toán/model – hệ thống vật lý. Không đổi được một góc mà không ảnh hưởng hai góc kia. Teleop **trói cả ba**: dữ liệu chỉ có khi người điều khiển *một robot cụ thể*, policy chỉ chạy trên phần cứng đó, robot mới phải thu lại từ đầu.

## Các công trình
**EgoMimic.** Thu dữ liệu người góc nhìn thứ nhất bằng kính **Project Aria**, không cần robot, coi **người là một thân thể khác**. Hai khoảng cách phải lấp:
- *Thân thể/góc nhìn*: dựng tay robot giống người và **gắn cùng kính Aria lên robot** ⇒ camera và góc nhìn khớp.
- *Hệ quy chiếu di động*: đầu người luôn chuyển động; dùng SLAM của Aria đưa trajectory tay về hệ quy chiếu cố định.
Rồi chỉ cần BC trên dữ liệu gộp. **Kết quả mở rộng**: thêm dữ liệu người trên nền dữ liệu robot tăng hiệu năng rõ rệt; người demo **nhanh gấp tới 10 lần** teleop.

**EgoBridge.** Mục tiêu zero-shot: robot làm được việc *chỉ có trong dữ liệu người*. Thực tế biểu diễn của người và robot tạo **hai cụm tách rời**. Dùng **optimal transport** (một loss khớp distribution khả vi trên cặp observation–action) kéo hai distribution lại gần. Dấu hiệu sớm: task ngăn kéo mà dữ liệu robot chỉ phủ một góc phần tư, policy giải được vùng không có dữ liệu robot.

**EMMA.** Cùng ý tưởng cho **manipulation di động** (đi siêu thị lấy đồ): với cùng thời gian thu, teleop đế cố định + dữ liệu người di động thắng teleop di động xa.

## Hướng mở
- Video góc nhìn thứ nhất **không phải** kinh nghiệm cảm giác–vận động (thiếu xúc giác, lực) và thiếu context quyết định.
- Làm robot giống người hơn (thân trên + bàn tay 22 DoF).
- **Lật ngược kim tự tháp dữ liệu**: foundation model robot *càng mạnh* thì dữ liệu người *càng hữu ích* (bằng chứng cùng Physical Intelligence).
- **EgoVerse**: hạ tầng chung, ~1.300 giờ dữ liệu người, kiểm chứng trên ba robot ở ba trường.

## Hỏi–đáp đáng nhớ
Chưa estimate lực từ video; lực là bài toán truyền qua cả vật, không chỉ đầu ngón tay. Hiện tại làm dữ liệu người "giống robot" (đồng bộ tốc độ, giữ đầu yên); dài hạn muốn robot sinh hành vi giống người.

## Câu hỏi tự suy nghĩ
1. Vì sao gắn cùng loại kính lên robot lại quan trọng?
2. Optimal transport khác gì với chỉ trộn dữ liệu người và robot?
3. Liên hệ "lật ngược kim tự tháp" với "test-time compute khuếch đại những gì model đã biết" (L10).
