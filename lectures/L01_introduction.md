# L01. Giới thiệu Robot Learning

> **Sau bài này bạn sẽ:** hiểu vì sao robot vẫn "vụng về" dù AI đã giải toán và viết code giỏi; phân biệt robotics cổ điển (sense–plan–act) với robot learning; nắm bức tranh tổng thể của khóa.
>
> Video: [Lecture 1](https://www.youtube.com/watch?v=X0k14u6pSxw) · Bài tập tuần này: [ex01_pytorch](../exercises/ex01_pytorch/)

## 1. Mục tiêu và cách tổ chức khóa (ETH 2026)

Bốn mục tiêu của khóa:
1. **Nắm vững nền tảng**: imitation learning, reinforcement learning, policy learning.
2. **Kỹ năng thực hành**: triển khai trong mô phỏng và trên robot thật.
3. **Mô hình tiên phong**: foundation model cho robot (VLA, world model).
4. **Thiết kế hệ thống**: pipeline có thể mở rộng cho nhận thức, điều khiển, suy luận.

Cách học ở ETH: mỗi tuần một bài giảng + thảo luận 3 paper (một nhóm trình bày và bảo vệ, một nhóm đóng vai "reviewer khó tính"), 4 bài tập cá nhân (PyTorch, Control & MDP, Imitation, RL) trên cánh tay SO-100/SO-101 mô phỏng, rồi dự án nhóm trên đội 50 robot SO-101 thật. Điểm: thuyết trình paper 20%, bài tập 40%, dự án 40%. Lời khuyên của giảng viên: *mạng nơ-ron cần thời gian để huấn luyện, đừng để đến đêm trước hạn nộp.*

## 2. Robot trong lịch sử: từ "sense–plan–act" đến học từ dữ liệu

**Shakey (SRI/Stanford, 1966)** là robot đầu tiên tự **lập kế hoạch** thay vì chạy kịch bản: camera để phân tích cảnh, cảm biến chạm, vòng lặp **sense → plan → act**. Thuật toán tìm đường A\* ra đời chính để phục vụ Shakey, và nó có thể "nghĩ" hàng chục phút cho một bước đi.

**Robot công nghiệp (1970–1990)** dùng cùng triết lý: cảm nhận → lập kế hoạch hình học trên bản đồ đã biết → thực thi rất chính xác. Thành công rực rỡ trong nhà máy lắp ráp ô tô, nhưng chỉ vì môi trường được **cấu trúc hoàn toàn**. Chúng là các máy trạng thái "mù", không thích nghi khi có gì thay đổi.

**Khi ước lượng trạng thái thất bại**: tại DARPA Robotics Challenge 2015, các robot đắt tiền nhất vẫn ngã vì chúng giả định biết gần như hoàn hảo trạng thái thế giới. Lệch vài cm là thảm họa. Mục tiêu của khóa: **vượt qua giả định "thế giới đóng"** bằng thuật toán học từ dữ liệu.

## 3. Nghịch lý Moravec (1988)

> Suy luận cấp cao (cờ vua, toán) lại dễ với máy; kỹ năng cảm giác–vận động mà một đứa trẻ làm dễ dàng lại cực khó.

Lý do: không có "internet" nào chứa dữ liệu *cách cầm chai và uống nước*. Ví dụ từ chính giảng viên: robot PR2 năm 2019 ước lượng tư thế cầm cốc từ đám mây điểm, trượt quai và… bóp nát cái cốc.

## 4. Định nghĩa Robot Learning

Robot learning là giao của **Robotics** (thế giới vật lý, giải pháp kỹ thuật) và **Machine Learning** (thế giới số, giải pháp dựa trên dữ liệu):

> Robot learning nghiên cứu các thuật toán giúp robot **học kỹ năng mới hoặc thích nghi với môi trường không cấu trúc** bằng cách học từ dữ liệu và kinh nghiệm, thay vì lập trình tường minh.

| "Cái gì" (trụ cột robotics) | "Bằng cách nào" (hộp công cụ ML) |
|---|---|
| Nhận thức (perception) | Imitation learning (L03) |
| Điều khiển (control) | Reinforcement learning (L04–L05) |
| | Học động lực học / world model (L08) |
| | Học biểu diễn (L06–L07, L09) |

**Câu hỏi thảo luận trong lớp:** máy rửa bát, robot phẫu thuật da Vinci, ChatGPT trên điện thoại, cái nào là robot? Máy rửa bát thay đổi thế giới vật lý (là robot nhưng không học); ChatGPT không có thân thể; da Vinci là điều khiển từ xa, không tự chủ. Robot learning muốn cả ba: độ tin cậy của đồ gia dụng, sự khéo léo của robot phẫu thuật, và khả năng suy luận của foundation model.

## 5. Vì sao đến giờ mới bùng nổ?

- **Phần cứng đã có từ lâu**: năm 2007 robot PR1 (Stanford) đã dọn phòng được, nhưng **bằng điều khiển từ xa**. Thiếu là "bộ não", không phải cơ khí. "Một nền tảng robot không có bộ não chỉ là con rối."
- **Phần cứng mới rẻ và đa dạng**: humanoid thương mại (Unitree, Figure, 1X, Agility…), GPU mạnh.
- **Quy mô dữ liệu đã thay đổi AI**: thời gian một người đọc hết tập huấn luyện ≈ **2 năm** (ImageNet), **60 năm** (GPT-2), **90.000 năm** (Llama 3). Robotics chưa có dữ liệu ở quy mô này. Đây là nút thắt số một.

## 6. Robot learning ở thời foundation model

Ý tưởng: coi điều khiển robot là **mô hình hóa chuỗi đa phương thức**. Ảnh, chữ và hành động đều là token; một transformer dự đoán token hành động tiếp theo, giống LLM dự đoán từ tiếp theo.

```
[ảnh camera] [“nhặt quả táo đỏ”] [trạng thái khớp]  →  Transformer  →  [a_t, a_{t+1}, …, a_{t+H}]
```

Bốn khác biệt khiến công thức NLP không áp dụng thẳng cho robot (nhắc lại ở L09):
1. **Dữ liệu khan hiếm, đắt**.
2. **Không đồng nhất**: mỗi robot có cảm biến, không gian hành động, tần số điều khiển khác nhau.
3. **Thời gian thực**: không thể chờ một phút để API trả về hành động tiếp theo.
4. **Đánh giá tốn kém**: thử trên robot thật mất hàng giờ.

## 7. Hai cách học chính và điểm khác biệt với ML thường

| | Imitation Learning (L03) | Reinforcement Learning (L04–05) |
|---|---|---|
| Tín hiệu học | Demo chuyên gia: cặp (o, a) | Hàm thưởng r(s, a) |
| Bài toán | Học có giám sát | Tối ưu qua thử–sai |
| Ưu | Đơn giản, ổn định | Có thể vượt chuyên gia, tự sửa lỗi |
| Nhược | Cần demo tốt, sai số tích lũy | Cần nhiều tương tác, thiết kế thưởng khó |

**Dữ liệu robot không i.i.d.** Phân loại nhầm ảnh mèo thành chó không làm con mèo thay đổi; nhưng robot chọn sai hành động thì **thế giới thay đổi** và quan sát tiếp theo khác hẳn. Đây là gốc rễ của nhiều khó khăn trong cả khóa.

## 8. Lộ trình khóa

| Tuần | Bài | Câu hỏi trung tâm |
|---|---|---|
| 2 | L02 Control & MDP | Robot chuyển động thế nào? Mô tả bài toán quyết định ra sao? |
| 3 | L03 Imitation | Bắt chước chuyên gia thế nào cho đúng? |
| 4–5 | L04–L05 RL | Tối ưu hành vi qua thử–sai? |
| 6–7 | L06–L07 | Biểu diễn phân phối hành động đa mode, chuỗi dài? |
| 8 | L08 World models | Học mô hình thế giới để tưởng tượng và lập kế hoạch? |
| 9–10 | L09–L10 | Policy tổng quát (VLA), suy luận, test-time compute |
| 11 | L11 | Còn gì chưa giải được, và làm nghiên cứu thế nào? |

## 🧠 Tự kiểm tra
1. Vì sao "cầm cốc" khó hơn "chơi cờ" với máy?
2. Vì sao robot công nghiệp thành công trong nhà máy nhưng thất bại trong bếp nhà bạn?
3. Giải thích vì sao dữ liệu robot không i.i.d. và hệ quả.
4. Bốn khác biệt khiến "công thức LLM" khó áp dụng cho robot là gì?

<details><summary>Gợi ý đáp án</summary>

1. Không gian liên tục nhiều chiều, tiếp xúc khó mô hình hóa, không có dữ liệu internet về vận động, cần phản hồi thời gian thực.
2. Nhà máy là môi trường cấu trúc, biết trước bản đồ; bếp thì vật thể lạ, thay đổi liên tục, ước lượng trạng thái không hoàn hảo.
3. Hành động quyết định trạng thái kế tiếp → phân phối đầu vào phụ thuộc chính policy → lỗi tích lũy.
4. Dữ liệu khan hiếm; dữ liệu không đồng nhất giữa robot; yêu cầu thời gian thực; đánh giá đắt.
</details>

## Đọc thêm
- Moravec, *Mind Children*, 1988 (nghịch lý Moravec).
- Levine et al., *End-to-End Training of Deep Visuomotor Policies*, JMLR 2016.
- Sutton, *The Bitter Lesson*, 2019 (bài luận ngắn, nên đọc ngay).
- Bài khách mời gợi ý đọc trước: [Ted Xiao: Ba kỷ nguyên của robot learning](../guest_lectures/G06_ted_xiao.md) (lịch sử từ bên trong Google).
