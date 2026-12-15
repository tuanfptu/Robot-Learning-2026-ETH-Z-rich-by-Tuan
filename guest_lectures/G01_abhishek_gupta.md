# G01. Abhishek Gupta: Simulation cho manipulation robot, mà không khổ

> **Tuần 2** · Abhishek Gupta (University of Washington) · [Video](https://youtu.be/aG8NPTPhwkE) · Đọc kèm: [L02](../lectures/L02_control_and_mdp.md), [L05](../lectures/L05_reinforcement_learning_2.md), [L08](../lectures/L08_world_models.md)

## Ý chính trong một câu
Simulation là **"dữ liệu ngoài miền"** ("off-domain data is wrong data", không bao giờ tốt bằng dữ liệu thật trên robot nhưng vẫn hữu ích). Chi phí ẩn của simulation nằm ở *pipeline*, và bài nói lần lượt xóa ba chi phí đó.

## Bối cảnh
- Vision và ngôn ngữ lớn lên nhờ dữ liệu **thụ động** (không ai cố ý gõ internet ra). Robot chưa có dòng dữ liệu thụ động vì quá ít robot được triển khai. Teleop vẫn là thu thập *chủ động*, tốn tiền, thời gian.
- Simulation: rẻ (tính toán thay vì công người), có privileged information, reset dễ, reward dễ, chạy nhanh hơn thời gian thực, song song khổng lồ. Nhưng: dựng cảnh tốn hàng giờ, tạo hành vi tốn hàng giờ, rồi phải hiệu chỉnh (system identification) cho khớp thật.

## Ba phần
**1. Real-to-sim: tự sinh môi trường.** Quay video đi quanh bếp bằng iPhone → Gaussian splatting tái dựng hình học + ngoại hình → foundation model (Grounded SAM, GPT-4) phân đoạn bộ phận, đoán loại (tủ, ngăn kéo, tủ lạnh), gắn khớp bản lề ⇒ **cảnh tương tác có khớp nối**. Vài ngày công → vài phút.
*Lợi ích lớn nhất là đánh giá*: chạy policy train trên dữ liệu thật bên trong bản dựng; đo **tương quan Pearson** và **vi phạm thứ hạng (MMRV)** giữa simulation và thật. Không hoàn hảo nhưng giữ được thứ tự: tốt hơn trong simulation thì tốt hơn ngoài đời.

**2. RL không cần thiết kế reward: reset là đặc quyền.** Không thể "dịch chuyển tức thời" thế giới thật nhưng simulation thì được. Thay vì exploration từ một state đầu cố định (mò kim đáy bể), **reset gần đích, rồi lùi xa dần**. Với lắp ráp: "lắp ráp qua tháo rời" (bắt đầu từ sản phẩm hoàn chỉnh, thêm noise ngược). Kết quả: hành vi giàu tiếp xúc chỉ từ **sparse reward, không demo, không reward shaping**, cùng một code cho mọi task, input duy nhất là model CAD.

**3. Sim-to-real không cần system identification.** Simulation sai ở chi tiết tiếp xúc, lực nhưng **đúng ở cấu trúc tổng thể** (nhặt chân bàn, cắm, xoay). Nên: **pretraining world model trong simulation, đóng băng phần tầm xa, chỉ thích nghi phần dự đoán tầm ngắn bằng dữ liệu thật** thu tự động. ~15 phút dữ liệu thật biến policy hụt thành lắp đồ nội thất hoàn chỉnh.

## Hỏi–đáp đáng nhớ
- Định nghĩa "gần đích" cho reset ngoài bài toán lắp ráp vẫn là vấn đề mở.
- Estimate tính chất vật lý (ma sát, độ mềm) bằng cách chọc thử **kém hiệu quả hơn** chỉ cần randomize trong khoảng hợp lý + policy thích nghi.

## Câu hỏi tự suy nghĩ
1. Vì sao "dữ liệu sai" vẫn có ích? Khi nào nó có hại?
2. Reset gần đích liên hệ thế nào với curriculum learning?
3. Tách world model thành phần tầm xa và tầm ngắn dựa trên giả định gì về sai số simulation?
