# L11. Biên giới nghiên cứu, các vấn đề mở và cách làm nghiên cứu

> **Sau bài này bạn sẽ:** nắm 13 vấn đề mở lớn của robot learning gom thành bốn trụ cột; biết cách chọn và gỡ lỗi một đề tài nghiên cứu; có danh sách ý tưởng dự án cuối khóa.
>
> Video: [Lecture 11](https://www.youtube.com/watch?v=90raNpc11tQ) · Khách mời: [Lucas Beyer](../guest_lectures/G10_lucas_beyer.md), [Dieter Fox](../guest_lectures/G11_dieter_fox.md)

## 1. "Robotics đã được giải quyết"? Chưa.

Video demo ấn tượng dễ khiến ta nghĩ vậy. Câu hỏi đúng: **ta thực sự đang giải bài toán gì?** Hai phe:

| Foundation model không thân thể | Model chuyên biệt có thân thể |
|---|---|
| ✅ dữ liệu quy mô internet, tổng quát rộng | ✅ gắn với vật lý, sensor thân thể |
| ❌ **thiếu nền tảng vật lý** (VLM tả được cái cốc trên bàn nhưng không thực sự hiểu đẩy rơi thì vỡ; video kiểu Sora trông thật nhưng vi phạm vật lý) | ❌ dữ liệu hẹp, tổng quát kém |

Con đường: **vòng lặp dữ liệu có thân thể (đa phương thức, không gian, thời gian, vật lý) ↔ foundation model** ⇒ agent không chỉ *mô tả* mà *reasoning và tương tác* với thế giới.

## 2. Mười ba vấn đề mở

**1. Backbone nào tốt nhất?** Ba phe, chưa ngã ngũ:
- **VLM**: tri thức ngữ nghĩa phong phú, generalization theo vật thể.
- **Video generative model**: hiểu dynamics thời gian, pretraining gần với việc policy phải làm (xem L08 và bài của Scott Reed).
- **"Đủ dữ liệu thật thì train từ đầu cũng được?"**

**2. Công thức dữ liệu nào?** (đáy = lớn nhất, rẻ nhất)
- Web → simulation → dữ liệu thật;
- Web → dữ liệu thật (bỏ simulation vì simulation cả thế giới quá khó);
- Video internet → video người góc nhìn thứ nhất → dữ liệu thật;
- Toàn dữ liệu thật.

**3. Thu dữ liệu thật quy mô lớn thế nào?** Nhiều giao diện: tay cầm kiểu UMI, găng tay, puppeteering hai tay, VR. Đánh đổi **khả năng mở rộng ↔ khớp phần cứng**: video góc nhìn thứ nhất ~10⁷ giờ (lệch thân thể nhiều nhất), thiết bị đeo ~10⁵ giờ, teleop ~10³ giờ (khớp nhất).

**4. Policy tổng quát *và* khéo léo.** Khéo léo cần điều khiển tần số cao + sensor đa phương thức (xúc giác); tổng quát cần foundation model lớn, chậm + di động. Hai thứ đang ở hai phe.

**5. Đuôi dài sensor robot.** Không thể chỉ "nhét xúc giác vào model đa phương thức" vì: **khan hiếm** (sensor xúc giác đắt, mong manh, chưa chuẩn hóa), **thiếu dữ liệu ghép cặp** (RGB + độ sâu + xúc giác + lực cùng lúc gần như không có), **không đồng nhất** giữa robot. Hướng thử: **ngôn ngữ làm chất kết dính** giữa các phương thức (FuSe: fine-tuning VLA để hiểu "nhặt vật có cảm giác mềm").

**6. Khi nào và làm sao robot nên reasoning?** Theo độ tự tin:
- Trong distribution: **policy phản xạ** ~50 Hz, không reasoning.
- Gần distribution / tự tin thấp: **phát hiện bất định → tăng test-time compute**.
- Ngoài distribution: **leo thang / dừng / hỏi người**.

**7. Tự nhận thức (introspection).** Mục trên giả định model biết khi nào mình không chắc, một giả định rất lớn. Model lớn giỏi pattern completion nhưng **hiệu chuẩn kém về năng lực của chính mình**; tình huống mới có thể *trông* quen. Với robot, thất bại đến từ quá nhiều trục (vật, môi trường, thân thể, task, noise sensor).

**8. Phá trần imitation.** Policy imitation bị giới hạn bởi demo. Ví dụ đồ thị 3 nút: dữ liệu chỉ có 1→2 và 2→3, model lớn cỡ nào cũng không biết có đường tắt 1→3. **Offline RL có thể "khâu" các trajectory dưới tối ưu** và tìm ra 1→3. "Làm RL hoạt động ở quy mô lớn cho robot có lẽ là một trong những việc có tác động lớn nhất bạn có thể làm."

**9. Bánh đà dữ liệu.** Triển khai nhiều → nhiều dữ liệu → học tốt hơn → robot giỏi hơn → triển khai nhiều hơn. Khó khăn: trộn **demo expert** (chất lượng cao, trên đa tạp, đắt, giới hạn bởi kỹ năng người) với **rollout tự động** (rẻ, có cả thất bại, noise, ngoài đa tạp) bằng imitation ngây thơ không chạy: lệch distribution và lệch thời gian (tần số, độ dài, độ mượt). Cần thuật toán mới (đánh weights, căn chỉnh, học kết hợp). Nguyên tắc: **đừng bao giờ vứt dữ liệu thật**.

**10. Học suốt đời.** Hiện nay: train → đóng băng → triển khai → hy vọng tổng quát. Mong muốn: cải thiện theo thời gian từ mọi kinh nghiệm, không quên thảm họa.

**11. Thích nghi nhanh / học trong context.** Robot thất bại *ngay lúc này* thì sao? Muốn phục hồi tại chỗ, không train lại, bằng: **lệnh sửa bằng lời** ("kẹp lệch trái một chút"), **demo của chính robot trong context**, **demo của người/robot khác trong context**.

**12. Một model thống nhất cho mobile manipulation.** Hiện nay: SLAM + bản đồ → định vị → planning đường → **chuyển cứng** → VLA manipulation. Câu hỏi: biểu diễn môi trường nào (bản đồ metric, Gaussian splat, topo, scene graph, BEV, hay **một video đi dạo bằng iPhone** đưa vào context)? Thay SLAM bằng định vị ngầm? Điều khiển toàn thân?

**13. Bộ nhớ quy mô lớn.** Robot sinh luồng kinh nghiệm đa phương thức liên tục. Lưu gì, ở thang thời gian nào (video dày cho ngắn hạn, sự kiện ngữ nghĩa cho dài hạn), khi nào ghi, quên gì, truy xuất thế nào?

**Bước đầu từ nhóm giảng viên:** VLMaps (gộp embedding VLM vào bản đồ 3D, điều hướng zero-shot theo vocabulary mở), LeLaN (điều hướng không bản đồ học từ video YouTube), tự cải thiện bằng foundation model đề xuất và chấm task, PALO (thích nghi task dài chỉ từ **5 demo** bằng tìm kiếm trong không gian ngôn ngữ, so với ~100 demo khi fine-tuning).

## 3. Bốn trụ cột

| **Reasoning có thân thể thông minh** | **Manipulation di động khéo léo** | **Học suốt đời** | **Thích nghi nhanh** |
|---|---|---|---|

Đây là những gì "thực sự cần giải để robot hoạt động, không chỉ cho một video demo".

## 4. Làm nghiên cứu robot learning thế nào

**Sự thật phũ phàng:**
1. Hầu hết nghiên cứu là **gia tăng** (xe tự lái ngày nay dựa trên ~40 năm từ ALVINN).
2. Hầu hết ý tưởng không thành paper: **10 ý tưởng → 5 thí nghiệm → 2 kết quả thú vị → 1 paper** (đã là tỉ lệ tốt).
3. Hầu hết paper không trường tồn.
4. **Ý tưởng có tác động nhất thường đơn giản nhất, vì đơn giản thì mở rộng được.** Cần 17 bộ phận mới chạy? Tìm bản đơn giản đạt 80%.

**Công thức chọn đề tài:**
1. **Bài toán quan trọng.**
2. **Kế hoạch tấn công.** Cần cả hai. Hai kiểu hỏng: "chữa ung thư" (quan trọng nhưng làm sao?) và "tăng 1% trên LIBERO" (benchmark simulation hẹp, đã bão hòa, không thay đổi gì quan trọng). Hỏi: *nếu thành công, cộng đồng làm được gì mà trước đó không làm được?*
3. **Hào hứng.** Không hào hứng thì chỉ là công việc.
4. **Tự làm reviewer số 2.** Lý do có khả năng nhất khiến ý tưởng thất bại là gì? Trả lời thật lòng mà vẫn tin thì làm. Bảo vệ tài nguyên quý nhất: **thời gian**.

**Hai phong cách:**

| Dựa trên phương pháp | Dựa trên bài toán |
|---|---|
| "Video diffusion vừa ra, áp dụng vào manipulation robot… bằng cách nào đó" | "Làm sao VLA của tôi chạy với góc camera mới?" |

Cả hai đều có thể tạo tác động, nhưng **dựa trên bài toán an toàn hơn** cho nghiên cứu sinh: phương pháp này hỏng thì thử phương pháp khác, vẫn đang tấn công bài toán quan trọng.

**Gỡ lỗi nghiên cứu:** bắt đầu từ thứ **chắc chắn phải chạy** rồi tăng độ khó dần (ví dụ: thử overfit một batch trước). Bắt đầu ở độ phức tạp tối đa mà thất bại thì bạn không biết lỗi ở đâu.

**Chia sẻ nghiên cứu:** công bố code, dữ liệu, checkpoint; viết blog; trình bày rõ. (Đó cũng là tinh thần của repo này.)

---

## 5. Gợi ý dự án cuối khóa (CPU hoặc 1 GPU)

| # | Dự án | Bài liên quan |
|---|---|---|
| 1 | So sánh MSE-BC, GMM, Diffusion, Flow trên môi trường multi-modal (mở rộng ex06) theo lượng dữ liệu | L03, L06 |
| 2 | DAgger vs HG-DAgger với "expert người" giả lập có noise và trễ | L03 |
| 3 | PPO vs SAC trên `Pendulum-v1` / MuJoCo `HalfCheetah`, phân tích sample efficiency, ≥ 3 seed | L05 |
| 4 | World model + CEM, thêm ensemble giảm model bias; so với SAC cùng số sample | L08 |
| 5 | Offline RL "trajectory stitching": tái hiện ví dụ đồ thị 1→2→3 trên gridworld, so BC và Q-learning offline | L04, L11 |
| 6 | Fine-tuning SmolVLA/π0 bằng LeRobot trên dữ liệu SO-100 cộng đồng, đánh giá trong simulation | L09 |
| 7 | Best-of-N với verifier học được trên ex09, vẽ đường "số sample ↔ success rate" | L10 |
| 8 | Làm lại homework 2–4 gốc của ETH trên MuJoCo (SO-100) | tất cả |

Mỗi dự án nên có: câu hỏi nghiên cứu rõ, baseline, ≥ 3 seed, biểu đồ có khoảng tin cậy, phân tích thất bại.

## Paper thảo luận tuần này (ETH)
- LeCun, *A Path Towards Autonomous Machine Intelligence*, 2022.
- Sutton, *The Bitter Lesson*, 2019.
- Brooks, *Intelligence without Representation*, 1991.

## Đọc thêm
- Firoozi et al., *Foundation Models in Robotics: Applications, Challenges, and the Future*, 2023.
- Kress-Gazit et al., *Robot Learning as an Empirical Science: Best Practices for Policy Evaluation*, 2024.
- Huang et al., *Visual Language Maps for Robot Navigation* (VLMaps), ICRA 2023.
