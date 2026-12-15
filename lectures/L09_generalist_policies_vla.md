# L09. Generalist Robot Policies (Policy tổng quát, VLA)

> **Sau bài này bạn sẽ:** biết **ba thành phần** của một policy tổng quát: dữ liệu lớn (Open X-Embodiment), model lớn (Octo, CrossFormer, VLA từ VLM), đánh giá mở rộng được (SIMPLER); nắm các mẹo train VLA thực tế và "công thức VLA hiện nay".
>
> Video: Lecture 9 (playlist) · Bài tập: [ex09_mini_vla](../exercises/ex09_mini_vla/) · Khách mời: [Quan Vuong](../guest_lectures/G08_quan_vuong.md) (Physical Intelligence)

## 1. Từ specialist đến generalist

ACT và Diffusion Policy giỏi task khéo léo, multi-modal, nhưng là **specialist**: train lại cho mỗi robot, mỗi task. **Sao Bắc Đẩu**: một model điều khiển **nhiều robot, nhiều môi trường, nhiều task**, làm việc cạnh con người. Tương lai mong muốn: "**tải bộ não robot yêu thích về**" và robot làm được việc hợp lý ngay.

Template từ NLP/vision: một model train trên dữ liệu lớn đa dạng thắng các specialist (GPT-4V thay cho các model riêng cho dịch, phát hiện, chú thích ảnh). Bốn khác biệt làm công thức này khó với robot: **dữ liệu khan hiếm**, **không đồng nhất** (mỗi robot khác observation, action), **thời gian thực**, **đánh giá đắt**.

## 2. Thành phần 1: dữ liệu: Open X-Embodiment

Teleop tốn kém cho *mỗi* task mới. Ý tưởng: **gộp các dataset robot có sẵn về định dạng chung để co-train**. Mọi phòng lab đều thu dữ liệu nhưng ít ai công bố.

**Open X-Embodiment (OXE)**: >**1 triệu** episode thật, **22** loại robot, **34** phòng lab, 300+ cảnh (ICRA 2024 Best Paper).

**"Tia lửa của policy tổng quát"**: RT-1-X (train trên tất cả) so với phương pháp tốt nhất riêng của từng lab: trung bình **63% vs 41%**. Lưu ý: thắng ở *trung bình*, không phải mọi nơi (ví dụ Autolab UR5: 45 vs 53).

**Vì sao khó**: dữ liệu robot **không đồng nhất**: sensor khác (1 camera vs 3–4), cơ cấu chấp hành khác (điều khiển đầu kẹp vs điều khiển khớp), tần số điều khiển khác, cách chỉ định task khác (ảnh mục tiêu vs ngôn ngữ).

**Ý tưởng then chốt**: coi robot là **sequence modeling đa phương thức**: ảnh + "nhặt cái thìa" → policy → action $`[\Delta x, \Delta\theta, \Delta\text{grip}]`$ có cùng hình dạng với ảnh + "mô tả cảnh" → VLM → câu trả lời. Token ngôn ngữ, ảnh, action ⇒ thừa hưởng mọi tiến bộ của model chuỗi đa phương thức.

## 3. Thành phần 2: model lớn

### 3.1 Octo (RSS 2024): policy tổng quát mã nguồn mở đầu tiên
Transformer train trên **800k trajectory** OXE, cùng ý tưởng với Gato.
- **Token task**: lệnh ngôn ngữ qua encoder **T5** (hoặc ảnh mục tiêu).
- **Token observation**: ảnh qua CNN nông, chia patch.
- **Mask nhân quả theo khối**: token task không nhìn token observation; token observation nhìn task và observation hiện tại/quá khứ, không nhìn tương lai.
- **Readout token**: token giữ chỗ tóm tắt embedding, đưa vào output.
- **Đầu action diffusion** (xử lý multi-modal tốt hơn hẳn các lựa chọn khác).
- Mục tiêu: **BC điều kiện mục tiêu** $`\pi_\theta(a_t\mid s_t, s_g)`$, $`s_g`$ là ảnh mục tiêu *hoặc* câu lệnh.

Quyết định thiết kế: (1) train từ đầu, phần lớn tham số trong transformer ("nhìn lại, có lẽ không phải ý hay nhất"); (2) **căn chỉnh action kẹp** giữa các dataset (OXE có 4 quy ước: 1 mở/0 đóng, đảo ngược, delta ±1, liên tục) về một quy ước, vì thất bại sớm đều do kẹp.

**Fine-tuning**: robot mới, sensor mới (lực–torque), số camera khác, action space khác ⇒ **thêm vài token rồi fine-tuning**. Fine-tuning từ policy tổng quát thắng mọi backbone biểu diễn vision; chỉ cần **~50 demo**.

### 3.2 CrossFormer (CoRL 2024): đa thân thể cực độ
Một policy cho tay đơn, hai tay, điều hướng, chó bốn chân, drone: **900k trajectory**, transformer chung + **đầu action riêng cho từng loại thân thể**. Action space từ 2 đến 1400 chiều, tần số 5–50 Hz. Tối đa chia sẻ tham số (chung encoder cho camera cùng loại). Mọi video demo từ **một checkpoint duy nhất**. Khớp hoặc thắng specialist ở trung bình.

### 3.3 Pretraining đa task có giúp post-training? (nghiên cứu TRI)
Diffusion transformer pretraining trên ~1.700 giờ (gồm OXE), fine-tuning cho task hai tay đơn lẻ, đánh giá **A/B mù** trên robot thật. Kết quả: pretraining làm post-training **sample-efficient hơn 3–5 lần**, lợi nhất khi ít dữ liệu; và **cách chuẩn hóa dữ liệu thường quan trọng hơn thay đổi kiến trúc/thuật toán**.

### 3.4 Thêm tri thức internet: VLM → VLA
OXE vẫn "tí hon" so với dữ liệu LLM/VLM. **LLaVA** đặt token ảnh trước token chữ trong một lượt self-attention. Câu hỏi: **coi action robot cũng như một chuỗi token được không?**

VLM → VLA: cùng encoder, cùng vocabulary, **cùng weights, fine-tuning trên dữ liệu robot**; action tokenization (256 bin, ghi đè token ít dùng, L07) → `"1 128 91 241 5 101 127"` → giải token → $`[\Delta x,\Delta y,\Delta z,\Delta\theta,\text{grip}]`$. Training bằng cross-entropy token tiếp theo. Ví dụ: **RT-2** (55B, co-train với dữ liệu web, làm theo lệnh chưa từng có trong dữ liệu robot), **OpenVLA** (7B, mã nguồn mở, thắng RT-2-X).

## 4. Mẹo train VLA (cho dự án nhóm, áp dụng cả cho world model)

**1. Khi nào convergence?** Với VLA autoregressive: chờ **độ chính xác token action ≈ 95%** (dưới mức này đừng thử trên robot). Theo dõi thêm sai số L1/L2 của action liên tục sau khi giải token. Lưu ý: tính với teacher forcing, không phản ánh hiệu năng rollout thật.

**2. Batch dữ liệu không đồng nhất** (số camera khác nhau):
- **Padding + mask attention** (Octo, CrossFormer): dễ, nhưng phí FLOPs cho số 0.
- **Sequence packing**: nối mọi sample vào một chuỗi dài, tối đa thông lượng GPU, nhưng cần **mask attention khối chéo** (sample i chỉ nhìn sample i) và **reset positional encoding ở đầu mỗi sample**; theo dõi bằng `cu_seqlens` (tổng tích lũy độ dài).

**3. Nạp dữ liệu quan trọng hơn bạn nghĩ:**

| | Đọc tuần tự + shuffle buffer (Octo, OpenVLA) | Đọc ngẫu nhiên theo chỉ số |
|---|---|---|
| Thông lượng | rất cao | thấp hơn, nghẽn khi lớn |
| Độ ngẫu nhiên | xấp xỉ (buffer nhỏ ⇒ batch tương quan) | chính xác |
| Bộ nhớ | buffer lớn trong RAM | nhẹ |

*Chuyện thật của Octo*: buffer 20.000 sample + xen kẽ theo trajectory ⇒ generalization kém. Xáo trộn **khung hình** từ nhiều trajectory *trước khi giải mã ảnh* ⇒ buffer 500.000 ⇒ khác biệt lớn, không đổi gì khác.

**4. Action space khác nhau giữa robot:**
- **Kiểu CrossFormer**: backbone chung, **đầu riêng mỗi thân thể**; người dùng chọn đầu khi chạy. Robot mới cần đầu mới.
- **Kiểu π0**: **một action expert** xuất vào không gian **pad tới số chiều lớn nhất**; model tự suy ra thân thể từ camera, proprioception, câu lệnh ("bảo Roomba cắt sushi thì chắc không chạy").

## 5. Công thức VLA hiện nay (π0.5 + knowledge insulation)

1. **VLM học dự đoán token tiếp theo trên hỗn hợp action robot tokenization bằng FAST + dữ liệu web**. Co-train với web giữ năng lực VLM, tránh quên thảm họa; token FAST tốt cho representation learning.
2. **Một action expert duy nhất: flow matching + stop-gradient vào VLM**. Expert xuất action **liên tục** cho mọi thân thể, **đọc** từ VLM nhưng **không cập nhật** được VLM ⇒ cách ly năng lực ngữ nghĩa, convergence nhanh hơn.

```
[ảnh camera + web] [ngôn ngữ (NTP)] [token FAST (NTP)] → VLM backbone
                                          ║ stop-gradient
                                   action expert (flow matching) → -1.7 | 1.25 | 3.14 | …
```

## 6. Thành phần 3: đánh giá mở rộng được

Đánh giá robot **tẻ nhạt, đắt, khó tái lập**: ai đó va vào camera, thay động cơ làm proprioception khác, kẹp kẹt, mỗi lượt chờ 2 phút.

**SIMPLER** (CoRL 2024): đánh giá các policy được train **chỉ trên dữ liệu thật** trong simulation sao cho **tương quan** với hiệu năng thật, kể cả dưới distribution shift (đổi tư thế camera: thật −0.38, SIMPLER −0.39). Hai yếu tố:
1. **Dynamics điều khiển chính xác** nhờ **system identification** với ít sample thật (cùng chuỗi action mở phải di chuyển đầu kẹp như nhau).
2. **"Visual matching"** thay vì ảnh siêu thực: **green screen** (chồng vật simulation lên nền ảnh thật) + **khớp texture** (dán texture vật thật lên vật simulation).

**Lưu ý thiết yếu**: SIMPLER cho hiệu năng **tương quan**, không tuyệt đối. 50% trong simulation không có nghĩa 50% ngoài đời, nhưng **thứ hạng** A > B giữ nguyên. Công trình tiếp: PolaRiS, RobotArena ∞, RoboLab.

## 7. Tổng kết

| Dữ liệu lớn | Model lớn | Đánh giá mở rộng được |
|---|---|---|
| Gộp dữ liệu robot có sẵn về định dạng chung (OXE) | Policy đa thân thể với tri thức internet (Octo → CrossFormer → VLA) | Simulation tương quan với thực (SIMPLER) |

## 🧠 Tự kiểm tra
1. Vì sao RT-1-X thắng ở trung bình nhưng thua ở vài robot? Điều đó nói gì?
2. Readout token trong Octo dùng để làm gì?
3. So sánh padding và sequence packing.
4. Vì sao shuffle buffer nhỏ làm generalization kém?
5. Với π0, làm sao model biết đang điều khiển robot nào?
6. Stop-gradient giữa action expert và VLM giải quyết vấn đề gì?
7. SIMPLER đảm bảo điều gì và không đảm bảo điều gì?

<details><summary>Gợi ý</summary>

1. Chuyển giao không đều; dữ liệu một số robot bị "lấn át".
2. Tóm tắt thông tin cho output, tách output khỏi token input.
3. Padding dễ nhưng phí tính toán; packing hiệu quả nhưng cần mask khối và reset vị trí.
4. Batch chứa nhiều khung liên tiếp cùng trajectory ⇒ gradient tương quan, gần như train trên ít dữ liệu.
5. Suy ra ngầm từ góc camera, proprioception, câu lệnh.
6. Gradient từ đầu action khởi tạo ngẫu nhiên làm hỏng tri thức ngữ nghĩa của VLM.
7. Đảm bảo thứ hạng tương quan, không đảm bảo success rate tuyệt đối.
</details>

## Paper thảo luận tuần này (ETH)
- Lynch & Sermanet, *Language Conditioned Imitation Learning over Unstructured Data*, RSS 2021.
- Reed et al., *A Generalist Agent* (Gato), 2022.
- Physical Intelligence, *π\*0.6: a VLA That Learns From Experience*, 2025.

## Đọc thêm
- **Bắt buộc:** Open X-Embodiment Collaboration, *Open X-Embodiment: Robotic Learning Datasets and RT-X Models*, ICRA 2024.
- **Bắt buộc:** Octo Model Team, *Octo: An Open-Source Generalist Robot Policy*, RSS 2024.
- Doshi et al., *Scaling Cross-Embodied Learning* (CrossFormer), CoRL 2024.
- Brohan et al., *RT-2*, 2023; Kim et al., *OpenVLA*, 2024.
- Black et al., *π0*, 2024; Physical Intelligence, *π0.5*, 2025; Driess et al., *Knowledge Insulating VLA Models*, 2025.
- Li et al., *Evaluating Real-World Robot Manipulation Policies in Simulation* (SIMPLER), CoRL 2024.
- TRI LBM Team, *A Careful Examination of Large Behavior Models for Multitask Dexterous Manipulation*, 2025.
