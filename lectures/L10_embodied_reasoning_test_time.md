# L10. Embodied Reasoning và Test-time Scaling

> **Sau bài này bạn sẽ:** hiểu Embodied Chain-of-Thought (ECoT) và ba giả thuyết vì sao reasoning giúp policy; biết ECoT-Lite (reasoning pre-training, reasoning dropout) để có lợi ích mà không tốn thời gian reasoning; hiểu test-time compute scaling (AlphaGo, LLM); chain-of-thought và GRPO; và kiến trúc hai tầng đang hình thành cho robot.
>
> Video: Lecture 10 (playlist) · Bài tập: [ex09_mini_vla](../exercises/ex09_mini_vla/) (phần best-of-N và GRPO) · Khách mời: [Archit Sharma](../guest_lectures/G09_archit_sharma.md) (Gemini Deep Think)

## 1. Mở rộng dữ liệu robot có đủ không? Không.

Dữ liệu chắc chắn quan trọng. Nhưng ngay cả VLA mạnh nhất, khi gặp tình huống ngoài distribution, **không có cơ chế để tự reasoning thoát ra**, nó sẽ thất bại. LLM học trên dữ liệu nhiều hơn VLA lớn nhất hàng bậc độ lớn mà *cả internet vẫn chưa đủ*; với robot, dữ liệu đắt hơn hàng bậc, càng không đủ. Vì vậy LLM giờ được train **riêng cho reasoning**.

Mục tiêu "reasoning thông minh": **generalization, giải thích được, tương tác được, điều khiển được**. Hai câu hỏi:
- Chuyển được các cải tiến thuật toán như reasoning từ LLM sang robot không?
- Robot có thể **nghĩ kỹ hơn để chọn action tốt hơn** không?

## 2. Embodied Chain-of-Thought (ECoT)

Thay vì ánh xạ thẳng ảnh + lệnh → action, **chèn các bước inference trung gian** có gắn với hình ảnh.

**Dữ liệu reasoning từ đâu?** Không thể thuê người gán kế hoạch, bounding box cho mọi trajectory. Thay vào đó **dùng foundation model gán label tự động** dataset robot có sẵn (Gemini, OWLv2 + SAM, Grounding DINO, Prismatic VLM). Ví dụ:
```
TASK:    Đặt quả dưa hấu lên khăn
PLAN:    1. Di chuyển đến dưa hấu  2. Kẹp chặt  3. …
SUBTASK: Dưa hấu là vật đầu tiên cần tương tác → Di chuyển đến dưa hấu
MOVE:    Dưa hấu ở phía sau robot nên cần lùi lại → Lùi lại
GRIPPER POS:  [156, 55]
VISIBLE OBJS: Dưa hấu [126,146,141,125], Khăn [20,59,218,198], …
ACTION: [Δx, Δθ, ΔGrip] = …
```
Kiến trúc: VLA autoregressive dự đoán chuỗi reasoning **trước** token action, nên action được điều kiện trên reasoning ("nghĩ kỹ" + "nhìn kỹ").

**Kết quả** trên các tình huống ngoài distribution thật (vật gây noise, quan hệ không gian, vật lạ, lệnh lạ): **tăng ~30% so với cùng model không reasoning (OpenVLA 7B), không cần thêm dữ liệu robot**, và thắng cả RT-2-X 55B.

Lợi ích đi kèm:
- **Giải thích được**: thất bại đọc được bằng chữ.
- **Tương tác được**: người sửa chuỗi reasoning lúc chạy ⇒ robot tự sửa hành vi (lệnh "nhặt vật *không* màu vàng", robot reasoning sai "đến khăn vàng"; sửa thành "cà tím không vàng, nhặt cà tím" ⇒ đúng).
- **Chuyển giao sang robot lạ**: reasoning chỉ train trên dữ liệu WidowX vẫn hợp lý trên robot/camera khác, vì nhiều bước inference gần với task pretraining của VLM ⇒ ECoT **mở khóa khả năng reasoning vốn có trong VLM**.

Gemini Robotics 1.5 dùng embodied reasoning như một thành phần cốt lõi.

## 3. Vấn đề chi phí inference

| | Tốc độ |
|---|---|
| VLA autoregressive (OpenVLA 7B) | **4 action/giây** |
| ECoT | **4 giây/action** |

Câu hỏi: **có được lợi ích của reasoning mà không trả chi phí inference không?**

## 4. Vì sao reasoning giúp? Ba giả thuyết

(Tinh thần khoa học: *không biết vì sao nó chạy thì không biết khi nào nó hỏng*.)

1. **Representation learning tốt hơn**: chuỗi reasoning là giám sát phụ, buộc biểu diễn nội tại chú ý vị trí vật, chuyển động ⇒ "train với cả hai, chỉ xuất *action* khi chạy".
2. **Chương trình học (curriculum) ngầm**: dự đoán action liên tục rất lạ với một VLM train cho hỏi–đáp ảnh. Reasoning là bậc thang trung gian (mô tả chuyển động → action).
3. **Tăng năng lực biểu đạt**: chỉ cần **nhiều token trong context** đã tăng khả năng tính toán của transformer, kể cả token vô nghĩa ("Let's Think Dot by Dot", pause tokens).

## 5. ECoT-Lite: kiểm chứng giả thuyết (LIBERO-90)

| Biến thể | Thành công (≈) | Reasoning khi chạy? |
|---|---|---|
| ECoT đầy đủ | 90 | có |
| **Reasoning dropout** | 89.5 | tùy chọn |
| **Reasoning pre-training** | 87 | không |
| Reasoning "scaffolding" (reasoning chỉ làm context, không loss) | 84 | không |
| VLA thường | 82 | — |
| Thinking tokens (token rỗng) | 79.5 | token vô nghĩa |

Đọc kết quả: pre-training và dropout bỏ reasoning khi chạy mà gần bằng ECoT đầy đủ ⇒ giả thuyết 1 (biểu diễn) giải thích phần lớn. Token rỗng còn *tệ hơn* VLA thường ⇒ giả thuyết 3 không phải nguồn lợi ở đây.

Hai công thức thắng:
- **Reasoning pre-training** (2 giai đoạn): (1) fine-tuning VLM chỉ dự đoán reasoning, không action; (2) fine-tuning tiếp chỉ dự đoán action. Chuyển giao biểu diễn, không tốn reasoning. Hợp khi dữ liệu reasoning và action **không ghép cặp** (từ simulation, video người).
- **Reasoning dropout** (1 giai đoạn): train như ECoT nhưng **ngẫu nhiên bỏ reasoning** ⇒ một model bật/tắt reasoning tùy ngân sách độ trễ. Linh hoạt nhất.

Trên robot Bridge WidowX thật: ECoT ≈ 78% ở ~0.5 Hz; pre-training ≈ 70% và dropout ≈ 61% ở ~3.5 Hz; VLA thường ≈ 50% ở ~3.5 Hz. **Mạnh hơn VLA thường mà không mất tốc độ.**

## 6. Test-time compute scaling

ECoT dùng ngân sách tính toán **cố định** (luôn 7 bước inference). Có thể tốt hơn nếu **nghĩ lâu hơn khi cần**?

**"Đây chẳng phải planning sao?"**

| | Planning cổ điển (A\*, PDDL) | Planning học được (cờ, Go) | Reasoning LLM (CoT, GRPO) |
|---|---|---|---|
| World model | viết tay | học (policy + value) | ngầm trong weights |
| Tìm kiếm | cây tường minh | MCTS | sinh token tuần tự |
| Bộ kiểm chứng | kiểm tra mục tiêu chính xác | thắng/thua | reward theo luật (chấm toán, unit test) |
| Phạm vi | miền biết trước | trò chơi rời rạc | mở: ngôn ngữ, code, robot |

Mỗi cột đổi cấu trúc tường minh lấy tính tổng quát.

**AlphaGo**: mạng thô (không tìm kiếm) ≈ 3000 Elo; thêm tìm kiếm lúc chạy ≈ 5200 Elo. Nâng mạng thô lên mức đó ước tính cần **mở rộng model ~100.000 lần**. Đến nay mọi agent Go siêu người đều dùng tìm kiếm lúc chạy.

**Với LLM** (Snell et al. 2024): test-time compute tối ưu thắng model lớn hơn ~14 lần ở câu dễ/trung bình cùng FLOPs; nhưng **ở câu khó, pretraining model lớn hơn tốt hơn**. Trực giác: **test-time compute khuếch đại những gì model đã biết**; nếu câu trả lời đúng không có trong distribution của model, tìm kiếm bao nhiêu cũng vô ích.

**Lý thuyết** (Li et al. 2024): mọi bài toán giải được trong T bước tính toán có thể giải bằng transformer kích thước cố định sinh O(T) token reasoning. Một lượt chạy có độ sâu tính toán cố định (số tầng); sinh token trung gian "trải" thêm test-time compute.

**Best-of-N** (dạng đơn giản nhất):
```math
a^* = \arg\max_{a^{(i)}\sim\pi(\cdot\mid o),\ i=1..N}\ V(o, a^{(i)})
```
Có lợi khi policy đủ đa dạng (mode tốt có probability > 0) và bộ kiểm chứng tốt. Rủi ro: bộ kiểm chứng sai ⇒ "hack" bộ kiểm chứng.

## 7. Chain-of-thought và vì sao cần model lớn

CoT prompting (Wei et al.): viết ví dụ có lời giải từng bước ⇒ model giải từng bước. **Nhưng không chạy với model nhỏ**: CoT *làm hại* ở quy mô nhỏ, chỉ vượt trội quanh ~100B tham số. CoT few-shot còn nhạy prompt, cần người viết ví dụ, không tổng quát ngoài ví dụ.

⇒ **Thay vì gợi reasoning bằng prompt, train model tự reasoning?**

## 8. Training reasoning: GRPO

Model reasoning lớn (DeepSeek-R1) "nghĩ" lộn xộn, tự nghi ngờ ("Khoan, nếu…"), xét nhiều cách hiểu: nó **học reasoning bằng RL trên kết quả kiểm chứng được**, không bắt chước người.

**GRPO** (Group Relative Policy Optimization, Shao et al. 2024): họ hàng của PPO, nhưng **bỏ critic** (critic cho chuỗi token đắt và khó học). Với mỗi câu hỏi q, lấy G rollout, tính advantage **tương đối trong nhóm**:
```math
\hat A_i = \frac{r_i - \mu_r}{\sigma_r}
```
```math
\mathcal L = \frac1G\sum_{i=1}^G\min\big(\rho_i\hat A_i,\ \mathrm{clip}(\rho_i,1\pm\varepsilon)\hat A_i\big) - \beta\,\mathrm{KL}(\pi_\theta\Vert \pi_{\text{ref}})
```
($`\rho_i = \pi_\theta/\pi_{\text{old}}`$, $`r_i`$ reward nhị phân: đúng/sai, đúng định dạng.) **Không cần reward model, value function hay label người.**

*Ví dụ:* "Tàu đi 60 dặm trong 90 phút, vận tốc trung bình?" 5 rollout: 3 đúng (40 mph, r=1), 2 sai (r=0) ⇒ μ = 0.6, σ ≈ 0.49 ⇒ đúng: Â ≈ +0.82, sai: Â ≈ −1.22.

**Vì sao trước đây không chạy?** Model nền phải **đủ tốt để đôi khi tự giải đúng**; không có rollout đúng thì không có gì để củng cố. Hiện tượng nổi lên: model không nói "khoan đã" cho đến khoảng bước 6.000 rồi bắt đầu tự phản tư, độ dài câu trả lời tự tăng.

## 9. Quay lại robot: kiến trúc hai tầng

- Reasoning lúc chạy giúp **planning cấp cao** (RL-trained reasoning tốt hơn CoT có giám sát 3–4 lần ở task khó nhất).
- Với **điều khiển liên tục**: nội hóa reasoning khi training VLA và bỏ khi chạy (kiểu ECoT-Lite), vì không thể reasoning dài mỗi bước.

⇒ **Reasoning train bằng RL cho kế hoạch/phân rã task + điều khiển phản xạ nhanh có reasoning nội hóa.** Các hệ cùng tinh thần: SayCan, Hi Robot, π0.5 (dự đoán subtask rồi action), Gemini Robotics-ER.

## 10. Bốn điều mang về

1. **Mở rộng test-time compute thường hiệu quả hơn mở rộng pretraining**: một trục mở rộng mới.
2. **Reasoning có giám sát trong VLA cải thiện biểu diễn cho điều khiển, bỏ reasoning khi chạy.** Biểu diễn mới là thứ quan trọng.
3. **RL có thể làm reasoning tự nổi lên** trong LLM/VLM vì đó là chiến lược tốt nhất để tối đa reward.
4. **Với agent đa phương thức, phải kiểm chứng cả chuỗi reasoning**, không chỉ đáp án cuối; chỉ reward kết quả sẽ sinh ảo giác.

## 🧠 Tự kiểm tra
1. Dữ liệu ECoT được tạo thế nào mà không cần gán label tay?
2. Kết quả "thinking tokens" bác bỏ giả thuyết nào trong thí nghiệm này?
3. Khi nào chọn reasoning pre-training thay vì reasoning dropout?
4. Vì sao test-time compute không cứu được câu hỏi khó?
5. Tính advantage GRPO cho nhóm reward [1, 1, 0, 0].
6. Vì sao GRPO không cần critic?

<details><summary>Gợi ý</summary>

1. Dùng các foundation model (VLM, detector, segmenter) gán tự động.
2. Giả thuyết 3 (chỉ nhiều token là đủ).
3. Khi dữ liệu reasoning và action không ghép cặp.
4. Tìm kiếm chỉ chọn trong những gì generative model được.
5. μ = 0.5, σ = 0.5 ⇒ [+1, +1, −1, −1].
6. Dùng trung bình reward của nhóm làm baseline.
</details>

## Paper thảo luận tuần này (ETH)
- Fu et al., *In-Context Imitation Learning via Next-Token Prediction*, 2024.
- Wang et al., *Voyager: An Open-Ended Embodied Agent with Large Language Models*, 2023.
- Chen et al., *Training Strategies for Efficient Embodied Reasoning* (ECoT-Lite), 2025.

## Đọc thêm
- **Bắt buộc:** Zawalski et al., *Robotic Control via Embodied Chain-of-Thought Reasoning*, CoRL 2024.
- Wei et al., *Chain-of-Thought Prompting Elicits Reasoning in LLMs*, 2022.
- Snell et al., *Scaling LLM Test-Time Compute Optimally*, 2024.
- Shao et al., *DeepSeekMath* (GRPO), 2024; DeepSeek-AI, *DeepSeek-R1*, 2025.
- Silver et al., *Mastering the Game of Go without Human Knowledge*, Nature 2017.
- Ahn et al., *SayCan*, 2022; Kwok et al., *RoboMonkey*, 2025.
