# Robot Learning 2026 (ETH Zürich): Tự học trọn khóa bằng một repo

Repo này tổng hợp toàn bộ khóa **"Robot Learning: From Fundamentals to Foundation Models"** (ETH Zürich, Spring 2026, giảng viên Oier Mees) thành **ghi chép tiếng Việt + bài tập + code lời giải chạy được trên CPU**. Mục tiêu: bạn **không cần xem YouTube** vẫn hiểu được khóa học; video chỉ là tài liệu bổ sung.

> Video gốc: [Main lectures](https://youtube.com/playlist?list=PLPU18BnWYUZJx3_d901-GD6BGpeWwE2vx) · [Guest lectures](https://youtube.com/playlist?list=PLPU18BnWYUZIpmc2GuFlSXVGJxXZVeZ2B) · Bài tập gốc: [mees-robot-learning-course/ethz-course-2026](https://github.com/mees-robot-learning-course/ethz-course-2026)

---

## Cấu trúc repo

```
.
├── README.md                ← bạn đang ở đây: lộ trình học
├── 00_setup/                ← cài môi trường + ôn kiến thức nền (xác suất, đại số tuyến tính, PyTorch)
├── tools/                   ← script sinh exercise.py từ solution.py
├── lectures/                ← 11 bài giảng chính, mỗi bài 1 file ghi chép đầy đủ
├── guest_lectures/          ← 11 bài khách mời: ý chính + paper đi kèm
├── exercises/               ← 9 bài tập: đề (có TODO) + lời giải + test tự chấm
├── papers/                  ← danh sách paper nền tảng và hiện đại, có thứ tự đọc
└── glossary.md              ← thuật ngữ Anh–Việt
```

Mỗi bài tập có cấu trúc giống nhau:

```
exercises/exNN_ten_bai/
├── README.md        ← đề bài, lý thuyết cần nhớ, gợi ý
├── exercise.py      ← code khung, bạn điền vào các chỗ `TODO`
├── solution.py      ← lời giải đầy đủ (chỉ mở khi đã thử!)
└── test_exNN.py     ← chạy `pytest` để tự chấm
```

Cách tự chấm: mặc định test chạy trên `exercise.py` của bạn. Muốn xem lời giải có qua test không:

```bash
pytest exercises/ex02_control_mdp                 # chấm bài của bạn
SOLUTION=1 pytest exercises/ex02_control_mdp      # chấm lời giải mẫu
```

---

## Lộ trình học (12 tuần, ~6–8 giờ/tuần)

| Tuần | Bài giảng | Bài tập | Guest lecture tuần đó |
|---|---|---|---|
| 0 | [Cài đặt & ôn nền](00_setup/README.md) | [ex01 PyTorch](exercises/ex01_pytorch/) | |
| 1 | [L01 Giới thiệu Robot Learning](lectures/L01_introduction.md) | | |
| 2 | [L02 Điều khiển robot & MDP](lectures/L02_control_and_mdp.md) | [ex02 Control & MDP](exercises/ex02_control_mdp/) | [G01 Abhishek Gupta](guest_lectures/G01_abhishek_gupta.md) |
| 3 | [L03 Imitation Learning](lectures/L03_imitation_learning.md) | [ex03 BC & DAgger](exercises/ex03_imitation_learning/) | [G02 Danfei Xu](guest_lectures/G02_danfei_xu.md) |
| 4 | [L04 Reinforcement Learning I](lectures/L04_reinforcement_learning_1.md) | [ex04 VI/PI, Q-learning, DQN](exercises/ex04_value_based_rl/) | [G03 Aviral Kumar](guest_lectures/G03_aviral_kumar.md) |
| 5 | [L05 Reinforcement Learning II](lectures/L05_reinforcement_learning_2.md) | [ex05 REINFORCE, GAE, PPO](exercises/ex05_policy_gradient/) | [G04 Andrew Wagenmaker](guest_lectures/G04_andrew_wagenmaker.md) |
| 6 | [L06 Generative Models](lectures/L06_generative_models.md) | [ex06 Diffusion & Flow Policy](exercises/ex06_generative_policy/) | [G05 Cheng Chi](guest_lectures/G05_cheng_chi.md) |
| 7 | [L07 Sequence Modeling & Transformers](lectures/L07_sequence_modeling_transformers.md) | [ex07 Transformer + Action Chunking](exercises/ex07_transformer_policy/) | [G06 Ted Xiao](guest_lectures/G06_ted_xiao.md) |
| 8 | [L08 World Models](lectures/L08_world_models.md) | [ex08 World model + MPC](exercises/ex08_world_model_mpc/) | [G07 Scott Reed](guest_lectures/G07_scott_reed.md) |
| 9 | [L09 Generalist Robot Policies (VLA)](lectures/L09_generalist_policies_vla.md) | [ex09 Mini-VLA (phần 1)](exercises/ex09_mini_vla/) | [G08 Quan Vuong](guest_lectures/G08_quan_vuong.md) |
| 10 | [L10 Embodied Reasoning & Test-time Scaling](lectures/L10_embodied_reasoning_test_time.md) | [ex09 (phần 2–3: best-of-N, GRPO)](exercises/ex09_mini_vla/) | [G09 Archit Sharma](guest_lectures/G09_archit_sharma.md) |
| 11 | [L11 Frontier & Open Problems](lectures/L11_frontier_open_problems.md) | Dự án cuối khóa (gợi ý trong L11) | [G10 Lucas Beyer](guest_lectures/G10_lucas_beyer.md) |
| 12 | Ôn tập, làm dự án | Dự án cuối khóa | [G11 Dieter Fox](guest_lectures/G11_dieter_fox.md) (không có video công khai) |

**Cách học một tuần:**
1. Đọc ghi chép bài giảng (1–2 giờ). Dừng lại ở các ô "🧠 Tự kiểm tra" và trả lời trước khi đọc tiếp.
2. Làm bài tập tương ứng (2–4 giờ). Chỉ mở `solution.py` khi đã kẹt > 30 phút.
3. Đọc 1–2 paper "bắt buộc" trong mục *Đọc thêm* của bài giảng (1–2 giờ).
4. Đọc ghi chép guest lecture tương ứng để thấy hướng nghiên cứu thực tế.

---

## Bản đồ khái niệm của cả khóa

```
                 Robot = hệ động lực + cảm biến + bộ điều khiển
                                   │
           ┌───────────────────────┴────────────────────────┐
     Điều khiển cổ điển (L02)                       Học từ dữ liệu
     PID, IK, quỹ đạo, MDP                                 │
                                    ┌──────────────────────┼─────────────────────┐
                          Imitation Learning (L03)   Reinforcement Learning (L04–05)   World Models (L08)
                          BC, DAgger                 DQN, PG, PPO, SAC, offline RL     học mô hình + lập kế hoạch
                                    │                      │                            │
                                    └──── Mô hình sinh (L06): Diffusion / Flow ─────────┘
                                                           │
                                    Transformer & sequence modeling (L07)
                                                           │
                           Generalist policies / VLA (L09): RT-2, OpenVLA, π0, Octo
                                                           │
                       Suy luận & test-time scaling (L10) → Vấn đề mở (L11)
```

Ý tưởng xuyên suốt: **robot learning = học một hàm π(a | o, ℓ) ánh xạ quan sát o (ảnh, trạng thái khớp) và lệnh ngôn ngữ ℓ thành hành động a**, sao cho robot làm được nhiều việc trong thế giới thật. Mọi bài giảng đều trả lời một câu hỏi: *lấy tín hiệu học từ đâu* (demo người, phần thưởng, video, internet) và *biểu diễn π bằng mô hình gì* (MLP, diffusion, transformer, VLM).

---

## Ghi chú về nguồn

- Tên và thứ tự bài giảng, danh sách khách mời lấy theo lịch chính thức của khóa ETH 2026. Nội dung ghi chép được biên soạn lại từ các chủ đề đó và từ các paper gốc (trích dẫn trong từng bài), nên cách trình bày có thể khác slide gốc. Nếu bạn xem video và thấy chỗ nào khác, hãy sửa trực tiếp file ghi chép.
- Bài tập trong repo là **bản viết lại độc lập, chạy bằng NumPy/PyTorch/Gymnasium trên CPU**, không cần MuJoCo hay robot thật. Bài tập gốc của ETH (dùng mô phỏng SO-100/SO-101 trên MuJoCo) nằm ở repo của khóa; xem [exercises/README.md](exercises/README.md) để biết bài nào tương ứng.

## Đóng góp

Thấy sai sót? Mở issue hoặc PR. Ghi chép viết bằng Markdown, công thức viết theo cú pháp GitHub: trong dòng dùng `` $`x^2`$ `` (dấu đô la + dấu backtick), công thức riêng dòng dùng khối ```` ```math ````. Tránh `$...$` trần vì GitHub hay hiển thị lỗi khi công thức chứa `_`, `*`, `\{` hoặc `|`.
