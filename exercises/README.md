# Bài tập

9 bài tập, mỗi bài gắn với một bài giảng. Tất cả chạy trên **CPU** với NumPy + PyTorch + Gymnasium (không cần MuJoCo, GPU hay robot thật). Mỗi bài mất 2–4 giờ.

| Bài | Chủ đề | Bài giảng | Bạn tự cài đặt | Thời gian chạy lời giải |
|---|---|---|---|---|
| [ex01_pytorch](ex01_pytorch/) | Tensor, autograd, MLP, SwiGLU | nền | chuẩn hóa, khoảng cách, gradient tay vs autograd, vòng training | vài giây |
| [ex02_control_mdp](ex02_control_mdp/) | Kinematics, IK, PID, MDP | L02 | FK, Jacobian, IK DLS, trajectory bậc 5, PID, return chiết khấu | vài giây |
| [ex03_imitation_learning](ex03_imitation_learning/) | BC, DAgger, multi-modal | L03 | BC, vòng DAgger, minh họa MSE mode collapse | ~10 giây |
| [ex04_value_based_rl](ex04_value_based_rl/) | VI/PI, Q-learning vs SARSA, DQN | L04 | Bellman, TD target, replay, Double DQN | DQN ~2 phút |
| [ex05_policy_gradient](ex05_policy_gradient/) | REINFORCE, GAE, PPO | L05 | reward-to-go, GAE(λ), clipped surrogate | PPO ~1,5 phút |
| [ex06_generative_policy](ex06_generative_policy/) | MSE vs DDPM vs Flow Matching | L06 | noise schedule, loss ε, sampling ngược, flow matching | ~20 giây |
| [ex07_transformer_policy](ex07_transformer_policy/) | Attention, tokenization action, ACT | L07 | attention + mask, multi-head, 256-bin tokenizer, temporal ensembling | ~20 giây |
| [ex08_world_model_mpc](ex08_world_model_mpc/) | World model + CEM-MPC | L08 | model Δs, CEM, MPC receding horizon | ~6 giây |
| [ex09_mini_vla](ex09_mini_vla/) | VLA tí hon, best-of-N, GRPO | L09, L10 | tokenizer lệnh, policy điều kiện ngôn ngữ, verifier, advantage nhóm | ~40 giây |

## Quy trình làm một bài
1. Đọc `README.md` của bài (đề, kiến thức cần, kết quả mong đợi).
2. Mở `exercise.py`, tìm các chỗ `TODO` (mỗi chỗ có gợi ý một dòng). Mọi phần khác đã viết sẵn.
3. Chạy `pytest exercises/exNN_...` cho đến khi xanh hết. Test chậm (train dài) chỉ chạy khi đặt `RUN_SLOW=1`.
4. Chạy `python exercises/exNN_.../exercise.py` để xem kết quả số, so với bảng "Kết quả mong đợi".
5. Trả lời "Câu hỏi suy nghĩ" ở cuối README (đây là phần deep learning nhất, đừng bỏ qua).

```bash
pytest exercises                        # chấm toàn bộ bài của bạn
SOLUTION=1 pytest exercises             # chấm lời giải mẫu (để kiểm tra môi trường)
SOLUTION=1 RUN_SLOW=1 pytest exercises  # thêm các bài huấn luyện DQN/PPO (~5 phút)
```

## Đối chiếu với bài tập gốc của ETH
Bài tập gốc ở [mees-robot-learning-course/ethz-course-2026](https://github.com/mees-robot-learning-course/ethz-course-2026) dùng simulation MuJoCo của tay robot SO-100/SO-101. Repo này viết lại độc lập để chạy được ở mọi máy; ý tưởng tương ứng như sau:

| ETH | Nội dung gốc | Ở repo này |
|---|---|---|
| Homework 1 | PyTorch cơ bản | ex01 |
| Homework 2 | Điều khiển + MDP trên tay SO-100 (IK, trajectory, reward) | ex02 (tay 2 khớp phẳng, cùng công thức) |
| Homework 3 | Imitation learning trên SO-101 | ex03 (môi trường giữ làn, BC vs DAgger) |
| Homework 4 | RL: DQN, PPO, SAC | ex04 (DQN), ex05 (PPO). SAC: xem câu hỏi mở rộng trong L05 |
| (không có) | Diffusion, Transformer, world model, VLA | ex06–ex09 (bổ sung theo L06–L10) |

Sau khi xong bài của repo, nếu có máy đủ mạnh, hãy làm thêm bài gốc của ETH: bạn sẽ thấy cùng những hàm đó, chỉ khác môi trường simulation.

## Dành cho người bảo trì
`exercise.py` được **sinh tự động** từ `solution.py`: mọi khối giữa `# BEGIN SOLUTION: <gợi ý>` và `# END SOLUTION` được thay bằng `TODO`.
```bash
python tools/make_exercises.py           # sinh lại
python tools/make_exercises.py --check   # CI: báo lỗi nếu exercise.py lệch so với solution.py
```
