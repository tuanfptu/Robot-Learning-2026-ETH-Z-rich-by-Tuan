# Ex04. RL dựa trên giá trị: Value/Policy Iteration, Q-learning vs SARSA, DQN

> Tương ứng [L04](../../lectures/L04_reinforcement_learning_1.md) và phần 1–2 homework 4 của ETH (policy/value iteration trên gridworld, DQN trên CartPole).

## Bạn sẽ làm
| Phần | Hàm | Kiến thức |
|---|---|---|
| 1 | `value_iteration`, `policy_evaluation`, `policy_iteration` | Bellman tối ưu/kỳ vọng, contraction mapping |
| 2 | `td_learning` (phần cập nhật) | TD target của Q-learning vs SARSA |
| 3 | `ReplayBuffer.sample`, `dqn_targets`, `dqn_loss` | replay, target network, Double DQN |

## Kết quả mong đợi
```
Value iteration: độ dài đường tối ưu = 13 bước
Policy iteration hội tụ sau ~15 vòng
q_learning: đường tham lam 13 bước, lợi nhuận TB khi huấn luyện ≈ -60
sarsa     : đường tham lam 17 bước, lợi nhuận TB khi huấn luyện ≈ -26
```
Đúng như trong bài giảng: Q-learning (off-policy) học đường **tối ưu** sát vực nhưng khi còn ε-greedy thì hay rơi; SARSA (on-policy) học đường **an toàn** vì tính cả lỗi exploration của chính nó.

DQN đạt return ~200–500 trên CartPole sau 40k bước (1–3 phút CPU).

## Chạy
```bash
pytest exercises/ex04_value_based_rl                  # nhanh
RUN_SLOW=1 pytest exercises/ex04_value_based_rl       # thêm bài huấn luyện DQN
python exercises/ex04_value_based_rl/solution.py dqn
```

## Câu hỏi suy nghĩ
1. Đặt `gamma=1.0` cho value iteration có convergence không trên CliffWalking? Vì sao (gợi ý: state kết thúc)?
2. Giảm ε về 0 theo thời gian. SARSA có học đường tối ưu không?
3. Tắt target network (cập nhật cứng mỗi bước) trong DQN. Đường học thay đổi thế nào?
4. Vì sao lưu `done = term` chứ không phải `term or trunc` vào buffer?
