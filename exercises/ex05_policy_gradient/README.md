# Ex05. Policy gradient: REINFORCE, GAE, PPO

> Tương ứng [L05](../../lectures/L05_reinforcement_learning_2.md) và phần 3 homework 4 của ETH (PPO trên CartPole).

## Bạn sẽ làm
| Phần | Hàm | Kiến thức |
|---|---|---|
| 1 | `rewards_to_go`, `reinforce_loss` | định lý policy gradient, causality, baseline |
| 1 | `compute_gae` | TD error, GAE(λ), cắt tại `done` |
| 1 | `ppo_clip_loss` | tỷ số importance, clipped surrogate |
| 3 | phần cập nhật trong `train_ppo` | loss tổng = policy + value − entropy, clip gradient |

## Kết quả mong đợi
```
python solution.py reinforce   # return(20) tăng dần lên ~200–500 sau 600 episode (nhiễu lớn)
python solution.py ppo         # return(20) ≈ 300–500 sau 100k bước (~1,5 phút CPU)
```
So sánh độ ổn định: REINFORCE dao động mạnh giữa các seed; PPO tăng đều hơn nhờ advantage có critic và clip.

## Chạy
```bash
pytest exercises/ex05_policy_gradient               # kiểm tra các hàm
RUN_SLOW=1 pytest exercises/ex05_policy_gradient    # thêm bài huấn luyện PPO
```

## Câu hỏi suy nghĩ
1. Tắt baseline (`use_baseline=False`) trong REINFORCE. Phương sai đường học thay đổi thế nào? Vì sao baseline không làm lệch gradient?
2. Thử `lam` = 0, 0.95, 1.0 trong PPO. Liên hệ với đánh đổi bias–variance.
3. Đặt `clip_eps` rất lớn (ví dụ 10) và tăng `epochs` lên 20. Điều gì xảy ra? (gợi ý: vì sao cần trust region)
4. Code này coi trạng thái bị cắt ở 500 bước là kết thúc. Sửa để bootstrap `V(final_obs)` khi `trunc`. Có cải thiện không?
5. Vì sao PPO là on-policy nhưng vẫn cho phép nhiều epoch trên cùng một batch?
