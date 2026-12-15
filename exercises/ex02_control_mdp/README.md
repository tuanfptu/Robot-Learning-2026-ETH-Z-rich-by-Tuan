# Ex02. Điều khiển robot và MDP

> Tương ứng [L02](../../lectures/L02_control_and_mdp.md) và homework 2 của ETH (IK, quintic spline, PID, thiết kế MDP cho SO-100).

## Bạn sẽ làm
| Phần | Hàm | Kiến thức |
|---|---|---|
| 1 | `fk`, `jacobian`, `ik_dls` | forward kinematics, Jacobian, IK bằng Damped Least Squares |
| 2 | `quintic_time_scaling`, `quintic_trajectory` | trajectory không giật |
| 3 | `PID.step` | P = lò xo, I = chống trọng lực, D = giảm chấn |
| 4 | `discounted_return`, `rewards_to_go`, `trajectory_log_prob`, `reach_reward` | MDP, return, probability trajectory, dense reward |

## Gợi ý
- Kiểm tra Jacobian bằng sai phân hữu hạn (test làm sẵn việc này), một thói quen tốt khi viết mọi đạo hàm tay.
- DLS: $`\Delta q = J^\top (JJ^\top + \lambda^2 I)^{-1} e`$. Dùng `np.linalg.solve` thay vì `inv`.
- `simulate_joint` có trọng lực 0.5 N·m. Với chỉ P ($`K_p = 20`$), steady-state error ≈ 0.5/20 = 0.025 rad. Test kiểm tra rằng thêm I triệt tiêu nó.

## Chạy
```bash
pytest exercises/ex02_control_mdp
python exercises/ex02_control_mdp/solution.py
```

## Mở rộng
1. Vẽ trajectory vận tốc và gia tốc của LERP và quintic (matplotlib), đối chiếu với lý thuyết.
2. Đưa cánh tay về gần singularity ($`q_2 \approx 0`$, đích ở ngoài tầm với). So sánh pseudo-inverse thuần ($`\lambda = 0`$) và DLS.
3. Làm homework 2 gốc trong MuJoCo với SO-100: [ethz-course-2026/hw2_robot_control_mdps](https://github.com/mees-robot-learning-course/ethz-course-2026/tree/main/hw2_robot_control_mdps).
