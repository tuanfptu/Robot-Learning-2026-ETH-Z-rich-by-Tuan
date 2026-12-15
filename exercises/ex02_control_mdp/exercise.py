"""BÀI TẬP: điền vào các chỗ TODO. Lời giải mẫu ở solution.py (đừng mở vội!).

Ex02: Điều khiển robot và MDP (tương ứng L02 và homework 2 của ETH).

Dùng cánh tay phẳng 2 khâu để luyện: động học thuận, Jacobian, IK bằng Damped Least
Squares, quỹ đạo quintic, bộ điều khiển PID, và các đại lượng cơ bản của MDP.
Chỉ cần NumPy. Chạy thử:  python solution.py
"""
import numpy as np

L1, L2 = 1.0, 0.8  # chiều dài hai khâu (m)


# ---------------------------------------------------------------------------
# Phần 1: Động học
# ---------------------------------------------------------------------------
def fk(q, l1: float = L1, l2: float = L2) -> np.ndarray:
    """Động học thuận: q = [q1, q2] (rad) -> vị trí đầu công tác [x, y]."""
    # TODO: x = l1 cos q1 + l2 cos(q1+q2); y = l1 sin q1 + l2 sin(q1+q2)
    raise NotImplementedError("TODO: x = l1 cos q1 + l2 cos(q1+q2); y = l1 sin q1 + l2 sin(q1+q2)")


def jacobian(q, l1: float = L1, l2: float = L2) -> np.ndarray:
    """Jacobian 2x2 của fk theo q (giải tích, xem L02 mục 1.4)."""
    # TODO: J = [[-l1 s1 - l2 s12, -l2 s12], [l1 c1 + l2 c12, l2 c12]]
    raise NotImplementedError("TODO: J = [[-l1 s1 - l2 s12, -l2 s12], [l1 c1 + l2 c12, l2 c12]]")


def ik_dls(target, q0, damping: float = 0.05, step: float = 1.0,
           tol: float = 1e-4, max_iters: int = 500):
    """IK lặp bằng Damped Least Squares.

    Mỗi vòng: e = target - fk(q); nếu ||e|| < tol thì dừng;
    dq = J^T (J J^T + damping^2 I)^{-1} e;  q <- q + step * dq.
    Trả về (q, số vòng lặp đã dùng, ||e|| cuối).
    """
    q = np.array(q0, dtype=float)
    target = np.asarray(target, dtype=float)
    for it in range(max_iters):
        # TODO: tính e, kiểm tra hội tụ, tính dq bằng DLS (np.linalg.solve), cập nhật q
        raise NotImplementedError("TODO: tính e, kiểm tra hội tụ, tính dq bằng DLS (np.linalg.solve),")
    return q, max_iters, np.linalg.norm(target - fk(q))


# ---------------------------------------------------------------------------
# Phần 2: Sinh quỹ đạo
# ---------------------------------------------------------------------------
def quintic_time_scaling(s):
    """f(s) = 10 s^3 - 15 s^4 + 6 s^5 với s trong [0, 1]."""
    # TODO: công thức đa thức bậc 5
    raise NotImplementedError("TODO: công thức đa thức bậc 5")


def quintic_trajectory(q_start, q_target, duration: float, freq: float) -> np.ndarray:
    """Quỹ đạo khớp từ q_start đến q_target: N = ceil(duration*freq) bước, trả về (N+1, dof).

    q(s_i) = q_start + (q_target - q_start) * f(s_i), s_i = i / N.
    """
    # TODO: tạo s = linspace(0,1,N+1), áp dụng time scaling, broadcast với (q_target - q_start)
    raise NotImplementedError("TODO: tạo s = linspace(0,1,N+1), áp dụng time scaling, broadcast v")


def linear_trajectory(q_start, q_target, duration: float, freq: float) -> np.ndarray:
    """LERP để so sánh (đã cho sẵn)."""
    n = int(np.ceil(duration * freq))
    s = np.linspace(0.0, 1.0, n + 1)[:, None]
    q_start, q_target = np.asarray(q_start, float), np.asarray(q_target, float)
    return q_start + (q_target - q_start) * s


# ---------------------------------------------------------------------------
# Phần 3: PID
# ---------------------------------------------------------------------------
class PID:
    """PID rời rạc: u_k = Kp e_k + Ki sum(e_j dt) + Kd (e_k - e_{k-1}) / dt.

    Ở bước đầu tiên (chưa có e_{k-1}) đặt thành phần D = 0.
    """

    def __init__(self, kp: float, ki: float, kd: float, dt: float):
        self.kp, self.ki, self.kd, self.dt = kp, ki, kd, dt
        self.integral = 0.0
        self.prev_error = None

    def step(self, error: float) -> float:
        # TODO: cập nhật self.integral, tính đạo hàm (0 nếu prev_error là None), lưu prev_error
        raise NotImplementedError("TODO: cập nhật self.integral, tính đạo hàm (0 nếu prev_error là No")


def simulate_joint(controller: PID, q_target: float, steps: int = 2000, dt: float = 0.001,
                   inertia: float = 0.05, friction: float = 0.1, gravity_torque: float = 0.5):
    """Mô phỏng một khớp: I q'' = u - b q' - g (trọng lực kéo xuống). Trả về mảng q theo thời gian."""
    q, qd, hist = 0.0, 0.0, []
    for _ in range(steps):
        u = controller.step(q_target - q)
        qdd = (u - friction * qd - gravity_torque) / inertia
        qd += qdd * dt
        q += qd * dt
        hist.append(q)
    return np.array(hist)


# ---------------------------------------------------------------------------
# Phần 4: MDP
# ---------------------------------------------------------------------------
def discounted_return(rewards, gamma: float) -> float:
    """G = sum_t gamma^t r_t."""
    # TODO: tổng có trọng số gamma**t
    raise NotImplementedError("TODO: tổng có trọng số gamma**t")


def rewards_to_go(rewards, gamma: float) -> np.ndarray:
    """G_t = r_t + gamma * G_{t+1} cho mọi t (tính ngược từ cuối, O(T))."""
    # TODO: duyệt ngược, giữ biến chạy g = r_t + gamma * g
    raise NotImplementedError("TODO: duyệt ngược, giữ biến chạy g = r_t + gamma * g")


def trajectory_log_prob(log_rho0: float, log_pi, log_p) -> float:
    """log p_pi(tau) = log rho(s0) + sum_t [log pi(a_t|s_t) + log P(s_{t+1}|s_t,a_t)]."""
    # TODO: cộng ba thành phần
    raise NotImplementedError("TODO: cộng ba thành phần")


def reach_reward(ee_pos, target, action, action_cost: float = 0.01) -> float:
    """Thưởng dày cho tác vụ với tới (như homework 2): -||ee - target|| - c ||a||^2."""
    # TODO: khoảng cách Euclid âm trừ phạt hành động
    raise NotImplementedError("TODO: khoảng cách Euclid âm trừ phạt hành động")


if __name__ == "__main__":
    q, it, err = ik_dls([1.2, 0.6], [0.3, 0.3])
    print(f"IK hội tụ sau {it} vòng, sai số {err:.2e}, q = {q}")
    for name, ctrl in [("P", PID(20, 0, 1, 1e-3)), ("PID", PID(20, 40, 1, 1e-3))]:
        q_hist = simulate_joint(ctrl, 1.0)
        print(f"{name:3s}: q cuối = {q_hist[-1]:.3f} (đích 1.0)")
