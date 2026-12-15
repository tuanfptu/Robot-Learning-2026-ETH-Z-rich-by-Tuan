"""Ex04: RL dựa trên giá trị (L04; phần 1–2 của homework 4 ETH).

Phần 1  Quy hoạch động trên CliffWalking (biết mô hình): value iteration, policy iteration.
Phần 2  Học không cần mô hình: Q-learning (off-policy) vs SARSA (on-policy).
Phần 3  DQN trên CartPole: replay buffer, target network, Double DQN.
Chạy thử:  python solution.py          (phần 1–2, vài giây)
           python solution.py dqn      (phần 3, ~1–3 phút CPU)
"""
import random
import sys
from collections import deque

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Môi trường CliffWalking (Sutton & Barto, ví dụ 6.6) có mô hình tường minh
# ---------------------------------------------------------------------------
UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
MOVES = {UP: (-1, 0), RIGHT: (0, 1), DOWN: (1, 0), LEFT: (0, -1)}


class CliffWalking:
    """Lưới 4x12. Xuất phát (3,0), đích (3,11). Ô (3,1..10) là vực: thưởng -100 và về chỗ xuất phát.

    Mỗi bước -1. env.P[s][a] = [(prob, s_next, reward, done)], giống gymnasium toy_text.
    """

    def __init__(self, rows: int = 4, cols: int = 12):
        self.rows, self.cols = rows, cols
        self.n_states, self.n_actions = rows * cols, 4
        self.start, self.goal = self._s(rows - 1, 0), self._s(rows - 1, cols - 1)
        self.cliff = {self._s(rows - 1, c) for c in range(1, cols - 1)}
        self.P = {s: {a: [self._transition(s, a)] for a in range(4)} for s in range(self.n_states)}

    def _s(self, r, c):
        return r * self.cols + c

    def _transition(self, s, a):
        if s == self.goal:
            return 1.0, s, 0.0, True
        r, c = divmod(s, self.cols)
        dr, dc = MOVES[a]
        r, c = min(max(r + dr, 0), self.rows - 1), min(max(c + dc, 0), self.cols - 1)
        s2 = self._s(r, c)
        if s2 in self.cliff:
            return 1.0, self.start, -100.0, False
        return 1.0, s2, -1.0, s2 == self.goal

    def reset(self):
        self.s = self.start
        return self.s

    def step(self, a):
        _, s2, r, done = self.P[self.s][a][0]
        self.s = s2
        return s2, r, done


def q_from_v(env, V, s, gamma):
    """q(s, a) = sum_{s'} P(s'|s,a) [r + gamma V(s') (1 - done)] cho mọi a. Trả về mảng (n_actions,)."""
    q = np.zeros(env.n_actions)
    for a in range(env.n_actions):
        for p, s2, r, done in env.P[s][a]:
            q[a] += p * (r + gamma * V[s2] * (not done))
    return q


# ---------------------------------------------------------------------------
# Phần 1: Quy hoạch động
# ---------------------------------------------------------------------------
def value_iteration(env, gamma: float = 0.99, theta: float = 1e-8, max_iters: int = 10_000):
    """Lặp V(s) <- max_a q(s,a) đến khi max|ΔV| < theta. Trả về (V, policy tất định (n_states,))."""
    V = np.zeros(env.n_states)
    for _ in range(max_iters):
        # BEGIN SOLUTION: tính V_new[s] = max(q_from_v(env, V, s, gamma)); dừng khi max|V_new - V| < theta
        V_new = np.array([q_from_v(env, V, s, gamma).max() for s in range(env.n_states)])
        delta = np.abs(V_new - V).max()
        V = V_new
        if delta < theta:
            break
        # END SOLUTION
    policy = np.array([q_from_v(env, V, s, gamma).argmax() for s in range(env.n_states)])
    return V, policy


def policy_evaluation(env, policy, gamma: float = 0.99, theta: float = 1e-8, max_iters: int = 10_000):
    """Đánh giá policy tất định: V(s) <- q(s, policy[s]) lặp đến hội tụ."""
    V = np.zeros(env.n_states)
    for _ in range(max_iters):
        # BEGIN SOLUTION: như value iteration nhưng thay max bằng q tại hành động policy[s]
        V_new = np.array([q_from_v(env, V, s, gamma)[policy[s]] for s in range(env.n_states)])
        delta = np.abs(V_new - V).max()
        V = V_new
        if delta < theta:
            break
        # END SOLUTION
    return V


def policy_iteration(env, gamma: float = 0.99):
    """Xen kẽ đánh giá và cải thiện tham lam đến khi policy không đổi. Trả về (V, policy, số vòng)."""
    policy = np.zeros(env.n_states, dtype=int)
    for it in range(1, 1000):
        # BEGIN SOLUTION: V = policy_evaluation; new_policy = argmax q; nếu không đổi thì trả về
        V = policy_evaluation(env, policy, gamma)
        new_policy = np.array([q_from_v(env, V, s, gamma).argmax() for s in range(env.n_states)])
        if np.array_equal(new_policy, policy):
            return V, policy, it
        policy = new_policy
        # END SOLUTION
    return V, policy, it


def greedy_path(env, policy, max_steps: int = 100):
    """Đi theo policy tất định từ xuất phát; trả về danh sách trạng thái đã qua."""
    s, path = env.reset(), [env.start]
    for _ in range(max_steps):
        s, _, done = env.step(int(policy[s]))
        path.append(s)
        if done:
            break
    return path


# ---------------------------------------------------------------------------
# Phần 2: Q-learning và SARSA
# ---------------------------------------------------------------------------
def epsilon_greedy(Q, s, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(Q.shape[1]))
    return int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))  # phá hòa ngẫu nhiên


def td_learning(env, method: str, episodes: int = 500, alpha: float = 0.5, gamma: float = 1.0,
                eps: float = 0.1, seed: int = 0):
    """method = 'q_learning' hoặc 'sarsa'. Trả về (Q, lợi nhuận từng episode khi huấn luyện)."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    returns = []
    for _ in range(episodes):
        s = env.reset()
        a = epsilon_greedy(Q, s, eps, rng)
        G, done, steps = 0.0, False, 0
        while not done and steps < 1000:
            s2, r, done = env.step(a)
            a2 = epsilon_greedy(Q, s2, eps, rng)
            # BEGIN SOLUTION: target = r nếu done; ngược lại r + gamma*max Q[s2] (Q-learning) hoặc r + gamma*Q[s2,a2] (SARSA); cập nhật Q[s,a]
            if done:
                target = r
            elif method == "q_learning":
                target = r + gamma * Q[s2].max()
            else:
                target = r + gamma * Q[s2, a2]
            Q[s, a] += alpha * (target - Q[s, a])
            # END SOLUTION
            s, a, G, steps = s2, a2, G + r, steps + 1
        returns.append(G)
    return Q, np.array(returns)


# ---------------------------------------------------------------------------
# Phần 3: DQN
# ---------------------------------------------------------------------------
class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_actions))

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buf = deque(maxlen=capacity)

    def add(self, s, a, r, s2, done):
        self.buf.append((s, a, r, s2, done))

    def __len__(self):
        return len(self.buf)

    def sample(self, batch_size: int):
        """Lấy ngẫu nhiên một batch; trả về 5 tensor: s (B,obs), a (B,) long, r (B,), s2 (B,obs), done (B,) float."""
        # BEGIN SOLUTION: random.sample, rồi zip(*batch) và chuyển từng phần thành tensor đúng dtype
        batch = random.sample(self.buf, batch_size)
        s, a, r, s2, d = zip(*batch)
        return (torch.as_tensor(np.array(s), dtype=torch.float32), torch.as_tensor(a, dtype=torch.long),
                torch.as_tensor(r, dtype=torch.float32), torch.as_tensor(np.array(s2), dtype=torch.float32),
                torch.as_tensor(d, dtype=torch.float32))
        # END SOLUTION


def dqn_targets(q_net, target_net, r, s2, done, gamma: float, double: bool = True):
    """TD target y = r + gamma (1 - done) * Q_target(s2, a*).

    DQN thường:  a* = argmax_a Q_target(s2, a)   (tức là max của target net)
    Double DQN:  a* = argmax_a Q_online(s2, a), đánh giá bằng target net.
    Không lan truyền gradient qua target (dùng torch.no_grad()).
    """
    with torch.no_grad():
        # BEGIN SOLUTION: tính q_next theo hai trường hợp, rồi y = r + gamma*(1-done)*q_next
        q_target_next = target_net(s2)
        if double:
            a_star = q_net(s2).argmax(dim=1, keepdim=True)
            q_next = q_target_next.gather(1, a_star).squeeze(1)
        else:
            q_next = q_target_next.max(dim=1).values
        return r + gamma * (1.0 - done) * q_next
        # END SOLUTION


def dqn_loss(q_net, target_net, batch, gamma: float = 0.99, double: bool = True):
    """Huber loss giữa Q(s,a) và TD target."""
    s, a, r, s2, done = batch
    # BEGIN SOLUTION: q_sa = q_net(s).gather(1, a[:,None]).squeeze(1); y = dqn_targets(...); smooth_l1_loss
    q_sa = q_net(s).gather(1, a[:, None]).squeeze(1)
    y = dqn_targets(q_net, target_net, r, s2, done, gamma, double)
    return nn.functional.smooth_l1_loss(q_sa, y)
    # END SOLUTION


def train_dqn(total_steps: int = 40_000, seed: int = 0, verbose: bool = False):
    """Huấn luyện DQN trên CartPole-v1. Trả về (q_net, lợi nhuận trung bình 10 episode cuối)."""
    import gymnasium as gym

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=seed)
    q_net, target_net = QNetwork(4, 2), QNetwork(4, 2)
    target_net.load_state_dict(q_net.state_dict())
    opt = torch.optim.Adam(q_net.parameters(), lr=5e-4)
    buf = ReplayBuffer(50_000)
    ep_ret, returns = 0.0, []
    for step in range(total_steps):
        eps = max(0.05, 1.0 - step / (0.3 * total_steps))
        if random.random() < eps:
            a = env.action_space.sample()
        else:
            with torch.no_grad():
                a = int(q_net(torch.as_tensor(obs, dtype=torch.float32)[None]).argmax())
        obs2, r, term, trunc, _ = env.step(a)
        buf.add(obs, a, r, obs2, float(term))  # truncation không phải kết thúc thật
        obs, ep_ret = obs2, ep_ret + r
        if term or trunc:
            returns.append(ep_ret)
            if verbose and len(returns) % 20 == 0:
                print(f"step {step:6d}  ep {len(returns):4d}  return(10) {np.mean(returns[-10:]):6.1f}")
            obs, _ = env.reset()
            ep_ret = 0.0
        if len(buf) >= 1000:
            loss = dqn_loss(q_net, target_net, buf.sample(128))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q_net.parameters(), 10.0)
            opt.step()
            with torch.no_grad():  # cập nhật mềm target: theta- <- tau theta + (1 - tau) theta-
                for p, pt in zip(q_net.parameters(), target_net.parameters()):
                    pt.mul_(0.995).add_(0.005 * p)
    return q_net, float(np.mean(returns[-10:]))


if __name__ == "__main__":
    env = CliffWalking()
    V, pi = value_iteration(env)
    print("Value iteration: độ dài đường tối ưu =", len(greedy_path(env, pi)) - 1, "bước")
    _, pi2, it = policy_iteration(env)
    print(f"Policy iteration hội tụ sau {it} vòng, cùng policy: {np.array_equal(pi, pi2)}")
    for m in ("q_learning", "sarsa"):
        Q, rets = td_learning(env, m)
        path = greedy_path(env, Q.argmax(1))
        print(f"{m:10s}: đường tham lam {len(path) - 1:2d} bước, lợi nhuận TB 100 ep cuối khi huấn luyện {rets[-100:].mean():7.1f}")
    if len(sys.argv) > 1 and sys.argv[1] == "dqn":
        _, ret = train_dqn(verbose=True)
        print("DQN return trung bình 10 ep cuối:", ret)
