"""Ex05: Policy gradient: REINFORCE, baseline, GAE, PPO (L05; phần 3 homework 4 ETH).

Môi trường: CartPole-v1 (gymnasium). Chạy thử:
    python solution.py reinforce   (~1 phút)
    python solution.py ppo         (~1–2 phút)
"""
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


# ---------------------------------------------------------------------------
# Phần 1: Các đại lượng cơ bản
# ---------------------------------------------------------------------------
def rewards_to_go(rewards: torch.Tensor, gamma: float) -> torch.Tensor:
    """G_t = sum_{t' >= t} gamma^{t'-t} r_{t'} cho một episode (T,)."""
    # BEGIN SOLUTION: duyệt ngược với biến chạy
    out = torch.zeros_like(rewards)
    g = 0.0
    for t in reversed(range(len(rewards))):
        g = rewards[t] + gamma * g
        out[t] = g
    return out
    # END SOLUTION


def reinforce_loss(log_probs: torch.Tensor, returns: torch.Tensor, baseline: float = 0.0) -> torch.Tensor:
    """Mất mát REINFORCE (để MINIMIZE): -mean( log pi(a_t|s_t) * (G_t - b) ).

    returns được coi là hằng số (không lan truyền gradient qua nó).
    """
    # BEGIN SOLUTION: -(log_probs * (returns.detach() - baseline)).mean()
    return -(log_probs * (returns.detach() - baseline)).mean()
    # END SOLUTION


def compute_gae(rewards, values, next_values, dones, gamma: float = 0.99, lam: float = 0.95):
    """Generalized Advantage Estimation trên một rollout dài T (có thể chứa nhiều episode).

    delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)
    A_t     = delta_t + gamma * lam * (1 - done_t) * A_{t+1}
    Trả về (advantages (T,), returns = advantages + values (T,)).
    """
    T = len(rewards)
    adv = torch.zeros(T)
    # BEGIN SOLUTION: vòng lặp ngược t = T-1..0, giữ last_adv
    last_adv = 0.0
    for t in reversed(range(T)):
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_values[t] * nonterminal - values[t]
        last_adv = delta + gamma * lam * nonterminal * last_adv
        adv[t] = last_adv
    # END SOLUTION
    return adv, adv + values


def ppo_clip_loss(new_log_probs, old_log_probs, advantages, clip_eps: float = 0.2):
    """-mean( min(r A, clip(r, 1-eps, 1+eps) A) ),  r = exp(new - old)."""
    # BEGIN SOLUTION: ratio = exp(new - old); hai số hạng; lấy min; đổi dấu
    ratio = torch.exp(new_log_probs - old_log_probs)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages
    return -torch.min(unclipped, clipped).mean()
    # END SOLUTION


# ---------------------------------------------------------------------------
# Phần 2: Mạng
# ---------------------------------------------------------------------------
class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int = 4, n_actions: int = 2, hidden: int = 64):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                   nn.Linear(hidden, n_actions))
        self.critic = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                    nn.Linear(hidden, 1))

    def dist(self, obs):
        return Categorical(logits=self.actor(obs))

    def value(self, obs):
        return self.critic(obs).squeeze(-1)


# ---------------------------------------------------------------------------
# Phần 3: Huấn luyện
# ---------------------------------------------------------------------------
def train_reinforce(episodes: int = 600, gamma: float = 0.99, lr: float = 1e-2, seed: int = 0,
                    use_baseline: bool = True, verbose: bool = False):
    """REINFORCE với reward-to-go và baseline = trung bình returns của episode (có thể tắt)."""
    import gymnasium as gym

    torch.manual_seed(seed)
    env = gym.make("CartPole-v1")
    model = ActorCritic()
    opt = torch.optim.Adam(model.actor.parameters(), lr=lr)
    history = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        log_probs, rewards, done = [], [], False
        while not done:
            d = model.dist(torch.as_tensor(obs, dtype=torch.float32))
            a = d.sample()
            log_probs.append(d.log_prob(a))
            obs, r, term, trunc, _ = env.step(int(a))
            rewards.append(r)
            done = term or trunc
        G = rewards_to_go(torch.tensor(rewards, dtype=torch.float32), gamma)
        b = G.mean().item() if use_baseline else 0.0
        loss = reinforce_loss(torch.stack(log_probs), G, b)
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append(sum(rewards))
        if verbose and ep % 50 == 0:
            print(f"ep {ep:4d} return(20) {np.mean(history[-20:]):6.1f}")
    return model, history


def train_ppo(total_steps: int = 100_000, n_envs: int = 8, n_steps: int = 128, epochs: int = 4,
              minibatch: int = 256, gamma: float = 0.99, lam: float = 0.95, clip_eps: float = 0.2,
              lr: float = 2.5e-4, vf_coef: float = 0.5, ent_coef: float = 0.01, seed: int = 0,
              verbose: bool = False):
    """PPO với N môi trường song song (vector env). Trả về (model, lợi nhuận các episode)."""
    import gymnasium as gym

    torch.manual_seed(seed)
    # SAME_STEP: khi một env kết thúc, obs trả về là obs reset; obs cuối nằm trong info["final_obs"].
    envs = gym.vector.SyncVectorEnv([lambda: gym.make("CartPole-v1") for _ in range(n_envs)],
                                    autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    model = ActorCritic()
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)
    obs, _ = envs.reset(seed=seed)
    obs = torch.as_tensor(obs, dtype=torch.float32)
    ep_returns, running = [], np.zeros(n_envs)
    n_updates = total_steps // (n_envs * n_steps)
    for update in range(n_updates):
        buf = {k: [] for k in ("obs", "act", "logp", "rew", "done", "val", "next_val")}
        for _ in range(n_steps):
            with torch.no_grad():
                d = model.dist(obs)
                a = d.sample()
                v = model.value(obs)
            nobs, r, term, trunc, info = envs.step(a.numpy())
            done = term | trunc
            nobs_t = torch.as_tensor(nobs, dtype=torch.float32)
            with torch.no_grad():
                # V(s') chỉ dùng khi chưa kết thúc; (đơn giản hóa: coi bị cắt ở 500 bước cũng là kết thúc)
                nv = model.value(nobs_t)
            running += r
            for i in np.flatnonzero(done):
                ep_returns.append(running[i])
                running[i] = 0
            for k, val in zip(buf, (obs, a, d.log_prob(a), torch.as_tensor(r, dtype=torch.float32),
                                    torch.as_tensor(done, dtype=torch.float32), v, nv)):
                buf[k].append(val)
            obs = nobs_t
        B = {k: torch.stack(v) for k, v in buf.items()}  # (n_steps, n_envs, ...)
        adv = torch.zeros(n_steps, n_envs)
        ret = torch.zeros(n_steps, n_envs)
        for i in range(n_envs):
            adv[:, i], ret[:, i] = compute_gae(B["rew"][:, i], B["val"][:, i], B["next_val"][:, i],
                                               B["done"][:, i], gamma, lam)
        flat = lambda x: x.reshape(n_steps * n_envs, *x.shape[2:])
        b_obs, b_act, b_logp, b_adv, b_ret = map(flat, (B["obs"], B["act"], B["logp"], adv, ret))
        for _ in range(epochs):
            perm = torch.randperm(len(b_obs))
            for start in range(0, len(b_obs), minibatch):
                idx = perm[start:start + minibatch]
                mb_adv = b_adv[idx]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                d = model.dist(b_obs[idx])
                # BEGIN SOLUTION: loss = ppo_clip_loss + vf_coef * MSE(value, return) - ent_coef * entropy; bước tối ưu
                pg_loss = ppo_clip_loss(d.log_prob(b_act[idx]), b_logp[idx], mb_adv, clip_eps)
                v_loss = ((model.value(b_obs[idx]) - b_ret[idx]) ** 2).mean()
                loss = pg_loss + vf_coef * v_loss - ent_coef * d.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                # END SOLUTION
        if verbose and update % 10 == 0 and ep_returns:
            print(f"update {update:4d}  episodes {len(ep_returns):5d}  return(20) {np.mean(ep_returns[-20:]):6.1f}")
    return model, ep_returns


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "ppo"
    if which == "reinforce":
        _, h = train_reinforce(verbose=True)
    else:
        _, h = train_ppo(verbose=True)
    print("lợi nhuận TB 20 episode cuối:", np.mean(h[-20:]))
