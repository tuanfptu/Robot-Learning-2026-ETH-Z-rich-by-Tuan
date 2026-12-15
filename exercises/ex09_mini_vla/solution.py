"""Ex09: Mini-VLA: policy điều kiện ngôn ngữ, hành động rời rạc, test-time scaling và GRPO (L09, L10).

Thế giới: lưới 7x7 có 3 khối màu (đỏ, xanh lá, xanh dương) ở vị trí ngẫu nhiên.
Câu lệnh: "đi tới khối đỏ" ... Robot có 4 hành động (token): lên, xuống, trái, phải.
Thành công (phần thưởng 1) khi robot tới ô của khối được nhắc tới trong tối đa 12 bước; đi qua khối khác không tính.

Phần 1 (L09): tokenizer câu lệnh + policy "VLA" tí hon (nhúng ngôn ngữ + trạng thái -> logits hành động), học BC.
Phần 2 (L10): best-of-N: lấy mẫu N quỹ đạo, dùng verifier chọn quỹ đạo tốt nhất.
Phần 3 (L10): GRPO: tinh chỉnh policy bằng RL với advantage tương đối trong nhóm (không cần critic).

Chạy thử (~40 giây):  python solution.py
"""
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

GRID, MAX_STEPS = 7, 12
COLORS = ["đỏ", "xanh_lá", "xanh_dương"]
ACTIONS = ["lên", "xuống", "trái", "phải"]
MOVES = np.array([[0, 1], [0, -1], [-1, 0], [1, 0]])
TEMPLATES = ["đi tới khối {}", "hãy chạm vào khối {}", "di chuyển đến khối {} nhé"]


# ---------------------------------------------------------------------------
# Môi trường
# ---------------------------------------------------------------------------
class BlockWorld:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def reset(self, task=None):
        """task: (vị trí robot, vị trí 3 khối, chỉ số màu mục tiêu, câu lệnh) để tái tạo đúng một tình huống."""
        if task is None:
            cells = self.rng.choice(GRID * GRID, 4, replace=False)
            pos = np.stack([cells // GRID, cells % GRID], axis=1)
            target = int(self.rng.integers(3))
            text = TEMPLATES[self.rng.integers(len(TEMPLATES))].format(COLORS[target])
            task = (pos[0], pos[1:], target, text)
        self.agent, self.blocks, self.target, self.text = task[0].copy(), task[1], task[2], task[3]
        self.task, self.t = task, 0
        return self.obs()

    def obs(self):
        # vị trí robot + vị trí TƯƠNG ĐỐI của 3 khối so với robot (biểu diễn tốt giúp học nhanh hơn nhiều)
        return np.concatenate([self.agent, (self.blocks - self.agent).reshape(-1)]).astype(np.float32) / (GRID - 1)

    def step(self, a: int):
        """Trả về (obs, reward, done). reward = 1 khi tới đúng khối, 0 nếu hết giờ."""
        self.t += 1
        self.agent = np.clip(self.agent + MOVES[a], 0, GRID - 1)
        if np.array_equal(self.agent, self.blocks[self.target]):
            return self.obs(), 1.0, True
        return self.obs(), 0.0, self.t >= MAX_STEPS

    def sample_tasks(self, n: int):
        tasks = []
        for _ in range(n):
            self.reset()
            tasks.append(self.task)
        return tasks

    def expert_action(self) -> int:
        d = self.blocks[self.target] - self.agent
        if d[0] != 0:
            return 3 if d[0] > 0 else 2
        return 0 if d[1] > 0 else 1


# ---------------------------------------------------------------------------
# Phần 1: Tokenizer ngôn ngữ và policy
# ---------------------------------------------------------------------------
class WordTokenizer:
    """Tokenizer theo từ (tách theo khoảng trắng). id 0 = <pad>, 1 = <unk>."""

    def __init__(self, texts):
        words = sorted({w for t in texts for w in t.split()})
        self.vocab = {"<pad>": 0, "<unk>": 1, **{w: i + 2 for i, w in enumerate(words)}}

    def encode(self, texts, max_len: int = 8) -> torch.Tensor:
        """Danh sách câu -> tensor (B, max_len) id, cắt bớt nếu dài, đệm 0 nếu ngắn."""
        # BEGIN SOLUTION: map từng từ qua vocab (không có -> 1), cắt/đệm
        out = torch.zeros(len(texts), max_len, dtype=torch.long)
        for i, t in enumerate(texts):
            ids = [self.vocab.get(w, 1) for w in t.split()][:max_len]
            out[i, :len(ids)] = torch.tensor(ids)
        return out
        # END SOLUTION


ALL_TEXTS = [t.format(c) for t in TEMPLATES for c in COLORS]


class TinyVLA(nn.Module):
    """Nhúng từ -> trung bình (bỏ <pad>) = biểu diễn ngôn ngữ ℓ; ghép [ℓ, trạng thái] -> MLP -> logits hành động.
    (Một VLA thật thay phần nhúng bằng VLM tiền huấn luyện và trạng thái bằng ảnh, nhưng giao diện giống hệt:
    đầu vào = lệnh + quan sát, đầu ra = phân phối trên các token hành động.)"""

    def __init__(self, vocab_size: int, d: int = 32, obs_dim: int = 8, hidden: int = 128):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d, padding_idx=0)
        self.mlp = nn.Sequential(nn.Linear(d + obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, len(ACTIONS)))

    def language(self, tokens):
        # BEGIN SOLUTION: trung bình nhúng trên các token khác 0 (dùng mask), tránh chia cho 0
        mask = (tokens != 0).float().unsqueeze(-1)
        return (self.emb(tokens) * mask).sum(1) / mask.sum(1).clamp_min(1)
        # END SOLUTION

    def forward(self, tokens, obs):
        return self.mlp(torch.cat([self.language(tokens), obs], dim=-1))


def collect_demos(n_episodes: int, seed: int = 0):
    env = BlockWorld(seed)
    texts, obs, acts = [], [], []
    for _ in range(n_episodes):
        o, done = env.reset(), False
        while not done:
            a = env.expert_action()
            texts.append(env.text), obs.append(o), acts.append(a)
            o, _, done = env.step(a)
    return texts, torch.tensor(np.array(obs)), torch.tensor(acts)


def train_bc(tok: WordTokenizer, texts, obs, acts, steps: int = 1500, seed: int = 0):
    torch.manual_seed(seed)
    model = TinyVLA(len(tok.vocab))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    T = tok.encode(texts)
    for _ in range(steps):
        idx = torch.randint(0, len(acts), (128,))
        loss = nn.functional.cross_entropy(model(T[idx], obs[idx]), acts[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def rollout(model, tok, env: BlockWorld, task, temperature: float = 1.0, greedy: bool = False, generator=None):
    """Chạy một episode từ task. Trả về (reward, log_probs list (có grad), các hành động)."""
    o = env.reset(task)
    t = tok.encode([env.text])
    logps, acts, done, r = [], [], False, 0.0
    while not done:
        logits = model(t, torch.as_tensor(o)[None])[0] / temperature
        d = Categorical(logits=logits)
        a = logits.argmax() if greedy else torch.multinomial(d.probs, 1, generator=generator)[0]
        logps.append(d.log_prob(a))
        acts.append(int(a))
        o, r, done = env.step(int(a))
    return r, logps, acts


@torch.no_grad()
def success_rate(model, tok, n: int = 200, seed: int = 123, greedy: bool = True):
    env, g = BlockWorld(seed), torch.Generator().manual_seed(seed)
    tasks = env.sample_tasks(n)
    return float(np.mean([rollout(model, tok, env, task, greedy=greedy, generator=g)[0] for task in tasks]))


# ---------------------------------------------------------------------------
# Phần 2: Test-time scaling bằng best-of-N
# ---------------------------------------------------------------------------
def verifier(env: BlockWorld, actions) -> float:
    """Verifier "mô phỏng": phát lại chuỗi hành động trong một bản sao môi trường và trả về điểm.
    (Trong thực tế verifier có thể là value function, reward model học được, hoặc VLM chấm điểm.)"""
    sim = BlockWorld()
    sim.reset(env.task)
    r = 0.0
    for a in actions:
        _, r, done = sim.step(a)
        if done:
            break
    return r * (1 - 0.01 * len(actions))  # thành công thì thưởng thêm cho lời giải ngắn


@torch.no_grad()
def best_of_n(model, tok, env: BlockWorld, task, n: int, temperature: float = 1.0, generator=None):
    """Lấy mẫu n quỹ đạo (ứng viên), chấm bằng verifier, trả về reward THẬT của ứng viên được chọn."""
    # BEGIN SOLUTION: n lần rollout -> danh sách (actions, reward); chọn theo verifier
    cands = [rollout(model, tok, env, task, temperature, generator=generator) for _ in range(n)]
    best = max(cands, key=lambda c: verifier(env, c[2]))
    return best[0]
    # END SOLUTION


# ---------------------------------------------------------------------------
# Phần 3: GRPO (Group Relative Policy Optimization, DeepSeekMath 2024)
# ---------------------------------------------------------------------------
def group_advantages(rewards: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """rewards (G,) của G lời giải cho CÙNG một câu hỏi/tình huống -> A_i = (r_i - mean) / (std + eps).
    Nếu mọi r_i bằng nhau, advantage = 0 (không có tín hiệu học)."""
    # BEGIN SOLUTION
    return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + eps)
    # END SOLUTION


def grpo_loss(group_logps, advantages, ref_logps=None, beta: float = 0.0):
    """group_logps: danh sách G tensor (T_i,) log-prob các token hành động của từng quỹ đạo.
    Loss = -mean_i [ A_i * mean_t log pi(a_t) ] (+ beta * KL ước lượng với policy tham chiếu nếu có).
    (Bản on-policy, 1 bước cập nhật mỗi batch nên tỷ số importance = 1 và không cần clip.)"""
    # BEGIN SOLUTION: trung bình theo token trong mỗi quỹ đạo, nhân advantage, trung bình theo nhóm
    per_traj = torch.stack([lp.mean() for lp in group_logps])
    loss = -(advantages * per_traj).mean()
    # END SOLUTION
    if ref_logps is not None and beta > 0:
        # ước lượng KL "k3" (Schulman): exp(ref - cur) - (ref - cur) - 1, luôn >= 0
        kl = torch.stack([(torch.exp(r - c) - (r - c) - 1).mean() for c, r in zip(group_logps, ref_logps)]).mean()
        loss = loss + beta * kl
    return loss


def train_grpo(model, tok, n_groups: int = 1000, G: int = 8, lr: float = 3e-4, seed: int = 0, verbose: bool = False):
    """Mỗi "nhóm" = một tình huống mới + G quỹ đạo lấy mẫu từ policy hiện tại; một bước cập nhật mỗi nhóm."""
    env, g = BlockWorld(seed + 1000), torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for i in range(n_groups):
        if verbose and i % 250 == 0:
            print(f"  GRPO nhóm {i:4d}: thành công (lấy mẫu) {success_rate(model, tok, greedy=False):.2f}")
        env.reset()
        group = [rollout(model, tok, env, env.task, generator=g) for _ in range(G)]
        # phần thưởng kết quả (outcome reward): 1 nếu thành công, nhân hệ số nhỏ để ưu tiên lời giải ngắn
        r = torch.tensor([c[0] * (1 - 0.01 * len(c[2])) for c in group])
        A = group_advantages(r)
        if torch.all(A == 0):  # cả nhóm cùng kết quả -> không có tín hiệu, bỏ qua (đặc điểm của GRPO)
            continue
        loss = grpo_loss([torch.stack(c[1]) for c in group], A)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


if __name__ == "__main__":
    tok = WordTokenizer(ALL_TEXTS)
    print("token:", tok.encode(["đi tới khối đỏ"]).tolist())
    texts, obs, acts = collect_demos(100)  # cố tình ít dữ liệu -> policy trung bình
    model = train_bc(tok, texts, obs, acts, steps=800)
    print(f"BC (100 demo): thành công greedy {success_rate(model, tok):.2f}, lấy mẫu {success_rate(model, tok, greedy=False):.2f}")

    env, g = BlockWorld(7), torch.Generator().manual_seed(0)
    tasks = env.sample_tasks(100)
    for n in (1, 4, 16):
        s = np.mean([best_of_n(model, tok, env, t, n, generator=g) for t in tasks])
        print(f"best-of-{n:2d}: thành công {s:.2f}")

    train_grpo(model, tok, verbose=True)
    print(f"sau GRPO: thành công greedy {success_rate(model, tok):.2f}, lấy mẫu {success_rate(model, tok, greedy=False):.2f}")
