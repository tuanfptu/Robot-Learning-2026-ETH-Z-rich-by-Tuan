# L04. Reinforcement Learning I: Value function

> **Sau bài này bạn sẽ:** hiểu vì sao RL tối ưu được reward không khả vi; dùng phương trình Bellman; cài value iteration, policy iteration, Q-learning, SARSA; hiểu DQN (replay + target network, Double DQN); biết ba cách xử lý action liên tục (discretization, sampling/CEM, DDPG).
>
> Video: Lecture 4 (playlist) · Bài tập: [ex04_value_based_rl](../exercises/ex04_value_based_rl/) · Khách mời: [Aviral Kumar](../guest_lectures/G03_aviral_kumar.md)

## 1. Vì sao RL tối ưu được reward "nhảy bậc"?

Ví dụ: xe trên đường núi, +1 nếu ở trên đường, −1 nếu rơi xuống vực. Reward là **hàm bậc thang** (Heaviside): không khả vi, gradient bằng 0 khắp nơi trừ chỗ nhảy.

RL vẫn học được vì nó tối ưu **kỳ vọng**. Với policy ngẫu nhiên, việc rơi là một biến cố Bernoulli, và **reward kỳ vọng mượt theo tham số policy**. Hình dung: kỳ vọng là **tích chập của reward với mật độ policy**, làm mượt hàm bậc thang. Đó là lý do sâu xa RL tối ưu *distribution* action chứ không phải action thô.

## 2. Value function và bootstrapping

Tính $`J(\pi)`$ đòi hỏi chạy hết trajectory mới biết tốt hay xấu: phải rơi xuống vực mới biết vực là xấu. Dùng tính Markov để tách tương lai khỏi quá khứ.

**Value function** $`V^\pi(s)`$ = expected return **từ state s trở đi**. $`J(\pi) = \mathbb E_{s_0}[V^\pi(s_0)]`$.

**Bootstrapping**: tách tổng vô hạn thành "bây giờ" + "tương lai chiết khấu":
```math
\sum_{t\ge0}\gamma^t r_t = r_0 + \gamma\underbrace{\sum_{t\ge1}\gamma^{t-1}r_t}_{\text{chính là } V(s_1)}
```
⇒ **phương trình Bellman kỳ vọng**:
```math
V^\pi(s) = \mathbb E_{a\sim\pi(\cdot\mid s),\ s'\sim P(\cdot\mid s,a)}\big[r(s,a) + \gamma V^\pi(s')\big]
```
Biến bài toán infinite horizon thành **đệ quy một bước**.

## 3. Tối ưu

$`V^*(s) = \max_\pi V^\pi(s)`$: trần mà bất kỳ policy nào đạt được từ s. Có $`V^*`$ thì action tối ưu chỉ là **nhìn trước một bước một cách tham lam**:
```math
\pi^*(s) = \arg\max_a \mathbb E_{s'}\big[r(s,a) + \gamma V^*(s')\big]
```

## 4. Value iteration

1. Khởi tạo $`V_0(s) = 0`$.
2. Lặp đến khi $`\max_s|V_{k+1}(s) - V_k(s)| < \epsilon`$:
```math
V_{k+1}(s) \leftarrow \max_a\Big[r(s,a) + \gamma\sum_{s'}P(s'\mid s,a)V_k(s')\Big]
```
3. Trích $`\pi^*(s) = \arg\max_a[\dots]`$.

Convergence nhờ **toán tử Bellman là contraction mapping** (hệ số γ). Trên gridworld (đích +1, ô nguy hiểm −1, agent đi đúng hướng 80%, lệch hai bên 10%/10%), giá trị **lan ngược** từ đích ra từng ô một: quy hoạch động thuần túy.

Giới hạn: **cần dynamics model**; quét mọi state, $`O(|S|^2|A|)`$ mỗi vòng; chỉ dùng được khi state space **rời rạc và nhỏ**.

## 5. Policy evaluation và policy iteration

**Policy evaluation** (policy có sẵn tốt cỡ nào?): thay max bằng kỳ vọng theo π:
```math
V_{k+1}(s) \leftarrow \sum_a \pi(a\mid s)\Big[r(s,a) + \gamma\sum_{s'}P(s'\mid s,a)V_k(s')\Big]
```

**Policy iteration** xen kẽ:
- Đánh giá $`V^{\pi_j}`$ (lặp đến convergence).
- Cải thiện: $`\pi_{j+1}(s) = \arg\max_a[r + \gamma\sum P V^{\pi_j}]`$.

Chắc chắn convergence (số policy deterministic hữu hạn, mỗi bước cải thiện ngặt).

## 6. Hàm Q: "nuốt" model vào trong

Action theo V cần model **lúc chạy** để thử mọi cặp (s, a), chậm với robot tần số cao. **Hàm Q** đưa kỳ vọng state transition vào lúc training:
```math
Q^*(s,a) = r(s,a) + \gamma\,\mathbb E_{s'}\big[\max_{a'}Q^*(s',a')\big], \qquad V^*(s) = \max_a Q^*(s,a)
```
Lúc chạy chỉ cần $`\pi^*(s) = \arg\max_a Q^*(s,a)`$, **không cần model**. Đổi lại Q có nhiều chiều hơn (phụ thuộc cả a).

## 7. Q-learning: không cần model cả lúc training

Thay kỳ vọng bằng **một sample kinh nghiệm** $`(s_t, a_t, r_t, s_{t+1})`$:
```math
Q(s_t,a_t) \leftarrow (1-\alpha)\,Q(s_t,a_t) + \alpha\big[\underbrace{r_t + \gamma\max_a Q(s_{t+1},a)}_{\text{TD target}}\big]
```
(nếu $`s_{t+1}`$ là state kết thúc thì target chỉ là $`r_t`$). Thế giới đóng vai trò simulation của chính nó. Exploration bằng **ε-greedy**.

### Off-policy và on-policy

Dữ liệu do policy nào thu có quan trọng không? **Không**, với Q-learning: max trong target đánh giá action tối ưu bất kể hành vi. ⇒ **Q-learning là off-policy**: học từ dữ liệu bất kỳ (ngẫu nhiên, policy cũ, demo người) ⇒ cho phép **replay buffer**.

| | Target | Ý nghĩa |
|---|---|---|
| Q-learning (off-policy) | $`r + \gamma\max_{a'}Q(s',a')`$ | "tốt nhất tôi có thể làm tiếp" |
| SARSA (on-policy) | $`r + \gamma Q(s',a')`$, $`a'`$ là action thực sự chọn | "điều tôi sẽ thực sự làm tiếp" |

**CliffWalking**: Q-learning học đường tối ưu sát mép vực (nhưng khi còn exploration ε thì hay rơi); SARSA học đường **an toàn** xa vực vì nó tính cả lỗi exploration của chính mình.

## 8. Deep RL rời rạc: DQN

**Lời nguyền số chiều**: một chồng 4 khung hình Atari 84×84 có $`256^{84\times84\times4}`$ state, không thể lập bảng. **DQN** (Mnih et al. 2013/2015): thay bảng Q bằng CNN, input là pixel, output là vector Q cho mỗi action rời rạc. Thuật toán + kiến trúc + hyperparameter duy nhất học được **49 game Atari** từ pixel.

Hai sáng kiến then chốt:
1. **Experience replay**: lưu chuyển tiếp vào buffer, lấy minibatch ngẫu nhiên ⇒ phá tương quan thời gian (gần i.i.d.), tái dùng mỗi sample nhiều lần.
2. **Target network trễ** $`\theta^-`$: nếu target và dự đoán cùng thay đổi mỗi bước thì mất ổn định. Giữ một bản sao đóng băng:
```math
L(\theta) = \mathbb E_{\mathcal D}\Big[\big(r + \gamma\max_{a'}Q(s',a';\theta^-) - Q(s,a;\theta)\big)^2\Big]
```
cập nhật $`\theta^-`$ chậm (moving average) hoặc định kỳ ($`\theta^-\leftarrow\theta`$ mỗi N bước).

**Thiên lệch estimate quá cao**: max của các estimate noise ≥ max của giá trị thật. **Double DQN**: mạng online *chọn*, mạng target *đánh giá*:
```math
y = r + \gamma\,Q\big(s', \arg\max_{a'}Q(s',a';\theta);\ \theta^-\big)
```

## 9. Action liên tục: ba con đường

Robot có action liên tục, ví dụ $`a = [\tau_1,\dots,\tau_7]\in\mathbb R^7`$, không argmax được trên tập vô hạn.

**(1) Discretization**: chia lưới rồi dùng DQN. Đơn giản nhưng tăng **mũ** theo số DoF. Trường hợp đặc biệt thông minh: **rời rạc theo không gian ảnh** (Zeng et al. 2018, *Learning Synergies between Pushing and Grasping*): mạng tích chập toàn phần trên bản đồ độ cao RGB-D → **bản đồ Q dày đặc** (một Q mỗi pixel × 16 góc xoay). Robot tự **exploration ra việc đẩy trước khi gắp** (tách vật khỏi đống lộn xộn) chỉ từ reward.

**(2) Sampling**: lấy N action ngẫu nhiên, đánh giá Q, chọn tốt nhất. Thông minh hơn: **Cross-Entropy Method (CEM)**:
1. Lấy N sample $`a^{(i)}\sim\mathcal N(\mu_k,\sigma_k)`$.
2. Giữ M sample Q cao nhất ("elite").
3. $`\mu_{k+1}, \sigma_{k+1}`$ = mean, std của elite. Lặp K vòng, trả về $`\mu_K`$.

Không cần gradient; đơn mode; tốn N×K lần chạy mạng mỗi bước điều khiển. **QT-Opt** (Kalashnikov et al. 2018): Q-learning + CEM trên robot thật, **96% gắp thành công vật lạ**, replay buffer 580k lần gắp thật từ một "trang trại" ~7 cánh tay.

**(3) Học luôn argmax: DDPG** (Lillicrap et al. 2015): mạng **actor** $`\mu_\phi(s)\approx\arg\max_a Q(s,a)`$, chạy một lần là có action. **Critic** $`Q(s,a;\theta)`$ học bằng TD như DQN; actor học theo quy tắc chuỗi:
```math
\nabla_\phi J \approx \mathbb E_s\big[\nabla_a Q(s,a)\big|_{a=\mu_\phi(s)}\nabla_\phi\mu_\phi(s)\big]
```
"Hỏi critic hướng nào làm Q tăng, đẩy actor về hướng đó." Exploration: cộng noise Gauss $`a = \mu_\phi(s) + \epsilon`$. DDPG **nổi tiếng mong manh**: nhạy hyperparameter, hay không convergence. (SAC ở L05 là bản kế nhiệm ổn định hơn.)

## 10. Bảng classification cuối bài

| | Chính xác (VI/PI) | Q-learning / SARSA | DQN / Double DQN | DDPG / QT-Opt |
|---|---|---|---|---|
| Dynamics model | cần | không | không | không |
| State | rời rạc, nhỏ | rời rạc, nhỏ | ảnh nhiều chiều | ảnh nhiều chiều |
| Action | rời rạc | rời rạc | rời rạc | **liên tục** |
| Policy | bảng | bảng | neural network | actor + critic |
| Off-policy | — | Q ✓ / SARSA ✗ | ✓ (replay) | ✓ (replay) |
| Convergence | ✓ đảm bảo | ✓ (bảng + exploration đủ) | ✗ | ✗ mong manh |
| Ý chính | Bellman là contraction mapping | TD từ kinh nghiệm | replay + target net | actor học argmax |

**Deadly triad** (Sutton & Barto): xấp xỉ hàm + bootstrapping + off-policy ⇒ có thể phân kỳ. DQN sống sót nhờ target network và replay.

## 🧠 Tự kiểm tra
1. Vì sao reward bậc thang vẫn tối ưu được bằng gradient trong RL?
2. Value iteration cần gì mà Q-learning không cần?
3. Vì sao Q-learning là off-policy còn SARSA là on-policy? Hệ quả trên CliffWalking?
4. Bỏ target network khỏi DQN thì sao?
5. Vì sao max gây estimate quá cao? Double DQN sửa thế nào?
6. So sánh CEM và DDPG về chi phí lúc chạy.

<details><summary>Gợi ý</summary>

1. Kỳ vọng theo policy ngẫu nhiên làm mượt reward function.
2. Model $`P`$, $`R`$.
3. Target dùng max (policy tham lam) bất kể hành vi; SARSA dùng action thật. Q-learning đi sát vực, SARSA đi xa.
4. Target dịch chuyển theo từng bước gradient → dao động/phân kỳ.
5. $`\mathbb E[\max_i X_i]\ge\max_i\mathbb E[X_i]`$; tách chọn và đánh giá ra hai mạng.
6. CEM: N×K lần chạy Q mỗi bước; DDPG: 1 lần chạy actor.
</details>

## Paper thảo luận tuần này (ETH)
- Salimans et al., *Evolution Strategies as a Scalable Alternative to Reinforcement Learning*, 2017.
- Zeng et al., *Learning Synergies between Pushing and Grasping with Self-supervised Deep RL*, IROS 2018.
- Luo et al., *Precise and Dexterous Robotic Manipulation via Human-in-the-Loop Reinforcement Learning* (HIL-SERL), 2024.

## Đọc thêm
- **Bắt buộc:** Mnih et al., *Human-level control through deep reinforcement learning*, Nature 2015.
- van Hasselt et al., *Deep RL with Double Q-learning*, 2015.
- Kalashnikov et al., *QT-Opt*, CoRL 2018.
- Lillicrap et al., *Continuous control with deep RL* (DDPG), 2015.
- Sutton & Barto, chương 4 (quy hoạch động), 6 (TD), 11 (deadly triad).
