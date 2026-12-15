# L05. Reinforcement Learning II: Policy Gradient

> **Sau bài này bạn sẽ:** suy ra định lý policy gradient; cài REINFORCE; giảm phương sai bằng reward-to-go, baseline, advantage; hiểu importance sampling để dùng lại dữ liệu; TRPO, PPO; actor-critic; SAC.
>
> Video: Lecture 5 (playlist) · Bài tập: [ex05_policy_gradient](../exercises/ex05_policy_gradient/) · Khách mời: [Andrew Wagenmaker](../guest_lectures/G04_andrew_wagenmaker.md)

L04 học **giá trị** rồi suy ra policy. Bài này **tối ưu policy trực tiếp**: tham số hóa $`\pi_\theta(a\mid s)`$ (ví dụ Gaussian có mean do mạng xuất) và leo gradient của $`J(\theta)`$. Ưu điểm: tự nhiên với hành động liên tục và policy ngẫu nhiên.

## 1. Ước lượng J bằng Monte Carlo

Không tính được kỳ vọng giải tích (thế giới chưa biết). Chạy policy N lần rồi lấy trung bình:
```math
J(\theta) \approx \frac1N\sum_i\sum_t r_{i,t}
```
Giả định mọi dữ liệu đến từ **policy hiện tại** ⇒ **on-policy**.

## 2. Định lý policy gradient

Không đạo hàm xuyên qua thế giới được. Viết mục tiêu dạng tích phân:
```math
\nabla_\theta J = \nabla_\theta\int p_\theta(\tau)R(\tau)d\tau = \int\nabla_\theta p_\theta(\tau)R(\tau)d\tau
```
Đây là gradient của mật độ, không phải kỳ vọng, nên chưa lấy mẫu được. **Mẹo log-đạo hàm** ("nhân với 1"): $`\nabla p = p\,\nabla\log p`$:
```math
\boxed{\nabla_\theta J = \mathbb E_{\tau\sim p_\theta}\big[\nabla_\theta\log p_\theta(\tau)\,R(\tau)\big]}
```
Khai triển $`\log p_\theta(\tau) = \log\rho(s_0) + \sum_t\log\pi_\theta(a_t\mid s_t) + \sum_t\log P(s_{t+1}\mid s_t,a_t)`$: các số hạng trạng thái đầu và động lực học không phụ thuộc θ nên **biến mất**. May mắn, vì ta không có chúng:
```math
\nabla_\theta J = \mathbb E\Big[\Big(\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\Big)\Big(\sum_t r_t\Big)\Big]
```

## 3. REINFORCE (Williams 1992)

```
khởi tạo π_θ
lặp:
  thu các rollout {τ_i} bằng π_θ
  ∇J ≈ (1/N) Σ_i [ (Σ_t ∇ log π_θ(a_it|s_it)) · (Σ_t r_it) ]
  θ ← θ + α ∇J
```

**Trực giác: REINFORCE là gradient BC có trọng số theo lợi nhuận.** Gradient BC $`\frac1N\sum_i\sum_t\nabla\log\pi(a_{i,t}\mid s_{i,t})`$ đối xử mọi hành động demo như nhau; REINFORCE nhân mỗi quỹ đạo với tổng thưởng của nó ⇒ tăng xác suất quỹ đạo tốt, giảm quỹ đạo xấu.

## 4. Giảm phương sai

**(1) Nhân quả → reward-to-go.** Vọt lố ở cuối phạt *mọi* hành động, kể cả hành động tốt ở đầu. Nhưng hành động ở t' không ảnh hưởng thưởng ở t < t'. Chỉ dùng thưởng tương lai:
```math
\nabla_\theta J = \mathbb E\Big[\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\sum_{t'\ge t}r_{t'}\Big]
```
Cùng kỳ vọng, phương sai thấp hơn.

**(2) Baseline.** Hai quỹ đạo có lợi nhuận 99 và 101: tín hiệu thật là chênh lệch 2, nhưng REINFORCE nhân gradient với 99 và 101, chỉ ~2% là tín hiệu. Trừ baseline b (ví dụ lợi nhuận trung bình):
```math
\nabla_\theta J = \mathbb E\Big[\sum_t\nabla\log\pi_\theta(a_t\mid s_t)\Big(\sum_{t'\ge t}r_{t'} - b\Big)\Big]
```
Giờ 99 → −1, 101 → +1. **Không thiên lệch**: $`\mathbb E[\nabla\log p_\theta(\tau)\,b] = b\nabla\int p_\theta = b\nabla 1 = 0`$.

**(3) Advantage.** Reward-to-go là ước lượng Monte Carlo một mẫu của $`Q^\pi(s_t,a_t)`$. Baseline lý tưởng là $`V^\pi(s)`$. Hiệu của chúng là **advantage**:
```math
A^\pi(s,a) = Q^\pi(s,a) - V^\pi(s), \qquad \nabla_\theta J = \mathbb E\Big[\sum_t\nabla\log\pi_\theta(a_t\mid s_t)\,A^\pi(s_t,a_t)\Big]
```
"Hành động a tốt hơn trung bình ở trạng thái s bao nhiêu?" Dương → tăng xác suất, âm → giảm.

## 5. Ra khỏi on-policy: importance sampling

**Bức tường on-policy**: gradient giả định mẫu từ policy hiện tại ⇒ phải bỏ dữ liệu sau mỗi bước gradient. Phi thực tế với robot thật (đắt, dễ hỏng).

**Importance sampling**: ước lượng kỳ vọng dưới p bằng mẫu từ q:
```math
\mathbb E_{x\sim p}[f(x)] = \mathbb E_{x\sim q}\Big[\frac{p(x)}{q(x)}f(x)\Big]
```
Yêu cầu q > 0 ở chỗ p > 0; tốt nhất khi p, q gần nhau.

Áp dụng cho quỹ đạo: các số hạng trạng thái đầu và động lực học triệt tiêu, còn lại **tích các tỉ số policy**, tích này **mũ theo T** ⇒ phương sai bùng nổ. Sửa: lấy kỳ vọng theo **từng bước**, tách thành tỉ số hành động (tính được) × tỉ số trạng thái (không tính được), và **xấp xỉ tỉ số trạng thái bằng 1** (đúng khi hai policy gần nhau, đúng điều TRPO/PPO đảm bảo):
```math
\nabla_{\theta'}J \approx \frac1N\sum_{i,t}\frac{\pi_{\theta'}(a_{i,t}\mid s_{i,t})}{\pi_\theta(a_{i,t}\mid s_{i,t})}\nabla_{\theta'}\log\pi_{\theta'}(a_{i,t}\mid s_{i,t})\,\hat A_{i,t}
```
⇒ **thu dữ liệu một lần, đi nhiều bước gradient.**

## 6. Giữ các policy gần nhau

**Điều chuẩn entropy**: để policy không sụp thành tất định (mất "support"), cộng thưởng entropy:
```math
L(\theta') = L_{PG}(\theta') + \beta\,H(\pi_{\theta'}(\cdot\mid s))
```
Rời rạc: $`H = -\sum_a\pi\log\pi`$. Gaussian d chiều: $`H = \frac d2(1+\log2\pi) + \sum_j\log\sigma_j`$.

**TRPO** (Schulman et al. 2015): tối đa mục tiêu thay thế với ràng buộc KL:
```math
\max_{\theta'}\ \mathbb E\Big[\frac{\pi_{\theta'}(a\mid s)}{\pi_\theta(a\mid s)}A^{\pi_\theta}(s,a)\Big]\quad\text{s.t.}\quad\mathbb E_s\big[D_{KL}(\pi_\theta\Vert \pi_{\theta'})\big]\le\epsilon
```
Đảm bảo cải thiện đơn điệu nhưng cần **ma trận Fisher** (đạo hàm bậc 2), rất tốn. (Kết quả đẹp: TRPO huấn luyện chó robot ETH đi trên địa hình gồ ghề sim-to-real.)

**PPO** (Schulman et al. 2017): thay ràng buộc KL bằng **cắt (clip)** tỉ số $`r_t = \pi_{\theta'}/\pi_\theta`$:
```math
L^{CLIP} = \mathbb E\Big[\min\big(r_t\hat A_t,\ \mathrm{clip}(r_t, 1-\epsilon, 1+\epsilon)\hat A_t\big)\Big]
```
Nếu advantage dương: tăng xác suất a nhưng không quá $`1+\epsilon`$; âm: giảm nhưng không dưới $`1-\epsilon`$. Bậc nhất, rẻ, chạy với Adam; là **xương sống của RLHF và GRPO cho LLM**. Đổi lại: không có đảm bảo đơn điệu, vẫn gần on-policy. **OpenAI 2019** dùng PPO + domain randomization giải Rubik bằng bàn tay Shadow 24 DoF.

## 7. Actor-critic

Mục tiêu PPO đầy đủ có ba số hạng:
```math
L^{PPO} = \mathbb E\big[\underbrace{L^{CLIP}}_{\text{actor}} - c_1\underbrace{(V_{\theta'}(s) - V^{targ})^2}_{\text{critic}} + c_2\underbrace{H(\pi_{\theta'})(s)}_{\text{entropy}}\big]
```
- **Actor** (policy gradient) chọn hành động liên tục.
- **Critic** (học giá trị) cung cấp advantage phương sai thấp, học bằng TD (bootstrap mỗi bước, hiệu quả mẫu hơn, đổi lại thiên lệch nhỏ).

Ước lượng advantage phổ biến: **GAE** (Generalized Advantage Estimation): với $`\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)`$,
```math
\hat A_t = \sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l}\quad(\text{tính ngược: } \hat A_t = \delta_t + \gamma\lambda(1-d_t)\hat A_{t+1})
```
λ = 0: TD một bước (thiên lệch, ít phương sai); λ = 1: Monte Carlo. Thực tế λ ≈ 0.95.

**Mẹo robot:** huấn luyện critic với **thông tin đặc quyền** (vị trí vật chính xác từ mô phỏng); critic bị bỏ khi triển khai nên không sao. Gọi là *asymmetric actor-critic*.

## 8. Soft Actor-Critic (SAC)

**Hoàn toàn off-policy**: critic học trên **replay buffer** (như DQN) ⇒ hiệu quả mẫu nhất. Actor tối đa thưởng **cộng entropy** (vừa khám phá vừa khai thác):
```math
L^{Actor} = \mathbb E_{s\sim\mathcal D,\ a\sim\pi_{\theta'}}\big[\alpha\log\pi_{\theta'}(a\mid s) - Q_\phi(s,a)\big]
```
```math
L^{Critic} = \mathbb E_{\mathcal D}\Big[\Big(Q_\phi(s,a) - \big(r + \gamma(Q_{\bar\phi}(s',a') - \alpha\log\pi(a'\mid s'))\big)\Big)^2\Big],\ a'\sim\pi(\cdot\mid s')
```
Actor lấy trạng thái từ buffer nhưng hỏi policy *hiện tại* sẽ làm gì; critic đóng vai "mô phỏng học được" cho các cặp (s, a) chưa thấy. **Mẹo reparameterization** làm việc lấy mẫu khả vi:
```math
a = \mu_{\theta'}(s) + \sigma_{\theta'}(s)\odot\epsilon,\quad\epsilon\sim\mathcal N(0,I)
```
(cùng mẹo với VAE ở L06; thực tế thêm tanh để giới hạn và dùng hai Q lấy min chống ước lượng quá cao.) SAC trên robot thật: xếp Lego, chó bốn chân, bàn tay khéo léo.

## 9. Tóm tắt chuỗi ý tưởng

REINFORCE → nhân quả + baseline → advantage → importance sampling (nhiều bước/lô dữ liệu) → entropy (giữ support) → TRPO (ràng buộc KL) → PPO (clip) → SAC (off-policy hoàn toàn, hiệu quả mẫu nhất, vẫn phổ biến cho robot thật).

| | PPO | SAC |
|---|---|---|
| Dữ liệu | gần on-policy | off-policy (replay) |
| Hiệu quả mẫu | thấp, cần mô phỏng song song | cao, hợp robot thật |
| Ổn định | rất ổn định | ổn định (hơn DDPG) |
| Dùng nhiều ở | locomotion trong mô phỏng (Isaac Lab), RLHF | thao tác vật trên robot thật |

## 🧠 Tự kiểm tra
1. Vì sao số hạng động lực học biến mất khỏi policy gradient?
2. Chứng minh baseline không làm lệch gradient.
3. Vì sao importance sampling trên cả quỹ đạo không dùng được? Sửa thế nào?
4. PPO lấy min trong $`L^{CLIP}`$ để làm gì?
5. "Asymmetric actor-critic" là gì và vì sao hợp lệ?
6. Vì sao SAC hiệu quả mẫu hơn PPO?

<details><summary>Gợi ý</summary>

1. $`\log P(s'\mid s,a)`$ không phụ thuộc θ.
2. $`\mathbb E[\nabla\log\pi\cdot b] = b\nabla\sum\pi = 0`$.
3. Tích T tỉ số → phương sai mũ; dùng tỉ số từng bước và giữ policy gần nhau.
4. Cận dưới bi quan, không thưởng khi policy đi quá xa.
5. Critic thấy thông tin đặc quyền khi huấn luyện; chỉ actor được triển khai.
6. Dùng lại mọi chuyển tiếp trong replay buffer nhiều lần.
</details>

## Paper thảo luận tuần này (ETH)
- Levine et al., *End-to-End Training of Deep Visuomotor Policies*, 2015.
- Ma et al., *Eureka: Human-Level Reward Design via Coding Large Language Models*, 2023.
- Rosete-Beas et al., *Latent Plans for Task-Agnostic Offline Reinforcement Learning*, CoRL 2022.

## Đọc thêm
- **Bắt buộc:** Schulman et al., *Proximal Policy Optimization Algorithms*, 2017.
- Schulman et al., *Trust Region Policy Optimization*, 2015; *GAE*, 2016.
- **Bắt buộc:** Haarnoja et al., *Soft Actor-Critic*, 2018.
- OpenAI et al., *Solving Rubik's Cube with a Robot Hand*, 2019.
- OpenAI Spinning Up: *Intro to Policy Optimization* (bài giảng online rất tốt).
