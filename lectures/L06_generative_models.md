# L06. Generative model: AE, VAE, VQ-VAE, Diffusion, Flow Matching

> **Sau bài này bạn sẽ:** hiểu vì sao hành vi robot cần generative model; nắm autoencoder → VAE (reparameterization) → VQ-VAE (codebook); diffusion (DDPM, DDIM, classifier-free guidance); Diffusion Policy; flow matching và rectified flow; thấy mối liên hệ thống nhất giữa chúng.
>
> Video: Lecture 6 (playlist) · Bài tập: [ex06_generative_policy](../exercises/ex06_generative_policy/) · Khách mời: [Cheng Chi](../guest_lectures/G05_cheng_chi.md) (tác giả Diffusion Policy)

**Động lực** (từ L03): hành vi người **multi-modal**; policy MSE deterministic lấy trung bình các mode và thất bại. Ta cần học **cả distribution** $`p(a\mid o)`$ và **sampling** từ nó.

## 1. Autoencoder → VAE

**Autoencoder**: encoder nén $`z = f_\phi(x)`$, decoder reconstruction $`x' = g_\theta(z)`$, loss $`\Vert x - g_\theta(f_\phi(x))\Vert ^2`$. Self-supervised; bottleneck buộc học feature hữu ích. Giới hạn: latent space không có cấu trúc; z deterministic ⇒ **không sinh được dữ liệu mới**.

**VAE**: encoder xuất **distribution** $`q_\phi(z\mid x) = \mathcal N(\mu,\sigma^2)`$, regularization về prior $`p(z) = \mathcal N(0,I)`$. Tối đa **ELBO**:
```math
\log p_\theta(x) \ge \underbrace{-\mathrm{KL}\big(q_\phi(z\mid x)\,\Vert \,p(z)\big)}_{\text{regularization}} + \underbrace{\mathbb E_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]}_{\text{reconstruction}}
```
Lúc sinh: lấy $`z\sim p(z)`$, giải mã (không cần encoder).

### Mẹo reparameterization
Sampling không khả vi. Viết lại $`z = \mu_\phi(x) + \sigma_\phi(x)\odot\epsilon`$, $`\epsilon\sim\mathcal N(0,I)`$: tính ngẫu nhiên nằm ngoài, gradient chảy vào μ, σ.
- **Estimate score-function (= REINFORCE ở L05)**: $`\nabla_\phi\mathbb E_{q_\phi}[f(z)] = \mathbb E[f(z)\nabla_\phi\log q_\phi(z\mid x)]`$: chỉ biết sample tốt hay xấu, không biết dịch μ, σ hướng nào ⇒ **variance cao**.
- **Reparameterization**: $`\mathbb E_\epsilon[\nabla_\phi f(\mu_\phi + \sigma_\phi\epsilon)]`$: gradient của decoder chỉ hướng cho encoder ⇒ **variance thấp**. (SAC dùng đúng mẹo này.)

### Các kiểu thất bại của VAE
- **Posterior collapse**: decoder quá mạnh modeling thẳng p(x), phớt lờ z.
- **Prior mismatch**: z sampling rơi vào giữa hai mode đã học ⇒ decoder "ảo giác". Với robot, đó có thể là **action không an toàn**.

**Ứng dụng robot:** ACT (Zhao et al. 2023) là CVAE: encoder đọc chuỗi action demo → z ("phong cách"); decoder transformer đọc ảnh + z → chunk action; lúc chạy z = 0.

## 2. VQ-VAE: latent space rời rạc

Thay z liên tục bằng **codebook** $`C = \{e_1,\dots,e_K\}`$, encoder "cam kết" với mã gần nhất:
```math
z_q(x) = e_k,\quad k = \arg\min_j\Vert z_e(x) - e_j\Vert 
```
argmin không khả vi ⇒ **straight-through estimator**: $`z_q = z_e + \mathrm{sg}[z_q - z_e]`$ (sg = stop-gradient: đồng nhất khi chạy xuôi, gradient 0 khi chạy ngược). Loss:
```math
\mathcal L = \underbrace{\Vert x - D(z_q)\Vert ^2}_{\text{reconstruction}} + \underbrace{\Vert \mathrm{sg}(z_e) - e_k\Vert ^2}_{\text{codebook}} + \beta\underbrace{\Vert z_e - \mathrm{sg}(e_k)\Vert ^2}_{\text{commitment}}
```
Sinh **hai giai đoạn**: mã hóa dữ liệu thành chuỗi chỉ số, học prior autoregressive (transformer) trên chỉ số, rồi sampling và giải mã.

Giới hạn: **codebook collapse** (chỉ vài mã được dùng; FSQ là một cách sửa); phải chọn K trước. Ứng dụng: tokenization ảnh/video (Cosmos, GAIA), **latent action** (LAPA, Genie), discretization action cho VLA.

## 3. Diffusion

"Modeling đầy đủ distribution liên tục, không có bottleneck."

**Thuận (thêm noise)**, với noise schedule $`\beta_i`$:
```math
x_{i+1} = \sqrt{1-\beta_{i+1}}\,x_i + \sqrt{\beta_{i+1}}\,\epsilon_i
```
Đặt $`\alpha_i = 1-\beta_i`$, $`\bar\alpha_i = \prod_{j\le i}\alpha_j`$ ⇒ "dịch chuyển tức thời" từ $`x_0`$ đến mức noise bất kỳ:
```math
x_i = \sqrt{\bar\alpha_i}\,x_0 + \sqrt{1-\bar\alpha_i}\,\epsilon
```

**Ngược**: $`p(x_{i-1}\mid x_i)`$ không tính được ⇒ **dự đoán noise đã thêm**, một mục tiêu regression Gauss dễ.

**Mục tiêu**: ELBO của VAE kéo dài T bước; vì các distribution đều Gauss cùng variance, mỗi KL rút gọn thành L2 giữa các mean ⇒ **loss đơn giản** (DDPM, Ho et al. 2020):
```math
\mathcal L_{\text{simple}} = \mathbb E_{i,\epsilon}\big\Vert \epsilon - \epsilon_\theta(x_i, i)\big\Vert ^2
```

**Sampling DDPM**: từ $`x_T\sim\mathcal N(0,I)`$, với i = T…1:
```math
x_{i-1} = \frac{1}{\sqrt{\alpha_i}}\Big(x_i - \frac{1-\alpha_i}{\sqrt{1-\bar\alpha_i}}\epsilon_\theta(x_i,i)\Big) + \sigma_i z
```
Noise tiêm lại giữ đa dạng (nếu deterministic hoàn toàn, sample sụp về trung bình). Mỗi bước = một bước theo **score** $`\nabla\log p`$ + noise Langevin. **Chậm** (~1000 bước), tệ cho điều khiển thời gian thực.

**DDIM**: deterministic, ít bước (~20). Estimate ảnh sạch rồi tái noise deterministic:
```math
\hat x_0 = \frac{x_i - \sqrt{1-\bar\alpha_i}\,\epsilon_\theta}{\sqrt{\bar\alpha_i}},\qquad x_{i-1} = \sqrt{\bar\alpha_{i-1}}\,\hat x_0 + \sqrt{1-\bar\alpha_{i-1}}\,\epsilon_\theta
```
Tách số bước training khỏi số bước inference.

**Điều kiện hóa: classifier-free guidance (CFG)**: ngẫu nhiên bỏ điều kiện c khi training (một mạng học cả có/không điều kiện), khi inference trộn:
```math
\hat\epsilon = \epsilon_\theta(x,t,\varnothing) + w\big(\epsilon_\theta(x,t,c) - \epsilon_\theta(x,t,\varnothing)\big)
```
w lớn → bám điều kiện chặt hơn, ít đa dạng hơn.

## 4. Diffusion Policy (Chi et al. 2023)

**Denoising chuỗi action thay vì ảnh.** Training DDPM, inference DDIM, observation $`O_t`$ đưa vào bộ dự đoán noise:
```math
\mathcal L = \mathrm{MSE}\big(\epsilon^k,\ \epsilon_\theta(O_t, A_t^0 + \epsilon^k, k)\big)
```
- $`O_t`$ chỉ mã hóa **một lần** trước K bước denoising (hiệu quả).
- Bộ dự đoán noise: **1D temporal U-Net** với **FiLM** ($`a\cdot x + b`$) đưa observation vào, hoặc biến thể transformer dùng cross-attention.
- Dự đoán chunk action, thực thi một phần, dự đoán lại (receding horizon).

Xử lý multi-modal rất tốt, nhưng là **specialist** (tuyệt với một task, khó mở rộng đa task). Hướng mở rộng: **DiT-Block Policy** (Dasari, Mees et al. 2025) thay cross-attention bằng **AdaLN-zero**, ổn định, mở rộng được với dữ liệu và kích thước, làm được task hai tay dài 1500+ bước (cắt sushi); **Octo** (L09) dùng đầu diffusion.

## 5. Flow Matching

"Sao phải phá dữ liệu bằng noise schedule? Kẻ **đường thẳng** từ noise đến dữ liệu."

Học **velocity field** $`v_\theta(x_t, t)`$ đưa $`\epsilon\sim\mathcal N(0,I)`$ thành $`x_0\sim p(x_0)`$ (Lipman et al. 2023):
```math
x_t = (1-t)\,\epsilon + t\,x_0,\quad t\in[0,1]
```
```math
\text{Training: } \mathcal L = \mathbb E\big\Vert v_\theta(x_t,t) - (x_0 - \epsilon)\big\Vert ^2,\qquad\text{Inference (Euler): } x_{t+\Delta t} = x_t + v_\theta(x_t,t)\Delta t
```
Vận tốc đích $`x_0 - \epsilon`$ **không đổi theo t** (không cần lịch). Đường thẳng ⇒ ít bước tích phân ⇒ hiện là lựa chọn mặc định cho sinh ảnh và action robot.

**Rectified flow**: các cặp (noise, dữ liệu) ghép ngẫu nhiên cho đường thẳng **cắt nhau**, buộc trường học được phải cong. Sửa: train một lần, dùng chính flow đó sinh các cặp ghép đôi, train lại ⇒ trajectory "gỡ rối", thẳng hơn, ít bước hơn.

**π0** (Physical Intelligence 2024): VLA đầu tiên dùng flow matching (L09). Chi tiết: sampling thời gian flow từ **distribution Beta dịch chuyển** để tập trung vào các bước noise nhiều, khó hơn.

## 6. Bức tranh thống nhất

- **Latent variable**: AE (nén) → VAE (reparameterization) → VQ-VAE (codebook).
- **Diffusion**: DDPM (SDE ngẫu nhiên) → DDIM (deterministic, ít bước) → CFG (lái).
- **Flow**: flow matching (velocity field) → rectified flow (làm thẳng).
- **Thống nhất**: với lịch tuyến tính, DDPM ↔ DDIM ↔ flow matching là **cùng một ODE**; dự đoán noise và dự đoán vận tốc liên hệ bằng một phép đổi biến. Flow matching chỉ dùng bộ giải Euler đơn giản hơn.

| | Rời rạc + softmax | VAE | Diffusion | Flow matching |
|---|---|---|---|---|
| Multi-modal | ✓ | ✓ (qua z) | ✓ | ✓ |
| Chính xác liên tục | phụ thuộc số bin | trung bình | cao | cao |
| Tốc độ inference | 1 bước/token | 1 lần | 10–1000 bước | 5–10 bước |
| Ví dụ robot | RT-2, OpenVLA | ACT | Diffusion Policy, Octo | π0, π0.5 |

## 🧠 Tự kiểm tra
1. Vì sao AE thường không sinh được dữ liệu mới?
2. So sánh variance của score-function estimator và reparameterization. Vì sao?
3. Straight-through estimator làm gì?
4. Vì sao train diffusion chỉ cần MSE mà vẫn học được distribution multi-modal?
5. Trong flow matching, vận tốc đích là gì? Vì sao không đổi theo t?
6. Diffusion policy 100 bước × 5 ms mỗi bước. Chạy 20 Hz được không? Tăng tốc thế nào?

<details><summary>Gợi ý</summary>

1. Latent space không cấu trúc, z deterministic, lấy z ngẫu nhiên rơi vào vùng decoder chưa học.
2. Score-function chỉ có tín hiệu vô hướng f(z); reparameterization có gradient ∇f theo z.
3. Cho gradient đi thẳng qua argmin như thể nó là hàm đồng nhất.
4. MSE ở mỗi mức noise = score matching; sampling ngẫu nhiên exploration các mode khác nhau.
5. $`x_0 - \epsilon`$; đường thẳng có vận tốc không đổi.
6. 500 ms/lần, không (trừ khi chunk dài). DDIM ít bước, flow matching, chưng cất (consistency policy).
</details>

## Paper thảo luận tuần này (ETH)
- Janner, Du et al., *Planning with Diffusion for Flexible Behavior Synthesis* (Diffuser), ICML 2022.
- Florence et al., *Implicit Behavioral Cloning*, CoRL 2021.
- Wagenmaker et al., *Steering Your Diffusion Policy with Latent Space Reinforcement Learning* (DSRL), 2025.

## Đọc thêm
- **Bắt buộc:** Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*, RSS 2023.
- Kingma & Welling, *Auto-Encoding Variational Bayes*, 2014; van den Oord et al., *VQ-VAE*, 2017.
- Ho et al., *DDPM*, 2020; Song et al., *DDIM*, 2020; Ho & Salimans, *Classifier-Free Guidance*, 2022.
- Lipman et al., *Flow Matching for Generative Modeling*, 2023; Liu et al., *Rectified Flow*, 2023.
