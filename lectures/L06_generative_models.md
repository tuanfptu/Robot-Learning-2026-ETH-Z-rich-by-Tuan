# L06. Mô hình sinh: AE, VAE, VQ-VAE, Diffusion, Flow Matching

> **Sau bài này bạn sẽ:** hiểu vì sao hành vi robot cần mô hình sinh; nắm autoencoder → VAE (reparameterization) → VQ-VAE (codebook); diffusion (DDPM, DDIM, classifier-free guidance); Diffusion Policy; flow matching và rectified flow; thấy mối liên hệ thống nhất giữa chúng.
>
> Video: Lecture 6 (playlist) · Bài tập: [ex06_generative_policy](../exercises/ex06_generative_policy/) · Khách mời: [Cheng Chi](../guest_lectures/G05_cheng_chi.md) (tác giả Diffusion Policy)

**Động lực** (từ L03): hành vi người **đa mode**; policy MSE tất định lấy trung bình các mode và thất bại. Ta cần học **cả phân phối** $`p(a\mid o)`$ và **lấy mẫu** từ nó.

## 1. Autoencoder → VAE

**Autoencoder**: encoder nén $`z = f_\phi(x)`$, decoder tái tạo $`x' = g_\theta(z)`$, mất mát $`\Vert x - g_\theta(f_\phi(x))\Vert ^2`$. Tự giám sát; nút cổ chai buộc học đặc trưng hữu ích. Giới hạn: không gian ẩn không có cấu trúc; z tất định ⇒ **không sinh được dữ liệu mới**.

**VAE**: encoder xuất **phân phối** $`q_\phi(z\mid x) = \mathcal N(\mu,\sigma^2)`$, điều chuẩn về prior $`p(z) = \mathcal N(0,I)`$. Tối đa **ELBO**:
```math
\log p_\theta(x) \ge \underbrace{-\mathrm{KL}\big(q_\phi(z\mid x)\,\Vert \,p(z)\big)}_{\text{điều chuẩn}} + \underbrace{\mathbb E_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]}_{\text{tái tạo}}
```
Lúc sinh: lấy $`z\sim p(z)`$, giải mã (không cần encoder).

### Mẹo reparameterization
Lấy mẫu không khả vi. Viết lại $`z = \mu_\phi(x) + \sigma_\phi(x)\odot\epsilon`$, $`\epsilon\sim\mathcal N(0,I)`$: tính ngẫu nhiên nằm ngoài, gradient chảy vào μ, σ.
- **Ước lượng score-function (= REINFORCE ở L05)**: $`\nabla_\phi\mathbb E_{q_\phi}[f(z)] = \mathbb E[f(z)\nabla_\phi\log q_\phi(z\mid x)]`$: chỉ biết mẫu tốt hay xấu, không biết dịch μ, σ hướng nào ⇒ **phương sai cao**.
- **Reparameterization**: $`\mathbb E_\epsilon[\nabla_\phi f(\mu_\phi + \sigma_\phi\epsilon)]`$: gradient của decoder chỉ hướng cho encoder ⇒ **phương sai thấp**. (SAC dùng đúng mẹo này.)

### Các kiểu thất bại của VAE
- **Posterior collapse**: decoder quá mạnh mô hình hóa thẳng p(x), phớt lờ z.
- **Prior mismatch**: z lấy mẫu rơi vào giữa hai mode đã học ⇒ decoder "ảo giác". Với robot, đó có thể là **hành động không an toàn**.

**Ứng dụng robot:** ACT (Zhao et al. 2023) là CVAE: encoder đọc chuỗi hành động demo → z ("phong cách"); decoder transformer đọc ảnh + z → chunk hành động; lúc chạy z = 0.

## 2. VQ-VAE: không gian ẩn rời rạc

Thay z liên tục bằng **codebook** $`C = \{e_1,\dots,e_K\}`$, encoder "cam kết" với mã gần nhất:
```math
z_q(x) = e_k,\quad k = \arg\min_j\Vert z_e(x) - e_j\Vert 
```
argmin không khả vi ⇒ **straight-through estimator**: $`z_q = z_e + \mathrm{sg}[z_q - z_e]`$ (sg = stop-gradient: đồng nhất khi chạy xuôi, gradient 0 khi chạy ngược). Mất mát:
```math
\mathcal L = \underbrace{\Vert x - D(z_q)\Vert ^2}_{\text{tái tạo}} + \underbrace{\Vert \mathrm{sg}(z_e) - e_k\Vert ^2}_{\text{codebook}} + \beta\underbrace{\Vert z_e - \mathrm{sg}(e_k)\Vert ^2}_{\text{cam kết}}
```
Sinh **hai giai đoạn**: mã hóa dữ liệu thành chuỗi chỉ số, học prior tự hồi quy (transformer) trên chỉ số, rồi lấy mẫu và giải mã.

Giới hạn: **codebook collapse** (chỉ vài mã được dùng; FSQ là một cách sửa); phải chọn K trước. Ứng dụng: token hóa ảnh/video (Cosmos, GAIA), **latent action** (LAPA, Genie), rời rạc hóa hành động cho VLA.

## 3. Diffusion

"Mô hình hóa đầy đủ phân phối liên tục, không có nút cổ chai."

**Thuận (thêm nhiễu)**, với lịch nhiễu $`\beta_i`$:
```math
x_{i+1} = \sqrt{1-\beta_{i+1}}\,x_i + \sqrt{\beta_{i+1}}\,\epsilon_i
```
Đặt $`\alpha_i = 1-\beta_i`$, $`\bar\alpha_i = \prod_{j\le i}\alpha_j`$ ⇒ "dịch chuyển tức thời" từ $`x_0`$ đến mức nhiễu bất kỳ:
```math
x_i = \sqrt{\bar\alpha_i}\,x_0 + \sqrt{1-\bar\alpha_i}\,\epsilon
```

**Ngược**: $`p(x_{i-1}\mid x_i)`$ không tính được ⇒ **dự đoán nhiễu đã thêm**, một mục tiêu hồi quy Gauss dễ.

**Mục tiêu**: ELBO của VAE kéo dài T bước; vì các phân phối đều Gauss cùng phương sai, mỗi KL rút gọn thành L2 giữa các mean ⇒ **mất mát đơn giản** (DDPM, Ho et al. 2020):
```math
\mathcal L_{\text{simple}} = \mathbb E_{i,\epsilon}\big\Vert \epsilon - \epsilon_\theta(x_i, i)\big\Vert ^2
```

**Lấy mẫu DDPM**: từ $`x_T\sim\mathcal N(0,I)`$, với i = T…1:
```math
x_{i-1} = \frac{1}{\sqrt{\alpha_i}}\Big(x_i - \frac{1-\alpha_i}{\sqrt{1-\bar\alpha_i}}\epsilon_\theta(x_i,i)\Big) + \sigma_i z
```
Nhiễu tiêm lại giữ đa dạng (nếu tất định hoàn toàn, mẫu sụp về trung bình). Mỗi bước = một bước theo **score** $`\nabla\log p`$ + nhiễu Langevin. **Chậm** (~1000 bước), tệ cho điều khiển thời gian thực.

**DDIM**: tất định, ít bước (~20). Ước lượng ảnh sạch rồi tái nhiễu tất định:
```math
\hat x_0 = \frac{x_i - \sqrt{1-\bar\alpha_i}\,\epsilon_\theta}{\sqrt{\bar\alpha_i}},\qquad x_{i-1} = \sqrt{\bar\alpha_{i-1}}\,\hat x_0 + \sqrt{1-\bar\alpha_{i-1}}\,\epsilon_\theta
```
Tách số bước huấn luyện khỏi số bước suy luận.

**Điều kiện hóa: classifier-free guidance (CFG)**: ngẫu nhiên bỏ điều kiện c khi huấn luyện (một mạng học cả có/không điều kiện), khi suy luận trộn:
```math
\hat\epsilon = \epsilon_\theta(x,t,\varnothing) + w\big(\epsilon_\theta(x,t,c) - \epsilon_\theta(x,t,\varnothing)\big)
```
w lớn → bám điều kiện chặt hơn, ít đa dạng hơn.

## 4. Diffusion Policy (Chi et al. 2023)

**Khử nhiễu chuỗi hành động thay vì ảnh.** Huấn luyện DDPM, suy luận DDIM, quan sát $`O_t`$ đưa vào bộ dự đoán nhiễu:
```math
\mathcal L = \mathrm{MSE}\big(\epsilon^k,\ \epsilon_\theta(O_t, A_t^0 + \epsilon^k, k)\big)
```
- $`O_t`$ chỉ mã hóa **một lần** trước K bước khử nhiễu (hiệu quả).
- Bộ dự đoán nhiễu: **1D temporal U-Net** với **FiLM** ($`a\cdot x + b`$) đưa quan sát vào, hoặc biến thể transformer dùng cross-attention.
- Dự đoán chunk hành động, thực thi một phần, dự đoán lại (receding horizon).

Xử lý đa mode rất tốt, nhưng là **specialist** (tuyệt với một tác vụ, khó mở rộng đa tác vụ). Hướng mở rộng: **DiT-Block Policy** (Dasari, Mees et al. 2025) thay cross-attention bằng **AdaLN-zero**, ổn định, mở rộng được với dữ liệu và kích thước, làm được tác vụ hai tay dài 1500+ bước (cắt sushi); **Octo** (L09) dùng đầu diffusion.

## 5. Flow Matching

"Sao phải phá dữ liệu bằng lịch nhiễu? Kẻ **đường thẳng** từ nhiễu đến dữ liệu."

Học **trường vận tốc** $`v_\theta(x_t, t)`$ đưa $`\epsilon\sim\mathcal N(0,I)`$ thành $`x_0\sim p(x_0)`$ (Lipman et al. 2023):
```math
x_t = (1-t)\,\epsilon + t\,x_0,\quad t\in[0,1]
```
```math
\text{Huấn luyện: } \mathcal L = \mathbb E\big\Vert v_\theta(x_t,t) - (x_0 - \epsilon)\big\Vert ^2,\qquad\text{Suy luận (Euler): } x_{t+\Delta t} = x_t + v_\theta(x_t,t)\Delta t
```
Vận tốc đích $`x_0 - \epsilon`$ **không đổi theo t** (không cần lịch). Đường thẳng ⇒ ít bước tích phân ⇒ hiện là lựa chọn mặc định cho sinh ảnh và hành động robot.

**Rectified flow**: các cặp (nhiễu, dữ liệu) ghép ngẫu nhiên cho đường thẳng **cắt nhau**, buộc trường học được phải cong. Sửa: huấn luyện một lần, dùng chính flow đó sinh các cặp ghép đôi, huấn luyện lại ⇒ quỹ đạo "gỡ rối", thẳng hơn, ít bước hơn.

**π0** (Physical Intelligence 2024): VLA đầu tiên dùng flow matching (L09). Chi tiết: lấy mẫu thời gian flow từ **phân phối Beta dịch chuyển** để tập trung vào các bước nhiễu nhiều, khó hơn.

## 6. Bức tranh thống nhất

- **Biến ẩn**: AE (nén) → VAE (reparameterization) → VQ-VAE (codebook).
- **Diffusion**: DDPM (SDE ngẫu nhiên) → DDIM (tất định, ít bước) → CFG (lái).
- **Flow**: flow matching (trường vận tốc) → rectified flow (làm thẳng).
- **Thống nhất**: với lịch tuyến tính, DDPM ↔ DDIM ↔ flow matching là **cùng một ODE**; dự đoán nhiễu và dự đoán vận tốc liên hệ bằng một phép đổi biến. Flow matching chỉ dùng bộ giải Euler đơn giản hơn.

| | Rời rạc + softmax | VAE | Diffusion | Flow matching |
|---|---|---|---|---|
| Đa mode | ✓ | ✓ (qua z) | ✓ | ✓ |
| Chính xác liên tục | phụ thuộc số bin | trung bình | cao | cao |
| Tốc độ suy luận | 1 bước/token | 1 lần | 10–1000 bước | 5–10 bước |
| Ví dụ robot | RT-2, OpenVLA | ACT | Diffusion Policy, Octo | π0, π0.5 |

## 🧠 Tự kiểm tra
1. Vì sao AE thường không sinh được dữ liệu mới?
2. So sánh phương sai của score-function estimator và reparameterization. Vì sao?
3. Straight-through estimator làm gì?
4. Vì sao huấn luyện diffusion chỉ cần MSE mà vẫn học được phân phối đa mode?
5. Trong flow matching, vận tốc đích là gì? Vì sao không đổi theo t?
6. Diffusion policy 100 bước × 5 ms mỗi bước. Chạy 20 Hz được không? Tăng tốc thế nào?

<details><summary>Gợi ý</summary>

1. Không gian ẩn không cấu trúc, z tất định, lấy z ngẫu nhiên rơi vào vùng decoder chưa học.
2. Score-function chỉ có tín hiệu vô hướng f(z); reparameterization có gradient ∇f theo z.
3. Cho gradient đi thẳng qua argmin như thể nó là hàm đồng nhất.
4. MSE ở mỗi mức nhiễu = score matching; lấy mẫu ngẫu nhiên khám phá các mode khác nhau.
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
