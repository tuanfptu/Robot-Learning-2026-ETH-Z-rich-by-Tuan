# L03. Imitation Learning (Học bắt chước)

> **Sau bài này bạn sẽ:** huấn luyện policy bằng Behavior Cloning (BC); giải thích **ba lý do BC thất bại** (dịch chuyển phân phối, hành vi không Markov, hành vi đa mode) và cách sửa từng cái; hiểu goal-conditioning và học từ dữ liệu "play".
>
> Video: Lecture 3 (playlist) · Bài tập: [ex03_imitation_learning](../exercises/ex03_imitation_learning/) · Khách mời: [Danfei Xu](../guest_lectures/G02_danfei_xu.md)

## 1. Behavior Cloning

Có bộ demo $`\mathcal D = \{(o_i, a_i)\}`$ từ chuyên gia $`\pi^*`$ (thường là người điều khiển từ xa). Coi như học có giám sát:
```math
\theta^* = \arg\max_\theta \sum_{(o,a)\in\mathcal D}\log \pi_\theta(a\mid o)
```
- Hành động liên tục + Gaussian phương sai cố định ⇒ **MSE**.
- Hành động rời rạc ⇒ **cross-entropy**.

BC đầu tiên: **ALVINN** (Pomerleau, 1989), mạng nơ-ron nhỏ lái xe từ ảnh camera.

Nguồn demo trong thực tế: bàn phím/joystick (homework 3 ETH), tay leader–follower (ALOHA, SO-101 leader), VR, thiết bị cầm tay (UMI), găng tay, video người.

## 2. Lý do thất bại #1: dịch chuyển phân phối (compounding error)

Huấn luyện trên phân phối trạng thái của **chuyên gia** $`p_{\pi^*}(o)`$, nhưng khi chạy, policy gặp phân phối của **chính nó** $`p_{\pi_\theta}(o)`$. Lệch nhỏ → trạng thái lạ → sai hơn → lạ hơn… **Ví dụ người đi dây**: rơi khỏi dây thì không demo nào chỉ cách quay lại.

```
chuyên gia:  ────────────────────────────► đích
BC:          ──────╲
                    ╲___ (trạng thái lạ) ___╲____ ✗
```

### Nhưng BC vẫn có thể chạy được, nhờ một mẹo dữ liệu

**Xe tự lái end-to-end của NVIDIA** (Bojarski et al. 2016): mạng sâu ánh xạ ảnh camera trước → góc lái. Mẹo: gắn **3 camera** (giữa, trái, phải) và tạo nhãn "sửa lỗi" ảo:
```math
\mathcal D_{\text{aug}} = \{(o_{\text{giữa}}, a),\ (o_{\text{trái}}, a+\delta),\ (o_{\text{phải}}, a-\delta)\}
```
Ảnh từ camera trái trông như xe đang lệch trái ⇒ gán nhãn "lái sang phải". Robot học cách **phục hồi** mà không người nào phải lái hỏng. Cùng mẹo cho drone bay theo đường mòn trong rừng Thụy Sĩ: người đi bộ đội 3 GoPro, nhãn "bay trái / thẳng / phải".

### BC tệ đến mức nào? Cận bậc hai

Tầm T, ε = xác suất policy sai ở mỗi bước (trên trạng thái huấn luyện), chi phí 0 nếu đúng hành động chuyên gia, 1 nếu sai:
```math
\mathbb E\Big[\sum_t c(s_t,a_t)\Big] \le \epsilon T + (1-\epsilon)\big(\epsilon(T-1) + \dots\big) = O(\epsilon T^2)
```
Học có giám sát i.i.d. chỉ là $`O(\epsilon T)`$. Với BC, **một lỗi sớm có thể khiến mọi bước sau đều sai** (Ross & Bagnell; Ross et al. 2011).

### Sửa #1: làm cho hai phân phối khớp nhau: DAgger

Ý tưởng: thay vì làm policy hoàn hảo, **thu dữ liệu trên phân phối của chính policy** và nhờ chuyên gia gán nhãn.

```
D ← demo chuyên gia
for i = 1..N:
    π_i ← huấn luyện BC trên D
    chạy π_i, ghi lại các quan sát o gặp phải
    chuyên gia gán nhãn: a* = π*(o)
    D ← D ∪ {(o, a*)}
```
DAgger đưa sai số về tuyến tính $`O(\epsilon T)`$. Nhược: **chuyên gia phải gán nhãn được trạng thái tùy ý**, rất mệt và không tự nhiên với người (hãy thử bảo người lái xe "chỉ cần nói góc lái đúng" khi xe đang lao xuống mương). Biến thể thực tế: **HG-DAgger** (người chỉ can thiệp khi robot sắp sai).

## 3. Lý do thất bại #2: hành vi không Markov

Bài trước giả định policy chỉ cần quan sát hiện tại. Nhưng người hành động dựa trên **lịch sử, ý định, thông tin đặc quyền**: tài xế theo dõi người đạp xe 5 giây trước; người điều khiển từ xa thấy nhiều hơn camera robot (vật bị che). Cùng một quan sát có thể ứng với hai hành động khác nhau.

**Sửa:** thêm lịch sử: $`\pi_\theta(a_t\mid o_1,\dots,o_t)`$, mã hóa bằng RNN/LSTM/transformer.

**Nhưng thêm lịch sử không phải lúc nào cũng tốt: nhầm lẫn nhân quả (causal confusion)** (de Haan et al. 2019). Mô hình lớn nhìn toàn bộ lịch sử có thể học **tương quan giả**. Ví dụ: mọi demo mở ngăn kéo đều có xung lực kẹp 10 N ngay trước khi kéo ⇒ mô hình học "thấy 10 N thì kéo", bỏ qua hình ảnh. Lúc chạy kẹp trượt, chỉ đo 2 N ⇒ không bao giờ kéo. Cần điều chuẩn mạnh để mô hình chú ý đúng nguyên nhân.

## 4. Lý do thất bại #3: hành vi đa mode (quan trọng nhất)

Ngay cả với dữ liệu hoàn hảo, có **vô số cách đúng** làm một việc: đóng ngăn kéo bằng cách kẹp bên, ấn từ trên, đẩy bằng khuỷu tay… Chuyên gia lại không nhất quán giữa các lần. **Policy MSE tất định lấy trung bình các mode.**

**Ví dụ trượt tuyết**: demo đôi khi vòng trái cái cây, đôi khi vòng phải ⇒ trung bình MSE đâm thẳng vào cây.

```
          ↗ trái (50%)
  robot ──┼──► trung bình MSE: đâm cây ✗
          ↘ phải (50%)
```

Bốn công cụ biểu diễn phân phối đa mode:

**(a) Mixture of Gaussians:** $`\pi(a\mid o) = \sum_i w_i\,\mathcal N(\mu_i, \Sigma_i)`$. Phải định trước số mode: được với 10 mode, khổ với humanoid cần hàng nghìn.

**(b) Rời rạc hóa + tự hồi quy:** chia không gian hành động thành bin rồi phân loại. Rời rạc hóa đồng thời mọi chiều thì số bin tăng **mũ** theo số chiều. Sửa: rời rạc **từng chiều** và dự đoán tuần tự bằng mô hình chuỗi (quy tắc chuỗi):
```math
p(a_t\mid s_t) = p(a_{t,0}\mid s_t)\,p(a_{t,1}\mid s_t, a_{t,0})\,p(a_{t,2}\mid s_t, a_{t,0}, a_{t,1})
```
Tuyến tính theo số chiều. **Đây là cách các VLA đầu tiên hoạt động** (L07, L09).

**(c) Diffusion:** mô hình phân phối phức tạp trên biến liên tục, thay ảnh bằng **hành động**. Thuận: thêm nhiễu dần; ngược: học khử nhiễu (thực tế: dự đoán nhiễu). Chi tiết ở L06.

**(d) Mô hình biến ẩn:** đầu ra vẫn Gaussian nhưng nhận thêm biến ẩn $`z\sim\mathcal N(0,I)`$ như "hạt giống" chọn mode: $`\pi(a\mid o,z) = f_\theta(o,z)`$. Phổ biến nhất: **conditional VAE**. Phải *huấn luyện* để z tương ứng với một mode. Phân biệt: **điều kiện tác vụ** cho biết *làm gì* (mục tiêu), **z** cho biết *phong cách/cách làm* trong mục tiêu đó.

## 5. Mở rộng cho mọi tác vụ: goal-conditioning

```math
\underbrace{\pi_\theta(a_t\mid s_t)}_{\text{1 tác vụ}}\ \to\ \underbrace{\pi_\theta(a_t\mid s_t, \text{task id})}_{\text{điều kiện tác vụ}}\ \to\ \underbrace{\pi_\theta(a_t\mid s_t, s_g)}_{\text{điều kiện mục tiêu}}
```

Lý do: "thành công" khó định nghĩa (cửa trượt mở 50% thì có tính không?); tác vụ là liên tục, gồm nhiều tác vụ con. Nên hướng tới **đạt bất kỳ trạng thái mục tiêu $`s_g`$ nào từ bất kỳ trạng thái đầu nào**.

## 6. Nghiên cứu tình huống: Learning from Play

**Dữ liệu play**: người điều khiển robot tự do, không có tác vụ định trước, như trẻ con chơi. Ưu điểm: dễ mở rộng, **không cần reset**, rất đa dạng.

Phương pháp (Lynch et al. 2019; các công trình tiếp theo của giảng viên):
1. Lấy ngẫu nhiên một cửa sổ dữ liệu play; **khung cuối làm mục tiêu** (goal relabeling: mọi đoạn đều là một demo "đạt mục tiêu").
2. **Seq2seq conditional VAE** ba phần:
   - **Posterior / nhận diện kế hoạch** $`q_\phi(z\mid\tau)`$: thấy cả cửa sổ, nhận diện hành vi đã thực hiện.
   - **Prior / đề xuất kế hoạch** $`p_\theta(z\mid c)`$: chỉ thấy trạng thái đầu + mục tiêu.
   - **Bộ giải mã hành động** $`p_\theta(\tau\mid z, c)`$.
3. Tối thiểu KL giữa posterior và prior. Lúc chạy bỏ posterior, lấy mẫu kế hoạch từ prior.

ELBO có điều kiện ($`c = (s_c, s_g)`$):
```math
\log p_\theta(\tau\mid c) \ge -\mathrm{KL}\big(q_\phi(z\mid\tau,c)\,\Vert \,p_\theta(z\mid c)\big) + \mathbb E_{q_\phi}\big[\log p_\theta(\tau\mid z,c)\big]
```

Biến ẩn "kế hoạch" giải phóng bộ giải mã: với z cho trước, hành vi còn lại gần như đơn mode. Mục tiêu bằng ngôn ngữ thay được mục tiêu bằng ảnh qua embedding ⇒ chỉ cần gán nhãn ngôn ngữ cho một phần nhỏ dữ liệu.

## 7. Bảng tóm tắt: thất bại → cách sửa

| Thất bại | Cách sửa |
|---|---|
| Dịch chuyển phân phối | Mẹo dữ liệu (camera phụ, nhiễu), DAgger/HG-DAgger, action chunking |
| Không Markov | Thêm lịch sử (cẩn thận causal confusion) |
| Đa mode | GMM, rời rạc hóa tự hồi quy, diffusion/flow, VAE |
| Một tác vụ | Điều kiện tác vụ/mục tiêu/ngôn ngữ, dữ liệu play |

## 8. Mẹo thực tế
1. **Chuẩn hóa** đầu vào/đầu ra (mean/std hoặc quantile).
2. **Action chunking** (ACT, L07): dự đoán H bước liền, giảm số lần quyết định.
3. Augmentation ảnh (random crop).
4. **Demo nhất quán > demo nhiều nhưng lộn xộn.**
5. Đánh giá bằng **tỉ lệ thành công trên robot/mô phỏng**, không phải loss validation.

## Liên hệ homework 3 gốc (ETH)
Điều khiển SO-101 trong MuJoCo bằng bàn phím, lưu demo dạng zarr, huấn luyện policy (MLP với action chunking), thêm vật cản, policy đa tác vụ, thử DAgger. Bài tập ex03 trong repo này rút gọn thành môi trường 2D để bạn **thấy tận mắt** sai số tích lũy, hiệu quả của DAgger, và thất bại của MSE với dữ liệu đa mode.

## 🧠 Tự kiểm tra
1. Vì sao lỗi của BC tăng như $`T^2`$?
2. Mẹo 3 camera của NVIDIA giải quyết thất bại nào và bằng cách nào?
3. DAgger giả định gì về chuyên gia? Thực tế không?
4. Cho một ví dụ causal confusion của riêng bạn.
5. Vì sao rời rạc hóa từng chiều + tự hồi quy tốt hơn rời rạc hóa đồng thời?
6. Trong Learning from Play, prior và posterior khác nhau ở đầu vào nào? Lúc chạy dùng cái nào?

<details><summary>Gợi ý</summary>

1. Một lỗi ở bước t có thể làm T−t bước sau đều ngoài phân phối.
2. Dịch chuyển phân phối: tạo dữ liệu "phục hồi" mà không cần lái hỏng.
3. Gán nhãn được mọi trạng thái, trực tuyến; với người thì mệt, không tự nhiên.
4. Ví dụ: robot lau bàn học "nghe tiếng nước chảy thì lau" vì mọi demo đều có vòi nước mở.
5. $`K^d`$ bin so với $`d\cdot K`$ đầu ra.
6. Posterior thấy cả cửa sổ quỹ đạo; prior chỉ thấy đầu + mục tiêu. Lúc chạy dùng prior.
</details>

## Paper thảo luận tuần này (ETH)
- de Haan et al., *Causal Confusion in Imitation Learning*, NeurIPS 2019.
- Pari et al., *The Surprising Effectiveness of Representation Learning for Visual Imitation*, 2021.
- Zeng et al., *Transporter Networks: Rearranging the Visual World for Robotic Manipulation*, CoRL 2020.

## Đọc thêm
- **Bắt buộc:** Ross, Gordon, Bagnell, *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning* (DAgger), AISTATS 2011.
- Bojarski et al., *End to End Learning for Self-Driving Cars*, 2016.
- Lynch et al., *Learning Latent Plans from Play*, CoRL 2019.
- Mandlekar et al., *What Matters in Learning from Offline Human Demonstrations* (robomimic), CoRL 2021.
