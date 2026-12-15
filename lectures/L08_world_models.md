# L08. World Models (Mô hình thế giới)

> **Sau bài này bạn sẽ:** phân biệt policy và world model; nắm **năm họ world model** (pixel, latent, World Action Model, Video Action Model, JEPA); hiểu RSSM/Dreamer, vấn đề "trôi" khi tưởng tượng, token hóa video, và vì sao video backbone có thể là con đường đến robot tốt hơn.
>
> Video: [Lecture 8](https://www.youtube.com/playlist?list=PLPU18BnWYUZJx3_d901-GD6BGpeWwE2vx) · Bài tập: [ex08_world_model_mpc](../exercises/ex08_world_model_mpc/) · Khách mời: [Scott Reed](../guest_lectures/G07_scott_reed.md)

## 1. Trực giác và định nghĩa

**Bóng chày**: bóng nhanh đến chỗ người đánh trong ~400 ms; tín hiệu thị giác cần ~100 ms để lên não, còn ~300 ms, không đủ để "thấy rồi mới quyết". Người đánh dùng **mô hình thế giới bên trong** dự đoán bóng sẽ ở đâu và vung gậy trước.

| | Policy / VLA | World model |
|---|---|---|
| Câu hỏi | "Ở trạng thái $`s_t`$ với mục tiêu g, làm gì?" | "Ở $`s_t`$, làm $`a_t`$, điều gì xảy ra tiếp?" |
| Mô hình | $`\pi(a_t\mid s_t, g)`$ | $`p(s_{t+1}\mid s_t, a_t)`$ (có bộ nhớ: $`p(s_{t+1}\mid s_t,a_t,h_t)`$) |

Vì sao cần: chạy N rollout **trong tưởng tượng**, chấm điểm, chỉ thực thi kế hoạch tốt nhất, khám phá nhiều giả thuyết với chi phí một lần thử thật.

World model là **mô phỏng học được từ dữ liệu**: engine vật lý viết tay chỉ đúng với hiện tượng được mô hình hóa; world model học từ mọi dữ liệu (quỹ đạo robot, video người/internet), nhưng bị giới hạn bởi dữ liệu. **Phải có điều kiện theo hành động**: mô hình text→video $`p(\text{video}\mid\text{text})`$ **không** phải world model.

## 2. Họ 1: world model điều kiện hành động trong không gian pixel

**Finn, Goodfellow, Levine 2016**: thay vì sinh cả khung hình, dự đoán **trường dịch chuyển (flow)** có điều kiện hành động để biến dạng ảnh hiện tại thành ảnh tiếp theo (Conv-LSTM). Dự đoán *chuyển động* dễ và ít ảo giác hơn dự đoán *pixel*.

**Visual Foresight / Visual MPC**: lập kế hoạch hoàn toàn trong pixel bằng **CEM** (L04); người dùng chỉ định mục tiêu (bấm vào một pixel); chi phí = khoảng cách pixel đến ảnh mục tiêu; dữ liệu thu tự động.

Giới hạn: mất mát L2 ⇒ ảnh mờ (trung bình hóa bất định); lỗi tích lũy theo tầm xa; lập kế hoạch trong pixel đắt.

## 3. Họ 2: world model điều kiện hành động trong không gian ẩn

Nén quan sát thành biến ẩn, làm động lực học và lập kế hoạch ở đó, **huấn luyện policy hoàn toàn trong tưởng tượng**:
```math
z_t = \mathrm{enc}_\phi(o_t),\quad z_{t+1}\sim p(z_{t+1}\mid z_t,a_t,h_t),\quad a_t = \pi(z_t,h_t)
```

**World Models (Ha & Schmidhuber 2018)**: ba mô-đun
- **V** (VAE): nhận thức → z.
- **M** (MDN-RNN): $`p(z_{t+1}\mid a_t,z_t,h_t)`$ dạng **hỗn hợp Gauss** cho trạng thái tiếp theo đa mode.
- **C** (controller): một tầng tuyến tính, huấn luyện bằng **CMA-ES** (tiến hóa, không gradient).

Giải đua xe và VizDoom từ pixel, huấn luyện thuần trong tưởng tượng.

**Vấn đề trôi**: VAE huấn luyện tách khỏi RNN, và **không có prior** $`p(z_t\mid h_t)`$. Khi tưởng tượng không có quan sát thật, RNN nuôi lại bằng z "ảo giác" của chính nó ⇒ lỗi chồng lỗi ⇒ tưởng tượng trôi xa thực tế.

**RSSM (PlaNet, Hafner et al. 2019)**: tách trạng thái ẩn thành:
- **Đường tất định** $`h_t = f(h_{t-1}, z_{t-1}, a_{t-1})`$: mang bộ nhớ, **không bao giờ lấy mẫu** ⇒ không bị nhiễu làm hỏng.
- **Đường ngẫu nhiên** $`z_t`$: nắm bất định về trạng thái hiện tại.

Hai phân phối: **posterior** $`q(z_t\mid h_t, o_t)`$ (huấn luyện, dùng quan sát thật) và **prior** $`p(z_t\mid h_t)`$ (tưởng tượng, chỉ cần $`h_t`$). Mất mát **KL(q‖p)** buộc prior khớp posterior ⇒ z tưởng tượng ở trong vùng mô hình hiểu.

**Dreamer V1 (2020)**: PlaNet vẫn chạy CEM lại từ đầu mỗi bước (đắt). Dreamer **khấu hao việc lập kế hoạch vào một actor-critic**: tưởng tượng rollout, **lan truyền ngược qua động lực học RSSM khả vi** để huấn luyện actor $`\pi(h_t,z_t)`$ và critic $`v(h_t,z_t)`$. Khi triển khai chỉ chạy policy.

**DayDreamer**: cùng thuật toán trên robot thật: **1 giờ** tương tác thật → chó robot tự học đi từ đầu.

**Dòng Dreamer**: World Models 2018 → PlaNet 2019 (RSSM, hiệu quả mẫu gấp 200) → Dreamer V1 2020 → V2 (biến ẩn phân loại, khớp DQN trên Atari) → **V3** (lấy **kim cương trong Minecraft** từ pixel) → **V4** (offline: tiền huấn luyện động lực học trên **video không nhãn bằng flow matching**, rồi tinh chỉnh với hành động; thay RNN bằng **KV cache transformer**).

Giới hạn: biến ẩn **gắn với một miền** (một Minecraft, một robot). Muốn hiểu thế giới thị giác tổng quát ⇒ mở rộng lên video internet.

## 4. Xen giữa: token hóa video

Mỗi khung ViT ngây thơ làm ngữ cảnh bùng nổ: ảnh 256×256 → 256 token/khung × 200 khung (10 giây @ 20 FPS) = **51.200 token** cho một clip ngắn. Ba trục nén kết hợp được:
- **Không gian** (encoder kiểu VQ, stride lớn),
- **Thời gian** (gộp khung: tubelet không nhân quả, hoặc gộp nhân quả cho streaming/điều khiển),
- **Thích ứng** (khung phức tạp nhiều token hơn).

Cosmos: 8× không gian + 8× thời gian = 512× ⇒ 51.200 → ~100 token.

## 5. Họ 3 và 4: hành động nằm ở đâu?

Ở quy mô internet, nhãn hành động hiếm. Hai mô hình dựa trên video:

- **World Action Model (WAM)**: hành động là **đầu ra**. Một mô hình **đồng thời sinh video tương lai và dự đoán hành động** tạo ra nó, khởi tạo từ video backbone tiền huấn luyện. Ví dụ **DreamZero** (Ye et al. 2026, đồng tác giả Scott Reed): một causal DiT trên latent video + token hành động nhiễu + proprioception + ngôn ngữ, **khử nhiễu đồng thời video và hành động bằng flow matching**; sinh từng chunk tự hồi quy với KV cache; mẹo vòng kín: **thay khung sinh ra bằng quan sát thật trong KV cache** sau mỗi hành động ⇒ né lỗi tích lũy; chạy mô hình 14B thời gian thực.
- **Video Action Model (VAM)**: **đóng băng** video backbone tiền huấn luyện trên internet, rút đặc trưng, huấn luyện một **mô hình động lực học ngược (IDM)** nhẹ chỉ trên dữ liệu robot. Ví dụ **mimic-video** (2025).

**Vì sao video backbone?** VLM học trên cặp ảnh–chữ **tĩnh**: biết "cắt cà rốt" về nghĩa nhưng **không có động lực học thời gian/nhân quả vật lý** ⇒ biến VLM thành VLA cần nhiều dữ liệu teleop để học cả động lực học lẫn điều khiển. Video backbone đã có động lực học thị giác ⇒ tinh chỉnh chỉ cần học **điều khiển** ⇒ ít dữ liệu hơn. **Thí nghiệm oracle**: giải mã hành động từ latent tương lai *thật* cho thành công gần tuyệt đối ⇒ nút thắt là **chất lượng dự đoán video**, không phải giải mã hành động ⇒ "con đường đến robot tốt hơn là video model tốt hơn".

| | WM điều kiện hành động (họ 1–2) | WAM / VAM (họ 3–4) |
|---|---|---|
| Thắng ở | dữ liệu (mọi dữ liệu robot: play, thất bại, rollout); RL trong tưởng tượng, lập kế hoạch bằng gradient | **đa thân thể** (backbone không phụ thuộc robot); giữ năng lực tiền huấn luyện |
| Thua ở | đa thân thể còn mở; điều kiện hành động có thể làm hỏng năng lực tiền huấn luyện | cần nhãn lệnh; (hiện) chỉ imitation / best-of-N trên prompt |

## 6. Họ 5: JEPA

"Có thật cần dự đoán pixel?" **Joint-Embedding Predictive Architecture** dự đoán **embedding** của khung tiếp theo, không có decoder:
```math
z_t = \mathrm{enc}(o_t),\quad\hat z_{t+1} = \mathrm{pred}(z_t,a_t),\quad\mathcal L = \Vert \hat z_{t+1} - \mathrm{enc}(o_{t+1})\Vert ^2
```
Rẻ, không phí năng lực cho pixel. **Bẫy: sụp biểu diễn** (encoder ánh xạ mọi khung về cùng một vector ⇒ mất mát = 0). Ba cách chống:
- **Encoder target EMA** (bản sao chậm, V-JEPA 2);
- **Encoder tiền huấn luyện đóng băng** (DINO-WM);
- **Điều chuẩn Gauss** buộc phân phối biến ẩn trải rộng.

## 7. Bảng tổng kết năm họ

| Họ | Biểu diễn trạng thái | Hành động | Lập kế hoạch | Dữ liệu | Ví dụ |
|---|---|---|---|---|---|
| Pixel AC-WM | pixel | đầu vào | visual MPC (CEM) | robot + nhãn hành động | Finn 2016, Visual Foresight |
| Latent AC-WM | latent gọn | đầu vào | RL trong tưởng tượng | robot + nhãn hành động | Dreamer V1–V4, DayDreamer |
| WAM | token video | đầu ra (sinh cùng) | sinh video + rút hành động | video internet + tinh chỉnh robot | DreamZero |
| VAM | token video (backbone đóng băng) | đầu ra (IDM đọc video) | sinh latent video + IDM | video internet + robot (IDM) | mimic-video |
| JEPA | latent (không decoder) | đầu vào | MPC trong latent | robot + nhãn hành động | V-JEPA 2, DINO-WM |

**Câu hỏi mở**: một mô hình điều kiện linh hoạt (chữ *hoặc* hành động)? Pixel hay latent? JEPA có mở rộng được không?

## 8. Công cụ thực hành: MPC với mô hình học được

Dù dùng họ nào, vòng lặp cơ bản (bài tập ex08):
```
D ← dữ liệu ngẫu nhiên
lặp:
  học f_ψ(s, a) → Δs trên D        (dự đoán độ lệch, chuẩn hóa)
  mỗi bước: CEM tìm chuỗi a_{t:t+H} tối đa tổng thưởng theo f_ψ
            thực thi a_t, quan sát s_{t+1} thật, lập kế hoạch lại
  thêm dữ liệu mới vào D
```
**Model bias**: planner khai thác lỗi mô hình; giảm bằng horizon ngắn, lập kế hoạch lại liên tục, ensemble (PETS).

## 🧠 Tự kiểm tra
1. Vì sao mô hình text→video không phải world model?
2. Vì sao tưởng tượng của Ha & Schmidhuber trôi? RSSM sửa thế nào?
3. Dreamer khác PlaNet ở đâu?
4. Tính số token cho 5 giây video 20 FPS, 256 token/khung; sau khi nén 512×?
5. WAM và VAM khác nhau thế nào về vai trò của backbone video?
6. Sụp biểu diễn trong JEPA là gì? Nêu một cách chống.

<details><summary>Gợi ý</summary>

1. Không có điều kiện theo hành động, không trả lời "nếu tôi làm a thì sao".
2. Không có prior, RNN ăn latent tự sinh; RSSM có đường tất định h + prior p(z|h) học bằng KL.
3. Dreamer học actor-critic bằng gradient qua mô hình thay vì CEM mỗi bước.
4. 100 khung × 256 = 25.600; /512 ≈ 50.
5. WAM sinh đồng thời video + hành động (huấn luyện cả backbone); VAM đóng băng backbone, chỉ học IDM.
6. Encoder xuất hằng số; EMA target, encoder đóng băng, điều chuẩn Gauss.
</details>

## Paper thảo luận tuần này (ETH)
- Du et al., *Learning Universal Policies via Text-Guided Video Generation* (UniPi), 2023.
- Hafner et al., *Training Agents Inside of Scalable World Models* (Dreamer 4), 2025.
- Ye et al., *World Action Models are Zero-shot Policies* (DreamZero), 2026.

## Đọc thêm
- Ha & Schmidhuber, *World Models*, 2018.
- Hafner et al., *PlaNet* 2019; *Dreamer* 2020; *DreamerV3* 2023.
- Wu et al., *DayDreamer*, CoRL 2022.
- Assran et al., *V-JEPA 2*, 2025; Zhou et al., *DINO-WM*, 2024.
- Chua et al., *PETS*, 2018 (MPC với ensemble).
- NVIDIA, *Cosmos World Foundation Model Platform*, 2025.
