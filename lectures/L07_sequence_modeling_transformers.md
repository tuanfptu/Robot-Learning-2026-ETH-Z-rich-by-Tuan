# L07. Sequence Modeling và Transformer

> **Sau bài này bạn sẽ:** hiểu model autoregressive, giới hạn của RNN; cài attention từ đầu; hiểu positional encoding, encoder–decoder, teacher forcing, BPE; scaling law (Chinchilla); cách mở rộng sang ảnh (ViT, CLIP, LLaVA, Flamingo); và cách biến điều khiển robot thành bài toán chuỗi: tokenization action, action chunking, temporal ensembling, FAST.
>
> Video: Lecture 7 (playlist) · Bài tập: [ex07_transformer_policy](../exercises/ex07_transformer_policy/) · Khách mời: [Ted Xiao](../guest_lectures/G06_ted_xiao.md)

## 1. Model autoregressive và RNN

Quy tắc chuỗi: mọi distribution đồng thời phân tích thành tích các điều kiện:
```math
p_\theta(x) = \prod_{t=1}^T p_\theta(x_t\mid x_{1:t-1})
```

**RNN** (state-of-the-art đến ~2016): hidden state $`h_t = f(h_{t-1}, x_t)`$ tóm tắt lịch sử. Ba điểm yếu:
1. **Phụ thuộc xa**: gradient phải đi qua mọi bước, bùng nổ/triệt tiêu (LSTM đỡ nhưng không giải quyết).
2. **Khó song song** (đệ quy).
3. **Bottleneck kích thước cố định**: toàn bộ lịch sử ép vào h. Đường đi đến token đầu tiên dài $`O(n)`$.

## 2. Attention

Thay đệ quy bằng attention ⇒ **đường đi O(1)** giữa hai vị trí bất kỳ (Vaswani et al. 2017).
```math
\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\Big(\frac{QK^\top}{\sqrt d}\Big)V,\qquad \text{output}_i = \sum_j a_{ij}v_j
```
Trực giác: **tra từ điển mềm, khả vi**: lấy mọi value, trộn theo mức khớp giữa key và query. Model học cả biểu diễn lẫn chiến lược tìm kiếm. Chia $`\sqrt d`$ để tích vô hướng không quá lớn làm softmax bão hòa. **Multi-head**: nhiều đầu song song, mỗi đầu học một kiểu quan hệ.

**Positional encoding**: attention là phép toán trên tập hợp ("robot nhặt thìa" = "thìa nhặt robot" nếu không có thứ tự).
- **Tuyệt đối** (Vaswani): cộng vector cố định PE(i). Kém khi chuỗi dài hơn lúc training.
- **Tương đối**: cộng bias b(i−j) vào điểm attention. Generalization cho độ dài mới.
- **RoPE**: quay Q, K một góc tỉ lệ vị trí ⇒ Q·K chỉ phụ thuộc khoảng cách tương đối.

## 3. Transformer gốc

Thiết kế cho dịch máy ⇒ **encoder–decoder**:
- **Encoder**: self-attention hai chiều (mỗi token thấy mọi token).
- **Decoder**: **causal self-attention**: mask tam giác đặt điểm của token tương lai bằng −∞ trước softmax ⇒ sinh autoregressive được.
- **Cross-attention**: query từ decoder, key/value từ encoder.

**Training = teacher forcing**: đưa token đúng trước đó vào, tối đa likelihood token tiếp theo; một lượt chạy tính cả T loss (RNN cần T lượt):
```math
\mathcal L = -\frac1T\sum_t\log p_\theta(x_t\mid x_{1:t-1})
```

Khối transformer (pre-norm): `x = x + MHA(LN(x)); x = x + MLP(LN(x))`.

## 4. Tokenization: BPE

Ký tự (vocabulary nhỏ, chuỗi dài) vs từ (chuỗi ngắn, nhưng gặp từ lạ thì chịu). **Byte-Pair Encoding**: bắt đầu từ ký tự, lặp ghép cặp liền kề phổ biến nhất k lần. Chuỗi ngắn hơn (quan trọng vì attention là **bậc hai**), từ lạ vỡ thành mảnh đã biết. LLM: 50k–100k token, nén ~3–4 lần.

## 5. Mở rộng thành LLM và scaling law

Kỹ thuật giúp mở rộng: **decoder-only**, BPE mức byte, RoPE, **FlashAttention** (bộ nhớ O(n) nhờ chia ô trong SRAM). GPT-1 (pretraining + fine-tuning) → GPT-2 (**zero-shot**) → GPT-3 (175B, **in-context learning** xuất hiện nhờ quy mô). Đây chính là **Bitter Lesson** (Sutton 2019): phương pháp mở rộng theo tính toán thắng phương pháp thiết kế tay.

**Chinchilla** (Hoffmann et al. 2022): với ngân sách tính toán C ≈ 6ND, tăng model N và dữ liệu D **ngang nhau** ($`N^*, D^*\propto C^{0.5}`$), khoảng **20 token mỗi tham số**. Dự đoán được loss của model lớn từ các lần chạy nhỏ. LLaMA-3 cố ý train quá mức tối ưu tính toán vì phục vụ model nhỏ cho hàng triệu người dùng rẻ hơn.

## 6. Mở rộng sang ảnh: VLM

**ViT** (Dosovitskiy, Beyer et al. 2020): ảnh 224×224 → 196 patch 16×16 → chiếu tuyến tính + positional encoding → 196 token "như chữ".

Ba cách ghép ảnh và ngôn ngữ:
- **CLIP** (Radford et al. 2021): hai tháp (ViT + text transformer), học **tương phản** trên N cặp ảnh–chữ (ma trận cosine, nhiệt độ τ, InfoNCE đối xứng) ⇒ ảnh "táo" và chữ "táo" nằm gần nhau. (SigLIP: thay softmax bằng sigmoid từng cặp.)
- **LLaVA / early fusion**: encoder CLIP đóng băng → MLP nối → **đặt token ảnh trước token chữ** → một lượt self-attention trong LLM; fine-tuning bằng dữ liệu hội thoại có ảnh.
- **Flamingo / late fusion**: encoder ảnh đóng băng → perceiver resampler → khối **gated cross-attention** chèn vào mỗi tầng LLM, cổng $`\tanh(\alpha)`$ khởi tạo α = 0 nên ban đầu là LLM thuần rồi mở dần:
```math
x \leftarrow x + \tanh(\alpha)\cdot\text{x-attn}(Q,K,V)
```
- **Đa phương thức gốc** (Gemini, GPT-4o): train mọi phương thức cùng lúc từ đầu, linh hoạt nhất, đắt nhất.

## 7. Robot là sequence modeling đa phương thức

Cùng chiến lược như mọi phương thức: tokenization, đưa vào cùng kiến trúc, mở rộng. **Token action** đứng cạnh token chữ và ảnh; dự đoán token tiếp theo, không đổi gì.

### 7.1 Tokenization action (RT-2, OpenVLA)
- **Chuẩn hóa quantile**: mỗi chiều, cắt về phân vị 1–99, ánh xạ vào [−1, 1] (tốt hơn min–max vốn lãng phí bin cho giá trị ngoại lai).
- Chia [−1, 1] thành **256 bin**; action N chiều → N token.
- **Chèn vào vocabulary LLM** bằng cách ghi đè 256 token ít dùng nhất; train bằng cross-entropy token tiếp theo.

### 7.2 Action chunking (ACT, Zhao et al. 2023)
Dự đoán k action tương lai cùng lúc $`\pi(a_{t:t+k}\mid o_t)`$, thực thi chunk, rồi hỏi lại. Mượt vì cả k bước được lên kế hoạch cùng nhau. Chunk dài (100 bước ở 50 Hz cho ALOHA hai tay ⇒ 14×100 = 1400 giá trị mỗi lượt) khiến robot "mù" 2 giây ⇒ **temporal ensembling**: hỏi lại mỗi bước, giữ các dự đoán chồng lấn, trộn với weights giảm mũ:
```math
w_i = \exp(-m\cdot i),\qquad \hat a_t = \frac{\sum_i w_i a_t^{(i)}}{\sum_i w_i}
```
(trong ACT gốc, $`i = 0`$ là dự đoán *cũ nhất*.) Vừa mượt vừa phản ứng nhanh. ACT xuất sắc ở task khéo léo dung sai nhỏ (lắp pin).

### 7.3 Vấn đề tần số cao và FAST
VLA autoregressive gãy ở tần số điều khiển cao: các token liên tiếp tương quan rất mạnh → thông tin biên gần bằng 0 → model **chép token action trước** và không học được kỹ năng (với bin đơn giản, hiệu năng giảm khi vượt ~5 Hz). Cần nén, như subword cho ngôn ngữ.

**FAST** (Pertsch et al., RSS 2025), mượn ý tưởng JPEG:
1. **Biến đổi cosine rời rạc (DCT)** từng chiều action: trajectory mượt ⇒ năng lượng dồn vào tần số thấp ⇒ thưa.
2. Lượng tử hóa (làm tròn), xếp phẳng ưu tiên tần số thấp.
3. Chạy **BPE** trên chuỗi số nguyên ⇒ token nén gọn.

Kết quả: hiệu năng tiếp tục tăng khi vượt 5 Hz; **π0-FAST** convergence **nhanh hơn 5 lần** so với π0 flow matching; train trên DROID làm được lệnh ngôn ngữ zero-shot ở bếp lạ, gấp đồ 50 Hz.

## 8. Kết luận

Robot là bài toán sequence modeling: transformer (mở rộng được) → LLM (năng lực nổi lên) → VLM (nhận thức) → action robot (tokenization, nhưng tokenization ngây thơ gãy ở tần số cao → nén kiểu FAST). Bài học cốt lõi: **Bitter Lesson áp dụng cho robot**: biểu diễn đúng + kiến trúc tổng quát mở rộng được + để dữ liệu và tính toán làm việc.

## 🧠 Tự kiểm tra
1. Ba điểm yếu của RNN là gì? Transformer giải quyết từng cái thế nào?
2. Vì sao cần positional encoding? Ưu điểm của RoPE?
3. Teacher forcing tiết kiệm gì so với RNN?
4. Với ngân sách tính toán gấp 4, Chinchilla khuyên tăng N và D bao nhiêu?
5. Vì sao chuẩn hóa quantile tốt hơn min–max cho tokenization action?
6. Viết công thức temporal ensembling và giải thích vì sao vừa mượt vừa phản ứng nhanh.
7. Vì sao token bin đơn giản thất bại ở 50 Hz? FAST sửa thế nào?

<details><summary>Gợi ý</summary>

1. Phụ thuộc xa, không song song, bottleneck; attention O(1), song song toàn chuỗi, nhìn lại toàn bộ context.
2. Attention bất biến hoán vị; RoPE cho vị trí tương đối, generalization độ dài.
3. Một lượt chạy cho mọi vị trí thay vì T lượt tuần tự.
4. Mỗi cái gấp 2.
5. Không lãng phí bin cho giá trị ngoại lai.
6. Trung bình có weights các chunk chồng lấn; hỏi lại mỗi bước nên phản ứng nhanh.
7. Token liên tiếp gần như giống nhau, model chép lại; DCT + BPE tạo token ít tương quan, mang nhiều thông tin.
</details>

## Paper thảo luận tuần này (ETH)
- Chen et al., *Decision Transformer: Reinforcement Learning via Sequence Modeling*, 2021.
- Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT/ALOHA), RSS 2023.
- Radosavovic et al., *Humanoid Locomotion as Next Token Prediction*, 2024.

## Đọc thêm
- **Bắt buộc:** Vaswani et al., *Attention Is All You Need*, 2017.
- Dosovitskiy et al., *ViT*, 2021; Radford et al., *CLIP*, 2021; Liu et al., *LLaVA*, 2023; Alayrac et al., *Flamingo*, 2022.
- Hoffmann et al., *Chinchilla*, 2022.
- Brohan et al., *RT-1*, 2022; *RT-2*, 2023.
- Pertsch et al., *FAST: Efficient Action Tokenization for VLA Models*, 2025.
- Karpathy, *nanoGPT* (code transformer ngắn gọn nhất để đọc).
