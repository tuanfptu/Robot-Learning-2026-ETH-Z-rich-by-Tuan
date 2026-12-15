# Ex07. Transformer cho policy: attention, token hóa hành động, action chunking

> Tương ứng [L07](../../lectures/L07_sequence_modeling_transformers.md). Bổ sung cho phần "PyTorch cơ bản" của homework 1 ETH; ý tưởng lấy từ RT-1/RT-2/OpenVLA (token hóa) và ACT (chunking + temporal ensembling).

## Bạn sẽ làm
| Phần | Hàm | Kiến thức |
|---|---|---|
| 1 | `causal_mask`, `attention`, `MultiHeadSelfAttention.forward` | scaled dot-product attention, mặt nạ nhân quả, nhiều đầu |
| 2 | `UniformActionTokenizer.encode/decode` | 256 bin mỗi chiều, cắt theo phân vị 1–99%, sai số lượng tử ≤ nửa bin |
| 3 | `ChunkTransformer.forward` | token quan sát + H "action queries" → H hành động |
| 3 | `temporal_ensemble` | trọng số mũ exp(−m·i) cho các dự đoán chồng lên nhau |

## Kết quả mong đợi (`python solution.py`, ~20 giây)
```
attention khớp PyTorch: True
sai số lượng tử hóa tối đa: 0.0093 (nửa độ rộng bin 0.0093)
L1 loss: đầu 0.316 -> cuối 0.013
step    : sai số bám 0.048, độ giật 0.109
chunk   : sai số bám 0.045, độ giật 0.037
ensemble: sai số bám 0.037, độ giật 0.025
```
Đọc kết quả: khi quan sát có nhiễu, hỏi policy mỗi bước và chỉ dùng hành động đầu ("step") cho chuyển động giật; thực thi cả chunk ("chunk") mượt hơn nhưng phản ứng chậm; temporal ensembling lấy được cả hai ưu điểm. Đây chính là lập luận trong paper ACT.

## Chạy
```bash
pytest exercises/ex07_transformer_policy     # ~10 giây
```

## Câu hỏi suy nghĩ
1. Bỏ chia `sqrt(d)` trong attention với d = 512. Phân phối softmax thay đổi thế nào và vì sao gây khó huấn luyện?
2. Với 7 chiều hành động × 256 bin, một hành động cần 7 token. Ở 50 Hz với chunk 1 giây thì cần bao nhiêu token? Liên hệ động lực của FAST (nén DCT + BPE).
3. Đổi phân vị 1–99% thành min–max. Điều gì xảy ra khi dữ liệu có vài ngoại lai rất lớn?
4. Thử `m` = 0 và `m` = 1 trong `temporal_ensemble`. Ý nghĩa của m lớn là gì?
5. Tăng `H` lên 32. Sai số bám ở chế độ "chunk" thay đổi thế nào? Vì sao chunk quá dài có hại khi môi trường thay đổi?
