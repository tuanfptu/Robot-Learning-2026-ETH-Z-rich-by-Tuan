# Ex09. Mini-VLA: policy điều kiện ngôn ngữ, best-of-N và GRPO

> Tương ứng [L09](../../lectures/L09_generalist_policies_vla.md) (phần 1) và [L10](../../lectures/L10_embodied_reasoning_test_time.md) (phần 2–3). Không có bài tương ứng trong homework ETH.

## Bài toán
Lưới 7×7 có 3 khối màu ở vị trí ngẫu nhiên. Robot nhận một **câu lệnh tiếng Việt** ("đi tới khối đỏ", "hãy chạm vào khối xanh_dương", ...) và trạng thái (vị trí robot, vị trí tương đối các khối), rồi xuất **token hành động** (lên/xuống/trái/phải). Thành công nếu tới đúng khối trong 12 bước.

Mọi thành phần của một VLA thật đều có mặt ở dạng tí hon: tokenizer ngôn ngữ → biểu diễn ngôn ngữ → ghép với quan sát → phân phối trên token hành động, học bằng BC từ demo, rồi cải thiện bằng **tính toán lúc chạy** (best-of-N) và **RL sau huấn luyện** (GRPO, giống cách huấn luyện mô hình suy luận DeepSeek-R1).

## Bạn sẽ làm
| Phần | Hàm | Kiến thức |
|---|---|---|
| 1 | `WordTokenizer.encode` | từ → id, `<unk>`, cắt/đệm |
| 1 | `TinyVLA.language` | trung bình nhúng có mặt nạ padding |
| 2 | `best_of_n` | lấy mẫu N ứng viên, verifier chọn (test-time scaling) |
| 3 | `group_advantages` | advantage tương đối trong nhóm, không cần critic |
| 3 | `grpo_loss` | policy gradient theo quỹ đạo, chuẩn hóa theo số token |

## Kết quả mong đợi (`python solution.py`, ~40 giây)
```
BC (100 demo): thành công greedy 0.60, lấy mẫu 0.66
best-of- 1: thành công 0.68
best-of- 4: thành công 0.86
best-of-16: thành công 0.91        <- cùng một policy, chỉ thêm tính toán lúc chạy
  GRPO nhóm    0: thành công (lấy mẫu) 0.66
  GRPO nhóm  500: thành công (lấy mẫu) 0.72
sau GRPO: thành công greedy 0.70, lấy mẫu 0.81   <- policy tự tốt lên chỉ từ phần thưởng 0/1
```
Hai cách dùng thêm tính toán: **lúc chạy** (best-of-N: nhanh, không đổi mô hình, nhưng cần verifier và tốn N lần mỗi lần dùng) và **lúc huấn luyện** (GRPO: tốn một lần, mô hình tốt hơn vĩnh viễn). L10 bàn đúng sự đánh đổi này.

## Chạy
```bash
pytest exercises/ex09_mini_vla                # ~15 giây
RUN_SLOW=1 pytest exercises/ex09_mini_vla     # thêm bài huấn luyện GRPO (~30 giây)
```

## Câu hỏi suy nghĩ
1. Verifier ở đây "gian lận": nó phát lại hành động trong bản sao môi trường. Trên robot thật không làm được vậy. Thay bằng một **verifier học được** (MLP dự đoán thành công từ (lệnh, quỹ đạo)) huấn luyện trên các rollout của BC. Đường "N ↔ thành công" thay đổi thế nào?
2. Vẽ tỉ lệ thành công của best-of-N theo N = 1, 2, 4, ..., 64. Đường cong có bão hòa không? Vì sao (gợi ý: những tình huống policy không bao giờ giải được)?
3. Trong `train_grpo`, bỏ hệ số ưu tiên lời giải ngắn (`r = c[0]`). Độ dài trung bình của các lời giải thành công thay đổi thế nào? Rồi thử phần thưởng "1 nếu đi ngang qua bất kỳ khối nào": policy học ra gì? Đây là ví dụ nhỏ của **reward hacking**.
4. Thêm phạt KL với policy BC ban đầu (tham số `ref_logps`, `beta` trong `grpo_loss`). KL giúp gì khi huấn luyện lâu?
5. Bỏ chia cho độ lệch chuẩn trong `group_advantages` (chỉ trừ trung bình). Tốc độ học thay đổi ra sao? (Xem thảo luận "Dr. GRPO".)
6. Thử câu lệnh chưa thấy khi huấn luyện, ví dụ "tới khối đỏ đi". Policy có còn làm đúng không? Vì sao trung bình nhúng giúp được ở đây nhưng sẽ thất bại với "đừng tới khối đỏ"?
