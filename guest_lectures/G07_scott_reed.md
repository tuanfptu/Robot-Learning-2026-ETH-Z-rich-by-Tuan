# G07. Scott Reed: Backbone nào đúng cho agent có thân thể?

> **Tuần 8** · Scott Reed (NVIDIA GEAR Lab; tác giả Gato) · [Video](https://www.youtube.com/watch?v=fqkp_wkov6M) · Đọc kèm: [L08](../lectures/L08_world_models.md), [L09](../lectures/L09_generalist_policies_vla.md)

**Backbone** = kiến trúc mã hóa sensor và ngôn ngữ thành biểu diễn chung để dự đoán action; nó quyết định cả **cách policy hấp thụ tri thức khi pretraining**. Ba lựa chọn: train từ đầu, khởi tạo từ **VLM**, hoặc từ **video/world model**.

## 1. VLA (khởi tạo từ VLM)
Ví dụ: RT-2, OpenVLA, π0/π0.5/π0.6, GR00T, TRI LBM, Gemini Robotics. OpenVLA là đơn giản nhất (encoder ảnh DINO/CLIP + LLM + action rời rạc). Dòng π tinh vi hơn (cả rời rạc lẫn liên tục, token FAST, nhánh riêng để co-train ngôn ngữ).

**Thất bại quan trọng**: co-train token ngôn ngữ rời rạc trong khi lan truyền gradient flow/diffusion qua VLM ⇒ **phá hỏng weights VLM**, mất khả năng làm theo lệnh. Tuy vậy action expert liên tục vẫn đáng có: giải mã token rời rạc có thể lỗi, một action không xác định thành vị trí mặc định có thể **hất tay robot nguy hiểm**, nên expert còn có lý do **an toàn**.

Nên đọc **TRI LBM** vì phương pháp luận: đánh giá **mù đôi**, cặp policy chạy đối đầu trên cùng robot, phân tích thống kê cẩn thận.

Điểm yếu VLA: reasoning trong action space có thể sai chỗ; biểu diễn action gắn thêm sau pretraining; quên thảm họa; **"đảo dữ liệu"**: gộp nhiều thân thể chưa chắc đã chuyển giao; bằng chứng tổng quát zero-shot sang thân thể mới còn rất hạn chế.

## 2. World/video action model
Ví dụ: Cosmos Policy, GR-1/GR-2 (ByteDance), DreamZero. Đổi mô thức: **dự đoán state thế giới dưới dạng pixel** trước hoặc cùng với action ⇒ reasoning ở không gian giàu hơn, và **"vắt" được nhiều hơn từ cùng dữ liệu**.

Kiến trúc: VAE mã hóa khung → latent, ghép với embedding action, điều kiện ngôn ngữ, qua **DiT nhân quả theo khối** (KV cache cho inference nhanh); flow matching đồng thời trên chunk action và chunk khung tương lai. Biến thể "Flash" chỉ denoising 1–2 bước phần video, tập trung vào action, mà vẫn tốt ngang. Như model reasoning: phần lớn lợi ích đến từ việc *làm điều đó khi pretraining*.

**Bằng chứng mở rộng**: model 14B tốt hơn hẳn 2B. **Phân tích thất bại: phần lớn lỗi đến từ sinh video sai, không phải dự đoán action** ⇒ cải thiện video backbone (bằng dữ liệu không phải robot) trực tiếp policy improvement.

Điểm yếu: sampling đắt; modeling mọi pixel có lẽ thừa; context còn ngắn.

## 3. Training từ đầu
Lịch sử: Gato (mọi thứ thành một chuỗi token phẳng), RT-1, RT-X, Octo. Hiện đại khác vì dữ liệu khác: **pretraining bằng dữ liệu người có sensor kiểu UMI** (Generalist, Sunday; ông dẫn con số ~500k giờ) và video người ngoài đời (Ego4D) + chút dữ liệu robot. Cả hai cho thấy **scaling law theo dữ liệu người**.

## Kết luận và hỏi–đáp
Ông lạc quan nhất với **world/video action model + mở rộng dữ liệu người**. JEPA đúng hướng nhưng chưa chứng minh. World model chưa thay được simulation cho điều khiển toàn thân (simulation thủ công quá hiệu quả). Về xúc giác/lực: một model dự đoán video đủ tốt phải biểu diễn ngầm lực, nên có thể chỉ cần ít dữ liệu sensor để "gợi ra" feature đã có.

## Câu hỏi tự suy nghĩ
1. "Lỗi đến từ video chứ không từ action" gợi ý gì về nơi đầu tư dữ liệu?
2. So sánh ba backbone theo: dữ liệu cần, chuyển giao thân thể, chi phí inference.
