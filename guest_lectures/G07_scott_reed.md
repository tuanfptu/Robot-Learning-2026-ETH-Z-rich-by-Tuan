# G07. Scott Reed: Backbone nào đúng cho tác tử có thân thể?

> **Tuần 8** · Scott Reed (NVIDIA GEAR Lab; tác giả Gato) · [Video](https://www.youtube.com/watch?v=fqkp_wkov6M) · Đọc kèm: [L08](../lectures/L08_world_models.md), [L09](../lectures/L09_generalist_policies_vla.md)

**Backbone** = kiến trúc mã hóa cảm biến và ngôn ngữ thành biểu diễn chung để dự đoán hành động; nó quyết định cả **cách policy hấp thụ tri thức khi tiền huấn luyện**. Ba lựa chọn: huấn luyện từ đầu, khởi tạo từ **VLM**, hoặc từ **video/world model**.

## 1. VLA (khởi tạo từ VLM)
Ví dụ: RT-2, OpenVLA, π0/π0.5/π0.6, GR00T, TRI LBM, Gemini Robotics. OpenVLA là đơn giản nhất (encoder ảnh DINO/CLIP + LLM + hành động rời rạc). Dòng π tinh vi hơn (cả rời rạc lẫn liên tục, token FAST, nhánh riêng để co-train ngôn ngữ).

**Thất bại quan trọng**: co-train token ngôn ngữ rời rạc trong khi lan truyền gradient flow/diffusion qua VLM ⇒ **phá hỏng trọng số VLM**, mất khả năng làm theo lệnh. Tuy vậy action expert liên tục vẫn đáng có: giải mã token rời rạc có thể lỗi, một hành động không xác định thành vị trí mặc định có thể **hất tay robot nguy hiểm**, nên expert còn có lý do **an toàn**.

Nên đọc **TRI LBM** vì phương pháp luận: đánh giá **mù đôi**, cặp policy chạy đối đầu trên cùng robot, phân tích thống kê cẩn thận.

Điểm yếu VLA: suy luận trong không gian hành động có thể sai chỗ; biểu diễn hành động gắn thêm sau tiền huấn luyện; quên thảm họa; **"đảo dữ liệu"**: gộp nhiều thân thể chưa chắc đã chuyển giao; bằng chứng tổng quát zero-shot sang thân thể mới còn rất hạn chế.

## 2. World/video action model
Ví dụ: Cosmos Policy, GR-1/GR-2 (ByteDance), DreamZero. Đổi mô thức: **dự đoán trạng thái thế giới dưới dạng pixel** trước hoặc cùng với hành động ⇒ suy luận ở không gian giàu hơn, và **"vắt" được nhiều hơn từ cùng dữ liệu**.

Kiến trúc: VAE mã hóa khung → latent, ghép với embedding hành động, điều kiện ngôn ngữ, qua **DiT nhân quả theo khối** (KV cache cho suy luận nhanh); flow matching đồng thời trên chunk hành động và chunk khung tương lai. Biến thể "Flash" chỉ khử nhiễu 1–2 bước phần video, tập trung vào hành động, mà vẫn tốt ngang. Như mô hình suy luận: phần lớn lợi ích đến từ việc *làm điều đó khi tiền huấn luyện*.

**Bằng chứng mở rộng**: mô hình 14B tốt hơn hẳn 2B. **Phân tích thất bại: phần lớn lỗi đến từ sinh video sai, không phải dự đoán hành động** ⇒ cải thiện video backbone (bằng dữ liệu không phải robot) trực tiếp cải thiện policy.

Điểm yếu: lấy mẫu đắt; mô hình hóa mọi pixel có lẽ thừa; ngữ cảnh còn ngắn.

## 3. Huấn luyện từ đầu
Lịch sử: Gato (mọi thứ thành một chuỗi token phẳng), RT-1, RT-X, Octo. Hiện đại khác vì dữ liệu khác: **tiền huấn luyện bằng dữ liệu người có cảm biến kiểu UMI** (Generalist, Sunday; ông dẫn con số ~500k giờ) và video người ngoài đời (Ego4D) + chút dữ liệu robot. Cả hai cho thấy **luật mở rộng theo dữ liệu người**.

## Kết luận và hỏi–đáp
Ông lạc quan nhất với **world/video action model + mở rộng dữ liệu người**. JEPA đúng hướng nhưng chưa chứng minh. World model chưa thay được mô phỏng cho điều khiển toàn thân (mô phỏng thủ công quá hiệu quả). Về xúc giác/lực: một mô hình dự đoán video đủ tốt phải biểu diễn ngầm lực, nên có thể chỉ cần ít dữ liệu cảm biến để "gợi ra" đặc trưng đã có.

## Câu hỏi tự suy nghĩ
1. "Lỗi đến từ video chứ không từ hành động" gợi ý gì về nơi đầu tư dữ liệu?
2. So sánh ba backbone theo: dữ liệu cần, chuyển giao thân thể, chi phí suy luận.
