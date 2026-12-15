# G11. Dieter Fox (tuần 12)

> **Tuần 12** · Dieter Fox (Giáo sư University of Washington; nguyên Giám đốc nghiên cứu robot NVIDIA; hiện tại AI2)

## Ghi chú về nguồn
Bài giảng này **không có bản ghi công khai** (video trong playlist ở chế độ riêng tư, trang khóa học không đăng link), nên repo không tóm tắt nội dung để tránh bịa đặt. Khi video được công bố, hãy bổ sung vào đây theo cùng template các bài khách mời khác.

## Đọc để chuẩn bị (các công trình tiêu biểu của diễn giả)
- Thrun, Burgard, Fox, *Probabilistic Robotics*, MIT Press 2005: giáo trình kinh điển về estimate state (bộ lọc Kalman, bộ lọc hạt, SLAM). Đọc chương 1–4 để hiểu vì sao "estimate state hoàn hảo" (L01) là giả định nguy hiểm.
- Handa et al., *DexPilot: Vision-Based Teleoperation of Dexterous Robotic Hand-Arm System*, ICRA 2020: teleop bàn tay khéo léo chỉ bằng camera, liên quan vấn đề thu dữ liệu khéo léo (L11).
- Mousavian, Eppner, Fox, *6-DOF GraspNet: Variational Grasp Generation for Object Manipulation*, ICCV 2019: VAE sinh tư thế cầm 6 degrees of freedom (DoF), một ứng dụng sớm của generative model (L06) cho manipulation.

## Câu hỏi tự suy nghĩ
1. Robotics probability (bộ lọc Bayes) và robot learning end-to-end khác nhau thế nào trong cách xử lý bất định?
2. Phần nào của pipeline cổ điển (estimate state, planning) bạn nghĩ vẫn sẽ tồn tại trong robot thế hệ tới?
