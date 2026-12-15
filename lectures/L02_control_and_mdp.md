# L02. Điều khiển robot và Quá trình quyết định Markov (MDP)

> **Sau bài này bạn sẽ:** mô tả vị trí/hướng bằng SE(2)/SE(3); tính bậc tự do; phân biệt không gian cấu hình, không gian làm việc, không gian tác vụ; tính động học thuận/ngược; sinh quỹ đạo mượt bằng spline bậc 5; viết bộ điều khiển PID; và mô tả một tác vụ robot thành MDP với mục tiêu $`J(\pi)`$.
>
> Video: [Lecture 2](https://www.youtube.com/watch?v=5-Bb84eTTqQ) · Bài tập: [ex02_control_mdp](../exercises/ex02_control_mdp/) · Khách mời tuần này: [Abhishek Gupta](../guest_lectures/G01_abhishek_gupta.md)

Bài giảng có **hai hồi**: (1) điều khiển robot cổ điển, (2) MDP, ngôn ngữ toán học mà toàn bộ phần còn lại của khóa dựa vào.

---

## Hồi 1. Điều khiển robot

Robot rất đa dạng: chó bốn chân, bàn tay khéo léo, drone… nhưng đều chung một việc: **biến mục tiêu cấp cao thành mô-men động cơ cho một thân thể cụ thể**.

### 1.1 Chuyển động vật rắn: SE(2), SE(3)

Giả sử mỗi khâu là **vật rắn** (khoảng cách giữa hai điểm bất kỳ không đổi) ⇒ chỉ cần theo dõi **một hệ tọa độ** gắn với nó.

```math
T_{SE(2)} = \begin{bmatrix} \cos\theta & -\sin\theta & x \\ \sin\theta & \cos\theta & y \\ 0 & 0 & 1 \end{bmatrix}, \qquad T_{SE(3)} = \begin{bmatrix} R_{3\times3} & p_{3\times1} \\ 0 & 1 \end{bmatrix}
```

Ma trận quay hợp lệ thuộc $`SO(n) = \{R \mid R^\top R = I, \det R = 1\}`$: trực giao và định thức 1 đảm bảo vật quay mà không bị kéo giãn. SE(2) có 3 bậc tự do (x, y, θ); SE(3) có 6 (x, y, z, roll, pitch, yaw).

**Nối chuỗi biến đổi**: xe tự lái phát hiện người đi bộ trong hệ tọa độ cảm biến; muốn biết vị trí trong hệ tọa độ thân xe thì nhân:
```math
T^{\text{Base}}_{\text{Ped}} = T^{\text{Base}}_{\text{Sensor}} \cdot T^{\text{Sensor}}_{\text{Ped}}
```
($`T^{\text{Base}}_{\text{Sensor}}`$ có được nhờ hiệu chỉnh cảm biến.)

### 1.2 Vật thể khớp nối và bậc tự do

Robot thật = **chuỗi vật rắn khớp nối**: **khâu (link)**, **khớp (joint)**, **đầu công tác (end-effector)**.

Đầu công tác, từ đơn giản đến phức tạp:
- **Giác hút**: hành động nhị phân (bật/tắt), dễ học nhất.
- **Kẹp song song**: 1 bậc tự do (độ mở). Franka và SO-101 dùng loại này.
- **Bàn tay khéo léo**: 20+ bậc tự do, không gian hành động khổng lồ.

Khớp quan trọng nhất: **khớp quay (revolute, R)**, như khuỷu tay.

**Bậc tự do (DoF)** = số tham số độc lập cần để xác định hoàn toàn cấu hình robot. Công thức **Grübler–Kutzbach**:
```math
\text{dof} = m(N-1) - \sum_{i=1}^{J} c_i
```
với $`m`$ = 3 (phẳng) hoặc 6 (không gian), $`N`$ = số khâu (tính cả đế), $`J`$ = số khớp, $`c_i`$ = số ràng buộc của khớp i (khớp quay: 2 trong mặt phẳng, 5 trong không gian).

*Ví dụ:* tay phẳng 2 khâu + đế: $`N=3, J=2`$ khớp quay ⇒ $`3\cdot2 - 2\cdot2 = 2`$ DoF.

### 1.3 Ba "không gian"

| Không gian | Ý nghĩa | Ví dụ Franka 7 khớp |
|---|---|---|
| **Cấu hình (C-space)** | mọi cấu hình khớp robot có thể có | đa tạp 7 chiều $`(\theta_1..\theta_7)`$ |
| **Làm việc (workspace)** | mọi điểm đầu công tác với tới được | tập (x, y, z) với tới được |
| **Tác vụ (task space)** | không gian nơi mục tiêu tự nhiên được mô tả, **không phụ thuộc robot** | tư thế đầu kẹp SE(3), 6 chiều |

- **Topo của C-space quan trọng cho mạng nơ-ron**: tay 2 khớp quay có C-space là hình xuyến $`T^2 = S^1\times S^1`$. Từ 356° đến 1° đường ngắn nhất là +5°, không phải −355°. (Mẹo thực tế: đưa góc vào mạng dưới dạng $`(\sin\theta, \cos\theta)`$.)
- **Vật cản** trong workspace thành **vùng cấm** trong C-space. Lập kế hoạch chuyển động thập niên 1990 dựng C-space tường minh rồi tìm đường; điều này **bất khả thi khi số chiều cao**. Robot learning hiện đại học một policy "cảm nhận" vật cản ngầm định.
- **Dư thừa (redundancy)**: khi số chiều tác vụ < DoF (7 > 6) ⇒ **chuyển động không gian rỗng (null-space)**: giữ cốc cố định mà khuỷu tay vẫn di chuyển được, hữu ích để né vật cản.

### 1.4 Động học thuận và ngược

**Động học thuận (FK)**: biết góc khớp, tìm đầu công tác ở đâu: $`x = f(q)`$. **Tất định nhưng không song ánh** (nhiều cấu hình cho cùng một tư thế).

Tay phẳng 2 khâu dài $`l_1, l_2`$:
```math
x = l_1\cos q_1 + l_2\cos(q_1+q_2), \qquad y = l_1\sin q_1 + l_2\sin(q_1+q_2)
```

**Động học ngược (IK)**: biết tư thế đích, tìm góc khớp: $`q \in f^{-1}(x)`$, ánh xạ tới một **tập** cấu hình, thường không có nghiệm giải tích. Đây là bài toán khóa học quan tâm: **policy dự đoán tư thế đích, IK tìm góc khớp**.

**IK bằng tối ưu.** Sai số $`e = f(\theta) - x^*`$, hàm mất mát $`L = \frac12\Vert e\Vert ^2`$:
```math
\nabla_\theta L = J(\theta)^\top e, \qquad \theta \leftarrow \theta - \alpha\, J(\theta)^\top \big(f(\theta) - x^*\big)
```
với **Jacobian** $`J = \partial f / \partial\theta`$: thay đổi nhỏ của mỗi khớp làm đầu công tác dịch chuyển thế nào. Với tay 2 khâu:
```math
J = \begin{bmatrix} -l_1 s_1 - l_2 s_{12} & -l_2 s_{12} \\ l_1 c_1 + l_2 c_{12} & l_2 c_{12}\end{bmatrix}
```

Biến thể mạnh hơn (dùng trong homework 2 gốc): **Damped Least Squares**
```math
\Delta\theta = J^\top (J J^\top + \lambda^2 I)^{-1}(x^* - f(\theta))
```
λ nhỏ giữ bước cập nhật ổn định gần **điểm kỳ dị** (khi $`\det J \approx 0`$, ví dụ tay duỗi thẳng).

### 1.5 Sinh quỹ đạo

IK cho góc đích, nhưng robot không thể "dịch chuyển tức thời". Ví dụ: đưa SO-101 đi 1 cm theo trục Y.

**Nội suy tuyến tính (LERP)**: $`N = \lceil T f \rceil`$ điểm, $`s_i = i/N`$,
```math
q(s_i) = q_{\text{start}} + s_i (q_{\text{target}} - q_{\text{start}})
```
Vấn đề: vận tốc nhảy 0 → max → 0 trong một bước ⇒ gia tốc dạng xung Dirac, **giật (jerk)** lớn, gây rung và hỏng cơ khí.

**Spline bậc 5 (quintic)**: mỗi khớp đi theo đa thức bậc 5, có 6 hệ số để thỏa 6 điều kiện biên (vị trí, vận tốc = 0, gia tốc = 0 ở cả hai đầu):
```math
q(s) = q_{\text{start}} + (q_{\text{target}} - q_{\text{start}})\,(10s^3 - 15s^4 + 6s^5)
```
Khởi động và dừng mượt, là chuẩn của tay công nghiệp như Franka.

### 1.6 Bộ điều khiển PID

Dù quỹ đạo hoàn hảo, robot vẫn không bám đúng vì ma sát, trọng lực, lực cản. PID sửa sai số $`e(t) = q_{\text{desired}}(t) - q_{\text{measured}}(t)`$:

```math
u(t) = K_p e(t) + K_i \int_0^t e(\tau)d\tau + K_d \frac{de}{dt}
```
```math
\text{rời rạc: } u_k = K_p e_k + K_i\sum_{j\le k} e_j\Delta t + K_d\frac{e_k - e_{k-1}}{\Delta t}, \quad \Delta t = 1/f
```

Trực giác dễ nhớ:
- **P = "lò xo"**: sai càng nhiều kéo càng mạnh.
- **I = "chống trọng lực"**: bù sai số kéo dài (như trọng lực).
- **D = "giảm chấn"**: chống vọt lố. Nếu tần số điều khiển quá thấp, bộ giảm chấn không phản ứng kịp.

Thực tế: hầu hết policy học được xuất **vị trí khớp đích**, rồi PID cấp thấp chạy 100–1000 Hz bám theo.

### 1.7 "Xong chưa?" Chưa.

Bám theo một đường là chưa đủ. Robot phải **quyết định hành động nào** cho mục tiêu phức tạp, dài hạn, trong thế giới nhiễu và chưa có bản đồ. Đó là phần học máy.

---

## Hồi 2. Quá trình quyết định Markov (MDP)

### 2.1 Từ điều khiển đến ra quyết định

Ví dụ xuyên suốt: robot hai tay **ALOHA** (14 DoF) **cắt sushi**: cầm dao, đổi tư thế, cắt chính xác. PID cấp thấp bám theo bất cứ gì policy dự đoán; giờ ta học policy.

**Policy** ánh xạ quan sát → hành động giống bộ phân loại ánh xạ ảnh → nhãn:
```math
\text{bộ phân loại } f(y\mid x) \quad\longleftrightarrow\quad \text{policy } \pi_\theta(a_t\mid o_t)
```
Khác biệt: phân loại sai không đổi thế giới; **chọn sai hành động thì thế giới đổi** (rẽ nhầm xuống mương, quan sát tiếp theo khác hẳn). Policy nói chung **ngẫu nhiên** (phân phối trên hành động); policy tất định là trường hợp riêng.

### 2.2 Trạng thái và quan sát

- **Trạng thái** $`s_t`$: sự thật (vị trí, vận tốc, hướng chính xác).
- **Quan sát** $`o_t`$: thứ cảm biến thấy, là ánh xạ **mất thông tin** của trạng thái. Trời nắng hay đêm tuyết, trạng thái không đổi nhưng quan sát rất khác.

Robot thường chỉ có quan sát ⇒ **quan sát một phần**: $`\pi_\theta(a_t\mid o_t)`$ thay vì $`\pi_\theta(a_t\mid s_t)`$.

### 2.3 Tính Markov

> Biết $`s_2`$ thì không cần $`s_1`$ để xác định $`s_3`$.

Trạng thái chứa mọi thông tin về thế giới; quá khứ không bổ sung gì. Hàm chuyển trạng thái (động lực học): $`p(s_{t+1}\mid s_t, a_t)`$.

**Ký hiệu**: khóa học dùng $`s/a/r`$ (trạng thái/hành động/thưởng) theo Bellman. Lý thuyết điều khiển tối ưu (Pontryagin) dùng $`x/u/c`$ (trạng thái/điều khiển/chi phí) với $`r = -c`$. Cùng một thứ.

### 2.4 Định nghĩa MDP

```math
\mathcal M = \langle \mathcal S, \mathcal A, \mathcal P, \mathcal R\rangle
```

| Thành phần | Rời rạc / tất định / thưa | Liên tục / ngẫu nhiên / dày |
|---|---|---|
| **Không gian trạng thái** $`\mathcal S`$ | cờ vua (không có "nửa ô") | góc khớp (số thực) ⇒ không thể lập bảng giá trị ⇒ cần **mạng nơ-ron xấp xỉ hàm** |
| **Không gian hành động** $`\mathcal A`$ | điều khiển bằng bàn phím | điều khiển bằng VR, mượt hơn |
| **Chuyển trạng thái** $`\mathcal P`$ | $`s_{t+1} = f(s_t, a_t)`$ | $`s_{t+1}\sim\mathcal P(\cdot\mid s_t, a_t)`$ (băng trơn, lốp mòn, nhiễu cảm biến). Robot dùng loại này |
| **Thưởng** $`\mathcal R`$ | **thưa**: 1 nếu gắp được, 0 nếu không | **dày**: ví dụ −khoảng cách từ đầu kẹp đến đích. Học nhanh hơn rất nhiều |

Vì sao MDP quan trọng: **một khung thống nhất** cho phép đối xử với humanoid 27 DoF giống hệt một tác tử chơi cờ, dùng cùng thuật toán học.

### 2.5 Quỹ đạo và tầm nhìn

Quỹ đạo $`\tau = (s_0, a_0, s_1, a_1, \dots, s_T)`$. Xác suất của nó dưới policy π:
```math
p_\pi(\tau) = \underbrace{\rho(s_0)}_{\text{trạng thái đầu}}\prod_{t=0}^{T-1}\underbrace{\pi(a_t\mid s_t)}_{\text{policy}}\,\underbrace{P(s_{t+1}\mid s_t,a_t)}_{\text{vật lý}}
```

- **Tầm hữu hạn** H: giới hạn bước cứng (5 giây để bắt vật đang bay); gần hết giờ robot có thể "liều".
- **Tầm vô hạn**: chạy mãi hoặc đến trạng thái kết thúc. Tổng thưởng vô hạn không so sánh được ⇒ dùng **hệ số chiết khấu** $`\gamma\in[0,1)`$: thưởng gần nặng ký hơn thưởng xa.

### 2.6 Mục tiêu học: "phần thưởng" của cả bài giảng

Lợi nhuận (return): $`G = \sum_{t} \gamma^t r_t`$. Vì thế giới ngẫu nhiên, ta tối ưu **lợi nhuận kỳ vọng**:
```math
J(\pi) = \mathbb{E}_{\tau\sim p_\pi(\tau)}\Big[\sum_{t\ge0}\gamma^t r_t\Big], \qquad \pi^* = \arg\max_\pi J(\pi)
```

**Đây là mục tiêu mà cả imitation learning (L03) và reinforcement learning (L04–L05) đều hướng tới.**

### 2.7 Ví dụ: tác vụ "đưa đầu kẹp tới điểm đích" thành MDP (như homework 2 ETH)

| Thành phần | Thiết kế |
|---|---|
| Trạng thái/quan sát | góc khớp q, vận tốc khớp $`\dot q`$, vị trí đích (tương đối so với đế) |
| Hành động | trong [−1, 1], ánh xạ thành góc khớp đích (cắt vào giới hạn khớp) |
| Thưởng | $`-\Vert x_{ee} - x^*\Vert `$ (dày) $`-\ c\Vert a\Vert ^2`$ (phạt hành động lớn) |
| Reset | vị trí mặc định + nhiễu đều nhỏ; đích lấy mẫu ngẫu nhiên |

Homework gốc yêu cầu cài đúng các hàm reset, lấy mẫu đích, xử lý hành động, thưởng, quan sát rồi huấn luyện PPO. **Thiết kế MDP quan trọng ngang thuật toán.**

## 🧠 Tự kiểm tra
1. Tay phẳng 3 khớp quay nối tiếp (cộng đế) có bao nhiêu DoF? Dùng Grübler–Kutzbach.
2. Vì sao nên đưa góc khớp vào mạng nơ-ron dưới dạng (sin, cos)?
3. Vì sao IK dùng damped least squares thay vì nghịch đảo Jacobian trực tiếp?
4. Chứng minh $`10s^3-15s^4+6s^5`$ có vận tốc bằng 0 tại s = 0 và s = 1.
5. Khớp tay bị trọng lực kéo xuống, sai số xác lập không về 0. Tăng thành phần nào của PID?
6. Robot chỉ thấy một ảnh tĩnh. Có thỏa Markov không? Khắc phục thế nào?
7. Viết $`p_\pi(\tau)`$ cho quỹ đạo 2 bước.

<details><summary>Gợi ý</summary>

1. $`N=4, J=3`$: $`3\cdot3 - 3\cdot2 = 3`$.
2. C-space là hình xuyến; góc 359° và 1° phải gần nhau.
3. Gần điểm kỳ dị $`J^{-1}`$ bùng nổ; λ giới hạn bước.
4. Đạo hàm $`30s^2(1-s)^2`$, bằng 0 tại 0 và 1.
5. $`K_i`$.
6. Không (thiếu vận tốc). Xếp chồng khung hình, thêm proprioception, hoặc mô hình có bộ nhớ.
7. $`\rho(s_0)\pi(a_0\mid s_0)P(s_1\mid s_0,a_0)\pi(a_1\mid s_1)P(s_2\mid s_1,a_1)`$.
</details>

## Paper thảo luận tuần này (ETH)
- Mania et al., *Simple random search provides a competitive approach to reinforcement learning* (ARS), 2018.
- Irpan, *Deep Reinforcement Learning Doesn't Work Yet* (blog), 2018.
- Pathak et al., *Curiosity-driven Exploration by Self-supervised Prediction*, 2017.

## Đọc thêm
- Lynch & Park, *Modern Robotics* (miễn phí online), chương 2–6, 9, 11.
- Buss, *Introduction to Inverse Kinematics with Jacobian Transpose, Pseudoinverse and DLS*, 2004.
- Sutton & Barto, *Reinforcement Learning: An Introduction*, chương 3.
