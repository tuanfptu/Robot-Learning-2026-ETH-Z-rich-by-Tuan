# Danh sách paper: nền tảng → hiện đại

Danh sách này gom các paper được nhắc trong 11 bài giảng, xếp theo **thứ tự nên đọc**. Không cần đọc hết. Nếu thời gian ít, chỉ đọc các paper đánh dấu ⭐ (mỗi tuần 1 paper). Tìm paper bằng tên trên [arXiv](https://arxiv.org) hoặc Google Scholar.

**Cách đọc một paper (45–90 phút):** đọc tóm tắt + hình 1 → phần phương pháp (chỉ công thức chính) → bảng kết quả chính → phần hạn chế. Viết 5 dòng: vấn đề, ý tưởng, vì sao hiệu quả, điểm yếu, liên hệ với bài tập nào trong repo.

---

## Tầng 0. Sách và tài liệu nền (tra cứu khi cần)
- Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed., miễn phí online). Chương 3–6, 13.
- Lynch & Park, *Modern Robotics* (miễn phí online). Chương 2–6 (kinematics), 9 (trajectory), 11 (điều khiển).
- OpenAI, *Spinning Up in Deep RL* (trang web): giới thiệu policy gradient rất dễ hiểu.
- Karpathy, *nanoGPT* (GitHub): đọc code Transformer ngắn nhất.

## Tầng 1. Nền tảng (trước 2020)

| Chủ đề | Paper | Bài | Bài tập |
|---|---|---|---|
| Imitation | ⭐ Ross, Gordon, Bagnell, *DAgger*, AISTATS 2011 | L03 | ex03 |
| Imitation | Bojarski et al., *End to End Learning for Self-Driving Cars*, 2016 | L03 | ex03 |
| Imitation | de Haan et al., *Causal Confusion in Imitation Learning*, NeurIPS 2019 | L03 | |
| RL giá trị | ⭐ Mnih et al., *Human-level control through deep RL* (DQN), Nature 2015 | L04 | ex04 |
| RL giá trị | van Hasselt et al., *Double Q-learning*, 2015 | L04 | ex04 |
| RL liên tục | Lillicrap et al., *DDPG*, 2015; Kalashnikov et al., *QT-Opt*, 2018 | L04 | |
| Policy gradient | Schulman et al., *TRPO* 2015; *GAE* 2016 | L05 | ex05 |
| Policy gradient | ⭐ Schulman et al., *PPO*, 2017 | L05 | ex05 |
| Off-policy AC | ⭐ Haarnoja et al., *Soft Actor-Critic*, 2018 | L05 | |
| Robot RL thật | Levine et al., *End-to-End Visuomotor Policies*, 2015; OpenAI, *Rubik's Cube*, 2019 | L05 | |
| Đơn giản mà mạnh | Mania et al., *ARS*, 2018; Salimans et al., *Evolution Strategies*, 2017 | L02, L04 | |
| Generative model | Kingma & Welling, *VAE*, 2014; van den Oord et al., *VQ-VAE*, 2017 | L06 | |
| Transformer | ⭐ Vaswani et al., *Attention Is All You Need*, 2017 | L07 | ex07 |
| World model | Ha & Schmidhuber, *World Models*, 2018; Chua et al., *PETS*, 2018 | L08 | ex08 |
| World model | Hafner et al., *PlaNet* 2019, *Dreamer* 2020 | L08 | |
| Học từ chơi | Lynch et al., *Learning Latent Plans from Play*, 2019 | L03 | |
| Tư tưởng | Sutton, *The Bitter Lesson*, 2019; Brooks, *Intelligence without Representation*, 1991 | L11 | |

## Tầng 2. Chuyển tiếp (2020–2023): generative model, Transformer, dữ liệu lớn

| Chủ đề | Paper | Bài | Bài tập |
|---|---|---|---|
| Diffusion | Ho et al., *DDPM*, 2020; Song et al., *DDIM*, 2020; Ho & Salimans, *CFG*, 2022 | L06 | ex06 |
| Flow | Lipman et al., *Flow Matching*, 2023; Liu et al., *Rectified Flow*, 2023 | L06 | ex06 |
| Policy sinh | Florence et al., *Implicit BC*, 2021; Janner et al., *Diffuser*, 2022 | L06 | |
| Policy sinh | ⭐ Chi et al., *Diffusion Policy*, RSS 2023 | L06 | ex06 |
| Vision + ngôn ngữ | Dosovitskiy et al., *ViT* 2021; Radford et al., *CLIP* 2021 | L07 | |
| VLM | Alayrac et al., *Flamingo* 2022; Liu et al., *LLaVA* 2023 | L07 | |
| Scaling | Hoffmann et al., *Chinchilla*, 2022 | L07 | |
| Sequence RL | Chen et al., *Decision Transformer*, 2021 | L07 | |
| Chunking | ⭐ Zhao et al., *ACT / ALOHA*, RSS 2023 | L07 | ex07 |
| Robot Transformer | Brohan et al., *RT-1* 2022; *RT-2* 2023 | L07, L09 | ex07, ex09 |
| Generalist | Reed et al., *Gato*, 2022 | L09 | |
| Ngôn ngữ | Lynch & Sermanet, *Language Conditioned IL*, 2021; Ahn et al., *SayCan*, 2022 | L09, L10 | ex09 |
| Manipulation | Zeng et al., *Transporter Networks*, 2020; Mandlekar et al., *robomimic*, 2021 | L03 | |
| World model | Hafner et al., *DreamerV3*, 2023; Wu et al., *DayDreamer*, 2022; Du et al., *UniPi*, 2023 | L08 | |
| Reward từ LLM | Ma et al., *Eureka*, 2023 | L05 | |
| Reasoning | Wei et al., *Chain-of-Thought*, 2022; Silver et al., *AlphaGo Zero*, 2017 | L10 | |

## Tầng 3. Hiện đại (2024–2026): VLA, reasoning, test-time compute

| Chủ đề | Paper | Bài | Bài tập |
|---|---|---|---|
| Dữ liệu | ⭐ Open X-Embodiment Collaboration, *Open X-Embodiment / RT-X*, ICRA 2024 | L09 | |
| Generalist mở | ⭐ Octo Model Team, *Octo*, RSS 2024; Doshi et al., *CrossFormer*, 2024 | L09 | |
| VLA | Kim et al., *OpenVLA*, 2024 | L09 | ex09 |
| VLA + flow | Black et al., *π0*, 2024; Physical Intelligence, *π0.5*, 2025 | L09 | ex06, ex09 |
| Training VLA | Driess et al., *Knowledge Insulating VLA Models*, 2025 | L09 | |
| Tokenization | Pertsch et al., *FAST*, 2025 | L07 | ex07 |
| Đánh giá | Li et al., *SIMPLER*, 2024; Kress-Gazit et al., *Robot Learning as an Empirical Science*, 2024 | L09, L11 | |
| Nghiên cứu cẩn thận | TRI LBM Team, *Large Behavior Models*, 2025 | L09 | |
| Embodied reasoning | ⭐ Zawalski et al., *Embodied Chain-of-Thought (ECoT)*, CoRL 2024; Chen et al., *ECoT-Lite*, 2025 | L10 | |
| Test-time compute | Snell et al., *Scaling LLM Test-Time Compute Optimally*, 2024; Kwok et al., *RoboMonkey*, 2025 | L10 | ex09 |
| RL cho model lớn | Shao et al., *DeepSeekMath (GRPO)*, 2024; DeepSeek-AI, *DeepSeek-R1*, 2025 | L10 | ex09 |
| RL + VLA | Physical Intelligence, *π\*0.6* (học từ kinh nghiệm), 2025; Luo et al., *HIL-SERL*, 2024 | L04, L09 | |
| RL + diffusion | Wagenmaker et al., *DSRL*, 2025 | L06 | |
| World model mới | Assran et al., *V-JEPA 2*, 2025; Zhou et al., *DINO-WM*, 2024; NVIDIA, *Cosmos*, 2025 | L08 | |
| World model mới | Hafner et al., *Dreamer 4*, 2025; Ye et al., *DreamZero*, 2026 | L08 | |
| Tổng quan | Firoozi et al., *Foundation Models in Robotics*, 2023; LeCun, *A Path Towards Autonomous Machine Intelligence*, 2022 | L11 | |

---

## Lộ trình đọc tối giản (12 paper ⭐, 1 paper/tuần)
DAgger → DQN → PPO → SAC → Diffusion Policy → Attention Is All You Need → ACT → Open X-Embodiment → Octo → ECoT → (π0 + DeepSeekMath nếu còn thời gian).

Paper thảo luận chính thức theo từng tuần của khóa ETH được liệt kê ở cuối mỗi file trong [lectures/](../lectures/).
