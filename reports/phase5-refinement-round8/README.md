# Phase 5 — Generation Refinement Round 8: CFG Sensitivity & Spatial ControlNet Conditioning

> **Trạng thái nghiệm thu & phạm vi:** Đây là **thực nghiệm thăm dò (experimental refinement)** trên 10 slot `B3` điều kiện `C` (Twilight) đã khóa (`C01–C10 × 3 seeds × 10 variants = 300` đầu ra logic). **`R4.2` vẫn là baseline chính thức** của GeoCERA; **`R7.2` (`R8.0`)** là experimental reference. Không thay đổi core pipeline, `configs/base.json`, `configs/r42.json`, tài liệu kiến trúc/spec/plan/tasks hay artifact Phase 6; không lấy mẫu hay chạy tập 48 ảnh mới trong đợt này.

---

## 1. Tóm tắt điều hành (Executive Summary)

Round 8 kiểm chứng hệ thống ba giả thuyết về điều khiển sinh ảnh Twilight trên nền **`R7.2` (Sunset Transition prompt)** và kiến trúc **`R4.2` (Bounded Adaptive Strength + Differential Diffusion + Light-aware Compositing)**:

1. **H1 (CFG Sensitivity) — ĐƯỢC XÁC NHẬN MẠNH:** Tăng Classifier-Free Guidance `CFG ∈ {4, 7, 10}` (tại ControlNet đầy đủ `0.90 / 0.90`, tức `R8.1 → R8.0 → R8.6`) cải thiện **đồng nhất** chất lượng Twilight trên **8/8 nguồn có bầu trời chỉnh sửa được (`Sky-editable`)**:
   - `StreetCLIP Twilight − Day`: `−0.0240 → −0.0195 → −0.0153` (**`R8.6 − R8.0 = +0.0042`**, Cohen's $d_z = +0.80$, **8/8 nguồn thắng**, exact sign test $p = 0.0078$; ngay cả khi **loại cả `C01` và `C04` ($n = 6$)**: `+0.0033`, **6/6 thắng**, $p = 0.0312$).
   - `Sky Warm–Cool Contrast`: `6.74 → 7.51 → 8.51` (`+0.996`, $d_z = +0.93$, **8/8 thắng**, $p = 0.0078$).
   - `Sky Warm Fraction`: `0.0018 → 0.0070 → 0.0147` (`+0.0077`, 6 thắng / 2 hòa / 0 thua, $p = 0.0312$), với **`0.0000` oversaturation ($C^* > 45$) và `0.0000` orange cast** trên cả 300 ảnh.
   - `StreetCLIP Natural − Artificial`: `+0.0093 → +0.0104 → +0.0114` (`+0.0010`, 7/8 thắng; `All n=10`: 9/10 thắng, $p = 0.0215$).
   - **Đánh đổi bảo toàn địa lý:** `DINOv3 cosine` giảm nhẹ có hệ thống ở `R8.6` (`0.9848 → 0.9816`, $\Delta = -0.0032$, $d_z = -0.78$, 0/8 thắng, $p = 0.0078$), chủ yếu tập trung tại `C04` (`−0.0117`) và `C09` (`−0.0075`) nơi bầu trời biến đổi mạnh thành hoàng hôn; khi loại `C01/C04` độ giảm còn `−0.0020`. `Depth Consistency` hầu như bất biến (`0.9873 → 0.9870`, $p = 1.0000$), `Non-sky RGB MAE vs T = 0.0023` và `Boundary non-sky MAE = 0.0004` không đổi, `Keep = 0` và `UI = 0` trên **300/300 ảnh**.
2. **H2 (Spatial ControlNet Reduction trên vùng trời) — BỊ BÁC BỎ HOÀN TOÀN:** Giảm ControlNet Depth riêng trên vùng trời $M_{\text{sky}} = (\text{sky} \cup \text{cloud}) \cap R$ theo hệ số $\rho \in \{1.0, 0.5, 0.0\}$ **làm lạnh bầu trời đơn điệu và làm giảm Twilight adherence ở MỌI mức CFG (`4, 7, 10`)**:
   - Tại `CFG=7`: `R8.0 (ρ=1.0) → R8.4 (ρ=0.5) → R8.5 (ρ=0.0)` làm `sky b* mean` giảm mạnh `−2.95 → −3.68 → −4.37` (**`0/8` nguồn thắng**, $d_z = -2.89$, $p = 0.0078$), `sky_cool_frac` tăng `0.320 → 0.368 → 0.419`, `sky_warm_frac` giảm `0.0070 → 0.0050 → 0.0038`, và `CLIP Twi−Day` giảm `−0.0195 → −0.0208 → −0.0217` (1/8 thắng, $p = 0.0703$).
   - **Cơ chế từ ControlNet Diagnostics:** Năng lượng residual của ControlNet Depth trên vùng trời **không hề nhỏ** (`pre_sky_cond = 0.666` trung bình 13 block, đạt đỉnh `1.87` ở `mid` block, so với `0.901` và `2.82` trên `non-sky`). ControlNet Depth trên vùng trời mang thông tin ranh giới chân trời–thiên đỉnh và bố cục không gian xa; khi bị giảm hoặc triệt tiêu ($\rho = 0.5, 0.0$), SD1.5 mất neo chân trời để đặt ánh sáng ấm gần đường chân trời và rơi về nền trời xanh-xám lạnh hơn.
3. **H3 (`R8.4` Spatial `0.45/0.90` vs `R8.9` Global `0.45/0.45`) — KHÔNG CÓ ƯU THẾ THỰC DỤNG SO VỚI BASELINE:** `R8.4` nhỉnh nhẹ hơn `R8.9` về Twilight (`CLIP Twi−Day +0.0012`, 6/8 thắng, $p = 0.2891$; `sky b* +0.139`, $p = 0.7266$), nhưng `R8.9` lại có `DINOv3` hơi cao hơn (`0.9858` vs `0.9849`, $\Delta = -0.0009$, $p = 0.0703$) do ít thay đổi ảnh hơn (`LPIPS_X 0.1455` vs `0.1471`). Quan trọng nhất: **cả `R8.4` lẫn `R8.9` đều kém `R8.0 (0.90/0.90)` về Twilight**, nên cơ chế Spatial ControlNet trên sky không mang lại lợi ích cần giữ.
4. **Đề xuất tối đa 1 ứng viên cho kiểm chứng ngoài mẫu:** **`R8.6` (`R7.2` Sunset Transition prompt + `CFG = 10.0` + ControlNet Depth đầy đủ `0.90 / 0.90`, KHÔNG dùng Spatial ControlNet)** là ứng viên duy nhất có cơ sở thực nghiệm để kiểm chứng đối chiếu với `R7.2 (CFG=7)` và `R4.2` trên tập Train độc lập (hoặc đưa dải `CFG ∈ {7.0, 8.5, 10.0}` vào pilot chính thức). Mọi kết luận hiện tại chỉ mang tính exploratory trên 10 nguồn.

- **Gallery tương tác native `1536×662` (slider + zoom 1:1 + Blind Review / Reveal ID):** [`index.html`](index.html)
- **Dữ liệu định lượng đầy đủ:** [`per-slot-per-seed.csv`](per-slot-per-seed.csv), [`summary.csv`](summary.csv), [`paired-comparisons.csv`](paired-comparisons.csv), [`factorial-effects.csv`](factorial-effects.csv), [`controlnet-diagnostics.csv`](controlnet-diagnostics.csv), [`visual-review.csv`](visual-review.csv), [`gpu-accounting.csv`](gpu-accounting.csv), [`cache-accounting.csv`](cache-accounting.csv), [`reproducibility.csv`](reproducibility.csv).

---

## 2. Cơ sở phương pháp & Thiết kế thực nghiệm

### 2.1. Tài liệu tham khảo & Nguyên lý kế thừa

- **Classifier-Free Diffusion Guidance** (Ho & Salimans, 2022, [arXiv:2207.12598](https://arxiv.org/abs/2207.12598)): phân tích độ nhạy theo trọng số điều hướng bổ sung $(w - 1)$ tại ba mức `CFG ∈ {4, 7, 10}`, tương ứng **50%, 100%, 150%** độ mạnh guidance so với baseline `w = 7`.
- **ControlNet** (Zhang et al., 2023, [arXiv:2302.05543](https://arxiv.org/abs/2302.05543)): cấu trúc 12 `down_block_additional_residuals` + 1 `mid_block_additional_residual` của ControlNet Depth gắn vào U-Net SD1.5 Inpainting.
- **SmartControl** (Liu et al., ECCV 2024, [arXiv:2404.06451](https://arxiv.org/abs/2404.06451)): chỉ tham khảo nguyên lý **điều chế theo không gian (spatial modulation)** trên các feature residual của ControlNet; **không** tích hợp mô hình SmartControl, **không** dùng predictor học thêm, **không** thêm feather/XAI gate/timestep schedule mới và **không** huấn luyện lại.

### 2.2. Công thức Spatial ControlNet Conditioning & Chống double-scaling

Định nghĩa mặt nạ bầu trời được phép inpaint ở độ phân giải gốc (`1536×662`, sau đó reflection-pad tới bội số 8 là `1536×664` đồng bộ tuyệt đối với latent/depth):

$$M_{\text{sky}} = (\text{sky} \cup \text{cloud}) \cap R$$

loại trừ tuyệt đối các pixel `Keep (K)`, `Light only (L)` và `UI`. Tại mỗi ControlNet residual block $l \in \{\text{down}_{00}, \dots, \text{down}_{11}, \text{mid}\}$ với kích thước đặc trưng $(H_l, W_l) \in \{(83,192), (42,96), (21,48), (11,24)\}$:

$$M_l = \operatorname{AreaResize}(M_{\text{sky}}, H_l, W_l), \qquad \lambda_l(p) = 0.90 \cdot \bigl[1 - (1 - \rho) M_l(p)\bigr], \qquad R'_l(p) = \lambda_l(p) R_l^{\text{raw}}(p)$$

Trong implementation thực tế (`src/geocera/experimental/round8.py`), ControlNet nhận `conditioning_scale = 0.90` (hoặc `0.45` ở `R8.9`) nên residual trả về $R_l^{\text{base}}$ đã được nhân `0.90`; bước spatial modulation chỉ nhân thêm **đúng một lần** hệ số tương đối $m_l(p) = 1 - (1 - \rho) M_l(p)$ đồng nhất trên **cả hai nhánh CFG (`uncond` và `cond`)** cho toàn bộ 13 block (12 down + 1 mid). Ảnh depth đầu vào giữ nguyên hoàn toàn.

- Khi $\rho = 1.0$: $m_l(p) \equiv 1$, tái tạo **bit-exact** `R7.2` (`R8.0`).
- Khi $M_{\text{sky}} = \emptyset$ (`C03`, `C06`): $m_l(p) \equiv 1$, mọi biến thể spatial cùng CFG tương đương bit-exact.
- Khi $\rho = 0.0$: triệt tiêu trực tiếp residual tại các feature cell thuần sky ($M_l(p) = 1$), trong khi các ô biên ở độ phân giải thô (`21×48`, `11×24`) mang trọng số diện tích trung gian $0 < M_l(p) < 1$ (không giả định loại bỏ mọi ảnh hưởng gián tiếp qua receptive field/self-attention).

### 2.3. Ma trận 10 biến thể khóa trước sinh (`configs/round8_experimental.json`)

Toàn bộ cấu hình cố định kế thừa `R7.2` & `configs/r42.json`: SD1.5 Inpainting + ControlNet Depth, DPM-Solver++ 50 steps, `gain = 0.42`, prompt positive/negative `R7.2` (**63/55** SD1.5 tokens, không truncation), R4.2 strength bounds (`sky/cloud [0.45, 0.80]`, `road [0, 0.35]`, `sidewalk [0, 0.30]`, $\gamma=1.0$, $\tau_{\text{light}}=0.5$), Neumann smoothing `600/160` ($\alpha=0.24$), Differential Diffusion, Light-aware compositing feather `24px`, native `1536×662`, **không** dùng R6 relighting.

| Variant | Vai trò | CFG ($w$) | $(w-1)$ vs Base | Sky Depth | Non-sky Depth | $\rho$ | Thuộc Factorial 3×3 |
|---|---|---:|---:|---:|---:|---:|:---:|
| **`R8.0`** | **Baseline (`R7.2`)** | `7.0` | 100% | `0.90` | `0.90` | `1.0` | Có |
| `R8.1` | Low CFG, Full CN | `4.0` | 50% | `0.90` | `0.90` | `1.0` | Có |
| `R8.2` | Low CFG, Spatial Half | `4.0` | 50% | `0.45` | `0.90` | `0.5` | Có |
| `R8.3` | Low CFG, Spatial Zero | `4.0` | 50% | `0.00` | `0.90` | `0.0` | Có |
| `R8.4` | Base CFG, Spatial Half | `7.0` | 100% | `0.45` | `0.90` | `0.5` | Có |
| `R8.5` | Base CFG, Spatial Zero | `7.0` | 100% | `0.00` | `0.90` | `0.0` | Có |
| **`R8.6`** | **High CFG, Full CN** | **`10.0`** | **150%** | **`0.90`** | **`0.90`** | **`1.0`** | **Có** |
| `R8.7` | High CFG, Spatial Half | `10.0` | 150% | `0.45` | `0.90` | `0.5` | Có |
| `R8.8` | High CFG, Spatial Zero | `10.0` | 150% | `0.00` | `0.90` | `0.0` | Có |
| `R8.9` | Global CN Reduction (vs `R8.4`) | `7.0` | 100% | `0.45` | `0.45` | `1.0` | Đối chứng ngoài lưới |

---

## 3. Xác minh tính tái lập, Smoke GPU & Chi phí tính toán

### 3.1. Kiểm thử & Bất biến cứng

- **Unit & Integration Regression (trên UIT job `502187`):** `12/12` test Round 8 + Round 7 và **`187/187`** toàn bộ `tests/unit` + `tests/integration` đều **PASS** (đã kiểm tra $\rho=1$ parity, empty mask identity, full mask scaling, mixed multi-res alignment, anti-double-scaling, CFG branch consistency, đủ 12 down + 1 mid block, cache invalidation/dedup, Keep/UI invariants).
- **GPU Smoke trực tiếp trên H200 MIG 18 GB (`502187`, `smoke-verification.json`, 8/8 PASS):**
  - Fresh live inference **`R8.0 == R7.2` bit-exact (`True`)** trên 4 slot đại diện (`C01`, `C04`, `C05`, `C03`, seed 0) — loại trừ rủi ro parity chỉ do copy cache.
  - Empty-sky-mask live identity (tắt dedup): trên `C03 s0`, cả **`R8.4` ($\rho=0.5$)** và **`R8.5` ($\rho=0.0$)** đều **bit-exact** với `R7.2` (`sky_ratio = NA`, `non_ratio = 1.0000`).
  - Live spatial modulation trên `C01 s0`: `R8.4` cho `post/pre` sky = **`0.5752`**, non-sky = **`0.9825`**; `R8.5` cho `post/pre` sky = **`0.2482`**, non-sky = **`0.9700`** (lượng dư trên sky ở $\rho=0$ đến từ các ô biên pha trộn ở độ phân giải `21×48` và `11×24`).
- **Toàn ma trận 300 đầu ra (`reproducibility.csv`):**
  - **30/30** cặp `(slot, seed)` chia sẻ chính xác cùng `noise_sha256` giữa cả 10 biến thể (tái sử dụng nguyên 3 seed khóa của Round 7).
  - **30/30** đầu ra `R8.0` đạt **bit-exact parity** với `R7.2`.
  - **300/300** đầu ra đạt `keep_pixel_error = 0`, `ui_pixel_error = 0` và đúng kích thước native `1536×662`.
  - Trên 2 negative control `C03`, `C06` (3 seed mỗi slot), đúng **4/10** hash ảnh duy nhất xuất hiện cho mỗi cặp `(slot, seed)` (tương ứng `CFG=4/0.9`, `CFG=7/0.9`, `CFG=10/0.9`, `CFG=7/0.45`).

### 3.2. Cache & Kế toán Slurm GPU (`gpu-accounting.csv`, `cache-accounting.csv`)

Toàn bộ staging, cache mới và log được cô lập trong `/tmp/geocera-r8-659443856` (**0 byte** ghi lên `/datastore`, không đụng job Phase 6). Toàn bộ **11 Slurm jobs** trên `mig1-18` đều hoàn tất `COMPLETED` với exit `0:0` (**0 job lỗi**):

| Hạng mục | Job IDs | Wall-clock (s) | MIG-18GB-hrs | Số lượt diffusion / metrics | Peak VRAM |
|---|---|---:|---:|---|---:|
| Unpack & helper checks (6 jobs) | `502186`, `502305`, `502356`, `502367`, `502872`, `502873` | 11 | `0.003` | — | — |
| Protocol lock + 187 tests + 8 GPU smoke | `502187` | 1,198 | `0.333` | 8 fresh GPU smoke runs (`139.6s`, diag `83.0s`) | `5.92 GB` |
| Shard 1 (`C01–C03`, 90 logical) | `502188` | 2,020 | `0.561` | 63 new + 15 R7 reuse + 12 R8 dedup | `5.92 / 3.60 GB` |
| Shard 2 (`C04–C07`, 120 logical) | `502189` | 2,426 | `0.674` | 90 new + 18 R7 reuse + 12 R8 dedup | `5.92 / 3.60 GB` |
| Shard 3 (`C08–C10`, 90 logical) | `502190` | 2,415 | `0.671` | 81 new + 9 R7 reuse + 0 R8 dedup | `5.92 / 3.60 GB` |
| Export boards/highlights/native | `502191` | 35 | `0.010` | 264 unique + 50 ref native JPEGs | — |
| **Tổng cộng toàn bộ (11 jobs)** | **`502186–502873`** | **8,105** | **`2.251`** | **234 matrix new + 42 R7 reuse + 24 dedup = 300** | **`5.92 GB`** |

- **Overhead chẩn đoán ControlNet:** Trong `4,887.1s` thời gian tính diffusion của 234 lượt mới (`20.89s/lượt`), riêng việc đồng bộ CPU–GPU đo RMS 13 block × 39 bước chiếm **`2,881.5s` (`58.96%`, ~`12.3s/lượt`)**. Inference thuần (không bật diagnostic hook) chỉ tốn ~`8.6s/lượt`, và bản thân phép nhân mask không gian gần như `0 ms` overhead.
- **Metrics GPU:** 234 ảnh duy nhất chấm mới + 30 cache hit từ Round 7 + 36 pixel-hash dedup hit = 300 (`165.5s`, peak VRAM `3.60 GB`).

---

## 4. Kết quả định lượng

> **Nguyên tắc suy luận thống kê:** Mọi thống kê nhóm, paired delta, Cohen's $d_z$, win/tie/loss và exact sign test đều **trung bình hóa 3 seed theo từng ảnh nguồn trước** ($n = 8$ cho `Sky-editable`, $n = 6$ cho `Sky-editable excl. C01 & C04`, $n = 10$ cho `All`), **không** coi 300 đầu ra là 300 mẫu độc lập. Các so sánh được tách rõ **Primary** (trực tiếp kiểm định H1/H2/H3) và **Exploratory**; do $n$ nhỏ và có kiểm định đa chỉ số (multiple testing), $p$-value chỉ mang ý nghĩa mô tả độ nhất quán hướng thay đổi, không thay thế suy luận ngoài mẫu.

### 4.1. Tổng hợp 10 biến thể trên `Sky-editable` ($n = 8$ nguồn)

| Variant | CFG | Sky/Non CN | DINOv3 ↑ | Depth ↑ | LPIPS X | LPIPS vs R8.0 | NonSky MAE ↓ | Sky $L^*$ | Sky $a^*$ | Sky $b^*$ | Warm Frac | Cool Frac | Warm–Cool $\Delta b^*$ | Sky–FG $\Delta E$ ↓ | CLIP Twi−Day ↑ | CLIP Nat−Art ↑ |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`R8.0`** | 7 | `0.90/0.90` | 0.9848 | 0.9873 | 0.1490 | 0.0000 | 0.0023 | 48.83 | +0.28 | −2.95 | 0.0070 | 0.320 | 7.51 | 21.46 | −0.0195 | +0.0104 |
| `R8.1` | 4 | `0.90/0.90` | 0.9874 | 0.9875 | 0.1419 | 0.0066 | 0.0023 | 49.48 | +0.12 | −3.36 | 0.0018 | 0.334 | 6.74 | 22.21 | −0.0240 | +0.0093 |
| `R8.2` | 4 | `0.45/0.90` | 0.9877 | 0.9875 | 0.1403 | 0.0082 | 0.0023 | 49.67 | +0.03 | −3.99 | 0.0012 | 0.376 | 6.85 | 22.69 | −0.0251 | +0.0093 |
| `R8.3` | 4 | `0.00/0.90` | 0.9874 | 0.9874 | 0.1392 | 0.0109 | 0.0023 | 49.85 | −0.06 | −4.57 | 0.0010 | 0.415 | 7.11 | 23.14 | −0.0256 | +0.0092 |
| `R8.4` | 7 | `0.45/0.90` | 0.9849 | 0.9874 | 0.1471 | 0.0019 | 0.0023 | 49.12 | +0.14 | −3.68 | 0.0050 | 0.368 | 7.47 | 22.05 | −0.0208 | +0.0103 |
| `R8.5` | 7 | `0.00/0.90` | 0.9848 | 0.9871 | 0.1455 | 0.0059 | 0.0023 | 49.39 | +0.03 | −4.37 | 0.0038 | 0.419 | 7.67 | 22.66 | −0.0217 | +0.0101 |
| **`R8.6`** | **10** | **`0.90/0.90`** | **0.9816** | **0.9870** | **0.1548** | **0.0053** | **0.0023** | **48.17** | **+0.50** | **−2.54** | **0.0147** | **0.310** | **8.51** | **20.71** | **−0.0153** | **+0.0114** |
| `R8.7` | 10 | `0.45/0.90` | 0.9813 | 0.9869 | 0.1518 | 0.0050 | 0.0023 | 48.54 | +0.32 | −3.36 | 0.0115 | 0.364 | 8.41 | 21.38 | −0.0168 | +0.0111 |
| `R8.8` | 10 | `0.00/0.90` | 0.9815 | 0.9864 | 0.1495 | 0.0081 | 0.0023 | 48.93 | +0.18 | −4.15 | 0.0103 | 0.421 | 8.49 | 22.11 | −0.0181 | +0.0109 |
| `R8.9` | 7 | `0.45/0.45` | 0.9858 | 0.9873 | 0.1455 | 0.0035 | 0.0023 | 49.33 | +0.13 | −3.82 | 0.0035 | 0.368 | 7.28 | 22.29 | −0.0220 | +0.0100 |

*Ghi chú bất biến và chất lượng phụ:* `Sky Oversat Frac = 0.0000` và `Sky Orange Cast = 0.0000` cho cả 10 biến thể; `Boundary Non-sky MAE = 0.0004`; `Boundary Grad Ratio = 1.015–1.030`; `Grid Residual Near = 0.0590–0.0602`; `Road R/T Lap Ratio = 1.107–1.121`.

### 4.2. So sánh ghép cặp theo nguồn (Primary vs Exploratory) & Phân tích độ nhạy loại `C01`/`C04`

| Hạng mục | Tập con ($n$) | So sánh | $\Delta$ DINOv3 ($W/T/L$, $p$) | $\Delta$ Depth ($p$) | $\Delta$ Sky $b^*$ ($W/T/L$, $p$) | $\Delta$ Warm Frac ($W/T/L$, $p$) | $\Delta$ Warm–Cool ($W/T/L$, $p$) | $\Delta$ CLIP Twi−Day ($W/T/L$, $p$) | $\Delta$ CLIP Nat−Art ($p$) |
|---|---|---|---|---:|---|---|---|---|---|
| **Primary (H1↓)** | `Sky-editable` (8) | `R8.1 − R8.0` | `+0.0026` (7/0/1, `.070`) | `+0.0003` (`1.00`) | `−0.411` (1/0/7, `.070`) | `−0.0051` (1/4/3, `.625`) | `−0.768` (1/0/7, `.070`) | `−0.0046` (1/0/7, `.070`) | `−0.0010` (`.289`) |
| **Primary (H1↑)** | `Sky-editable` (8) | **`R8.6 − R8.0`** | **`−0.0032`** (0/0/8, **`.008`**) | `−0.0002` (`1.00`) | **`+0.410`** (7/0/1, `.070`) | **`+0.0077`** (6/2/0, **`.031`**) | **`+0.996`** (8/0/0, **`.008`**) | **`+0.0042`** (8/0/0, **`.008`**) | `+0.0010` (`.070`) |
| **Primary (H2)** | `Sky-editable` (8) | `R8.4 − R8.0` | `+0.0001` (4/0/4, `1.00`) | `+0.0001` (`.727`) | **`−0.739`** (0/0/8, **`.008`**) | `−0.0020` (1/4/3, `.625`) | `−0.039` (4/0/4, `1.00`) | `−0.0013` (1/0/7, `.070`) | `−0.0001` (`1.00`) |
| **Primary (H2)** | `Sky-editable` (8) | `R8.5 − R8.0` | `+0.0000` (4/0/4, `1.00`) | `−0.0002` (`1.00`) | **`−1.427`** (0/0/8, **`.008`**) | `−0.0032` (1/4/3, `.625`) | `+0.161` (4/0/4, `1.00`) | `−0.0022` (1/0/7, `.070`) | `−0.0002` (`1.00`) |
| **Primary (H3)** | `Sky-editable` (8) | `R8.4 − R8.9` | `−0.0009` (1/0/7, `.070`) | `+0.0001` (`.727`) | `+0.139` (5/0/3, `.727`) | `+0.0015` (3/4/1, `.625`) | `+0.186` (6/0/2, `.289`) | `+0.0012` (6/0/2, `.289`) | `+0.0003` (`.289`) |
| Exploratory | `Sky-editable` (8) | `R8.8 − R8.0` | `−0.0033` (2/0/6, `.289`) | `−0.0009` (`.070`) | `−1.201` (0/0/8, `.008`) | `+0.0033` (3/5/0, `.250`) | `+0.979` (6/0/2, `.289`) | `+0.0014` (5/0/3, `.727`) | `+0.0005` (`.727`) |
| Exploratory | `Sky-editable` (8) | `R8.9 − R8.0` | `+0.0010` (7/0/1, `.070`) | `+0.0000` (`.727`) | `−0.878` (0/0/8, `.008`) | `−0.0034` (1/4/3, `.625`) | `−0.225` (3/0/5, `.727`) | `−0.0025` (1/0/7, `.070`) | `−0.0004` (`.289`) |
| **Sensitivity** | `Excl. C01` (7) | `R8.6 − R8.0` | `−0.0034` (0/0/7, `.016`) | `−0.0002` (`1.00`) | `+0.341` (6/0/1, `.125`) | `+0.0059` (5/2/0, `.063`) | `+1.043` (7/0/0, `.016`) | `+0.0042` (7/0/0, `.016`) | `+0.0010` (`.125`) |
| **Sensitivity** | **`Excl. C01 & C04` (6)** | **`R8.6 − R8.0`** | **`−0.0020`** (0/0/6, **`.031`**) | `+0.0000` (`.688`) | `+0.274` (5/0/1, `.219`) | `+0.0013` (4/2/0, `.125`) | **`+0.888`** (6/0/0, **`.031`**) | **`+0.0033`** (6/0/0, **`.031`**) | `+0.0010` (`.219`) |
| **Sensitivity** | **`Excl. C01 & C04` (6)** | **`R8.5 − R8.0`** | `+0.0004` (4/0/2, `.688`) | `−0.0004` (`.688`) | **`−1.341`** (0/0/6, **`.031`**) | `+0.0000` (1/4/1, `1.00`) | `+0.238` (3/0/3, `1.00`) | `−0.0016` (1/0/5, `.219`) | `−0.0002` (`1.00`) |
| Toàn bộ | `All` (10) | `R8.6 − R8.0` | `−0.0026` (0/0/10, `.002`) | `−0.0002` (`.754`) | `+0.365` (7/1/1, `.070`) | `+0.0068` (6/3/0, `.031`) | `+0.886` (8/1/0, `.008`) | `+0.0033` (9/0/1, `.022`) | `+0.0008` (`.022`) |

*Lưu ý đóng góp từng ảnh cho `sky_warm_frac` (không đồng nhất $b^*$ tăng với ánh vàng hoàng hôn):* Ở `R8.6`, diện tích pixel ấm thực sự ($b^* > 10, L^* > 30$) tập trung chủ yếu ở **`C01` (`5.92%`)**, **`C04` (`4.98%`)**, **`C09` (`0.57%`)** và **`C08` (`0.24%`)**; các ảnh trời quang hoặc strength thấp (`C02`, `C05`, `C07`, `C10`) vẫn ở mức `0.00%–0.02%`. Tuy nhiên `CLIP Twi−Day` và `Warm–Cool Contrast` vẫn tăng nhất quán **6/6** nguồn ngay cả khi loại `C01` và `C04`.

### 4.3. Phân tích Factorial 3×3 (`R8.0–R8.8`, repeated-measures trên `Sky-editable`, $n = 8$)

| Metric | $\eta^2_{\text{CFG}}$ | $\eta^2_{\text{Spatial}}$ | $\eta^2_{\text{Int}}$ | Main CFG (`10 − 4`, $d_z$, $p$) | Main Spatial (`ρ=0 − ρ=1`, $d_z$, $p$) | Interaction (`(10−4)×(ρ0−ρ1)`, $p$) |
|---|---:|---:|---:|---|---|---|
| `dino_cosine` | **0.38** | 0.00 | 0.00 | `−0.0060` ($d_z=-0.74$, $p=.008$) | `−0.0000` ($p=.727$) | `−0.0001` ($p=1.00$) |
| `depth_consistency` | 0.14 | 0.04 | 0.02 | `−0.0007` ($p=.727$) | `−0.0003` ($p=.727$) | `−0.0005` ($p=.289$) |
| `lpips_original` | **0.41** | 0.05 | 0.00 | `+0.0116` ($d_z=+0.86$, $p=.008$) | `−0.0039` ($d_z=-1.17$, $p=.008$) | `−0.0026` ($p=.289$) |
| `sky_b_mean` | 0.12 | **0.62** | 0.01 | `+0.6237` ($d_z=+0.78$, $p=.070$) | **`−1.4178`** ($d_z=-2.77$, **$p=.008$**) | **`−0.3958`** ($p=.008$) |
| `sky_warm_frac` | **0.24** | 0.02 | 0.00 | `+0.0108` ($d_z=+0.57$, $p=.219$) | `−0.0028` ($p=.219$) | `−0.0035` ($p=.031$) |
| `sky_warm_cool_contrast` | **0.37** | 0.01 | 0.00 | `+1.5660` ($d_z=+0.80$, $p=.008$) | `+0.1709` ($p=1.00$) | `−0.3861` ($p=.289$) |
| `clip_twilight_minus_day` | **0.40** | 0.03 | 0.00 | `+0.0082` ($d_z=+0.84$, $p=.070$) | `−0.0022` ($d_z=-1.05$, $p=.289$) | `−0.0012` ($p=.727$) |
| `clip_natural_minus_artificial` | **0.40** | 0.01 | 0.00 | `+0.0018` ($d_z=+0.88$, $p=.070$) | `−0.0003` ($p=.289$) | `−0.0003` ($p=1.00$) |

**Kết luận Factorial:** Phương sai nội bộ (within-source) của hầu hết các chỉ số Twilight và Preservation bị chi phối áp đảo bởi **CFG ($\eta^2 = 0.24\text{–}0.41$)**. Spatial ControlNet chỉ chi phối mạnh trên `sky_b_mean` ($\eta^2 = 0.62$, và tăng lên `0.79` khi loại `C01/C04`) — **theo chiều âm (làm lạnh trời)**. Tương tác `CFG × Spatial` rất nhỏ về phương sai ($\eta^2 \le 0.02$), nhưng nhất quán chiều âm trên `sky_b_mean` (`−0.396`, $p = 0.008$) và `sky_warm_frac` (`−0.0035`, $p = 0.031$) vì khi CFG cao tạo nhiều ánh ấm hơn thì việc tắt ControlNet sky xóa mất nhiều sắc ấm hơn.

### 4.4. Chẩn đoán ControlNet Residual & Noise Delta (`controlnet-diagnostics.csv`)

| Nhóm biến thể (`Sky-editable`) | $E_{\text{sky}}^{\text{pre}}$ | $E_{\text{sky}}^{\text{post}}$ | $E_{\text{sky}}^{\text{post}}$ (`mid`) | $E_{\text{non-sky}}^{\text{pre}}$ | $E_{\text{non-sky}}^{\text{post}}$ | $\operatorname{RMS}(\varepsilon_{\text{cond}} - \varepsilon_{\text{uncond}})$ (sky) |
|---|---:|---:|---:|---:|---:|---:|
| `R8.1 / R8.6` (Full CN `0.90/0.90`, $n=24$) | `0.666` | `0.666` | `1.870` | `0.901` | `0.901` | `0.0063 / 0.0062` |
| `R8.2 / R8.4 / R8.7` (Spatial $\rho=0.5$, $n=24$) | `0.666` | `0.390` | `1.125` | `0.901` | `0.891` | `0.0062 / 0.0062 / 0.0061` |
| `R8.3 / R8.5 / R8.8` (Spatial $\rho=0.0$, $n=24$) | `0.666` | `0.181` | `0.563` | `0.901` | `0.884` | `0.0063 / 0.0062 / 0.0061` |
| `R8.9` (Global CN `0.45/0.45`, $n=24$) | `0.333` | `0.333` | `0.935` | `0.450` | `0.450` | `0.0062` |

*(Ghi chú: `R8.0` chỉ có $n = 3$ lượt smoke có diagnostic do 30 lượt full tái sử dụng cache `R7.2`; giá trị `R8.1/R8.6` đại diện đầy đủ cho 24/24 lượt `Sky-editable` ở $\rho = 1.0$.)*

---

## 5. Biểu đồ phân tích

### 5.1. Heatmap `CFG × Sky Depth` trên các chỉ số chính

![Heatmap CFG x Sky Depth](figures/heatmap_cfg_x_spatial.png)

### 5.2. Interaction Plots (`CFG × Spatial ControlNet` và đối chứng `R8.9`)

![Interaction Plots](figures/interaction_plots.png)

### 5.3. Pareto Trade-off giữa Twilight Adherence và Geographic Preservation

![Pareto Trade-off](figures/pareto_tradeoff.png)

### 5.4. ControlNet Residual RMS theo Block, Timestep và Noise Delta

![ControlNet Diagnostics](figures/controlnet_diagnostics.png)

### 5.5. Độ ổn định theo Seed trên từng nguồn `C01–C10`

![Seed Robustness](figures/seed_robustness_c01_c10.png)

---

## 6. Đánh giá trực quan (Agent Visual Review — 300/300 đầu ra)

> **Lưu ý phương pháp:** Đây là **agent visual review** kiểm tra trực tiếp đủ 10 ảnh 1:1 highlight và 10 board 30 ảnh (`300` đầu ra logic / `264` ảnh duy nhất), **không** phải đánh giá độc lập của người chấm (independent human evaluation). Chi tiết từng slot nằm tại [`visual-review.csv`](visual-review.csv).

### 6.1. Bảng tổng hợp 10 slot (`C01–C10`) & Liên kết Highlight / Full Board

| Slot | Nguồn (Nhóm) | $M_{\text{sky}}$ | Strength (Steps) | `R8.0` Twi−D / DINO | `R8.6` Twi−D / DINO | `R8.5` Twi−D / $b^*$ | Nhận xét chính (Agent Visual Review) | Highlight 1:1 | Board 30 ảnh |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| **`C01`** | Curacao (Tail) | 43.1% | `0.733` (39) | `+0.0182` / `0.974` | **`+0.0227`** / `0.972` | `+0.0162` / `−4.55` | `R8.6` tạo viền mây vàng hoàng hôn đẹp nhất cả 3 seed, lá cọ/cột đèn sắc nét; $\rho=0$ làm lạnh mây. | [Highlight](highlights/C01_highlight.jpg) | [Board](boards/C01.jpg) |
| `C02` | Serbia (Med) | 19.5% | `0.800` (39) | `−0.0279` / `0.993` | `−0.0274` / `0.992` | `−0.0295` / `−8.30` | Trời xanh quang hạn chế ánh vàng; `R8.6` cải thiện nhẹ mây trên `s1/s2`, $\rho=0$ làm lạnh xanh đậm. | [Highlight](highlights/C02_highlight.jpg) | [Board](boards/C02.jpg) |
| `C03` | Lebanon (Tail) | 0.0% | `NA` (17) | `−0.0149` / `0.993` | `−0.0148` / `0.993` | `−0.0149` / `−3.06` | **No-sky negative control:** cả 30 ảnh gần như không phân biệt được; gạch đá/xe nguyên vẹn. | [Highlight](highlights/C03_highlight.jpg) | [Board](boards/C03.jpg) |
| **`C04`** | Albania (Med) | 18.8% | `0.800` (39) | `−0.0064` / `0.981` | **`+0.0028`** / `0.969` | `−0.0122` / `−0.63` | **Cải thiện CFG mạnh nhất:** `R8.6` tạo ánh vàng-đào rất chân thực trên dãy núi cả 3 seed; rặng thông sắc nét. | [Highlight](highlights/C04_highlight.jpg) | [Board](boards/C04.jpg) |
| **`C05`** | N. Mariana (Tail) | 25.6% | **`0.464` (23)** | `−0.0137` / `0.977` | `−0.0090` / `0.975` | `−0.0185` / `−0.90` | **Xác nhận bottleneck strength:** tắt sky CN ($\rho=0$) vẫn giữ mây ban ngày; `R8.6` chỉ tăng nhẹ tương phản. | [Highlight](highlights/C05_highlight.jpg) | [Board](boards/C05.jpg) |
| `C06` | Puerto Rico (Med) | 0.0% | `NA` (17) | `−0.0221` / `0.995` | `−0.0225` / `0.995` | `−0.0221` / `NA` | **No-sky negative control:** cả 30 ảnh giống nhau, vạch đường và tán cây nguyên vẹn. | [Highlight](highlights/C06_highlight.jpg) | [Board](boards/C06.jpg) |
| **`C07`** | Dominican (Tail) | 28.0% | `0.743` (39) | `−0.0254` / `0.986` | `−0.0254` / `0.985` | `−0.0256` / `−7.99` | Dây điện chéo sắc nét trên cả 10 biến thể ở 1:1 (không phát sinh halo mới); $\rho=0$ làm trời lạnh hơn. | [Highlight](highlights/C07_highlight.jpg) | [Board](boards/C07.jpg) |
| **`C08`** | Egypt (Med) | 26.9% | `0.768` (39) | `−0.0467` / `0.994` | `−0.0465` / `0.994` | `−0.0470` / `−4.31` | **Failure case kéo dài:** trời mù sa mạc không tạo mây ở mọi biến thể; $\rho=0$ hơi làm lộ ranh Keep bên phải. | [Highlight](highlights/C08_highlight.jpg) | [Board](boards/C08.jpg) |
| **`C09`** | Isle of Man (Tail) | 33.6% | `0.776` (39) | `−0.0193` / `0.978` | **`−0.0049`** / `0.970` | `−0.0227` / `−2.36` | **Bước nhảy lớn ở `R8.6` (3/3 seed)** biến trời trắng xóa thành mây hoàng hôn vàng-đào; lưu ý đèn ảo kế thừa trên `s0` sáng bóng hơn nhẹ ở `CFG=10` (`s1/s2` sạch). | [Highlight](highlights/C09_highlight.jpg) | [Board](boards/C09.jpg) |
| `C10` | Laos (Med) | 8.6% | `0.675` (33) | `−0.0347` / `0.996` | `−0.0346` / `0.996` | `−0.0342` / `−5.95` | Góc trời 8.6% sạch, không lem vào mặt kính/tán cây; $\rho=0$ làm lạnh góc trời. | [Highlight](highlights/C10_highlight.jpg) | [Board](boards/C10.jpg) |

### 6.2. Ảnh Highlight 1:1 tiêu biểu (Original X, T, R4.2, R8.0, R8.1, R8.4, R8.5, R8.6, R8.8, R8.9)

#### `C01` (Curacao) — Thành công nổi bật nhất của `R8.6` (`CFG=10`, Full CN) vs làm lạnh của Spatial CN (`R8.4/R8.5/R8.8`)
![C01 Highlight](highlights/C01_highlight.jpg)

#### `C04` (Albania) — Phản hồi CFG mạnh trên mây núi nhiều lớp, rặng thông giữ sắc nét 1:1
![C04 Highlight](highlights/C04_highlight.jpg)

#### `C09` (Isle of Man) — Biến đổi ấn tượng từ trời trắng xóa sang hoàng hôn, kèm nhận xét trung thực về đèn ảo kế thừa trên Seed 0 (`s1/s2` sạch)
![C09 Highlight](highlights/C09_highlight.jpg)

#### `C05` (Northern Mariana Islands) — Bằng chứng trực quan của bottleneck Denoising Strength (23 bước)
![C05 Highlight](highlights/C05_highlight.jpg)

#### `C07` (Dominican Republic) — Toàn vẹn biên dây điện chéo ở 1:1 trên cả 10 biến thể
![C07 Highlight](highlights/C07_highlight.jpg)

#### `C08` (Egypt) — Failure case trời mù sa mạc & ranh giới Keep kế thừa ở `x = 2/3W`
![C08 Highlight](highlights/C08_highlight.jpg)

---

## 7. Trả lời trực tiếp 9 câu hỏi nghiên cứu

> Mỗi câu trả lời tách bạch **Quan sát (Observation)**, **Giải thích cơ chế / Giả thuyết (Mechanism/Hypothesis)** và **Kết luận có bằng chứng (Evidenced Conclusion)**.

1. **CFG tăng/giảm có cải thiện Twilight fidelity không?**
   - *Quan sát:* Trên `Sky-editable (n=8)`, tăng CFG `4 → 7 → 10` (`R8.1 → R8.0 → R8.6`) cải thiện đơn điệu `CLIP Twi−Day` (`−0.0240 → −0.0195 → −0.0153`, **8/8 thắng**, $p=0.0078$), `Warm–Cool Contrast` (`6.74 → 7.51 → 8.51`, **8/8 thắng**), `Sky Warm Frac` (`0.0018 → 0.0070 → 0.0147`, 6/8 thắng, $p=0.0312$), `Sky–FG ΔE` (`22.21 → 21.46 → 20.71`) và `CLIP Nat−Art` (`+0.0093 → +0.0114`), với **0% oversaturation**. Hạ CFG xuống 4 làm phẳng và làm nguội cảnh hoàng hôn.
   - *Kết luận có bằng chứng:* **Có.** Tăng CFG từ `7` lên `10` cải thiện rõ rệt Twilight fidelity mà không gây quá bão hòa màu cam, nhưng đi kèm mức giảm `DINOv3` nhẹ (`−0.0032`).

2. **Spatial ControlNet có thực sự giúp tái cấu trúc mây không?**
   - *Quan sát:* Giảm $\rho = 1.0 \to 0.5 \to 0.0$ làm `sky b*` giảm mạnh trên **8/8 nguồn** (`−2.95 → −3.68 → −4.37` ở `CFG=7`, $p=0.0078$), `sky_cool_frac` tăng từ `32.0%` lên `41.9%`, `CLIP Twi−Day` giảm (`−0.0195 → −0.0217`), và trực quan cho thấy mây phẳng/lạnh hơn thay vì đẹp hơn.
   - *Kết luận có bằng chứng:* **Không.** Giả thuyết H2 bị bác bỏ ở mọi mức CFG (`4, 7, 10`).

3. **Depth residual trên sky có đủ lớn để ảnh hưởng generation không?**
   - *Quan sát:* Tại scale `0.90`, `pre_sky_cond` trung bình 13 block là **`0.666`** (đỉnh **`1.870`** ở `mid` block) — tương đương **74%** cường độ trên `non-sky` (`0.901`, đỉnh `2.820`). Điều chế $\rho=0.5$ và $\rho=0.0$ giảm `post_sky_cond` xuống `0.390` và `0.181` trong khi giữ `post_nonsky_cond` gần nguyên (`0.891` và `0.884`).
   - *Giải thích cơ chế:* Residual trên sky rất lớn và mang tín hiệu **hình học chân trời–thiên đỉnh**; tắt nó làm mô hình mất điểm tựa không gian để đặt ánh sáng ấm sát đường chân trời.
   - *Kết luận có bằng chứng:* **Có — rất đủ lớn**, nhưng tác động của nó trong ControlNet Depth là **có ích** cho bố cục hoàng hôn thay vì cản trở.

4. **Có interaction đáng kể giữa CFG và Spatial ControlNet không?**
   - *Quan sát:* Trong phân tích factorial 3×3, $\eta^2_{\text{interaction}} \le 0.02$ trên mọi chỉ số chính. Riêng `sky_b_mean` (`−0.396`, $p=0.0078$) và `sky_warm_frac` (`−0.0035`, $p=0.0312$) có tương tác âm nhỏ nhưng nhất quán dấu.
   - *Kết luận có bằng chứng:* **Không có tương tác đảo chiều hay cộng hưởng tích cực.** Tương tác rất nhỏ và chỉ phản ánh việc tắt ControlNet sky xóa mất nhiều sắc ấm hơn khi CFG cao tạo nhiều sắc ấm hơn.

5. **`R8.4` (Spatial `0.45/0.90`) có ưu thế độc lập so với `R8.9` (Global `0.45/0.45`) không?**
   - *Quan sát:* `R8.4` nhỉnh nhẹ `R8.9` về `CLIP Twi−Day` (`+0.0012`, 6/8 thắng, $p=0.2891$) và `sky b*` (`+0.139`, $p=0.7266$), ngang nhau về `Depth` (`+0.0001`), nhưng `R8.9` lại giữ `DINOv3` hơi cao hơn (`−0.0009`, 1/8 thắng, $p=0.0703$) do ít biến đổi ảnh hơn (`LPIPS_X 0.1455` vs `0.1471`).
   - *Kết luận có bằng chứng:* **Không có ưu thế đáng kể về mặt thực dụng**, và quan trọng hơn là **cả hai đều kém `R8.0 (0.90/0.90)`** về Twilight.

6. **`C05` bị hạn chế bởi conditioning hay vẫn có dấu hiệu bottleneck từ denoising strength?**
   - *Quan sát:* Trên `C05` (`sky_strength_mean = 0.464`, 23 active steps), giảm sky ControlNet (`R8.4/R8.5`) không mở khóa cấu trúc mây mới mà còn làm giảm `CLIP Twi−Day` (`−0.0137 → −0.0168 / −0.0185`) và làm lạnh bầu trời (`b* −0.32 → −0.90`). Tăng CFG lên 10 (`R8.6`) chỉ nâng `CLIP Twi−Day` lên `−0.0090` với `sky_warm_frac = 0.0000`, mây cumulus ban ngày vẫn giữ hình dáng cũ.
   - *Kết luận có bằng chứng:* **Bằng chứng khẳng định `C05` chủ yếu bị nghẽn bởi denoising strength thấp (23 bước)**, không phải do ControlNet Depth kìm chặt.

7. **Cải thiện có ổn định ngoài `C01`/`C04` và qua nhiều seed không?**
   - *Quan sát:* Khi loại cả `C01` và `C04` (`n = 6`), `R8.6 − R8.0` vẫn cải thiện **`6/6` nguồn** trên `CLIP Twi−Day` (`+0.0033`, $p=0.0312$) và `Warm–Cool Contrast` (`+0.888`, $p=0.0312$), đặc biệt tạo bước nhảy lớn trên **`C09` ở cả 3/3 seed** (`−0.0193 → −0.0049`, $b^*: -0.28 \to +0.73$). Độ biến thiên giữa 3 seed của `R8.6` nhỏ và giữ đúng thứ hạng vượt `R8.0` trên các ca đáp ứng (`C01`, `C04`, `C09`, `C05`). Tuy nhiên trên các ảnh không có mây/mù sa mạc/trời quá nhỏ (`C02`, `C07`, `C08`, `C10`), thay đổi trực quan rất nhỏ.
   - *Kết luận có bằng chứng:* **Cải thiện của `R8.6` ổn định qua cả 3 seed và mở rộng rõ ra `C09` ngoài `C01/C04`**, nhưng vẫn phụ thuộc mạnh vào diện tích bầu trời và cấu trúc mây/độ sáng nguồn; chưa thể suy rộng thống kê từ 10 ảnh exploratory.

8. **Có đánh đổi về geographic preservation, diversity hoặc artifact không?**
   - *Quan sát:* `R8.6` giảm `DINOv3 cosine` trung bình `−0.0032` (`0.9848 → 0.9816`, lớn nhất ở `C04 −0.0117` và `C09 −0.0075` do mây trời thay đổi mạnh), trong khi `Depth` (`−0.0002`), `Non-sky MAE` (`0.0023`), `Boundary MAE` (`0.0004`), `Keep` (`0`), `UI` (`0`) đều bảo toàn tuyệt đối; không phát sinh hallucination địa lý mới trên tiền cảnh, đường hay dây điện. Nhược điểm trực quan duy nhất phát hiện được ở 1:1 là đèn đường ảo kế thừa từ baseline trên `C09 s0` có quầng bóng sáng hơn nhẹ ở `CFG=10` (không xảy ra trên `s1/s2`), và ở $\rho=0$ (`R8.5/R8.8`) việc làm lạnh bầu trời hơi làm nổi rõ ranh giới Keep kế thừa trên `C08`.
   - *Kết luận có bằng chứng:* **Đánh đổi nhẹ ở `DINOv3` (`−0.0032`) và khuếch đại nhẹ artifact kế thừa ở `C09 s0`**, còn toàn bộ bảo toàn hình học/tiền cảnh và Keep/UI giữ nguyên vẹn.

9. **Có tối đa một candidate đủ cơ sở để kiểm chứng ngoài mẫu không?**
   - *Kết luận có bằng chứng:* **Có — tối đa 1 ứng viên duy nhất: `R8.6` (`R7.2` Sunset Transition prompt + `CFG = 10.0` + ControlNet Depth đầy đủ `0.90 / 0.90`, KHÔNG bật Spatial ControlNet).**
   - *Khuyến nghị bước tiếp theo (chờ review):*
     1. **Loại bỏ** nhánh Spatial ControlNet Sky Reduction khỏi danh sách ứng viên tích hợp (bị bác bỏ rõ ràng cả về định lượng, trực quan lẫn cơ chế residual).
     2. Giữ **`R4.2`** làm baseline chính thức; nếu quyết định chạy xác nhận ngoài mẫu trên tập Train độc lập (chưa làm trong đợt này) hoặc trong official pilot điều kiện `C`, chỉ cần đối chiếu gọn **`R4.2` vs `R7.2 (CFG=7)` vs `R8.6 (CFG=10)`** (có thể thêm điểm giữa `CFG=8.5` trong pilot để kiểm tra độ cong trade-off `DINOv3` / ánh sáng `C09 s0`).
