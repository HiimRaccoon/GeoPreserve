# GeoCERA — Phase 5 Generation Refinement Round 12.4
## End-to-End Generation Impact Check (`G0–G4`), Global Illumination (`S_L = 0`) Diagnostic & Executive Summary (R11.10.1–R12.4)

> **Trạng thái:** Hoàn tất thực nghiệm GPU trên UIT (`40/40` slot Dev-40 × 5 biến thể = `200` cấu hình logic), hoàn tất đánh giá thị giác trực tiếp đủ **`40/40`** ảnh nguồn theo 11 tiêu chí, kiểm thử chức năng trình duyệt thực tế cho gallery tương tác offline (`0` lỗi console, `0` ảnh hỏng), **CHƯA tích hợp production core, CHƯA thay đổi R4.2 Stage 3 (`S_L = 0`), CHƯA đụng `1,123` nguồn Train chưa thấy, CHƯA chạy classifier hay R13 — DỪNG TẠI ĐÂY ĐỂ NGƯỜI DÙNG VÀ CODEX REVIEW.**

- **Nhánh Git:** `geocera/phases-1-3`
- **Commit đăng ký trước (Pre-registration):** `7f449c8d` ([round12_4_experimental.json](../../configs/round12_4_experimental.json))
- **Tập thực nghiệm:** Đúng `40` slot B3 đã khóa trong [sample.jsonl](../phase5-qualitative-b3/sample.jsonl) (`A01–A10`, `B01–B10`, `C01–C10`, `D01–D10`; `20` Tail / `20` Medium)
- **Gallery tương tác offline (3 bảng A/B/C + slider so sánh + zoom 1536×662):** [index.html](index.html)
- **Bảng đánh giá thị giác 40/40 ảnh nguồn (tiếng Việt, đủ 11 tiêu chí):** [visual-review-40.csv](visual-review-40.csv)
- **Dữ liệu định lượng gốc:** [per-slot-generation-metrics.csv](per-slot-generation-metrics.csv) · [per-condition-summary.csv](per-condition-summary.csv) · [paired-generation-deltas.csv](paired-generation-deltas.csv) · [global-illumination-sl0-diagnostic.csv](global-illumination-sl0-diagnostic.csv) · [round12-4-summary.json](round12-4-summary.json) · [gpu-accounting.csv](gpu-accounting.csv)

---

## 1. Ma trận thực nghiệm `G0–G4` và các bất biến khóa cứng

Namespace `G0–G4` chỉ có hiệu lực trong Round 12.4. Toàn bộ **Stage 3 của R4.2** được khóa nguyên vẹn `100%` (model lock SD1.5 Inpainting + ControlNet Depth, DPM-Solver++ `50` steps, prompt/negative prompt G1, CFG, Depth scale, Exposure gain, Bounded Adaptive Strength `[0.45, 0.80]` cho Sky, `[0, 0.35]` cho Road, `[0, 0.30]` cho Sidewalk, `S_L = 0`, Neumann smoothing `600/160`, feather `24 px`, seed từng slot và độ phân giải gốc `1536×662`).

| Biến thể | Stage 1 Baseline | Stage 2 XAI Controls | Sky Consistency (R12.2) | Road Consistency (R12.3) | Stage 3 Generation |
|---|---|---:|---|---|---|
| **G0** | `B_original` (Production R4.2) | `8` (gốc) | OFF | OFF | R4.2 khóa cứng |
| **G1** | **`I6_noWF`** (khóa từ R11.11) | `32` (P2 CRN) | OFF | OFF | R4.2 khóa cứng |
| **G2** | `I6_noWF` | `32` | **`S2`** (`wmed_guard`, `tau_strong=1.5`) | OFF | R4.2 khóa cứng |
| **G3** | `I6_noWF` | `32` | OFF | **`R2`** (`u_q75`, `tau_strong=1.25`) | R4.2 khóa cứng |
| **G4** | `I6_noWF` | `32` | **`S2`** | **`R2`** | R4.2 khóa cứng |

### Xác minh bất biến & Parity (`round12-4-summary.json`)
- **Parity `G0` với Production Core R4.2:** **`40 / 40` (`100.0%` bit-exact SHA-256)** khớp hoàn toàn đầu ra R4.2 chính thức đã công bố.
- **Bảo toàn Hard Keep:** `max_keep_pixel_error = 0.0` trên toàn bộ `200 / 200` cặp `(slot, variant)`.
- **Bảo toàn UI:** `all_ui_exact = true` (`200 / 200` nguyên byte).
- **Eligibility & Routing trung thực (không cưỡng ép diffusion cho slot Exposure-Only):**
  - `G0`: `40 / 40` chạy diffusion (kể cả `B03` trong nhà vì chưa có S3 eligibility).
  - `G1` & `G3`: `38 / 40` eligible — loại trung thực `B03` (cảnh bảo tàng trong nhà, chặn bởi S3 routing-only) và `B07` (`min_inpaint_fraction < 5%` sau khi `I6_noWF` chuyển đường sang Light/Keep).
  - `G2` & `G4`: `37 / 40` eligible — ngoài `B03`, `B07`, **`S2` hạ cấp bầu trời `A10` (Mongolia) từ `R (35.96%) -> L (0%)`** vì evidence XAI bầu trời/đường chân trời vượt ngưỡng `tau_light`, khiến `A10` chuyển thành `Exposure-Only` trung thực (`active_steps = 0`).
  - Do đó, toàn bộ báo cáo định lượng tách bạch rõ hai tập: **`Full_Locked_40` (`n = 40`)** và **`Paired_Common_Eligible` (`n = 37`, loại `A10, B03, B07`)**.
- **Số slot thay đổi thực tế so với `G1` theo pixel hash:** `G2 != G1` trên `19 / 40` slot; `G3 != G1` trên `8 / 40` slot (`B05, C01, C03, C05, C10, D02, D05, D09`); `G4 != G1` trên **`23 / 40`** slot.

---

## 2. Kết quả định lượng toàn cục (`G0–G4`)

![Round 12.4 Generation Metrics](figures/fig01_r12_4_generation_metrics.png)

### 2.1. Tập `Paired_Common_Eligible` (`n = 37`) và `Full_Locked_40` (`n = 40`)

| Cohort | Variant | `n` | LPIPS `Orig–Syn` | LPIPS `T–Syn` | Sky LPIPS vs `T` | Road LPIPS vs `T` | DINOv3 Cos | Depth Cons. | Artificial Grid (px) | Sky Grid (px) | Road Grid (px) | Keep Err | Global `E%` (`L%` / `R%`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Eligible-37** | **G0** | 37 | 0.1179 ± 0.0841 | 0.0252 ± 0.0237 | 0.0416 | 0.0103 | 0.9878 ± 0.0089 | 0.9957 ± 0.0031 | 171.8 | 116.1 | 1.1 | 0.0 | 45.4% (23.2 / 22.2) |
| **Eligible-37** | **G1** | 37 | 0.1232 ± 0.0799 | 0.0295 ± 0.0201 | 0.0445 | 0.0159 | 0.9867 ± 0.0092 | 0.9950 ± 0.0037 | 179.4 | 115.5 | 39.8 | 0.0 | 59.7% (34.4 / 25.3) |
| **Eligible-37** | **G2 (+S2)** | 37 | 0.1284 ± 0.0798 | 0.0355 ± 0.0289 | 0.0525 | 0.0159 | 0.9826 ± 0.0193 | 0.9947 ± 0.0037 | 80.4 | 16.6 | 39.8 | 0.0 | 59.9% (33.7 / 26.2) |
| **Eligible-37** | **G3 (+R2)** | 37 | 0.1231 ± 0.0801 | 0.0294 ± 0.0203 | 0.0446 | 0.0158 | 0.9866 ± 0.0094 | 0.9949 ± 0.0037 | 139.6 | 115.5 | **0.0** | 0.0 | 59.6% (34.0 / 25.6) |
| **Eligible-37** | **G4 (+S2+R2)** | 37 | 0.1283 ± 0.0800 | 0.0354 ± 0.0291 | **0.0526** | 0.0158 | 0.9825 ± 0.0194 | 0.9947 ± 0.0037 | **40.7** | **16.6** | **0.0** | **0.0** | 59.8% (33.3 / 26.5) |
| **Full-40** | **G0** | 40 | 0.1116 ± 0.0839 | 0.0242 ± 0.0230 | 0.0391 | 0.0116 | 0.9884 ± 0.0088 | 0.9958 ± 0.0030 | 185.0 | — | — | 0.0 | 44.5% (23.0 / 21.5) |
| **Full-40** | **G1** | 40 | 0.1159 ± 0.0811 | 0.0277 ± 0.0204 | 0.0417 | 0.0154 | 0.9875 ± 0.0094 | 0.9952 ± 0.0037 | 171.4 | — | — | 0.0 | 58.9% (34.8 / 24.2) |
| **Full-40** | **G4 (+S2+R2)** | 40 | 0.1202 ± 0.0821 | 0.0328 ± 0.0295 | 0.0485 | 0.0153 | 0.9837 ± 0.0191 | 0.9950 ± 0.0037 | **56.4** | — | — | **0.0** | 58.6% (33.8 / 24.8) |

### 2.2. Paired Deltas & 95% Source-Clustered Bootstrap CI (`paired-generation-deltas.csv`)

| So sánh (Cohort) | `Δ Artificial Grid (px)` | `Δ LPIPS T–Syn` | `Δ Sky LPIPS vs T` | `Δ Road LPIPS vs T` | `Δ DINOv3 Cos` | `Δ Depth Cons.` | `Δ Road Texture Ratio` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`G1 − G0` (Eligible-37)** | `+7.5 [-95.5, +116.9]` | `+0.0043 [-0.0017, +0.0092]` | `+0.0029 [-0.0039, +0.0084]` | **`+0.0056 [+0.0022, +0.0096]`** | `-0.0011 [-0.0027, +0.0010]` | `-0.0007 [-0.0013, -0.0003]` | `-0.0141 [-0.0204, -0.0084]` |
| **`G2 − G1` (Eligible-37, Sky S2)** | **`-98.9 [-201.1, -15.4]`** | **`+0.0060 [+0.0014, +0.0122]`** | **`+0.0080 [+0.0020, +0.0156]`** | `0.0000 [0.0000, +0.0001]` | `-0.0041 [-0.0096, -0.0007]` | `-0.0002 [-0.0004, -0.0001]` | `0.0000 [-0.0002, +0.0001]` |
| **`G3 − G1` (Eligible-37, Road R2)** | `-39.8 [-118.2, 0.0]` *(100% Road)* | `-0.0001 [-0.0005, +0.0003]` | `+0.0001 [-0.0001, +0.0003]` | `-0.0001 [-0.0004, +0.0002]` | `-0.0001 [-0.0002, +0.0001]` | `0.0000 [-0.0001, 0.0000]` | `-0.0008 [-0.0019, 0.0000]` |
| **`G4 − G1` (Eligible-37, S2+R2)** | **`-138.7 [-267.3, -37.0]` (`-77.3%`)** | **`+0.0059 [+0.0012, +0.0121]`** | **`+0.0081 [+0.0021, +0.0157]`** | `-0.0001 [-0.0004, +0.0002]` | `-0.0042 [-0.0096, -0.0008]` | `-0.0003 [-0.0005, -0.0001]` | `-0.0008 [-0.0020, -0.0001]` |
| **`G4 − G0` (Eligible-37, Total)** | **`-131.2 [-247.4, -36.2]` (`-76.3%`)** | **`+0.0102 [+0.0052, +0.0162]`** | **`+0.0110 [+0.0052, +0.0182]`** | **`+0.0055 [+0.0021, +0.0095]`** | `-0.0053 [-0.0107, -0.0018]` | `-0.0010 [-0.0016, -0.0005]` | `-0.0149 [-0.0215, -0.0089]` |
| **`G4 − G1` (Full-40)** | **`-115.0 [-237.2, -14.3]` (`-67.1%`)** | **`+0.0050 [+0.0004, +0.0110]`** | **`+0.0068 [+0.0010, +0.0142]`** | `-0.0001 [-0.0004, +0.0002]` | `-0.0038 [-0.0089, -0.0006]` | `-0.0002 [-0.0004, +0.0001]` | `-0.0008 [-0.0019, -0.0001]` |

> **Cảnh báo thống kê quan trọng về DINOv3:** Trong mức giảm trung bình `ΔDINOv3 (G4 − G1) = -0.0038` trên `40` slot, **duy nhất một ngoại lệ là `D10` (`Ecuador`, `0.9689 -> 0.8839`, `-0.0850`) đã chiếm tới `56%` tổng sụt giảm DINOv3 của cả 40 ảnh!** Nguyên nhân đã xác định trực quan là SD1.5 ảo giác một đỉnh núi đá trong đám mây góc phải khi `S2` mở thêm `+3.18 pp` `sky_R`. Ba ảnh tiếp theo giảm DINOv3 nhẹ (`C09: -0.0265`, `A05: -0.0163`, `A02: -0.0130`) đều là biến đổi mây overcast/twilight mong muốn chứ không mất cấu trúc địa lý.

### 2.3. Phân tầng theo điều kiện thời tiết `A/B/C/D` và `Tail vs Medium` (`Eligible-37`)

| Nhóm / Điều kiện | `n` | `Art. Grid G0 -> G1 -> G4 (px)` | `LPIPS T–Syn G0 -> G1 -> G4` | `Sky LPIPS vs T G0 -> G4` | `Road LPIPS vs T G0 -> G4` | `DINOv3 G0 -> G4` |
|---|---:|---:|---:|---:|---:|---:|
| **A — Overcast** | 9 | `418.1 -> 240.2 -> 81.3` (`-80.5%` vs G0) | `0.0242 -> 0.0334 -> 0.0444` | `0.0385 -> 0.0640` | `0.0005 -> 0.0004` | `0.9904 -> 0.9849` |
| **B — Light Rain** | 8 | `127.8 -> 142.6 -> 0.0` (**`-100.0%`**) | `0.0140 -> 0.0260 -> 0.0290` | `0.0139 -> 0.0236` | `0.0251 -> 0.0399` | `0.9934 -> 0.9906` |
| **C — Twilight** | 10 | `44.3 -> 268.2 -> 16.0` (`-94.0%` vs G1) | `0.0350 -> 0.0297 -> 0.0380` | `0.0428 -> 0.0492` | `0.0096 -> 0.0144` | `0.9874 -> 0.9859` |
| **D — Night** | 10 | `113.0 -> 65.2 -> 61.3` (`-45.8%` vs G0) | `0.0253 -> 0.0285 -> 0.0298` | `0.0626 -> 0.0660` | `0.0064 -> 0.0095` | `0.9812 -> 0.9704` *(D10)* |
| **Tail** | 18 | `234.3 -> 313.2 -> 74.7` (`-76.1%` vs G1) | `0.0368 -> 0.0361 -> 0.0454` | `0.0602 -> 0.0706` | `0.0087 -> 0.0118` | `0.9857 -> 0.9838` |
| **Medium** | 19 | `112.7 -> 52.6 -> 8.4` (`-84.0%` vs G1) | `0.0142 -> 0.0232 -> 0.0260` | `0.0230 -> 0.0346` | `0.0117 -> 0.0194` | `0.9897 -> 0.9812` *(D10)* |

### 2.4. Kiểm toán điểm bảo vệ trọng yếu `Dev-800` (`167` điểm critical trên Dev-40)
- `G0` (`B_original`): `135 / 167` Keep (`80.84%`), `26 / 167` Inpaint (`15.57%`).
- `G1` (`I6_noWF`) & `G2` (`+S2`): `118 / 167` Keep (`70.66%`), `26 / 167` Inpaint (`15.57%`) — sụt giảm Keep so với `G0` là `Keep -> Light` (`+17` điểm, **không tăng tổng `Inpaint`**), nhưng cá biệt ở `C06` (`0 -> 2` vạch `"X"` bị lọt vào `R`) và `D05` (`0 -> 2` điểm đường lọt vào `R`), bù trừ bởi cứu `C05` (`4 -> 1`) và `D08` (`3 -> 0`).
- **`G3` (`+R2`) & `G4` (`+S2+R2`):** **`123 / 167` Keep (`73.65%`, cứu lại `+5` điểm trên `B07` từ `Light -> Keep`), `26 / 167` Inpaint (`15.57%`, `0` hồi quy `K -> R` từ cả `S2` lẫn `R2`)!**

---

## 3. Phân rã nguyên nhân 5 nhánh (`A–E`) cho Spatial Artifacts

Đo cùng vị trí hình học của biên lưới trên `37` ảnh common-eligible:

| Giai đoạn / Nhánh phân rã | Đại lượng đo | `G0` | `G1` | `G2 (+S2)` | `G3 (+R2)` | `G4 (+S2+R2)` | Diễn giải thực nghiệm |
|---|---|---:|---:|---:|---:|---:|---|
| **A. Ảnh nguồn** | `bnd_jump_orig` | 0.0402 | 0.0402 | 0.0402 | 0.0402 | 0.0402 | Bước nhảy cường độ tự nhiên sẵn có tại vị trí lưới |
| **B. Segmentation + C. Stage 2 Permission** | `artificial_grid_px` (`Sky` / `Road`) | `171.8` (`116.1`/`1.1`) | `179.4` (`115.5`/`39.8`) | `80.4` (`16.6`/`39.8`) | `139.6` (`115.5`/`0.0`) | **`40.7` (`16.6`/`0.0`)** | `S2` xóa **`85.7%`** đường cắt lưới Sky (`A02, A05, B09, C08, C09 -> 0 px`); `R2` xóa **`100.0%`** đường cắt lưới Road (`C03: 1432->0`, `D02: 39->0`). Phần còn lại (`40.7 px`) gồm `D07` (`613 px` Sky có evidence mạnh `u >= 1.5` được `S2` cố tình bảo vệ) và lưới Building/Veg ngoài phạm vi (`A07: 732 px`, `C10: 160 px`). |
| **D. Diffusion Proposal** | `bnd_jump_prop` | 0.0279 | 0.0285 | 0.0291 | 0.0285 | 0.0291 | Proposal diffusion liên tục và còn mượt hơn ảnh `T` (`0.0296`) tại đường lưới — nhưng lại là nguồn sinh **ảo giác hình học** (`D10` núi đá, `A06` thanh ngang trên dây điện, `C09` bóng đèn cột, `D05` sừng đen góc mái) và **làm bẹt/xóa vạch đường** (`B02, B10, C07, D04`). |
| **E. Compositing & `S_L = 0`** | `bnd_excess_final_over_T` / `bnd_comp_delta` | `+0.0001` / `+0.0018` | `0.0000` / `+0.0010` | `+0.0008` / `+0.0013` | `-0.0001` / `+0.0010` | `+0.0007` / `+0.0012` | Feather `24 px` giữ đường ghép cực nhỏ (`< 0.001`), nhưng `R–K` quanh cột mảnh/tán cây (`C01, C04, C05, D08, D09`) vẫn còn vầng sáng mảnh (halo) do chênh lệch độ sáng trời–tiền cảnh. |

---

## 4. Chẩn đoán Global Illumination (`S_L = 0`) — CHỈ ĐO ĐẠC, CHƯA SỬA STAGE 3 (Section 10)

![Section 10 Global Illumination S_L=0 Diagnostic](figures/fig02_section10_global_illumination_sl0.png)

Đây là phát hiện mang tính bước ngoặt giải thích vì sao tăng `Editable Coverage` của `I6_noWF` chưa tự động mang lại độ chân thực ánh sáng tương xứng:

| Điều kiện (`G4` eligible) | `n` | Diện tích `Light` (`S_L=0`) | Diện tích `Inpaint` (`R`) | `Light MAE vs T` (`/255`) | `% px Light lệch >= 3/255` | `% px Light lệch >= 8/255` | `Shadow Spread F / T` | `Luma Drift (Sky–Light)` | `ColorTemp Drift (Sky–Light)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A — Overcast** | 9 | 30.12% | 25.69% | **1.82** | 9.73% | 0.118% | **97.5%** | `-0.0153` | `+0.0157` |
| **B — Light Rain** | 8 | 39.37% | 27.42% | **1.66** | 11.24% | 0.025% | **96.0%** | `-0.0029` | `+0.0068` |
| **C — Twilight** | 10 | 30.51% | 28.70% | **1.64** | 8.12% | 0.059% | **95.6%** | `-0.0130` | `+0.0073` |
| **D — Night** | 10 | 34.18% | 24.24% | **1.31** | 4.63% | **0.000%** | **94.8%** | `-0.0065` | `+0.0119` |
| **Tổng `G4` (37)** | **37** | **33.32%** *(+10.3 pp vs G0)* | **26.48%** | **1.60 / 255** *(max 2.21)* | **8.30%** | **0.049%** *(max 0.68%)* | **95.9%** | **`-0.0102`** *(vs `-0.0055` G0)* | **`+0.0107`** *(vs `+0.0094` G0)* |

**Bốn bằng chứng thực nghiệm rõ ràng:**
1. **`Light-Only` là vùng lớn nhất trong ảnh chỉnh sửa (`33.3% > 26.5%` của `Inpaint`), nhưng gần như "đứng yên" so với Exposure-Only `T`:** Trung bình sai khác tuyệt đối giữa `Final G4` và `T` trong toàn bộ vùng `Light` chỉ là **`1.60 / 255` (`0.63%`)**, và chỉ **`0.049%`** số pixel lệch `>= 8/255` — **đặc biệt trên toàn bộ `10/10` ảnh Night `D`, đúng `0.000%` pixel `Light` lệch `>= 8/255`!**
2. **Bóng nắng gắt ban ngày tồn tại gần như nguyên vẹn (`95.9%`):** `shadow_spread_ratio_light_F_over_T = 0.959` (`97.5%` ở Overcast `A` — thấy rất rõ ở `A02, A03, A07, A08, C08, C10, D06, D07, D09`).
3. **Bầu trời chuyển thời tiết càng tốt ở `G4`, độ lệch photometric giữa Sky và Light càng lộ rõ:** `|luma_drift_sky_vs_light|` tăng gần gấp đôi từ `0.0055` (`G0`) lên `0.0102` (`G4`), đạt đỉnh `-0.0575` (`C06`), `-0.0405` (`A05`), `-0.0388` (`C09`); `colortemp_drift` đạt `+0.0458` (`A02`) và `+0.0233` (`D08`).
4. **Hệ quả thị giác (`10/10` ảnh Night `D`):** Trời chuyển đêm nhưng mặt tiền tòa nhà, cây cối và bóng nắng trưa trên mặt đất vẫn mang vẻ **"ban ngày hạ độ sáng" (daytime-dimmed)**, cửa kính còn phản chiếu bầu trời xanh (`D09`), không có ánh đèn nội thất/đường phố.

**Hướng đề xuất cho R13 (chỉ đề xuất, chưa triển khai):** Không tăng `S_L` diffusion trực tiếp lên toàn vùng `L` (dễ biến dạng chi tiết địa lý); ưu tiên **Photometric Global Harmonization nhẹ theo điều kiện (không dùng inverse renderer nặng của R6)**: (i) đồng bộ nhiệt độ màu & tương phản ambient của `L` theo bầu trời mới sinh (`sky_inpaint_F`), (ii) nén nhẹ độ gắt bóng nắng (`shadow compression` bảo toàn biên trên `L`) cho `A/B/C`, và (iii) tách bài toán ánh sáng đêm `D` thành mô-đun harmonization nhiệt độ màu lạnh + phát sáng cửa sổ có kiểm soát nếu cần.

---

## 5. Tổng hợp đánh giá thị giác trực tiếp đủ `40 / 40` nguồn

Toàn bộ `40 / 40` nguồn đã được quan sát trực tiếp (ảnh `orig`, `final_G0`, `final_G1`, `final_G4`, `prop_G4`, `perm_diff_G1_to_G4` và các crop 1:1 Sky/Road lossless PNG), ghi nhận riêng bằng tiếng Việt cho đủ 11 tiêu chí trong [visual-review-40.csv](visual-review-40.csv).

![Visual Highlight Comparison G0 vs G1 vs G4](figures/fig03_highlight_visual_comparison.jpg)

### 5.1. Phân bố xếp hạng `G4` so với `G0` / `G1` trên `40 / 40` ảnh nguồn

| Điều kiện | `STRONGLY_IMPROVED` | `IMPROVED` | `NEUTRAL` | `REGRESSION` | `CRITICAL_REGRESSION` | Chi tiết nguồn nổi bật |
|---|---:|---:|---:|---:|---:|---|
| **A (Overcast)** | **2** (`A02, A05`) | **1** (`A04`) | 6 (`A01, A03, A06–A09`) | 1 (`A10`) | 0 | `A02, A05` xóa sạch lưới trời; `A10` tụt về Exposure-Only |
| **B (Light Rain)** | **2** (`B05, B09`) | **2** (`B03, B04`) | 4 (`B01, B06, B07, B08`) | 2 (`B02, B10`) | 0 | `B09` xóa 1,141 px lưới trời; `B03` chặn mưa trong nhà; `B02, B10` lỗi từ `G1` mở `road_R` |
| **C (Twilight)** | 0 | **5** (`C03, C05, C08, C09, C10`) | 2 (`C01, C04`) | 3 (`C02, C06, C07`) | 0 | `C03` xóa 1,432 px lưới đường đá; `C08, C09` xóa lưới trời; `C06, C07` lỗi từ `G1`, `C02` dây điện `S2` |
| **D (Night)** | 0 | 0 | 7 (`D01–D03, D06–D09`) | 2 (`D04, D05`) | **1** (`D10`) | `D10` SD1.5 ảo giác núi đá khi `S2` mở mây phải; `D04, D05` lỗi từ `G1` mở `road_R`; `D07` giữ 613 px lưới trời |
| **Tổng (`n = 40`)** | **4 (10.0%)** | **8 (20.0%)** | **19 (47.5%)** | **8 (20.0%)** | **1 (2.5%)** | **Tích cực: `12/40` (`30.0%`) · Trung tính: `19/40` (`47.5%`) · Hồi quy: `9/40` (`22.5%`)** |

### 5.2. Truy vết nguồn gốc thực sự của `9` ca hồi quy (`8 REGRESSION + 1 CRITICAL_REGRESSION`) — Phát hiện then chốt!

Khi đối chiếu trực tiếp giữa `G0`, `G1`, `G2`, `G3` và `G4`, nguồn gốc thực sự của 9 ca hồi quy tách bạch hoàn toàn:
1. **`6 / 9` ca hồi quy (`B02, B10, C06, C07, D04, D05`) ĐÃ XUẤT HIỆN NGAY Ở `G1` (`I6_noWF` vs `G0`), KHÔNG PHẢI DO `S2` HAY `R2`!**
   - Nguyên nhân chung: `I6_noWF` mở rộng `road_R` (`33.8% -> 40.4%`) trên nền mặt đường khô có vạch mờ/đặc biệt (`C06` xóa lem vạch `"X"` trắng, `D04` xóa mất vạch sang đường trắng đáy giữa, `D05` mờ vạch tim vàng + mẩu sừng đen góc mái, `B02/B10/C07` làm bẹt/nhòe mặt đường nhựa & bê tông do SD1.5 inpaint khô).
2. **`3 / 9` ca hồi quy phát sinh khi bật `S2` (`G2`/`G4` vs `G1`):**
   - **`D10` (`CRITICAL_REGRESSION`):** `S2` nâng `sky_R` từ `90.38% -> 93.55%` (xóa đảo Light trên cụm mây phía sau hàng cây bên phải) → **Stage 3 SD1.5 Night** hiểu nhầm cấu trúc depth đám mây thành sườn núi và ảo giác một dãy núi đá nhọn khổng lồ (`DINOv3: 0.9689 -> 0.8839`).
   - **`A10` (`REGRESSION`):** Guard bảo thủ của `S2` hạ toàn bộ bầu trời `35.96% -> 0%` xuống `Light`, khiến ảnh mất hoàn toàn hiệu ứng Overcast (`Exposure-Only`).
   - **`C02` (`REGRESSION` nhẹ):** `S2` mở thêm `+1.5%` `sky_R` đi qua dây điện mảnh trên cao làm dày/rung nhẹ sợi dây điện.
3. **`0 / 9` ca hồi quy phát sinh từ `R2` (`G3`/`G4` vs `G1`)!**
   - `R2` hoàn toàn không tạo ra bất kỳ hồi quy thị giác hay `K -> R` nào; ngược lại, nó xóa sạch `1,432 px` lưới cắt trên mặt đường đá `C03`, dọn góc đường thừa ở `C05`, làm mượt mép lề đáy `D09`, và cứu lại `5` điểm critical trên `B07`.

### 5.3. Xác minh chức năng trình duyệt thực tế cho Gallery Offline (`index.html`)
Kiểm thử trên trình duyệt thực tế tại `http://127.0.0.1:8765/index.html` (`8 / 8` tiêu chí **PASS**):
- **0 lỗi console / 0 uncaught page errors**; `50 / 50` HTTP requests trả mã `200`.
- **0 ảnh hỏng** trên toàn bộ `39` ảnh hiển thị đồng thời (2 ảnh slider + 9 Board A + 12 Board B + 16 Board C) ở mọi slot kiểm tra (`A01`, `C03`, `D10`).
- Bộ lọc điều kiện (`All`, `A`, `B`, `C`, `D`), điều hướng `← Trước` / `Sau →`, slider kéo trước/sau (`#rngSlide` tại `25%`, `50%`, `75%`), nút chuyển nhanh biến thể phải (`G0–G4`), hộp nhận xét tiếng Việt (`0` `PENDING_REVIEW`), và modal click-to-zoom ảnh gốc `1536×662` đều hoạt động mượt mà.

---

## 6. Kế toán chi phí GPU minh bạch (Gồm mọi job lỗi/thử lại)

### 6.1. Chi tiết `8` Slurm job của Round 12.4 (`gpu-accounting.csv`)

| Slurm Job ID | Tên job | GPU | Trạng thái | Exit | Thời lượng | GPU-hours | Ghi chú trung thực |
|---:|---|---|---|---:|---:|---:|---|
| `558311` | `r12-4-s0of2` | `mig1-18` | `FAILED` | `1:0` | `00:25:04` | `0.4178` | Cache đủ 20 proposal shard-0 trước khi lỗi thứ tự tham số `_save_jpg(path, rgb)` |
| `558312` | `r12-4-s1of2` | `mig1-18` | `FAILED` | `1:0` | `00:22:26` | `0.3739` | Cache đủ 20 proposal shard-1 trước khi lỗi thứ tự tham số `_save_jpg(path, rgb)` |
| `558692` | `r12-4-s0of2` | `mig1-18` | `COMPLETED` | `0:0` | `00:06:30` | `0.1083` | Reuse proposal cache & tính metrics; các slot cuối đụng hạn mức inode NFS `/datastore` |
| `558693` | `r12-4-s1of2` | `mig1-18` | `COMPLETED` | `0:0` | `00:06:24` | `0.1067` | Reuse proposal cache & tính metrics; các slot cuối đụng hạn mức inode NFS `/datastore` |
| `558807` | `r12-4-finish` | `mig1-18` | `FAILED` | `1:0` | `00:03:34` | `0.0594` | Dừng do `Errno 122` (quota inode NFS) khi ghi file ảnh gallery |
| `558878` | `r12-4-finish` | `mig1-18` | `FAILED` | `1:0` | `00:05:32` | `0.0922` | Dừng do `Errno 122` sau đợt dọn tạm lần 1 |
| `558972` | `r12-4-pack` | `mig1-18` | `FAILED` | `2:0` | `00:00:00` | `0.0000` | `dash` từ chối `set -o pipefail` trước khi gọi Python |
| `559033` | `r12-4-pack` | `mig1-18` | `COMPLETED` | `0:0` | `00:02:39` | `0.0442` | Ghi toàn bộ 40 slot vào `/tmp` cục bộ của node và đóng gói 1 tarball duy nhất `r12_4_out.tar.gz` |
| **Tổng R12.4** | **8 jobs** | `mig1-18` | — | — | **`01:12:09`** | **`1.2025`** | Tính đủ 100% thời gian cả job lỗi |

### 6.2. Tổng chi phí GPU toàn đợt 6 vòng (`R11.10.1`–`R12.4`)

| Vòng | Nội dung chính | Commit | GPU-hours (gồm job lỗi) |
|---|---|---|---:|
| **R11.10.1** | Methodology Errata & CPU HG7 Verification | `40bb3233` | `0.0000` (CPU `36.1s`) |
| **R11.11** | Stage 1 Ablation (`B_orig..I6` × `200` nguồn + Exp D Wide/Faded) | `6e8f18d3` | `4.7084` |
| **R12.1** | Stage 2 XAI Forensics (`200` nguồn) & 16-slot × 5-seed Stability Replay | `f98ab020` | `1.8447` |
| **R12.2** | Sky Permission Consistency (`S0–S3` × `200` nguồn) | `62e49c3e` | `0.5042` |
| **R12.3** | Road Permission Consistency (`R0–R3` × `200` nguồn) | `70e83544` | `0.4047` |
| **R12.4** | End-to-End Generation Impact (`G0–G4` × Dev-40) + `S_L=0` Diagnostic | *(commit này)* | `1.2025` |
| **TỔNG CỘNG** | **Toàn bộ 6 vòng thực nghiệm** | — | **`8.6645 GPU-h`** |

---

## 7. EXECUTIVE SUMMARY TỔNG HỢP (`R11.10.1`–`R12.4`) — Trả lời 10 câu hỏi quyết định

1. **Có nên giữ Wide/Faded (Exp D) không?**
   - **KHÔNG — LOẠI BỎ DỨT KHOÁT.** Trong R11.11, Wide/Faded có tỷ lệ dương tính giả theo diện tích cực cao (**`86.0%–96.2%`** trên các lát cắt mặt đường), không cứu được recall an toàn thực chất, lại gây biến động gián tiếp Stage 2 tới **`1.83 triệu pixel`**, trong đó **`260,872 px`** bị lật gián tiếp từ `K -> R`. Không có lý do khoa học nào để giữ.

2. **Sky XAI hiện tại có cần grid subdivision (`3×3`) không?**
   - **VẪN CẦN LÀM ĐƠN VỊ ĐO EVIDENCE THÔ (RAW XAI), NHƯNG KHÔNG ĐƯỢC DÙNG ĐỂ PHÂN QUYỀN ĐỘC LẬP TỪNG Ô.** R12.2 chứng minh bỏ hẳn grid (`S1_whole` / `S1_cc`) làm **sụp đổ cơ chế lấy mẫu area-matched control** (pairwise control IoU tới `46.8%`, control starvation), khiến `Sky R` sụp mạnh `-9.91 / -12.07 pp` và mất tính nhạy cục bộ. Ngược lại, giữ grid `3×3` để chấm raw XAI nhưng **hợp nhất quyền bằng `S2` (`wmed_guard`, `tau_strong=1.5`)** không tốn thêm 1 forward GPU nào mà giảm `-69.6%` (Dev-40) / `-79.9%` (Val-160) đường cắt lưới Sky và `-85.7%` trên ảnh sinh thực tế `Eligible-37`.

3. **Road XAI có nên chuyển sang semantic consistency không?**
   - **CÓ — THEO CƠ CHẾ EVIDENCE AGGREGATION HẬU XAI (`R2`, `u_q75`, `tau_strong=1.25`), TUYỆT ĐỐI KHÔNG PHẢI `R1` CONNECTED-ROAD XAI.** R12.3 chứng minh chấm XAI nguyên mảng đường liên thông (`R1`) làm `86.4%` mảnh nhỏ rơi vào `na_fallback`, đẩy `260,518 px` đường từ `K -> R` và làm giảm `-2.26 pp` critical recall. Ngược lại, **`R2` (`0` GPU forward, `4.48s` CPU)** xóa **`100.0%`** đường cắt lưới đường trên Dev-40 (`-69.5%` trên Val-160), cứu `+2` điểm critical trên Val-160 và `+5` điểm trên Dev-40 (`B07`), giữ nguyên đá cuội/sỏi/bê tông (`C03`), và đạt **`0/40` hồi quy thị giác** trong R12.4.

4. **Phương án nào xử lý grid artifact tốt nhất?**
   - **Hợp nhất quyết định quyền hậu-XAI có tường bảo vệ (`S2 + R2`)** tốt hơn hẳn cả hai cực còn lại (bỏ grid `S1/R1` lẫn giữ nguyên grid thô `G0/G1`). Trên `37` ảnh common-eligible của R12.4, `S2 + R2` hạ `artificial_grid_px` từ `179.4 px` (`G1`) xuống **`40.7 px` (`-77.3%`)** (và `-76.3%` so với `G0`), xóa sạch `100%` lưới đường và `85.7%` lưới trời với **`0` chi phí GPU bổ sung**. Đường lưới còn sót (`D07: 613 px`) là trường hợp có chủ đích vì `S2` bảo vệ vùng trời có evidence mạnh `u >= 1.5`.

5. **Có làm mất localized geographic evidence không?**
   - **KHÔNG TỪ `S2`/`R2`, NHƯNG CÓ RỦI RO VẠCH ĐƯỜNG MỜ TỪ `I6_noWF` (`G1`) VÀ RỦI RO ẢO GIÁC TỪ STAGE 3 (`D10`).**
     - Trên bản đồ quyền: `S2` giữ **`100.0%`** strong sky evidence (`0 px` `K -> R`); `R2` tạo **`0`** hồi quy critical trên `3,200` điểm Val-160 và cứu thêm `2` điểm Val-160 / `5` điểm Dev-40 (`B07`).
     - Tuy nhiên, đánh giá trực tiếp 40 ảnh sinh ở R12.4 phơi bày trung thực 2 điểm yếu thực tế: (i) **`I6_noWF` (`G1`)** mở `road_R` quá rộng trên vài cảnh có vạch sơn mờ/chữ `"X"` (`C06`, `D04`, `D05`) làm diffusion xóa/lem vạch đường; (ii) **`S2`** khi mở rộng `+3.2%` `sky_R` vào cụm mây dày (`D10`) đã vô tình kích hoạt SD1.5 ảo giác dãy núi đá (tác động mạnh tới đặc trưng địa lý, `DINOv3 -0.085`).

6. **Có thực sự cải thiện ảnh synthetic so với R4.2 (`G0`) không?**
   - **CÓ CẢI THIỆN RÕ RỆT VỀ TÍNH LIÊN TỤC BẦU TRỜI & MẶT ĐƯỜNG TRÊN `30%` ẢNH (`12/40`), NHƯNG CHƯA VƯỢT TRỘI TOÀN DIỆN DO `9/40` CA HỒI QUY (`6` TỪ `G1`, `3` TỪ `S2`) VÀ NÚT THẮT `S_L = 0`.**
   - Cụ thể: trên các cảnh bị cắt lưới trời/đường (`A02, A05, B09, C03, C08, C09, C10`) và cảnh trong nhà (`B03`), `G4` đẹp, liền mạch và trung thực hơn hẳn `G0` (`LPIPS T–Syn +0.0102`, `Sky LPIPS +0.0110`, `Grid -76.3%`). Nhưng tổng thể `12` cải thiện vs `9` hồi quy (`1` critical `D10`) cho thấy **chưa đủ điều kiện thay thế ngay R4.2 production** nếu chưa xử lý: (a) bộ lọc vạch sơn trắng/vàng mờ trên `I6_noWF` (`C06, D04`) và (b) kiểm soát ảo giác Stage 3 trên mây sâu (`D10`) / ngưỡng bảo thủ `A10`.

7. **Sky hay Road đóng góp nhiều hơn?**
   - **SKY (`S2`) ĐÓNG GÓP LỚN HƠN NHIỀU VỀ CHẤT LƯỢNG THỊ GIÁC & ĐA DẠNG THỜI TIẾT; ROAD (`R2`) ĐÓNG GÓP AN TOÀN TUYỆT ĐỐI VỚI RỦI RO BẰNG `0`.**
   - Định lượng trên `Eligible-37`: `G2 − G1` (`S2`) tạo gần như toàn bộ độ đa dạng mới (`ΔLPIPS_T = +0.0060`, `ΔSky_LPIPS = +0.0080`) và xóa `-98.9 px` đường cắt lưới (`71%` tổng mức giảm của `G4`), ảnh hưởng `19/40` ảnh, nhưng đi kèm `3` ca hồi quy (`D10, A10, C02`). Ngược lại, `G3 − G1` (`R2`) chỉ ảnh hưởng `8/40` ảnh, xóa `-39.8 px` (`100%` lưới đường, nổi bật `C03`), `ΔLPIPS_T ≈ 0`, nhưng đạt **`0` hồi quy thị giác** và cải thiện thêm an toàn điểm critical.

8. **Có cần Global Illumination ở R13 không?**
   - **CÓ — ĐÂY LÀ NÚT THẮT CHẤT LƯỢNG SỐ 1 HIỆN NAY.** Dưới `I6_noWF + S2 + R2`, vùng `Light` (`S_L = 0`) chiếm tới **`33.3%`** diện tích ảnh (lớn hơn cả `Inpaint` `26.5%`), nhưng chỉ tạo **`1.60 / 255` MAE** so với ảnh tối giản `T` (`0.000%` pixel lệch `>= 8/255` trên Night `D`) và giữ nguyên **`95.9%`** độ gắt bóng nắng ban ngày. Nâng cấp Stage 1 & Stage 2 đã làm rõ giới hạn này: bầu trời càng thật bao nhiêu thì tòa nhà/đường/bóng nắng ban ngày giữ nguyên ở `Light` càng lệch pha bấy nhiêu (`A02, A05, C08, D06, D07, D09`).

9. **Những thành phần nào nên loại bỏ để đơn giản hóa?**
   - **Loại bỏ vĩnh viễn:**
     1. **Wide/Faded Road Paint Guard (Exp D)** — quá nhiều FP (`86%–96%`), gây churn Stage 2 nguy hiểm.
     2. **Unified/Connected Raw XAI (`S1_whole`, `S1_cc`, `R1`)** — thất bại về mặt hình học lấy mẫu control (overlap/starvation), tốn thêm hàng chục nghìn forward GPU mà kết quả tệ hơn.
     3. **Inverse Renderer / DiffusionRenderer Albedo (`R6`)** — đã bị chứng minh nặng và không cần thiết so với xử lý luminance nhẹ từ `R6.1`.
     4. **Các heuristic đối tượng hiếm chưa chứng minh hiệu quả** (Conditional Nadir Guard, Supplemental UI Guard, OCR).
   - **Đánh giá lại (cần cân nhắc kỹ trước khi giữ):** Mở rộng mạnh `road_R` của `I6_noWF` trên điều kiện không mưa (`A/C/D`) hoặc trên đường khô ít kết cấu (`B02, B10, C06, C07, D04`) — có thể cân nhắc chỉ giữ **`B_original` + `S3` + `32 controls` + `S2` + `R2`** (tách riêng ảnh hưởng `I6_noWF` với `S2 + R2`!) như một nhánh tối giản siêu an toàn.

10. **Candidate nào xứng đáng được independent validation (sau khi xử lý các lỗ hổng đã tìm thấy)?**
    - **Chưa khuyến nghị đưa nguyên khối `G4` (`I6_noWF + S2 + R2`) lên independent validation ngay lúc này** vì `6` lỗi xóa/làm bẹt đường đến từ `I6_noWF` (`C06, D04, B02, B10, C07, D05`) và `1` lỗi ảo giác núi đá `D10` khi `S2` mở cụm mây lớn.
    - **Hai ứng viên sạch nhất xứng đáng mang sang bước kiểm chứng / tinh chỉnh tiếp theo:**
      1. **`R2` (Road Evidence Aggregation `u_q75`, `tau_strong=1.25`)**: Đã sẵn sàng — `0` chi phí GPU, `0` hồi quy, xóa `100%` lưới đường Dev-40 & cứu thêm điểm critical.
      2. **`S2` (Sky Weighted-Median Guard `tau_strong=1.5`) kết hợp bước đối chứng tách `I6_noWF` và kiểm tra điều kiện ngưỡng `A10` / `D10`**: Xứng đáng đi tiếp vào R13 cùng **Global Photometric Harmonization nhẹ cho vùng `Light` (`S_L = 0`)**, với mục tiêu kiểm chứng song song hai cấu hình gọn: **`B_original + 32 controls + S3 + S2 + R2`** (tránh 6 lỗi đường của `I6_noWF`) đối đầu **`I6_noWF (sửa bảo vệ vạch sơn trắng/vàng mờ) + S2 + R2`**.

---

## 8. Phản biện khoa học độc lập (Đối với cả giả thuyết của Người dùng và Codex)

1. **Phản biện giả thuyết của Người dùng ("Tập trung Sky & Road + đơn giản hóa sẽ tự động cải thiện rõ chất lượng sinh ảnh"):**
   - **Đúng một nửa, sai một nửa.** Tập trung vào Sky (`S2`) và Road (`R2`) thực sự xóa tới **`77.3%`** đường cắt lưới nhân tạo ở chi phí GPU bằng `0` và tạo những cải thiện thị giác rất ấn tượng (`A02, A05, B09, C03, C08, C09`). **Tuy nhiên**, hai giả định ngầm đã bị dữ liệu bác bỏ:
     - *(a)* **Chỉ làm sạch bản đồ quyền Sky/Road KHÔNG giải quyết được cảm giác "ban ngày hạ sáng" (`S_L = 0`)** — thậm chí làm sự lệch pha giữa trời mới và bóng nắng cũ lộ rõ hơn (`A02, A05, C09`).
     - *(b)* **Stage 1 mở rộng `road_R` (`I6_noWF`) đã được chọn từ metric mask/point ở R11.11, nhưng khi đưa vào SD1.5 thực tế lại gây `6/40` hồi quy thị giác (`C06, D04, B02, B10, C07, D05`)** vì SD1.5 với `strength <= 0.35` có xu hướng tẩy mờ vạch sơn và làm bẹt mặt đường nhựa khô hơn là tạo độ ướt chân thực.
2. **Phản biện giả thuyết của Codex (từ audit R11.9–R11.10 về độ tin cậy metric & kiểm soát lỗi mask):**
   - **Codex đúng hoàn toàn ở 2 điểm:** (i) Cảnh báo `parse_strict_bool`, `blank-label`, quota reallocation (`2,006` vs `2,400`) và bất ổn HT weight ở R11.10 đều được xác minh đúng 100% ở R11.10.1; (ii) Lo ngại rằng một vài sai sót cục bộ ở Stage 1 (`I6_noWF`) có thể biến thành lỗi thật khi sinh ảnh đã được **chứng thực bằng mắt ở `C06` (xóa chữ `"X"`) và `D04` (xóa vạch sang đường)**!
   - **Nhưng Codex chưa nhìn thấy 2 điểm quan trọng mà R12.1–R12.4 đã chứng minh:** (i) Gần **`95%–99%`** đường cắt lưới nhân tạo thực chất đến từ **nhiễu ngưỡng Stage 2 XAI (`3×3` grid)** chứ không phải từ lỗi Segmentation Stage 1 — và `V-D19` mà Codex nêu thực chất là giao tuyến **SAM2 vs OneFormer trên vùng bầu trời**; (ii) Các metric điểm tĩnh (như HT recall hay DINOv3 trung bình) **không dự báo được lỗi ảo giác Stage 3 (`D10`)** lẫn nút thắt **`S_L = 0`** — chỉ có kiểm chứng sinh ảnh cuối-tới-cuối + quan sát trực tiếp đủ 40 ảnh như R12.4 mới phơi bày đầy đủ.

---

## 9. Trạng thái dừng (Checkpoint Review)

- Đã hoàn tất đủ **6 / 6 vòng** (`R11.10.1`, `R11.11`, `R12.1`, `R12.2`, `R12.3`, `R12.4`), toàn bộ trong namespace thực nghiệm riêng.
- **Không** sửa production core, `configs/base.json`, `configs/r42.json`, R4.2 Stage 3 (`S_L = 0`), benchmark chính thức, artifact lịch sử Round 1–11.10, hay các file/job Phase 6 đang chạy.
- **Dừng tại Round 12.4** chờ Người dùng và Codex review trước mọi quyết định về R13 hoặc independent validation.
