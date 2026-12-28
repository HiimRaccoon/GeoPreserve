# GeoCERA — Phase 5 Generation Refinement Round 11.4
## Kiểm chứng End-to-End Sinh ảnh cho Hybrid Segmentation (`S4_cons`), Ổn định XAI Địa lý (`8` vs `32` Controls) và Post-XAI Guard (`G3`) dưới Stage 3 R4.2 Khóa

> **Trạng thái thực nghiệm:** Experimental validation trên đúng 40 slot B3 đã khóa (`A01–D10`, 240 logical outputs = 6 biến thể `V0_original, V0–V4` × 40 slot + 40 đối chứng chẩn đoán `VAE_only`). Không sửa core pipeline, `configs/base.json`, `configs/r42.json`, bốn tài liệu kiến trúc (`GeoCERA_Architecture_Pipeline_VI.md`, `docs/specs.md`, `docs/plan.md`, `docs/tasks.md`), artifact lịch sử hay các file/job Phase 6 classification.
>
> **Nhánh & Mốc tham chiếu:** `geocera/phases-1-3`, kế thừa Round 11.3.1 tại commit `2f9cc640c34715bc716f5a54577daccf68bcc153`.
> **Interactive Gallery (Blind Review & Reveal ID + Slider + Native 1:1 Zoom):** [`index.html`](index.html)

---

## 1. Tóm tắt điều hành & Kết luận chính (Executive Summary)

Round 11.4 trả lời câu hỏi trung tâm sau chuỗi Round 11.0–11.3.1: **khi ghép đầy đủ bộ ba đề xuất Stage 1+2 (`S4_cons` + `32` area-matched controls + Post-XAI Guard `G3`) vào Stage 3 R4.2 giữ nguyên hoàn toàn (frozen), liệu mức tăng `+12.64 pp` diện tích editable có thực sự chuyển hóa thành chất lượng thời tiết tốt hơn, đa dạng hơn và vẫn bảo toàn bằng chứng địa lý hay không?**

Kết quả thực nghiệm trên toàn bộ 40 slot (đạt **40/40 parity bit-exact** với R4.2 chính thức và Round 11.3.1) cho thấy một phát hiện cơ chế cực kỳ rõ ràng, nhất quán cả định lượng lẫn trực quan:

1. **Diện tích quyền chỉnh sửa tăng mạnh và có ý nghĩa thống kê rất cao, nhưng 90% rơi vào `Light-only (L)`:**
   - `V4` (`S4_cons + 32 controls + G3`) tăng tổng diện tích editable sau B3 từ **`44.34%` (`V0`) lên `56.98%`** (**`+12.64 pp`**, 95% CI `[+7.81, +18.34]`, $p_{\text{holm}} = 0.0003$, $d_z = +0.73$, thắng `36/40` slot; so với `V0_original = 44.17%` là **`+12.81 pp`**, $p_{\text{holm}} = 0.0003$).
   - Tuy nhiên, **`+11.39 pp` (`90.1%` phần tăng)** thuộc `Light-only (L)` (`22.23% → 33.62%`), còn `Inpaint (R)` chỉ tăng **`+1.25 pp`** (`22.11% → 23.36%`, $p_{\text{holm}} = 0.0628$; so với `V0_original` là `+2.00 pp`, $p_{\text{holm}} = 0.013$).
2. **Nút thắt thực sự KHÔNG còn ở Stage 1 Segmentation, mà nằm ở cơ chế `Light-only` (`S_L = 0`) của Stage 3 R4.2:**
   - Đối chứng chẩn đoán **`VAE_only`** (chỉ chạy SD1.5 VAE encode→decode ở `0` UNet step trên cùng mask và cùng `noise_seed`) chứng minh **`96.2%–97.5%` toàn bộ biến đổi pixel trong vùng `Light-only` là suy hao tái tạo thuần túy của VAE** (`h_mean = 0.9427`, `|h − 1| = 0.0575`, tương quan `r(h, h_vae) = 0.970`, RGB MAE so với `T` chỉ **`1.63 / 255`** so với `VAE_only` **`1.62 / 255`**).
   - Trong vùng mới mở `M_new_L` (`11.95%` non-UI ở `V4 vs V0`), chỉ có **`5.0%` pixel thay đổi `≥ 4` mức RGB** và **`0.1%` thay đổi `≥ 8` mức RGB** so với `T`! Ngược lại, ở vùng nhỏ `M_new_R` (`0.79%` non-UI), **`64.8%` thay đổi `≥ 4` mức RGB** và **`37.8%` thay đổi `≥ 8` mức RGB** (`MAE = 7.04`).
   - Hệ quả trực tiếp: **`LPIPS_T` chỉ tăng `+0.00255`** (`0.0234 → 0.0259`, $p_{\text{holm}} = 0.0702$), và **không có điều kiện nào trong A/B/C/D đạt cải thiện fidelity thời tiết rõ rệt, ổn định** (tất cả $p_{\text{holm}} > 0.05$ trên `V4 − V0`).
3. **Bảo toàn địa lý và an toàn thực tế của `V4` rất tốt — `0` điểm nhạy cảm mới bị sửa thực tế `≥ 4` RGB trên cả `1,600` điểm kiểm toán:**
   - `DINOv3 cosine` gần như không đổi (`0.9884 → 0.9878`, $\Delta = -0.00059$, $p_{\text{holm}} = 0.382$), `StreetCLIP P2 margin` (`0.0348 → 0.0355`, $\Delta = +0.00065$, $p_{\text{holm}} = 0.658$) và `P3 margin` (`0.0438 → 0.0437`, $\Delta = -0.00017$, $p_{\text{holm}} = 1.0$) đều bảo toàn; `Keep pixel error = 0` (`40/40`) và `UI byte error = 0` (`40/40`).
   - **Post-XAI Guard `G3`** trong `V4` khóa **`21,445 px`** trên `26/40` slot với chi phí diện tích cực nhỏ (**`-0.057 pp`**, $p_{\text{holm}} = 0.0003$), **`0` StreetCLIP forward bổ sung**, loại bỏ **100% rò rỉ Navigation UI** (`3/36 → 0/36` mở quyền, `2/36 → 0/36` bị sửa thực tế `≥ 4` RGB tại `B05 pt#8` và `B07 pt#1`), giảm rò rỉ vạch đường/sơn đường xuống `1/29` (thấp hơn cả `V0_original` là `2/29`), và giảm tổng điểm nhạy cảm thực sự thay đổi `≥ 4` RGB trên bộ độc lập 320 điểm từ **`11` (`V2/V3`) xuống `8` (`V4`)** — thấp hơn cả `V0_original` (`9`).
4. **Hiệu ứng chính 2×2 Factorial là cộng tính (`additive`), không có tương tác đáng kể:**
   - Mọi tương tác 2×2 `(V3 − V2) − (V1 − V0)` đều rất nhỏ và không có ý nghĩa thống kê ($p \in [0.135, 0.931]$).
   - **Segmentation (`S4_cons`)** quyết định mức tăng diện tích `L` (`+11.2–11.6 pp`), trong khi **32 controls (`V1/V3/V4`)** ổn định quyết định bầu trời ở các ca biên ngưỡng như `A04` (khôi phục toàn bộ bầu trời từ `L → R`, `LPIPS_T: 0.000 → 0.034`), `A03` (`0.049 → 0.069`), và `C01` (khôi phục ánh mây hoàng hôn `0.064 → 0.079`).
5. **Quyết định Go / No-Go:**
   - **KHÔNG tích hợp `V4` ngay lập tức để tuyên bố cải thiện chất lượng thời tiết dưới Stage 3 R4.2 hiện hành (NO-GO cho việc thay thế ngay dưới R4.2 đóng băng)**, vì tăng chi phí OneFormer + 32 controls nhưng hầu như không tăng chất lượng thời tiết khi `Light-only` còn bị khóa ở `S_L = 0`.
   - **CHẤP NHẬN CÓ ĐIỀU KIỆN (CONDITIONAL GO) giữ `V4` (`S4_cons + 32 controls + G3`) làm nền Stage 1+2 sạch, an toàn và ổn định để bước sang Round 12 (Structure-Preserving Relighting cho vùng `Light-only`)**, vì `V4` đã mở sẵn **`33.62%` non-UI** tiền cảnh an toàn (`+11.39 pp` so với `V0`) mà không gây suy thoái địa lý mới — mở khóa đúng không gian mà Round 12 cần để cải thiện ánh sáng tiền cảnh, độ ẩm và bóng đổ!

---

## 2. Thiết kế thực nghiệm, Kiểm soát biến nhiễu & Xác minh Parity

### 2.1. Ma trận 6 biến thể (5 Factorial/Candidate + 1 Official Reference)

Thực nghiệm chạy trên đúng 40 slot B3 đã khóa trong `reports/phase5-qualitative-b3/sample.jsonl` (`A01–A10`, `B01–B10`, `C01–C10`, `D01–D10`) ở native resolution `1536×662`, dùng đúng `noise_seed` khóa của từng slot và Stage 3 R4.2 đóng băng từ `configs/r42.json` (`A: CFG 6.5 / Depth 0.85 / Gain 0.80`; `B: 7.0 / 0.90 / 0.68`; `C: 7.0 / 0.90 / 0.42`; `D: 7.5 / 1.00 / 0.18`; prompt G1; DPM-Solver++ 50 bước; sky/cloud `[0.45, 0.80]`, road `[0, 0.35]`, sidewalk `[0, 0.30]`, `S_L = 0`, Neumann `600/160`, feather `24 px`, `light_ratio [0.80, 1.20]`).

| Biến thể | Stage 1 Segmentation | Stage 2 Area Controls & Seed Policy | Post-XAI Guard `G3` | Vai trò thực nghiệm |
|---|---|---:|---|---|
| **`V0_original`** | Original Stage 1 (`U0`) | `8` (historical R4.2 cache & seed policy) | OFF | Đối chứng parity bit-exact với core R4.2 chính thức |
| **`V0`** | Original Stage 1 (`U0`) | `8` (mask-CRN `rep=0`, nested `[:8]`) | OFF | Baseline factorial 2×2 (loại nhiễu seed policy) |
| **`V1`** | Original Stage 1 (`U0`) | `32` (mask-CRN `rep=0`, nested `[:32]`) | OFF | Cô lập tác động `32` controls trên Original Stage 1 |
| **`V2`** | `S4_cons` (`U_guard + H1 + OF_ADE 640ap + cons`) | `8` (mask-CRN `rep=0`, nested `[:8]`) | OFF | Cô lập tác động `S4_cons` ở `8` controls (khớp R11.3.1 `X0_s0`) |
| **`V3`** | `S4_cons` (`U_guard + H1 + OF_ADE 640ap + cons`) | `32` (mask-CRN `rep=0`, nested `[:32]`) | OFF | Kết hợp `S4_cons + 32 controls` (khớp R11.3.1 `X2_s0`) |
| **`V4`** | `S4_cons` (`U_guard + H1 + OF_ADE 640ap + cons`) | `32` (dùng nguyên evidence `V3`, `0` fwd thêm) | **ON (`G3`)** | Ứng viên đầy đủ: cô lập tác động Post-XAI Guard `G3` |

### 2.2. Xác minh Parity, Invariants & Phân tách `V0_original` vs `V0`

Trích xuất từ [`reproducibility.json`](reproducibility.json) và [`repro-parity-check.csv`](repro-parity-check.csv):

- **`V0_original == R4.2` (bit-exact `output_pixel_hash` vs `reports/phase5-r42-integration/parity-per-slot.csv`):** **`40 / 40`** (`100%`).
- **`V2 == Round 11.3.1 X0_s0` (`caps_sha256`):** **`40 / 40`** (`100%`).
- **`V3 == Round 11.3.1 X2_s0` (`caps_sha256`):** **`40 / 40`** (`100%`).
- **Invariants của `V4` Post-XAI Guard `G3`:** `K_V4 ⊇ K_V3` đúng **`40 / 40`**, `L_V4 = L_V3 \ G` và `R_V4 = R_V3 \ G` chính xác từng pixel **`40 / 40`**, `0` StreetCLIP forward bổ sung, **`27 / 40`** slot dùng lại cùng proposal key với `V3` (13 slot còn lại chỉ đổi proposal vì `G3` cắt bớt pixel thuộc `R` như vạch đường `B04`, `D04`).
- **Hard Invariants đầu ra:** `Keep pixel error == 0` trên **`240 / 240`** output (`40/40` slot), `UI byte error == 0` trên **`240 / 240`** output (`40/40` slot), lossless PNG round-trip khớp bit-exact **`240 / 240`**.
- **Số control hợp lệ thực tế (không duplicate):** `V0 = 8.00`, `V1 = 32.00` (`0` vùng thiếu control); `V2 = 7.99`, `V3 = V4 = 31.95` (chỉ duy nhất `1` vùng nhỏ toàn bộ 40 ảnh không đủ `controls_min`, được giữ nguyên fallback `Keep`).
- **Tại sao BẮT BUỘC tách `V0_original` khỏi `V0`:** Dù dùng cùng Original Stage 1 và cùng `8` controls, chỉ đổi từ seed policy lịch sử sang mask-based CRN (`rep=0`) đã khiến **`V0` chỉ khớp permission map với `V0_original` trên `18 / 40` slot** và khớp `output_pixel_hash` trên **`8 / 40` slot** (`A02` nhảy `LPIPS_T 0.010 → 0.065`, `C09` rơi `0.096 → 0.021`, `D10` mở `22.8% → 35.1%`). Nếu gộp hai baseline này sẽ đánh đồng nhiễu ngẫu nhiên của seed 8-control với tác động của segmentation/controls!
- **Kiểm tra khả thi routing lõi (`source_routes`):** `V0_original` đạt `40/40`; `V0` mất feasibility ở `1/40` (`A04` do 8-control CRN lật bầu trời sang `L`); `V1/V3/V4` mất feasibility ở `1/40` (`B07` do 32 controls lật mặt đường sang `L`, mà Condition B yêu cầu `R_road`); `V2` mất `2/40` (`A04, B07`). Ghi nhận minh bạch để theo dõi khi thiết kế pilot chính thức.

---

## 3. Kết quả Định lượng End-to-End (Toàn bộ 40 slot & Theo từng điều kiện A/B/C/D)

### 3.1. Tổng hợp toàn bộ 40 slot (`All`, mean ± SD)

Nguồn: [`per-condition-summary.csv`](per-condition-summary.csv). Tất cả metric StreetCLIP dùng **P2 letterbox (primary)** và **P3 aspect-preserving multi-crop (sensitivity)** — tuyệt đối không dùng P0 center crop.

| Metric (`n = 40`) | `V0_original` (R4.2) | `V0` (S1+8) | `V1` (S1+32) | `V2` (S4+8) | `V3` (S4+32) | `V4` (S4+32+G3) |
|---|---:|---:|---:|---:|---:|---:|
| **`C_post_B3` (% Non-UI)** | `44.17 ± 17.08` | `44.34 ± 17.56` | `45.45 ± 18.21` | `55.53 ± 17.94` | `57.04 ± 18.42` | **`56.98 ± 18.39`** |
| **`L_frac` (Light-only %)** | `22.81 ± 17.30` | `22.23 ± 17.46` | `23.07 ± 18.72` | `32.70 ± 20.77` | `33.64 ± 22.16` | **`33.62 ± 22.15`** |
| **`R_frac` (Inpaint %)** | `21.37 ± 11.33` | `22.11 ± 11.93` | `22.38 ± 11.75` | `22.83 ± 12.77` | `23.40 ± 11.99` | **`23.36 ± 11.99`** |
| **Active Diffusion Steps (/50)** | `31.38 ± 10.50` | `31.03 ± 11.43` | `32.60 ± 9.52` | `32.98 ± 10.33` | `34.45 ± 7.94` | **`34.45 ± 7.94`** |
| **`LPIPS (X → Syn)`** | `0.1116 ± 0.0839` | `0.1113 ± 0.0818` | `0.1126 ± 0.0813` | `0.1127 ± 0.0822` | `0.1142 ± 0.0815` | **`0.1140 ± 0.0814`** |
| **`LPIPS (T → Syn)`** | `0.0242 ± 0.0230` | `0.0234 ± 0.0195` | `0.0248 ± 0.0204` | `0.0245 ± 0.0202` | `0.0260 ± 0.0207` | **`0.0259 ± 0.0207`** |
| **`LPIPS (V0_orig → Syn)`** | `0.0000 ± 0.0000` | `0.0045 ± 0.0143` | `0.0045 ± 0.0133` | `0.0063 ± 0.0143` | `0.0059 ± 0.0134` | **`0.0059 ± 0.0133`** |
| **`DINOv3 Cosine` (↑)** | `0.9884 ± 0.0088` | `0.9884 ± 0.0087` | `0.9884 ± 0.0084` | `0.9878 ± 0.0090` | `0.9878 ± 0.0086` | **`0.9878 ± 0.0087`** |
| **`Depth Consistency` (↑)** | `0.9903 ± 0.0068` | `0.9902 ± 0.0072` | `0.9900 ± 0.0066` | `0.9891 ± 0.0096` | `0.9887 ± 0.0096` | **`0.9888 ± 0.0095`** |
| **`StreetCLIP P2 Margin` (↑)** | `0.0347 ± 0.0384` | `0.0348 ± 0.0387` | `0.0350 ± 0.0398` | `0.0355 ± 0.0399` | `0.0355 ± 0.0402` | **`0.0355 ± 0.0402`** |
| **`StreetCLIP P3 Margin` (↑)** | `0.0440 ± 0.0413` | `0.0438 ± 0.0412` | `0.0438 ± 0.0412` | `0.0437 ± 0.0411` | `0.0438 ± 0.0411` | **`0.0437 ± 0.0411`** |
| **`P2 Target Rank` (↓)** | `3.98 ± 5.76` | `3.98 ± 5.72` | `4.05 ± 6.06` | `3.95 ± 5.80` | `4.03 ± 6.17` | **`4.05 ± 6.17`** |
| **`P3 Target Rank` (↓)** | `1.90 ± 1.26` | `1.88 ± 1.22` | `1.93 ± 1.31` | `1.95 ± 1.36` | `2.00 ± 1.43` | **`2.03 ± 1.42`** |
| **`Highpass Corr (Non-UI vs X)` (↑)** | `0.9493 ± 0.0641` | `0.9496 ± 0.0641` | `0.9486 ± 0.0638` | `0.9453 ± 0.0656` | `0.9445 ± 0.0651` | **`0.9451 ± 0.0645`** |
| **`Grid Seam Residual` (↓)** | `0.0034 ± 0.0024` | `0.0031 ± 0.0021` | `0.0033 ± 0.0023` | `0.0035 ± 0.0028` | `0.0037 ± 0.0029` | **`0.0037 ± 0.0029`** |
| **`Boundary Halo Score` (↓)** | `0.0017 ± 0.0015` | `0.0015 ± 0.0013` | `0.0017 ± 0.0015` | `0.0015 ± 0.0015` | `0.0017 ± 0.0016` | **`0.0017 ± 0.0016`** |
| **`L_mae_vs_T` (0–255)** | `1.66 ± 0.36` | `1.58 ± 0.42` | `1.63 ± 0.33` | `1.60 ± 0.42` | `1.63 ± 0.34` | **`1.63 ± 0.34`** |
| **`L_vae_explained` (% VAE share)** | `97.47 ± 1.96%` | `97.42 ± 1.68%` | `96.71 ± 5.16%` | `96.89 ± 2.61%` | `96.15 ± 5.27%` | **`96.17 ± 5.27%`** |

![Figure 1 — Coverage vs Actual Visual Edit](figures/fig01_coverage_vs_actual_edit.png)

### 3.2. Kết quả riêng theo 4 điều kiện thời tiết (`A, B, C, D`, `n = 10` mỗi điều kiện)

Nguồn: [`per-condition-summary.csv`](per-condition-summary.csv) và [`paired-comparisons.csv`](paired-comparisons.csv).

| Condition & Metric (`n = 10`) | `V0_orig` | `V0` | `V1` | `V2` | `V3` | `V4` | `Δ(V4−V0)` ($p_{\text{holm}}$) |
|---|---:|---:|---:|---:|---:|---:|---|
| **A — `C_post_B3` (%)** | `43.00` | `43.17` | `44.60` | `49.54` | `50.94` | `50.93` | **`+7.76 pp`** ($p_h = 0.0059$, W/L 10/0) |
| **A — `LPIPS_T`** | `0.0235` | `0.0279` | `0.0312` | `0.0288` | `0.0319` | `0.0319` | `+0.0040` ($p_h = 0.500$) |
| **A — `P2 Overcast vs Sunny`** | `+0.0069` | `+0.0088` | `+0.0090` | `+0.0091` | `+0.0092` | `+0.0093` | `+0.0004` ($p_h = 1.000$) |
| **A — `P3 Overcast vs Sunny`** | `+0.0060` | `+0.0072` | `+0.0075` | `+0.0073` | `+0.0075` | `+0.0075` | `+0.0003` ($p_h = 1.000$) |
| **A — `Blue Sky Frac` (↓)** | `0.3035` | `0.2714` | `0.2614` | `0.2716` | `0.2617` | `0.2617` | `-0.0098` ($p_h = 1.000$) |
| **A — `Cloud Coverage Proxy` (↑)** | `0.6309` | `0.6552` | `0.6589` | `0.6549` | `0.6586` | `0.6586` | `+0.0034` ($p_h = 1.000$) |
| **B — `C_post_B3` (%)** | `37.45` | `35.76` | `37.95` | `59.22` | `63.36` | `63.24` | **`+27.48 pp`** ($p_h = 0.0078$, W/L 9/1) |
| **B — `LPIPS_T`** | `0.0130` | `0.0136` | `0.0139` | `0.0136` | `0.0148` | `0.0146` | `+0.0010` ($p_h = 0.207$) |
| **B — `P2 Rainy vs Clear`** | `-0.0114` | `-0.0116` | `-0.0113` | `-0.0114` | `-0.0114` | `-0.0113` | `+0.0003` ($p_h = 0.973$) |
| **B — `P2 Wet vs Dry Road ROI`** | `-0.0229` | `-0.0230` | `-0.0236` | `-0.0241` | `-0.0240` | `-0.0243` | `-0.0013` ($p_h = 0.076$) |
| **B — `Road Lap Ratio` (≈1 tốt)** | `0.9738` | `0.9749` | `0.9794` | `0.9805` | `0.9804` | `0.9860` | `+0.0111` ($p_h = 0.086$) |
| **C — `C_post_B3` (%)** | `46.49` | `48.02` | `47.61` | `58.86` | `59.19` | `59.17` | **`+11.15 pp`** ($p_h = 0.0176$, W/L 9/1) |
| **C — `LPIPS_T`** | `0.0350` | `0.0264` | `0.0282` | `0.0288` | `0.0305` | `0.0304` | **`+0.0041`** ($p_h = 0.0117$, W/L 9/1) |
| **C — `P2 Twilight vs Day`** | `-0.0215` | `-0.0246` | `-0.0235` | `-0.0244` | `-0.0233` | `-0.0232` | `+0.0014` ($p_h = 0.586$) |
| **C — `Sky b* Mean` (↑ ấm hơn)** | `-3.8208` | `-3.8082` | `-3.7237` | `-3.7425` | `-3.6595` | `-3.6614` | `+0.1469` ($p_h = 0.141$) |
| **C — `Oversat / Orange Cast`** | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` (không lỗi cam giả) |
| **D — `C_post_B3` (%)** | `49.74` | `50.39` | `51.65` | `54.51` | `54.65` | `54.56` | `+4.18 pp` ($p_h = 0.207$, W/L 8/2) |
| **D — `LPIPS_T`** | `0.0253` | `0.0255` | `0.0257` | `0.0267` | `0.0269` | `0.0266` | `+0.0011` ($p_h = 0.240$) |
| **D — `P2 Night vs Darkened Day`** | `-0.0210` | `-0.0209` | `-0.0209` | `-0.0206` | `-0.0207` | `-0.0207` | `+0.0002` ($p_h = 0.615$) |
| **D — `P3 Night vs Darkened Day`** | `-0.0216` | `-0.0215` | `-0.0217` | `-0.0216` | `-0.0215` | `-0.0215` | `-0.0000` ($p_h = 1.000$) |
| **D — `FG L* Mean`** | `18.29` | `18.28` | `18.27` | `18.25` | `18.25` | `18.26` | `-0.021` ($p_h = 0.344$) |

![Figure 2 — End-to-End Weather Fidelity and Preservation](figures/fig02_weather_vs_preservation.png)

---

## 4. Phân rã 2×2 Factorial, Tương tác & Đóng góp của từng thành phần

Nguồn: [`paired-comparisons.csv`](paired-comparisons.csv) và [`factorial-effects.csv`](factorial-effects.csv) (10,000 bootstrap & permutation resamples, Holm-Bonferroni theo từng family).

| Contrast (`All, n = 40`) | `Δ C_post_B3` (pp) | `Δ L_frac` (pp) | `Δ R_frac` (pp) | `Δ LPIPS_T` | `Δ DINOv3` | `Δ P2 Margin` | `Δ Highpass_X` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`V1 − V0`** (Controls trên S1) | `+1.12` ($p_h=.108$) | `+0.85` ($p_h=.780$) | `+0.27` ($p_h=1.0$) | `+0.00142` ($p_h=.372$) | `+0.00002` ($p_h=1.0$) | `+0.00016` ($p_h=1.0$) | `-0.00105` ($p_h=.288$) |
| **`V2 − V0`** (Seg ở 8 ctrl) | **`+11.20`** ($p_h=.0004$) | **`+10.47`** ($p_h=.0004$) | `+0.73` ($p_h=.385$) | `+0.00113` ($p_h=.078$) | **`-0.00058`** ($p_h=.028$) | `+0.00072` ($p_h=.504$) | **`-0.00431`** ($p_h=.0004$) |
| **`V3 − V2`** (Controls trên S4) | `+1.50` ($p_h=.108$) | `+0.94` ($p_h=.780$) | `+0.57` ($p_h=1.0$) | `+0.00155` ($p_h=.372$) | `+0.00004` ($p_h=1.0$) | `-0.00005` ($p_h=1.0$) | `-0.00082` ($p_h=.541$) |
| **`V3 − V1`** (Seg ở 32 ctrl) | **`+11.58`** ($p_h=.0004$) | **`+10.56`** ($p_h=.0004$) | **`+1.02`** ($p_h=.0004$) | **`+0.00126`** ($p_h=.0032$) | **`-0.00056`** ($p_h=.0044$) | `+0.00051` ($p_h=.746$) | **`-0.00407`** ($p_h=.0004$) |
| **`V4 − V3`** (Post-XAI Guard `G3`) | **`-0.06`** ($p_h=.0003$) | **`-0.02`** ($p_h=.0003$) | **`-0.04`** ($p_h=.0009$) | **`-0.00013`** ($p_h=.0018$) | `-0.00005` ($p_h=.465$) | `-0.00002` ($p_h=.852$) | **`+0.00055`** ($p_h=.0003$) |
| **`V4 − V0`** (Full vs Factorial) | **`+12.64`** ($p_h=.0003$) | **`+11.39`** ($p_h=.0004$) | `+1.25` ($p_h=.063$) | `+0.00255` ($p_h=.070$) | `-0.00059` ($p_h=.382$) | `+0.00065` ($p_h=.658$) | **`-0.00458`** ($p_h=.0003$) |
| **`V4 − V0_orig`** (Full vs Core) | **`+12.81`** ($p_h=.0003$) | **`+10.81`** ($p_h=.0004$) | **`+2.00`** ($p_h=.013$) | `+0.00168` ($p_h=.558$) | `-0.00058` ($p_h=.542$) | `+0.00072` ($p_h=.607$) | **`-0.00424`** ($p_h=.0012$) |
| **Tương tác `(V3−V2)−(V1−V0)`** | `+0.38` ($p=.580$) | `+0.09` ($p=.931$) | `+0.29` ($p=.733$) | `+0.00013` ($p=.855$) | `+0.00002` ($p=.855$) | `-0.00021` ($p=.677$) | — |

![Figure 3 — 2x2 Factorial Decomposition](figures/fig03_factorial_decomposition.png)

---

## 5. Phân tích Cơ chế: Vùng mới mở (`6C`) và Hiệu quả Light-only vs `VAE_only` (`6D`)

### 5.1. Vùng chuyển trạng thái quyền (`V4 vs V0`, Section 6C)

Nguồn: [`permission-transitions.csv`](permission-transitions.csv).

| Vùng (`V4 vs V0`) | Số slot (`>0 px`) | Diện tích TB (% Non-UI) | `RGB MAE vs T` | `|ΔEV| vs T` | `% đổi ≥1 RGB` | `% đổi ≥2 RGB` | `% đổi ≥4 RGB` | `% đổi ≥8 RGB` | `Highpass vs T` | `Boundary Jump` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`M_new_L` (`K → L`)** | `33 / 40` | **`11.95%`** | **`1.64`** | `0.076` | `90.5%` | `61.2%` | **`5.0%`** | **`0.1%`** | `0.9990` | `0.0004` |
| **`M_new_R` (`K → R`)** | `19 / 40` | **`0.79%`** | **`7.04`** | `0.216` | `86.9%` | `81.3%` | **`64.8%`** | **`37.8%`** | `0.6970` | `0.0055` |
| **`M_L_to_R` (`L → R`)** | `3 / 40` | `0.73%` | `10.88` | `0.199` | `96.8%` | `95.4%` | `90.0%` | `73.2%` | `0.5304` | `0.0074` |
| **`M_R_to_L` (`R → L`)** | `3 / 40` | `0.44%` | `1.86` | `0.050` | `95.2%` | `87.6%` | `0.0%` | `0.0%` | `0.9933` | `0.0007` |
| **`M_removed` (`L/R → K`)** | `31 / 40` | `0.74%` | `0.00` | `0.000` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.9997` | `0.0003` |
| **`all_L` (toàn bộ `L` của `V4`)** | `39 / 40` | `33.23%` | `1.63` | `0.077` | `91.7%` | `63.4%` | **`3.8%`** | **`0.1%`** | `0.9987` | `0.0005` |
| **`all_R` (toàn bộ `R` của `V4`)** | `40 / 40` | `23.10%` | `7.00` | `0.202` | `96.0%` | `93.1%` | **`79.6%`** | **`48.8%`** | `0.5225` | `0.0031` |

*(Xu hướng trên đối chiếu `V4 vs V0_original` hoàn toàn nhất quán: `M_new_L = 11.87%` có `MAE_T = 1.64`, chỉ `4.8% ≥ 4 RGB` và `0.1% ≥ 8 RGB`; `M_new_R = 1.15%` có `MAE_T = 6.95`, `64.3% ≥ 4 RGB` và `39.6% ≥ 8 RGB`.)*

### 5.2. Chẩn đoán `Light-only` & Đối chứng `VAE_only` (Section 6D)

Nguồn: [`light-only-diagnostics.csv`](light-only-diagnostics.csv) và [`light-only-by-class.csv`](light-only-by-class.csv).

| Nhóm (`V4` & Baseline) | `n` | `h_mean` | `|h − 1|` | `|h_vae − 1|` | `r(h, h_vae)` | `MAE_L vs T` | `MAE_vae vs T` | **Tỷ trọng giải thích bởi VAE** | `L ≥ 4 RGB` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`V0_original` (All)** | `37` | `0.9443` | `0.0558` | `0.0553` | `0.973` | `1.66` | `1.65` | **`97.5%`** | `3.1%` |
| **`V4` (All)** | `39` | `0.9427` | `0.0575` | `0.0566` | **`0.970`** | `1.63` | `1.62` | **`96.2%`** | `3.8%` |
| `V4` — Cond A (Overcast) | `9` | — | `0.0436` | — | — | `1.83` | `1.85` | `93.9%` | `5.3%` |
| `V4` — Cond B (Light Rain) | `10` | — | `0.0562` | — | — | `1.78` | `1.78` | `98.3%` | `6.0%` |
| `V4` — Cond C (Twilight) | `10` | — | `0.0628` | — | — | `1.63` | `1.61` | `96.5%` | `3.4%` |
| `V4` — Cond D (Night) | `10` | — | `0.0662` | — | — | `1.29` | `1.25` | `95.8%` | `0.5%` |

- **Phân tích theo semantic class trong `V4 Light-only`:** `building` (`n=21`, `h=0.9455`, `MAE=1.54`, `3.6% ≥4`), `house` (`n=15`, `h=0.9532`, `MAE=1.49`, `2.0% ≥4`), `tree` (`n=33`, `h=0.9360`, `MAE=1.45`, `4.5% ≥4`), `vegetation` (`n=8`, `h=0.9261`, `MAE=1.73`, `6.0% ≥4`), `road` (`n=17`, `h=0.9466`, `MAE=1.62`, `0.4% ≥4`), `sidewalk` (`n=7`, `h=0.9504`, `MAE=1.61`, `0.9% ≥4`).
- **Kết luận cơ chế:** Vì Differential Diffusion khóa $S_L = 0$ (giữ nguyên latent ở toàn bộ vùng `L` qua tất cả 50 bước khử nhiễu), đầu ra `proposal` tại vùng `L` hầu như chỉ là ảnh `T` đi qua encoder→decoder của SD1.5 VAE (vốn có độ suy giảm độ sáng hệ thống `~4–6%`, tức $h \approx 0.943$). Do đó, dù `S4_cons` mở thêm `21–69%` mặt tiền nhà/cây xanh vào `L` (`A09, B02, B06, B07, B08, C03, D01`), toàn bộ vùng này **gần như "ngủ đông" về mặt thị giác** dưới Stage 3 R4.2 hiện tại!

![Figure 4 — Light-only Effectiveness and VAE-only Diagnostic Control](figures/fig04_light_only_and_vae_control.png)

---

## 6. Kiểm toán An toàn trên 4 Bộ Độc lập (`1,600` điểm) & Đánh giá Trực quan `40 / 40` Slot

### 6.1. Tách biệt rò rỉ quyền (Permission Open) vs Thay đổi pixel thực tế (`|Syn − T| ≥ 4` RGB)

Nguồn: [`safety-audit-historical-3sets.csv`](safety-audit-historical-3sets.csv) và [`safety-audit-r11-3-1-320pt.csv`](safety-audit-r11-3-1-320pt.csv).

| Bộ kiểm toán | Biến thể | Điểm nhạy cảm mở quyền (`L / R`) | `Leak Prec` (%) | `Leak Rec` (%) | **Điểm nhạy cảm thực sự đổi `≥ 4` RGB (vs `T`)** | **Nav UI mở / đổi `≥ 4`** | **Vạch/Sơn đường mở / đổi `≥ 4`** |
|---|---|---:|---:|---:|---:|---:|---:|
| **`R11.1` (480 pts)** | `V0_orig / V0 / V1` | `0 (0/0)` | `—` | `0.00%` | **`0`** | — | — |
| **`R11.1` (480 pts)** | `V2 / V3` | `5–6 (5–6 / 0)` | `4.72–4.95%` | `8.78–9.97%` | **`0`** | — | — |
| **`R11.1` (480 pts)** | **`V4`** | `5 (5/0)` | `4.77%` | `9.49%` | **`0`** | — | — |
| **`R11.2` (320 pts)** | `V0_orig` | `0 (0/0)` | `—` | `0.00%` | `1` *(kế thừa `B09 pt#4`)* | — | — |
| **`R11.2` (320 pts)** | `V2 / V3 / V4` | `1 (1/0)` | `0.28–0.30%` | `0.69%` | **`1`** *(cùng `B09 pt#4`, `0` mới)* | — | — |
| **`R11.3` (480 pts)** | `V0_orig / V0 / V1` | `0 (0/0)` | `0.00%` | `0.00%` | **`0`** | — | — |
| **`R11.3` (480 pts)** | `V2 / V3` | `7–8 (7–8 / 0)` | `4.99–5.89%` | `5.05–5.11%` | **`0`** | — | — |
| **`R11.3` (480 pts)** | **`V4`** | `5 (5/0)` | `4.91%` | `5.01%` | **`0`** | — | — |
| **`R11.3.1` Indep (320 pts)** | `V0_orig / V0` | `21` | `—` | `—` | `9` *(6 `B03`, `C08`, `D02`, `D05`)* | `0/36` (`0`) | `2/29` (`1`) |
| **`R11.3.1` Indep (320 pts)** | `V2 / V3` | `22 / 24` | `—` | `—` | **`11`** *(+2 Nav UI mới: `B05#8`, `B07#1`)* | **`3/36` (`2`)** | `3/29` (`1`) |
| **`R11.3.1` Indep (320 pts)** | **`V4` (+Guard `G3`)** | **`18`** | `—` | `—` | **`8`** *(`0` điểm mới; giảm 1 `B03#4`)* | **`0/36` (`0`)** | **`1/29` (`1`)** |

**Phát hiện an toàn nổi bật:**
- Trên toàn bộ `1,600` điểm kiểm toán có gán nhãn độc lập, **`V2` và `V3` (chưa có `G3`) làm lộ thực tế `2` điểm Navigation UI với sai khác `7–8` mức RGB** (`B05 pt#8: d=7`, `B07 pt#1: d=8`).
- Khi bật **Post-XAI Guard `G3` (`V4`)**, **cả 2 lỗi Navigation UI này giảm về `d = 0`**, tỷ lệ bảo vệ trọng số Nav+Marking đạt **`97.62%`** (ngang/nhỉnh hơn `V0_original = 97.61%`), và **số điểm nhạy cảm mới bị sửa thực tế `≥ 4` RGB của `V4` trên cả `1,600` điểm là đúng `0`!**

![Figure 5 — Safety Audit Permission vs Actual Pixel Change](figures/fig05_safety_permission_vs_actual_edit.png)

### 6.2. Kiểm tra trực quan toàn bộ `40 / 40` slot & Crop `1:1` Native

> **Lưu ý minh bạch phương pháp:** Toàn bộ `40 / 40` board so sánh và crop `1:1` native đã được agent trực tiếp kiểm tra và ghi log tại [`visual-review.csv`](visual-review.csv). Tuy nhiên, **kiểm tra trực quan của agent KHÔNG thay thế đánh giá của con người (human review)**; người dùng có thể mở [`index.html`](index.html) ở chế độ **Blind Review Mode** (ẩn danh ngẫu nhiên `Candidate A–F` theo từng slot) rồi bấm **Reveal ID** để tự đánh giá khách quan.

Tóm tắt phân loại trực quan `V4 vs V0` trên `40 / 40` slot:
- **Cải thiện thời tiết rõ rệt nhờ 32 controls (`3` slot):** `A04` (Sri Lanka — khôi phục bầu trời u ám từ `LPIPS_T 0.000 → 0.034`), `A03` (Greenland — mây u ám đầy hơn `0.049 → 0.069`, DINO `+0.0018`), `C01` (Curaçao — khôi phục ánh mây hoàng hôn `0.064 → 0.079`).
- **Cải thiện an toàn rõ rệt nhờ Post-XAI Guard `G3` (`3` slot tiêu biểu + 23 slot nhỏ):** `B04` (Hong Kong — khóa `4,379 px` vạch kép màu vàng), `D04` (Montenegro — khóa `5,230 px` vạch/bó vỉa), `D08` (Uruguay — khóa `1,865 px` bó vỉa sơn đen-vàng).
- **Mở rộng `M_new_L` rất lớn nhưng gần như không đổi bằng mắt thường (`~26` slot):** `B06` (`+69.2% newL`), `B08` (`+57.5% newL`), `B07` (`+52.2% newL`), `B02` (`+31.3% newL`), `C03` (`+29.1% newL`), `A09` (`+21.4% newL`), `D01` (`+19.3% newL`), `B05` (`+19.1% newL`), `C09` (`+17.2% newL`) — xác nhận trực quan phát hiện `VAE_only` ở Section 5.2.
- **Suy thoái / nhiễu mới nhỏ cần trung thực ghi nhận (`2` slot):**
  - **`C07` (Dominican Republic):** `OneFormer` gán khe trời mảnh có dây điện trên cao ở góc trên trái vào `sky` (`M_new_R = +4.4%`), làm mờ/nhòe nhẹ một vài đoạn dây điện mảnh (`DINO: 0.986 → 0.983`); tuy nhiên vỉa hè trái đổi bóng tối hợp lý hơn và hàng rào/cổng trắng vẫn sắc nét ở crop 1:1.
  - **`A06` (North Macedonia):** khe trời sau tán cây và dây điện (`M_new_R = +2.0%`) giúp bầu trời u ám hơn nhưng xuất hiện lấm tấm nhỏ `1–2 px` sát tán lá/dây điện ở crop 1:1.
- **Lỗi cố hữu kế thừa từ R4.2 (không do `V4` gây ra):** bóng nắng gắt trên núi (`A03`, `D03`) vẫn bị giữ do `K_semantic`, đường khô ở `B08` và phố ban ngày tối đi ở `D01/D06` vẫn giữ nguyên vì Stage 3 R4.2 đóng băng.

### 6.3. Ảnh minh họa trực tiếp theo 4 điều kiện (nhúng trực tiếp trên GitHub)

#### Condition A — Overcast: `A04` (32-control khôi phục bầu trời từ `L → R`) & `A08` (`+10.9% newL` an toàn nhưng ngủ đông)
![A04 Board](highlights/A04_board.jpg)
![A08 Board](highlights/A08_board.jpg)
![A08 Native 1:1 Crop](highlights/A08_crop_1to1.jpg)

#### Condition B — Light Rain: `B04` (Guard `G3` khóa `4,379 px` vạch vàng Hong Kong) & `B06` (`+69.2% newL` gần như không đổi mắt thường)
![B04 Board](highlights/B04_board.jpg)
![B04 Native 1:1 Crop](highlights/B04_crop_1to1.jpg)
![B06 Board](highlights/B06_board.jpg)

#### Condition C — Twilight: `C01` (32-control khôi phục ánh mây hoàng hôn) & `C07` (phát hiện trung thực: vỉa hè tối hơn nhưng dây điện góc trên trái nhòe nhẹ)
![C01 Board](highlights/C01_board.jpg)
![C07 Board](highlights/C07_board.jpg)
![C07 Native 1:1 Crop](highlights/C07_crop_1to1.jpg)

#### Condition D — Night: `D04` (Guard `G3` khóa `5,230 px` + vỉa hè `M_new_R`) & `D08` (bảo toàn cờ Uruguay & bó vỉa vàng-đen `1,865 px`)
![D04 Board](highlights/D04_board.jpg)
![D04 Native 1:1 Crop](highlights/D04_crop_1to1.jpg)
![D08 Native 1:1 Crop](highlights/D08_crop_1to1.jpg)

---

## 7. Hạch toán Chi phí GPU UIT & Hiệu quả Deduplication

Nguồn: [`gpu-accounting.csv`](gpu-accounting.csv) (trích xuất trực tiếp từ `sacct` trên `h200node01`, QoS `mig1-18`).

| Slurm JobID | Job Name | State | Exit | Wall Time | MIG-18GB GPU-Hours | Mục đích |
|---|---|---|---:|---:|---:|---|
| `522567` | `r11-4-mdl` | COMPLETED | `0:0` | `00:00:10` | `0.0000` | Đồng bộ `OF_ADE` (`SHA-256` verified) lên `h200node01:/tmp` |
| `522568` | `r11-4-smk` | **FAILED** | `1:0` | `00:13:36` | `0.2267` | Smoke 4 slot lần 1 (xong cache S1–S3; lỗi S4 do thiếu `dinov3-local-index.json`) |
| `522569` | `r11-4-smk` | COMPLETED | `0:0` | `00:04:50` | `0.0806` | Smoke 4 slot đạt chuẩn (4/4 parity & invariants, gộp đọc-chỉ `dinov3` index) |
| `522571` | `r11-4-s0of3` | COMPLETED | `0:0` | `00:34:39` | `0.5775` | Shard 0/3 (14 slot S1–S3 cache; `37` new proposals, `47` hits) |
| `522572` | `r11-4-s1of3` | COMPLETED | `0:0` | `00:34:28` | `0.5744` | Shard 1/3 (13 slot S1–S3 cache; `39` new proposals, `39` hits) |
| `522573` | `r11-4-s2of3` | COMPLETED | `0:0` | `00:38:38` | `0.6439` | Shard 2/3 (13 slot S1–S3 cache; `49` new proposals, `29` hits) |
| `522581` | `r11-4-run` | COMPLETED | `0:0` | `00:38:09` | `0.6358` | Tổng hợp đủ 40 slot (100% cache hit S1–S3, Stage 4 GPU metrics + viz export) |
| `522570/84/85` | `get/cln` | COMPLETED | `0:0` | `00:00:05` | `0.0000` | Kéo tarball (SHA-256 verified) và dọn sạch `/tmp/geocera-r11-4-*` |
| **TỔNG CỘNG** | **6 GPU Jobs** | **5 OK / 1 FAIL** | — | **`02:44:20`** | **`2.7389`** | **Tổng chi phí thực tế kể cả job smoke lỗi `522568`** |

- **Hiệu quả deduplication:** Chỉ cần chạy **`142 / 240` proposal diffusion duy nhất** (`98` cache hits = tiết kiệm **`40.8%`** thời gian diffusion) và **`193 / 240` lượt Stage 4 GPU eval** (`47` cache hits). Peak VRAM: OneFormer `6.43 GB`, StreetCLIP `1.72 GB`, Stage 4 (`LPIPS+DINOv3+Depth+StreetCLIP`) `3.58 GB` — hoàn toàn vừa vặn MIG 18GB.

![Figure 6 — Compute Efficiency and Deduplication](figures/fig06_runtime_and_dedup.png)

---

## 8. Trả lời trực tiếp 12 Câu hỏi Nghiên cứu (`Q1–Q12`)

- **Q1 — Tăng `+12.64 pp` editable coverage (`V4 − V0`) có chuyển thành thay đổi hình ảnh thực tế không?**
  **Rất hạn chế dưới Stage 3 R4.2 đóng băng.** Dù `C_post_B3` tăng `+12.64 pp` ($p_h = 0.0003$), `90.1%` phần tăng nằm ở `M_new_L` (`11.95%` non-UI) nơi chỉ **`5.0%`** pixel đổi `≥ 4` RGB (`MAE_T = 1.64`). Chỉ phần nhỏ `M_new_R` (`0.79%` non-UI) thực sự tạo biến đổi rõ (`64.8% ≥ 4` RGB, `MAE_T = 7.04`), dẫn tới `ΔLPIPS_T` toàn cục chỉ `+0.00255` ($p_h = 0.070$).
- **Q2 — Chất lượng thời tiết của 4 điều kiện A/B/C/D có cải thiện không?**
  **Không có cải thiện tổng thể có ý nghĩa thống kê trên bất kỳ điều kiện nào.** Mọi metric thời tiết `P2/P3` và vật lý CIELAB/ROI trên `V4 − V0` đều có $p_{\text{holm}} > 0.05$ (`A`: Overcast `+0.0004`, Blue Sky `-0.98 pp`; `B`: Rainy `+0.0003`, Wet Road ROI `-0.0013`; `C`: Twilight `+0.0014`, Sky `b* +0.15`; `D`: Night vs Darkened Day `+0.0002`, FG `L* -0.02`). Chỉ có cải thiện cục bộ ở 3 slot (`A03, A04, C01`) nhờ 32 controls ổn định bầu trời.
- **Q3 — Thành phần nào đóng góp thực sự trong 2×2 Factorial (`Segmentation` vs `32 Controls` vs `Interaction`)?**
  **Hai yếu tố cộng tính (tương tác 2×2 gần `0`, mọi $p \ge 0.135$).** `S4_cons` tạo `+11.20 / +11.58 pp` coverage (chủ yếu `L`), nhưng lại gây giảm rất nhẹ `DINOv3` (`-0.00058`, $p_h = 0.028$) và `highpass_corr` (`-0.0043`, $p_h = 0.0004$). `32 controls` chỉ đổi trung bình `+1.12 / +1.50 pp` coverage nhưng mang lại **cải thiện thị giác rõ nhất** khi ngăn lật bầu trời sai (`A04, A03, C01`) với gần như `0` suy giảm `DINOv3` (`+0.00002` / `+0.00004`, $p_h = 1.0$).
- **Q4 — Vai trò thực tế của Post-XAI Guard `G3` (`V4 − V3`) trên ảnh sinh là gì?**
  **Hiệu quả cao và chi phí gần bằng `0`.** `G3` chỉ giảm `-0.057 pp` coverage (`21,445 px` trên `26/40` slot), `0` StreetCLIP forward bổ sung, **tăng `highpass_corr_non_ui_X` (`+0.00055`, $p_h = 0.0003$)**, giảm `boundary_halo` ($p_h = 0.0006$) và `grid_seam_residual` ($p_h = 0.044$), đồng thời xóa sạch `2/2` ca Navigation UI bị sửa thực tế `≥ 4` RGB (`B05#8, B07#1`) và bảo vệ vạch vàng Hong Kong (`B04`), bó vỉa Montenegro (`D04`) và Uruguay (`D08`).
- **Q5 — `V4` có bảo toàn bằng chứng địa lý không?**
  **Có.** `DINOv3 = 0.9878` (`Δ = -0.00059`, $p_h = 0.382$), `Depth = 0.9888` (`Δ = -0.00146`, $p_h = 0.101$), `P2 margin = 0.0355` (`+0.00065`, $p_h = 0.658$), `P3 margin = 0.0437` (`-0.00017`, $p_h = 1.0$), `Keep error = 0` (`40/40`), `UI error = 0` (`40/40`). Không suy diễn tương đương tuyệt đối vì `p > 0.05` (n=40), nhưng biên độ chênh lệch thực tế $< 0.001$.
- **Q6 — Tại sao rò rỉ quyền ở `R11.1/R11.3` không dẫn đến điểm nhạy cảm bị sửa `≥ 4` RGB?**
  Bởi vì **100% các điểm rò rỉ quyền mới của `S4_cons` trong `R11.1` (`5/5`) và `R11.3` (`5/5`) đều rơi vào `Light-only (L)` (`R = 0`)**, nơi mức đổi RGB thực tế chỉ `~1.6 / 255` (chủ yếu do VAE) — nên **`0` điểm nào đạt `≥ 4` RGB**! Ngược lại, khi một điểm nhạy cảm thực sự bị sửa `≥ 4` RGB, nó tập trung ở vùng `R` (hoặc nav chevron trên mặt đường gần `R` ở `V2/V3`, đã bị `G3` chặn hoàn toàn ở `V4`).
- **Q7 — `Light-only` hiện tại trong R4.2 có thực sự đang relight tiền cảnh không?**
  **KHÔNG.** Đối chứng `VAE_only` chứng minh **`96.2%` biến đổi pixel trong `L` của `V4` (và `97.5%` ở `V0_original`) đến từ suy hao tái tạo của SD1.5 VAE ở `0` UNet step** (`h ≈ 0.943`, `r(h, h_vae) = 0.970`). Đóng góp chiếu sáng thực từ UNet diffusion trong `L` chỉ `< 4%` (`< 0.1` mức RGB trung bình)!
- **Q8 — Sự khác biệt giữa `V0_original` và `V0` có ý nghĩa phương pháp gì?**
  `V0_original` (seed lịch sử) và `V0` (mask-CRN `rep=0`) chỉ trùng `18/40` permission maps và `8/40` output hashes, khiến `A02` lệch `0.055 LPIPS_T` và `C09` lệch `0.075 LPIPS_T`. Tách riêng hai baseline chứng minh việc dùng **32 controls** là cần thiết để triệt tiêu biến động seed, và ngăn việc quy nhầm nhiễu 8-control cho segmentation.
- **Q9 — Có lỗi thị giác mới nào phát sinh từ `S4_cons` khi chạy diffusion không?**
  **Có 2 ca nhẹ trên dây điện/tán lá (`C07` và `A06`)** do OneFormer gán khe trời mảnh chứa dây điện trên cao vào `sky` (`M_new_R`). Đây là một đánh đổi có thật của dense fallback ở vùng dây mảnh, không phải lỗi nghiêm trọng về địa lý nhưng cần ghi nhận trung thực (có thể xử lý nhẹ bằng morphological opening cho dense sky mảnh ở bước tích hợp sau nếu cần).
- **Q10 — `P2` và `P3` StreetCLIP có cho kết luận nhất quán không?**
  **Hoàn toàn nhất quán** trên tất cả 4 điều kiện và toàn bộ 40 slot: cả `P2` lẫn `P3` đều cho thấy `V4` bảo toàn margin địa lý (chênh lệch `< 0.0007`, $p_h \ge 0.60$) và không tạo cải thiện thời tiết đáng kể trên A/B/C/D ($p_h \ge 0.17$).
- **Q11 — Chi phí tính toán bổ sung của `V4` có xứng đáng dưới Stage 3 R4.2 đóng băng không?**
  **Chưa xứng đáng nếu giữ nguyên Stage 3 R4.2 (`S_L = 0`)** vì thêm OneFormer (`~1.6s/ảnh`) + tăng Stage 2 lên 32 controls (`~4×` StreetCLIP forwards) nhưng chỉ tăng `LPIPS_T` thêm `+0.00255` và gần như không đổi chất lượng thời tiết. Tuy nhiên, chi phí này **hoàn toàn xứng đáng nếu đi kèm một cơ chế relighting thực sự trên vùng `L`** (vốn chiếm `33.62%` non-UI).
- **Q12 — Đề xuất kiến trúc & hướng đi tiếp theo (Go/No-Go & Round 12)?**
  1. **Giữ R4.2 làm baseline chính thức hiện hành** (chưa tích hợp `V4` vào core và chưa mở 48 ảnh held-out / classifier / pilot).
  2. **Chốt `V4` (`S4_cons + 32 controls + G3`) làm nền Stage 1+2 tiêu chuẩn cho thực nghiệm Round 12** (không cần tiếp tục đầu tư thêm vào segmentation như SAM4UDASS ở thời điểm này, vì nút thắt diện tích đã mở tới `57%` mà chưa được Stage 3 tận dụng!).
  3. **Mục tiêu trọng tâm Round 12:** Thay thế cơ chế `Light-only` thụ động (`S_L = 0` bị chi phối `96%` bởi VAE) bằng **Structure-Preserving Relighting / Photometric Modulation trực tiếp trên vùng `L` (`33.62%` non-UI)** kết hợp giữ nguyên Hard Keep (`K`) và bằng chứng địa lý, để chuyển hóa phần `+11.4 pp` tiền cảnh đã mở an toàn ở `V4` thành cải thiện ánh sáng, độ ẩm và bóng đổ thực sự cho cả 4 điều kiện A/B/C/D.

---

## 9. Danh mục Artifact trong Thư mục Báo cáo

- [`README.md`](README.md) — Báo cáo khoa học tiếng Việt (file này).
- [`index.html`](index.html) — Gallery tương tác 40 slot có **Blind Review Mode**, **Reveal ID**, thanh trượt Before/After, zoom `1:1` native (`1536×662`) và bản đồ chẩn đoán (`K/L/R`, Newly Editable, Strength, `|ΔRGB|`, `|ΔEV|`).
- [`reproducibility.json`](reproducibility.json), [`repro-parity-check.csv`](repro-parity-check.csv), [`gpu-accounting.csv`](gpu-accounting.csv) — Toàn bộ checksum, parity 40/40 và hạch toán `sacct`.
- [`per-slot-metrics.csv`](per-slot-metrics.csv), [`per-condition-summary.csv`](per-condition-summary.csv), [`paired-comparisons.csv`](paired-comparisons.csv), [`factorial-effects.csv`](factorial-effects.csv) — Số liệu gốc và thống kê paired/2×2 factorial.
- [`permission-transitions.csv`](permission-transitions.csv), [`light-only-diagnostics.csv`](light-only-diagnostics.csv), [`light-only-by-class.csv`](light-only-by-class.csv) — Số liệu Section 6C & 6D (`VAE_only`).
- [`safety-audit-historical-3sets.csv`](safety-audit-historical-3sets.csv), [`safety-audit-r11-3-1-320pt.csv`](safety-audit-r11-3-1-320pt.csv), `audit-points-*.csv` — 4 bộ kiểm toán an toàn (`1,600` điểm).
- [`visual-review.csv`](visual-review.csv) — Log đánh giá trực quan đủ `40 / 40` slot.
- `figures/` (`6` biểu đồ), `boards/` (`40` board so sánh `3×4`), `highlights/` (`16` slot tiêu biểu + crop `1:1`), `viz/` (`40` thư mục ảnh native + bản đồ chẩn đoán).

---

## 10. Hiệu đính Khoa học (Round 11.5 Audit Errata)

> [!NOTE]
> Các file CSV gốc của Round 11.4 được giữ nguyên chỉ-đọc để bảo toàn lịch sử thực nghiệm. Trong quá trình kiểm toán Round 11.5 (xem chi tiết tại [`../phase5-refinement-round11-5/README.md`](../phase5-refinement-round11-5/README.md#6-m%E1%BB%A5c-91--hi%E1%BB%87u-%C4%91%C3%ADnh-khoa-h%E1%BB%8Dc-round-114-errata-audit)), bốn điểm cần được diễn giải chuẩn xác hơn như sau:
>
> 1. **Mẫu số chung cố định `Ω \ U_guard`:** Trong bảng Round 11.4, `V0_original/V0/V1` dùng mẫu số `Ω \ U_orig` (`44.175%`) còn `V2/V3/V4` dùng `Ω \ U_guard` (`56.979%`), làm lệch hiệu số `+0.367 pp`. Khi tính lại toàn bộ `V0_original, V0–V4` trên cùng mẫu số `Ω \ U_guard` ([`r11-4-errata-common-denom-summary.csv`](../phase5-refinement-round11-5/r11-4-errata-common-denom-summary.csv), [`r11-4-errata-common-denom-paired.csv`](../phase5-refinement-round11-5/r11-4-errata-common-denom-paired.csv)): `V0_original = 44.542%`, `V0 = 44.706%`, `V1 = 45.836%`, `V2 = 55.535%`, `V3 = 57.036%`, `V4 = 56.979%`; hiệu số paired chính xác là **`V4 − V0_original = +12.437 pp`** (`95% CI [+7.692, +17.725]`, `p = 0.0001`) và **`V4 − V0 = +12.273 pp`** (`p = 0.0001`).
> 2. **Diễn giải tỷ số `VAE_only` (`96.2%`):** Đây là tỷ số sai số tuyệt đối chuẩn hóa `MAE(VAE_only, T) / MAE(F, T)` trên vùng `L`, không phải phép phân rã nhân quả tuyến tính do SD1.5 VAE là phi tuyến; kết luận `Light-only` thụ động ở `S_L = 0` hầu như không tạo relighting từ UNet vẫn giữ nguyên nhờ `r(h, h_vae) = 0.970`.
> 3. **Phân biệt `0` điểm nhạy cảm mới bị sửa `≥ 4` RGB với rò rỉ quyền tồn dư:** `V4` không tạo thêm điểm nhạy cảm nào bị sửa `≥ 4` RGB trên các bộ lịch sử, nhưng vẫn tồn tại rò rỉ quyền tồn dư ở mức mask (`5` điểm ở `R11.1`, `4` ở `R11.2`, `6` ở `R11.3`, `18` ở `R11.3.1`, chủ yếu tại `L`).
> 4. **Điểm biên `C08 pt#1 (459, 149)`:** Xác minh trực tiếp tọa độ pixel nằm ngay ranh giới tiếp giáp đầu tượng Nhân Sư – bầu trời (`1–2 px` dịch biên raster hóa), không phải việc `V4` mở phần thân tượng Nhân Sư.
