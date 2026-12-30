# GeoCERA Round 11.8 — Tóm tắt điều hành (Executive Summary)

**Kết luận tổng quát:** **`CONDITIONAL PASS — Đạt điều kiện tích hợp theo giai đoạn (Opt-in `refined_v2`, KHÔNG thay thế mặc định `legacy_v1` vô điều kiện).`**

## 1. Bối cảnh & Tính toàn vẹn kiểm định

- **Mục tiêu:** Kiểm định tổng quát hóa độc lập cấu hình đóng băng **`I6`** của Round 11.7 (`S4_cons + M4 + Wide/Low-Sat/Faded Paint + Post-XAI U_nav + Post-XAI Thin-B0 + Routing-only S3`, **OCR OFF**, Stage 2 XAI 32-control đóng băng) trên **160 ảnh nguồn huấn luyện hoàn toàn mới (`V-A01..V-D40`)** phủ đủ **63/63 quốc gia** (`max ≤ 3 ảnh/quốc gia`, `64 Tail / 96 Medium`, `40/40/40/40` condition `A/B/C/D`), **tuyệt đối không tuning**.
- **Pre-registration:** Đã khóa và commit (`c47758e`) **trước khi chạy bất kỳ inference nào trên UIT**, kèm kiểm toán độc lập toàn bộ `1,323` nguồn (`0` trùng Dev-40, `0` rò rỉ Val/Test, `0` trùng/gần trùng trong 160 nguồn, cách ly 5 cặp near-duplicate nội bộ).
- **Historical Parity:** Tái lập bit-exact **`40/40`** cho `I0`, `I1`, `I6` và `S3` trên tập Dev-40 của Round 11.7 (`job 530204`).
- **Bất biến an toàn cứng:** **`480/480`** lượt kiểm tra PASS — `U0 loss = 0 px`, `P_immutable loss = 0 px`, `P_other_T1 loss = 0 px`, `0` file core bị sửa.

## 2. Kết quả định lượng cốt lõi trên 160 nguồn unseen (`All_160`)

| Chỉ số | `B_original` | `B_original_32` | `I0` (V4/M0) | `I1` (M4) | **`I6` (Frozen)** | `I6 − B_orig` | `I6 − I0` | Đạt mục tiêu? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Editable `Ω\U0` (%)** | 46.18% | 48.27% | 57.19% | 58.84% | **58.75%** | **+12.56 pp** (`p_H=0.0003`) | **+1.56 pp** (`p_H=0.0006`) | **PASS** (`≥ +8.0 pp`) |
| **Macro-country `E_u0`** | 44.94% | 47.01% | 55.73% | 57.55% | **57.38%** | **+12.44 pp** | **+1.65 pp** | **PASS** |
| **Editable `Ω\U_union`** | 46.23% | 48.32% | 57.24% | 58.89% | **58.81%** | **+12.58 pp** (`p_H=0.0003`) | **+1.57 pp** (`p_H=0.0006`) | **PASS** |
| **Road Editable (%)** | 46.55% | 49.92% | 57.39% | 65.94% | **65.30%** | **+18.75 pp** (`p_H=0.0003`) | **+7.91 pp** (`p_H=0.0026`) | **PASS** (`≥ +5.0 pp`) |
| **Boundary / 1k Edit** | 150.26 | 147.71 | 159.90 | 82.07 | **74.01** | **−76.25** (`p_H=0.0003`) | **−85.89 (−53.7%)** (`p_H=0.0003`) | **PASS** (2.01× Dev-40) |
| **Road Keep CC / MP** | 500.8 | 514.9 | 576.2 | 534.3 | **534.9** | +34.09 (`p_H=0.7579`) | **−41.32 (−7.2%)** (`p_H=0.6596`) | **MISS** (mục tiêu `−25%`) |
| **Set A HT Marking Recall (L3)** | 83.24% | — | 67.19% | 72.74% | **74.66%** | −8.58 pp | **+7.47 pp** | **PASS** (vượt biên `−3 pp`) |
| **Combined Thin Recall (L3)** | 83.78% | — | 45.95% | 45.95% | **89.19%** | +5.41 pp | **+43.24 pp** | **PASS** (`≥ +5 pp`) |
| **CPU tăng thêm (1,323 ảnh)** | — | — | — | — | **0.977 CPU-h** | — | — | **PASS** (`≤ 3.0 CPU-h`) |

- **Tách hiệu ứng Stage 1 vs 32 controls (`B_original_32`):** `I6 − B_original_32 = +10.48 pp` (`p_H = 0.0002`, `138/8/14`), chứng minh **83.4%** mức tăng phủ chỉnh sửa đến từ Stage 1 thực chất, chỉ **16.6%** (`+2.09 pp`) đến từ việc nâng 8 → 32 control.

## 3. Ba phát hiện giới hạn nghiêm trọng ngoài mẫu (Lý do chọn `CONDITIONAL PASS`)

1. **Độ suy giảm tổng quát hóa mật độ Keep-CC (`cc_per_mp_road`):** Trên Dev-40 giảm `−196.9 CC/MP` (`−31%`), nhưng trên Val-160 chỉ giảm `−41.3 CC/MP` (`−7.2%`, `p_H = 0.6596`), tỷ lệ giữ lại `21.0%`, dù biên răng cưa (`boundary_len_per_1k_editable`) giảm mạnh gấp đôi (`−53.7%`). Nguyên nhân: ảnh đường hẹp/Tail có nhiều lỗ nhỏ bảo vệ hợp lệ & FP từ nhánh `wide_or_faded_new`.
2. **FP cao của nhánh `wide_or_faded_new` ở cấp component (`73.91%`, `68/92` là nền đường sáng/bê tông)** dù ở cấp điểm vẫn giúp nâng marking recall (`+7.35 pp` trên `I1` ở Combined Unweighted). Trái lại, **`nav_ui_pred` đạt precision `95.08%` (`58/61`)** và **`thin_b0_pred` đạt `52.17%` (`36/69`)**.
3. **12 điểm hồi quy chí mạng (`I6` vs `I0` trên 3,200 điểm kiểm toán mù; 9 nguồn; 7 `HIGH_INPAINT` trên 6 nguồn)** — phát hiện **2 cơ chế lỗi ngoài mẫu hoàn toàn mới**:
   - *Mũi xe / giá nóc xe thu thập Google Street View (`V-B22#6`, `V-B25#16`)* ở dải đáy bị OneFormer gán nhầm thành `road` và bị Stage 2 lật sang `INPAINT`.
   - *Khe hở 10px ngoài `U0` giữa minimap và nút `GUESS` (`V-C02#6`, `V-C11#6/#18`)* bị thả ra `INPAINT`.
   - Ngoài ra có `1` vạch biên trắng tương phản rất thấp (`V-D03#7`), `1` xe đỗ xa (`V-B18#16` do lật XAI gián tiếp), `1` hầm tối Montenegro bị `S3` bỏ sót (`V-D27`, kèm dấu X bán trong suốt `KEEP→LIGHT`), và `V-A01` (dấu X phối cảnh `KEEP→LIGHT`).
   - Dù vậy, `I6` đồng thời **cứu lại `27` điểm địa lý quan trọng về `KEEP`** (tỷ lệ cứu/mất **`2.25 : 1`** so với `I0`, vượt xa `I1` chỉ `6 : 17`).

## 4. Khuyến nghị bước tiếp theo

- **Sẵn sàng tích hợp có kiểm soát** vào core dưới dạng profile tùy chọn **`stage1_profile = "refined_v2"`** (song song giữ nguyên **`legacy_v1`** để bảo toàn tái lập Phase 4/5/6), kèm 4 miếng vá mục tiêu trước khi nâng làm mặc định: (i) khóa dải nadir xe chụp Street View đáy khung, (ii) vá khe hở 10px `U0` quanh nút `GUESS`, (iii) siết ngưỡng tương phản nhánh `wide_or_faded_new` hoặc để tùy chọn cờ cấu hình, và (iv) xem xét cải tiến độ ổn định Stage 2 XAI (`τ_floor` / anchor CRN) ở một vòng thiết kế riêng.
- **Chưa tích hợp vào core trong Round 11.8**; chưa chạy Stage 3 generation mới hay Phase 6 classifier.
