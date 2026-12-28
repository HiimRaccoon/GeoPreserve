# Round 11.7 Experiment A — Hiệu đính Forensic Round 11.6 (`errata-round11-6/README.md`)

> **Nguyên tắc bất biến:** Toàn bộ CSV, annotation và mask lịch sử trong `reports/phase5-refinement-round11-6/` được giữ nguyên **100% chỉ đọc (read-only)**. Tài liệu này và các bảng `corrected-*.csv` tại đây tái lập độc lập từ dữ liệu gốc và bổ sung đánh giá 4 tầng nhằm khắc phục các thiếu sót được phát hiện trong vòng review sau Round 11.6.

---

## 1. Kiểm tra toàn vẹn dữ liệu gốc (A1)

- Join theo khóa `(sample_id, point_index)` trên `blinded-audit-points.csv` (`836` điểm) và `blinded-audit-annotations.csv` (`836` nhãn): **`0` khóa trùng**, **`0` khóa thiếu**, **`0` tọa độ ngoài biên**, **`0` sai lệch** so với lossless `mask_M0.png` / `mask_M4.png`.
- Số slot biểu diễn: **`39/40`** (`D07` không có mặt đường), **`40` ảnh nguồn duy nhất** (`12` Calibration + `28` Locked Eval; `0` ảnh trùng giữa các slot).
- **Hiệu đính số lượng điểm theo split (bổ sung rõ so với README Round 11.6 cũ):**
  - `All_40`: **`836` tổng điểm** = `733` nhị phân (`82` vạch/sơn thật + `651` nền) + `51` `UI` + `52` `OTHER_PROTECTED`.
  - `Calibration_12`: **`232` tổng điểm** = `211` nhị phân (`24` vạch/sơn thật + `187` nền) + `9` `UI` + `12` `OTHER_PROTECTED`.
  - `Locked_Eval_28`: **`604` tổng điểm** = `522` nhị phân (`58` vạch/sơn thật + `464` nền) + `42` `UI` + `40` `OTHER_PROTECTED`.

---

## 2. Hiệu đính cốt lõi: Tách 4 tầng đánh giá & Lỗ hổng logger `failure-cases.csv` (A2 & A3)

Trong Round 11.6, logic ghi nhận `failure-cases.csv` dùng điều kiện `if pt["M0_prot"] and (not pt[f"{v}_prot"]):`. Điều kiện này **chỉ bắt Direct Stage 1 Release (`D_v(p)`)** mà **bỏ sót Indirect Stage 2 Release (`I_v(p) = (L_v(p) ∨ R_v(p)) ∧ ¬D_v(p)`)**.

### 2.1. Đối chiếu 4 tầng trên 82 điểm dương tính vạch/sơn thật (All-40, Unweighted)

| Variant | Layer 1: Raw Marking (`_mark`) | Layer 2: Stage 1 Combined (`_prot`) | Layer 3: Immutable (`in_P_immutable`) | Layer 4: Final `KEEP` (`_cap`) | Final `LIGHT` | Final `INPAINT` | Newly `K->L` | Newly `K->R` | Newly Recovered (`L/R->K`) | Net `KEEP` Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`M0`** | `61/82` (`74.4%`) | `66/82` (`80.5%`) | `29/82` (`35.4%`) | **`75/82` (`91.5%`)** | `4` | `3` | `0` | `0` | `0` | `0` |
| `M1` | `61/82` (`74.4%`) | `66/82` (`80.5%`) | `29/82` (`35.4%`) | `75/82` (`91.5%`) | `4` | `3` | `0` | `0` | `0` | `0` |
| `M2` | `54/82` (`65.9%`) | `60/82` (`73.2%`) | `29/82` (`35.4%`) | `69/82` (`84.1%`) | `9` | `4` | `9` | `1` | `4` | `-6` |
| `M3` | `59/82` (`72.0%`) | `65/82` (`79.3%`) | `29/82` (`35.4%`) | `73/82` (`89.0%`) | `7` | `2` | `6` | `1` | `5` | `-2` |
| **`M4`** | **`62/82` (`75.6%`)** | **`68/82` (`82.9%`)** | `29/82` (`35.4%`) | **`76/82` (`92.7%`)** | **`5`** | **`1`** | **`5`** | **`1`** (`B09#4`!) | **`7`** | **`+1`** |
| `M5` | `52/82` (`63.4%`) | `58/82` (`70.7%`) | `29/82` (`35.4%`) | `68/82` (`82.9%`) | `10` | `4` | `9` | `3` | `5` | `-7` |
| `M6` | `52/82` (`63.4%`) | `58/82` (`70.7%`) | `29/82` (`35.4%`) | `68/82` (`82.9%`) | `10` | `4` | `9` | `3` | `5` | `-7` |
| `M0-D` | `42/82` (`51.2%`) | `52/82` (`63.4%`) | `29/82` (`35.4%`) | `66/82` (`80.5%`) | `11` | `5` | `10` | `3` | `4` | `-9` |
| `M2-S` | `58/82` (`70.7%`) | `64/82` (`78.0%`) | `29/82` (`35.4%`) | `72/82` (`87.8%`) | `8` | `2` | `7` | `1` | `5` | `-3` |
| `M0-U` | `0/82` (`0.0%`) | `29/82` (`35.4%`) | `29/82` (`35.4%`) | `51/82` (`62.2%`) | `21` | `10` | `21` | `7` | `4` | `-24` |

**Xác minh khớp 100% số liệu đối chiếu của reviewer:**
- `M0`: **`75 KEEP / 4 LIGHT / 3 INPAINT`** (tổng `82`).
- `M4`: **`76 KEEP / 5 LIGHT / 1 INPAINT`** (tổng `82`).
- `M4` khôi phục **`7` điểm vạch/sơn thật** từ `LIGHT/INPAINT -> KEEP` (nhiều hơn số điểm mất mới `5 K->L + 1 K->R = 6` -> **Net `+1 KEEP`**, đồng thời giảm tổng `INPAINT` từ `3 -> 1`), **NHƯNG** vẫn có đúng **`1` ca mới `KEEP -> INPAINT` là `B09#4`** do Stage 2 indirect flip! Vì vậy tuyên bố `"0 điểm vạch đường thật chuyển Keep -> Inpaint"` của Round 11.6 là **KHÔNG CHÍNH XÁC** ở tầng final permission và chính thức được hiệu đính tại đây.

### 2.2. Kiểm toán bắt buộc `B09#4` (Åland, `(708, 343)`) — A3

- **Tọa độ & Nhãn lịch sử:** `B09#4`, `(708, 343)`, `fine_label = TRUE_MARKING`, `confidence = medium`, `reason = "distant right white dashed edge line"`.
- **Trạng thái 4 tầng:** `M0_mark = False`, `M0_prot = False`, `in_P_immutable = False`, `M0_cap = KEEP` -> `M4_mark = False`, `M4_prot = False`, `M4_cap = INPAINT`! (Tương tự chuyển `KEEP -> INPAINT` trên `M2, M3, M4, M5, M6, M0-D, M2-S, M0-U`; chỉ giữ `KEEP` trên `M0` và `M1`).
- **Cơ chế kỹ thuật:** Cả `M0` lẫn `M4` đều **không** phát hiện vạch đứt xa này ở Stage 1 (`M0_mark = M4_mark = False`). Ở `M0`, pixel `(708, 343)` được giữ `KEEP` **thuần túy nhờ Stage 2 XAI** chấm điểm cao cho ô đường chứa nó. Khi `M4` xóa `11,583 px` nhiễu chấm nhựa đường đỏ trên mặt đường `B09`, hình học ô đường Stage 2 thay đổi -> đổi `mask_sha256` -> Stage 2 StreetCLIP P2 chấm lại ra điểm thấp hơn ngưỡng -> cả ô đường chuyển từ `KEEP` sang `INPAINT`, kéo theo điểm vạch xa `B09#4` chuyển `KEEP -> INPAINT` (một **Indirect Stage 2 Release** điển hình).
- **Xác minh độc lập trực quan:** Xem `B09_point4_diagnostic.jpg` — giữ nguyên nhãn lịch sử `TRUE_MARKING` (`confidence=medium`), không đổi nhãn để làm đẹp số liệu, đồng thời báo cáo cả độ nhạy loại trừ điểm `medium` trong `weighted-recall-analysis.csv`.

![B09#4 Forensic Diagnostic](B09_point4_diagnostic.jpg)

### 2.3. Kiểm toán `C09#7, #15, #20` (Tường chắn đá `OTHER_PROTECTED`) & toàn bộ điểm bị sót bởi logger (A4)

- Tổng số sự kiện critical relaxation trên **tất cả 9 biến thể** bị logger cũ bỏ sót (`missed_by_r11_6_logger == True`): **`76`** sự kiện (riêng **`M4` bỏ sót `1` sự kiện**, gồm `B09#4` `KEEP->INPAINT` trên `TRUE_MARKING`!).
- **Giải thích `C09#7, #15, #20` (`OTHER_PROTECTED`, tường chắn đá ven đường):**
  - Cả 3 điểm đều có **`in_P_immutable = False`** và **`in_P_marking_excl = True`**, chuyển trực tiếp **`KEEP -> LIGHT`** dưới `M4` (Direct Stage 1 Release).
  - **Vì sao `immutable_protection_violation = 0` dù 3 điểm tường đá mở sang `LIGHT`?** Vì ở Stage 1 gốc, `GroundingDINO` đã **gán nhầm** bức tường đá ven đường thành nhãn `"road marking"` (`MARKING_CANDIDATES`) thay vì đối tượng T1 bảo vệ độc lập (`building/wall/fence`). Do đó tường đá này **không nằm trong `P_other_T1`** mà chỉ được bảo vệ tình cờ (*marking-dependent accidental protection*) nhờ nằm trong khối `P_marking_exclusive` của `M0`! Khi `M4` kiểm định sơn CIELAB trên `P_marking_exclusive`, bề mặt đá xám không phải sơn nên bị giải phóng sang `LIGHT`. Điều này minh họa nguyên tắc 15.4: **`immutable_violation == 0` ở mức triển khai KHÔNG đồng nghĩa với `0` rò rỉ đối tượng địa lý ở mức ground truth!**
- **Xác minh 51 điểm `UI` (Google Street View navigation overlays):**
  - Ở mức protection mask (`_prot`): `M0 = 50/51` -> `M4 = 48/51`.
  - Ở mức final permission (`_cap`): **`M0 = 51/51 KEEP (100%)`** và **`M4 = 51/51 KEEP (100%), 0 LIGHT, 0 INPAINT`** — khớp 100% phát hiện của reviewer! 3 điểm UI mất `_prot` vẫn được Stage 2 XAI giữ `KEEP`.

![C09 Stone Retaining Wall Diagnostic](C09_diagnostic.jpg)

---

## 3. Hiệu đính Recall Trọng số Horvitz-Thompson & Phân tích Ảnh hưởng `A08` (A5)

Lưu ý thống kê: Tỷ số `sum(w_i · y_i) / sum(w_i)` là **ratio estimator dựa trên các tổng Horvitz-Thompson**, không phải unbiased SRS estimator; vì kích thước tầng (`stratum_area_px`) chênh nhau nhiều bậc độ lớn, trọng số tập trung cực mạnh vào vài điểm dương tính hiếm rơi vào tầng xả rộng `S2_released_by_M5`.

| Phạm vi (`Scope`) | Tầng (`Layer`) | `n_pos` | `ESS` (Kish) | Top-3 Weight Share | `M0` Unw (95% CI) | `M4` Unw (95% CI) | `M0` HT-Ratio (95% CI) | `M4` HT-Ratio (95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`All_40`** | Stage 1 `_prot` | `82` | `28.46` | `24.6%` | `80.49%` | `82.93%` | `86.03%` | `64.26%` |
| **`All_40`** | **Final `KEEP`** | `82` | `28.46` | `24.6%` | `91.46%` | **`92.68%`** | `96.82%` | `73.61%` |
| `Calibration_12` | Stage 1 `_prot` | `24` | `13.06` | `38.1%` | `91.67%` | `79.17%` | `91.57%` | `52.64%` |
| `Locked_Eval_28` | Stage 1 `_prot` | `58` | `38.65` | `12.8%` | `75.86%` | **`84.48%`** | `75.95%` | **`85.43%`** |
| `Locked_Eval_28` | **Final `KEEP`** | `58` | `38.65` | `12.8%` | `89.66%` | **`96.55%`** | `92.29%` | **`97.71%`** |
| *Diag: All-40 excl `A08`* | Stage 1 `_prot` | `70` | `48.93` | `9.8%` | `78.57%` | `85.71%` | `80.52%` | `86.63%` |
| *Diag: All-40 excl `A08#2,#10,#20`* | Stage 1 `_prot` | `79` | `37.92` | `16.2%` | `79.75%` | `86.08%` | `81.48%` | `85.21%` |

- **Giải thích định lượng nghịch lý All-40 (`+2.44 pp` unweighted nhưng `-21.77 pp` HT-weighted):**
  - Ba điểm duy nhất `A08#2` (bó vỉa vàng), `A08#10` (làn xe đạp xanh nhạt), `A08#20` (tâm thanh ngựa vằn rộng >64px) đều nằm trong tầng xả `S2_released_by_M5` của `A08` (`stratum_area = 70,439 px / 5 điểm -> w = 14,087.7 px/điểm`).
  - Riêng **3 điểm này chiếm `24.6%`** tổng trọng số dương tính toàn bộ 40 ảnh (và riêng nguồn `A08` chiếm tới **`53.9%`** tổng trọng số dương tính All-40!), làm giảm cỡ mẫu hiệu dụng Kish xuống chỉ còn **`ESS = 28.46`** dù có `82` điểm!
  - Chúng tôi **KHÔNG loại `A08`** khỏi báo cáo chính vì `A08#10` và `A08#20` phản ánh **điểm yếu thật** của `M4` (băng thông kernel `<= 65 px` và ngưỡng sắc độ `ΔC* = 9.5`). Đây chính là động lực trực tiếp cho **Experiment D (Wide & Faded Paint Protection)** của Round 11.7.

![A08 High-Weight Concentration Diagnostic](A08_weight_diagnostic.jpg)

---

## 4. Danh mục Artifact Hiệu đính (`errata-round11-6/`)

- [`corrected-audit-summary.csv`](corrected-audit-summary.csv) — Đánh giá đầy đủ 4 tầng × 10 biến thể × 3 phạm vi × 2 kiểu trọng số.
- [`corrected-final-permission-summary.csv`](corrected-final-permission-summary.csv) — Phân bố `KEEP/LIGHT/INPAINT`, existing/newly exposed, recovered và net change.
- [`corrected-critical-release.csv`](corrected-critical-release.csv) — Toàn bộ sự kiện critical (cả Direct Stage 1 và Indirect Stage 2) kèm cờ `missed_by_r11_6_logger`.
- [`corrected-transition-matrices.csv`](corrected-transition-matrices.csv) — Ma trận chuyển đổi 3×3 đầy đủ (`KEEP/LIGHT/INPAINT -> KEEP/LIGHT/INPAINT`).
- [`indirect-release-audit.csv`](indirect-release-audit.csv) — Kiểm toán toàn bộ các điểm chuyển permission gián tiếp qua Stage 2.
- [`weighted-recall-analysis.csv`](weighted-recall-analysis.csv) — So sánh Unweighted vs HT-Ratio Recall, Kish ESS, source-clustered bootstrap 95% CI và các chẩn đoán leave-out.
- [`point-influence-analysis.csv`](point-influence-analysis.csv) — Ảnh hưởng từng điểm trên 82 điểm dương tính.
- [`source-influence-analysis.csv`](source-influence-analysis.csv) — Ảnh hưởng leave-one-source-out trên từng ảnh nguồn.
- [`annotation-reliability.md`](annotation-reliability.md) — Kiểm toán độ tin cậy gán nhãn (`kappa = 1.0000` intra-rater).
- [`B09_point4_diagnostic.jpg`](B09_point4_diagnostic.jpg), [`C09_diagnostic.jpg`](C09_diagnostic.jpg), [`A08_weight_diagnostic.jpg`](A08_weight_diagnostic.jpg).
