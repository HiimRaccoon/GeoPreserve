# Ma trận tiêu chí nghiệm thu cập nhật (`updated-acceptance-matrix.md`)

Đánh giá lại toàn bộ **9 Hard Engineering Gates** và **6 Research Targets** theo đúng bản pre-registration ban đầu (`reports/phase5-refinement-round11-8/preregistration/acceptance-criteria.json` và `configs/round11_8_validation.json`). Không lựa chọn estimator hậu nghiệm để ép `PASS`. Dữ liệu CSV tương ứng: [acceptance-matrix.csv](acceptance-matrix.csv).

---

## 1. Chín Hard Engineering Gates (`HG1–HG9`)

| ID | Tiêu chí pre-registration | Mục tiêu khóa | Phán quyết R11.8 | Phán quyết R11.9 | Lý do & Bằng chứng kiểm toán |
|---|---|---|---|---|---|
| **HG1** | Exact unique validation sources | `160` | PASS | **PASS** | Đủ `160` nguồn train độc lập (`63/63` quốc gia, `40/40/40/40` điều kiện). |
| **HG2** | Development-40 overlap | `0` | PASS | **PASS** | `0` trùng lặp với Dev-40 (`A01–D10`). |
| **HG3** | Val / Test split leakage | `0` | PASS | **PASS** | `0` nguồn Val/Test (`100%` train split). |
| **HG4** | Mandatory evaluations (`4 × 160`) | `640` | PASS | **PASS** | Đủ `640` đánh giá bắt buộc + `160` `B_original_32` *(ghi chú minh bạch: `B_original_32` không có cột point-level trong `blinded-audit-points.csv`)*. |
| **HG5** | Existing `U0` preservation loss | `0 px` | PASS | **PASS** | `0 px` mất trong `U0` trên `480/480` lượt *(ghi chú: phát hiện khe hở 10px nằm **ngoài** `U0` gốc giữa minimap và nút `GUESS` ở Stage 0)*. |
| **HG6** | Independent immutable `T1` loss | `0 px` | PASS | **PASS** | Xác minh trực tiếp trên `160` file PNG `mask_other_t1.png` vs `mask_final_K.png`: **`437,081 / 437,081 px`** (`62/160` nguồn) bảo toàn 100%, `0 px` mất. |
| **HG7** | Original text protection loss | `0 px` | PASS | **`VACUOUS_UNVERIFIED_DIRECTLY`** | **LỖI ĐO LƯỜNG XÁC NHẬN:** `scripts/refinement_round11_8.py:259` dùng tập khớp dấu gạch dưới (`street_sign`, `traffic_sign`, ...) nên `P_text_original = 0` và `mask_text_orig.png` rỗng trên `160/160` nguồn. Dù tập T1 chữ/biển hiệu nằm trong `P_other_T1` (`0` mất), **zero-loss trên mask rỗng không phải bằng chứng trực tiếp hợp lệ**. Ngoài ra với `OCR OFF`, phân xử mù phát hiện `V-C38#14` (chữ trên cửa hiệu bị GDINO bỏ sót) rơi từ `B_orig=KEEP → I0/I6=LIGHT`. |
| **HG8** | Stale XAI cache reuse | `0` | PASS | **PASS** | `0` tái sử dụng XAI cũ (khóa SHA-256 theo RGB + mask + control offsets). |
| **HG9** | Core pipeline files modified | `0` | PASS | **PASS** | `0` file core bị sửa đổi. |

**Tổng kết Hard Gates:** **`8/9 PASS` + `1/9 VACUOUS_UNVERIFIED_DIRECTLY` (`HG7`)**.

---

## 2. Sáu Research Targets (`RT1–RT6`)

| ID | Tiêu chí pre-registration | Mục tiêu khóa | R11.8 | R11.9 | Ghi nhận Estimator Ambiguity & Bằng chứng |
|---|---|---|---|---|---|
| **RT1** | Global Editable gain `I6 − B_original` (`Ω\U0`) | `≥ +8.0 pp` | PASS | **`PASS_WITH_CAVEAT`** | Đạt **`+12.56 pp`** (`[+10.63, +14.67]`, `p_H = 0.0003`). **Caveat quan trọng:** `66.5%` (`+8.36 pp`) là `Light-only` (ít hiệu ứng thực tế ở Stage 3 R4.2 vì `S_L = 0`), chỉ `33.5%` (`+4.21 pp`) là `Inpaint`; và sự tách `83.4% Stage 1 / 16.6% 32-ctrl` chưa cô lập nhân quả do thiếu ô factorial `I6` với `8 controls`. |
| **RT2** | Road Editable gain `I6 − I0` | `≥ +5.0 pp` | PASS | **PASS** | Đạt **`+7.91 pp`** (`57.39% → 65.30%`, `p_H = 0.0026`). *(Lưu ý: `I1` đã đạt `+8.55 pp` / `65.94%`, nên phần tăng này đến hoàn toàn từ `M4`, không phải từ phần mở rộng của `I6`.)* |
| **RT3** | Road Keep CC density reduction `I6` vs `I0` | `≥ 25.0%` | MISS | **MISS** | Chỉ giảm **`−7.2%`** (`576.2 → 534.9 CC/MP`, `p_H = 0.6596`), giữ lại `21.0%` hiệu ứng Dev-40 (dù `boundary_len_per_1k_editable` giảm mạnh `−53.7%`). |
| **RT4** | Marking recall non-inferiority `I6` vs `I0` | Margin `−3.0 pp` (kèm CI check theo `acceptance-criteria.json:28`) | PASS | **`UNDERPOWERED_INCONCLUSIVE` *(FAIL ở điểm ước lượng Adj. HT)*** | **Set A HT:** Pass-1 = `+7.47 pp` (`[−0.62, +21.83]`, `src_ESS = 12.95`); Flip `V-C33#6` = `−11.64 pp`; Pass-2 (640) = `−14.31 pp`; **Blind Adjudicated Strict = `−13.25 pp` (`[−44.84, +26.79]`, `src_ESS = 8.24`, LOSO `[−19.81, +13.33]`)**. Ngược lại, **Set A Unweighted = `+8.77 pp` (`[−1.59, +19.05]`)**. Do CI HT cực rộng xuyên sâu qua `−3.0 pp` và ước lượng điểm Adj. âm `−13.25 pp`, **không đạt `PASS`**. |
| **RT5** | Thin-structure recall improvement `I6` vs `I0` | `≥ +5.0 pp` *(estimator chưa quy định trong prereg)* | PASS | **`ESTIMATOR_AMBIGUOUS_AND_UNDERPOWERED_ON_SETA`** | **Estimator ambiguity ghi nhận:** Pre-registration không khóa Set A HT vs Set A Unweighted vs Combined. Trên dân số xác suất **Set A HT**, `I6 − I0` chỉ đạt **`+2.40 pp` Adj** (`[+0.54, +13.64]`, `src_ESS = 4.27`, Top-5 = `90.6%`) — **chưa đạt `+5.0 pp`**. `Combined` (`+42.11 pp`) và `SetA_Unweighted` (`+31.03 pp`) không đại diện không chệch cho dân số pixel. |
| **RT6** | Stage 1 incremental CPU cost (`1,323` nguồn) | `≤ 3.0 CPU-h` | PASS | **PASS** | **`0.977 CPU-h`** (`2.657 s/ảnh` gồm OpenCV LSD). |

**Tổng kết Research Targets:** **`2 PASS` (`RT2`, `RT6`) + `1 PASS_WITH_CAVEAT` (`RT1`) + `1 MISS` (`RT3`) + `2 UNDERPOWERED / AMBIGUOUS` (`RT4`, `RT5`)**.

---

## 3. Tiêu chí phụ an toàn trong `acceptance-criteria.json` (lines 30–32)

- **`ui_physical_arrow_misclassification_max = 0`:** Đạt trên bộ `441` component (`nav_ui_pred` precision `95.08%`, `58/61`, `0` mũi tên sơn vật lý bị `U_nav` nhận nhầm thành UI). Tuy nhiên ở chiều ngược lại, `I6` vẫn để lọt một số dấu X bán trong suốt (`V-A01`, `V-D27`, `V-D36`, `V-A14`, `V-C29`) khi `M4` giải phóng blob cũ mà `U_nav` không bắt được.
- **`vehicle_person_systematic_regression_allowed = false`:** So với `I0`, `I6` không làm suy giảm hệ thống (`−0.17 pp` Adj HT). **Nhưng so với production `B_original`**, phát hiện cơ chế hồi quy có hệ thống tại **dải đáy mũi/giá nóc xe chụp Google Street View** (`V-B13#8/#10`, `V-B22#6`, `V-B25#16`, `V-C36#10`: `4` nguồn có xe chụp bị OneFormer gán thành `road`, kéo `vehicle_person` giảm `−2.30 pp` Adj HT / `−5.54 pp` Pass-1 HT).
- **`unresolved_systematic_critical_geo_release_allowed = false`:** Hai cơ chế lỗi khu trú nhưng mang tính hệ thống ngoài mẫu (khe 10px `U0` bottom-right và dải nadir xe chụp Street View) **chưa được vá và kiểm chứng lại** → củng cố phán quyết **`HOLD FOR TARGETED VALIDATION`**.
