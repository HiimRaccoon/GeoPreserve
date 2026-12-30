# Báo cáo bất định thống kê & Hiệu lực suy luận (`statistical-uncertainty-report.md`)

**Cấu hình tái lấy mẫu cố định:** `seed = 118042`, `B = 10,000` bootstrap resamples (tái lấy mẫu cụm theo toàn bộ khung 160 nguồn độc lập cho source-clustered bootstrap và theo 63 quốc gia cho country-clustered bootstrap). Nguồn dữ liệu: [semantic-group-metrics.csv](semantic-group-metrics.csv), [marking-sensitivity.csv](marking-sensitivity.csv), [marking-loso.csv](marking-loso.csv).

---

## 1. Phân biệt Probability Sampling (Set A) và Targeted Sampling (Set B / Combined)

- **Set A (`2,400` điểm, `15 điểm/nguồn`, phân tầng 7 lớp rời rạc `A1–A7`):** là mẫu xác suất có xác suất chọn biết trước (`inclusion_prob = n_s / A_s`), cho phép ước lượng không chệch theo dân số pixel của 160 ảnh bằng bộ ước lượng tỷ số Horvitz–Thompson (HT-ratio). **Tuy nhiên**, phương sai của HT-ratio bùng nổ khi một điểm dương tính hiếm rơi vào tầng diện tích lớn (`A4_road_released_union`, `A5_unprotected_road`, `A7_nonroad_sky_bld_veg_bg`) vì trọng số của 1 điểm đó gấp `20×–100×` điểm trong tầng mục tiêu nhỏ (`A1`, `A2`, `A3`).
- **Set B (`800` điểm, `5 điểm/nguồn`, `B1–B5`):** là mẫu mục tiêu không xác suất (tập trung vào biên lật quyền, vùng sai khác `I1/I6`, dây mảnh/bầu trời) — chỉ có giá trị **chẩn đoán stress-test có điều kiện**, **tuyệt đối không được suy rộng ra tổng thể ảnh**.
- **`Combined_3200_Unweighted` (`Set A + Set B`):** trộn mẫu xác suất và mẫu mục tiêu không trọng số; chỉ phản ánh tỷ lệ trên tập điểm kiểm toán có làm giàu ca khó, **không phải** recall trên tổng thể dân số ảnh.

---

## 2. Bảng bất định thống kê đầy đủ theo từng nhóm ngữ nghĩa (`Set A HT` — `Adjudicated_Strict` vs `Pass1_Original`)

### 2.1. Đối chiếu `I6 − I0` trên `Set A HT` (Xác suất dân số)

| Nhóm ngữ nghĩa | Chế độ nhãn | `n_pts (n_srcs)` | Recall `I0` | Recall `I6` | `Δ (I6−I0)` | Source-Clustered 95% CI | Country-Clustered 95% CI | `pt_ESS` | `src_ESS` | Top-1 nguồn (%) | Top-5 (%) |
|---|---|---:|---:|---:|---:|---|---|---:|---:|---|---:|
| **marking** | Pass-1 | 59 (34) | 67.19% | 74.66% | **+7.47 pp** | `[−0.62, +21.83]` | `[−0.71, +21.83]` | 15.11 | **12.95** | V-C37 (15.7%) | 55.7% |
| **marking** | **Adj. Strict** | **57 (33)** | **90.27%** | **77.02%** | **−13.25 pp** | **`[−44.84, +26.79]`** | **`[−45.95, +27.48]`** | **11.04** | **8.24** | **V-C33 (28.1%)** | **62.4%** |
| **vehicle_person** | Pass-1 | 161 (81) | 94.60% | 94.44% | −0.16 pp | `[−0.64, +0.07]` | `[−0.68, +0.08]` | 61.01 | 28.69 | V-B24 (6.6%) | 30.6% |
| **vehicle_person** | **Adj. Strict** | **161 (81)** | **97.85%** | **97.68%** | **−0.17 pp** | **`[−0.67, +0.08]`** | **`[−0.71, +0.08]`** | **59.01** | **29.36** | V-B24 (7.0%) | 30.8% |
| **thin** | Pass-1 | 28 (24) | 40.93% | 43.35% | +2.42 pp | `[+0.54, +14.08]` | `[+0.57, +13.12]` | 4.25 | **4.22** | V-D11 (30.3%) | 91.1% |
| **thin** | **Adj. Strict** | **29 (24)** | **41.26%** | **43.66%** | **+2.40 pp** | **`[+0.54, +13.64]`** | **`[+0.57, +12.67]`** | **4.30** | **4.27** | **V-D11 (30.2%)** | **90.6%** |
| **physical_text** | Pass-1 | 2 (2) | 100.00% | 100.00% | +0.00 pp | `[0.00, 0.00]` *(n=2)* | `[0.00, 0.00]` | 1.52 | **1.52** | V-B40 (78.0%) | 100.0% |
| **physical_text** | **Adj. Strict** | **5 (5)** | **10.78%** | **10.78%** | **+0.00 pp** | **`[0.00, 0.00]` *(n=5)*** | **`[0.00, 0.00]`** | **1.25** | **1.25** | **V-C38 (89.2%)** | **100.0%** |
| **navigation_ui** | Pass-1 | 77 (60) | 99.73% | 100.00% | +0.26 pp | `[−0.01, +1.80]` | `[−0.01, +1.72]` | 3.06 | **3.05** | V-C10 (54.9%) | 75.4% |
| **navigation_ui** | **Adj. Strict** | **83 (65)** | **99.74%** | **99.25%** | **−0.48 pp** | **`[−3.75, +0.80]`** | **`[−3.60, +0.83]`** | **3.10** | **3.09** | **V-C10 (54.6%)** | **74.0%** |
| **other_ui** | Pass-1 | 10 (9) | 65.86% | 65.18% | −0.68 pp | `[−4.17, 0.00]` | `[−4.25, 0.00]` | 4.30 | **4.30** | V-A05 (31.8%) | 95.3% |
| **other_ui** | **Adj. Strict** | **6 (6)** | **52.92%** | **52.92%** | **+0.00 pp** | **`[0.00, 0.00]`** | **`[0.00, 0.00]`** | **2.60** | **2.60** | **V-A05 (44.9%)** | **99.6%** |
| **other_protected** | Pass-1 | 50 (30) | 82.88% | 82.88% | +0.00 pp | `[0.00, 0.00]` | `[0.00, 0.00]` | 7.37 | **6.71** | V-D34 (21.6%) | 83.4% |
| **other_protected** | **Adj. Strict** | **52 (31)** | **100.00%** | **100.00%** | **+0.00 pp** | **`[0.00, 0.00]`** | **`[0.00, 0.00]`** | **6.48** | **6.02** | **V-D34 (26.0%)** | **84.7%** |
| **all_critical** | Pass-1 | 387 (133) | 82.19% | 82.78% | +0.59 pp | `[−0.05, +1.50]` | `[−0.06, +1.59]` | 66.89 | 42.84 | V-B24 (4.1%) | 18.9% |
| **all_critical** | **Adj. Strict** | **393 (136)** | **84.33%** | **83.65%** | **−0.69 pp** | **`[−4.12, +1.48]`** | **`[−4.15, +1.59]`** | **62.17** | **41.87** | V-B24 (4.4%) | 20.1% |

### 2.2. Đối chiếu `I6 − B_original` (so với Production) trên `Set A HT`

| Nhóm ngữ nghĩa | Chế độ nhãn | Recall `B_original` | Recall `I6` | `Δ (I6 − B_original)` | Source-Clustered 95% CI | Country-Clustered 95% CI |
|---|---|---:|---:|---:|---|---|
| **all_critical** | Pass-1 | 88.84% | 82.78% | **−6.06 pp** | **`[−13.00, −1.09]`** | **`[−12.39, −0.77]`** |
| **all_critical** | **Adj. Strict** | **88.68%** | **83.65%** | **−5.03 pp** | **`[−12.53, +0.29]`** | **`[−12.73, +0.25]`** |
| **marking** | Pass-1 | 83.24% | 74.66% | −8.58 pp | `[−38.65, +19.41]` | `[−38.15, +20.18]` |
| **marking** | **Adj. Strict** | **90.60%** | **77.02%** | **−13.58 pp** | **`[−45.00, +26.29]`** | **`[−46.20, +26.87]`** |
| **vehicle_person** | Pass-1 | 99.98% | 94.44% | **−5.54 pp** | **`[−11.90, −1.15]`** | **`[−13.76, −0.18]`** |
| **vehicle_person** | **Adj. Strict** | **99.98%** | **97.68%** | **−2.30 pp** | **`[−6.41, +0.02]`** | **`[−6.73, +0.02]`** |
| **thin** | Adj. Strict | 43.62% | 43.66% | +0.05 pp | `[0.00, +0.32]` | `[0.00, +0.31]` |
| **physical_text** | Adj. Strict (`n=5`) | 99.05% | 10.78% | **−88.27 pp** | `[−99.47, +66.71]` *(1 điểm `V-C38#14` chiếm 89.2% trọng số)* | `[−99.47, +57.19]` |
| **navigation_ui** | Adj. Strict | 100.00% | 99.25% | −0.75 pp | `[−4.22, 0.00]` | `[−4.19, 0.00]` |
| **other_protected** | Adj. Strict | 100.00% | 100.00% | +0.00 pp | `[0.00, 0.00]` | `[0.00, 0.00]` |

---

## 3. Phân tích chuyên sâu độ nhạy Marking Non-Inferiority (Biên `−3.0 pp`)

| Chế độ nhãn (6 kịch bản) | `Set A HT` `I6 − I0` (95% CI) | `src_ESS` | LOSO `I6 − I0` | `Set A Unweighted` `I6 − I0` (95% CI) | `Combined UW` `I6 − I0` |
|---|---|---:|---|---|---|
| **1. Pass-1 Original (R11.8)** | **+7.47 pp** `[−0.62, +21.83]` | 12.95 | `[+2.41, +9.37]` | +6.78 pp `[−2.33, +16.22]` | +5.88 pp |
| **2. Flip `V-C33#6` only** | **−11.64 pp** `[−38.22, +19.24]` | 9.44 | `[−16.62, +8.08]` | +5.00 pp `[−4.69, +15.25]` | +4.35 pp |
| **3. Pass-2 Replace 640** | **−14.31 pp** `[−39.31, +8.74]` | 9.88 | `[−17.11, +4.60]` | +1.64 pp `[−8.06, +11.29]` | −2.74 pp |
| **4. Blind Adjudicated Strict** | **−13.25 pp** `[−44.84, +26.79]` | **8.24** | **`[−19.81, +13.33]`** | **+8.77 pp** `[−1.59, +19.05]` | **+7.69 pp** |
| **5. Adj. Ambiguous = Marking** | **−11.85 pp** `[−41.39, +21.27]` | 9.36 | `[−17.28, +9.80]` | +6.67 pp `[−3.39, +17.31]` | +4.35 pp |
| **6. Adj. Ambiguous = Background** | **−13.25 pp** `[−44.84, +26.79]` | 8.24 | `[−19.81, +13.33]` | +8.77 pp `[−1.59, +19.05]` | +7.69 pp |

**Phát hiện thống kê cốt lõi:**
1. Biên không thua kém `−3.0 pp` theo `acceptance-criteria.json:28` yêu cầu kiểm tra khoảng tin cậy CI (hoặc phán quyết `INCONCLUSIVE/CONDITIONAL` nếu thiếu lực thống kê).
2. Ngay cả dưới `Pass-1`, cận dưới CI `[−0.62, +21.83]` dù vượt `−3.0 pp` nhưng `src_ESS` chỉ `12.95` và `LOSO` cực nhạy.
3. Ngay khi xác nhận `V-C33#6` là vạch sơn thật qua phân xử mù kép (`Alpha` + `Beta` + kiểm tra trực tiếp), **cả ước lượng điểm (`−13.25 pp`) lẫn cận dưới CI (`−44.84 pp`) đều vượt xa biên `−3.0 pp`**, còn LOSO dao động **`33.14 pp`** (`−19.81 pp` đến `+13.33 pp`) chỉ do **1 nguồn `V-C33` (`w = 103,866.5` trong tầng `A4_road_released_union`)**!
4. Điều này chứng minh thiết kế lấy mẫu 2 điểm/ảnh trong tầng `A4_road_released_union` có diện tích lớn tới `207,733 px` **chưa đủ lực thống kê** để đánh giá non-inferiority biên `±3.0 pp` bằng HT-ratio.

---

## 4. Phân tích chuyên sâu `Thin-B0` (`≥ +5.0 pp`)

- **`Combined_3200_Unweighted` (`n=38`, `27` nguồn):** `I6 − I0 = +42.11 pp` (Adj) / `+43.24 pp` (Pass-1), CI `[+23.53, +60.61 pp]` — tăng rất mạnh nhưng **chủ yếu do tầng targeted `B5_thin_ui_or_sky` và `A2_thin_union` (những vùng LSD đã chọn lọc)**.
- **`SetA_Unweighted` (`n=29`, `24` nguồn):** `+31.03 pp` (`[+14.29, +50.00 pp]`, `src_ESS = 20.51`).
- **`SetA_HT_Weighted` (ước lượng dân số pixel):** chỉ **`+2.40 pp`** (`41.26% → 43.66%`, CI `[+0.54, +13.64 pp]`, **`src_ESS = 4.27`**, Top-5 nguồn chiếm **`90.6%`** trọng số!). Lý do: một vài điểm dây điện tình cờ nằm trong tầng nền rộng `A7_nonroad_sky_bld_veg_bg` mang trọng số khổng lồ (~`120k–175k px`), lấn át hoàn toàn ~`25` điểm dây điện trong tầng `A2_thin_union` (`w ~ 100–4,500 px`).
- Vì pre-registration không chỉ định rõ estimator cho `RT5`, Round 11.9 **không chọn hậu nghiệm** `Combined` hay `SetA_Unweighted` để đánh `PASS`, mà ghi nhận **`ESTIMATOR_AMBIGUOUS_AND_UNDERPOWERED_ON_SETA`**.

![Biểu đồ độ nhạy Marking](figures/fig02_marking_sensitivity_and_vc33.png)
![Biểu đồ ESS & Tập trung trọng số](figures/fig03_semantic_group_uncertainty_ess.png)
