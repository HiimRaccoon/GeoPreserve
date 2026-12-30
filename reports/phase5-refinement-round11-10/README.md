# GeoCERA Phase 5 — Generation Refinement Round 11.10
## Annotation Completion & Evaluation Methodology Redesign

- **Nhánh:** `geocera/phases-1-3` (kế thừa Round 11.9 `42b0a8289a6a49ba0410ee62cd85b22d8b8b4cfe` và Round 11.8 `64e0fa4f8727d98fd261255f52cbf8512cf9c121`)
- **Phán quyết hiện hành đối với `I6`:** **GIỮ NGUYÊN `HOLD FOR TARGETED VALIDATION`**
- **Phạm vi tuân thủ tuyệt đối:** Tái sử dụng 100% artifact đọc-chỉ của R11.8 & R11.9 (`0` GPU mới, `0` kết nối/submit UIT, `0` tuning `I6`, `0` sửa core/Stage 0–3/R4.2/Phase 6, chưa triển khai bản vá candidate).

> **Điều hướng nhanh tài liệu & công cụ R11.10:**
> [Tóm tắt điều hành](executive-summary.md) · [Kiểm toán độ đầy đủ nhãn (3.200 điểm)](annotation-completeness-audit.md) · [So sánh & Thiết kế lại phương pháp đánh giá](evaluation-methodology-comparison.md) · [Đề xuất Pre-Registration (Dự thảo)](proposed-validation-protocol.md) · [Phân tích cỡ mẫu & Power](sample-size-power-analysis.md) · [Định hướng kỹ thuật & Lộ trình](recommended-roadmap-and-technical-direction.md) · **[Mở Interactive Human Annotation Gallery (54 điểm)](human-annotation-gallery.html)** · [Hub Gallery](index.html)

---

## 1. Hoàn thiện kiểm toán Annotation & Xác minh độc lập phát hiện Codex

Kiểm tra toàn diện toàn bộ `3,200` điểm của Round 11.8 + `144` điểm phân xử mù kép của Round 11.9 ([annotation-completeness-audit.md](annotation-completeness-audit.md), [annotation-completeness-audit.csv](annotation-completeness-audit.csv)) **xác nhận chính xác 100% cả 4 phát hiện mới của Codex**:

1. **8 điểm `AMBIGUOUS` của R11.8 nằm ngoài 20 điểm R11.9:** Xác nhận đủ `8` điểm Pass-1 `AMBIGUOUS` bị sót (`V-B19#15`, `V-A30#14`, `V-A26#12`, `V-D01#12`, `V-D30#1`, `V-A35#12`, `V-C04#11`, `V-D21#2`), tạo thành đúng **`28` điểm bất định cốt lõi** (`20 + 8`). Ngoài ra R11.10 còn ghi nhận minh bạch `14` điểm Pass-2 `AMBIGUOUS` nơi Pass-1 là nền (gồm `V-D25#8` `KEEP → LIGHT`).
2. **Độ nhạy cực đoan của `V-C33#6`:** `Adjudicated_Strict` marking HT `I6 − I0 = −13.25 pp`; nếu chỉ đổi duy nhất `V-C33#6` (`w = 103,866.5`) sang nền `ASPHALT`, delta đảo dấu sang **`+12.42 pp`** (**biên độ `25.67 pp` từ 1 điểm duy nhất!**).
3. **Độ nhạy của `V-B19#15` (`w = 251,634.33`, `KEEP → LIGHT`):** Nếu người dùng xác nhận là critical, `All_Critical` HT `I6 − B_original` giảm từ **`−5.03 pp` xuống `−8.27 pp`** (`−3.24 pp`).
4. **Phân tách `K→R` (`B_original = KEEP`, `I6 = INPAINT`):** Xác nhận chính xác **`6` ca `K→R` đã xác nhận (AI Dual Adj.)** (`V-A34#18`, `V-B13#8`, `V-B13#10`, `V-B22#6`, `V-B25#16`, `V-D36#16`), **`5` ca `K→R` còn bất định (`AMBIGUOUS`)** (`V-B04#6`, `V-C02#6`, `V-C11#6/#9/#18`), và **`3` ca `K→R` bị lật sang nền** (`V-B18#16`, `V-C37#16`, `V-D03#7`) — cùng `12` confirmed + `5` unresolved `K→L` ([regression-classification.csv](regression-classification.csv)).

- **Interactive Human Ground-Truth Gallery ([human-annotation-gallery.html](human-annotation-gallery.html)):** Đã xây dựng công cụ gán nhãn offline hoàn chỉnh cho **`54` điểm** (`28` `P0` bất định bắt buộc + `26` `P1/P2` có ảnh hưởng LOPO / `K→R` lớn nhất) với: ảnh toàn cảnh, crop `160×160` native 1:1 PNG, **pixel-level nearest-neighbor zoom `4× / 8× / 16×`**, **crosshair bật/tắt không che pixel tâm**, tọa độ `(x, y)` + RGB gốc *(từ `orig_X.jpg` q=88)*, **Blind Mode bật mặc định**, lưu tiến độ `localStorage`, và **Export JSON/CSV** tách biệt tuyệt đối `HUMAN_GROUND_TRUTH` khỏi AI adjudication.

![Phân tách Confirmed vs Unresolved vs Overturned Regressions](figures/fig05_regression_status_breakdown.png)

---

## 2. Độ nhạy thống kê, Exact Best/Worst Bounds, LOPO/LOSO & Phụ thuộc trọng số HT

Toàn bộ kết quả tính với trọng số HT nguyên gốc (**tuyệt đối không cắt/loại bỏ trọng số**) tại [statistical-sensitivity.csv](statistical-sensitivity.csv) và [top-influential-points.csv](top-influential-points.csv). Biên best-case / worst-case trên `28` điểm bất định được giải **chính xác toán học toàn cục** bằng thuật toán quy hoạch phân thức Dinkelbach (`exact_fractional_bounds_for_delta`, kiểm chứng khớp duyệt vét cạn `2^m` đến `1e-12`).

| Nhóm (`Set A HT`) | So sánh | Base Adj. (pp) | 95% Source CI | Plausible Bounds (`28` Amb.) | LOPO Range | `pt_ESS` / `src_ESS` | `Gini` | `w_max / w_med` |
|---|---|---:|---|---|---|---|---:|---:|
| **marking** | `I6 − I0` | **−13.25** | `[−44.84, +26.79]` | `[−13.90, −11.28]` | **`[−19.81, +12.42]`** | `11.04 / 8.24` | `0.602` | `26.4×` |
| **marking** | `I6 − B_orig` | **−13.58** | `[−45.00, +26.29]` | `[−26.37, −13.46]` | `[−20.15, +12.00]` | `11.04 / 8.24` | `0.602` | `26.4×` |
| **thin** | `I6 − I0` | **+2.40** | `[+0.54, +13.64]` | `[+1.39, +2.44]` | `[+1.42, +3.44]` | `4.30 / 4.27` | **`0.817`** | **`71.6×`** |
| **physical_text** | `I6 − B_orig` | **−88.27** | `[−99.47, +66.71]` | `[−94.24, −36.69]` | **`[−93.86, +8.86]`** | `1.25 / 1.25` | `0.730` | `26.3×` |
| **vehicle_person** | `I6 − B_orig` | **−2.30** | `[−6.41, +0.02]` | `[−13.45, −2.04]` | `[−2.47, −1.55]` | `59.01 / 29.36` | `0.574` | `19.8×` |
| **navigation_ui** | `I6 − I0` | **−0.48** | `[−3.75, +0.80]` | `[−0.48, −0.48]` | `[−1.06, −0.08]` | `3.10 / 3.09` | **`0.780`** | **`175.0×`** |
| **all_critical** | `I6 − I0` | **−0.69** | `[−4.12, +1.48]` | `[−0.93, −0.59]` | `[−1.04, +0.78]` | `62.17 / 41.87` | `0.755` | `72.5×` |
| **all_critical** | `I6 − B_orig` | **−5.03** | `[−12.53, +0.29]` | **`[−14.11, −4.74]`** | `[−5.40, −2.07]` | `62.17 / 41.87` | `0.755` | `72.5×` |

![Exact Best/Worst Bounds & LOPO](figures/fig01_ambiguity_bounds_and_lopo.png)
![Top-8 Most Influential Single Points](figures/fig02_top_influential_points.png)

---

## 3. Tóm tắt Thiết kế lại phương pháp đánh giá, Pre-registration & Power Analysis

Chi tiết đầy đủ nằm tại [evaluation-methodology-comparison.md](evaluation-methodology-comparison.md), [sample-size-power-analysis.md](sample-size-power-analysis.md), [proposed-validation-protocol.md](proposed-validation-protocol.md) và [recommended-roadmap-and-technical-direction.md](recommended-roadmap-and-technical-direction.md):
- **Vì sao R11.8 Fixed Point Sampling sụp đổ:** `w_max/w_min` lên tới `11,290×` (`A4`) và `62,174×` (`A6`), kéo power `Marking NI (−3 pp)` xuống **`5.2%`** ngay cả ở `N = 160` ảnh!
- **Vì sao `Reserve-24` KHÔNG đủ:** Chỉ phủ `19/63` quốc gia, `0/24` lỗi vẫn có cận trên Clopper–Pearson **`11.73%`**, power `< 30%`. Pool Train chưa chạm tới còn tới **`1,123` nguồn** (`55` quốc gia) — cần rút mới **`N = 96` nguồn độc lập** (`0` trùng Dev-40, `0` trùng Val-160).
- **Lộ trình kỹ thuật (chỉ đề xuất, chưa cài đặt):** `U_supp` hình thái tại Stage 1 (giữ nguyên Stage 0), `Conditional Nadir Guard` có kiểm soát overfitting (không blanket Keep đáy ảnh), ablation `I6` vs `I6_noWF`, khép `HG7` không rỗng trên UIT, và mini Stage 3 R4.2 impact check (`32–40` slot) để kiểm chứng tác động thực tế của `66.5% Light`.

![So sánh phân bổ PPS/Neyman](figures/fig03_weight_explosion_vs_pps.png)
![Đường cong Power & Cỡ mẫu](figures/fig04_power_and_sample_size_curves.png)

---

## 4. Phản biện độc lập cả Codex lẫn R11.9 & Kiến nghị phương pháp đánh giá tốt nhất cho GeoCERA

### 4.1. Phản biện độc lập đối với Round 11.9
1. **Thiếu sót phạm vi kiểm toán nhãn:** R11.9 chỉ kiểm tra 144 điểm bất đồng/hồi quy/top-weight nên **bỏ sót `8` điểm Pass-1 `AMBIGUOUS`**, đáng kể nhất là `V-B19#15` (`w = 251,634.33`, có thể đẩy `All_Critical` giảm thêm `−3.24 pp`).
2. **Đánh giá quá lạc quan về PPS/Neyman point sampling thuần:** R11.9 đề xuất nâng cấp phân bổ điểm bằng PPS/Neyman để đạt `src_ESS ≥ 25`. Mô phỏng thực nghiệm của R11.10 chứng minh **PPS thuần thực tế làm giảm `Marking E[ESS]` xuống `5.9`**, và ngay cả **Pooled Neyman (`E[ESS] = 35.7`) vẫn chỉ đạt `< 30%` power** cho biên `Marking NI (−3 pp)` ở `N = 160` và không đo được độ dài dây điện, đường tâm hay kết nối vạch đường.

### 4.2. Phản biện độc lập đối với Review của Codex
1. **Mọi phát hiện số học của Codex đều đúng 100%**, giúp chặn đứng nguy cơ ra quyết định trên dữ liệu chưa đầy đủ.
2. **Tuy nhiên, hoàn tất 28 nhãn người trên `Val-160` KHÔNG thể biến `Val-160` thành bằng chứng tích hợp đủ lực:** Ngay cả sau khi con người gán nhãn đủ 28 điểm (và xác nhận `V-C33#6`, `V-B19#15`), `Val-160` vẫn (a) đã bị nhiễm chẩn đoán sau 3 vòng mổ xẻ chi tiết, (b) giữ nguyên cấu trúc trọng số lệch `26×–175×` của R11.8 (`Gini = 0.60–0.82`), và (c) chỉ cần 1 điểm `V-C33#6` vẫn đảo chiều `Marking HT` tới `25.67 pp`. Do đó, Human Annotation trên `Val-160` chỉ nên dùng để **khép lại hồ sơ chẩn đoán trung thực**, còn quyết định tích hợp bắt buộc phải đến từ **tập validation mới với phương pháp đánh giá đã thiết kế lại**.

### 4.3. Kiến nghị phương pháp Evaluation đáng tin cậy & khả thi nhất cho GeoCERA

> **Kiến trúc đề xuất: `Hybrid 3-Tier Validation` trên tập mới `Val-New-96` (`96` nguồn chưa chạm tới, `55/55` quốc gia)**
> 1. **Tier 1 — Dense Ground-Truth Subpanel (`48–64` ảnh phân tầng đường/dây/chữ, người vẽ mask/polyline/box độc lập 100% với mọi candidate, `DEFF = 1.0`):** Xóa sạch phương sai lấy mẫu điểm trong ảnh; đạt **`~80–85%` power** cho `Marking NI (−3 pp)` ở chi phí hợp lý (**~`16–24` giờ người**, tái sử dụng lâu dài cho mọi candidate Stage 1/2/Round 12!); đo trực tiếp **centerline/length recall, boundary preservation, connectivity, object area leakage, Light vs Inpaint leakage**.
> 2. **Tier 2 — Pooled Neyman Probability Point Audit (`96` ảnh × `20` điểm = `1,920` điểm, phân bổ toàn cục `max(w)/min(w) ≤ 12×`, `src_ESS ≥ 65`):** Bảo đảm suy luận xác suất không chệch cho `All_Critical` toàn cục so với `B_original` và khống chế cận trên Clopper–Pearson cho `0/96` lỗi `K→R` xuống **`3.07%`**.
> 3. **Tier 3 — Targeted Failure & Area-Stratified Component Audit:** Tách riêng tuyệt đối khỏi HT để săn lỗi `K→R`, lỗi nadir/UI và đo Precision/FP không thiên lệch kích thước của từng guard.

---

## 5. Danh mục artifact Round 11.10

- **Mã nguồn & tests:** `src/geocera/experimental/round11_10.py`, `scripts/refinement_round11_10.py`, `tests/unit/test_round11_10_methodology.py`.
- **CSVs & JSONs:** `annotation-completeness-audit.csv`, `human-review-queue.csv`, `statistical-sensitivity.csv`, `top-influential-points.csv`, `regression-classification.csv`, `retrospective-stratum-diagnostics.csv`, `retrospective-allocation-comparison.csv`, `retrospective-metric-feasibility.csv`, `power-sample-size-simulation.csv`, `pool-availability-summary.json`, `round11-10-summary.json`.
- **Galleries & Figures:** `human-annotation-gallery.html`, `index.html`, `crops/human/` (`162` ảnh: `54` overview + `54` native 160×160 PNG + `54` KLR strips), `figures/fig01–fig05`.
