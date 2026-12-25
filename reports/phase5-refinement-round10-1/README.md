# GeoCERA — Phase 5 Generation Refinement Round 10.1
## Ambient Night Relighting & Semantic Window Emission under Hard Geographic Preservation

> **Trạng thái & Khuyến nghị chính thức:** Thực nghiệm chẩn đoán (experimental-only) trên đúng **10 slot B3 Condition D đã khóa (`D01–D10`) × 3 relighting seeds (`0, 1, 2`)**.
> **Kết luận trung thực (Negative / Non-promotable Result):** Dưới cơ chế **Hard Keep** và ràng buộc `Light-only [0.80, 1.20]·Y(T)` hiện hành, cả **Module A (Ambient Night Relighting)** lẫn **Module W (Semantic Window Emission)** và tổ hợp **`R10.1-3`** đều **KHÔNG đạt cải thiện thuyết phục về tính chân thực ban đêm so với `R4.2`** — cả trên thước đo định lượng (`p_holm = 1.0` trên mọi chỉ số StreetCLIP Nighttime; `R10.1-1` thậm chí kém đối chứng `C1` làm tối đồng nhất trên 5/5 slot `window_eligible`, còn `R10.1-2/3` làm giảm `Natural vs Artificial Night` và `DINOv3`) lẫn trên kiểm tra trực quan 1:1 (nhiều cửa sổ phát sáng phẳng giống dán nhãn không có ánh sáng lan, lan truyền lỗi nhận diện ban công gỗ ở `D06` và cửa chớp gỗ đóng kín ở `D08`, trong khi 5/10 slot hoàn toàn không có cửa sổ hợp lệ và các vùng nắng gắt thuộc `K` không thể đụng tới).
> **Đề xuất:** **GIỮ NGUYÊN `R4.2` làm baseline chính thức** cho Condition D; **KHÔNG tích hợp Round 10.1 vào core pipeline**. Bằng chứng Round 10.0 + Round 10.1 cho thấy hậu xử lý quang trắc thuần túy dưới Hard Keep đã chạm **trần cấu trúc**; bước tiếp theo cần cân nhắc có kiểm soát là **Soft Keep / cấu trúc quyền chỉnh sửa chiếu sáng có kiểm chứng** hoặc đánh giá cơ chế relighting sinh ảnh ở cấp toàn cảnh (chưa triển khai trong vòng này).

- **Gallery tương tác (slider trước/sau, zoom 1:1, Blind Review + Reveal ID, 10 bản đồ chẩn đoán, chọn seed 0/1/2):** [index.html](index.html)
- **Bảng dữ liệu đầy đủ:** [per-slot-per-seed.csv](per-slot-per-seed.csv) · [per-window.csv](per-window.csv) · [activation-manifest.csv](activation-manifest.csv) · [summary.csv](summary.csv) · [paired-comparisons.csv](paired-comparisons.csv) · [factorial-effects.csv](factorial-effects.csv) · [sensitivity.csv](sensitivity.csv) · [matched-controls.csv](matched-controls.csv) · [visual-review.csv](visual-review.csv) · [gpu-accounting.csv](gpu-accounting.csv) · [reproducibility.json](reproducibility.json)
- **Cấu hình & mã nguồn thực nghiệm:** [`configs/round10_1_experimental.json`](../../configs/round10_1_experimental.json) · [`src/geocera/experimental/round10_1.py`](../../src/geocera/experimental/round10_1.py) · [`scripts/refinement_round10_1.py`](../../scripts/refinement_round10_1.py) · [`scripts/refinement_round10_1_gallery.py`](../../scripts/refinement_round10_1_gallery.py) · [`scripts/uit_round10_1.sh`](../../scripts/uit_round10_1.sh) · [`tests/unit/test_round10_1_experimental.py`](../../tests/unit/test_round10_1_experimental.py)

---

## 1. Động cơ nghiên cứu, Nguồn gốc khoa học và Phân tách thành phần

Ở Round 5 và Round 10.0, Condition D (`Night`, `CFG=7.5`, `ControlNet Depth=1.00`, `gain=0.18`, prompt `G1`) bộc lộ hai hạn chế cốt lõi: (i) nhiều ảnh vẫn trông như **ban ngày bị giảm phơi sáng** do tương phản nắng–bóng gắt trên mặt tiền/cây cối, và (ii) gần như **không có nguồn sáng nhân tạo ban đêm** (đặc biệt là cửa sổ sáng trên tòa nhà). Kết quả [Round 10.0](../phase5-refinement-round10-0/README.md) cho thấy chỉ có đúng **82 instance `window_building` Level C (63,946 px trên 5/10 slot: `D01, D04, D06, D08, D09`)** vừa nằm ngoài `K ∪ U` vừa tương thích ngữ nghĩa với tòa nhà thuộc `L`.

Round 10.1 là vòng thử nghiệm **cuối cùng dưới Hard Keep** (trước khi xem xét Soft Keep) nhằm kiểm chứng độc lập và kết hợp hai giả thuyết trong không gian RGB tuyến tính FP32 (native `1536×662`):
- **H1 (Module A — Ambient Night Relighting):** Nén tương phản thành phần tần số thấp (base) bằng lọc song phương có mặt nạ trong miền log-luminance trên vùng tiền cảnh `M_A ⊂ L` (tuân thủ giới hạn `[0.80, 1.20]·Y(T)`) có làm dịu dấu hiệu nắng ban ngày mà vẫn bảo toàn texture địa lý hay không?
- **H2 (Module W — Semantic Window Emission):** Phát xạ cộng tuyến tính trên các cửa sổ Level C (`M_W ⊂ L`) với xác suất kích hoạt ngẫu nhiên `p_i`, biên mềm theo xác suất SOLO × inward feather, tham chiếu độ sáng từ mặt tiền cục bộ của `T`, và sắc độ đo thực từ bộ SOLO Nighttime Illuminants có tăng tính chân thực ban đêm mà không phá vỡ bằng chứng địa lý hay không?

### Phân tách minh bạch nguồn gốc phương pháp & tham số

Để tránh gán nhầm công thức đề xuất cho các công trình gốc, bảng dưới tách bạch bốn lớp nguồn gốc:

| Lớp thành phần | Nội dung cụ thể trong Round 10.1 | Cơ sở / Chú thích khoa học |
|---|---|---|
| **Lấy trực tiếp từ paper bên ngoài** | (1) 14 mẫu sắc độ CIE `xy` đo thực lớp `window_building` từ **SOLO Nighttime Illuminants Dataset** (`nighttime-illuminants.json`, SHA-256 `119881bf...d6d79`, CCT `3461–4530 K`) và cơ chế lấy mẫu kích hoạt ngẫu nhiên theo instance từ SOLO (WACV 2025).<br>(2) Thuật toán lọc song phương nhanh phân tầng dải cường độ (piecewise-linear range-binned separable Gaussian) của **Durand & Dorsey (SIGGRAPH 2002)** (`step=0.05 EV`, sai số `< 2e-3 EV` so với tổng trực tiếp). | Tham khảo khái niệm relighting ban đêm từ SamsungLabs *Day-to-Night* (CVPR 2022) và *LightLab* (arXiv:2505.09608); **không** sao chép nguyên bản pipeline hay huấn luyện/fine-tune thêm model nào. |
| **Kế thừa từ GeoCERA R4.2 & Round 10.0** | Ảnh nguồn `X`, `T` (`gain=0.18`), `F` (R4.2 lossless PNG, parity bit-exact 10/10), mặt nạ `K/L/R` & `UI`, Stage 1–2 masks/depth/embeddings, giới hạn Light-only `[0.80, 1.20]·Y(T)`, quy mô không gian `sigma_s = 0.02·min(H,W) = 13.24 px`, và cache SOLO SegFormer MiT-B5 Round 10.0 (82 cửa sổ Level C, `63,946 px`). | **0 lượt inference mới** cho SD1.5, ControlNet, GroundingDINO, SAM2, Depth nguồn, hay SOLO. |
| **Đề xuất mới của GeoCERA Round 10.1** | (1) Nén base cô lập theo từng connected component của semantic parent trong `M_A`: `B'_j = m_j + kappa·(B_j - m_j)` kèm bảo vệ identity tại `kappa=1.0`.<br>(2) Mô hình phát xạ cộng `E_i(p) = q_i(p)·Y_ref_i·(2^DeltaEV - 1)·c_i` với `q_i = P_i · smoothstep(0, 3, d_i)`, `Y_ref_i = median(Y(T))` trên vành `2–12 px` thuộc mặt tiền cùng parent, chuyển đổi **Bradford CIE Illuminant E → D65** sang linear sRGB chuẩn hóa `Y(c_i)=1`, co tỷ lệ bảo toàn hue khi chạm ngưỡng `1.0`.<br>(3) Bộ 4 đối chứng khớp ngân sách `C1, C2, C3, C4`. | **Không** tuyên bố đây là mô hình BRDF vật lý hiệu chuẩn hay cài đặt nguyên bản của SOLO/LightLab. |
| **Tham số chẩn đoán vs Tham số ngoại sinh** | **Ngoại sinh (external):** 14 sắc độ `window_building` đo thực của SOLO (`used_fallback=False`, 14/14 nằm trong gamut sRGB dương sau Bradford E→D65).<br>**Chẩn đoán (diagnostic, khóa trước khi chạy):** `sigma_r = 1.0 EV`, `kappa ∈ {0.0, 0.5, 1.0}`, `DeltaEV ∈ {1.0, 2.0, 3.0}`, `p_i ~ U(0.30, 0.60)`, bán kính feather `3 px`, và 12 cặp prompt StreetCLIP đối xứng (24 prompt, tất cả `≤ 77` token). | Không tự điều chỉnh tham số theo từng ảnh hay sau khi xem kết quả. |

---

## 2. Giao thức thực nghiệm, Bất biến cứng và Xác minh đối chứng

### 2.1. Ma trận 12 biến thể & 3 relighting seeds (`360` đầu ra logic + `120` lượt dịch `C2`)
- **Thiết kế giai thừa chính 2×2:** `R10.1-0` (R4.2 `F`), `R10.1-1` (Ambient `kappa=0.5`), `R10.1-2` (Window `DeltaEV=2.0`), `R10.1-3` (Ambient `kappa=0.5` + Window `DeltaEV=2.0`).
- **4 đối chứng khoa học khớp ngân sách:**
  - `C1` (Ambient Brightness-Matched): nhân một hệ số vô hướng đồng nhất trong `M_A` sao cho độ sáng trung bình trên `M_A` khớp `R10.1-1`.
  - `C2` (Spatially Shuffled Window): dịch chuyển tất định tối đa **8 vị trí hợp lệ** trong cùng mặt tiền `L \ (K ∪ U ∪ all_SOLO_windows)`, khớp tổng năng lượng phát xạ `R10.1-2` trên từng lượt dịch rồi lấy trung bình chỉ số; đánh dấu `NA` khi slot không có cửa sổ hoạt động (`5/10` slot `window_ineligible`).
  - `C3` (Uniform Window Matched): bỏ điều biến không gian `q_i(p)` (dùng hệ số đồng nhất trên toàn `W_i`), khớp tổng năng lượng phát xạ `R10.1-2`.
  - `C4` (Neutral Window Matched): thay sắc độ ấm SOLO `c_i` bằng trắng trung tính `c_i = (1, 1, 1)`, khớp tổng năng lượng phát xạ `R10.1-2`.
- **Khảo sát độ nhạy OFAT:** Ambient `kappa ∈ {0.0 (R10.1-A00), 0.5 (R10.1-1), 1.0 (R10.1-A10)}`; Window `DeltaEV ∈ {1.0 (R10.1-W10), 2.0 (R10.1-2), 3.0 (R10.1-W30)}`.
- **Seeds `0, 1, 2`:** Chỉ điều khiển RNG tất định (SHA-256 theo `slot_id, seed, instance_id, purpose`) cho kích hoạt cửa sổ `z_i` và chọn mẫu sắc độ SOLO; dùng chung kết quả bốc thăm giữa `R10.1-2`, `R10.1-3`, `R10.1-W10`, `R10.1-W30`, `C2`, `C3`, `C4`. Tổng số cửa sổ hoạt động qua 3 seed: **`107 / 246` instance-seed (`43.5%`)**, khớp kỳ vọng phân bố `U(0.30, 0.60)` (`0.45`). `100%` cửa sổ (`246/246`) lấy được `Y_ref_i` từ vành cục bộ (`local_ring`, `median = 0.0279`, dải `[0.0086, 0.1199]`) và sắc độ từ bộ SOLO thực (`skip_reasons = 0`).

### 2.2. Xác minh bất biến Hard Keep & Sai số khớp đối chứng (Dữ liệu đo trực tiếp)

| Kiểm chứng | Phạm vi kiểm tra | Kết quả đo thực tế | Trạng thái |
|---|---|---|---|
| **R4.2 Parity (`R10.1-0 == F`)** | 10/10 slot × 3 seed | **Bit-exact 100%** (SHA-256 trùng khớp [parity-per-slot.csv](../phase5-r42-integration/parity-per-slot.csv)) | PASS |
| **Identity `kappa=1.0` (`R10.1-A10 == F`)** | 10/10 slot × 3 seed | **Bit-exact 100%** (`changed_pixel_frac = 0.0`, `LPIPS_F = 0.0`) | PASS |
| **Empty-domain Identity (`D07`)** | `D07` × 12 biến thể × 3 seed | **Bit-exact 100%** (`M_A = 0 px`, `W_elig = 0 px`) | PASS |
| **Hard Keep & UI sau vòng lặp PNG lossless** | 360/360 đầu ra + 120 lượt `C2` | `keep_pixel_error = 0`, `ui_byte_error = 0`, `outside_allowed_error = 0`, `r_unchanged_error = 0`, `rgb_mae_K = 0`, `rgb_mae_R = 0` | PASS |
| **Khớp ngân sách `C1 / C2 / C3 / C4`** | `C1` (9 ok, 1 empty), `C2` (120 shifts ok trên 5 slot × 3 seed × 8 shifts), `C3` (15 ok), `C4` (15 ok) | Sai số tương đối tối đa: `C1 = 1.82e-7`, `C2 = 2.13e-7`, `C3 = 2.21e-7`, `C4 = 9.13e-8`; tỷ lệ chạm trần RGB headroom `= 0.0000` trên mọi đối chứng | PASS |
| **Hồi quy unit + integration (UIT login node)** | `tests/unit/test_round10_1_experimental.py`, `tests/unit`, `tests/integration` | **`225 passed, 2 skipped` (`67.12s`, 0 GPU-s)** | PASS |

> **Lưu ý minh bạch về lỗi StreetCLIP Geographic Margin phát hiện trong quá trình audit & cách khắc phục:** Trong lần chạy đầu (job `518752`), `NighttimeStreetCLIP` trích xuất tên quốc gia từ khóa `country`/`class_name` thay vì khóa chuẩn `prompt_country` trong `labels.json`, dẫn tới 124 prompt quốc gia bị trùng nhau (`sc_geo_margin = 0.0`). Lỗi này đã được phát hiện ngay khi kiểm tra CSV, sửa dứt điểm trong [`scripts/refinement_round10_1.py`](../../scripts/refinement_round10_1.py) (kèm assertion kiểm tra đủ 124 quốc gia duy nhất), và chạy lại riêng phần chấm điểm `StreetCLIP` 124 quốc gia (job `519136`, `32.75s` GPU trên đúng 236 PNG duy nhất đã render sẵn) để cập nhật toàn bộ bảng thống kê và biểu đồ. Mọi job thử sai đều được hạch toán đầy đủ trong [gpu-accounting.csv](gpu-accounting.csv).

---

## 3. Kết quả định lượng (Dữ liệu đo trực tiếp)

> **Cảnh báo cỡ mẫu & độ phân giải kiểm định:** Toàn bộ suy luận thống kê được tổng hợp ở **cấp ảnh nguồn** (trung bình qua 3 seed trước khi tính paired delta, tuyệt đối không coi 30 ảnh là 30 mẫu độc lập). Với `n = 5` ảnh nguồn `window_eligible`, giá trị `p` nhỏ nhất có thể của exact two-sided paired sign-flip permutation test là `2 / 2^5 = 0.0625`; sau hiệu chỉnh Holm–Bonferroni cho họ 9 phép so sánh, `p_holm` tối thiểu là `0.5625`. Do đó mọi kết quả dưới đây mang tính **chẩn đoán định lượng có kiểm soát**, không tuyên bố ý nghĩa thống kê tổng quát cho toàn bộ 124 lớp.

### 3.1. Bảng tổng hợp chính trên nhóm Window-Eligible (`n = 5`: `D01, D04, D06, D08, D09`)

| Variant | DINOv3 (X→Syn) ↑ | Depth Cons. ↑ | LPIPS (X→Syn) ↓ | LPIPS (F→Syn) | SC Geo Margin ↑ | SC Night vs Day (Full) ↑ | SC Night vs DarkDay (Full) ↑ | SC Natural vs Artif (Full) ↑ | SC Night vs DarkDay (ROI) ↑ | SC Natural vs Artif (ROI) ↑ | FG Contrast IQR (EV) | FG Highpass Corr ↑ | Boundary MAE | Win→Facade EV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **R10.1-0 (R4.2 F)** | **0.9860** | 0.9886 | **0.2180** | 0.0000 | +0.0200 | -0.02594 | -0.02361 | **-0.00130** | -0.02365 | **-0.00180** | 2.148 | **1.0000** | 0.0000 | — |
| **R10.1-1 (Ambient κ=0.5)** | 0.9843 | 0.9893 | 0.2251 | 0.0046 | **+0.0207** | -0.02618 | -0.02363 | -0.00148 | -0.02373 | -0.00200 | 1.782 | 0.9922 | 0.0000 | — |
| **R10.1-2 (Window ΔEV=2)** | 0.9835 | 0.9899 | 0.2220 | 0.0060 | +0.0202 | -0.02566 | -0.02353 | -0.00176 | -0.02341 | -0.00301 | 2.136 | 0.9854 | 0.0253 | 1.59 |
| **R10.1-3 (Combined)** | 0.9818 | 0.9894 | 0.2290 | 0.0106 | **+0.0207** | -0.02588 | -0.02360 | -0.00212 | -0.02319 | -0.00355 | 1.768 | 0.9742 | 0.0253 | 1.66 |
| **C1 (Amb Bright-Matched)** | 0.9852 | 0.9879 | 0.2220 | 0.0005 | +0.0196 | **-0.02562** | **-0.02309** | -0.00152 | **-0.02294** | -0.00231 | 2.164 | 0.9991 | 0.0000 | — |
| **C2 (Shuffled Window)** | 0.9841 | 0.9879 | 0.2240 | 0.0092 | +0.0202 | -0.02569 | -0.02345 | -0.00193 | -0.02338 | -0.00335 | 2.150 | 0.9856 | 0.0004 | 1.78 |
| **C3 (Uniform Window)** | 0.9835 | 0.9899 | 0.2222 | 0.0063 | +0.0203 | -0.02567 | -0.02354 | -0.00176 | -0.02334 | -0.00313 | 2.137 | 0.9846 | 0.0300 | 1.61 |
| **C4 (Neutral Window)** | 0.9837 | 0.9903 | 0.2214 | 0.0052 | +0.0204 | -0.02599 | -0.02372 | -0.00132 | -0.02383 | -0.00208 | 2.136 | 0.9854 | 0.0303 | 1.59 |
| **R10.1-A00 (κ=0.0)** | 0.9838 | 0.9892 | 0.2260 | 0.0059 | +0.0200 | -0.02611 | -0.02367 | -0.00162 | -0.02379 | -0.00198 | 1.753 | 0.9888 | 0.0000 | — |
| **R10.1-A10 (κ=1.0)** | 0.9860 | 0.9886 | 0.2180 | 0.0000 | +0.0200 | -0.02594 | -0.02361 | -0.00130 | -0.02365 | -0.00180 | 2.148 | 1.0000 | 0.0000 | — |
| **R10.1-W10 (ΔEV=1.0)** | 0.9844 | 0.9892 | 0.2202 | 0.0030 | +0.0202 | -0.02584 | -0.02363 | -0.00145 | -0.02358 | -0.00214 | 2.124 | 0.9983 | 0.0100 | 0.55 |
| **R10.1-W30 (ΔEV=3.0)** | 0.9814 | **0.9910** | 0.2245 | 0.0104 | +0.0204 | -0.02529 | -0.02323 | -0.00245 | -0.02305 | -0.00444 | 2.139 | 0.9351 | 0.0473 | 2.55 |

### 3.2. Bảng tổng hợp trên toàn bộ tập (`All n = 10`), nhóm `Window-Ineligible (n = 5)` và phân tích khám phá loại `D06 (n = 4)`

| Tập con | Variant | DINOv3 ↑ | Depth ↑ | LPIPS (F→Syn) | SC Geo Margin ↑ | SC Night vs DarkDay (Full) ↑ | SC Natural vs Artif (Full) ↑ | SC Night vs DarkDay (ROI) ↑ | SC Natural vs Artif (ROI) ↑ | FG IQR (EV) | FG HP Corr ↑ | Changed Px (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All (`n=10`)** | R10.1-0 | 0.9812 | 0.9864 | 0.0000 | +0.0346 | -0.02168 | -0.00076 | -0.01903 | -0.00033 | 1.562 | 1.0000 | 0.00% |
| **All (`n=10`)** | R10.1-1 | 0.9803 | 0.9869 | 0.0027 | +0.0350 | -0.02169 | -0.00081 | -0.01905 | -0.00042 | 1.300 | 0.9929 | 22.50% |
| **All (`n=10`)** | R10.1-2 | 0.9800 | 0.9871 | 0.0030 | +0.0347 | -0.02164 | -0.00099 | -0.01891 | -0.00093 | 1.555 | 0.9919 | 0.26% |
| **All (`n=10`)** | R10.1-3 | 0.9790 | 0.9870 | 0.0057 | +0.0350 | -0.02167 | -0.00113 | -0.01878 | -0.00119 | 1.292 | 0.9830 | 22.51% |
| **All (`n=10`)** | C1 | 0.9808 | 0.9860 | 0.0003 | +0.0345 | **-0.02143** | -0.00083 | **-0.01867** | -0.00060 | 1.575 | 0.9991 | 22.87% |
| **Window-Inelig (`n=5`)** | R10.1-0 / R10.1-2 | 0.9765 | 0.9843 | 0.0000 | +0.0493 | -0.01976 | -0.00022 | -0.01441 | +0.00115 | 0.829 | 1.0000 | 0.00% |
| **Window-Inelig (`n=5`)** | R10.1-1 / R10.1-3 | 0.9763 | 0.9846 | 0.0007 | +0.0493 | -0.01975 | -0.00014 | -0.01438 | +0.00117 | 0.697 | 0.9938 | 5.19% |
| **Excl. D06 (`n=4`, khám phá)** | R10.1-0 | 0.9856 | 0.9880 | 0.0000 | +0.0283 | -0.02386 | -0.00267 | -0.02391 | -0.00330 | 2.161 | 1.0000 | 0.00% |
| **Excl. D06 (`n=4`, khám phá)** | R10.1-1 | 0.9839 | 0.9885 | 0.0042 | +0.0290 | -0.02413 | -0.00277 | -0.02425 | -0.00342 | 1.834 | 0.9919 | 33.81% |
| **Excl. D06 (`n=4`, khám phá)** | R10.1-2 | 0.9828 | 0.9898 | 0.0058 | +0.0285 | -0.02370 | -0.00327 | -0.02356 | -0.00484 | 2.153 | 0.9836 | 0.46% |
| **Excl. D06 (`n=4`, khám phá)** | R10.1-3 | 0.9811 | 0.9896 | 0.0101 | +0.0290 | -0.02401 | -0.00359 | -0.02351 | -0.00537 | 1.819 | 0.9717 | 33.82% |

### 3.3. So sánh ghép cặp (Paired Comparisons) cốt lõi trên `window_eligible (n = 5)`

| Phép so sánh | Δ DINOv3 (W/T/L, `p_holm`) | Δ SC Geo Margin (W/T/L, `p_holm`) | Δ Night vs DarkDay Full (W/T/L, `p_holm`) | Δ Night vs DarkDay ROI (W/T/L, `p_holm`) | Δ Natural vs Artif Full (W/T/L, `p_holm`) | Δ Natural vs Artif ROI (W/T/L, `p_holm`) | Δ FG IQR (EV) |
|---|---|---|---|---|---|---|---|
| **R10.1-1 vs R10.1-0 (Ambient)** | `-0.00169` (0/0/5, `0.56`) | `+0.00067` (4/0/1, `1.00`) | `-0.00002` (3/0/2, `1.00`) | `-0.00008` (2/0/3, `1.00`) | `-0.00017` (2/0/3, `1.00`) | `-0.00019` (2/0/3, `1.00`) | `-0.366` (0/0/5) |
| **R10.1-2 vs R10.1-0 (Window)** | `-0.00246` (1/0/4, `0.75`) | `+0.00022` (2/1/2, `1.00`) | `+0.00008` (2/1/2, `1.00`) | `+0.00024` (3/0/2, `1.00`) | `-0.00046` (2/1/2, `1.00`) | `-0.00121` (2/0/3, `1.00`) | `-0.012` (3/0/2) |
| **R10.1-3 vs R10.1-0 (Combined)** | `-0.00422` (0/0/5, `0.56`) | `+0.00073` (3/0/2, `1.00`) | `+0.00002` (3/0/2, `1.00`) | `+0.00046` (3/0/2, `1.00`) | `-0.00082` (2/0/3, `1.00`) | `-0.00174` (1/0/4, `1.00`) | `-0.380` (0/0/5) |
| **R10.1-1 vs C1 (vs Uniform Dark)** | `-0.00088` (1/0/4, `0.75`) | `+0.00108` (3/0/2, `1.00`) | **`-0.00054` (0/0/5, `0.56`)** | **`-0.00078` (0/0/5, `0.56`)** | `+0.00004` (2/0/3, `1.00`) | `+0.00031` (3/0/2, `1.00`) | `-0.382` (0/0/5) |
| **R10.1-2 vs C2 (vs Shuffled)** | `-0.00056` (2/0/3, `1.00`) | `+0.00006` (3/0/2, `1.00`) | `-0.00008` (2/0/3, `1.00`) | `-0.00003` (3/0/2, `1.00`) | `+0.00017` (3/0/2, `1.00`) | `+0.00033` (4/0/1, `1.00`) | `-0.014` (3/0/2) |
| **R10.1-2 vs C3 (vs Uniform Win)** | `-0.00001` (2/0/3, `1.00`) | `-0.00012` (0/1/4, `1.00`) | `+0.00001` (3/1/1, `1.00`) | `-0.00007` (2/0/3, `1.00`) | `+0.00000` (3/1/1, `1.00`) | `+0.00012` (5/0/0, `0.56`) | `-0.001` (0/1/4) |
| **R10.1-2 vs C4 (vs Neutral Win)** | `-0.00019` (3/0/2, `1.00`) | `-0.00020` (1/1/3, `1.00`) | `+0.00019` (3/1/1, `1.00`) | `+0.00042` (4/0/1, `1.00`) | `-0.00044` (2/1/2, `1.00`) | `-0.00093` (2/0/3, `1.00`) | `0.000` (1/3/1) |

### 3.4. Biểu đồ phân tích định lượng (7 hình)

![Hình 1 — Hiệu ứng giai thừa 2x2 Ambient x Window](figures/fig1_factorial_ambient_x_window.png)

![Hình 2 — Đánh đổi Nighttime Fidelity vs Geographic Preservation](figures/fig2_night_fidelity_vs_geo_preservation.png)

![Hình 3 — Độ nhạy OFAT theo kappa và DeltaEV](figures/fig3_ev_and_kappa_sensitivity.png)

![Hình 4 — Kích hoạt cửa sổ ngẫu nhiên và tương phản quang trắc cửa sổ/mặt tiền](figures/fig4_window_activation_and_coverage.png)

![Hình 5 — Độ ổn định qua 3 seed](figures/fig5_seed_robustness.png)

![Hình 6 — Naturalness vs Nighttime Fidelity và các đối chứng C1–C4](figures/fig6_naturalness_vs_night_fidelity.png)

![Hình 7 — Độ nhạy với ca lỗi D06 và tỷ lệ chạm ngưỡng Light-only / RGB headroom](figures/fig7_failure_and_control_diagnostics.png)

---

## 4. Kiểm tra trực quan toàn bộ 10/10 ảnh nguồn (`agent_qualitative_review_not_human_eval`)

> **Tách bạch nguồn bằng chứng:** Phần dưới đây là đánh giá định tính trực tiếp của agent sau khi quan sát toàn bộ **10/10 board** (`boards/D01.jpg..D10.jpg`), **10/10 bộ crop native 1:1** (`highlights/D01_highlight.jpg..D10_highlight.jpg`), và các ảnh cực trị độ nhạy (`kappa=0.0`, `DeltaEV=3.0`, các seed hoạt động `s1/s2` của `D08/D09`). Đây là `agent_qualitative_review_not_human_eval`, không thay thế đánh giá mù bởi con người. Bảng chi tiết lưu tại [visual-review.csv](visual-review.csv).

### Các điểm phát hiện trực quan quyết định

1. **`D01` (Macao — trường hợp tích cực nhất ở góc nhìn tổng thể nhưng lộ điểm yếu ở 1:1):** 18–23 cửa sổ chung cư phát sáng màu vàng ấm qua 3 seed; vượt rõ `C2 Shuffled` (vệt vàng dán bừa lên tường bê tông) và `C4 Neutral` (mảng trắng xám lạnh giống phản xạ ban ngày). Tuy nhiên ở crop 1:1, vùng sáng có dạng **tô phẳng mờ 3 px không hề có ánh sáng lan (spill)** lên bệ cửa/cục nóng điều hòa và bị hở 1 vệt dọc trong vòm cổng tầng trệt; `DeltaEV=3.0` biến cửa sổ thành mảng vàng chanh chói giả. Đồng thời, bóng đổ nắng chéo cực gắt trên lòng đường (nằm ngoài `M_A`) giữ nguyên 100% cảm giác ban ngày.
2. **`D06` (Guatemala — thất bại nghiêm trọng do lỗi SOLO lan truyền):** SOLO gán nhầm các **con tiện gỗ ban công hở và hốc tường gạch** tầng 2 của ngôi nhà xanh thành `window_building`. Khi Module W kích hoạt (`10–14` vùng/seed), các thanh gỗ lan can phát sáng vàng đục rất giả ở cả ảnh tổng lẫn crop 1:1. Ánh nắng trưa gắt trên mặt đường (`K`) không đổi.
3. **`D08` (Uruguay — biến động seed lớn & thất bại trên cửa sổ đóng chớp gỗ):** Ở `s0`, chỉ 1 cửa sổ nhỏ phía xa phát sáng (hầu như không thấy). Ở `s1` và `s2`, cửa sổ lớn kiểu thuộc địa sát bên phải kích hoạt: do cửa sổ gốc **đóng kín chớp gỗ có song sắt**, SOLO phủ mask lên cả khung cửa và lá chớp nên Module W sơn cả mảng chớp gỗ thành hình chữ nhật vàng xanh phẳng có 2 vệt tối hổng giữa và viền răng cưa — càng rõ sự giả tạo ở `DeltaEV=3.0`. Vệt nắng chói trên lòng đường (`K`) vẫn giữ nguyên.
4. **`D09` (Guam — 1 cửa sổ kính hiện đại hợp lý duy nhất ở `s1`):** Ở `s1`, tấm kính lớn tầng trệt bên phải (`8,883 px`) phát sáng màu hổ phách ấm khá tự nhiên vì giữ được đường đố kính và cắt gọn tại trụ cột `K`; tuy nhiên `s0/s2` chỉ bật 1 dải nhỏ gần như vô hình, còn toàn bộ nửa trái ảnh (bãi đậu xe nắng gắt, xe bán tải xanh dương và phản xạ trời xanh trên cửa sổ tầng trên) vẫn là ban ngày rõ rệt.
5. **`D04` (Montenegro) và 5 slot `window_ineligible` (`D02, D03, D05, D07, D10`):** Ở `D04`, `W_elig` chỉ `253 px` (1 ô nhỏ xa tít), còn tòa nhà chính và bóng cây nắng gắt trên vỉa hè đều nằm ngoài `M_A`; ở `D05`, tòa cao ốc trắng nằm trong `K` nên chỉ tán cây thay đổi nhẹ; ở `D02, D03, D07, D10`, ảnh gần như hoặc hoàn toàn bất biến so với `R4.2 F`.

### Ảnh minh họa tiêu biểu (Board & Crop native 1:1)

![D01 Macao — Board so sánh 12 khung](boards/D01.jpg)
![D01 Macao — Crop native 1:1](highlights/D01_highlight.jpg)

![D06 Guatemala — Board lỗi SOLO ban công gỗ](boards/D06.jpg)
![D06 Guatemala — Crop native 1:1](highlights/D06_highlight.jpg)

![D08 Uruguay — Board biến động seed và lỗi cửa chớp gỗ](boards/D08.jpg)

![D09 Guam — Board cửa sổ kính hiện đại và biên K](boards/D09.jpg)

Danh sách đầy đủ toàn bộ 10 board & 10 crop 1:1:
[D01](boards/D01.jpg) ([1:1](highlights/D01_highlight.jpg)) ·
[D02](boards/D02.jpg) ([1:1](highlights/D02_highlight.jpg)) ·
[D03](boards/D03.jpg) ([1:1](highlights/D03_highlight.jpg)) ·
[D04](boards/D04.jpg) ([1:1](highlights/D04_highlight.jpg)) ·
[D05](boards/D05.jpg) ([1:1](highlights/D05_highlight.jpg)) ·
[D06](boards/D06.jpg) ([1:1](highlights/D06_highlight.jpg)) ·
[D07](boards/D07.jpg) ([1:1](highlights/D07_highlight.jpg)) ·
[D08](boards/D08.jpg) ([1:1](highlights/D08_highlight.jpg)) ·
[D09](boards/D09.jpg) ([1:1](highlights/D09_highlight.jpg)) ·
[D10](boards/D10.jpg) ([1:1](highlights/D10_highlight.jpg))

---

## 5. Trả lời trực tiếp 10 câu hỏi khoa học (Q1–Q10)

| Câu hỏi | Trả lời ngắn gọn, dựa trực tiếp trên bằng chứng đo & kiểm tra trực quan |
|---|---|
| **Q1. Module A (Ambient) có làm dịu dấu hiệu nắng ban ngày và cải thiện Nighttime Fidelity so với `R4.2` không?** | **Không.** Dù nén thành công tương phản tiền cảnh trên `M_A` (`Δ FG IQR = -0.366 EV` trên `n=5`, `-0.262 EV` trên `n=9` ambient-eligible, 8/8 slot có thay đổi đều giảm), `R10.1-1` **không cải thiện** `StreetCLIP Night vs Darkened Day` (`-0.00002` full, `-0.00008` ROI, `p_holm=1.0`), làm giảm nhẹ `DINOv3` (`-0.00092` trên `n=10`, `-0.00169` trên `n=5`) và làm giảm `Natural vs Artificial Night` (`-0.00017`). Trên thực tế có hai nút thắt cứng: (i) giới hạn `[0.80, 1.20]·Y(T)` bóp chặt **`22.5%–69.1%`** pixel `M_A`, và (ii) các bóng đổ nắng gắt nhất (mặt đường, vỉa hè, mặt tiền chính ở `D01, D04, D05, D06, D08, D09`) nằm trong **`K`** nên hoàn toàn bất khả xâm phạm. |
| **Q2. Module A có vượt đối chứng `C1` (làm tối đồng nhất khớp độ sáng) không?** | **Không — thậm chí kém hơn trên Nighttime Fidelity.** `R10.1-1` thua `C1` trên **5/5 slot `window_eligible`** (`Δ Night vs DarkDay = -0.00054` full, `-0.00078` ROI, `p=0.0625`), thua nhẹ trên `DINOv3` (`-0.00088`) và `FG Highpass Corr` (`-0.0069`), dù `C1` chỉ đổi độ sáng đồng nhất (`LPIPS_F = 0.0005` so với `0.0046` của `R10.1-1`). Nén tương phản cục bộ trong khung ±20% làm phẳng chiều sâu mặt tiền nhưng không xóa được nguồn sáng định hướng ban ngày. |
| **Q3. Module W (Semantic Window Emission) có cải thiện Nighttime Fidelity trên `window_eligible (n=5)` không?** | **Tín hiệu định lượng cực nhỏ và bị triệt tiêu bởi suy giảm độ tự nhiên.** `R10.1-2` chỉ nhích `+0.00008` full / `+0.00024` ROI trên `Night vs Darkened Day` (`p_holm=1.0`), trong khi làm **giảm `Natural vs Artificial Night`** (`-0.00046` full, `-0.00121` ROI), giảm `DINOv3` (`-0.00246`) và giảm `FG Highpass Corr` (`-0.0146`). Trực quan 1:1 cho thấy hiệu ứng phát xạ phẳng không có light spill chỉ tạm chấp nhận ở quy mô xa trên `D01` và 1 tấm kính `D09 (s1)`, còn `D06` và `D08 (s1/s2)` trông giả rõ rệt. |
| **Q4. Tổ hợp `R10.1-3` có tạo tương tác cộng hưởng (synergy) giữa Ambient và Window không?** | **Không.** Trong bảng giai thừa 2×2 ([factorial-effects.csv](factorial-effects.csv)), tương tác `Ambient × Window` gần bằng `0` hoặc âm trên hầu hết chỉ số (`Full Night vs DarkDay = -0.000052`, `Natural vs Artif = -0.000187` full / `-0.000342` ROI, `DINOv3 = -0.000067`). Phối hợp hai module chỉ cộng dồn chi phí `LPIPS_F` (`0.0106`) và giảm `DINOv3` (`-0.00422`) cùng `Natural vs Artif` (`-0.00082` full / `-0.00174` ROI). |
| **Q5. `R10.1-2` có vượt 3 đối chứng `C2` (Shuffled), `C3` (Uniform Window) và `C4` (Neutral) không?** | **Hỗn hợp, không chứng minh được ưu thế vượt trội tổng thể:**<br>- **vs `C2` (Shuffled):** `R10.1-2` **không** thắng `C2` trên `Night vs DarkDay` (`-0.00008` full, `-0.00003` ROI), nhưng **tốt hơn về mặt hình học & trực quan**: thắng `5/5` trên `Depth Consistency` (`+0.00196`, `p=0.0625`), thắng `4/5` trên `ROI Natural vs Artif` (`+0.00033`), và trên ảnh trực quan `C2` rõ ràng dán vệt vàng sai chỗ lên tường đặc.<br>- **vs `C3` (Uniform Window):** Gần như **tương đương** về mọi chỉ số (`Δ < 0.00007` trên StreetCLIP, `Δ DINO = -0.000009`); `q_i(p)` chỉ giúp biên mềm hơn đôi chút (`Boundary MAE = 0.0253` vs `0.0300`, `ROI Natural` thắng `5/5` với `+0.00012`).<br>- **vs `C4` (Neutral):** Sắc độ ấm SOLO giúp `Night vs DarkDay` nhỉnh hơn `+0.00019` full / `+0.00042` ROI (4/5 ROI wins) và trực quan nhìn giống đèn trong nhà hơn mảng xám lạnh của `C4`, **nhưng** lại làm `Natural vs Artif` tệ hơn (`-0.00044` full / `-0.00093` ROI) vì sắc vàng rực làm lộ rõ hơn lỗi tô phẳng và lỗi mask ở `D06/D08`. |
| **Q6. Độ nhạy theo `kappa` và `DeltaEV` cho thấy điều gì?** | **Không tồn tại "điểm ngọt" tốt hơn `R4.2`:**<br>- Giảm `kappa` (`1.0 → 0.5 → 0.0`): `DINOv3` giảm đơn điệu (`0.9860 → 0.9843 → 0.9838`), `Natural vs Artif` giảm (`-0.00130 → -0.00148 → -0.00162`), `Night vs DarkDay` không cải thiện (`-0.02361 → -0.02363 → -0.02367`).<br>- Tăng `DeltaEV` (`1.0 → 2.0 → 3.0`): `Win→Facade EV` tăng đúng thiết kế (`0.55 → 1.59 → 2.55 EV`) và `ROI Night vs DarkDay` nhích nhẹ (`+0.00007 → +0.00024 → +0.00060`), **nhưng** đánh đổi mạnh bằng sụt giảm `Natural vs Artif` (`-0.00033 → -0.00121 → -0.00264` ROI), `DINOv3` (`-0.00160 → -0.00246 → -0.00458`) và `FG Highpass Corr` (`0.998 → 0.985 → 0.935`). |
| **Q7. Bằng chứng địa lý có được bảo toàn tuyệt đối không?** | **Có về mặt bất biến pixel và biên địa lý StreetCLIP, nhưng có hao hụt nhỏ trên `DINOv3`:** `Keep/UI/Outside/R error = 0.0` trên 360/360 đầu ra; `StreetCLIP Geo Margin` (124 quốc gia target–confuser) **không suy giảm** (`R10.1-0 = +0.03463` vs `R10.1-3 = +0.03501`, `Δ = +0.00038`, `p_holm=1.0`); `Depth Consistency` giữ ổn định (`0.9864 → 0.9870`). Tuy nhiên `DINOv3` giảm nhẹ nhất quán trên mọi biến thể chỉnh sửa (`-0.0017` với Ambient, `-0.0025` với Window, `-0.0042` với Combined trên `n=5`). |
| **Q8. Tác động của biến động ngẫu nhiên giữa 3 seed và lỗi thượng nguồn (`D06`, `D08`) lớn cỡ nào?** | **Rất lớn trên các ảnh ít cửa sổ (`D08, D09`) và trên ca false-positive `D06`:** Với `D08`, chỉ riêng `s2` (kích hoạt 3 cửa sổ gồm cửa chớp lớn) làm `Δ Night vs DarkDay` nhảy vọt `+0.00139` trong khi `s0/s1` gần `0` (`Fig. 5`), dù trực quan `s1/s2` lại trông rất giả. Khi loại thử `D06` (phân tích khám phá `n=4`), `Δ Night vs DarkDay (Full)` của `R10.1-2` tăng từ `+0.00008` lên `+0.00016`, nhưng **`Natural vs Artif` vẫn tệ hơn R4.2** (`-0.00060` full, `-0.00153` ROI) do lỗi cửa chớp `D08` và thiếu light spill ở `D01`. |
| **Q9. Chi phí tính toán & tính tái lập của Round 10.1 như thế nào?** | **0 lượt inference nặng mới** (SD1.5, ControlNet, Segmentation, Depth nguồn, SOLO = 0). Toàn bộ 360 đầu ra logic + 120 lượt `C2` được render CPU trong `594.8s` và khử trùng lặp còn **236 PNG duy nhất** (`49.17%`), đánh giá GPU (`DINOv3 + Depth + LPIPS + StreetCLIP`) trong `181.8s` (peak VRAM `3.85 GB` allocated trên `mig1-18`). Tổng hạch toán Slurm gồm cả 4 job lỗi/chạy lại là **`1,345s` (`0.3736 MIG-device-hours`)**. |
| **Q10. Nên tiếp tục tối ưu hậu xử lý dưới Hard Keep hay dừng tại đây và giữ `R4.2`?** | **Dừng hậu xử lý quang trắc dưới Hard Keep và giữ nguyên `R4.2`.** Ba giới hạn mang tính cấu trúc đã được chứng minh thực nghiệm: (1) `5/10` slot Condition D không có cửa sổ Level C nào (và tổng `W_elig` trên 10 ảnh chỉ chiếm `0.26%` pixel ảnh khi hoạt động); (2) mặt đường/vỉa hè/biển hiệu/tòa nhà mang nắng gắt ban ngày nằm trong `K` khiến Ambient trong `[0.80, 1.20]·Y(T)` không thể tạo cảm giác ban đêm đồng nhất; (3) phát xạ cộng thuần túy trong mask SOLO dễ lộ lỗi false positive (`D06`), vật cản đóng kín (`D08`) và thiếu hoàn toàn ánh sáng hắt vật lý lên khung cửa/tường. Cần chuyển hướng nghiên cứu sang đánh giá **Soft Keep có kiểm soát** hoặc relighting sinh ảnh có kiểm chứng bằng chứng địa lý (ngoài phạm vi vòng này). |

---

## 6. Hạch toán tài nguyên UIT & Tái lập (Reproducibility)

Toàn bộ thí nghiệm chạy cách ly tuyệt đối trong `/tmp/geocera-r10-1-659443856` trên `h200node01` (`mig1-18`, `1g.18gb`), **0 byte** ghi lên `/home` hoặc `/datastore`, không can thiệp bất kỳ tệp hay Slurm job Phase 6 nào.

| Job ID | Tên job | Mục đích | Trạng thái | Thời gian (`sacct`) | MIG-device-hours | Ghi chú |
|---|---|---|---|---:|---:|---|
| `login-pytest` | `r10-1-pytest` | Full unit + integration pytest trên login node (`225 passed, 2 skipped`) | COMPLETED | `67.1s` | `0.0000` | 0 GPU-s |
| `518752` | `r10-1-gpu` | Protocol + smoke + CPU render (`594.8s`) + 236 GPU eval (`149.0s`, peak VRAM `3.85 GB`) | FAILED (`1:0`) | `989s` | `0.2747` | Toàn bộ CPU render & GPU eval xong 100%; lỗi ở bước `export` cuối do numpy truthiness |
| `518924` | `r10-1-exp` | Chạy lại riêng `export` (boards, 1:1 highlights, gallery JPEGs) | COMPLETED | `40s` | `0.0111` | Tái sử dụng `/tmp/geocera-r10-1-659443856/run`, 0 re-render |
| `519006` | `r10-1-dl` | Tải `r10_1_export.tar.gz` (`49 MB`, SHA-256 `99ec08f1...`) về local scratch | COMPLETED | `7s` | `0.0019` | Xác minh SHA-256 bit-exact |
| `519047–519122` | `r10-1-sc..sc5` | 4 lần chạy lỗi import/argument cho job vá `StreetCLIP` 124 quốc gia | FAILED (`1:0`) | `177s` | `0.0492` | Hạch toán đầy đủ vào tổng chi phí |
| `519136` | `r10-1-sc6` | Tính chính xác `StreetCLIP` 124-country geographic margin trên 236 PNG duy nhất (`32.75s` GPU) | COMPLETED | `132s` | `0.0367` | Khắc phục khóa `prompt_country`; đã vá cả `scripts/refinement_round10_1.py` |
| **TỔNG SLURM** | **8 jobs** | **4 hoàn tất, 4 thất bại/thử lại** | **SUMMARY** | **`1,345s`** | **`0.3736`** | **0 lượt SD1.5 / ControlNet / Seg / Depth-src / SOLO mới** |

- **SOLO Nighttime Illuminants SHA-256 (không commit vào repo theo chính sách bản quyền/hygiene):** `119881bff41cb40154fddc9e1f4b19fc85aec110ca3e3cd7b68b2eec9a9d6d79` (`14` mẫu `window_building`, `used_fallback=false`).
- **Activation Manifest SHA-256:** `4d0ef5d510f61ef8c051f7670952fdda46c0a5e90220e939b9733f7cc244562f`.
- **Môi trường phần mềm UIT:** Python `3.12.16`, PyTorch `2.8.0+cu128` (`NVIDIA H200 MIG 1g.18gb`), NumPy `2.5.5`, SciPy `1.18.1`, Pillow `13.0.0`.
