# GeoCERA — Phase 5 Generation Refinement Round 9.1
## Final Light Rain Refinement: Bounded Reflection, Mask Robustness & Rain Visibility (Condition B)

> **Trạng thái nghiệm thu:** Experimental refinement (độc lập hoàn toàn trong `src/geocera/experimental/round9_1.py` và `configs/round9_1_experimental.json`). **Không sửa đổi** core pipeline, `configs/base.json`, `configs/r42.json`, bốn tài liệu kiến trúc/đặc tả/kế hoạch, các ứng viên `A8.2`/`R8.6`, artifact lịch sử hay nhánh/job Phase 6.
> **Quyết định cuối cho Condition B:** **Đóng nhánh hậu xử lý Condition B và giữ nguyên `R4.2` làm baseline chính thức cho Condition B** (xem lập luận chi tiết ở Mục 7, Q10). Chưa promote biến thể nào vào core, chưa chạy 48 ảnh mới và chưa chuyển sang Condition D.

---

## 1. Động lực, Phạm vi và Giao thức Khóa Trước

Round 9 đã kiểm chứng tầng hậu xử lý mặt đường ướt (*Wet Surface Reflection*) và tia mưa theo độ sâu (*Depth-aware Rain Streaks*) kế thừa từ **CascadeRS** (*Rain Beyond Streaks*, commit `7c480e11f93fc008dc824ed272cddec8522bb135`), phát hiện bốn nút thắt cốt lõi: (1) bùng nổ hệ số khuếch đại độ sáng `B_W / B_F` trên đường tối (`B06: 6.34×`, `B02: 11.09×`), (2) artifact chấm tròn (*polka-dot*) quanh các lỗ `Keep` nhỏ trong `M_W`, (3) tia mưa quá gắt/đứt đoạn kèm nghi vấn độ thiên lệch của Naturalness CLIP cũ, và (4) rò rỉ tia mưa lên sàn nội thất bảo tàng `B03`.

**Round 9.1** là vòng refinement cuối cùng dự kiến cho Condition B nhằm: (i) thực hiện **kiểm toán khoa học toàn diện** đối với Round 9 & CascadeRS, (ii) kiểm chứng xem **Bounded Contrast (`R9.1-1`)**, **Mask Support `C(p)` (`R9.1-2`)** và **3 chế độ tia mưa tinh chỉnh (`S1/S2/S3`)** có giải quyết triệt để các failure cases mà vẫn vượt qua 5 đối chứng khoa học (`C1–C5`) hay không, và (iii) kiểm chứng **Indoor Eligibility Diagnostic** trên 10/10 nguồn.

### Phạm vi khóa cứng (`protocol-manifest.json`)

- **Tập nguồn & seeds:** Đúng **10 slot B3 Condition B (`B01–B10`)** từ `reports/phase5-qualitative-b3/sample.jsonl` và đúng **3 procedural rain seeds** của Round 9 (`child_seed(42, "round9-procedural-rain-seed", [sample_id, slot_id, rep])`). `B03` (`M_W = 0%`) luôn nằm trong `All` (`n = 10`) và tách khỏi `Road_editable` (`n = 9`, thứ tự khóa `B01, B02, B04, B05, B06, B07, B08, B09, B10`).
- **Tái sử dụng 100% cache R4.2 & Round 9:** `10/10` lossless PNG `R4.2` đạt bit-exact parity (`R9.1-0 == R4.2`), **`0` lượt SD1.5, ControlNet, GroundingDINO/SAM2 hay Depth Anything V2 inference mới**, tái sử dụng **`124` mục GPU metric nặng** (DINOv3, Depth, LPIPS, Road-ROI CLIP) từ cache Round 9 theo SHA-256 pixel hash.
- **Ma trận thực nghiệm:** **25 biến thể × 3 seeds × 10 nguồn = 750 tổ hợp bảng chính + 72 ảnh hoán vị vòng `R91-C2` (8 cyclic shifts × 9 nguồn)**. Mọi tham số, công thức và 12 nhóm prompt StreetCLIP (`max ≤ 16/77` token, `truncation=False`, không chứa từ khoá đặc thù pilot) đều được khóa trước khi sinh ảnh.
- **Liên kết sản phẩm:**
  - Gallery tương tác (native `1536×662`, slider, zoom 1:1, Blind Review + Reveal ID, 16 bản đồ chẩn đoán): [index.html](index.html)
  - Bảng dữ liệu: [summary.csv](summary.csv) · [paired-comparisons.csv](paired-comparisons.csv) · [b08-b09-dino-influence.csv](b08-b09-dino-influence.csv) · [round9-scientific-audit.csv](round9-scientific-audit.csv) · [indoor-eligibility-diagnostics.csv](indoor-eligibility-diagnostics.csv) · [xai-support-diagnostics.csv](xai-support-diagnostics.csv) · [shuffled-c2-permutations.csv](shuffled-c2-permutations.csv) · [leave-one-out.csv](leave-one-out.csv) · [per-slot-per-seed.csv](per-slot-per-seed.csv) · [visual-review.csv](visual-review.csv) · [gpu-accounting.csv](gpu-accounting.csv) · [cache-accounting.csv](cache-accounting.csv) · [reproducibility.csv](reproducibility.csv) · [configuration.csv](configuration.csv)

---

## 2. Kiểm toán Khoa học Round 9 & CascadeRS (`round9-scientific-audit.csv`)

Trước khi chạy ma trận chính, Round 9.1 thực hiện 4 kiểm toán bắt buộc và đã cập nhật mục hiệu đính khoa học vào [reports/phase5-refinement-round9/README.md](../phase5-refinement-round9/README.md) (không ghi đè bất kỳ artifact số liệu/ảnh lịch sử nào của Round 9):

1. **2.1 — Kiểm toán Inward Feather & Lỗ `Keep` Stage 1:**
   - Đo trực tiếp `compute_inward_feather()` xác nhận ở độ phân giải `1536×662`, bán kính feather địa lý là **`geo_radius = 3 px`** (`max(3, round(0.005 × 662))`), còn `grid_radius = 24 px` **chỉ áp dụng cho ranh giới lưới XAI 3×3 (`tile is not None`)**. Do không vùng `road` nào trong `B01–B10` vượt ngưỡng 25% diện tích để chia ô, có đúng **`0 / 10` pixel trên `M_W` chịu feather `24 px`**.
   - **Phát hiện kiến trúc quan trọng về mặt nạ đường:** Trong Stage 2 (`scoring_regions()`), `LockedSources.source()` trả về mặt nạ `road` đã bị cắt bỏ toàn bộ `blocked` (`road marking`, `lane marking`, `T1`, xe), khiến mặt nạ trimmed trùng khít với `M_W`. Khi giải mã đúng **Stage 1 SAM 2.1 semantic `road` mask nguyên bản** (`M_road, Stage 1`), giao `M_road ∩ M_R ∩ ~UI` khớp bit-exact `10/10` với `M_W`, đồng thời lộ rõ **`1,048` lỗ `Keep` nhỏ (`≤ 2,500 px`)** phân bố dày đặc trong `M_road \ M_W` (nhiều nhất: `B10: 247`, `B09: 191`, `B02: 185`, `B04: 170`, `B07: 97`). Trên `B02`, mật độ lỗ dày tới mức **`73.2%`** diện tích `M_W` nằm trong vùng feather `3 px` (`mean(f_W) = 0.462`, `C_mean = 0.620`).
   - Do đó, nguyên nhân thật của artifact polka-dot là **mật độ lỗ `Keep` nội vùng cắt vào `M_road` + feather địa lý `3 px` kết hợp bước nhảy độ sáng lớn** (không phải feather 24 px).
2. **2.2 — Kiểm toán Chuẩn Kênh CascadeRS (`R91-CascRS-Corr` vs `R9-C1` vs `R9-W75`):**
   - Trong mã nguồn CascadeRS `7c480e11`, `weather_render.py:72` đảo BGR→RGB (`img[..., ::-1]`) rồi `puddles.py:377` gọi `cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)` trên mảng RGB uint8 — tức áp công thức fixed-point 15-bit của OpenCV `((3735·R + 19235·G + 9798·B + 16384) >> 15)` (`≈ 0.114R + 0.587G + 0.299B`, làm tròn uint8) thay vì `0.299R + 0.587G + 0.114B` float ở `R9-C1`.
   - Đã kiểm chứng trên máy local với fixture đỏ/xanh bất đối xứng: `apply_cascaders_faithful_wet()` đạt sai số `0` ở bước grayscale fixed-point và khớp OpenCV `create_glittering_reflection()` `99.9996%` (`max_diff = 1` ở làm tròn blur), trong khi `R9-C1` cũ lệch `MAE = 34.07, max = 142` trên nền đỏ đậm.
   - Trên `B01–B10`, `R91-CascRS-Corr` khác hash `R9-C1` trên `9/9` nguồn có đường — lớn nhất trên nhựa đỏ `B09` (`RGB MAE = 4.03`, `max = 11`, `91.6%` pixel `M_W` đổi, gate mean giảm `0.801 → 0.743`), `B04` (`MAE = 3.05`) và `B06` (`MAE = 1.87`), nhưng **không làm thay đổi bất kỳ kết luận định lượng nào của Round 9** (xem Q1).
3. **2.3 — Diễn giải Đối chứng XAI (`R9.1 == R9-C2`):**
   - Xác minh `q_W` có phương sai nội vùng bằng `0.0` (`ptp = 0.0`, `std ≤ 5.96e-8`) trên cả `9/9` nguồn và `R9.1 == R9-C2` khớp bit-exact `10/10`. Do matching theo từng nguồn bị đồng nhất toán học khi `q_W` là hằng số nội vùng, Round 9.1 tách kiểm định đóng góp XAI *giữa các nguồn* bằng hai đối chứng không suy biến: **`R91-C1` (1 hệ số `λ_uniform = 0.423129` duy nhất toàn tập)** và **`R91-C2` (8 hoán vị vòng `q_W` gộp theo nguồn trước suy luận)**.
4. **2.4 — Hai Bộ Naturalness StreetCLIP Cân Bằng Mới:**
   - Giữ nguyên `clip_natural_minus_artificial` (cũ) để đối chiếu lịch sử, đồng thời bổ sung: (i) **`NatRain−ArtRain`** (cân bằng ngữ nghĩa mưa ở cả hai cực, `≤ 16` token) và (ii) **`NatGen−SynGen`** (trung tính thời tiết ở cả hai cực, `≤ 14` token), loại bỏ hoàn toàn từ khoá đặc thù pilot.

---

## 3. Phương pháp & Công thức Khóa Trong Round 9.1

- **Experiment A — Bounded Wet Surface (`R9.1-1`, sensitivity `λ_W ∈ {0.25, 0.50, 0.75}`):** Giữ nguyên `R_b, B_F, Y_R, v_b` đã cache của Round 9 trong linear RGB; thay tỷ số không chặn `B_W / B_F` bằng tương phản chuẩn hoá đối xứng (proposed normalized contrast heuristic, không tuyên bố là BRDF hiệu chuẩn vật lý):
  $$c(p) = \frac{Y_R(p) - B_F(p)}{Y_R(p) + B_F(p) + \varepsilon} \in [-1, 1], \qquad \alpha(p) = \lambda_W \cdot M_W(p) \cdot f_W(p) \cdot q_W(p), \qquad g_{\text{new}}(p) = 1 + \alpha(p)\,c(p) \in [1-\lambda_W,\; 1+\lambda_W].$$
- **Experiment A — Mask-Support-Aware Reflection (`R9.1-2`, sensitivity `R91-BWS25/BWS75`):** Dùng đúng Gaussian kernel phản chiếu đã khóa (`17×17`, `σ = 21.33 px` ở `1536×662`, không thêm bán kính mới) và Stage 1 semantic `road` mask $M_{\text{road}}$ nguyên bản (không morphology-fill `Keep`, không dilation quyền):
  $$C(p) = \operatorname{clip}\!\left(\frac{G(M_W)(p)}{G(M_{\text{road}})(p) + \varepsilon},\; 0,\; 1\right), \qquad \alpha_{\text{support}}(p) = \alpha(p)\,C(p), \qquad g_{\text{support}}(p) = 1 + \alpha_{\text{support}}(p)\,c(p).$$
- **Experiment B — Rain Streak Refinement (`r = 20`, dùng chung 3 procedural rain random fields CRN của Round 9):**
  - `S0` (`R9.2` cache): nguyên bản 10 lớp (`thickness = 6..1`).
  - `S1` (`R9.1-3`, ghép `R9.1-6`): giảm nửa độ mờ $A_{\text{soft}} = 0.5 \cdot A_{\text{old}}$.
  - `S2` (`R9.1-4`, ghép `R9.1-7`): giữ nguyên toàn bộ schedule nhưng đặt `thickness_j = 1 px` cho mọi lớp $j=1..10$.
  - `S3` (`R9.1-5`, ghép `R9.1-8`): `S2` khớp tổng độ mờ chỉnh sửa trong `M_R · f_R` sau clip với `S0` bằng tìm kiếm nhị phân 60 bước (sai số dư `< 1e-4`), tách riêng vai trò hình dạng mảnh khỏi tổng lượng mưa.
- **5 Đối chứng Khoa học (`C1–C5`):** `R91-C1` (Global Uniform XAI `λ_u = 0.423129`, sai số dư tổng alpha `0.00e+00`), `R91-C2` (8 cyclic shifts của `q_W` trên thứ tự khóa 9 nguồn, mỗi shift khớp tổng alpha toàn tập rồi trung bình theo nguồn trước suy luận), `R91-C3` (Brightness-only khớp trung bình luminance của `R9.1-2`), `R91-C4` (Full-frame matched-opacity `S0` trên `~UI` khớp `sum(A_safe)` của `R9.2` — **diagnostic only**, `candidate_eligible = False`), `R91-C5` (Bounded Wet không support `C(p)`, khớp tổng alpha từng slot với `R9.1-2`).

---

## 4. Kết quả Định lượng & Kiểm định Thống kê

> **Bất biến cứng (`reproducibility.csv`):** `10/10` slot `R9.1-0` đạt bit-exact SHA-256 với `R4.2`; `30/30` cặp slot-seed dùng chung 100% cùng `rain_state_sha256` cho cả 25 biến thể; **toàn bộ 23 biến thể candidate/control/audit giữ tuyệt đối `Keep Error = 0`, `UI Error = 0`, `Outside-Allowed Error = 0`**, không NaN/Inf, và mọi biến thể bounded có **`wet_gain_gt2_frac = 0.00%`** (`g_max ≤ 1 + λ_W`). Mọi phép kiểm định ghép cặp đều trung bình hoá 3 seeds (và 8 shifts của `C2`) theo từng ảnh nguồn trước khi suy luận (`n = 9` cho `Road_editable`, `n = 10` cho `All`), kèm hiệu chỉnh Holm–Bonferroni theo 6 họ tiền định `F1–F6`.

### 4.1. Bảng tổng hợp 25 biến thể (`Road_editable n = 9`, sau khi gộp theo nguồn)

| Variant | Nhóm | DINO ↑ | Depth ↑ | LPIPS vs R4.2 | Rainy−Clear ↑ | Wet−Dry ROI ↑ | Old Nat−Art ↑ | **NatRain ↑** | **NatGen ↑** | HP Int ↑ | HP Bnd ↑ | Hole Δ ↓ | Gain Max | `>2×` (%) | Keep Err |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **R9.1-0** (R4.2 Base) | Main | **0.9939** | **0.9930** | 0.0000 | −0.0116 | −0.0301 | **−0.0097** | **+0.0196** | **−0.0028** | **1.0000** | **1.0000** | 0.0000 | — | 0.00% | 0.00 |
| **R9.1-1** (Bounded 0.50) | Main | 0.9900 | 0.9892 | 0.0115 | −0.0105 | −0.0235 | −0.0127 | +0.0179 | −0.0033 | 0.9557 | 0.9206 | 0.0140 | 1.272× | **0.00%** | 0.00 |
| **R9.1-2** (Bnd+Supp 0.50) | Main | 0.9903 | 0.9892 | 0.0102 | −0.0104 | −0.0235 | −0.0125 | +0.0182 | −0.0033 | 0.9677 | 0.9527 | 0.0107 | 1.267× | **0.00%** | 0.00 |
| **R9.1-3** (S1 Soft 0.5×) | Main | 0.9923 | 0.9925 | 0.0026 | −0.0063 | −0.0140 | −0.0158 | +0.0175 | −0.0033 | 0.9287 | 0.9947 | 0.0003 | — | 0.00% | 0.00 |
| **R9.1-4** (S2 Thin 1px) | Main | 0.9905 | 0.9909 | 0.0050 | −0.0024 | −0.0084 | −0.0194 | +0.0159 | −0.0038 | 0.8225 | 0.9839 | 0.0004 | — | 0.00% | 0.00 |
| **R9.1-5** (S3 Thin Match) | Main | 0.9893 | 0.9908 | 0.0102 | +0.0008 | −0.0046 | −0.0228 | +0.0142 | −0.0042 | 0.7269 | 0.9683 | 0.0006 | — | 0.00% | 0.00 |
| **R9.1-6** (Wet+Supp+S1) | Main | 0.9874 | 0.9888 | 0.0125 | −0.0058 | −0.0080 | −0.0182 | +0.0160 | −0.0039 | 0.9092 | 0.9480 | 0.0108 | 1.267× | 0.00% | 0.00 |
| **R9.1-7** (Wet+Supp+S2) | Main | 0.9855 | 0.9877 | 0.0146 | −0.0019 | −0.0012 | −0.0218 | +0.0145 | −0.0043 | 0.8099 | 0.9384 | 0.0109 | 1.267× | 0.00% | 0.00 |
| **R9.1-8** (Wet+Supp+S3) | Main | 0.9835 | 0.9870 | 0.0194 | +0.0016 | +0.0034 | −0.0256 | +0.0127 | −0.0048 | 0.7108 | 0.9242 | 0.0109 | 1.267× | 0.00% | 0.00 |
| **R91-BW25** (Bnd 0.25) | Sens | 0.9919 | 0.9905 | 0.0035 | −0.0110 | −0.0276 | −0.0106 | +0.0193 | −0.0028 | 0.9872 | 0.9735 | 0.0070 | 1.136× | 0.00% | 0.00 |
| **R91-BW75** (Bnd 0.75) | Sens | 0.9876 | 0.9893 | 0.0197 | −0.0103 | −0.0210 | −0.0143 | +0.0167 | −0.0038 | 0.9043 | 0.8638 | 0.0210 | 1.408× | 0.00% | 0.00 |
| **R91-BWS25** (Bnd+S 0.25) | Sens | 0.9922 | 0.9906 | 0.0030 | −0.0110 | −0.0278 | −0.0103 | +0.0195 | −0.0026 | 0.9901 | 0.9849 | 0.0054 | 1.134× | 0.00% | 0.00 |
| **R91-BWS75** (Bnd+S 0.75) | Sens | 0.9880 | 0.9893 | 0.0181 | −0.0100 | −0.0208 | −0.0142 | +0.0170 | −0.0036 | 0.9280 | 0.9129 | 0.0161 | 1.401× | 0.00% | 0.00 |
| **R91-CascRS-Corr** (Fixed) | Audit | 0.9797 | 0.9901 | 0.0395 | −0.0073 | −0.0154 | −0.0208 | +0.0126 | −0.0063 | 0.8891 | 0.5849 | 0.0734 | — | 0.00% | 0.00 |
| **R91-C1** (Global Unif XAI) | Ctrl | 0.9907 | 0.9891 | 0.0085 | −0.0105 | −0.0235 | −0.0120 | +0.0185 | −0.0031 | 0.9744 | 0.9600 | 0.0095 | 1.274× | 0.00% | 0.00 |
| **R91-C2** (8-Shift Shuffled) | Ctrl | 0.9909 | 0.9892 | 0.0086 | −0.0105 | −0.0240 | −0.0119 | +0.0186 | −0.0030 | 0.9727 | 0.9591 | 0.0093 | 1.276× | 0.00% | 0.00 |
| **R91-C3** (Brightness-Only) | Ctrl | 0.9913 | 0.9915 | 0.0079 | −0.0114 | −0.0258 | −0.0107 | +0.0192 | −0.0030 | 0.9690 | 0.9355 | 0.0152 | — | 0.00% | 0.00 |
| **R91-C4** (Full-Frame Match) | Diag | 0.9921 | 0.9911 | 0.0023 | −0.0106 | −0.0268 | −0.0114 | +0.0190 | −0.0029 | 0.9933 | 0.9983 | 0.0000 | — | 0.00% | **22.59** |
| **R91-C5** (No-Supp Matched) | Ctrl | 0.9901 | 0.9893 | 0.0106 | −0.0105 | −0.0240 | −0.0126 | +0.0180 | −0.0034 | 0.9597 | 0.9263 | 0.0135 | 1.252× | 0.00% | 0.00 |
| **R9.1** (Old Unbnd 0.50) | Ref | 0.9842 | 0.9896 | 0.0256 | −0.0101 | −0.0199 | −0.0145 | +0.0162 | −0.0044 | 0.8888 | 0.8049 | 0.0223 | **3.909×** | **11.58%** | 0.00 |
| **R9.2** (Old S0 Streaks) | Ref | 0.9889 | 0.9910 | 0.0100 | +0.0003 | −0.0074 | −0.0231 | +0.0143 | −0.0043 | 0.8109 | 0.9802 | 0.0006 | — | 0.00% | 0.00 |
| **R9.3** (Old Wet+S0) | Ref | 0.9768 | 0.9886 | 0.0326 | +0.0004 | +0.0029 | −0.0265 | +0.0111 | −0.0060 | 0.7928 | 0.7933 | 0.0226 | 3.909× | 11.58% | 0.00 |
| **R9-C1** (Old CascRS RGB) | Ref | 0.9797 | 0.9891 | 0.0392 | −0.0071 | −0.0154 | −0.0215 | +0.0122 | −0.0066 | 0.8908 | 0.5824 | 0.0720 | — | 0.00% | 0.00 |
| **R9-W75** (Old Unbnd 0.75) | Ref | 0.9790 | 0.9896 | 0.0389 | −0.0098 | −0.0150 | −0.0172 | +0.0140 | −0.0056 | 0.8040 | 0.6977 | 0.0334 | **5.364×** | **18.69%** | 0.00 |
| **R9-C6** (Old Full Unscaled) | Ref | **0.9315** | **0.9772** | 0.0741 | +0.0185 | +0.0065 | **−0.0473** | **+0.0007** | **−0.0100** | 0.7935 | 0.7781 | 0.0223 | 3.909× | 11.58% | **75.96** |

*Trên toàn tập `All` (`n = 10`, gồm `B03`):* `R9.1-0` (`DINO = 0.9942`, `Rainy−Clear = −0.0101`, `NatRain = +0.0191`, `NatGen = −0.0036`); `R9.1-2` (`0.9909`, `−0.0091`, `+0.0178`, `−0.0041`); `R9.1-3` (`0.9927`, `−0.0052`, `+0.0167`, `−0.0043`); `R9.1-4` (`0.9909`, `−0.0009`, `+0.0148`, `−0.0049`); `R9.1-5` (`0.9897`, `+0.0029`, `+0.0129`, `−0.0052`); `R9.2` (`0.9893`, `+0.0019`, `+0.0131`, `−0.0053`); `R91-C4` (`0.9919`, `−0.0088`, `+0.0184`, `Keep Err = 22.77`, `OpMean = 0.0004` vs `0.0024` của `R9.2`).

### 4.2. Kiểm định Ghép cặp Chủ chốt (Holm–Bonferroni theo 6 họ tiền định)

| Họ | Tập | So sánh | Metric | Mean Δ | Median Δ | $d_z$ | W/T/L | $p_{\text{raw}}$ | $p_{\text{holm}}$ |
| --- | :---: | --- | --- | ---: | ---: | ---: | :---: | ---: | ---: |
| `F1` | `n=9` | `R9.1-1 − R9.1` | `wet_gain_max` | **−2.637×** | −1.815× | −0.89 | 0/0/9 | 0.0039 | **0.0117** |
| `F1` | `n=9` | `R9.1-1 − R9.1` | `dino_cosine` | **+0.00579** | +0.00154 | +0.54 | 8/0/1 | 0.0391 | 0.1953 |
| `F1` | `n=9` | `R9.1-1 − R9.1` | `road_hp_corr_boundary` | **+0.11573** | +0.07782 | +1.26 | 9/0/0 | 0.0039 | **0.0195** |
| `F1` | `n=9` | `R9.1-2 − R91-C5` | `road_hp_corr_boundary` | **+0.02638** | +0.00918 | +0.82 | **9/0/0** | 0.0039 | **0.0195** |
| `F1` | `n=9` | `R9.1-2 − R91-C5` | `hole_induced_luma_diff` | **−0.00276** | −0.00053 | −0.49 | **1/0/8** | 0.0391 | 0.1172 |
| `F1` | `n=9` | `R9.1-2 − R91-C5` | `hole_grad_delta_vs_r42` | **−0.00063** | −0.00007 | −0.48 | **1/0/8** | 0.0391 | 0.1562 |
| `F2` | `n=9` | `R9.1-2 − R91-C3` | `clip_wet_minus_dry_roi` | +0.00227 | +0.00036 | +0.50 | 5/0/4 | 1.0000 | 1.0000 |
| `F2` | `n=9` | `R9.1-2 − R91-C3` | `hole_induced_luma_diff` | **−0.00447** | −0.00349 | −0.80 | 0/0/9 | 0.0039 | **0.0234** |
| `F2` | `n=9` | `R9.1-2 − R91-C1` | `dino_cosine` | −0.00046 | −0.00000 | −0.44 | 4/0/5 | 1.0000 | 1.0000 |
| `F2` | `n=9` | `R9.1-2 − R91-C2` | `dino_cosine` | −0.00062 | −0.00000 | −0.48 | 4/0/5 | 1.0000 | 1.0000 |
| `F2` | `n=9` | `R91-CascRS-Corr − R9-C1` | `dino_cosine` | −0.00005 | +0.00002 | −0.29 | 5/0/4 | 1.0000 | 1.0000 |
| `F2` | `n=9` | `R91-BW75 − R91-CascRS-Corr` | `road_chroma_drift` | **−3.6190** | −4.0504 | −1.87 | 0/0/9 | 0.0039 | **0.0234** |
| `F2` | `n=9` | `R91-BW75 − R91-CascRS-Corr` | `clip_nat_rain_minus_art_rain` | **+0.00415** | +0.00266 | +1.46 | 9/0/0 | 0.0039 | **0.0234** |
| `F3` | `n=10` | `R9.1-3 − R9.2` | `dino_cosine` | **+0.00338** | +0.00179 | +0.63 | **10/0/0** | 0.0020 | **0.0156** |
| `F3` | `n=10` | `R9.1-3 − R9.2` | `clip_nat_rain_minus_art_rain` | **+0.00359** | +0.00237 | +0.90 | 9/0/1 | 0.0215 | 0.1504 |
| `F3` | `n=10` | `R9.1-5 − R9.2` | `clip_nat_rain_minus_art_rain` | −0.00025 | −0.00024 | −0.05 | 2/0/8 | 0.1094 | 0.3281 |
| `F3` | `n=10` | `R9.1-5 − R9.2` | `dino_cosine` | +0.00040 | +0.00007 | +0.47 | 5/0/5 | 1.0000 | 1.0000 |
| `F5` | `n=10` | `R91-C4 − R9.2` | `clip_rainy_minus_clear` | **−0.01070** | −0.00591 | −0.85 | 1/0/9 | 0.0215 | **0.0215** |
| `F5` | `n=10` | `R91-C4 − R9.2` | `clip_nat_rain_minus_art_rain` | +0.00526 | +0.00315 | +0.85 | 8/0/2 | 0.1094 | 0.1094 |

### 4.3. Phân tích Ảnh hưởng `B08` & `B09` lên Tổng hợp DINOv3 (`b08-b09-dino-influence.csv`)

| So sánh (`Road_editable n=9`) | Full `n=9` Mean ΔDINO | Median ΔDINO | `B08` (Sỏi trắng) | `B09` (Nhựa đỏ) | Mean loại `B08` | Mean loại `B08+B09` | Tỷ trọng `B08+B09` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `R9.1 (Old) − R4.2` | −0.00972 | −0.00295 | −0.03284 | **−0.03874** | −0.00683 | −0.00227 | **81.8%** |
| `R9.1-1 (Bounded) − R4.2` | −0.00393 | −0.00064 | **−0.02622** | −0.00490 | −0.00115 | −0.00061 | **87.9%** |
| `R9.1-2 (Bnd+Supp) − R4.2` | −0.00367 | −0.00044 | **−0.02413** | −0.00588 | −0.00111 | −0.00043 | **90.8%** |
| `R9.2 (S0 Streaks) − R4.2` | −0.00502 | −0.00187 | −0.00181 | **−0.02543** | −0.00542 | −0.00256 | **60.3%** |
| `R9.1-3 (S1 Soft) − R4.2` | −0.00162 | −0.00070 | +0.00034 | −0.00828 | −0.00187 | −0.00095 | **54.4%** |
| `R9.1-6 (Wet+Supp+S1) − R4.2` | −0.00656 | −0.00238 | **−0.03113** | −0.01810 | −0.00349 | −0.00141 | **83.3%** |

*Nhận xét cơ chế:* Bounded contrast đã giảm **85% tổn thất DINO trên nhựa đỏ `B09`** (`−0.03874 → −0.00588`), nhưng **riêng đường sỏi trắng `B08` (`−0.02413`) vẫn chiếm tới `73%` (và `B08+B09` chiếm `90.8%`) toàn bộ tổn thất DINO của `R9.1-2`**. Loại `B08+B09`, mức lệch DINO trên 7 nguồn nhựa còn lại chỉ còn `−0.00043`.

### 4.4. Biểu đồ Khảo sát Khoa học

![Experiment A Sensitivity Heatmaps](figures/wet_bounded_support_sensitivity.png)

![Gain Explosion & Polka-Dot Ablation](figures/gain_and_polkadot_ablation.png)

![Experiment B & Naturalness Metric Audit](figures/rain_streaks_and_naturalness_audit.png)

![Pareto Trade-off](figures/pareto_fidelity_naturalness_dino.png)

![Section 7 Indoor Eligibility & Wet Controls](figures/indoor_and_xai_controls.png)

---

## 5. Chẩn đoán Cảnh Nội thất & Weather Eligibility (`indoor-eligibility-diagnostics.csv`)

- **Nguyên nhân gốc rò rỉ trên `B03` (China — bảo tàng trong nhà):** Trong Stage 1 `segment`, `B03` không có cờ chặn routing (quyết định C2 loại Covered Scene khỏi routing); GroundingDINO + SAM 2.1 đã phân đoạn **sàn gạch bóng trong bảo tàng thành `sidewalk` (`10.17%` diện tích khung hình `≥ 5%` ngưỡng inpaint)**, nên Stage 3 vẫn chạy Condition B với `M_R = 10.17%` (trong khi `M_W = 0%`).
- **Thử nghiệm diagnostic StreetCLIP zero-margin (`Outdoor − Indoor > 0`, khóa prompt cân bằng, không tên địa danh, không tuning threshold):** Đạt **10/10 (100% độ chính xác, 0 FP, 0 FN)** trên cả ảnh gốc `X` lẫn `R4.2`, với khoảng cách tách biệt biên lên tới **`0.0965`**:
  - **`B03` (Indoor GT):** `Outdoor − Indoor = −0.0533` (`X`), `−0.0517` (`R4.2`) → gán chính xác **`INDOOR`**.
  - **9 nguồn ngoài trời (`B01, B02, B04–B10`):** nằm gọn trong khoảng **`[+0.0432, +0.0824]`** (thấp nhất là `B05 = +0.0432`, cao nhất `B04 = +0.0824`).

---

## 6. Đánh giá Trực quan Đủ 10/10 Nguồn ở Độ phân giải Gốc & Crop 1:1 (Agent Qualitative Review)

> **Phân biệt bắt buộc:** Toàn bộ đánh giá trực quan dưới đây là **agent qualitative visual review** thực hiện bằng cách xem trực tiếp 10/10 bảng 24 panel ([boards/B01.jpg](boards/B01.jpg)–[boards/B10.jpg](boards/B10.jpg)) và 10/10 ảnh crop 1:1 native không co giãn ([highlights/B01_highlight.jpg](highlights/B01_highlight.jpg)–[highlights/B10_highlight.jpg](highlights/B10_highlight.jpg)), **không thay thế independent human evaluation**.

### Tóm tắt 10/10 nguồn (`visual-review.csv`)

| Slot | Quốc gia | `M_W` / Lỗ `Keep` | Hiệu quả Bounded + Support (`R9.1-2` vs `Ref R9.1`) | Đánh giá Streaks (`S1/S2/S3` & `C4`) | Highlight 1:1 |
| --- | --- | ---: | --- | --- | --- |
| **B01** | Faroe Islands | 6.8% / 30 | Rất sạch (`gmax=1.13`, `DINO=0.9988`), nhưng hiệu ứng ướt quá nhẹ gần như khó thấy | Chỉ mưa trong góc đường 6.8%; `S1` mờ nhẹ | [B01](highlights/B01_highlight.jpg) |
| **B02** | Palestine | 10.9% / **185** | **Khắc phục mạnh:** gain `11.09× → 1.45×`, polka-dot giảm `5.2×` (`hΔ 0.0131 → 0.0025`), sạch hơn cả `R9.1-1`/`C5` | `S1` mềm hơn `R9.2` nhưng vẫn cắt cụt gắt tại xe & tường `K` | [B02](highlights/B02_highlight.jpg) |
| **B03** | China (**Indoor**) | **0.0%** / 0 | **Bit-exact `R4.2`**; StreetCLIP `Out−In = −0.0533` bắt đúng INDOOR | **Lỗi rò rỉ:** mọi biến thể mưa (`S1/S2/S3`) vẫn vẽ mưa lên sàn bảo tàng | [B03](highlights/B03_highlight.jpg) |
| **B04** | Hong Kong | 16.6% / **170** | **Xóa sạch polka-dot** trên cao tốc (`hΔ 0.0084 → 0.0020`, `gmax=1.23`), nhưng độ ướt rất kín đáo | `S1` sạch hơn hẳn `R9.2`/`S3`, nhưng đứt ngang cầu vượt; `C4` mờ mất mưa | [B04](highlights/B04_highlight.jpg) |
| **B05** | American Samoa | 12.5% / 73 | Sạch, mịn (`DINO=0.9989`, `hΔ=0.0001`), đẹp hơn `CascRS-Corr` rõ rệt nhưng khó phân biệt `C3` | Mưa chỉ trên dải đường 12.5% đáy ảnh | [B05](highlights/B05_highlight.jpg) |
| **B06** | Réunion | 5.6% / 17 | **Giải quyết triệt để trắng hóa:** gain `6.34× → 1.42×`, `DINO 0.9905 → 0.9964` | Mưa bó hẹp trong hẻm 5.6% | [B06](highlights/B06_highlight.jpg) |
| **B07** | Andorra | 14.3% / 97 | **Xóa sạch cụm chấm tối** của `Ref R9.1` (`hΔ 0.0151 → 0.0024`, `DINO=0.9974`) | Mưa chỉ trên mặt đường 14.3% | [B07](highlights/B07_highlight.jpg) |
| **B08** | Slovenia | 10.2% / 25 | **Failure case chưa hết:** làm tối sỏi trắng (`g<1`, `DINO −0.0241`) kèm **đốm trắng rõ** (`hΔ=0.0674`) | Mưa gần như vô hình trên sỏi sáng | [B08](highlights/B08_highlight.jpg) |
| **B09** | Åland | 20.1% / **191** | **Xóa 99% chấm tối** (`hΔ 0.0094 → 0.0001`), giữ nhựa đỏ tốt (`DINO 0.9428 → 0.9756`) | `S1` tự nhiên hơn `R9.2`/`S3`; ghép `R9.1-6` giảm `DINO → 0.9659` | [B09](highlights/B09_highlight.jpg) |
| **B10** | Estonia | 16.4% / **247** | Giảm tương phản lỗ (`hΔ 0.0281 → 0.0175`, tốt hơn `C5=0.0215`), nhưng **vẫn lộ cụm đốm trắng ở 1:1** | Mưa rất mờ trong vùng 19.5% | [B10](highlights/B10_highlight.jpg) |

### Ảnh Highlight 1:1 Tiêu biểu (Thành công & Failure Cases)

**Thành công #1 — Giải quyết triệt để gain explosion `6.34× → 1.42×` (`B06` Réunion):**
![B06 Highlight](highlights/B06_highlight.jpg)

**Thành công #2 — Triệt tiêu bùng nổ `11.09×` & giảm `5.2×` polka-dot nhờ `C(p)` (`B02` Palestine, 185 lỗ `Keep`):**
![B02 Highlight](highlights/B02_highlight.jpg)

**Thành công #3 — Xóa 99% chấm tối & bảo toàn nhựa đỏ Åland (`B09`, 191 lỗ `Keep`, `DINO 0.9428 → 0.9756`):**
![B09 Highlight](highlights/B09_highlight.jpg)

**Thành công #4 — Cao tốc Hong Kong (`B04`: `R9.1-2` xóa sạch polka-dot, `S1` dịu hơn `R9.2`/`S3`, `C4` cho thấy đánh đổi `K/L/R`):**
![B04 Highlight](highlights/B04_highlight.jpg)

**Failure Case #1 — Đường sỏi trắng bị tối hóa thành bùn kèm đốm trắng (`B08` Slovenia, `hΔ = 0.0674`, `ΔDINO = −0.0241`):**
![B08 Highlight](highlights/B08_highlight.jpg)

**Failure Case #2 — 247 lỗ `Keep` trên đường sáng bị làm tối vẫn lộ cụm đốm trắng (`B10` Estonia, `hΔ = 0.0175`):**
![B10 Highlight](highlights/B10_highlight.jpg)

**Failure Case #3 — Rò rỉ mưa lên sàn nội thất bảo tàng (`B03` China, `CLIP Outdoor−Indoor = −0.0533`):**
![B03 Highlight](highlights/B03_highlight.jpg)

---

## 7. Trả lời 10 Câu hỏi Nghiên cứu (`Q1–Q10`) và Quyết định Cuối cùng

1. **Q1 — Corrected CascadeRS (`R91-CascRS-Corr`) có làm thay đổi kết luận Round 9 không?**
   **KHÔNG.** Dù sửa đúng lỗi đảo kênh `COLOR_BGR2GRAY` trên mảng RGB uint8 tạo chênh lệch pixel tới `MAE = 4.03` (`max = 11`, `91.6%` pixel `M_W`) trên nhựa đỏ `B09` và `MAE = 3.05` trên `B04`, mọi chỉ số định lượng chính đều giữ nguyên (`R91-CascRS-Corr − R9-C1`: `ΔDINO = −0.00005`, `ΔWet−Dry ROI = −0.00005`, `ΔNatRain = +0.00038`, mọi $p = 1.0$). Ở cùng `λ = 0.75`, GeoCERA `R91-BW75` vẫn vượt trội `R91-CascRS-Corr` trên `9/9` nguồn về `road_chroma_drift` (`−3.62`, $p_{\text{holm}}=0.0234$), `road_hp_corr_boundary` (`+0.279`, $p_{\text{holm}}=0.0234$), `NatRain` (`+0.00415`, $p_{\text{holm}}=0.0234$) và `NatGen` (`+0.00252`, $p_{\text{holm}}=0.0234$).
2. **Q2 — Bounded contrast (`R9.1-1`) có giải quyết gain explosion không?**
   **CÓ — giải quyết 100% về cả mặt toán học lẫn trực quan.** Tỷ lệ pixel `gain > 2×` giảm từ **`11.58% → 0.00%`** trên cả `9/9` nguồn (`wet_gain_max` trung bình giảm `3.909× → 1.272×`, $p_{\text{holm}}=0.0117$); đặc biệt `B06` (`6.34× → 1.42×`) hết hẳn trắng hóa và `B02` (`11.09× → 1.45×`) hết loá gầm xe, đồng thời `DINO` phục hồi `+0.00579` (`8/9`, riêng `B09` giảm `87%` tổn thất DINO) và `road_hp_corr_boundary` tăng `+0.1157` (`9/9`, $p_{\text{holm}}=0.0195$).
3. **Q3 — Mask support `C(p)` (`R9.1-2`) có thực sự giảm polka-dot ở cùng editing budget không?**
   **CÓ về mặt cơ chế vị trí, nhưng chưa đủ để xóa hoàn toàn trên nền sáng bị làm tối (`B08`, `B10`).** So với đối chứng **`R91-C5`** (không `C(p)`, khớp chính xác tổng effective alpha từng slot), `R9.1-2` cải thiện `road_hp_corr_boundary` trên **`9/9` nguồn** (`+0.02638`, $p_{\text{holm}}=0.0195$) và giảm `hole_induced_luma_diff` (`−0.00276`, `8/9`, $p_{\text{raw}}=0.0391$) cùng `hole_grad_delta` (`8/9`, $p_{\text{raw}}=0.0391$) mà không làm mất `Wet−Dry ROI` (`+0.00050`). Tuy nhiên, trên `B08` (sỏi trắng) và `B10` (247 lỗ dưới tán cây), việc làm tối (`g < 1`) quanh lỗ `Keep` vẫn để lại cụm đốm trắng nhìn rõ ở crop 1:1.
4. **Q4 — Wet Surface (`R9.1-2`) có vượt Brightness-only (`R91-C3`) không?**
   **CHƯA VƯỢT.** `R9.1-2` không khác biệt có ý nghĩa so với `R91-C3` trên `Wet−Dry ROI` (`+0.00227`, `5/4`, $p = 1.0$) hay `Rainy−Clear` (`+0.00091`, `7/2`, $p_{\text{holm}} = 0.719$), thậm chí thấp hơn nhẹ về `DINO` (`−0.00108`) và `NatRain` (`−0.00107`). Điểm vượt duy nhất của `R9.1-2` trước `R91-C3` là giảm `hole_induced_luma_diff` (`−0.00447`, `9/9`, $p_{\text{holm}}=0.0234$) nhờ có hệ số `C(p)`.
5. **Q5 — XAI giữa các nguồn (`R9.1-2`) có vượt Global Uniform (`R91-C1`) và Shuffled Evidence (`R91-C2`) không?**
   **KHÔNG (kết quả âm tính/trung tính minh bạch).** `R9.1-2` không vượt `R91-C1` (`λ_u = 0.423129`) hay `R91-C2` (trung bình 8 hoán vị vòng trên mỗi nguồn) ở bất kỳ metric nào: `ΔDINO = −0.00046` vs `C1` và `−0.00062` vs `C2` (`4/5`, $p = 1.0$); `ΔWet−Dry ROI = +0.00003` vs `C1` và `+0.00055` vs `C2` ($p_{\text{holm}} = 1.0$). Nguyên nhân: `6/9` nguồn (gồm cả hai nguồn nhạy vật liệu nhất `B08` và `B09`) đều có `q_W = 1.0`, nên XAI đường thực chất gán ngân sách phản chiếu *cao hơn* mức đồng nhất lên đúng `B08/B09`.
6. **Q6 — Thin (`S2/S3`) hoặc Soft (`S1`) streaks có tự nhiên hơn `R9.2` (`S0`) không?**
   **Chỉ giảm tổng độ mờ (`S1`) mới cải thiện độ tự nhiên; làm mảnh 1 px ở cùng tổng opacity (`S3`) KHÔNG tốt hơn `R9.2`.** Trên `All n = 10`, `S1` (`R9.1-3`) vượt `R9.2` ở `DINO` (`+0.00338`, `10/10`, $p_{\text{holm}}=0.0156$), `OldNA` (`+0.00777`, `10/10`, $p_{\text{holm}}=0.0156$) và `NatRain` (`+0.00359`, `9/10`, $p_{\text{raw}}=0.0215$), đổi lại giảm hơn nửa tín hiệu `Rainy−Clear` (`+0.0050` vs `+0.0121`). Ngược lại, `S3` (`R9.1-5`, mảnh 1 px nhưng khớp tổng opacity với `R9.2`) ngang hoặc kém hơn `R9.2` (`ΔNatRain = −0.00025`, `2/8`; `HP_Int = 0.727` vs `0.811`; `HP_Bnd −0.0120`, `0/9`, $p_{\text{holm}}=0.0312$).
7. **Q7 — Full-frame matched-opacity (`R91-C4`) cho thấy giới hạn nào của `K/L/R`?**
   **Phơi bày thế lưỡng nan cấu trúc của lớp phủ tia mưa thủ công dưới quyền `K/L/R`:** Khi trải đúng cùng ngân sách `sum(A_safe)` của `R9.2` ra toàn khung hình `~UI`, độ mờ trung bình mỗi pixel bị pha loãng `~6×` (`0.0024 → 0.0004`), khiến `R91-C4` **mất gần như toàn bộ tín hiệu mưa** (`Rainy−Clear −0.01070`, `1/9`, $p_{\text{holm}}=0.0215$, gần như vô hình ở crop 1:1) **nhưng vẫn vi phạm `Keep`** (`Keep Err = 7..41`, trung bình `22.77`). Điều này chứng minh `R9.2` chỉ tạo được tín hiệu mưa bằng cách dồn độ mờ đậm vào mảng `M_R` nhỏ — tạo cảm giác mưa theo mảng/đứt đoạn tại biên `K/L`.
8. **Q8 — Naturalness metric cũ (`Nat−ArtFilter`) có thiên lệch với vệt mưa không?**
   **CÓ thiên lệch về độ lớn (~2.4×), nhưng KHÔNG làm đảo ngược kết luận.** Vì prompt phủ định cũ chứa cụm `"artificial white rain lines"`, `R9.2 − R4.2` bị phạt `−0.01401` (`0/10`, $p_{\text{holm}}=0.0156$), gấp `2.4×` so với bộ cân bằng ngữ nghĩa mưa `NatRain−ArtRain` (`−0.00595`, `1/9`, $p_{\text{raw}}=0.0215$) và `8.2×` so với bộ trung tính thời tiết `NatGen−SynGen` (`−0.00170`, `3/7`, $p = 0.344$). Tuy nhiên, thứ hạng tự nhiên (`R4.2 > S1 > S2 > R9.2 ≈ S3 > R9-C6`) **giữ nguyên nhất quán trên cả ba bộ đo**, chứng tỏ tính kém tự nhiên của vệt mưa thủ công là có thật.
9. **Q9 — Indoor eligibility có cần được xử lý riêng không?**
   **CÓ — nên thiết kế thành một cổng lọc (Scene/Indoor Eligibility Gate) trong một phase riêng về sau.** Bộ đo StreetCLIP `Outdoor − Indoor` zero-margin không tuning đã tách hoàn hảo `10/10` (`B03 = −0.0533` vs ngoài trời `+0.0432..+0.0824`), cho thấy hoàn toàn khả thi về mặt kỹ thuật để chặn áp thời tiết ngoài trời lên cảnh bảo tàng/nội thất mà không phải hardcode ngoại lệ (hiện giữ nguyên routing Stage 3 lịch sử).
10. **Q10 — Có candidate cuối cùng nào đáng kiểm chứng ngoài mẫu (48 ảnh mới) cho Condition B không?**
    **KHÔNG — Khuyến nghị chính thức ĐÓNG nhánh hậu xử lý Condition B (Round 9 / 9.1) và GIỮ NGUYÊN `R4.2` làm baseline cho Condition B, không đưa biến thể nào sang tập 48 ảnh mới hay core integration.**
    - **Lập luận theo nguyên tắc quyết định:**
      - *Các biến thể kết hợp (`R9.1-6/7/8`):* cộng dồn cả failure case làm tối sỏi trắng (`B08`) lẫn rò rỉ nội thất (`B03`) và cắt cụt biên `K/L`, giảm `DINO` và `NatRain`.
      - *Wet-only (`R9.1-2` / `R91-BWS25`):* dù đã sửa tuyệt đối gain explosion (`0.00% > 2×`) và chứng minh `C(p)` thắng `C5`, nó vẫn **không vượt `Brightness-only (C3)`**, **không vượt `Global Uniform (C1)` hay `Shuffled XAI (C2)`**, quá mờ trên đường thường trong khi **vẫn hỏng vật liệu sỏi trắng `B08` (`ΔDINO −0.0241`, đốm trắng rõ) và để lại đốm trắng trên `B10`**.
      - *Streaks-only (`R9.1-3` S1):* sạch nhất về DINO (`0.9927`) và giữ `Keep/UI = 0`, nhưng vẫn **vẽ mưa lên sàn bảo tàng `B03`**, mưa bó hẹp cục bộ trong `5.6%–14.3%` đáy ảnh trên `5/9` cảnh ngoài trời, và vẫn giảm cả 3 chỉ số Naturalness so với `R4.2`.
    - *Phạm vi suy luận:* Mọi kết luận trên rút từ 10 nguồn exploratory `B01–B10` (không tuyên bố generalization ngoài mẫu), nhưng đủ dứt khoát về mặt cơ chế vật lý để kết luận hậu xử lý procedural trên `M_W/M_R` không tạo được cải thiện photorealism thuyết phục hơn `R4.2` dưới ràng buộc `Keep = 0`. Sẵn sàng chuyển sang khảo sát **Condition D (Night)** sau khi được review.

---

## 8. Kiểm toán Cache, Hạch toán Chi phí CPU/GPU & Bản quyền

- **Kiểm thử hồi quy:** Local Windows `8/8` tests Round 9.1 (bao gồm parity OpenCV `apply_cascaders_faithful_wet`, bounded gain, synthetic Swiss-cheese holes, `C1/C2/C5`, prompt hygiene và bit-exact `precomp_ctx` đến `1e-12`) + `26/26` khi ghép Round 9 & 8.1; UIT Linux job `514588` chạy trọn bộ `tests/unit` + `tests/integration` đạt **`211 passed, 2 skipped`** và **`24 passed, 2 skipped`** (2 skip là test đối chiếu OpenCV vì môi trường UIT không cài `cv2`).
- **Tối ưu Cache & Thực thi (`run-stats-B01-B10.json`):** `0` lượt SD1.5, `0` lượt ControlNet, `0` lượt segmentation, `0` lượt depth mới; `10/10` lossless R4.2 PNG cache hits; **`124` Round 9 heavy GPU metric cache hits** (`DINOv3, Depth, LPIPS, ROI CLIP`); `363` ảnh mới chấm GPU đầy đủ + `313` dedup hits; `0 byte` ghi lên `/home` hoặc `/datastore`.
- **Hạch toán toàn bộ 10 Slurm jobs (`gpu-accounting.csv`, gồm mọi job probe, audit, failed/timeout và helper):**

| Hạng mục | Job IDs | Walltime (s) | MIG-18GB-hours | Ghi chú |
| --- | --- | ---: | ---: | --- |
| Probe & Stage 1 Hole Audit | `514242`, `514567` | 26 s | 0.0072 | Xác minh cache `/tmp` + phát hiện 1,048 lỗ `Keep` trong Stage 1 `M_road` |
| Prep / Smoke (failed + pass) & Restage | `514505` (FAIL), `514588`, `517349` | 315 s | 0.0875 | `514505` lỗi quote `tee`; `514588` PASS 211 tests + audit; `517349` restage `precomp_ctx` |
| Failed Timeout Run (trước tối ưu CPU) | `514609` (TIMEOUT), `515064` | 2,704 s | 0.7511 | Hết 45m ở `B10` do lặp EDT/BFS trên CPU (~300s/slot) |
| **Main Completed Run + Export** | **`517352`** | **799 s** | **0.2219** | **CPU `411.5 s`** (`512` renders) + **GPU metrics `271.2 s`** (`0.0753 MIG-h`, VRAM `3.58 GB`) + **Export `50.0 s`** (`133.7 MB`) |
| Fetch Log & Download SHA-256 | `517793`, `517794` | 33 s | 0.0092 | Tải `133,687,005 bytes` chuẩn `--ntasks=1`, khớp SHA-256 `b145381b...` |
| **TỔNG CỘNG (ALL 10 JOBS)** | **10 jobs** | **3,877 s (64.6m)** | **1.0769** | Trong đó **GPU metrics thực = `271.2 s` (`0.0753 MIG-h`)**, **Diffusion mới = `0 s`** |

### Ghi nhận Bản quyền (MIT Attribution)
Các thành phần tái hiện chuẩn xác đối chứng CascadeRS (`R91-CascRS-Corr`) và lịch 10 lớp tia mưa kế thừa từ `nis-research/CascadeRainSynthesis` (commit `7c480e11f93fc008dc824ed272cddec8522bb135`, paper arXiv:2611.07793), cấp phép theo **MIT License — Copyright (c) 2026 Nicola Strisciuglio's team @UTwente**, được ghi nhận đầy đủ trong `src/geocera/experimental/round9_1.py` và `src/geocera/experimental/round9.py`.
