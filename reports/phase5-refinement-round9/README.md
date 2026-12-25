# GeoCERA — Phase 5 Generation Refinement Round 9
## Geographic Evidence-Guided Wet Surface & Rain Streak Rendering (Condition B: Light Rain)

> **Trạng thái nghiệm thu:** Experimental refinement (chỉ nằm trong namespace thử nghiệm, **không thay đổi** core pipeline, `configs/base.json`, `configs/r42.json`, bốn tài liệu kiến trúc/đặc tả/kế hoạch, các ứng viên `A8.2`/`R8.6`, artifact lịch sử hay nhánh Phase 6). **`R4.2` tiếp tục là baseline chính thức của GeoCERA.**

> [!IMPORTANT]
> **Hiệu đính khoa học sau kiểm toán Round 9.1 (2026-12-25, xem chi tiết bảng [round9-scientific-audit.csv](../phase5-refinement-round9-1/round9-scientific-audit.csv)):**
> 1. **Cơ chế Inward Feather (`2.1`):** Đo trực tiếp hàm `compute_inward_feather()` trên 10/10 nguồn xác nhận bán kính feather địa lý thực tế ở kích thước `1536×662` là **`geo_radius = 3 px`** (`max(3, round(0.005 * 662))`), còn **`grid_radius = 24 px` chỉ kích hoạt tại ranh giới lưới XAI 3×3 (`tile is not None`)** — do không nguồn `B01–B10` nào có vùng `road` vượt ngưỡng chia ô, có đúng **`0 / 10` pixel trên `M_W` chịu feather 24 px**. Nguyên nhân thật của hiện tượng polka-dot là mật độ dày các lỗ `Keep` nội vùng (`17–247` lỗ nhỏ/ảnh cắt ra từ Stage 1 semantic `road` mask, đặc biệt `B02` có `73.2%` diện tích `M_W` nằm trong vùng feather `3 px`, `mean(f_W) = 0.462`; `B10` có `31.0%`, `mean(f_W) = 0.795`) kết hợp bước nhảy độ sáng lớn quanh biên `3 px`.
> 2. **Chuẩn kênh CascadeRS `R9-C1` (`2.2`):** Trong mã nguồn CascadeRS `7c480e11`, `weather_render.py:72` đảo BGR→RGB trước khi `puddles.py:377` gọi `cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)` trên mảng RGB uint8 (tính grayscale fixed-point 15-bit `≈ 0.114R + 0.587G + 0.299B` làm tròn uint8 thay vì `0.299R + 0.587G + 0.114B` float ở `R9-C1`). Đối chứng sửa chuẩn **`R91-CascRS-Corr`** trong Round 9.1 (không ghi đè artifact `R9-C1` lịch sử) cho khác biệt pixel tối đa trên nhựa đỏ `B09` (`RGB MAE = 4.03`, `max = 11`, `91.6%` pixel `M_W` đổi) và `B04` (`MAE = 3.05`), nhưng **không làm thay đổi bất kỳ kết luận định lượng nào của Round 9** (`ΔDINO = −0.00005`, `ΔWet−Dry ROI = −0.00005`, `p = 1.0`).
> 3. **Diễn giải đối chứng XAI `R9-C2` (`2.3`):** Xác minh `q_W` có phương sai không gian nội vùng bằng `0.0` (`ptp = 0.0`, `std ≤ 5.96e-8`) trên cả `9/9` nguồn có đường và `R9.1 == R9-C2` khớp SHA-256 bit-exact `10/10`. Do đối chứng khớp ngân sách *theo từng nguồn* bị đồng nhất toán học khi `q_W` là hằng số nội vùng, **`R9-C2` chưa đủ để bác bỏ đóng góp XAI giữa các nguồn** — giả thuyết này được kiểm định độc lập bằng `R91-C1` (Global Uniform) và `R91-C2` (8-Shift Shuffled Evidence) trong Round 9.1.
> 4. **Độ thiên lệch của Naturalness Metric cũ (`2.4`):** Prompt phủ định của `clip_natural_minus_artificial` có nhắc `"artificial white rain lines"`, làm khuếch đại độ phạt lên vệt mưa khoảng `~2.4×` so với hai bộ prompt cân bằng mới trong Round 9.1 (`NatRain−ArtRain`, `NatGen−SynGen`), dù thứ hạng giảm tự nhiên của tia mưa vẫn giữ nguyên.

---

## 1. Bối cảnh, Mục tiêu và Phạm vi Thực nghiệm

Sau Round 4–8.1, kiến trúc `R4.2` (*Bounded Adaptive Strength + Differential Diffusion*) đã được chốt làm baseline Stage 3 chính thức, nhưng ở **Condition B (Light Rain)**, đường sinh từ SD1.5 Inpainting với `road_max = 0.35` vẫn thường trông khô ráo và thiếu tín hiệu mưa rơi rõ rệt. Round 9 khảo sát xem một tầng **hậu xử lý vật lý nhẹ dựa trên Scene Priors và Geographic Evidence** — kế thừa nguyên lý từ **CascadeRS** (*Rain Beyond Streaks*, commit ghim `7c480e11f93fc008dc824ed272cddec8522bb135`) — có thể bổ sung hiệu ứng mặt đường ướt (*Wet Surface Reflection*) và tia mưa theo độ sâu (*Depth-aware Rain Streaks*) mà **không cần chạy lại diffusion hay tích hợp thêm model mới**, đồng thời **bảo toàn tuyệt đối các vùng địa lý `Keep` và `UI`** hay không.

### Phạm vi khóa trước thực nghiệm (`protocol-manifest.json`)

- **Tập nguồn:** Đúng **10 slot B3 Condition B đã khóa** (`B01–B10`) từ `reports/phase5-qualitative-b3/sample.jsonl` (chưa lấy mẫu hay chạy trên 48 ảnh mới). Trong đó `B03` (China — cảnh nội thất bảo tàng) có `M_W = 0%` (không có mặt đường), được giữ nguyên trong tập `All` (`n = 10`) và tách riêng khỏi tập `Road_editable` (`n = 9`).
- **Baseline cố định (`R9.0`):** Giữ nguyên toàn bộ đầu ra lossless PNG của `R4.2` Condition B (`Prompt G1`, `CFG = 7.0`, `ControlNet Depth = 0.90`, `Exposure gain = 0.68`, `sky/cloud [0.45, 0.80]`, `road [0, 0.35]`, `sidewalk [0, 0.30]`, `gamma = 1.0`, `Light-only A`, độ phân giải gốc `1536×662`).
  - Đạt **bit-exact parity 10/10** giữa `R9.0` và hash đã công bố tại `reports/phase5-r42-integration/parity-per-slot.csv`.
  - **0 lượt SD1.5, ControlNet, GroundingDINO/SAM2 hay Depth Anything V2 inference mới** — tái sử dụng 100% cache R4.2 lossless PNG (`/tmp/geocera-r42-484608-fcQVwB/B/B01..B10/cpu-composite.png`), không dùng ảnh JPEG gallery làm đầu vào.
- **Ma trận thực nghiệm khóa cứng:** **20 biến thể × 3 procedural rain seeds × 10 nguồn = 600 tổ hợp logic** (`460` lượt render CPU thực tế sau tái dùng biến thể tất định, `424` ảnh duy nhất theo pixel SHA-256 và `176` dedup hits khi chấm GPU metrics).
  - **2×2 Main Factorial:** `R9.0` (Baseline R4.2), `R9.1` (Wet only `λ_W = 0.50`), `R9.2` (Streaks only `r = 20`), `R9.3` (Wet `0.50` + Streaks `r = 20`).
  - **6 Scientific Controls:** `R9-C1` (CascadeRS original sRGB wet), `R9-C2` (Uniform wet matched-budget không `q_W`), `R9-C3` (Brightness-only matched luminance delta, không reflection map), `R9-C4` (Depth-free streaks matched total opacity), `R9-C5` (Additive linear streaks), `R9-C6` (Full-frame streaks `~UI`, **diagnostic only**, `candidate_eligible = False`).
  - **Sensitivity 3×3 + Wet extras:** `λ_W ∈ {0.25, 0.50, 0.75} × r ∈ {10, 20, 30}` (tái dùng `R9.3` tại `(0.50, 20)`) cùng `R9-W25`, `R9-W75`.
- **Liên kết trực tiếp tới sản phẩm:**
  - Gallery tương tác (native `1536×662`, slider, zoom 1:1, Blind Review + Reveal ID, 10 bản đồ chẩn đoán): [index.html](index.html)
  - Bảng dữ liệu đầy đủ: [summary.csv](summary.csv) · [paired-comparisons.csv](paired-comparisons.csv) · [factorial-wet-x-streaks.csv](factorial-wet-x-streaks.csv) · [sensitivity-factorial.csv](sensitivity-factorial.csv) · [leave-one-out.csv](leave-one-out.csv) · [xai-permission-diagnostics.csv](xai-permission-diagnostics.csv) · [per-slot-per-seed.csv](per-slot-per-seed.csv) · [visual-review.csv](visual-review.csv) · [gpu-accounting.csv](gpu-accounting.csv) · [cache-accounting.csv](cache-accounting.csv) · [reproducibility.csv](reproducibility.csv) · [configuration.csv](configuration.csv)

---

## 2. Cơ sở Khoa học và Đối chiếu CascadeRS (Paper vs Code `7c480e11` vs GeoCERA)

Mã thực nghiệm tại `src/geocera/experimental/round9.py` được viết **100% thuần NumPy/PIL** (không phụ thuộc `cv2` hay `scipy`, đảm bảo chạy bit-exact giữa Windows local và UIT Linux; đã kiểm chứng parity trực tiếp với OpenCV trên máy local qua `test_pure_numpy_primitives_match_opencv_when_available`), kèm ghi nhận bản quyền đầy đủ theo **giấy phép MIT** của `nis-research/CascadeRainSynthesis` (commit `7c480e11f93fc008dc824ed272cddec8522bb135`).

Bảng dưới đây phân biệt minh bạch ba lớp: mô tả trong paper CascadeRS, implementation thực tế trong mã nguồn CascadeRS tại commit `7c480e11`, và các điều chỉnh bảo toàn địa lý của GeoCERA Round 9:

| Thành phần | Mô tả trong Paper CascadeRS | Mã nguồn CascadeRS (`7c480e11`) | Adaptation GeoCERA Round 9 |
| --- | --- | --- | --- |
| **Không gian màu (Wet)** | Pha trộn phản chiếu trên mặt đường ướt | sRGB uint8 (`puddles.py:create_glittering_reflection`) | Linear RGB thông qua hàm EOTF/OETF chuẩn của GeoCERA (`geocera.generation.color`) |
| **Vertical strips & Horizon** | Phản chiếu theo dải dọc quanh chân trời | `strip_width = w // 20` (bỏ sót `w % 20` cột rìa phải), `h_j = max(H//2, first_ground_y)` | Đủ 20 dải phủ kín toàn bộ `W = 1536`, tìm horizon từ `M_road` đầy đủ, dùng `y' = 2h_j - 1 - y`, loại UI và toạ độ ngoài ảnh bằng normalized convolution |
| **Tỷ lệ kernel phản chiếu** | Tham chiếu Cityscapes `2048×1024` | Cố định `200px` vertical blur, Gaussian `25×25` (`σ = 33`), mask blur `201×201` | Scale theo `min(W/2048, H/1024) = 0.6465`: `K_v = 129 px`, `K_g = 17×17`, `σ = 21.33` (giữ nguyên 20 strips) |
| **Cơ chế pha trộn Wet** | Phản chiếu mặt đường ướt | Ghi đè trực tiếp sRGB với brightness gate `clip(5Y - 1)` và `α = 0.75 * blur(mask)` (tái hiện nguyên trạng ở **`R9-C1`**) | Điều biến độ sáng giữ kết cấu: `B_F = G(M_road·Y_F)/(G(M_road)+ε)`, `B_W = (1-α_W)B_F + α_W Y_R`, `F_W = F · (B_W / B_F)` chỉ trên `M_W = M_road ∩ M_R \ UI`; không dùng gate `clip(5Y-1)` và không clamp gain |
| **Điều biến bằng Evidence** | Không có | Không có | `q_W(p) = clip(S(p)/0.35, 0, 1)`, `α_W(p) = λ_W · M_W · f_W · q_W` với inward feather `f_W` (`3 px` cho biên địa lý, `24 px` chỉ cho biên lưới XAI 3×3 — hiệu đính từ kiểm toán Round 9.1: `0` pixel `M_W` chịu `24 px`) không vượt biên `K`/`UI` |
| **Lịch độ sâu tia mưa** | Paper mô tả phân dải độ sâu rời rạc | `rain_streaks.py` (dòng 150, 156–158): xoá `noise[D > thresh_j] = 0` trước blur và xoá `rain_mask[D > thresh_{j-1}] = 0` sau blur → **lịch chồng lấn** (vùng xa `D ≤ 0.2` nhận cả 10 lớp, vùng gần `D > 0.9` chỉ nhận lớp 1–2) | Kế thừa chính xác lịch 10 lớp chồng lấn của mã nguồn `7c480e11` với Depth Anything V2 chuẩn hoá `P2–P98` (đã xác minh `D = 1` gần camera, `D = 0` xa camera trên 10/10 nguồn) |
| **Hòa trộn tia mưa & Quyền** | Cộng dồn tia mưa toàn ảnh | Cộng tuyến tính trong sRGB `clip(img + A, 0, 1)` toàn khung hình | Hòa trộn exposure trong linear RGB `F_final = (1 - A_safe)·F_base + A_safe·1.0` với `A_safe = A · M_S · f_R` trên `M_S = M_R \ UI` (so sánh trực tiếp với additive `R9-C5` và full-frame `R9-C6`) |
| **Seed & Ghép cặp** | Ngẫu nhiên độc lập | `np.random` | Common Random Numbers (CRN) từ `child_seed(42, "round9-procedural-rain-seed", [sample_id, slot_id, rep])` dùng chung `θ_base`, `θ_layers`, `z_shared`, 10 trường `U_j` cho mọi cường độ và control |

---

## 3. Kết quả Định lượng Tổng hợp

> **Nguyên tắc phân biệt metric:** Mọi kết luận chính đều dựa trên **nhóm metric cảm nhận/mô hình độc lập** (`DINOv3 cosine`, `Depth consistency`, `LPIPS`, `StreetCLIP` với bộ prompt tiếng Anh khóa sẵn `≤ 15/77` token độc lập với prompt sinh ảnh). Các chỉ số trên mặt nạ (`Road High-pass Corr`, `Laplacian Ratio`, `Road Chroma Drift`, `wet_gain_max`, `Keep/UI error`) đóng vai trò **chẩn đoán cơ chế** và không được dùng đơn lẻ để kết luận realism.
> **Suy luận thống kê:** Toàn bộ `n_sources` được tính sau khi **trung bình hóa 3 rain seeds theo từng ảnh nguồn trước** (tuyệt đối không coi 600 hay 30 tổ hợp là mẫu độc lập). Mọi kiểm định dấu ghép cặp đều báo cáo đồng thời **`p_raw`** và **`p_holm`** (Holm–Bonferroni theo từng họ so sánh tiền định `F1–F4`).

### 3.1. Bảng tổng hợp 20 biến thể trên tập `Road_editable` (`n = 9`, loại `B03`) và mốc `All` (`n = 10`)

| Variant | Nhóm | DINO ↑ (`n=9`) | Depth ↑ (`n=9`) | LPIPS X→Syn ↓ | LPIPS R4.2→Syn | Rainy−Clear ↑ | Wet−Dry ROI ↑ | Natural−Art ↑ | Road HP Corr ↑ | Road Lap Ratio | Chroma Drift ↓ | Keep Err (`0–255`) | Gain >2× (`%`) | Gain Max |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **R9.0** (R4.2 Base) | Main | **0.9939** | **0.9930** | **0.0435** | 0.0000 | −0.0116 | −0.0301 | **−0.0097** | **1.0000** | 1.0000 | 0.0000 | 0.00 | 0.00% | — |
| **R9.1** (Wet 0.50) | Main | 0.9842 | 0.9896 | 0.0626 | 0.0256 | −0.0101 | −0.0199 | −0.0145 | 0.8377 | 1.3640 | 0.5361 | 0.00 | 11.58% | 3.91× |
| **R9.2** (Streaks r=20) | Main | 0.9889 | 0.9910 | 0.0494 | 0.0100 | +0.0003 | −0.0074 | −0.0231 | 0.8839 | 1.1800 | 0.0436 | 0.00 | 0.00% | — |
| **R9.3** (Wet+Str 0.50/20) | Main | 0.9768 | 0.9886 | 0.0670 | 0.0326 | +0.0004 | +0.0029 | −0.0265 | 0.7810 | 1.5114 | 0.5340 | 0.00 | 11.58% | 3.91× |
| **R9-C1** (CascadeRS Orig) | Control | 0.9797 | 0.9891 | 0.0733 | 0.0392 | −0.0071 | −0.0154 | −0.0215 | 0.6263 | 1.2557 | **3.9314** | 0.00 | — | — |
| **R9-C2** (Uniform Matched) | Control | 0.9842 | 0.9896 | 0.0626 | 0.0256 | −0.0101 | −0.0199 | −0.0145 | 0.8377 | 1.3640 | 0.5361 | 0.00 | 11.58% | 3.91× |
| **R9-C3** (Brightness-only) | Control | 0.9854 | 0.9923 | 0.0576 | 0.0199 | −0.0114 | −0.0229 | −0.0139 | 0.8358 | 1.4177 | 0.4677 | 0.00 | — | — |
| **R9-C4** (Depth-free Str) | Control | 0.9910 | 0.9916 | 0.0468 | 0.0069 | −0.0031 | −0.0103 | −0.0192 | 0.9254 | 1.1336 | 0.0556 | 0.00 | 0.00% | — |
| **R9-C5** (Additive Str) | Control | 0.9876 | 0.9908 | 0.0514 | 0.0131 | +0.0020 | −0.0028 | −0.0250 | 0.8574 | 1.2209 | 0.0407 | 0.00 | 0.00% | — |
| **R9-C6** (Full-frame Diag) | Diag only | **0.9315** | **0.9772** | **0.1053** | 0.0741 | +0.0185 | +0.0065 | **−0.0473** | 0.7750 | 1.5250 | 0.5390 | **75.96** | 11.58% | 3.91× |
| **R9-W25** (Wet 0.25) | Sens | 0.9895 | 0.9891 | 0.0500 | 0.0094 | −0.0107 | −0.0247 | −0.0116 | 0.9409 | 1.1670 | 0.3135 | 0.00 | 6.38% | 2.45× |
| **R9-W75** (Wet 0.75) | Sens | 0.9790 | 0.9896 | 0.0732 | 0.0389 | −0.0098 | −0.0150 | −0.0172 | 0.7404 | 1.5757 | 0.7352 | 0.00 | 18.69% | 5.36× |
| **R9-S25-10** (0.25 / r=10) | Sens | 0.9860 | 0.9879 | 0.0529 | 0.0143 | −0.0021 | −0.0041 | −0.0211 | 0.8920 | 1.2493 | 0.3178 | 0.00 | 6.38% | 2.45× |
| **R9-S25-20** (0.25 / r=20) | Sens | 0.9833 | 0.9877 | 0.0551 | 0.0178 | +0.0003 | −0.0022 | −0.0241 | 0.8582 | 1.3265 | 0.3194 | 0.00 | 6.38% | 2.45× |
| **R9-S25-30** (0.25 / r=30) | Sens | 0.9814 | 0.9883 | 0.0570 | 0.0206 | +0.0002 | −0.0019 | −0.0242 | 0.8364 | 1.3901 | 0.3218 | 0.00 | 6.38% | 2.45× |
| **R9-S50-10** (0.50 / r=10) | Sens | 0.9798 | 0.9889 | 0.0651 | 0.0297 | −0.0022 | +0.0009 | −0.0237 | 0.8044 | 1.4412 | 0.5363 | 0.00 | 11.58% | 3.91× |
| **R9-S50-30** (0.50 / r=30) | Sens | 0.9747 | 0.9890 | 0.0686 | 0.0350 | +0.0003 | +0.0028 | −0.0266 | 0.7652 | 1.5701 | 0.5318 | 0.00 | 11.58% | 3.91× |
| **R9-S75-10** (0.75 / r=10) | Sens | 0.9737 | 0.9896 | 0.0753 | 0.0423 | −0.0022 | +0.0033 | −0.0261 | 0.7164 | 1.6498 | 0.7336 | 0.00 | 18.69% | 5.36× |
| **R9-S75-20** (0.75 / r=20) | Sens | 0.9709 | 0.9894 | 0.0768 | 0.0448 | +0.0007 | **+0.0052** | −0.0287 | 0.6997 | 1.7168 | 0.7298 | 0.00 | 18.69% | 5.36× |
| **R9-S75-30** (0.75 / r=30) | Sens | 0.9692 | 0.9898 | 0.0782 | 0.0469 | +0.0005 | +0.0046 | −0.0285 | 0.6883 | 1.7724 | 0.7261 | 0.00 | 18.69% | 5.36× |

*Lưu ý trên toàn tập `All` (`n = 10`, gồm `B03`):* `R9.0` đạt `DINO = 0.9942`, `Rainy−Clear = −0.0101`, `Natural−Art = −0.0108`; `R9.1` đạt `DINO = 0.9854`, `Rainy−Clear = −0.0088`; `R9.2` đạt `DINO = 0.9893`, `Rainy−Clear = +0.0019`, `Natural−Art = −0.0248`; `R9.3` đạt `DINO = 0.9784`, `Rainy−Clear = +0.0021`, `Natural−Art = −0.0279`; `R9-C6` tụt xuống `DINO = 0.9296`, `Keep Err = 76.30`, `Natural−Art = −0.0494`. Toàn bộ 19 biến thể tuân thủ quyền (`R9.0–R9.3`, `C1–C5`, Sensitivity) đều giữ **tuyệt đối `Keep Error = 0.00`, `UI Error = 0.00`, `Outside-Allowed Error = 0.00`** trên 570/570 tổ hợp logic.

### 3.2. Kiểm định ghép cặp chính (`Road_editable`, `n = 9`, sau khi gộp 3 seed/nguồn)

| Họ | So sánh | Metric | Mean Δ | Median Δ | Cohen's $d_z$ | 95% CI | W/T/L | $p_{\text{raw}}$ | $p_{\text{holm}}$ |
| --- | --- | --- | ---: | ---: | ---: | --- | :---: | ---: | ---: |
| `F1` | `R9.1 − R9.0` | `clip_wet_minus_dry_roi` | **+0.0103** | +0.0065 | +1.042 | [+0.0027, +0.0179] | 9/0/0 | 0.0039 | **0.0195** |
| `F1` | `R9.1 − R9.0` | `clip_rainy_minus_clear` | +0.0015 | +0.0008 | +0.764 | [−0.0000, +0.0030] | 7/0/2 | 0.1797 | 0.3594 |
| `F1` | `R9.1 − R9.0` | `clip_natural_minus_art` | −0.0048 | −0.0003 | −0.568 | [−0.0112, +0.0017] | 2/0/7 | 0.1797 | 0.3594 |
| `F1` | `R9.1 − R9.0` | `dino_cosine` | −0.0097 | −0.0028 | −0.649 | [−0.0212, +0.0018] | 1/0/8 | 0.0391 | 0.0781 |
| `F1` | `R9.1 − R9.0` | `road_highpass_corr` | **−0.1623** | −0.2143 | −1.544 | [−0.2431, −0.0815] | 0/0/9 | 0.0039 | **0.0195** |
| `F1` | `R9.2 − R9.0` | `clip_rainy_minus_clear` | **+0.0119** | +0.0041 | +0.879 | [+0.0015, +0.0223] | 9/0/0 | 0.0039 | **0.0195** |
| `F1` | `R9.2 − R9.0` | `clip_wet_minus_dry_roi` | **+0.0227** | +0.0247 | +1.400 | [+0.0103, +0.0352] | 9/0/0 | 0.0039 | **0.0195** |
| `F1` | `R9.2 − R9.0` | `clip_natural_minus_art` | **−0.0133** | −0.0065 | −0.889 | [−0.0248, −0.0018] | 0/0/9 | 0.0039 | **0.0195** |
| `F1` | `R9.2 − R9.0` | `dino_cosine` | −0.0050 | −0.0019 | −0.629 | [−0.0112, +0.0011] | 1/0/8 | 0.0391 | 0.0781 |
| `F1` | `R9.3 − R9.0` | `clip_rainy_minus_clear` | **+0.0121** | +0.0073 | +0.880 | [+0.0015, +0.0226] | 9/0/0 | 0.0039 | **0.0195** |
| `F1` | `R9.3 − R9.0` | `clip_wet_minus_dry_roi` | **+0.0331** | +0.0273 | +1.611 | [+0.0173, +0.0488] | 9/0/0 | 0.0039 | **0.0195** |
| `F1` | `R9.3 − R9.0` | `clip_natural_minus_art` | −0.0167 | −0.0164 | −0.933 | [−0.0305, −0.0029] | 1/0/8 | 0.0391 | 0.1172 |
| `F1` | `R9.3 − R9.0` | `dino_cosine` | **−0.0171** | −0.0077 | −0.688 | [−0.0362, +0.0020] | 0/0/9 | 0.0039 | **0.0195** |
| `F2` | `R9.1 − R9-C1` | `road_chroma_drift` | **−3.3953** | −3.6934 | −1.658 | [−4.9696, −1.8211] | 0/0/9 | 0.0039 | **0.0117** |
| `F2` | `R9.1 − R9-C1` | `road_highpass_corr` | +0.2114 | +0.1003 | +0.833 | [+0.0164, +0.4064] | 8/0/1 | 0.0391 | 0.1172 |
| `F2` | `R9.1 − R9-C1` | `clip_natural_minus_art` | **+0.0070** | +0.0053 | +1.441 | [+0.0033, +0.0108] | 9/0/0 | 0.0039 | **0.0117** |
| `F2` | `R9.1 − R9-C2` | *Mọi metric* | **0.0000** | 0.0000 | — | [0.0000, 0.0000] | 0/9/0 | — | — |
| `F2` | `R9.1 − R9-C3` | `clip_wet_minus_dry_roi` | +0.0030 | +0.0018 | +0.755 | [−0.0001, +0.0060] | 7/0/2 | 0.1797 | 0.5391 |
| `F2` | `R9.1 − R9-C3` | `clip_rainy_minus_clear` | +0.0013 | +0.0007 | +0.711 | [−0.0001, +0.0027] | 8/0/1 | 0.0391 | 0.1172 |
| `F3` | `R9.2 − R9-C4` | `clip_rainy_minus_clear` | **+0.0033** | +0.0022 | +1.007 | [+0.0008, +0.0059] | 9/0/0 | 0.0039 | **0.0117** |
| `F3` | `R9.2 − R9-C4` | `clip_natural_minus_art` | **−0.0039** | −0.0020 | −1.192 | [−0.0064, −0.0014] | 0/0/9 | 0.0039 | **0.0117** |
| `F3` | `R9.2 − R9-C5` | `road_highpass_corr` | **+0.0266** | +0.0226 | +1.725 | [+0.0147, +0.0384] | 9/0/0 | 0.0039 | **0.0117** |
| `F3` | `R9.2 − R9-C5` | `clip_natural_minus_art` | **+0.0020** | +0.0021 | +0.944 | [+0.0004, +0.0036] | 8/0/1 | 0.0391 | **0.0391** |
| `F3` | `R9-C6 − R9.3` | `dino_cosine` | **−0.0453** | −0.0372 | −1.404 | [−0.0702, −0.0205] | 0/0/9 | 0.0039 | **0.0117** |
| `F3` | `R9-C6 − R9.3` | `clip_rainy_minus_clear` | **+0.0180** | +0.0193 | +1.372 | [+0.0079, +0.0281] | 9/0/0 | 0.0039 | **0.0117** |
| `F3` | `R9-C6 − R9.3` | `clip_natural_minus_art` | **−0.0208** | −0.0219 | −1.634 | [−0.0306, −0.0110] | 0/0/9 | 0.0039 | **0.0117** |

### 3.3. Phân tích Factorial 2×2 (`Wet × Streaks`) và Biểu đồ Khảo sát

| Metric (`Road_editable n=9`) | `R9.0` | `R9.1` | `R9.2` | `R9.3` | Main Wet (`η²_w`, $p$) | Main Streaks (`η²_w`, $p$) | Interaction (`η²_w`, $p$) |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| `clip_rainy_minus_clear` | −0.0116 | −0.0101 | +0.0003 | +0.0004 | +0.0008 (0.002, 1.000) | **+0.0112 (0.421, 0.0039)** | −0.0013 (0.002, 0.508) |
| `clip_wet_minus_dry_roi` | −0.0301 | −0.0199 | −0.0074 | +0.0029 | **+0.0103 (0.104, 0.0391)** | **+0.0228 (0.509, 0.0039)** | +0.0001 (0.000, 0.0391) |
| `clip_natural_minus_art` | −0.0097 | −0.0145 | −0.0231 | −0.0265 | −0.0041 (0.039, 1.000) | **−0.0126 (0.373, 0.0039)** | +0.0014 (0.001, 0.508) |
| `dino_cosine` | 0.9939 | 0.9842 | 0.9889 | 0.9768 | **−0.0109 (0.235, 0.0391)** | **−0.0062 (0.076, 0.0391)** | −0.0024 (0.003, 0.180) |
| `road_highpass_corr` | 1.0000 | 0.8377 | 0.8839 | 0.7810 | **−0.1326 (0.449, 0.0039)** | **−0.0864 (0.191, 0.0039)** | +0.0593 (0.022, 0.0391) |

![Main 2x2 Factorial Interaction](figures/interaction_wet_x_streaks.png)

![Sensitivity Heatmaps](figures/sensitivity_heatmaps.png)

![Pareto Trade-off](figures/pareto_tradeoff.png)

![Scientific Controls Comparison](figures/controls_comparison.png)

![Per-Source Procedural Seed Robustness](figures/seed_robustness_b01_b10.png)

---

## 4. Đánh giá Trực quan 10/10 Nguồn ở Độ phân giải Gốc & Crop 1:1 (Agent Qualitative Review)

> **Lưu ý phương pháp:** Toàn bộ nhận xét dưới đây là **agent qualitative visual review** thực hiện bằng cách xem trực tiếp 10/10 bảng 24 panel ([boards/B01.jpg](boards/B01.jpg)–[boards/B10.jpg](boards/B10.jpg)) và 10/10 ảnh crop 1:1 native ([highlights/B01_highlight.jpg](highlights/B01_highlight.jpg)–[highlights/B10_highlight.jpg](highlights/B10_highlight.jpg)), **không thay thế đánh giá độc lập bởi người dùng (independent human evaluation)**.

Kiểm tra trực tiếp ở crop 1:1 đã phát hiện **4 hiện tượng cơ chế quyết định** mà chỉ nhìn bảng điểm trung bình rất dễ bỏ sót:

1. **Artifact chấm tròn ("polka-dot / Swiss-cheese") trên 6/9 nguồn có đường (`B02`, `B04`, `B07`, `B08`, `B09`, `B10`):** Mặt nạ `M_W = M_road ∩ M_R` kế thừa dày đặc các lỗ `Keep` nhỏ (`17–247` lỗ nhỏ/ảnh cắt ra từ Stage 1 semantic `road` mask như vạch đường, nhãn T1, chi tiết chắn). Khi inward feather địa lý `f_W` (**hiệu đính: `3 px`** quanh mọi biên `M_W`, còn `24 px` chỉ áp dụng tại biên lưới XAI 3×3 và bằng `0` pixel trên `M_W`) buộc `f_W = 0` tại rìa từng lỗ `Keep` kết hợp bước nhảy độ sáng mạnh (`B_W/B_F > 1.3×` trên đường tối hoặc `< 0.75×` trên đường sáng), **mỗi lỗ nhỏ biến thành một đốm tròn tương phản mạnh** (đốm tối trên nhựa sáng ở `B02`, `B04`, `B07`, `B09`; đốm trắng trên sỏi/nhựa bị làm tối ở `B08`, `B10`). Hiện tượng này xuất hiện y hệt trên `R9-C3` (Brightness-only), chứng minh nguyên nhân gốc nằm ở tương tác giữa các lỗ rỗ `Keep` trong `M_W`, feather địa lý `3 px` và bước nhảy độ sáng lớn.
2. **Bùng nổ gain nhân trên đường tối trong hẻm (`B06` Réunion) và bóng xe (`B02` Palestine):** Do không clamp tỷ số `B_W / B_F` theo đúng giao thức khóa trước, trên `B06` (đường hẹp tối nằm dưới khe trời sáng), **65.8% pixel `M_W`** chịu hệ số khuếch đại `> 2.0×` (tối đa **`6.34×`** ở `R9.1`, **`9.01×`** ở `R9-W75`, `Road Lap Ratio = 2.41×–3.14×`), biến nhựa tối thành dải xám trắng loá gắt. Trên `B02`, gain cực đại đạt **`11.09×`** quanh bóng tối gầm xe.
3. **Biến chất vật liệu địa lý trên đường sỏi trắng (`B08`) và nhựa đỏ (`B09`):** Trên `B08` (Slovenia — đường sỏi trắng giữa rừng), tán cây tối phản chiếu làm mặt sỏi bị xám tối (`c3_gain = 0.58×`, `DINO` giảm `0.9924 → 0.9595`) kèm đốm trắng; `R9-C1` thậm chí biến sỏi trắng thành gương xanh rêu (`HP = 0.144`). Trên `B09` (Åland — nhựa đỏ đặc trưng), `R9.1` giữ tông màu đỏ tốt hơn hẳn `R9-C1` (`chroma_drift = 0.54` vs `3.93`), nhưng các đốm tối và độ sáng tăng làm `DINO` giảm mạnh (`0.9815 → 0.9428` ở `R9.1`, `→ 0.9060` ở `R9.3`).
4. **Hiệu ứng mưa đứt đoạn theo mask quyền (`M_R`) và rò rỉ cảnh nội thất (`B03`):** Do `R9.2`/`R9.3` chỉ vẽ tia mưa trong `M_R`, trên các ảnh mà `M_R` chỉ chiếm 5.6%–14.3% (`B01`, `B05`, `B06`, `B07`, `B08`), tia mưa chỉ xuất hiện trên dải mặt đường nhỏ phía dưới trong khi 85%–94% khung hình phía trên hoàn toàn khô; ở `B02`/`B04`, tia mưa dừng đột ngột tại tòa nhà/cầu vượt (`K`). Đáng chú ý nhất là **`B03` (China — bảo tàng trong nhà)**: dù `M_W = 0%` giúp mọi biến thể Wet giữ nguyên ảnh gốc 100%, sàn bảo tàng bị Stage 1–2 gán `M_R = 10.2%` nên `R9.2`/`R9.3` vẫn vẽ tia mưa lên sàn trong nhà (và `R9-C6` vẽ mưa lên toàn bộ tủ trưng bày, làm `DINO` tụt xuống `0.9126`).

### Bảng tóm tắt trực quan đủ 10/10 nguồn

| Slot | Quốc gia (Nhóm) | `M_W` / `M_R` | `q_W` | Nhận xét Wet Surface (`R9.1` vs `R9-C1`) | Nhận xét Rain Streaks (`R9.2` / `R9.3`) | Ảnh Highlight 1:1 |
| --- | --- | ---: | ---: | --- | --- | --- |
| **B01** | Faroe Islands (Tail) | 6.8% / 6.8% | 0.383 | **Sạch & nhẹ** (`HP=0.980`, `DINO=0.9989`); `C1` làm đục mặt đường (`HP=0.479`) | Mưa chỉ trong 6.8% góc trái, toàn cảnh gần như không thấy mưa | [B01_highlight.jpg](highlights/B01_highlight.jpg) |
| **B02** | Palestine (Medium) | 10.9% / 20.6% | 1.000 | **Lỗi polka-dot** trên nhựa + gain spike `11.1×` cạnh bánh xe | Tia mưa trên trời & đường nhưng đứt đoạn ở tường đá/xe (`K`) | [B02_highlight.jpg](highlights/B02_highlight.jpg) |
| **B03** | China (Tail, **Indoor**) | **0.0%** / 10.2% | — | **Khớp bit-exact `R9.0`** (negative control đạt chuẩn) | **Lỗi rò rỉ nội thất:** tia mưa vẽ lên sàn bảo tàng (`M_R=10.2%`) | [B03_highlight.jpg](highlights/B03_highlight.jpg) |
| **B04** | Hong Kong (Medium) | 16.6% / 38.5% | 0.662 | **Lỗi polka-dot** thành vệt dọc mặt cao tốc; `C1` tạo vệt xám gắt | `Rainy−Clear` tăng mạnh nhất (`+0.038`), nhưng `Nat−Art` giảm sâu (`−0.043`) & đứt tại cầu vượt | [B04_highlight.jpg](highlights/B04_highlight.jpg) |
| **B05** | American Samoa (Tail) | 12.5% / 12.5% | 1.000 | **Tốt nhất cho `R9.1`:** `M_W` liền mạch, gain `≤2.0×`, phản chiếu rất tự nhiên (`DINO=0.9988`); `C1` bôi đen đường | Tia mưa nhẹ chỉ trên đường, thiếu trên cây/nhà | [B05_highlight.jpg](highlights/B05_highlight.jpg) |
| **B06** | Réunion (Medium) | 5.6% / 5.6% | 1.000 | **Failure case gain explosion:** `65.8% >2×` (`max 6.34×`, `Lap=2.41×`), đường loá xám trắng | Mưa chỉ trong hẻm đường hẹp 5.6% | [B06_highlight.jpg](highlights/B06_highlight.jpg) |
| **B07** | Andorra (Tail) | 14.3% / 14.3% | 0.559 | Toàn cảnh khá tự nhiên (`DINO=0.9944`), nhưng 1:1 lộ cụm chấm tròn tối | Mưa chỉ trên mặt đường | [B07_highlight.jpg](highlights/B07_highlight.jpg) |
| **B08** | Slovenia (Medium) | 10.2% / 10.2% | 1.000 | **Failure case sỏi trắng:** bị tối xám (`0.58×`, `DINO −0.033`) + đốm trắng; `C1` thành hồ xanh (`HP=0.144`) | Gần như vô hình trên sỏi sáng (`LPIPS_R42 = 0.0003`) | [B08_highlight.jpg](highlights/B08_highlight.jpg) |
| **B09** | Åland (Tail) | 20.1% / 32.4% | 1.000 | Giữ màu nhựa đỏ tốt hơn hẳn `C1`, nhưng **nhiều chấm tròn tối** + `DINO −0.039` | Mưa rõ ở trời & đường nhưng làm `R9.3` tụt `DINO −0.076` và `Nat−Art −0.046` | [B09_highlight.jpg](highlights/B09_highlight.jpg) |
| **B10** | Estonia (Medium) | 16.4% / 19.5% | 1.000 | **Dày đặc đốm trắng** quanh rìa lỗ `M_W` khi làm tối đường (`0.71×`); `C1` nhuộm xanh (`HP=0.237`) | Mưa rất mờ, chỉ trên đường & rìa trời nhỏ | [B10_highlight.jpg](highlights/B10_highlight.jpg) |

### Ảnh minh họa tiêu biểu (nhúng trực tiếp kích thước lớn, gồm Original X và crop 1:1)

**Ca sạch nhất của Wet Surface (`B05` — American Samoa, `M_W` liền mạch, gain `≤ 2.0×`):**
![B05 Highlight](highlights/B05_highlight.jpg)

**Ca độ sâu cao tốc (`B04` — Hong Kong, mưa mạnh nhất nhưng lộ polka-dot 1:1 và gián đoạn tại cầu vượt):**
![B04 Highlight](highlights/B04_highlight.jpg)

**Ca nhạy cảm màu nhựa đỏ (`B09` — Åland: `R9.1` giữ màu đỏ tốt hơn hẳn `R9-C1`, nhưng dính polka-dot & giảm DINO):**
![B09 Highlight](highlights/B09_highlight.jpg)

**Failure case #1 — Bùng nổ gain trên đường tối (`B06` — Réunion, `65.8%` pixel >2×, `max 6.34×`):**
![B06 Highlight](highlights/B06_highlight.jpg)

**Failure case #2 — Đường sỏi trắng (`B08` — Slovenia: phản chiếu tán cây làm xám sỏi + đốm trắng; `R9-C1` thành gương xanh):**
![B08 Highlight](highlights/B08_highlight.jpg)

**Failure case #3 — Negative control không có đường (`B03` — China bảo tàng trong nhà: Wet giữ nguyên 100% nhưng Streaks rò rỉ lên sàn `M_R`):**
![B03 Highlight](highlights/B03_highlight.jpg)

---

## 5. Trả lời 10 Câu hỏi Nghiên cứu (`Q1–Q10`)

1. **Q1 — Wet Surface (`R9.1`) có làm mặt đường trông ướt hơn `R9.0` mà vẫn giữ cấu trúc mặt đường không?**
   **Định lượng có tín hiệu trên ROI đường nhưng trực quan 1:1 không đạt yêu cầu.** Trên 9 nguồn có đường, `R9.1` cải thiện `StreetCLIP Wet−Dry Road ROI` thêm **`+0.0103`** (`9/9` thắng, $p_{\text{raw}}=0.0039$, $p_{\text{holm}}=0.0195$), nhưng gần như không dịch chuyển `Rainy−Clear` toàn ảnh (`+0.0015`, $p_{\text{holm}}=0.359$). Ở crop 1:1, chỉ `B01` và `B05` sạch đẹp; 6/9 ảnh (`B02, B04, B07, B08, B09, B10`) dính artifact chấm tròn từ mật độ lỗ `Keep` trong `M_W` + feather địa lý `3 px` dưới bước nhảy độ sáng lớn (hiệu đính từ báo cáo gốc từng ghi nhầm 24 px) và `B06` bị bùng nổ gain `6.34×`, khiến `road_highpass_corr` tụt mạnh (`1.000 → 0.838`, $p_{\text{holm}}=0.0195$) và `DINO` giảm `−0.0097` (mạnh nhất ở `B09 −0.039` và `B08 −0.033`).
2. **Q2 — Depth-aware Rain Streaks (`R9.2`) có tăng tín hiệu mưa tự nhiên mà không vi phạm bảo toàn địa lý không?**
   **Tăng mạnh tín hiệu mưa nhưng giảm đáng kể độ tự nhiên (`Natural−Artificial`).** `R9.2` đạt `Keep = 0`, `UI = 0`, giữ `DINO = 0.9893` (`All`) và không gây polka-dot; nó nâng `Rainy−Clear` thêm **`+0.0121`** (`10/10` thắng, $p_{\text{holm}}=0.0098$) và `Wet−Dry ROI` thêm **`+0.0227`** (`9/9` thắng, $p_{\text{holm}}=0.0195$). Tuy nhiên, `Natural−Artificial` giảm có ý nghĩa trên **10/10 nguồn** (`−0.0140`, $p_{\text{holm}}=0.0098$), tia mưa bị cắt cụt theo ranh giới `M_R` (tạo cảm giác "mưa theo mảng" khi `M_R` nhỏ) và rò rỉ vào sàn bảo tàng trong nhà (`B03`).
3. **Q3 — Kết hợp `R9.3` (Wet + Streaks) có tạo hiệp đồng (synergy) hay cộng dồn đánh đổi?**
   **Chủ yếu là cộng tuyến tính, không có synergy có lợi, và cộng dồn chi phí bảo toàn địa lý.** Trong phân tích factorial 2×2 (`n=9`), `Rainy−Clear` gần như do Streaks quyết định hoàn toàn ($\eta^2_{\text{streaks}} = 0.421$ vs $\eta^2_{\text{wet}} = 0.002$, tương tác $\eta^2 = 0.002, p = 0.508$). Trên `Wet−Dry ROI`, hai thành phần cộng gần như độc lập (`+0.0103 + 0.0228 = +0.0331`, tương tác `+0.0001`). Đổi lại, `R9.3` gánh cả hai nhược điểm: `DINO` tụt `−0.0171` (`0/9`, $p_{\text{holm}}=0.0195$, riêng `B09` tụt `−0.0755`), `Road HP Corr` còn `0.7810`, `Natural−Artificial` còn `−0.0265`.
4. **Q4 — GeoCERA Wet (`R9.1`) so với 3 đối chứng (`R9-C1`, `R9-C2`, `R9-C3`) chứng minh được gì?**
   - **So với `R9-C1` (CascadeRS sRGB gốc):** Chứng minh rõ ràng lợi thế bảo toàn vật liệu/màu sắc của công thức tỷ số độ sáng linear RGB — `R9.1` giảm `road_chroma_drift` đi **`−3.40`** (`0.54` vs `3.93`, `9/9`, $p_{\text{holm}}=0.0117$), nâng `Natural−Artificial` thêm **`+0.0070`** (`9/9`, $p_{\text{holm}}=0.0117$) và `Road HP Corr` thêm `+0.211` (`8/9`, $p_{\text{raw}}=0.0391$). Dù `R9-C1` có điểm `Wet−Dry Full` cao hơn một chút (`+0.0055`), ảnh 1:1 cho thấy `R9-C1` phá huỷ hoàn toàn nhựa đỏ `B09`, sỏi trắng `B08` và nhựa `B01`/`B10`.
   - **So với `R9-C2` (Uniform Matched-Budget):** **Trùng khớp toán học 100% (`0/9/0` hoà, `Δ = 0.0000`)** — xem giải thích cơ chế chi tiết tại Q6.
   - **So với `R9-C3` (Brightness-only, không reflection):** `R9.1` chỉ nhỉnh nhẹ, chưa đạt ý nghĩa sau hiệu chỉnh Holm trên `Wet−Dry ROI` (`+0.0030`, `7/9`, $p_{\text{raw}}=0.180, p_{\text{holm}}=0.539$) và `Rainy−Clear` (`+0.0013`, `8/9`, $p_{\text{raw}}=0.039, p_{\text{holm}}=0.117$), trong khi không khác biệt về `DINO` (`−0.0012`, $p=1.0$) hay `Natural−Artificial` (`−0.0006`, $p=1.0$). Điều này cho thấy phần lớn biến thiên cảm nhận của `R9.1` vẫn đến từ sự dịch chuyển độ sáng trung bình trên `M_W`, chứ chưa tạo được phản chiếu gương chân thực vượt trội so với chỉnh độ sáng đơn thuần.
5. **Q5 — Depth-aware (`R9.2` vs `R9-C4`), Exposure blending (`R9.2` vs `R9-C5`) và Full-frame (`R9-C6` vs `R9.3`) hoạt động ra sao?**
   - **`R9.2` vs `R9-C4` (Depth-free matched opacity):** Với cùng tổng ngân sách `sum(A_safe)`, cơ chế phân bổ độ sâu chồng lấn của CascadeRS dồn nhiều lớp mưa hơn vào vùng xa (bầu trời/chân trời) và giảm lớp ở mặt đường gần, giúp `R9.2` thắng `9/9` (`10/10` All) ở `Rainy−Clear` (`+0.0033`, $p_{\text{holm}}=0.0117$) và `Wet−Dry ROI` (`+0.0029`, $p_{\text{holm}}=0.0117$), nhưng đánh đổi nhẹ `Natural−Artificial` (`−0.0039`, $p_{\text{holm}}=0.0117$) và `DINO` (`−0.0018`, $p_{\text{holm}}=0.043$ trên All).
   - **`R9.2` vs `R9-C5` (Additive linear):** Hòa trộn exposure `(1-A)·F + A` thắng vượt trội additive `clip(F+A)` về bảo toàn kết cấu (`Road HP Corr +0.0266`, `9/9`, $p_{\text{holm}}=0.0117$), độ tự nhiên (`Natural−Artificial +0.0020`, `8/9`, $p_{\text{holm}}=0.0391$) và `LPIPS_R42` thấp hơn (`−0.0028`, `10/10`, $p_{\text{holm}}=0.0059$), trong khi additive chỉ đẩy tia mưa sáng gắt hơn trên nền sáng (`B08`).
   - **`R9-C6` (Full-frame diagnostic) vs `R9.3`:** Chứng minh sắc nét lý do GeoCERA bắt buộc giữ quyền `K/L/R` — dù `R9-C6` tăng `Rainy−Clear` thêm `+0.0199` (`10/10`, $p_{\text{holm}}=0.0059$), nó **phá vỡ hoàn toàn tính bất biến địa lý**: `Keep_pixel_error = 76.30` (trên thang `0–255`), `DINO` sụp đổ **`−0.0488`** (`0.9784 → 0.9296`; rơi xuống `0.830` ở `B08` và `0.844` ở `B09`), `Depth` giảm `−0.0118` (`10/10`), và `Natural−Artificial` giảm thêm `−0.0208` (`−0.0494` tổng).
6. **Q6 — Vai trò thực tế của Geographic Evidence (`q_W`) và quyền `K/L/R` trong Round 9 là gì?**
   Đây là phát hiện cơ chế quan trọng nhất về kiến trúc: trong GeoCERA Stage 2 + R4.2, mặt đường là một vùng ngữ nghĩa đơn (không chia lưới 3×3 như bầu trời) và làm mượt Neumann dùng điều kiện biên zero-flux trên từng thành phần liên thông, nên **`S(p)` là hằng số không gian bên trong `M_W` của mỗi nguồn** (`q_w_std = 0.0000` trên cả 9/9 nguồn!). Vì vậy:
   - `q_W` thực tế **chỉ đóng vai trò điều tiết cường độ giữa các nguồn khác nhau** (`B01: 0.383`, `B07: 0.559`, `B04: 0.662`, 6 nguồn còn lại: `1.000`) — **không tạo điều biến không gian nội bộ trong cùng một mặt đường**, dẫn tới `R9-C2` (khớp ngân sách theo từng nguồn) bị đồng nhất toán học (`10/10` trùng hash) với `R9.1`, do đó *chưa thể bác bỏ hay chứng minh đóng góp XAI giữa các nguồn* (cần kiểm chứng bằng đối chứng liên nguồn `R91-C1`/`R91-C2` trong Round 9.1).
   - Quyền `K/L/R` bảo vệ tuyệt đối `Keep = 0` và `UI = 0`, nhưng lại bộc lộ hai hiệu ứng phụ ngoài dự kiến: (a) mật độ các lỗ `Keep` nhỏ trong `M_W` kết hợp feather địa lý `3 px` và bước nhảy độ sáng lớn gây artifact polka-dot; (b) `M_R` rời rạc tạo mưa theo mảng cục bộ và không chặn được `B03` (cảnh nội thất).
7. **Q7 — Độ nhạy của `λ_W ∈ {0.25, 0.50, 0.75}` và cường độ mưa `r ∈ {10, 20, 30}` ra sao?**
   Từ heatmap 3×3 (`n = 9`):
   - Tăng `λ_W` từ `0.25 → 0.75` làm tăng `Wet−Dry ROI` đều đặn (`−0.0027 → +0.0044`, $+0.0071$, $p = 0.0039$) nhưng trả giá tuyến tính nặng về `DINO` (`0.9836 → 0.9713`), `Road HP Corr` (`0.862 → 0.702`), `Road Lap Ratio` (`1.32 → 1.71`) và tỷ lệ pixel vượt gain `2×` (`6.4% → 18.7%`).
   - Tăng `r` từ `10 → 20` tăng rõ `Rainy−Clear` (`−0.0022 → +0.0005`), nhưng từ `r = 20 → 30` **gần như bão hoà** (`+0.0005 → +0.0003`) trong khi `DINO` và `Road HP Corr` tiếp tục giảm. Do đó, nếu có dùng cường độ, `r = 20` là điểm bão hoà tín hiệu và `λ_W ≥ 0.50` đã quá mạnh đối với các đường nhạy cảm (`B06`, `B08`, `B09`).
8. **Q8 — Độ ổn định theo seed và mức nhạy với từng nguồn (Leave-One-Out) như thế nào?**
   - **Phân biệt bắt buộc:** Round 9 chỉ đo **procedural rain seed robustness** (3 seed mưa độc lập trên nền `R4.2` cố định, **không** đo diffusion seed robustness). Biến thiên nội nguồn giữa 3 procedural rain seeds rất nhỏ: trên `R9.3`, độ lệch chuẩn trung bình nội nguồn chỉ là `DINO = 0.00172`, `LPIPS_R42 = 0.00106`, `Rainy−Clear = 0.00191`, `Natural−Art = 0.00203`, `Wet−Dry ROI = 0.00410` (thấp hơn rất nhiều so với chênh lệch giữa các nguồn).
   - **Leave-One-Out (`leave-one-out.csv`):** Hướng tác động chính ổn định qua mọi phép loại từng ảnh (`R9.2 − R9.0` trên `Rainy−Clear` luôn dương trong khoảng LOO `[+0.0087, +0.0133]`; `R9.1 − R9.0` trên `Wet−Dry ROI` luôn dương trong `[+0.0079, +0.0114]`), nhưng độ lớn sụt giảm `DINO` bị chi phối mạnh bởi `B09` (loại `B09` thu hẹp `ΔDINO` của `R9.3 − R9.0` từ `−0.0171` xuống `−0.0098`) và `B04` đóng góp lớn nhất cho `Rainy−Clear` của `R9.2` (`+0.0377`) lẫn sụt giảm `Natural−Art` (`−0.0431`).
9. **Q9 — Đánh đổi bảo toàn địa lý, failure cases và chi phí tính toán ra sao?**
   - **Chi phí cực thấp về GPU, 0 lượt diffusion:** Toàn bộ 600 tổ hợp tốn `0` lượt SD1.5/ControlNet/seg/depth, `284.7 s` (`0.0791 MIG-h`) GPU cho chấm 424 ảnh duy nhất (peak VRAM `3.58 GB`), và `1511.3 s` CPU thuần NumPy cho 460 lượt render (~`3.3 s`/ảnh ở `1536×662`, có thể tăng tốc 5–10× bằng vectorized/GPU FFT nếu từng cần).
   - **Tuy nhiên chi phí chất lượng ảnh 1:1 hiện chưa chấp nhận được** do 4 failure cases đã ghi nhận ở Mục 4 (`B02/B04/B07/B08/B09/B10` polka-dot, `B06` gain explosion `6.34×`, `B08` xám sỏi trắng, `B03` mưa trong bảo tàng).
10. **Q10 — Có nên đề xuất biến thể Round 9 nào làm candidate thay/bổ sung cho `R4.2` ở Condition B không?**
    **KHÔNG — Khuyến nghị giữ nguyên `R4.2` làm baseline chính thức cho Condition B và chưa promote bất kỳ biến thể Round 9 nào sang bước xác nhận trên 48 ảnh mới hay pilot.**
    - Mọi biến thể chứa Wet Surface (`R9.1`, `R9.3`, `W25/W75`, `S*`) đều chưa đạt chuẩn photorealism 1:1 do lỗi polka-dot trên 6/9 nguồn và gain explosion trên đường bóng tối (`B06`).
    - Biến thể ít artifact nhất *trong nội bộ Round 9* là `R9.2` (Streaks-only `r = 20`), nhưng vẫn bị giảm `Natural−Artificial` trên 10/10 nguồn (`−0.0140`, $p_{\text{holm}}=0.0098$), mưa đứt đoạn cục bộ theo `M_R`, và rò rỉ vào cảnh nội thất `B03`.
    - Nếu tiếp tục hướng hậu xử lý vật lý cho Condition B trong tương lai (một vòng nghiên cứu độc lập sau này, ngoài phạm vi Round 9), cần xử lý trước **3 điều kiện tiên quyết kỹ thuật**: (1) tách lỗ `Keep` nhỏ khỏi inward feather của reflection field (hoặc giới hạn biên feather chỉ theo biên ngoài của thành phần đường, vẫn giữ `Keep = 0` tuyệt đối sau cùng), (2) chặn gain cực đoan của `B_W / B_F` (ví dụ soft ceiling quanh `~1.8×–2.0×`) và tránh áp phản chiếu lên đường sỏi/đất sáng (`B08`), và (3) gắn cổng lọc cảnh có mái che/nội thất (`B03`) cùng giải pháp mưa tự nhiên hơn thay vì vạch trắng thẳng cục bộ.

---

## 6. Kiểm toán Cache, Chi phí CPU/GPU và Khả năng Tái lập

- **Kiểm tra hồi quy:** Local Windows `18 passed in 0.58s` (gồm parity trực tiếp với OpenCV); UIT Linux job `512292` chạy trọn bộ `tests/unit` + `tests/integration` đạt **`204 passed, 1 skipped in 16.07s`** (1 test skip là test đối chiếu OpenCV do môi trường UIT không cài `cv2`).
- **Tái sử dụng Cache:** `10/10` lossless PNG của `R4.2` đạt bit-exact SHA-256 (`0` lượt SD1.5, `0` lượt ControlNet, `0` lượt GroundingDINO/SAM2, `0` lượt Depth Anything V2 mới); `0 byte` ghi lên `/datastore` hay `/home` (toàn bộ scratch chạy sạch trong `/tmp/geocera-r9-659443856`).
- **Hạch toán toàn bộ 15 Slurm jobs (bao gồm probe, lỗi thử nghiệm, đọc log, export và tải về — chi tiết trong [gpu-accounting.csv](gpu-accounting.csv)):**

| Hạng mục | Số job | Thời gian tường (s) | MIG-18GB-device-hours | Ghi chú |
| --- | ---: | ---: | ---: | --- |
| Cache probes (`512092`, `512103`) | 2 | 12 s | 0.0033 | Xác minh 10/10 PNG R4.2 trên `h200node01` (exit 127 do CR cuối dòng sau khi in xong) |
| Prep/Stage/Test/Smoke (`512226`, `512257`, `512258`, `512280`, `512291`, `512292`, `512313`) | 7 | 93 s | 0.0258 | Gồm lỗi `/home` quota (`512226`, 0s) và lỗi parse dict `model_index` (`512258`, 35s); `512292` PASS 100% (52s) |
| **Full Run (`512314`)** | 1 | 1,824 s | 0.5067 | **CPU render `1511.3 s`** (460 renders, 140 det-hits) + **GPU metrics `284.7 s`** (424 unique, 176 dedup hits, peak VRAM `3.58 GB`, **0 diffusion runs**); dừng ở `export` do thứ tự `pop("output_png")` |
| Peek/Log/Export/Download (`512560`, `512641`, `512652`, `512667`, `512680`) | 5 | 113 s | 0.0314 | `512652` xuất 550 file `126 MB` (`SHA-256 6610c394...`); `512667` bị hủy do `srun` 2 task mặc định; `512680` tải chuẩn `--ntasks=1` khớp SHA-256 |
| **TỔNG CỘNG (ALL 15 JOBS)** | **15** | **2,042 s (34.03 phút)** | **0.5672** | Trong đó **GPU metric inference thực tế = `284.7 s` (`0.0791 MIG-h`)**, **Diffusion mới = `0 s`** |

---

## 7. Tài liệu tham khảo và Ghi nhận Bản quyền

1. **CascadeRS:** *Rain Beyond Streaks: Cascaded Realistic Rain and Wet Surface Synthesis via Scene Priors* (arXiv:2611.07793), mã nguồn chính thức `nis-research/CascadeRainSynthesis` tại commit `7c480e11f93fc008dc824ed272cddec8522bb135` (MIT License — giữ đầy đủ ghi nhận trong `src/geocera/experimental/round9.py`).
2. **Garg & Nayar (2007):** *Vision and Rain*, International Journal of Computer Vision (IJCV).
3. **Jensen, Legakis & Dorsey (1999):** *Rendering of Wet Materials*, Eurographics Workshop on Rendering (EGWR).
4. **Tremblay et al. (2021):** *Rain Rendering for Evaluating and Improving Robustness to Bad Weather*, IJCV (arXiv:2009.03683).
