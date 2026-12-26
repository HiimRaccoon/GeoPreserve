# GeoCERA — Phase 5 Generation Refinement Round 10.2: StreetCLIP Preprocessing Audit & Spatial Coverage Validation

> [!IMPORTANT]
> **Trạng thái nghiệm thu & Phạm vi:** Round 10.2 là vòng **kiểm toán phương pháp đo lường (experimental audit)** thực hiện hoàn toàn trên các PNG lossless đã khóa và xác minh checksum (`236` PNG Round 10.1 + `226` PNG cross-round Condition A/B/C; **`0` lượt inference mới** cho SD1.5, ControlNet, SOLO, GroundingDINO, SAM2, Depth Anything V2, DINOv3 và LPIPS). Baseline chính thức của GeoCERA vẫn là **R4.2** (`configs/r42.json`). Không chỉnh sửa core pipeline, Stage 1/2, Hard Keep, `configs/base.json`, `Architecture/Specs/Plan/Tasks`, artifact lịch sử hay các file/job Phase 6. Dừng tại Round 10.2 để review trước khi xem xét Soft Keep.

- **Nhánh:** `geocera/phases-1-3` (base commit Round 10.1: `c7cf89c7e447b776f269564f6fba6e4d5eb2e5d6`)
- **Gallery tương tác (Native FOV Overlay + Tái dựng Tensor `P0/P1/P2/P3`):** [index.html](index.html)
- **Dữ liệu định lượng đầy đủ:** [preprocessing-audit.csv](preprocessing-audit.csv) · [spatial-coverage.csv](spatial-coverage.csv) · [tensor-parity.csv](tensor-parity.csv) · [per-slot-per-seed.csv](per-slot-per-seed.csv) · [paired-comparisons.csv](paired-comparisons.csv) · [ranking-consistency.csv](ranking-consistency.csv) · [stage2-verification.csv](stage2-verification.csv) · [cross-round-audit.csv](cross-round-audit.csv) · [reproducibility.json](reproducibility.json) · [gpu-accounting.csv](gpu-accounting.csv)

---

## 1. Tóm tắt trả lời trực tiếp 8 câu hỏi trọng tâm (Q1–Q8)

| Câu hỏi | Kết luận trực tiếp dựa trên bằng chứng đo đạc |
|---|---|
| **Q1. `P0` thực sự bỏ sót bao nhiêu vùng chỉnh sửa của Round 10.1?** | Trên khung gốc `1536×662`, `CLIPProcessor` mặc định (`P0`) giữ vùng ngang `x ∈ [435.76, 1098.27]` (`43.13%`) và **cắt bỏ chính xác `56.87%` diện tích ảnh**. Với cửa sổ phát sáng hoạt động (`R10.1-2`, 5 slot × 3 seed), **`59,501 / 75,631` pixel (`78.67%`)** và **`3,157.73 / 4,886.04` (`64.63%`) tổng năng lượng phát sáng `\|Y(E)\|`** nằm hoàn toàn ngoài `P0` (cao hơn ước lượng bounding-box ban đầu `76.6%`). Trong `168` ảnh non-C2 có thay đổi pixel, **`20/168` (`11.90%`)** mù hoàn toàn ở full-frame (`Δtensor = 0`, `Δscore = 0`) và **`5/168` (`2.98%`)** mù ở cả Full lẫn ROI; `P1/P2/P3` đạt **`0/168` (`0.00%`)**. |
| **Q2. Kết luận của Round 10.1 có thay đổi khi sửa preprocessing sang `P1/P2/P3` không?** | **KHÔNG.** Dù `P1/P2/P3` khôi phục tín hiệu của `D08 s1` (`13,265 px`) và `D09 s1` (`8,883 px`), hiệu ứng trung bình trên 5 slot window-eligible vẫn rất nhỏ (`Δ Night vs Darkened Day` Full: `+0.00017` dưới `P2`, `+0.00027` dưới `P3`, đều `p = 0.3125`, `p_Holm = 1.00`), nhỏ hơn **~13–19×** mức tăng của `R8.6` (`+0.00508`). Đồng thời, `Natural vs Artificial Night` **âm nhất quán trên cả `P0–P3`** (`-0.00046` đến `-0.00121`) và `Geo Margin` của `R10.1-2` **đảo dấu từ `+0.00022` (ảo dưới `P0`) sang âm trên cả `P1/P2/P3`** (`-0.00130` / `-0.00036` / `-0.00024`). Hạn chế của Round 10.1 là hạn chế thực chất dưới Hard Keep, không phải ảo giác của `P0`. |
| **Q3. Stage 2 XAI chính thức có bị ảnh hưởng bởi center crop không?** | **KHÔNG.** `src/geocera/models/streetclip.py` gọi trực tiếp `prepare_image()` (`P2` GeoCERA Letterbox, `100%` FOV). Xác minh thực tế đạt **`10/10` bit-exact tensor parity** (`max_abs_diff = 0.000e+00`) giữa Stage 2 và `P2`; **`0/27`** probe tổng hợp và counterfactual thực tế (gồm các vùng `100%` ngoài `P0` và vùng nhỏ nhất `72 px`) bị triệt tiêu sau downsampling `336×145`. |
| **Q4. Các vòng trước (`Round 6–10.1`) có vòng nào bị ảnh hưởng không? Candidate `A8.2`, `R9.1-2/3/6`, `R7.2/R8.6` giữ nguyên không?** | **Round 6, 7, 8, 8.1** vốn đã dùng **`P2`** (không bị center crop); **Round 6.1, 10.0** không dùng StreetCLIP; chỉ **Round 9, 9.1, 10.1** dùng **`P0`**. Tái đánh giá `P0` vs `P2` trên 100% PNG lossless (`0` missing): **`A8.2`** (Cond A) và **`R8.6 > R7.2 > R4.2`** (Cond C) giữ nguyên tuyệt đối; ở **Cond B (`R9.1-2/3/6`)**, dấu hiệu ứng và thứ hạng **giữ nguyên hoàn toàn**, nhưng biên độ mưa mảnh bị nén ~2–5× dưới `P2` do letterbox thu nhỏ vệt mưa `1px` xuống dải `336×145`. |
| **Q5. `P1`, `P2`, `P3` khác nhau thế nào về độ nhạy, biến dạng, thứ hạng và chi phí?** | `P1` (`49.7s`, `1.79 GB`) quan sát `100%` nhưng nén ngang `2.32×` làm méo hình học; `P2` (`49.7s`, `1.79 GB`) giữ nguyên tỷ lệ và khớp bit-exact Stage 2 nhưng dành `56.85%` diện tích cho mean-padding (`336×145` nội dung); `P3` (`131.6s`, `2.02 GB`, `2.65×` chậm hơn) giữ nguyên cả tỷ lệ lẫn độ phân giải chi tiết `336×336` trên 3 crop chồng lấn và tách riêng được từng vùng trái/giữa/phải. **Không tuyên bố biến thể nào là ground truth và không đồng nhất độ nhạy cao hơn với độ chính xác cao hơn.** |
| **Q6. Chuẩn preprocessing nào nên thống nhất cho đánh giá StreetCLIP về sau?** | **Chuẩn chính bắt buộc: `P2` (GeoCERA Letterbox qua `prepare_image`)** để đồng bộ 100% với Stage 2 XAI, bao phủ 100% khung hình, không méo tỷ lệ và giữ chi phí `1×`. **Chuẩn phụ song hành (sensitivity): `P3` (3-crop aspect-preserving)** khi đánh giá hiệu ứng cục bộ/tần số cao (nguồn sáng ngoại vi, vệt mưa `1px`). **Ngừng dùng `P0`** cho mọi thí nghiệm mới trên ảnh `1536×662`. |
| **Q7. Chi phí GPU và xác minh cache của Round 10.2?** | **`0` lượt sinh ảnh mới**; xác minh bit-exact **`462` PNG lossless duy nhất** (`0` missing). Tổng cộng `8` Slurm jobs trên `h200node01` (`mig1-18`, gồm preflight, 5 lần thử lỗi kỹ thuật, job hoàn chỉnh `522073` tốn `444s` và download): **`1,147s = 0.318611 MIG-18 device-hours`**. Regression `pytest` (`233 passed, 2 skipped`) chạy trên login node (`0 GPU-s`). |
| **Q8. Bước tiếp theo trước khi xem xét Soft Keep?** | Dừng tại Round 10.2 để review. Nút thắt ở Condition D đã được chứng minh là **giới hạn Hard Keep thực chất** (không phải lỗi đo `P0`). Nếu được duyệt chuyển sang thiết kế thử nghiệm Soft Keep / Controlled Photometric Lighting cho Condition D, mọi đánh giá StreetCLIP nên áp dụng ngay chuẩn `P2 + P3` từ đầu. |

---

## 2. Kiểm toán Source Code & Call-Graph StreetCLIP (Stage 2 và Rounds 6–10.1)

Truy vết trực tiếp call-graph và kiểm tra file cấu hình khóa `preprocessor_config.json` (SHA-256 `da9f43b1a0d67c29629316528ae2c09275fc530fc7cbbd51ba90c51e2cf5e81a`) của checkpoint `geolocal/StreetCLIP` (`revision = e3561ba2ad9bf14c9efd6b0092607b8497efbfea`):
- Mặc định của `CLIPProcessor`: `do_resize=True, size=336` (cạnh ngắn), `resample=3` (`PIL.Image.BICUBIC`), `do_center_crop=True, crop_size=336`, `image_mean=[0.48145466, 0.4578275, 0.40821073]`, `image_std=[0.26862954, 0.26130258, 0.27577711]`.
- Trên ảnh toàn cảnh `1536×662`, `CLIPProcessor` thu nhỏ về `779×336` rồi cắt chính giữa `x ∈ [221, 557)` -> tương ứng **`x_native ∈ [435.76, 1098.27]`** (`43.13%` chiều rộng, **`56.87%` bị cắt bỏ**).

Bảng tổng hợp toàn bộ các vòng (chi tiết đầy đủ tại [preprocessing-audit.csv](preprocessing-audit.csv)):

| Giai đoạn / Vòng | Dùng StreetCLIP | Đường dẫn mã nguồn thực thi | Chuẩn tương đương | Bao phủ không gian (`1536×662`) | Phạm vi ảnh | Bị ảnh hưởng bởi Center Crop? |
|---|:---:|---|:---:|:---:|---|:---:|
| **Stage 2 (Core XAI)** | Có | `src/geocera/models/streetclip.py` → `prepare_image()` | **`P2`** | **100.00%** (`336×145` + mean pad) | Full frame | **Không** |
| **Round 6** (Relighting) | Có | `scripts/refinement_round6.py` → `StreetCLIP` | **`P2`** | **100.00%** | Full frame | **Không** |
| **Round 6.1** (Albedo) | Không | `scripts/refinement_round6_1.py` | NA | NA | NA | **Không** |
| **Round 7** (Twilight) | Có | `src/geocera/experimental/round7.py:IndependentTwilightCLIP` → `prepare_image()` | **`P2`** | **100.00%** | Full frame | **Không** |
| **Round 8** (Spatial CN) | Có | `scripts/refinement_round8.py` → `IndependentTwilightCLIP` | **`P2`** | **100.00%** | Full frame | **Không** |
| **Round 8.1** (Overcast) | Có | `src/geocera/experimental/round8_1.py:IndependentOvercastCLIP` → `prepare_image()` | **`P2`** | **100.00%** | Full frame | **Không** |
| **Round 9** (Rain/Wet) | Có | `src/geocera/experimental/round9.py:IndependentRainCLIP` → `CLIPProcessor(images=...)` | **`P0`** | **43.13%** (`56.87%` bị cắt) | Full + Road ROI | **Có** |
| **Round 9.1** (Light Rain) | Có | `src/geocera/experimental/round9_1.py:IndependentRainCLIPRound91` → `CLIPProcessor(images=...)` | **`P0`** | **43.13%** (`56.87%` bị cắt) | Full + Road ROI | **Có** |
| **Round 10.0** (SOLO) | Không | `scripts/refinement_round10_0.py` | NA | NA | NA | **Không** |
| **Round 10.1** (Night) | Có | `scripts/refinement_round10_1.py:NighttimeStreetCLIP` → `CLIPProcessor(images=...)` | **`P0`** | **43.13%** (`56.87%` bị cắt) | Full + FG ROI | **Có** |

> **Xác minh parity tái lập lịch sử:** Chạy lại `P0` trong Round 10.2 khớp **tuyệt đối `max_abs_diff = 0.000e+00`** với CSV gốc của Round 10.1 (`360` dòng) và Round 9.1 (`0.00e+00`), đồng thời `P2` khớp **`≤ 8.94e-08`** (sai số dấu phẩy động FP32) với CSV lịch sử Round 7, 8 và 8.1.

---

## 3. Thiết kế 4 biến thể Preprocessing (`P0–P3`) & Kiểm chứng Spatial Probes

Tất cả 4 biến thể dùng chung một checkpoint `geolocal/StreetCLIP`, cùng tokenizer, cùng text embeddings (124 nhãn `prompt_country` và 12 cặp prompt đối xứng Round 10.1), cùng `mean/std` và độ chính xác FP32:

1. **`P0` — Default Center Crop:** Giữ nguyên `CLIPProcessor(images=...)` của Round 10.1 (bicubic shortest-edge `336` + center crop `336×336`). Parity với tham chiếu PIL thuần đạt `max_abs_diff = 0.000e+00` (`tensor-parity.csv`).
2. **`P1` — Full-frame Direct Resize:** Bilinear toàn khung trực tiếp về `336×336` (không crop, không padding; biến dạng tỷ lệ `2.32×` dùng làm đối chứng chẩn đoán).
3. **`P2` — GeoCERA Letterbox:** Gọi trực tiếp `geocera.models.preprocess.prepare_image()` với `PreprocessSpec((336, 336), mean, std)` của Stage 2 -> nội dung `336×145`, padding màu mean `56.85%`.
4. **`P3` — Aspect-preserving Multi-crop:** Với ảnh `1536×662`, tạo `N = ceil(1536/662) = 3` cửa sổ vuông `662×662` tại `x_i = round(i·(1536-662)/2) ∈ {0, 437, 874}`, resize bilinear về `336×336`, chuẩn hóa đơn vị từng crop `e_i = f(crop_i)/‖f(crop_i)‖`, rồi gộp trung bình chuẩn hóa `e_multi = normalize(mean_i(e_i))` (không dùng max-pooling hay chọn crop tốt nhất).

![Hình 1: So sánh ảnh gốc 1536x662 với tensor đầu vào thực tế của StreetCLIP dưới P0, P1, P2 và P3](figures/fig1_model_inputs_p0_p1_p2_p3.png)

### Kiểm chứng trực tiếp bằng 11 Synthetic Spatial Probes ([tensor-parity.csv](tensor-parity.csv))

Đặt marker màu có kiểm soát tại 11 vị trí chuẩn hóa trên ảnh tổng hợp `1536×662` và đo đồng thời sai khác tensor `max|ΔT|` và thay đổi điểm StreetCLIP sống `|Δscore|`:

| Vùng Probe | Tọa độ `(x0, y0, x1, y1)` | `P0`: `max\|ΔT\|` / `\|Δscore\|` | `P1`: `max\|ΔT\|` / `\|Δscore\|` | `P2`: `max\|ΔT\|` / `\|Δscore\|` | `P3`: `max\|ΔT\|` / `\|Δscore\|` |
|---|---|---:|---:|---:|---:|
| `corner_top_left` | `(0, 0, 41, 41)` | **0.000 / 0.00000** | 3.285 / 0.01340 | 3.285 / 0.00619 | 3.285 / 0.00372 |
| `corner_top_right` | `(1495, 0, 1536, 41)` | **0.000 / 0.00000** | 3.285 / 0.00986 | 3.285 / 0.00774 | 3.285 / 0.00461 |
| `corner_bottom_left` | `(0, 621, 41, 662)` | **0.000 / 0.00000** | 3.007 / 0.01301 | 3.007 / 0.00560 | 3.007 / 0.00357 |
| `corner_bottom_right` | `(1495, 621, 1536, 662)` | **0.000 / 0.00000** | 3.007 / 0.01147 | 3.007 / 0.00701 | 3.007 / 0.00431 |
| `border_left` | `(0, 310, 41, 351)` | **0.000 / 0.00000** | 3.139 / 0.00902 | 3.139 / 0.00659 | 3.139 / 0.00346 |
| `border_right` | `(1495, 310, 1536, 351)` | **0.000 / 0.00000** | 3.139 / 0.00820 | 3.139 / 0.00637 | 3.139 / 0.00524 |
| `D08_large_window` | `(1258, 175, 1514, 365)` | **0.000 / 0.00000** | 3.226 / 0.01160 | 3.226 / 0.00467 | 3.226 / 0.00514 |
| `D09_large_window` | `(1280, 360, 1536, 550)` | **0.000 / 0.00000** | 3.168 / 0.01148 | 3.168 / 0.00131 | 3.168 / 0.00484 |
| `center` | `(747, 310, 788, 351)` | 3.153 / 0.01204 | 3.139 / 0.01137 | 3.139 / 0.00703 | 3.139 / 0.00490 |
| `border_top` | `(747, 0, 788, 41)` | 3.285 / 0.01292 | 3.285 / 0.01363 | 3.285 / 0.01024 | 3.285 / 0.00468 |
| `border_bottom` | `(747, 621, 788, 662)` | 3.007 / 0.01101 | 3.007 / 0.01229 | 3.007 / 0.00644 | 3.007 / 0.00394 |

**Nhận xét:** 8/11 probe (toàn bộ 4 góc, 2 biên trái/phải và 2 vùng cửa sổ lớn `D08/D09`) bị `P0` xóa sạch về `0.000` trước khi đi vào mạng ViT, trong khi `P1/P2/P3` bảo toàn đủ 11/11 vùng.

---

## 4. Kiểm toán Spatial Coverage & Độ mù Metric trên Round 10.1 (`D01–D10`)

![Hình 2: Overlay FOV của P0 (cyan), cửa sổ nhìn thấy (xanh) và cửa sổ bị cắt bỏ (đỏ) kèm tỷ lệ năng lượng phát sáng](figures/fig2_native_fov_and_edit_masks.png)

Đo trực tiếp trên mask và trường bức xạ thực tế `E = Y(R10.1-2) - Y(R4.2)` của 5 slot có cửa sổ hoạt động × 3 seed ([spatial-coverage.csv](spatial-coverage.csv)):

| Slot & Seed | Số pixel cửa sổ hoạt động | `M_A` trong `P0` Full | Năng lượng cửa sổ trong `P0` Full | Năng lượng cửa sổ trong `P0` ROI | Mù hoàn toàn dưới `P0`? |
|---|---:|---:|---:|---:|:---:|
| **D08 s1** (Uruguay) | **13,265** | 44.1% | **0.0%** | **0.0%** | **Có (cả Full & ROI)** |
| **D09 s1** (Guam) | **8,883** | 40.1% | **0.0%** | 46.1% | **Có (Full); một phần ROI** |
| **D09 s0 / s2** (Guam) | 92 | 40.1% | **0.0%** | 100.0% | **Có (Full)** |
| **D06 s0 / s1 / s2** (Guatemala, FP balcony) | 7,291 / 6,936 / 7,291 | 36.5% | 7.8% / 24.4% / 10.3% | 7.8% / 24.4% / 10.3% | Cắt bỏ 76–92% |
| **D01 s0 / s1 / s2** (Macao) | 4,805 / 4,381 / 5,193 | 53.0% | 91.5% / 86.3% / 81.8% | 72.3% / 36.1% / 95.4% | Nhìn thấy phần lớn |
| **D04 s0 / s1 / s2** (Montenegro) | 88 / 88 / 88 | 46.2% | 100.0% | 100.0% | Không |
| **Tổng cộng dồn 5×3** | **75,631 px** | — | **`21.33%` thấy (`78.67%` px bị cắt)** | **`64.63%` năng lượng bị cắt ở Full** | **`20/168` (`11.90%`) ảnh mù Full** |

![Hình 3: Bằng chứng trực tiếp sự mù tuyệt đối của P0 trên D08 s1 và D09 s1 so với tín hiệu sống ở P1–P3](figures/fig3_d08_d09_center_crop_failure.png)

### So sánh chi tiết tín hiệu `R10.1-2 − R10.1-0` trên các ca trọng điểm ([per-slot-per-seed.csv](per-slot-per-seed.csv))

| Ca trọng điểm | Biến thể | `Δ Night vs Day` | `Δ Night vs DarkDay` | `Δ ROI Night vs DarkDay` | `Δ Nat vs Artif` | `Δ Geo Margin` | Ghi chú riêng `P3` (Crop Trái / Giữa / Phải `ΔNvsDark`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **D08 s1** (`13,265 px`) | `P0` | **+0.000000** | **+0.000000** | **+0.000000** | **+0.000000** | **+0.000000** | Mù tuyệt đối (cả Full & ROI) |
| | `P1` | +0.001148 | +0.000154 | +0.000154 | -0.000436 | -0.003051 | Phản hồi lớn nhưng méo tỷ lệ `2.32×` |
| | `P2` | +0.000440 | +0.000066 | +0.000066 | -0.000822 | -0.001307 | Nhìn thấy cửa sổ; phạt tự nhiên & geo margin |
| | `P3` | +0.001654 | +0.001318 | +0.001318 | -0.000420 | -0.000040 | `L: +0.00000`, `C: +0.00000`, **`R: +0.00391`** |
| **D09 s1** (`8,883 px`) | `P0` | **+0.000000** | **+0.000000** | +0.000610 | **+0.000000** | **+0.000000** | Mù tuyệt đối ở Full; ROI cắt mất 53.9% |
| | `P1` | +0.000252 | +0.000462 | +0.000211 | +0.000241 | -0.000759 | — |
| | `P2` | +0.000029 | +0.000372 | +0.000861 | -0.000155 | -0.000753 | — |
| | `P3` | +0.000252 | +0.000184 | +0.000377 | -0.000322 | -0.000201 | `L: +0.00000`, `C: +0.00000`, **`R: +0.00054`** |
| **D06 s0** (`7,291 px`, FP) | `P0` | -0.000055 | -0.000021 | -0.000021 | +0.000116 | +0.000780 | Chỉ thấy `7.8%` năng lượng ban công |
| | `P2` | -0.000611 | -0.000762 | -0.000762 | +0.000093 | +0.000854 | Phát hiện ban công sai làm giảm điểm đêm |
| | `P3` | +0.000050 | -0.000053 | -0.000053 | -0.000594 | -0.000568 | `L: +0.00004`, `C: -0.00022`, `R: +0.00000` |
| **D01 s0** (`4,805 px`) | `P0` | +0.001454 | +0.000341 | +0.001552 | -0.003188 | -0.000316 | Cửa sổ nằm gần giữa (`91.5%` trong `P0`) |
| | `P2` | +0.000051 | +0.000438 | -0.001402 | -0.002560 | -0.000541 | — |
| | `P3` | +0.001128 | +0.000462 | +0.000499 | -0.002144 | -0.001097 | `L: +0.00000`, `C: +0.00009`, **`R: +0.00121`** |

![Hình 4: Quan hệ giữa độ bao phủ năng lượng phát sáng và độ nhạy metric, cùng tỷ lệ mù trên 168 ảnh đã thay đổi](figures/fig4_coverage_vs_metric_sensitivity.png)

Tương quan hạng giữa độ bao phủ năng lượng phát sáng `win_energy_cov_full` và biên độ thay đổi `|Δ metric|` trên `5×3×4` điểm dữ liệu dương trên cả 3 metric chính (`Spearman ρ = +0.1732` cho `Night vs DarkDay`, `+0.1536` cho `Natural vs Artificial`, và **`+0.3411`** cho `Geo Margin`), xác nhận mức độ bao phủ không gian chi phối trực tiếp độ nhạy đo đạc, đặc biệt đối với đặc trưng địa lý.

---

## 5. Tái đánh giá Paired Comparisons & Độ nhất quán thứ hạng của Round 10.1 (`P0–P3`)

![Hình 5: So sánh các kết luận ghép cặp chính của Round 10.1 trên cả 4 biến thể preprocessing](figures/fig5_variant_ranking_comparison.png)

Tổng hợp cấp nguồn (`per-source` trung bình 3 seed trước khi kiểm định hoán vị chính xác + hiệu chỉnh Holm-Bonferroni; bảng đầy đủ trong [paired-comparisons.csv](paired-comparisons.csv)):

| So sánh & Tập mẫu | Metric | `P0` (Center Crop) | `P1` (Direct Resize) | `P2` (GeoCERA Letterbox) | `P3` (3-Crop) |
|---|---|---:|---:|---:|---:|
| **`R10.1-1` vs `R10.1-0`** (Ambient, `n=10`) | `Night vs DarkDay (Full)` | -0.00001 (`p=0.969`) | +0.00015 (`p=0.305`) | -0.00002 (`p=0.945`) | -0.00001 (`p=0.953`) |
| | `Natural vs Artif (Full)` | -0.00005 (`p=0.727`) | -0.00021 (`p=0.039`) | -0.00035 (`p=0.031`) | -0.00007 (`p=0.859`) |
| | `Geo Margin (Full)` | +0.00035 (`p=0.305`) | +0.00008 (`p=0.812`) | -0.00043 (`p=0.570`) | -0.00024 (`p=0.414`) |
| **`R10.1-2` vs `R10.1-0`** (Windows, `n=5`) | `Night vs DarkDay (Full)` | +0.00008 (`W/L=2/2`, `p=0.625`) | +0.00003 (`W/L=3/2`, `p=0.875`) | **+0.00017** (`W/L=4/1`, `p=0.312`) | **+0.00027** (`W/L=4/1`, `p=0.312`) |
| | `Natural vs Artif (Full)` | -0.00046 (`p=0.500`) | -0.00065 (`p=0.188`) | -0.00058 (`W/L=1/4`, `p=0.125`) | -0.00052 (`W/L=1/4`, `p=0.125`) |
| | `Geo Margin (Full)` | **+0.00022** (`p=0.625`) | **-0.00130** (`p=0.125`) | **-0.00036** (`p=0.500`) | **-0.00024** (`p=0.562`) |
| **`R10.1-2` vs `R10.1-0`** (loại `D06`, `n=4` expl.) | `Night vs DarkDay (Full)` | +0.00016 (`W/L=2/1`, `p=0.500`) | +0.00009 (`W/L=3/1`, `p=0.625`) | **+0.00031** (`W/L=4/0`, `p=0.125`) | **+0.00040** (`W/L=4/0`, `p=0.125`) |
| | `Natural vs Artif (Full)` | -0.00060 (`p=0.500`) | -0.00075 (`p=0.375`) | -0.00070 (`p=0.250`) | -0.00048 (`p=0.250`) |
| **`R10.1-2` vs `C2`** (Shuffled mask, `n=5`) | `Night vs DarkDay (Full)` | -0.00008 (`p=0.625`) | +0.00001 (`p=1.000`) | +0.00020 (`W/L=4/1`, `p=0.312`) | +0.00015 (`W/L=4/1`, `p=0.562`) |
| | `Natural vs Artif (Full)` | +0.00017 (`p=0.375`) | +0.00010 (`p=0.562`) | +0.00006 (`p=0.500`) | +0.00036 (`W/L=5/0`, `p=0.062`) |
| **`R10.1-3` vs `R10.1-0`** (Combined, `n=5`) | `Night vs DarkDay (Full)` | +0.00002 (`p=1.000`) | +0.00023 (`p=0.500`) | +0.00032 (`p=0.562`) | +0.00034 (`p=0.375`) |
| | `Natural vs Artif (Full)` | -0.00082 (`p=0.250`) | -0.00096 (`p=0.125`) | -0.00117 (`W/L=0/5`, `p=0.062`) | -0.00069 (`p=0.250`) |
| **`R10.1-W30` vs `R10.1-0`** (`ΔEV=3.0`, `n=5`) | `Night vs DarkDay (Full)` | +0.00038 (`p=0.750`) | -0.00007 (`p=0.875`) | +0.00005 (`p=0.812`) | +0.00036 (`p=0.312`) |
| | `Natural vs Artif (Full)` | -0.00115 (`p=0.375`) | -0.00121 (`W/L=0/5`, `p=0.062`) | -0.00106 (`p=0.125`) | -0.00104 (`p=0.125`) |

### Độ nhất quán thứ hạng giữa 11 biến thể Round 10.1 ([ranking-consistency.csv](ranking-consistency.csv))

- **`Natural vs Artificial Night` (tín hiệu rõ, nhất quán):** Tương quan thứ hạng giữa mọi cặp preprocessing đều rất cao (`Spearman ρ = +0.8000` đến `+0.9364`, `Kendall τ_b = +0.6364` đến `+0.8545`, chỉ `4–10/55` cặp đảo thứ tự).
- **`Night vs Darkened Day` và `Geo Margin` (biên độ rất nhỏ ~`10^-4`, sát nhiễu nền):** `P0` mất tương quan nghiêm trọng với `P1` (`ρ = -0.2000` và `-0.3364`) và `P2` (`ρ = +0.0455` và `+0.1727`; `24–34/55` cặp đảo thứ tự). Đáng chú ý, trên 10 nguồn `Geo Margin`, **`P2` và `P3` đồng thuận rất chặt (`ρ = +0.9273`, `τ_b = +0.8222`, chỉ `4/45` đảo thứ tự)**, trong khi cả hai đều khác biệt lớn với `P0` (`ρ = -0.2242` và `-0.0545`).

---

## 6. Xác minh trực tiếp Stage 2 Core XAI & Chi phí tính toán

![Hình 7: Kiểm chứng 22 counterfactual thực tế của Stage 2 và chi phí GPU của P0–P3](figures/fig7_stage2_verification_and_cost.png)

Kiểm chứng trực tiếp trên lớp `StreetCLIP` gốc của Stage 2 ([stage2-verification.csv](stage2-verification.csv)):
- **Bit-exact Tensor Parity (Stage 2 `prepare_image` vs `P2`):** **`10/10` ảnh `D01–D10` đạt `max_abs_diff = 0.000e+00`** (trùng SHA-256 tuyệt đối).
- **27 kiểm thử sống (5 probe tổng hợp + 22 counterfactual làm mờ thực tế đã khóa của Stage 2):** Bao gồm các vùng ngoại vi nằm `100%` ngoài `P0` (`D01 r0010 house` `20,048 px`, `D04 r0012 house` `10,547 px`, `D08 r0006 tree` `41,944 px`, `D09 r0003 tree` `9,899 px`) và các vùng nhỏ nhất toàn tập (`D09 r0015 road` chỉ **`72 px`**, `D02 r0003:1:2 road` **`181 px`**, `D08 r0017 tree` **`693 px`** nằm `100%` ngoài `P0`):
  - **`0/27` vùng bị triệt tiêu (`vanished_after_downsample = False` trên 27/27 ca)**.
  - Ngay cả vùng `72 px` nhỏ nhất vẫn giữ **`28` pixel khác 0** trong lưới `336×336` và tạo dịch chuyển cosine sống `|Δmargin| = 0.00026`; các vùng ngoại vi lớn tạo `|Δmargin|` lên tới **`0.00710`** (`D08 r0006`).
- **Hiệu năng & Chi phí (`236` PNG duy nhất trên H200 MIG `1g.18gb`, `reproducibility.json`):**
  - `P0`: `472` vision forwards · `52.73s` (`4.48 img/s`) · Peak allocated `1.79 GB`
  - `P1`: `472` vision forwards · `49.70s` (`4.75 img/s`) · Peak allocated `1.79 GB`
  - **`P2`: `472` vision forwards · `49.69s` (`4.75 img/s`) · Peak allocated `1.79 GB`**
  - **`P3`: `1,396` vision forwards · `131.59s` (`1.79 img/s`, chậm hơn `2.65×`) · Peak allocated `2.02 GB`**

---

## 7. Kiểm toán Cross-Round Candidates (`P0` vs `P2`, 0 Cache thiếu)

![Hình 6: Kiểm toán chéo P0 vs P2 trên các candidate Condition A (A8.2), Condition B (R9.1-2/3/6) và Condition C (R7.2/R8.6)](figures/fig6_cross_round_candidate_comparison.png)

Tái đánh giá toàn bộ candidate đã chốt của các vòng trước bằng đúng PNG lossless xác minh SHA-256 (`60/60` Cond A + `76/76` Cond B + `90/90` Cond C; `missing = 0`; bảng đầy đủ trong [cross-round-audit.csv](cross-round-audit.csv)):

| Condition & Vòng gốc | Chuẩn lịch sử | So sánh (`n=10`, 3 seed) | Metric | `P0` (Center Crop) | `P2` (GeoCERA Letterbox) | Sai khác vs CSV lịch sử | Kết luận Candidate |
|---|:---:|---|---|---:|---:|---:|---|
| **A — Overcast** (Round 8.1) | **`P2`** | `A8.2` vs `A8.0` (`R4.2`) | `Overcast−Sunny` | +0.00140 (`9/1`, `p=0.0039`) | **+0.00126** (`10/0`, `p=0.0020`) | `4.47e-08` | **Giữ nguyên `A8.2`** |
| | | | `Natural−Artif` | +0.00022 (`6/4`, `p=0.4160`) | **-0.00007** (`5/5`, `p=0.6777`) | `5.09e-08` | Trung tính ở cả hai |
| **C — Twilight** (Round 7/8) | **`P2`** | `R7.2` vs `R7.0` (`R4.2`) | `Twilight−Day` | +0.00124 (`5/5`, `p=0.3965`) | **+0.00176** (`7/3`, `p=0.2363`) | `5.46e-08` | **Giữ nguyên `R8.6 > R7.2 > R4.2`** |
| | | `R8.6` vs `R7.0` (`R4.2`) | `Twilight−Day` | +0.00412 (`7/3`, `p=0.0605`) | **+0.00508** (`8/2`, `p=0.0117`) | `4.97e-08` | `P2` mạnh & rõ hơn `P0` |
| | | `R8.6` vs `R7.0` (`R4.2`) | `Natural−Artif` | +0.00066 (`6/4`, `p=0.2793`) | **+0.00111** (`9/1`, `p=0.0137`) | `8.94e-08` | Cải thiện đồng nhất |
| **B — Light Rain** (Round 9.1) | **`P0`** | `R9.1-2` vs `R9.1-0` | `Wet−Dry (Full / ROI)` | +0.00179 / +0.00665 | **+0.00080** (`p=0.031`) / **+0.00428** | **`0.00e+00`** | **Giữ nguyên hướng & thứ hạng** |
| | | `R9.1-3` vs `R9.1-0` | `Rainy−Clear` / `Wet ROI` | +0.00498 / +0.01609 | **+0.00068** / **+0.00440** (`9/0`, `p=0.004`) | **`0.00e+00`** | Vệt mưa `1px` suy giảm dưới `P2` |
| | | `R9.1-6` vs `R9.1-0` | `Rainy−Clear` / `Wet ROI` | +0.00543 / +0.02210 | **+0.00111** (`p=0.023`) / **+0.00824** (`9/0`, `p=0.004`) | **`0.00e+00`** | `R9.1-6 > R9.1-2 > R9.1-0` giữ nguyên |
| | | `R9.1-2` / `R9.1-6` vs `0` | `NatRain−ArtRain` | -0.00129 / -0.00374 | **-0.00048** / **-0.00045** | **`0.00e+00`** | Phạt nhân tạo vệt mưa nhỏ hơn dưới `P2` |

> **Diễn giải trung thực về Condition B:** Việc Round 9 / 9.1 dùng `P0` đã **không làm sai lệch thứ hạng candidate**, nhưng sự chênh lệch biên độ giữa `P0` và `P2` trên `R9.1-3`/`R9.1-6` (ví dụ `Rainy−Clear` từ `+0.00543` xuống `+0.00111`, và `NatRain` từ `-0.00374` xuống `-0.00045`) là hệ quả trực tiếp của việc `P0` phóng to vùng giữa ảnh lên `336×336` (nơi vệt mưa `1px` sắc nét nhất), trong khi `P2` thu cả khung `1536×662` vào dải `336×145`. Điều này củng cố lý do cần dùng **`P2` làm chuẩn chính kết hợp `P3` làm đối chứng tần số cao**, thay vì dùng `P0`.

---

## 8. Hạn chế, Accounting UIT & Khuyến nghị

### 8.1. Hạn chế của Round 10.2
1. **Không có ground truth tuyệt đối cho preprocessing của CLIP:** `StreetCLIP` được huấn luyện theo chuẩn tiền xử lý CLIP tiêu chuẩn; cả `P2` (có `56.85%` padding màu mean và chiều cao nội dung `145 px`) lẫn `P3` (trung bình hóa 3 embedding có overlap `~34%`) đều là những đánh đổi khác nhau giữa **bao phủ không gian**, **bảo toàn tỷ lệ** và **độ phân giải chi tiết**. Độ nhạy cao hơn không đồng nghĩa với độ chính xác vật lý cao hơn.
2. **Kích thước mẫu nhỏ trên Round 10.1 (`n=10` toàn bộ, `n=5` window-eligible):** Mọi suy luận thống kê vẫn mang tính chẩn đoán thực nghiệm (exploratory), không thay thế đánh giá trên pilot chính thức hay classifier.

### 8.2. Slurm GPU Accounting đầy đủ ([gpu-accounting.csv](gpu-accounting.csv))
Toàn bộ 8 Slurm jobs trên `h200node01` (`mig1-18`, kể cả các lần thất bại/thử lại) đã được ghi nhận từ `sacct`:
- `522056` (`r10-2-chk`, `COMPLETED`, `2s`): Kiểm tra cache lossless và `preprocessor_config.json`.
- `522064`, `522067`, `522068`, `522069`, `522072` (`FAILED`, tổng `700s`): 5 lần khắc phục kỹ thuật (SSH keepalive khi queue, tên hàm `compute_road_roi_bbox`, biến `CUBLAS_WORKSPACE_CONFIG=:4096:8` cho deterministic Stage 2, tham số `m_road_full` và đường dẫn import `geocera.generation.policy`).
- **`522073` (`r10-2-aud`, `COMPLETED`, `444s = 7m24s`):** Chạy hoàn chỉnh toàn bộ Round 10.2 Audit (`236` PNG Round 10.1 × `P0–P3`, `37` kiểm thử Stage 2, `226` PNG cross-round Cond A/B/C; `0` missing; peak VRAM `2.02 GB`).
- `522074` (`r10-2-dl`, `COMPLETED`, `1s`): Tải và xác minh SHA-256 `r10_2_export.tar.gz` (`e7def41069642219f4d2189c9c2cd98134a479e77035b17023244a7c46d28586`).
- **Tổng tài nguyên GPU:** **`1,147s = 0.318611 MIG-18 device-hours`** · **`0` lượt inference mới** cho các mô hình sinh ảnh / phụ trợ · Suite unit/integration `pytest` (`233 passed, 2 skipped`) chạy trên login node (`0 GPU-s`).

### 8.3. Khuyến nghị dừng để review
1. **Chốt chính sách đánh giá StreetCLIP thống nhất cho các vòng tiếp theo:** Sử dụng **`P2` (GeoCERA Letterbox qua `prepare_image`)** làm chuẩn chính (nhất quán với Stage 2 XAI, `100%` FOV, chi phí `1×`) và bổ sung **`P3` (3-crop)** làm sensitivity companion khi đánh giá hiệu ứng cục bộ/tần số cao; **loại bỏ `P0`** khỏi mọi script đánh giá ảnh toàn cảnh mới.
2. **Giữ nguyên baseline R4.2 và các kết luận trước:** Không cần chạy lại Stage 2, Round 6, 7, 8, 8.1, 9.1 hay 10.1; giữ nguyên candidate đã ghi nhận (`A8.2`, `R9.1-2`/`R9.1-6`, `R8.6`) và kết luận Condition D bị giới hạn thực chất bởi Hard Keep.
3. **Dừng tại Round 10.2:** Chờ quyết định của người dùng trước khi mở thiết kế **Soft Keep / Controlled Photometric Lighting** cho Condition D (sử dụng sẵn chuẩn `P2 + P3`).
