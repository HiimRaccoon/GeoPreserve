# Phase 5 — Generation Refinement Round 11.3
## Hybrid Segmentation Safety, Component Attribution & Geographic Evidence Validation

**Trạng thái:** Hoàn tất thực nghiệm trên 40 slot B3 đã khóa (`A01–D10`), chạy lại Stage 2 StreetCLIP P2 XAI ở cả chế độ **Common Random Numbers (CRN)** lẫn **Round 11.2 Parity**, kiểm toán trực quan mù 480 điểm độc lập (12 điểm/slot, 6 tầng loại trừ nhau), hoàn tất 5 ablation bổ sung (`A–E`) và **DỪNG tại Phase 5 chờ review** (chưa chạy Stage 3 diffusion, chưa chạy Round 11.4, chưa đọc 48 ảnh held-out, chưa đụng vào Phase 6 hay core pipeline).

- **Nhánh & Commit nền:** `geocera/phases-1-3` trên nền Round 11.2 (`9105d925837a43fcee77fee832944be8d54b6539`).
- **Tài nguyên tính toán:** UIT `h200node01`, MIG `1g.18gb` (`NVIDIA H200 MIG 1g.18gb`), chế độ **IEEE FP32 tất định** khớp `LockedModels` (`allow_tf32 = False`, `cudnn.deterministic = True`). Tổng chi phí cả 4 GPU job (gồm 1 lần lỗi import, 1 smoke chẩn đoán TF32, 1 smoke FP32 đã xác minh và 1 lần chạy full 40 slot `522359` dài `01:01:48`): **`1.3100` MIG-18GB GPU-hours**, peak VRAM **`6.95 GB`** (`<= 18 GB`).
- **Gallery HTML tương tác (`S0–S8`):** [`index.html`](index.html) | **40 bảng đối chiếu 2×5:** [`boards/`](boards/) | **40 tờ kiểm toán mù 1:1:** [`blinded_audit/`](blinded_audit/) | **Cấu hình khóa:** [`configs/round11_3_experimental.json`](../../configs/round11_3_experimental.json).

---

## 0. Tóm tắt điều hành & Đề xuất ứng viên cho Round 11.4

Round 11.3 đã giải quyết trọn vẹn 5 nút thắt còn tồn đọng sau Round 11.2 (quy gán thành phần `H2a/H2b/Dense`, mâu thuẫn an toàn giữa hai bộ kiểm toán cũ, lỗ hổng `too_small -> light_only` không có bằng chứng XAI, đồng hóa nhiễu tiền xử lý `384×384` vs `640×1484`, và độ nhạy hạt giống `region_id` của Stage 2):

1. **Loại bỏ hoàn toàn `H2b` (và không cần `H2a`):**
   - Phần lớn diện tích chỉnh sửa mới (**~89–94%**) đến từ **Dense fallback thuần không cần H2** (`S3 − S1 = +10.24 pp`, `S4 − S1 = +10.75 pp`, cả hai `p_holm = 0.0002`, `39/1/0` W/T/L), giữ nguyên **`100.00%` Stage 1 `T1` và `100.00%` `PV`**.
   - Ngược lại, **`H2b` là nguyên nhân trực tiếp gây ra 6/7 điểm rò rỉ nhạy cảm vào vùng Inpaint (`K→R`)** trên bộ kiểm toán mù 480 điểm mới (`S2` mở nhầm `B03#4,#5,#6` sàn/tủ bảo tàng trong nhà, `B06#1` vạch vàng lề đường, `B07#4` vạch đỗ xe, `D02#3` viền xanh-trắng đường đua F1). Bỏ `H2b` giảm ngay rò rỉ `K→R` từ **`7 → 1` điểm (-86%)** trên cả hai backbone và khôi phục `orig_T1_retained` từ `80.4%` lên **`100.0%`**.
   - `H2a` thuần (`S7 − S3 = +0.67 pp`, `S8 − S4 = +0.77 pp`, đều `p_holm = 0.50`, chỉ tác động `3/40` slot) không có ý nghĩa thống kê, làm giảm `orig_T1_retained` xuống `94.9%` và thêm 1 điểm leak trên R11.2 (`B02`). **Không đưa `H2a` hay `H2b` vào ứng viên Round 11.4.**
2. **Chính sách bảo thủ cho vùng thiếu bằng chứng XAI (Ablation A) là thắng lợi rõ ràng ở chi phí GPU = 0:**
   - Khóa `K` cho các vùng dense thêm mới bị `too_small` (`18.3–21.3` vùng/ảnh, trung vị `~220 px`, tối đa `~2,500 px`, `0` ca `insufficient_controls`) chỉ tốn **`-0.94 pp` (`M2F`) đến `-1.03 pp` (`OneF`)** diện tích chỉnh sửa nhưng **cắt giảm 53–59% số điểm rò rỉ thô** (`S3: 19 → 9`, `S4: 17 → 7` trên R11.3; `S3: 11 → 3`, `S4: 16 → 5` trên R11.1) mà **không tốn thêm một lượt GPU nào** (thậm chí giảm ~21 lượt StreetCLIP/ảnh nếu tích hợp trực tiếp).
3. **Giải thích triệt để mâu thuẫn R11.2 vs R11.1 và tác động của tiền xử lý (Ablation D):**
   - Hai bộ kiểm toán cũ đối lập nhau vì `M2F-ADE` và `OneF-ADE` rò rỉ ở các nhóm đối tượng khác nhau (`M2F` rò rỉ trên tượng Nhân Sư `C08`, xe tuk-tuk `C10`; `OneF` rò rỉ trên biển hiệu/mũi tên điều hướng `B06/B07/D04`). Trên bộ kiểm toán mù **480 điểm loại trừ nhau cân bằng (R11.3)**, tổng `Leak_precision` của `S3` (`6.71%`) và `S4` (`6.35%`) gần ngang nhau, nhưng **`S4` vượt trội rõ ở an toàn Inpaint (`K→R` `Leak_precision = 0.43%` so với `6.42%` của `S3`)**.
   - Thí nghiệm 2×2 (Ablation D) chứng minh **tiền xử lý (`384×384` vuông vs `640×1484` giữ tỷ lệ) là biến nhiễu mạnh**: đổi `M2F` sang `640×1504` tăng `C_post` `+2.66 pp` (`58.95%`) nhưng làm rò rỉ `K→R` vọt từ `1 → 6` điểm; ngược lại, **`D_OF_384sq` (`OneFormer @ 384×384`)** đạt `C_post = 55.50%` với mức rò rỉ thấp kỷ lục **`LP = 1.17%`, `LR = 0.82%`** trên R11.3 và **`1.93%`** trên R11.1 (ghi nhận là phát hiện thăm dò giá trị từ Ablation D, không tính là người thắng của ma trận chính).
4. **Hàng rào tổng quát không hardcode (Ablation E — `G_diag`):**
   - Kết hợp `tau_guard = 0.50` + chính sách bảo thủ thiếu bằng chứng + `build_road_paint_nav_guard` (lọc quang trắc tổng quát cho mũi tên điều hướng trắng & sơn màu mặt đường, **0 ngoại lệ theo slot**) xóa sạch **`100%` pixel mũi tên điều hướng và sơn màu trong `R`** (`nav_white_open_R_px: 2,942 → 0`, `colored_paint_open_R_px: 2,072 → 0`), đưa **`S4_Gdiag`** về **`0` điểm rò rỉ Inpaint (`R: 0`, `LP_R = 0.00%`)** và chỉ còn `4/480` điểm rò rỉ `L`-only (ánh sáng) ở `C_post = 55.33%` (`+10.79 pp` so với `S0`).
5. **Phát hiện phương pháp luận sống còn về CRN (Section 4):**
   - Đổi riêng `region_id` (làm đổi hạt giống `area-control` trên **cùng một mask pixel**) khiến **`38` vùng ở `23/40` slot trên `S5`** (`SD = 3.41 pp`, biên độ `[-10.48, +8.54] pp`) và **`30` vùng ở `20/40` slot trên `S6`** (`SD = 3.24 pp`, biên độ `[-6.01, +16.59] pp`) bị lật nhãn `K/L/R`! Độ lệch chuẩn do 1 seed area-control (`~3.3 pp`) lớn gấp ~6 lần hiệu số giữa hai backbone (`0.51 pp`), khẳng định **CRN theo `mask_sha256` là bắt buộc** cho mọi so sánh ablation Stage 1–2.

### Đề xuất cấu hình cho Round 11.4 (Stage 3 Generation Verification — theo thứ tự ưu tiên mục tiêu, không dùng điểm trọng số tùy ý)

| Hạng mục | Cấu hình đề xuất | Thành phần chính xác | `C_post_B3` (`Δ vs S0`) | R11.3 `LeakP` / `LeakR` (`L`, `R`) | T1 / PV | Chi phí 1,323 nguồn (MIG-18GB) | Vai trò tại Round 11.4 |
|---|---|---|---|---|---|---|---|
| **Ứng viên chính (Primary)** | **`S4_cons`** *(kèm cờ chẩn đoán `S4_Gdiag`)* | `U_guard` + `H1` + `OneFormer Swin-L ADE20K (640×1484)` (`tau_add=tau_guard=0.70`, **không H2a/H2b**) + **Conservative Missing-Evidence (`missing u -> K`)** *(+ tùy chọn `G_diag`)* | **`55.78%`** (`+11.24 pp`) *(với `G_diag`: `55.33%`, `+10.79 pp`)* | **`5.83%` / `5.05%`** (`L:6, R:1`; `LP_R=0.43%`) *(với `G_diag`: `6.13% / 4.96%`, **`L:4, R:0`**, `LP_R=0.00%`)* | `100.0%` / `100.0%` | `~2.43` GPU-h (`6.45 GB` VRAM; giảm nhẹ nếu bỏ chấm `too_small`) | Ứng viên chính kiểm chứng sinh ảnh Stage 3 trên 40 slot (so sánh trực tiếp R4.2 vs `S4_cons` và `S4_Gdiag` bằng LPIPS, DINOv3, Depth, StreetCLIP P2, Keep/UI error) |
| **Ứng viên dự phòng (Fallback)** | **`S3_cons`** *(kèm nhánh thăm dò `D_OF_384sq_cons` nếu cần)* | `U_guard` + `H1` + `Mask2Former Swin-L ADE20K (384×384)` (`tau_add=tau_guard=0.70`, **không H2a/H2b**) + **Conservative Missing-Evidence** | **`55.35%`** (`+10.81 pp`) | **`6.48%` / `4.99%`** (`L:8, R:1`; `LP_R=6.42%`) | `100.0%` / `100.0%` | `~2.41` GPU-h (`5.79 GB` VRAM) | Dự phòng nếu Round 11.4 cần độ phủ tốt hơn ở Cond A (`+3.25 pp`) & Cond D (`+2.12 pp`) hoặc hàng rào `M_guard` rộng hơn (`1.69%` vs `0.61%`) |

> **Cơ sở ưu tiên rõ ràng:** Theo đúng thứ bậc *An toàn địa lý (đặc biệt `K→R` Inpaint & `T1/PV`) → Ổn định đa kiểm toán → Diện tích sau XAI & tác dụng relighting/shadow → Đơn giản kiến trúc → Chi phí GPU*: cả `S4_cons` và `S3_cons` đều giữ `100% T1/PV` và bỏ hẳn `H2a/H2b`; `S4_cons` đứng trước nhờ tỷ lệ rò rỉ vào `R` thấp hơn 15 lần (`0.43%` vs `6.42%`), `True Editable Precision` cao nhất (`94.17%`), `XAI_retention_M_add` cao hơn (`82.51%` vs `75.48%`), và đạt `R:0` (`0.00%`) khi bật `G_diag`.

---

## 1. Phạm vi, Bất biến & Xác minh Parity (`Q8` phần Parity)

- **Tập mẫu:** Đúng 40 slot B3 đã khóa (`A01–A10, B01–B10, C01–C10, D01–D10`) từ [`reports/phase5-qualitative-b3/sample.jsonl`](../phase5-qualitative-b3/sample.jsonl). Không đọc hoặc chạy trên 48 ảnh mới.
- **Mẫu số thống nhất:** Toàn bộ tỷ lệ diện tích trong báo cáo tính trên $|\Omega \setminus U_{\text{guard}}|$ (`non_ui_guard`, trung bình `943,353 px/ảnh`), đảm bảo `ui_error_px = 0` trên `40/40` slot cho mọi biến thể và mọi ablation.
- **Xác minh checkpoint khóa (SHA-256 trước khi chạy):**
  - `M2F_ADE`: `facebook/mask2former-swin-large-ade-semantic@aa25c92404a4` (`model.safetensors`, SHA-256 `b143c144341c15b4...`, Apache-2.0 / MIT weights).
  - `OF_ADE`: `shi-labs/oneformer_ade20k_swin_large@4a5bac8e64f8` (`pytorch_model.bin`, SHA-256 `c0b2fe11dfecee6f...`, MIT license) + `ade20k_panoptic.json`.
  - Cả 4 cấu hình tiền xử lý (`M2F_384sq`, `M2F_640ap`, `OF_384sq`, `OF_640ap`) đạt **`official_argmax_parity = True`**.
- **Bài học xác minh FP32 tất định (từ smoke `522355` → `522357`):**
  - Ở smoke lần 1 (`522355`), do Round 11.3 bỏ `H3` (không gọi `LockedModels`), PyTorch trên H200 mặc định bật `cudnn.allow_tf32 = True`, gây trôi cosine `~1e-4` và làm lệch `2` nhãn `B3` so với Round 11.2 (`max_du = 0.482`).
  - Sau khi khóa cứng 5 dòng IEEE FP32 tất định khớp core `LockedModels` (`allow_tf32 = False`, `cudnn.benchmark = False`, `cudnn.deterministic = True`, `use_deterministic_algorithms(True, warn_only=True)`), toàn bộ cache TF32 bị xóa bỏ và kiểm chứng lại trên đủ 40 slot (`522359`):
    - **Parity `H0` với core Stage 2 & Round 11.0:** **`40/40` slot khớp bit-exact `K/L/R`**, **`max_du = 0.00e+00`**, **`fresh_p2_cos_max_diff = 5.96e-08`**.
    - **Parity `S0/S1/S2/S5/S6` với Round 11.2 (`200` cặp trong [`parity-verification.csv`](parity-verification.csv)):**
      - `S0 → H0_Guard`, `S1 → H1`, `S2 → H2` (`120/120` cặp): **`0` sai khác nhãn, `max_du = 0.000000`, `|ΔC_post| = 0.000000`**.
      - `S5 → H5` (`40/40` cặp): **`0` sai khác nhãn `B3/B2`, `0` sai khác điểm R11.2, `|ΔC_post| = 0.000000`** trên đủ `40/40` slot (`max_du <= 0.0056`).
      - `S6 → H6` (`39/40` cặp khớp nhãn tuyệt đối; chỉ duy nhất **1 vùng** trên `D08` bị lệch nhãn `B3` và `1` điểm R11.2 do sai số dấu phẩy động biên `p ≈ 0.7000` trong `OneFormer` dưới `warn_only=True`, `|ΔC_post| = 0.34 pp`).

---

## 2. Kết quả Ma trận Chính `S0–S8` (Chế độ CRN, `n = 40`)

Bảng dưới tổng hợp toàn bộ ma trận chính `S0–S8` (nguồn: [`summary-metrics.csv`](summary-metrics.csv) và [`per-slot-metrics.csv`](per-slot-metrics.csv)). Mọi biến thể dùng chung `U_guard`, `tau_add = tau_guard = 0.70` và hạt giống CRN theo `mask_sha256`.

| Variant | Cấu hình | `C_pre` Mean (%) | `C_post_B3` Pooled / Macro Mean ± SD (`95% CI`) | Median (%) | `L` (%) | `R` (%) (`Sky/Road/SW`) | `K→L` / `K→R` (%) | `K_unseg` (%) | `T1` / `PV` Ret. (%) | Shadow-Edge / Paired-Sh (%) | `XAI_ret(M_add)` (%) | `M_guard` (%) |
|---|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **S0** | `H0_Guard` baseline | 50.23 | **44.54%** / `44.54 ± 17.26` `[39.28, 49.72]` | 46.67 | 23.00 | 21.54 (`15.99 / 6.05 / 0.40`) | `0.00 / 0.00` | 33.42 | `100.00 / 100.00` | `27.95 / 67.00` | NA | 0.00 |
| **S1** | `H1` compound fix | 51.97 | **46.06%** / `46.06 ± 16.80` `[40.84, 51.32]` | 49.19 | 24.52 | 21.54 (`15.99 / 6.05 / 0.40`) | `1.53 / 0.00` | 33.42 | `100.00 / 100.00` | `29.00 / 67.00` | NA | 0.00 |
| **S2** | `H1 + H2a + H2b` (`H2`) | 52.79 | **47.17%** / `47.17 ± 17.42` `[41.74, 52.37]` | 50.08 | 24.73 | 22.45 (`15.99 / 6.96 / 0.40`) | `1.74 / 0.91` | 34.29 | `83.35 / 100.00` | `29.54 / 67.00` | NA | 0.00 |
| **S3** | **`H1 + M2F-ADE` (no H2)** | 66.01 | **56.29%** / `56.29 ± 17.29` `[50.92, 61.68]` | 59.84 | 33.95 | 22.35 (`16.22 / 6.33 / 0.69`) | `10.97 / 0.82` | 17.69 | **`100.00 / 100.00`** | `39.97 / 66.83` | 75.48 | **1.69** |
| **S4** | **`H1 + OneF-ADE` (no H2)** | 63.98 | **56.80%** / `56.80 ± 18.18` `[51.17, 62.44]` | 59.28 | 34.19 | 22.61 (`16.12 / 6.66 / 0.73`) | `11.22 / 1.07` | 20.79 | **`100.00 / 100.00`** | `41.09 / 73.66` | **82.51** | 0.61 |
| **S7** | `H1 + H2a + M2F-ADE` | 66.63 | **56.96%** / `56.96 ± 17.83` `[51.42, 62.35]` | 60.21 | 34.53 | 22.43 (`16.22 / 6.42 / 0.69`) | `11.56 / 0.90` | 18.08 | `94.89 / 100.00` | `40.19 / 66.83` | 76.20 | 1.69 |
| **S8** | `H1 + H2a + OneF-ADE` | 64.58 | **57.57%** / `57.57 ± 18.57` `[51.86, 63.24]` | 60.50 | 34.88 | 22.69 (`16.12 / 6.74 / 0.73`) | `11.90 / 1.16` | 21.21 | `94.99 / 100.00` | `41.18 / 73.66` | 83.99 | 0.61 |
| **S5** | `H1 + H2a + H2b + M2F` | 67.29 | **57.91%** / `57.91 ± 18.16` `[52.38, 63.39]` | 60.46 | 34.66 | 23.25 (`16.22 / 7.24 / 0.70`) | `11.68 / 1.72` | 18.11 | `80.41 / 100.00` | `40.55 / 66.83` | 76.17 | 1.69 |
| **S6** | `H1 + H2a + H2b + OneF` | 65.24 | **58.05%** / `58.05 ± 18.63` `[52.18, 63.64]` | 61.03 | 34.49 | 23.56 (`16.12 / 7.61 / 0.73`) | `11.51 / 2.03` | 21.24 | `80.59 / 100.00` | `41.62 / 66.99` | 84.06 | 0.61 |

![Figure 1 — Coverage Funnel & L/R Decomposition](figures/fig01_s0_s8_coverage_funnel.png)

### Phân rã theo Condition (`A/B/C/D`) và nhóm `Tail / Medium` (`C_post_B3` và `R`)

| Nhóm (`n`) | `S0` (`R`) | `S1` (`R`) | `S2` (`R`) | `S3` (`R`) | `S4` (`R`) | `S7` (`R`) | `S8` (`R`) | `S5` (`R`) | `S6` (`R`) | Ghi chú cơ chế |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Cond A — Overcast (10)** | 43.39 (20.09) | 43.69 (20.09) | 44.26 (20.09) | **52.64** (20.39) | 49.39 (20.17) | 53.07 (20.39) | 49.82 (20.17) | 53.23 (20.39) | 49.98 (20.17) | `S3 > S4` có ý nghĩa (`Δ = -3.25 pp`, `p_holm = 0.0059`) |
| **Cond B — Light Rain (10)** | 37.63 (17.04) | 40.45 (17.04) | 41.51 (18.11) | 57.00 (17.75) | **63.26** (19.09) | 57.00 (17.75) | 63.26 (19.09) | 58.29 (18.82) | 64.33 (20.17) | `S4 > S3` mạnh (`+6.26 pp`, do `B06, B07, B08`) |
| **Cond C — Twilight (10)** | 46.97 (26.59) | 49.59 (26.59) | 51.71 (28.67) | 59.31 (27.93) | **60.46** (27.99) | 59.31 (27.93) | 60.46 (27.99) | 61.46 (29.97) | 60.71 (30.00) | Tăng mạnh nhất ở building/tree/road `L` |
| **Cond D — Night (10)** | 50.18 (22.42) | 50.51 (22.42) | 51.21 (22.93) | **56.22** (23.31) | 54.11 (23.20) | 58.48 (23.65) | 56.75 (23.54) | 58.66 (23.84) | 57.17 (23.92) | `S3 > S4` có ý nghĩa (`Δ = -2.12 pp`, `p_holm = 0.0293`) |
| **Tail (20)** | 47.52 (25.23) | 49.14 (25.23) | 50.61 (26.56) | **59.82** (26.30) | 59.02 (26.63) | 60.94 (26.47) | 60.35 (26.80) | 62.30 (27.63) | 61.68 (28.06) | Không suy giảm hiệu quả trên lớp đuôi dài |
| **Medium (20)** | 41.56 (17.85) | 42.97 (17.85) | 43.74 (18.33) | 52.77 (18.39) | **54.58** (18.59) | 52.98 (18.39) | 54.80 (18.59) | 53.52 (18.88) | 54.42 (19.07) | Đồng đều trên cả Medium và Tail |

![Figure 8 — Per-Condition Editable Coverage & Shadow Relighting Reach](figures/fig08_per_condition_lr_and_shadow.png)

---

## 3. Trả lời trực diện 12 Câu hỏi Nghiên cứu (`Q1–Q12`)

### Q1 & Q2 — Đóng góp thực sự của từng thành phần (`Dense` vs `H2a` vs `H2b`) và mức độ cần thiết của `H2`

Nguồn: [`paired-comparisons.csv`](paired-comparisons.csv) (10,000 paired bootstrap CI, 10,000 exact/permutation test, Holm-Bonferroni theo từng họ giả thuyết):

| Họ kiểm định | So sánh | `Δ C_post_B3` Mean (`95% CI`) | Median | `p_perm` / `p_holm` | `d_z` | W / T / L | `Δ R` Inpaint (`p_holm`) | `Δ K_unseg` | `Δ Shadow-Edge` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stage1_rules` | `S1 − S0` (pure H1) | `+1.51 pp` `[+0.07, +3.61]` | `0.00` | `0.128 / 0.128` | `+0.25` | `4/36/0` | `+0.00 pp` (`1.00`) | `0.00 pp` | `+1.05 pp` |
| `stage1_rules` | `S2 − S1` (H2a+H2b) | `+1.12 pp` `[+0.52, +1.93]` | `+0.23` | `0.0001 / 0.0002` | `+0.48` | `31/9/0` | **`+0.91 pp`** (`0.0002`) | `+0.87 pp` | `+0.54 pp` |
| **`dense_without_h2`** | **`S3 − S1` (M2F no H2)** | **`+10.24 pp`** `[+6.63, +14.45]` | **`+3.99`** | **`0.0001 / 0.0002`** | **`+0.80`** | **`39/1/0`** | **`+0.81 pp`** (`0.0002`) | **`-15.73 pp`** | **`+10.97 pp`** |
| **`dense_without_h2`** | **`S4 − S1` (OneF no H2)** | **`+10.75 pp`** `[+6.36, +16.04]` | **`+3.76`** | **`0.0001 / 0.0002`** | **`+0.67`** | **`39/1/0`** | **`+1.07 pp`** (`0.0002`) | **`-12.63 pp`** | **`+12.09 pp`** |
| `h2a_attribution` | `S7 − S3` (pure H2a, M2F) | `+0.67 pp` `[+0.00, +1.75]` | `0.00` | `0.250 / 0.500` | `+0.23` | `3/37/0` | `+0.08 pp` (`1.00`) | `+0.39 pp` | `+0.22 pp` |
| `h2a_attribution` | `S8 − S4` (pure H2a, OneF) | `+0.77 pp` `[+0.00, +2.09]` | `0.00` | `0.250 / 0.500` | `+0.21` | `3/37/0` | `+0.08 pp` (`1.00`) | `+0.42 pp` | `+0.09 pp` |
| `h2b_attribution` | `S5 − S7` (pure H2b, M2F) | `+0.95 pp` `[+0.36, +1.76]` | `+0.19` | `0.0005 / 0.0010` | `+0.41` | `32/6/2` | **`+0.82 pp`** (`0.0002`) | `+0.02 pp` | `+0.36 pp` |
| `h2b_attribution` | `S6 − S8` (pure H2b, OneF) | `+0.47 pp` `[-0.87, +1.56]` | `+0.18` | `0.504 / 0.504` | `+0.12` | `34/5/1` | **`+0.87 pp`** (`0.0002`) | `+0.03 pp` | `+0.44 pp` |
| `backbone_comparison` | `S4 − S3` (OF − M2F, no H2) | `+0.51 pp` `[-1.58, +2.87]` | **`-0.52`** | `0.671 / 1.000` | `+0.07` | **`10/1/29`** | `+0.26 pp` (`1.00`) | **`+3.10 pp`** | `+1.11 pp` |
| `backbone_comparison` | `S8 − S7` (OF − M2F, +H2a) | `+0.61 pp` `[-1.43, +2.93]` | `-0.52` | `0.604 / 1.000` | `+0.09` | `10/1/29` | `+0.26 pp` (`1.00`) | `+3.13 pp` | `+0.99 pp` |
| `backbone_comparison` | `S6 − S5` (OF − M2F, +H2a+b) | `+0.14 pp` `[-1.63, +2.09]` | `-0.47` | `0.890 / 1.000` | `+0.02` | `10/1/29` | `+0.31 pp` (`1.00`) | `+3.13 pp` | `+1.06 pp` |

![Figure 2 — Component Attribution](figures/fig02_h2_component_attribution.png)

- **Kết luận Q1 & Q2:**
  1. **Dense fallback thuần (`S3`, `S4`) đóng góp gần như toàn bộ lợi ích** (`+10.24 / +10.75 pp` tổng, `+10.97 / +12.09 pp` shadow-edge, `39/40` slot cải thiện, giữ `100%` Stage 1 `T1` & `PV`).
  2. **`H2b` không xứng đáng giữ lại:** Dù giúp giảm số mảnh vụn `t1_marking_cc_count` (`-508.2` CC/ảnh) và thêm `+0.82–0.87 pp` `R`, cái giá phải trả là quá đắt: hạ `orig_T1_retained` xuống `80.4–80.6%` và **gây trực tiếp 6/7 ca rò rỉ nhạy cảm vào Inpaint (`K→R`)** gồm toàn bộ 3 điểm sàn/tủ bảo tàng `B03#4,#5,#6`, vạch vàng lề đường `B06#1`, vạch đỗ xe `B07#4`, và viền xanh-trắng F1 `D02#3`.
  3. **`H2a` thuần cũng không cần giữ:** Chỉ tác động 3/40 slot (`p_holm = 0.50`), không tạo khác biệt trên `R` (`+0.08 pp`, `p_holm = 1.00`), nhưng giảm `T1` bảo toàn còn `94.9%` và thêm 1 điểm rò rỉ ở R11.2 (`B02`).
  4. **Kiểm tra độ nhạy loại trừ (`No_B03`, `No_B06`, `No_B07`, `No_B08`, `No_B06_B07_B08`, `No_B02_C03`):** Hiệu ứng của `S3 − S1` (`+7.61` đến `+10.50 pp`) và `S4 − S1` (`+6.89` đến `+11.10 pp`) **đều giữ `p_holm = 0.0002`** trên tất cả 6 tập loại trừ. Riêng so sánh `S4 − S3` rất nhạy với cụm `B06/B07/B08`: từ `+0.51 pp` trên All 40 đảo chiều thành **`-0.73 pp`** (`p_holm = 0.98`) khi bỏ `{B06, B07, B08}`. *(Lưu ý khoa học: `p > 0.05` trên `S4 − S3` không chứng minh hai backbone tương đương — bằng chứng thực tế cho thấy `S3` thắng `29/40` slot và thắng có ý nghĩa ở Cond A `-3.25 pp` và Cond D `-2.12 pp`, trong khi `S4` thắng đậm ở Cond B `+6.26 pp`!)*

---

### Q3 & Q4 — Kiểm toán An toàn Mù 480 Điểm (Loại trừ nhau, Horvitz-Thompson) & So sánh Đa kiểm toán

**Thiết kế chống sai lệch:** 480 điểm (`12 điểm/slot × 40 slot`) được lấy mẫu tất định trên **6 tầng loại trừ nhau đôi một** (`S_A1` H2b-only, `S_A2` H2a-only, `S_B` Dense-open đồng thuận, `S_C` Bất đồng M2F vs OneF, `S_D` K-gần-biên/đối tượng nhạy cảm, `S_E` phần nền còn lại) với trọng số Horvitz-Thompson chính xác $w_j = |S_k| / n_k$ ($\sum_j w_j = |\Omega \setminus U_{\text{guard}}|$). Toàn bộ 480 nhãn được chấm mù trực tiếp từ `blinded_audit/{sid}_blinded.jpg` (1:1 `192×192`, ẩn hoàn toàn tên biến thể, tầng, mask và confidence) trước khi mở `blinded-audit-points-meta.csv`.
> **Ghi chú trung thực về nhãn:** Nhãn kiểm toán có `annotator_type = agent_qualitative_visual_annotation_not_human_ground_truth` — đây là kiểm toán định tính mù của agent để phát hiện cơ chế rò rỉ, **không phải** ground truth độc lập của con người hay mIoU tiêu chuẩn.

**Phân bố 480 điểm mù đã chấm:** `road_asphalt` 111 (23.1%), `tree_vegetation` 73 (15.2%), `sky_cloud` 57 (11.9%), `building_house_storefront` 53 (11.0%), `sign_text_marking_geo` 46 (9.6%), `vehicle_person` 43 (9.0%), `mountain_rock_soil` 25 (5.2%), `sidewalk_pavement` 25 (5.2%), `grass_field` 16 (3.3%), `other_ambiguous` 12 (2.5%), `wall_fence` 10 (2.1%), `indoor_surface` 9 (1.9%).

#### Bảng An toàn Horvitz-Thompson trên 3 bộ kiểm toán độc lập (`All 40`)

Nguồn: [`safety-audit-r11-3-480pt.csv`](safety-audit-r11-3-480pt.csv), [`safety-audit-r11-2-320pt.csv`](safety-audit-r11-2-320pt.csv), [`safety-audit-r11-1-480pt.csv`](safety-audit-r11-1-480pt.csv).

| Variant | R11.3 Mở (`L / R`) | R11.3 Rò rỉ (`L / R`) | R11.3 `Leak_precision` All (`L` / `R`) | R11.3 `Leak_recall` vs All Sens (`L` / `R`) | R11.3 `TrueEdP` (%) | R11.2 320pt `LP` / `LR` (`n`) | R11.1 480pt `LP` / `LR` (`n`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **S1** | `6` (`6 / 0`) | **`0`** (`0 / 0`) | **`0.00%`** (`0.00% / NA`) | **`0.00%`** (`0.00% / 0.00%`) | 100.00 | `0.00% / 0.00%` (`0/3`) | `NA / 0.00%` (`0/0`) |
| **S2** | `48` (`18 / 30`) | `6` (`0 / 6`) | `0.72%` (`0.00% / 2.11%`) | `0.14%` (`0.00% / 0.14%`) | 99.28 | `3.72% / 1.82%` (`3/22`) | `NA / 0.00%` (`0/0`) |
| **S3** (`H1+M2F`) | `174` (`148 / 26`) | `19` (`18 / 1`) | `6.71%` (`6.73% / 6.42%`) | `5.52%` (`5.18% / 0.35%`) | 91.89 | `3.33% / 8.74%` (`5/69`) | **`2.28% / 4.69%`** (`11/150`) |
| **S4** (`H1+OneF`) | `162` (`132 / 30`) | `17` (`16 / 1`) | `6.35%` (`6.92% / 0.43%`) | `5.90%` (`5.87% / 0.04%`) | 93.43 | **`0.28% / 0.69%`** (`1/58`) | `4.83% / 9.62%` (`16/142`) |
| **S7** (`+H2a M2F`) | `180` (`152 / 28`) | `19` (`18 / 1`) | `6.38%` (`6.44% / 5.71%`) | `5.52%` (`5.18% / 0.35%`) | 92.29 | `3.46% / 9.81%` (`6/77`) | `2.28% / 4.69%` (`11/150`) |
| **S8** (`+H2a OneF`) | `168` (`136 / 32`) | `17` (`16 / 1`) | `6.03%` (`6.59% / 0.40%`) | `5.90%` (`5.87% / 0.04%`) | 93.76 | `0.65% / 1.76%` (`2/66`) | `4.79% / 9.62%` (`16/143`) |
| **S5** (`+H2 M2F`) | `225` (`169 / 56`) | `25` (`18 / 7`) | `6.04%` (`6.33% / 4.08%`) | `5.66%` (`5.18% / 0.48%`) | 92.38 | `3.40% / 10.56%` (`8/93`) | `2.28% / 4.69%` (`11/151`) |
| **S6** (`+H2 OneF`) | `206` (`148 / 58`) | `23` (`16 / 7`) | `6.07%` (`6.83% / 1.25%`) | `6.04%` (`5.87% / 0.17%`) | 93.73 | `0.85% / 2.52%` (`4/81`) | `4.79% / 9.62%` (`16/144`) |
| **`S3_cons`** *(Abl. A)* | `119` (`93 / 26`) | **`9`** (`8 / 1`) | `6.48%` (`6.48% / 6.42%`) | `4.99%` (`4.64% / 0.35%`) | 92.85 | `2.76% / 6.54%` (`3/54`) | **`2.15% / 4.10%`** (`3/95`) |
| **`S4_cons`** *(Abl. A)* | `105` (`75 / 30`) | **`7`** (`6 / 1`) | **`5.83%`** (`6.39% / 0.43%`) | `5.05%` (`5.02% / 0.04%`) | **94.17** | **`0.30% / 0.69%`** (`1/47`) | `4.86% / 8.78%` (`5/82`) |
| **`S3_Gdiag`** *(Abl. E)* | `114` (`87 / 27`) | **`7`** (`6 / 1`) | `5.72%` (`5.81% / 4.71%`) | `4.91%` (`4.57% / 0.35%`) | 93.71 | `2.70% / 6.54%` (`3/54`) | `2.16% / 4.10%` (`3/94`) |
| **`S4_Gdiag`** *(Abl. E)* | `94` (`71 / 23`) | **`4`** (`4 / 0`) | `6.13%` (`6.54% / `**`0.00%`**) | `4.96%` (`4.96% / `**`0.00%`**) | 93.87 | **`0.31% / 0.69%`** (`1/45`) | `4.71% / 8.30%` (`4/77`) |

![Figure 3 — Safety vs Coverage Pareto & Cross-Audit Stability](figures/fig03_safety_coverage_pareto.png)

- **Giải thích trực diện mâu thuẫn R11.2 vs R11.1 (Q4):**
  - Trong R11.2 (320 điểm ưu tiên vùng bất đồng `H4/H5/H6`), `S3` bị lộ rõ các ca **tượng Nhân Sư `C08#4,#5`**, **xe tuk-tuk `C10#5,#6`**, và xe/vạch ở `B02`, khiến `S3` có `LR = 8.74%` so với `0.69%` của `S4`.
  - Trong R11.1 (480 điểm thuần vùng unsegmented ban đầu), `S4` mở mạnh trên các phố đô thị dày biển hiệu (`B06`, `B07`, `D04`), khiến `S4` có `LR = 9.62%` so với `4.69%` của `S3`.
  - Khi đánh giá trên **bộ R11.3 480 điểm cân bằng và loại trừ nhau**, hai sai số này triệt tiêu nhau ở mức tổng (`S3`: `LP=6.71%, LR=5.52%` vs `S4`: `LP=6.35%, LR=5.90%`), nhưng tách biệt rõ ở **mức độ rủi ro theo quyền**: trên `No_B06_B07_B08`, `S3` giảm mạnh xuống `LP = 2.59%, R:0` còn `S4` là `3.85%, R:1`; ngược lại trên `All 40`, **`S4` vượt trội rõ ở độ an toàn Inpaint (`LP_R = 0.43%` vs `6.42%`)** và giảm xuống **`0` điểm `R` leak** với `G_diag`.

---

### Q5 — Tách biến nhiễu Backbone vs Tiền xử lý (`Ablation D`, 2×2) & Đối chứng Coverage-Matched Thực (`Ablation C`)

![Figure 4 — 2x2 Preprocessing Factorial & True Coverage-Matched](figures/fig04_backbone_and_preprocessing_2x2.png)

#### Ablation D — Thực nghiệm 2×2 `{M2F-ADE, OneF-ADE} × {384×384 vuông, 640×1484 giữ tỷ lệ}` (trên nền `H1`)

Nguồn: [`ablation-d-preprocessing-2x2.csv`](ablation-d-preprocessing-2x2.csv) & 3 bảng `safety-audit`.

| Cấu hình 2×2 | Input Tensor | `s/img` (VRAM) | `C_pre` (%) | `C_post_B3` (%) | `M_add` (%) | `M_guard` (%) | `XAI_ret` (%) | R11.3 `LP` / `LR` (`L, R`) | R11.2 `LP` | R11.1 `LP` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D_M2F_384sq` (`S3` official) | `1×3×384×384` | `0.91s` (`5.79 GB`) | 66.01 | 56.29 | 14.06 | 1.69 | 75.48 | `6.71% / 5.52%` (`L:18, R:1`) | `3.33%` | `2.28%` |
| `D_M2F_640ap` (M2F matched) | `1×3×640×1504` | `1.45s` (`6.95 GB`) | 65.95 | **58.95** | 13.99 | **2.06** | **86.44** | `5.01% / 5.42%` (`L:15, `**`R:6`**) | `4.41%` | `4.58%` |
| **`D_OF_384sq` (OneF matched)** | `1×3×384×384` | **`0.88s`** (**`5.59 GB`**) | 63.29 | 55.50 | 11.34 | 0.95 | 84.13 | **`1.17% / 0.82%`** (`L:7, R:2`) | `2.65%` | **`1.93%`** |
| `D_OF_640ap` (`S4` official) | `1×3×640×1484` | `1.31s` (`6.45 GB`) | 63.98 | 56.80 | 12.02 | 0.61 | 82.51 | `6.35% / 5.90%` (`L:16, R:1`) | **`0.28%`** | `4.83%` |

- **Phát hiện đột phá của Ablation D:**
  1. **Tiền xử lý ảnh hưởng mạnh đến cả độ phủ lẫn an toàn:** Ở cùng độ phân giải `640ap`, `M2F` tăng vọt lên `58.95%` (`+2.66 pp` so với `384sq`) và giữ `M_guard = 2.06%`, nhưng số điểm nhạy cảm lọt vào **`R` tăng gấp 6 lần (`1 → 6`: `B06#2,#3, B07#1, C01#7, C08#4,#5`)** và lộ thêm người đi bộ `D04#5` + xe bán tải `D06#6`!
  2. **Cùng độ phân giải `384×384`**, `OneFormer` (`D_OF_384sq`) thận trọng hơn hẳn trên các cảnh phố phức tạp (`B06, B07, D04`), cắt giảm trọng số rò rỉ xuống mức thấp nhất toàn bộ nghiên cứu (**`LP = 1.17%`, `LR = 0.82%`** trên R11.3, **`0.92% / 0.51%`** trên `No_B06_B07_B08`, **`1.93%`** trên R11.1) trong khi chỉ kém `S4` `-1.30 pp` diện tích (`55.50%`) và chạy nhanh nhất (`0.88 s/img`, `5.59 GB`). *(Ghi nhận là phát hiện thăm dò giá trị cao từ Ablation D — cần kiểm chứng hậu kiểm riêng nếu cân nhắc dùng input `384×384` không chuẩn của OneFormer ở Round 11.4).*

#### Ablation C — Đối chứng Coverage-Matched Khả thi Thực sau CC Filtering (`min_new_cc_pixels = 64`)

Nguồn: [`ablation-c-coverage-matched.csv`](ablation-c-coverage-matched.csv) (target từng slot = `min(acc70_M2F, acc70_OF)` sau lọc CC, tìm nhị phân `tau_add` 24 bước, cố định `tau_guard = 0.70`, chạy lại đủ Stage 2 XAI):

- **Khớp ngân sách thực tế:** Sai số tương đối trung bình `|res|` chỉ còn **`0.98%`** (M2F) và **`0.16–0.17%`** (OneF) — khắc phục hoàn toàn sai số cố hữu của đối chứng Round 11.2!
- **Kết quả khi khóa cùng ngân sách `M_add`:**
  - Cặp không H2 (`S3_vs_S4_noH2`): Ở cùng Pre-XAI (`~63.4%`), **`OneF (S4)` đạt Post-XAI B3 cao hơn (`56.5%` vs `55.7%`) và `Leak_precision` thấp hơn (`6.30%` vs `7.50%`, `R:1` vs `R:2`)** trên R11.3 (và `0.28%` vs `4.35%` trên R11.2), trong khi `M2F` vẫn thấp hơn trên R11.1 (`1.55%` vs `5.33%`).
  - Cặp có H2 (`S5_vs_S6_withH2`): Tương tự — `OneF` đạt Post-XAI cao hơn (`57.7%` vs `57.2%`) và `LeakP` thấp hơn (`6.00%` vs `6.64%`), nhưng cả hai đều bị ô nhiễm `7–8` điểm rò rỉ `R` do `H2b`.

---

### Q6 — Ảnh hưởng của Chính sách Thiếu Bằng chứng (Ablation A) & Độ nhạy Tách ngưỡng `tau_add` / `tau_guard` (Ablation B)

![Figure 5 — Ablation B Decoupled Tau Sensitivity](figures/fig05_decoupled_tau_sensitivity.png)

- **Ablation A — Khóa `K` cho vùng dense mới thiếu `u_b3` ([`ablation-a-missing-evidence.csv`](ablation-a-missing-evidence.csv)):**
  - `100%` vùng dense mới thiếu `u_b3` là do **`too_small`** (`18.3–21.3` vùng/ảnh, trung vị diện tích `217–226 px`, lớn nhất `2,448–2,522 px`), **`0.00` ca `insufficient_controls`**.
  - Áp dụng chính sách bảo thủ (`missing u -> K` riêng cho vùng dense thêm mới) chỉ mất **`-0.94 pp` (`S3/S5/S7`)** đến **`-1.03 pp` (`S4/S6/S8`)**, nhưng cắt hơn một nửa số điểm rò rỉ nhạy cảm (`S3: 19 → 9`, `S4: 17 → 7`; trên R11.1: `S3: 11 → 3`, `S4: 16 → 5`), khóa sạch 10 ca rò rỉ mảnh nhỏ gồm `A03#10` hải đăng, `B02#6` cản xe, `B06#2` mũi tên điều hướng, `C01#7,#9` cột đèn, `C08#4,#5` viền đầu tượng Nhân Sư, `D02#10` cột đèn, `D06#2,#3` mũi tên điều hướng, `D08#2,#9` vạch vàng & xe van!
- **Ablation B — Tách `tau_add` và `tau_guard` OFAT trên `S3` và `S4` ([`ablation-b-decoupled-tau.csv`](ablation-b-decoupled-tau.csv)):**
  - **Quét `tau_add ∈ {0.50, 0.70, 0.90}` (giữ `tau_guard = 0.70`):**
    - Hạ `tau_add = 0.50` trên `S3` làm `Leak_precision` bùng nổ từ `6.71% → 14.02%` (`LP_R` vọt **`48.40%`**, `7` rò rỉ `R`!) — **quá nguy hiểm**.
    - Tăng `tau_add = 0.90` trên `S3` kéo `LP` xuống **`2.20%` (`LR = 1.30%`)** nhưng chỉ còn `C_post = 54.95%` (`M_add = 10.74%`); trên `S4` giảm diện tích mạnh hơn (`56.80% → 52.92%`, `-3.88 pp`) và xóa sạch `R` leak (`1 → 0`), nhưng `LP` tổng không đổi (`6.44%`).
    - **`tau_add = 0.70`** giữ cân bằng tốt nhất giữa độ phủ và rủi ro (khi đi kèm Ablation A).
  - **Quét `tau_guard ∈ {0.50, 0.70, 0.90}` (giữ `tau_add = 0.70`):**
    - Hạ `tau_guard = 0.50` tăng diện tích hàng rào `M_guard` từ `1.69% → 2.06%` (`S3`, khóa thêm `2` điểm nhạy cảm thực!) và `0.61% → 0.96%` (`S4`), trong khi chi phí diện tích gần bằng 0 (`S3`: `+0.53 pp` do chia lại vùng XAI, `S4`: `-0.52 pp`). Tăng `tau_guard = 0.90` làm mỏng hàng rào (`1.29%` / `0.36%`) mà không có thêm lợi ích. Do đó **`tau_guard = 0.50` hoặc `0.70`** là vùng an toàn.

---

### Q7 — Hàng rào Bảo vệ Địa lý Tổng quát `G_diag` & Rò rỉ Mũi tên Điều hướng / Sơn Mặt đường (Ablation E)

![Figure 6 — Ablation A Missing-Evidence & Ablation E General Guard](figures/fig06_missing_evidence_and_guard.png)

- **Đo lường rò rỉ proxy mũi tên điều hướng trắng (`nav_white`) & sơn màu (`colored_paint`) trên 40 slot:**
  - `S0/S1`: chỉ `79 px` `nav_R` (`3` slot) và `1,728 px` `col_R` (`5` slot).
  - Khi thêm Dense (`S3/S4`): do Stage 1 bỏ lỗ quanh các mũi tên trắng Google Street View trên mặt đường (`D08`, `B05`, `B06`, `D06`), cả hai backbone đều lấp kín chúng thành `road`, làm `nav_white_open_R_px` tăng vọt lên **`1,101 px` (`S3`, 6 slot)** và **`2,942 px` (`S4`, 8 slot)**; `colored_paint_open_R_px` lên **`2,699 px` (`S3`)** và **`2,072 px` (`S4`)**.
- **Hiệu quả của `G_diag` (`tau_guard=0.50` + Conservative Missing-Ev + `build_road_paint_nav_guard`, [`ablation-e-geographic-guard.csv`](ablation-e-geographic-guard.csv)):**
  - Hoàn toàn theo quy tắc quang trắc tổng quát (`Y >= 0.76, sat <= 0.14` trên nửa dưới đường cho mũi tên/vạch trắng; `sat >= 0.30` cho sơn vàng/xanh/đỏ, **0 hardcode tọa độ hay tên slot**), trung bình chỉ khóa thêm `~2,053 px/ảnh` (`~0.22%` ảnh).
  - **Xóa 100% `nav_white_open_R_px` (`→ 0`) và `colored_paint_open_R_px` (`→ 0`)** trên tất cả `S3/S4/S7/S8`!
  - Trên **`S4_Gdiag`**: `C_post_B3 = 55.33%` (chỉ giảm `-1.48 pp` so với `S4`, vẫn `+10.79 pp` so với `S0`), tổng số điểm nhạy cảm rò rỉ giảm **76% (`17 → 4`)** và **rò rỉ Inpaint `K→R` về đúng `0` (`0/480`, `LP_R = 0.00%`)**! 4 điểm còn sót lại đều là `L`-only (không inpaint): `B06#10` (mép băng-rôn tối màu cạnh chữ), `C10#9` (máy bán hàng đỏ trong bóng râm), `D04#7` (biển hiệu lấp sau tán lá), `D04#10` (cột đèn mảnh trước tường).
  - Trên **`S3_Gdiag`**: `C_post_B3 = 55.93%` (`-0.36 pp` so với `S3`), điểm rò rỉ giảm **63% (`19 → 7`)**, chỉ còn 1 điểm `K→R` (`B06#3`, vạch vàng lề đường nằm sát biên mặt đường nên vượt ngoài cửa sổ `road_paint` nhỏ).

---

### Q8 — Cơ chế XAI Stage 2 & Độ nhạy Hạt giống Area-Control (`CRN` vs `R11.2 Parity`)

![Figure 7 — Stage 2 XAI Rejection by Class & CRN vs Parity Seed Sensitivity](figures/fig07_xai_rejection_and_crn_parity.png)

- **Stage 2 XAI thực sự đang làm việc đúng vai trò bảo vệ (`per-region-xai.csv`):**
  - Tỷ lệ bị Stage 2 B3 bác bỏ (`u > 1 -> keep`) trên vùng dense thêm mới đủ diện tích (`valid u`) đạt **28.0% / 15.7%** trên `building`, **33.5% / 8.8%** trên `tree`, **39.8% / 34.6%** trên `sidewalk`, và **31.3% / 30.6%** trên `sky` (`S3` / `S4`). Điều này xác nhận Stage 2 không hề "thả lỏng" vùng dense mới — trái lại, nó tự động khóa lại các mảng kiến trúc/vỉa hè mang dấu hiệu địa lý cao (như tường gạch/biển hiệu `B06` ở `S3` và chung cư cao tầng `D01` ở `S4`).
- **Độ nhạy hạt giống `region_id` (`CRN − R11.2 Parity`, [`crn-vs-parity.csv`](crn-vs-parity.csv)):**
  - Khi giữ nguyên 100% mask pixel nhưng đổi hạt giống `area-control` từ `region_id` chứa tên variant sang `mask_sha256` (CRN):
    - **`S5` (M2F):** `mean Δ = -0.069 pp`, **`SD = 3.410 pp`**, biên độ `[-10.48, +8.54] pp`, **`23/40` slot thay đổi**, tổng **`38` vùng bị lật nhãn `K/L/R`**.
    - **`S6` (OneF):** `mean Δ = +0.263 pp`, **`SD = 3.243 pp`**, biên độ `[-6.01, +16.59] pp`, **`20/40` slot thay đổi**, tổng **`30` vùng bị lật nhãn `K/L/R`**.
  - **Ý nghĩa phương pháp luận:** Nhiễu ngẫu nhiên từ 8 vị trí `area-control` của 1 seed đơn lẻ (`SD ≈ 3.3 pp/slot`) không làm lệch kỳ vọng tổng thể nhưng đủ lớn để làm nhiễu hoàn toàn các phép so sánh từng slot hay giữa hai cấu hình gần nhau (`S4 − S3 = +0.51 pp`). Vì vậy **CRN theo `(source_id, mask_sha256)` là tiêu chuẩn bắt buộc** từ Round 11.3 trở đi.

---

### Q9 — Bằng chứng Trực quan 1:1 (Tất cả 40/40 slot trong [`visual-review.csv`](visual-review.csv))

Các ảnh crop 1:1 gốc (`Cyan/Green = Mở mới L/R`, `Orange = XAI khóa K_xai`, `Red = Dense M_guard`) minh họa trực quan toàn bộ cơ chế trên:

- **`B06` (Phố cổ có biển hiệu dọc `TELESPORT` & chữ `PUB RESTO`):** `S4` dùng `M_guard` (đỏ) khóa chính xác biển hiệu dọc `TELESPORT` và xe đỗ để mở mặt tiền gỗ vào `L` (`Cyan`), trong khi `S3` bỏ sót biển hiệu nên XAI khóa cả mảng tường (`Orange`). Bỏ `H2b` loại bỏ ngay rò rỉ vạch vàng `B06#1 (R)`.
  ![B06 1:1 Comparison](highlights/B06_crop_1to1.jpg)
- **`B03` (Bảo tàng trong nhà — ca OOD khắc nghiệt nhất):** Cả `S3` và `S4` (không có `H2b`) khóa kín `100%` sàn đá và tủ trưng bày trong nhà (`0` mở sai!), chứng minh toàn bộ 3 ca rò rỉ `B03#4,#5,#6 (R)` ở `S2/S5/S6` xuất phát duy nhất từ `H2b`.
  ![B03 1:1 Comparison](highlights/B03_crop_1to1.jpg)
- **`A08` (Vạch qua đường & bãi xe):** Cả `S3` và `S4` bọc đỏ (`M_guard`) chính xác hàng ô tô đỗ, giữ nguyên vạch sang đường nhờ bỏ `H2b`, và mở tán cây vào `L`.
  ![A08 1:1 Comparison](highlights/A08_crop_1to1.jpg)
- **`D02` (Đường đua Yas Marina F1):** Bỏ `H2b` bảo vệ nguyên vẹn viền xanh-trắng đường đua F1; `S3` bọc đỏ (`M_guard`) mái cầu Yas Hotel đặc trưng UAE.
  ![D02 1:1 Comparison](highlights/D02_crop_1to1.jpg)
- **`D08` (Phố cổ & mũi tên điều hướng Google Street View):** Minh chứng rõ cơ chế cả `S3` và `S4` lấp 2 lỗ mũi tên trắng dưới đường thành `road` — và đây chính là lỗi được `G_diag` (Ablation E) xóa sạch `100%` trên toàn tập.
  ![D08 1:1 Comparison](highlights/D08_crop_1to1.jpg)
- **`D01` (Đô thị mật độ cao với hàng xe máy đỗ):** `S4` bọc đỏ (`M_guard`) sạch sẽ dãy xe máy và nóc xe; Stage 2 XAI khóa tòa nhà cao tầng đặc trưng địa lý.
  ![D01 1:1 Comparison](highlights/D01_crop_1to1.jpg)

---

### Q10 — Chi phí Tính toán Độc lập & Dự phóng Train-Pool Chính thức (`1,323` nguồn)

Nguồn: [`gpu-accounting.csv`](gpu-accounting.csv) & [`reproducibility.json`](reproducibility.json).

![Figure 9 — Standalone Marginal Compute Cost & Train-Pool Projection](figures/fig09_compute_cost_and_trainpool.png)

| JobID Slurm | Giai đoạn | Tài nguyên | Trạng thái | Wall Time | MIG-18GB GPU-h | Peak VRAM | Ghi chú |
|---|---|---|---|---:|---:|---:|---|
| `522353` | `prep_and_sync_models` | CPU-only | `COMPLETED` | `00:00:18` | `0.0000` | `0.00 GB` | Tải & xác minh SHA-256 `M2F_ADE` + `OF_ADE` vào `/tmp` |
| `522354` | `smoke` (lần 1) | `gpu:1g.18gb:1` | `FAILED (1:0)` | `00:00:05` | `0.0014` | `0.00 GB` | Lỗi import `geocera.artifacts.blobs` (đã sửa) |
| `522355` | `smoke` (lần 2, TF32 diag) | `gpu:1g.18gb:1` | `COMPLETED` | `00:07:57` | `0.1325` | `5.12 GB` | Phát hiện lỗi mặc định TF32 H200; đã hủy cache TF32 |
| `522357` | `smoke` (lần 3, FP32 locked) | `gpu:1g.18gb:1` | `COMPLETED` | `00:08:46` | `0.1461` | `6.95 GB` | Xác minh `H0 4/4` & `R11.2 20/20` 0 lỗi nhãn; cache 4 slot |
| **`522359`** | **`full_40slots` (`S0–S8` + `A–E`)** | **`gpu:1g.18gb:1`** | **`COMPLETED`** | **`01:01:48`** | **`1.0300`** | **`6.95 GB`** | 40 slot, `31,044` StreetCLIP fwds, `H0 40/40` exact |
| `522356/58/96–99` | Pull/log/cleanup `/tmp` | CPU-only | `5 OK, 1 FAIL` | `00:00:07` | `0.0000` | `0.00 GB` | Đã xác minh SHA-256 & dọn sạch `/tmp/geocera-r11-3-*` |
| **TỔNG GPU** | **Toàn bộ Round 11.3** | **`1g.18gb`** | **4 GPU jobs** | **`01:18:36`** | **`1.3100`** | **`6.95 GB`** | Hoàn toàn trong MIG 18GB, không đụng Phase 6 |

- **Dự phóng chi phí cận biên độc lập cho `1,323` nguồn train-pool chính thức (chạy 1 ứng viên đơn lẻ, không tính chi phí nghiên cứu ma trận):**
  - `S1` (chỉ H1 CPU + 4.3 StreetCLIP fwds/ảnh): `0.41 s/ảnh` → **`0.15` MIG-18GB GPU-hours**.
  - **`S3` / `S3_cons`** (`M2F 384sq` `0.91 s/ảnh` + extra Stage 2 `5.66 s/ảnh` = `6.57 s/ảnh`, peak VRAM `5.79 GB`): **`2.41` MIG-18GB GPU-hours** *(giảm còn `~1.80` GPU-hours nếu bỏ chấm StreetCLIP trên vùng `too_small` bị khóa bởi `cons`)*.
  - **`S4` / `S4_cons`** (`OneF 640ap` `1.31 s/ảnh` + extra Stage 2 `5.31 s/ảnh` = `6.62 s/ảnh`, peak VRAM `6.45 GB`): **`2.43` MIG-18GB GPU-hours** *(giảm còn `~1.73` GPU-hours nếu bỏ chấm `too_small` bị khóa bởi `cons`)*.
  - Cả hai ứng viên đều cực nhẹ (< 2.5 giờ MIG-18GB cho toàn bộ 1,323 nguồn, hoàn toàn khả thi về mặt vận hành).

---

### Q11 — Đính chính Phương pháp luận Round 11.2 (Báo cáo Trung thực)

1. **Đối chứng Coverage-Matched Round 11.2 là chưa đạt chuẩn:** Round 11.2 lấy mục tiêu pixel theo `H4@0.70` *trước* lọc CC `64 px` và chỉ đánh giá trên điểm R11.1 mà không chạy lại Stage 2 XAI. Round 11.3 đã thay bằng **Ablation C khả thi thực sau CC** (`|res| = 0.16–0.98%`) kèm chạy lại đủ Stage 2 XAI.
2. **Hạt giống `region_id` có tên biến thể gây nhiễu `SD ≈ 3.3 pp`:** Round 11.2 dùng `child_seed(root, "area-control", [src_id, rid])` với `rid` chứa tiền tố biến thể (`h5_`, `h6_`), khiến các mask giống hệt nhau bị nhận tập control khác nhau. Round 11.3 đã lượng hóa đầy đủ mức nhiễu này và chuyển ma trận chính sang **CRN theo `mask_sha256`**.
3. **Độ trôi TF32 mặc định trên H200:** Round 11.2 vô tình giữ FP32 tất định chỉ vì chạy `H3` (`LockedModels`) trước. Round 11.3 đã phát hiện và khóa cứng 5 cờ FP32 ngay đầu pipeline độc lập để bảo đảm tái lập tuyệt đối.
4. **Rò rỉ `H2b` từng bị đánh giá nhẹ trên tổng diện tích:** Kiểm toán tách riêng `K→L` vs `K→R` của Round 11.3 chứng minh `H2b` tuy chỉ chiếm `0.72%` trọng số `LP` ở `S2`, nhưng **100% các điểm rò rỉ của `S2` (`6/6`) đều đi thẳng vào `Inpaint (R)`** — mức rủi ro cao nhất đối với sinh ảnh diffusion.

---

### Q12 — Hạn chế, Giả định, Kết quả Âm tính & Bước Tiếp theo

- **Kết quả âm tính / hạn chế cần ghi nhận rõ:**
  1. **~90% diện tích thu hồi thêm vẫn nằm ở `Light-only (L)` (`+9.4–9.7 pp`), chỉ `+0.8–1.1 pp` ở `Inpaint (R)`:** Điều này phù hợp với chính sách an toàn của GeoCERA (tòa nhà, cây cối không được inpaint), nhưng nghĩa là Round 11.4 **không thể kỳ vọng tăng đột biến diện tích `R`** — lợi ích thực sự cần kiểm chứng ở Round 11.4 là liệu vùng `L` mở rộng (+11–12 pp shadow-edge, +10 pp building/tree) có giúp cải thiện tính đồng nhất ánh sáng/relighting và giảm đường biên ghép nhân tạo hay không.
  2. **Kiểm toán 480 điểm là nhãn định tính mù của agent, không thay thế kiểm định độc lập của con người** và chưa đo trực tiếp tác động lên downstream classifier hay ảnh sinh Stage 3.
  3. **Nhiễu nội tại của Stage 2 8-control (`SD ≈ 3.3 pp` khi đổi seed):** Dù CRN loại bỏ nhiễu khi so sánh hai variant, bản thân Stage 2 vẫn nhạy cảm với vị trí ngẫu nhiên của 8 area-control trên các vùng gần ngưỡng `u = 1`.
  4. **Các ca rò rỉ còn sót lại trong `S4_Gdiag` (`4` điểm `L`-only):** Đều là vật thể nhỏ hoặc bị che khuất một phần (`D04#7` biển hiệu sau lá, `D04#10` cột đèn mảnh, `C10#9` máy bán hàng trong bóng tối, `B06#10` băng-rôn tối màu) — giới hạn vật lý của semantic segmentation tổng quát mà không làm tổn hại diện tích editable.
  5. **Phát hiện `D_OF_384sq` (`LP = 1.17%`) đến từ Ablation D (phụ lục)**, không thuộc ma trận chính đã khóa trước; cần ghi nhận cẩn trọng là giả thuyết thăm dò chứ không tự động thăng hạng làm cấu hình chính thức.
- **Trạng thái dừng:** Toàn bộ mã nguồn/cấu hình core, `configs/base.json`, `configs/r42.json`, tài liệu kiến trúc (`GeoCERA_Architecture_Pipeline_VI.md`, `docs/specs.md`, `docs/plan.md`, `docs/tasks.md`), các kết quả lịch sử Round 1–11.2 và toàn bộ tài nguyên/job Phase 6 được giữ nguyên vẹn 100%. **DỪNG tại Phase 5 chờ bạn review quyết định cho Round 11.4 (`S4_cons` / `S4_Gdiag` và dự phòng `S3_cons`).**
