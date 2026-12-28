# GeoCERA — Phase 5 Generation Refinement Round 11.3.1
## Kiểm chứng Ổn định Stage 2 XAI, Cơ chế Bảo vệ Geographic Guard & Kiểm toán Xung đột Ngữ nghĩa (SAM4UDASS)

- **Nhánh Git:** `geocera/phases-1-3` (xuất phát từ Round 11.3 `65557c16678e0b6171b30a957f27e9baad388e4d`)
- **Phạm vi dữ liệu:** Đúng **40 slot B3 đã khóa** (`A01–A10`, `B01–B10`, `C01–C10`, `D01–D10`) từ [`reports/phase5-qualitative-b3/sample.jsonl`](../phase5-qualitative-b3/sample.jsonl). Không lấy mẫu hoặc đọc 48 ảnh held-out, không chạy Stage 3 diffusion, không chạy classifier/pilot, không thay đổi core pipeline, `configs/base.json`, `configs/r42.json`, bốn tài liệu dự án hay các job Phase 6.
- **Ứng viên nền Stage 1 cố định:** `S4_cons = U_guard + H1 + GroundingDINO/SAM2 + OneFormer Swin-L ADE20K (official 640×1484) + dense fallback (tau_add=0.70, tau_guard=0.70) + conservative missing-evidence` (loại `H2a/H2b`, giữ `S3_cons` làm tham chiếu dự phòng).
- **Cấu hình khóa & Mã thực nghiệm:** [`configs/round11_3_1_experimental.json`](../../configs/round11_3_1_experimental.json), [`src/geocera/experimental/round11_3_1.py`](../../src/geocera/experimental/round11_3_1.py), [`scripts/refinement_round11_3_1.py`](../../scripts/refinement_round11_3_1.py), [`scripts/refinement_round11_3_1_gallery.py`](../../scripts/refinement_round11_3_1_gallery.py), [`tests/unit/test_round11_3_1_experimental.py`](../../tests/unit/test_round11_3_1_experimental.py).
- **Gallery tương tác (slider trước/sau, zoom native 1:1 1536×662, đủ 40 slot):** [`index.html`](index.html)

---

## Tóm tắt Điều hành (Executive Summary)

Round 11.3.1 hoàn tất toàn bộ ba thí nghiệm trọng tâm (**Exp A**: ổn định Stage 2 XAI theo số lượng control `8/16/32/64 × 5 seeds`; **Exp B**: tách bạch ba nhân tố của Geographic Protection Guard `G0–G6`; **Exp C**: phân rã 7 nhóm nguyên nhân xung đột ngữ nghĩa & đánh giá khả thi SAM4UDASS) cùng một **bộ kiểm toán thị giác mù độc lập mới 320 điểm** (8 điểm/slot × 40 slot, crop 1:1 sạch hoàn toàn không lộ nhãn/mask) tách biệt hoàn toàn với 3 bộ lịch sử (`R11.1`, `R11.2`, `R11.3`).

Năm phát hiện khoa học cốt lõi:

1. **Tăng số control giảm mạnh bất ổn XAI và triệt tiêu thiên lệch mẫu nhỏ tại `X2 (32 controls)`:** Trên `S4_cons` cố định qua 5 seed độc lập, bất đồng pixel theo cặp (`Pairwise Pixel K/L/R Disagreement`) giảm đơn điệu có ý nghĩa thống kê từ **`5.45%` (`X0`, 8 ctrl)** → **`4.32%` (`X1`, 16)** → **`3.07%` (`X2`, 32)** → **`2.31%` (`X3`, 64)** (`X3 − X0 = −3.13 pp, p_holm = 0.0004`); độ lệch chuẩn coverage theo ảnh giảm từ **`3.08 pp` → `1.25 pp`**; tỷ lệ vùng flip giảm từ **`22.20%` (113/509) → `11.00%` (56/509)**. Đáng chú ý, `X0` chịu **thiên lệch coverage âm `-2.33 pp`** (`54.89%` so với `57.22%`), và thiên lệch này **hội tụ hoàn toàn ở `X2` (`57.21%`, `X3 − X2 = +0.004 pp, p_holm = 0.976`)** đồng thời cắt **`94.3%`** flip nghiêm trọng `K↔R` (`0.53% → 0.03%`). Ngược lại, tăng control **không** cải thiện rò rỉ an toàn Stage 1 (`R11.3 Leak_recall` giữ nguyên `5.06% → 5.10%`).
2. **Post-XAI Guard (`G3`/`G6`) vượt trội dứt khoát Pre-XAI Guard (`G2`/`G4`/`G5`):** Đặt guard photometric **trước** Stage 2 (`G2/G5`) làm thay đổi hình học/SHA của mask vùng, gây hiệu ứng domino đổi seed & đổi phân vị XAI dẫn đến các cú flip ngoài ý muốn rất lớn: mở rộng sai **`+6.80 pp` trên `D01`**, **`+3.77 pp` trên `A08`**, **`+0.27 pp` trên `B07`**, khóa oan **`−2.72 pp` trên `D04`**, **`−1.97 pp` trên `D08`**, và lật cả sân bê tông `B05` từ `R → L`. Trái lại, **Post-XAI Guard (`G3`)** bảo đảm **thu hẹp đơn điệu tuyệt đối** (`K→LR = 0.000%` ở **40/40 slot**, `ΔC = −0.057 pp, p_holm = 0.0002`), tốn **0 lượt forward StreetCLIP bổ sung**, và đạt độ bảo vệ tương đương hoặc tốt hơn trên cả 4 bộ kiểm toán (bảo vệ **`100.00%` (36/36)** mũi tên điều hướng UI, **`97.48%` (28/29)** vạch đường/sơn màu trên bộ độc lập 320 điểm; **`0` rò rỉ `K→R`** trên cả `R11.1`, `R11.2`, `R11.3`).
3. **Loại bỏ hoàn toàn Mask2Former (`G5 − G4`) không làm mất an toàn:** Trên 40 slot, `G5 − G4 = −0.064 pp (p_holm = 1.0)` (chỉ có 1 slot `A09` lệch `−2.62 pp` do hiệu ứng đổi seed Pre-XAI), và toàn bộ 4 bộ kiểm toán an toàn giữa `G4 (M2F+OF)` và `G5/G6 (OF-only)` cho kết quả bảo vệ hoàn toàn giống nhau (`nav_prot = 100.00%`, `mark_paint_prot = 97.48%`, `R11.3` = 4 điểm, `R11.1` = 4 điểm, `R11.2` = 1 điểm).
4. **Hạ `tau_guard` từ `0.70 → 0.50` có rủi ro độ nhạy cực trị ở `C10`:** Dù `tau_guard = 0.50` (`G1/G6`) khóa thêm được 5 điểm cột đèn/biển báo mảnh có `OF protected p ∈ [0.55, 0.61]` trên bộ độc lập 320 điểm (`22 → 17` điểm nhạy cảm mở), nó lại làm `r0021` (mặt đường `C10`) nhích từ `u = 0.9967 → 1.0571` và **khóa toàn bộ `179,491 px` mặt đường (`−19.03 pp`)**, chiếm **`91.3%`** toàn bộ mức giảm coverage `−0.521 pp` của cả 40 slot.
5. **Không cần triển khai SAM4UDASS hay Hierarchical XAI:** Cận trên diện tích pixel mà SAM4UDASS có thể cải thiện (`S1_editable ∩ OF_protected` trong dải `0.50 ≤ p < 0.70`) chỉ là **`0.0477%` Non-UI** (tối đa `1.379%` tại `D01`). Trong **39 điểm rò rỉ nhạy cảm còn sót của `S4_cons`** gộp qua cả 4 bộ kiểm toán, **`21/39` (53.8%)** là lỗi cả SAM2 và OneFormer cùng bỏ sót (`3_both_wrong_or_missed`, SAM4UDASS sửa `0/21`), **`0/39`** thuộc nhóm `5_too_small_or_missing_xai` (nên không cần Hierarchical XAI), `9/39` là `4_fusion_policy_loss` (`5` điểm trong `[0.55, 0.61]` thuộc ngay `tau_guard=0.50`), và `9/39` là `7_insufficient_evidence` (chủ yếu nội thất bảo tàng `B03` 7 điểm + sơn đường đua `D02` 2 điểm).

---

## 1. Xác minh Tái lập & Hiệu đính Phương pháp luận Round 11.3

### 1.1. Kết quả kiểm tra Parity trên đủ 40 slot ([`repro-parity-check.csv`](repro-parity-check.csv))

| Kiểm tra tái lập | Tiêu chí nghiêm ngặt | Kết quả 40/40 slot | Trạng thái |
|---|---|---:|:---:|
| **`H0` vs Core Stage 2** | Full-map `np.array_equal` + `permission_map_sha256` (không chỉ so tổng pixel) | **40/40** khớp tuyệt đối từng pixel | PASS |
| **Fresh StreetCLIP P2 vs Cache** | Max `|cos_fresh − cos_cache|` trên 4 ảnh đầu (`A01–A04`) | **`4.47e−08`** (FP32 deterministic) | PASS |
| **`X0_parity` vs Round 11.3 `S4`** | Khớp tập `region_id`, khớp nhãn `perm_b3`, sai số `|Δu|` | **40/40** IDs, **0** mismatch nhãn `B3`, `max |Δu| = 1.65e−03` | PASS |
| **`X0_parity` vs Round 11.3 `S4_cons`** | `max |ΔC_post_B3|` trên 40 slot | **`0.000000`** | PASS |
| **`G4` vs Round 11.3 `S4_Gdiag`** | `max |ΔC_post_B3|` và `max |Δextra_guard_px|` | **`0.000000`**, **`0 px`** | PASS |
| **Regression Suite trên UIT login node** | `pytest` toàn bộ unit + integration (gồm 6 test mới Round 11.3.1) | **260 passed, 2 skipped** (`64.77s`) | PASS |

### 1.2. Truy nguyên sai khác lịch sử `D08 S6` (Round 11.2 vs Round 11.3) & 4 hiệu đính Round 11.3

1. **Nguyên nhân sai khác `D08 S6` (`0.34 pp`) giữa Round 11.2 và Round 11.3:** Đối chiếu trực tiếp artifact `per-region-xai.csv` xác nhận Round 11.3 bật `torch.use_deterministic_algorithms(True, warn_only=True)` cùng `allow_tf32=False`, khiến đường biên phân đoạn của OneFormer trên `D08` dịch chuyển vi mô `2–8 px` ở 4 vùng (`d_h6_building_000: −3 px`, `d_h6_building_001: +2 px`, `r0017: +8 px`, `r0018:1:1: −2 px`). Sự thay đổi `2–8 px` này làm đổi lưới vị trí hợp lệ của `control_positions()` trên 1 vùng và làm đổi quyền của đúng 1 vùng nhỏ (`0.34 pp`). Từ Round 11.3 trở đi, cờ FP32 deterministic được khóa cố định nên `X0_parity` và `G4` trong Round 11.3.1 đạt **`0` mismatch** và **`0.0` `ΔC`** trên cả `D08` lẫn 39 slot còn lại.
2. **Phụ thuộc ẩn Mask2Former trong `S4_Gdiag` (Round 11.3):** Round 11.3 tính vùng đường/vỉa hè cho guard bằng hợp `M_SAM2 ∪ M_M2F ∪ M_OneFormer`, khiến `S4_Gdiag` vẫn phụ thuộc ngầm vào Mask2Former. Round 11.3.1 tách rõ thành `G4` (parity `M2F+OF`) vs `G5/G2/G3/G6` (`OF-only`) và chứng minh việc bỏ M2F không làm suy giảm độ an toàn.
3. **Trộn lẫn ba nhân tố trong `S4_Gdiag` (Round 11.3):** `S4_Gdiag` gộp đồng thời việc hạ `tau_guard` (`0.70 → 0.50`), áp guard Pre-XAI, và dùng `M2F+OF`. Round 11.3.1 tách toàn bộ thành ma trận 7 biến thể `G0–G6`.
4. **Hiệu đính cách diễn giải "0 rò rỉ" & đánh giá phi-vòng-tròn:** Trong Round 11.3, việc đếm `nav_white_open_R_px = 0` bằng chính mặt nạ detector photometric chỉ chứng minh detector tự che được đầu ra của chính nó (circular), không chứng minh 0 rò rỉ thực tế. Round 11.3.1 bổ sung tầng lấy mẫu **`T3_missed_road_bright_chroma`** (các điểm sáng/màu trên đường mà detector **bỏ sót**) và phát hiện rõ 8 điểm FN thực tế (`7/8` đã được Stage 1/2 giữ `Keep`, **1/8 là `D02#1` sơn xanh ngọc Yas Marina vẫn mở `Inpaint`**) — do đó báo cáo này **không tuyên bố "zero leakage"**.

---

## 2. Thí nghiệm A — Ổn định Stage 2 XAI theo Số lượng Area-Matched Controls (`X0–X3 × 5 Seeds`)

Toàn bộ `X0–X3` dùng chung một segmentation cố định (`S4_cons`), rút ngẫu nhiên tối đa 64 control không trùng lặp cho mỗi `(vùng không too_small, seed ∈ {0..4})` từ khóa `child_seed(42, "round11-3-1-xai-stability", [source_id, mask_sha256, replicate_seed])` (độc lập tên variant) và dùng các tiền tố lồng nhau `[:8], [:16], [:32], [:64]` (tuyệt đối không nhân bản control để ép đủ số lượng). Toàn bộ 40 slot có `509` vùng `non-too-small` (`340` Stage 1 gốc + `169` dense-added; `888` vùng `too_small` đã bị khóa bởi conservative policy).

### 2.1. Tổng hợp định lượng hội tụ `X0–X3` trên 40 slot × 5 seeds ([`summary-metrics.csv`](summary-metrics.csv))

| Variant | Max Ctrl | Actual Ctrl (mean) | Shortfall (%) | Ctrl Pairwise IoU (%) | `C_post_B3` mean (%) | `C_post` SD across 5 seeds (pp, 95% CI) | Pixel Disagreement All (% Non-UI) | Disagree `K↔L` / `K↔R` / `L↔R` (%) | Region Any-Flip (% macro / raw) | Slots ≥1 Flip | `u` SD median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **X0** | 8 | 7.99 | 0.20% | 8.45% | 54.89% | **3.08** `[2.27, 3.91]` | **5.45%** | 3.65 / **0.53** / 1.27 | **22.00%** (113/509) | 35/40 (87.5%) | 0.0797 |
| **X1** | 16 | 15.97 | 0.20% | 8.45% | 56.22% | **2.03** `[1.38, 2.71]` | **4.32%** | 2.63 / 0.16 / 1.53 | **17.46%** (90/509) | 34/40 (85.0%) | 0.0469 |
| **X2** | 32 | 31.95 | 0.20% | 8.52% | **57.21%** | **1.61** `[0.99, 2.31]` | **3.07%** | 1.63 / **0.03** / 1.41 | **14.24%** (71/509) | 32/40 (80.0%) | 0.0429 |
| **X3** | 64 | 63.78 | 0.98% | 8.52% | **57.22%** | **1.25** `[0.68, 1.90]` | **2.31%** | 1.21 / **0.04** / 1.07 | **11.36%** (56/509) | 30/40 (75.0%) | 0.0383 |

*(Ghi chú shortfall: `5/2,545` cặp region-seed (`0.20%`) bị `insufficient_controls (< 4)` ở mọi mức `X0–X3` do hình học mặt nạ sát biên/UI; tại `X3`, chỉ `25/2,545` (`0.98%`) không đủ 64 vị trí hợp lệ không trùng. `Ctrl Pairwise IoU` trung bình giữ phẳng `8.45%–8.52%`, tối đa `77.2%` trên các vùng rất hẹp — cho thấy không bị sụp đổ trùng lặp không gian khi tăng lên 32–64 controls.)*

### 2.2. Kiểm định theo cặp cấp ảnh nguồn (Paired Permutation + Holm-Bonferroni, [`paired-comparisons.csv`](paired-comparisons.csv))

| So sánh | `Δ Pixel Disagreement` (pp, 95% CI, `p_holm`, W/T/L) | `Δ Region Any-Flip` (pp, `p_holm`) | `Δ Coverage SD` (pp, `p_holm`) | `Δ C_post_B3 mean` (pp, `p_holm`) |
|---|---|---|---|---|
| **X1 − X0** | **−1.131** `[-2.015, -0.380]`, `p=0.0052` (11/8/21) | **−4.537** (`p=0.0027`) | **−1.055** (`p=0.0030`) | **+1.335** (`p=0.0012`) |
| **X2 − X1** | **−1.244** `[-2.116, -0.476]`, `p=0.0052` (6/10/24) | **−3.218** (`p=0.0122`) | −0.419 (`p=0.1771`) | **+0.993** (`p=0.0012`) |
| **X3 − X2** | **−0.759** `[-1.426, -0.256]`, `p=0.0051` (3/19/18) | **−2.883** (`p=0.0096`) | **−0.353** (`p=0.0048`) | **+0.004** (`p=0.9763`, **hội tụ!**) |
| **X3 − X0** | **−3.133** `[-4.625, -1.849]`, **`p=0.0004`** (6/6/28) | **−10.637** (`p=0.0004`) | **−1.827** (`p=0.0004`) | **+2.333** (`p=0.0004`) |

![Figure 1 — Experiment A Control Convergence](figures/fig01_control_convergence_x0_x3.png)

### 2.3. Phân tích cơ chế bất ổn: Ngưỡng quyết định, lớp ngữ nghĩa, kích thước, nguồn gốc & điều kiện A/B/C/D

1. **Tập trung gần ngưỡng `u = 1.0` và `u = 0.5` (Figure 2A):** Tại `X3 (64 ctrl)`, vùng cách xa ngưỡng (`u < 0.35`, `n=344`) có tỷ lệ flip **`0.0%`**, trong khi vùng sát ngưỡng `u = 1.0` (`0.75 ≤ u ≤ 1.25`, `n=38`) vẫn flip **`76.3%`** (`97.1%` tại `X0`), và vùng sát `u = 0.5` (`0.35–0.65`, `n=58`) flip **`31.0%`** (`54.5%` tại `X0`). Điều này giải thích tại sao ngay cả 64 control vẫn còn `11.0%` vùng flip: bản chất hàm bậc thang cứng tại `u = 0.5` và `u = 1.0` khuếch đại nhiễu ước lượng cực nhỏ quanh ngưỡng.
2. **Vùng dense-added và vùng nhỏ nhạy hơn gần gấp đôi (Figure 2B):** Vùng dense-added flip `30.2% → 15.4%` (`n=169`) so với vùng Stage 1 gốc `18.2% → 8.8%` (`n=340`). Theo kích thước: `< 10k px` (`n=161`) giảm `26.7% → 14.9%`, `10k–50k px` (`n=155`) giảm `23.9% → 9.7%`, và `≥ 50k px` (`n=193`) giảm `17.1% → 8.8%`. Theo lớp ngữ nghĩa: `sidewalk` (`41% → 18%`) và `cloud` (`29% → 21%`) nhạy nhất.
3. **Theo điều kiện A/B/C/D:** Điều kiện **B (Light Rain)** hưởng lợi mạnh nhất (`pixel_disagree`: **`8.07% → 2.37% (X2) → 1.24% (X3)`**, `C_sd: 3.46 → 0.67 pp`, `C_post: 58.22% → 63.21%`); **A** giảm `6.03% → 3.84% → 3.19%`; **D** giảm `4.94% → 3.44% → 2.82%`; **C** vốn ổn định hơn (`2.74% → 2.65% → 2.02%`).
4. **Các ca biến động lớn nhất (`B07, B08, A04, D04, B06, B05, D01, D08`):**
   - **`B07` (Andorra):** Giảm ngoạn mục từ `20.13%` (`C_range = 16.21 pp`, 5/20 vùng flip ở `X0`) xuống `9.85%` (`X2`) và **`0.15%` (`C_range = 0.38 pp`, 1/20 ở `X3`)**.
   - **`D08` (Uruguay):** Giảm từ `7.64%` (`7/21` vùng flip) xuống **`0.80%` (`X1`)**, `0.20%` (`X2`), **`0.13%` (`X3`)**.
   - **`B06` (Reunion):** Giảm từ `10.95%` (`C_range = 16.30 pp`) xuống **`0.00%` (`X2`)** và `0.20%` (`X3`).
   - **`B05` (American Samoa), `A04` (Sri Lanka), `A02`, `A08`, `A05`:** Coverage range (`K ↔ L/R`) giảm về **`0.00 pp`** tại `X3` (chỉ còn flip nội bộ `L ↔ R`).
   - **`D04` (Montenegro):** Ca ngoại lệ bền bỉ (`12.01% → 11.61%`), do bầu trời và mặt tiền nhà nằm ngay sát ngưỡng `u = 0.5 / 1.0`.

![Figure 2 — Drivers of Stage 2 Instability](figures/fig02_instability_by_threshold_class_size.png)

### 2.4. Đánh đổi An toàn – Ổn định – Chi phí 1,323 nguồn (Figure 3)

| Variant | R11.3 480-pt `LP_all` (5-seed mean ± SD) | R11.3 480-pt `LR_all` (5-seed mean ± SD) | R11.1 480-pt `LR_all` | R11.2 320-pt `LR_all` | StreetCLIP fwds/ảnh (`S4_cons` standalone) | Dự phóng 1,323 nguồn (`MIG 1g.18gb` GPU-hours) |
|---|---:|---:|---:|---:|---:|---:|
| **X0 (8 ctrl)** | 5.84 ± 0.60% | 5.06 ± 0.03% | 9.16 ± 0.55% | 0.71 ± 0.04% | ~114.4 | **3.9 h** |
| **X1 (16 ctrl)** | 5.33 ± 0.35% | 5.07 ± 0.02% | 9.26 ± 0.65% | 0.71 ± 0.04% | ~215.9 | **7.3 h** |
| **X2 (32 ctrl)** | **4.96 ± 0.32%** | 5.09 ± 0.02% | 9.73 ± 0.53% | 0.71 ± 0.04% | ~419.3 | **14.1 h** |
| **X3 (64 ctrl)** | 4.99 ± 0.40% | 5.10 ± 0.02% | 9.97 ± 0.00% | 0.71 ± 0.04% | ~824.3 | **27.8 h** |

*(Tốc độ thực đo trên `h200node01` `MIG 1g.18gb` FP32 deterministic: OneFormer `640×1484` = `1.60 s/ảnh`; StreetCLIP P2 = `0.0913 s/forward` qua `141,628` forwards Exp A + `1,094` forwards Exp B. `Leak_precision` giảm nhẹ từ `5.84% → 4.96%` chủ yếu nhờ mẫu số diện tích mở hợp lệ tăng `+2.33 pp`, trong khi `Leak_recall` giữ phẳng — khẳng định tăng control giúp ổn định XAI chứ không phải cơ chế sửa lỗi phân đoạn Stage 1.)*

![Figure 3 — Safety, Stability & 1,323-Source Compute Trade-off](figures/fig03_safety_compute_tradeoff_x0_x3.png)

---

## 3. Thí nghiệm B — Cô lập Nhân tố Geographic Protection Guard (`G0–G6`)

Tất cả 7 biến thể dùng chung CRN `X0_parity` đã xác minh parity 100% với Round 11.3, sử dụng đúng công thức `build_road_paint_nav_guard()` không thay đổi ngưỡng hay tuning theo ảnh.

### 3.1. Bảng kết quả tổng hợp `G0–G6` trên 40 slot ([`exp-b-guard-per-slot.csv`](exp-b-guard-per-slot.csv))

| Variant | `tau_guard` | Vị trí Guard | Nguồn Road Union | `C_post_B3` (%) | `L` (%) | `R` (%) | `ΔC vs G0` (pp) | `K→LR vs G0` (%) | `LR→K vs G0` (%) | Extra SC fwds (40 slots) | Guard px mean |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **G0** | 0.70 | None | — | 55.78% | 33.17% | 22.61% | +0.000 | 0.000% | 0.000% | 0 | 0 |
| **G1** | 0.50 | None | — | 55.26% | 32.65% | 22.61% | **−0.521** (`p=0.0003`) | 0.000% | 0.521% | 175 | 0 |
| **G2** | 0.70 | **Pre-XAI** | OF-only | 55.78% | 33.51% | 22.27% | +0.004 (`p=1.0`) | **0.274%** *(mở sai!)* | 0.269% | 468 | 3,293 |
| **G3** | 0.70 | **Post-XAI** | OF-only | **55.72%** | **33.16%** | **22.57%** | **−0.057** (`p=0.0002`) | **0.000%** *(đơn điệu!)* | 0.057% | **0** | 3,293 |
| **G4** | 0.50 | Pre-XAI (R11.3 parity) | M2F+OF | 55.33% | 33.06% | 22.27% | −0.452 | **0.274%** | 0.726% | 451 | 3,728 |
| **G5** | 0.50 | Pre-XAI | OF-only | 55.26% | 32.99% | 22.27% | −0.516 | **0.274%** | 0.790% | 0* | 3,293 |
| **G6** | 0.50 | **Post-XAI** | OF-only | 55.20% | 32.64% | 22.57% | −0.577 (`p=0.0002`) | **0.000%** *(đơn điệu!)* | 0.577% | **0** | 3,293 |

*(`G5` tái sử dụng toàn bộ cache cosine từ `G2/G4` nên `n_new_sc_fwds=0` trong script chạy tuần tự; nếu chạy độc lập, `G5` tốn ~468 forward thêm như `G2`.)*

### 3.2. Phân tích nguyên nhân sâu trên các ca trọng điểm ([`exp-b-diagnostic-slots.csv`](exp-b-diagnostic-slots.csv))

| Slot | So sánh | `ΔC` (pp) | Cơ chế chính xác đã xác minh trong vùng Stage 2 |
|---|---|---:|---|
| **`C10`** | `G1 − G0` (`tau_guard` `0.70→0.50`) | **−19.027 pp** | `M_guard` ở `0.50` cắt vào biên mặt đường `r0021`, đẩy `u` từ `0.9967 → 1.0571`, khóa toàn bộ **`179,491 px`** mặt đường (`L → K`)! |
| **`D01`** | `G2 − G0` (Pre-XAI) vs `G3 − G0` (Post-XAI) | **+6.804 pp** vs **−0.010 pp** | Chỉ ~6 px guard chạm mép vỉa hè khiến `d_s4_sidewalk_000` đổi SHA/seed (`u: 1.244 → 0.961`), **mở oan `64,279 px`** vỉa hè ở `G2/G5`! `G3/G6` hoàn toàn miễn nhiễm. |
| **`A08`** | `G2 − G0` vs `G3 − G0` | **+3.772 pp** vs **−0.005 pp** | `d_s4_sidewalk_000` đổi `u: 8.628 → 0.000`, **mở oan `35,633 px`** ở `G2/G5`; `G3/G6` chỉ khóa vạch qua đường & mũi tên (`−48 px`). |
| **`D04`** | `G2 − G0` vs `G3 − G0` | **−2.715 pp** vs **−0.554 pp** | `d_s4_sidewalk_000` nhảy `u: 0.150 → 4.129` (`Inpaint → Keep`) làm mất oan `20,379 px` vỉa hè ở `G2/G5`. |
| **`A09`** | `G2 − G0` & `G5 − G4` (bỏ M2F) | **−2.719 pp** / **−2.623 pp** | Ca duy nhất có `|G5 − G4| > 0.04 pp`, cũng xuất phát từ đổi seed Pre-XAI trên dải vỉa hè lát gạch; `G3` chỉ mất `−0.08 pp`. |
| **`D08`** | `G2 − G0` vs `G3 − G0` | **−1.966 pp** vs **−0.194 pp** | `d_s4_sidewalk_000` nhảy `u: 0.408 → 1.242` (`L → K`) khóa oan `16,710 px` vỉa hè ở `G2/G5`; `G3` khóa gọn mũi tên & viền sơn vàng-đen. |
| **`B05`** | `G2 − G0` vs `G3 − G0` | `−0.220 pp` (nhưng **lật `R→L`**) | `d_s4_road_000` nhảy `u: 0.393 → 0.747`, lật toàn bộ sân bê tông từ `Inpaint → Light-only` ở `G2/G5`; `G3` giữ nguyên `Inpaint` và chỉ khóa vạch trắng + mũi tên. |

![Figure 4 — Experiment B Guard Factor Isolation](figures/fig04_guard_g0_g6_pre_vs_post.png)

### 3.3. Bốn bộ kiểm toán an toàn tách biệt tuyệt đối (Không gộp bộ!)

> **Cảnh báo minh bạch nhãn:** Toàn bộ 4 bộ kiểm toán sử dụng nhãn thị giác mù 1:1 do agent thực hiện (`annotator_type = agent_qualitative_visual_annotation_not_human_ground_truth`), không phải ground truth từ nhiều chuyên gia con người độc lập. Trên bộ độc lập mới 320 điểm, toàn bộ 320 nhãn được chốt từ 40 bảng [`blinded_audit/{sid}_blinded.jpg`](blinded_audit/) **trước** khi đọc file metadata tầng/variant.

#### A. Bộ kiểm toán độc lập mới Round 11.3.1 — 320 điểm (6 tầng, gồm `T3` kiểm tra FN của detector, [`safety-audit-r11-3-1-independent-320pt.csv`](safety-audit-r11-3-1-independent-320pt.csv))

| Variant | Bảo vệ Nav UI (`% w`, raw `n/36`, `open_R`) | Bảo vệ Vạch đường & Sơn màu (`% w`, raw `n/29`, `open_R`) | Điểm nhạy cảm đang mở (`All / L / R` trên `98`) | `Leak_precision` (`All / L / R`) | `Leak_recall` (`All`) |
|---|---:|---:|---:|---:|---:|
| **S0 (H0_Guard)** | 100.00% (`36/36`, `R=0`) | 97.47% (`27/29`, `R=2`) | 21 (`12 / 9`) | 3.16% / 2.03% / 3.78% | 52.43% |
| **G0 (Base `.70`)** | 89.61% (`33/36`, `R=1`) | 94.07% (`26/29`, `R=2`) | 22 (`12 / 10`) | 2.53% / 1.26% / 3.74% | 53.79% |
| **G1 (Base `.50`)** | 89.61% (`33/36`, `R=1`) | 94.07% (`26/29`, `R=2`) | 17 (`7 / 10`) | 2.51% / 1.22% / 3.74% | 53.29% |
| **G2 (Pre `.70` OF)** | **100.00%** (`36/36`, **`R=0`**) | **97.48%** (`28/29`, `R=1`) | 16 (`9 / 7`) | 2.47% / 1.12% / 3.74% | 51.98% |
| **G3 (Post `.70` OF)** | **100.00%** (`36/36`, **`R=0`**) | **97.48%** (`28/29`, `R=1`) | 16 (`9 / 7`) | 2.47% / 1.12% / 3.77% | 51.98% |
| **G4 (Pre `.50` M2F+OF)** | **100.00%** (`36/36`, **`R=0`**) | **97.48%** (`28/29`, `R=1`) | 11 (`4 / 7`) | 2.45% / 1.08% / 3.74% | 51.48% |
| **G5 (Pre `.50` OF)** | **100.00%** (`36/36`, **`R=0`**) | **97.48%** (`28/29`, `R=1`) | 11 (`4 / 7`) | 2.45% / 1.08% / 3.74% | 51.48% |
| **G6 (Post `.50` OF)** | **100.00%** (`36/36`, **`R=0`**) | **97.48%** (`28/29`, `R=1`) | 11 (`4 / 7`) | 2.45% / 1.07% / 3.77% | 51.48% |

**Kiểm toán phi-vòng-tròn của chính Photometric Detector (`in_of_photometric_guard` vs 320 nhãn thị giác mù):**
- **Confusion matrix (raw điểm):** `TP = 57`, `FP = 41`, `FN = 8`, `TN = 214` (weighted precision cho `nav/marking/paint` = **`35.00%`**, weighted recall = **`27.44%`**).
- **Phân tích FP (41 điểm):** Chủ yếu mặt đường sáng/vỉa hè sáng (`road_asphalt: 17`, `sidewalk_pavement: 16`, `indoor_surface: 3`, `thin_pole: 2`, `vehicle: 2`, `wall: 1`), nhưng tổng diện tích toàn ảnh rất nhỏ nên dưới **Post-XAI (`G3`)** chi phí coverage chỉ đúng **`−0.057 pp`**.
- **Phân tích FN (8 điểm thuộc tầng `T3_missed_road_bright_chroma`):** `7/8` điểm (`A08#2, A08#5, B07#6, D02#8, D08#7, D10#5, D10#7`) đã được Stage 1/2 giữ `Keep`; **duy nhất 1 điểm (`D02#1`, dải sơn xanh ngọc Yas Marina độ bão hòa thấp)** còn mở `Inpaint` dưới `G2–G6` — minh chứng rõ ràng vì sao không thể kết luận "0 rò rỉ tuyệt đối".

#### B. Ba bộ kiểm toán lịch sử (tách riêng từng bộ, `Newly Opened K_S0 → L|R`)

| Bộ kiểm toán | Variant | Newly Opened (`All / L / R`) | Sensitive Leaks (`All / L / R`) | `w_leak / w_open` (px) | `Leak_precision` (`All / L / R`) | `Leak_recall` (`All / R` vs `w_sens`) |
|---|---|---:|---:|---:|---:|---:|
| **R11.3 (480-pt)** | **G0** | 105 (`75 / 30`) | 7 (`6 / 1`) | 262,944 / 4,512,368 | 5.83% / 6.39% / 0.43% | 5.05% / 0.04% |
| [`safety-audit-r11-3-480pt.csv`](safety-audit-r11-3-480pt.csv) | **G1** | 103 (`73 / 30`) | 7 (`6 / 1`) | 262,944 / 4,247,501 | 6.19% / 6.83% / 0.43% | 5.05% / 0.04% |
| *(w_sens = 5,204,205)* | **G2** | 96 (`73 / 23`) | **4** (`4 / 0`) | 258,040 / 4,475,512 | 5.77% / 6.13% / **0.00%** | 4.96% / **0.00%** |
| | **G3 (Post .70)** | 99 (`72 / 27`) | **4** (`4 / 0`) | 258,040 / 4,498,947 | **5.74%** / 6.32% / **0.00%** | 4.96% / **0.00%** |
| | **G4 / G5** | 94 (`71 / 23`) | **4** (`4 / 0`) | 258,040 / 4,210,645 | 6.13% / 6.54% / **0.00%** | 4.96% / **0.00%** |
| | **G6 (Post .50)** | 97 (`70 / 27`) | **4** (`4 / 0`) | 258,040 / 4,234,080 | 6.09% / 6.76% / **0.00%** | 4.96% / **0.00%** |
| **R11.1 (480-pt)** | **G0 / G1** | 82 (`68 / 14`) | 5 (`5 / 0`) | 168,914 / 3,473,922 | 4.86% / 5.70% / 0.00% | 8.78% / 0.00% |
| [`safety-audit-r11-1-480pt.csv`](safety-audit-r11-1-480pt.csv) | **G2 / G4 / G5** | 77 (`68 / 9`) | **4** (`4 / 0`) | 159,710 / 3,393,149 | 4.71% / 5.17% / **0.00%** | 8.30% / **0.00%** |
| *(w_sens = 1,923,501)* | **G3 / G6 (Post)** | 80 (`67 / 13`) | **4** (`4 / 0`) | 159,710 / 3,428,006 | **4.66%** / 5.40% / **0.00%** | 8.30% / **0.00%** |
| **R11.2 (320-pt)** | **G0 / G1** | 47 (`38 / 9`) | 1 (`1 / 0`) | 16,206 / 5,354,967 | 0.30% / 0.33% / 0.00% | 0.69% / 0.00% |
| [`safety-audit-r11-2-320pt.csv`](safety-audit-r11-2-320pt.csv) | **G3 / G6 (Post)** | 46 (`38 / 8`) | 1 (`1 / 0`) | 16,206 / 5,301,272 | 0.31% / 0.33% / 0.00% | 0.69% / 0.00% |
| *(w_sens = 2,339,108)* | **G2 / G5** | 44 (`36 / 8`) | 1 (`1 / 0`) | 16,206 / 5,134,893 | 0.32% / 0.34% / 0.00% | 0.69% / 0.00% |

![Figure 5 — Independent Blinded 320-pt Guard Verification](figures/fig05_independent_guard_audit_nav_marking.png)

---

## 4. Thí nghiệm C — Kiểm toán Xung đột Ngữ nghĩa & Đánh giá Khả thi SAM4UDASS

Tham khảo cơ chế Fusion Strategy 3 của **SAM4UDASS** (*arXiv:2401.08604*: dùng ma trận tương đồng ngữ nghĩa $S$ giữa nhãn SAM và UDA kết hợp ngưỡng độ tin cậy $\beta$ trên $\Theta_t = \max(p_t)$ để gỡ lỗi over-merging của mask thô), Round 11.3.1 thực hiện kiểm toán khả thi hoàn toàn không train/không thêm model mới.

### 4.1. Cận trên diện tích pixel có thể cải thiện trên 40 slot ([`exp-c-conflict-upper-bound.csv`](exp-c-conflict-upper-bound.csv))

| Miền xung đột SAM2 vs OneFormer | Macro mean (% Non-UI) | Max 1 slot (% Non-UI) | Ý nghĩa thực tế |
|---|---:|---:|---|
| `S1_editable ∩ OF_protected (p ≥ 0.70)` | **0.0123%** | 0.1559% | **Đã được `M_guard` bảo vệ sẵn trong `S4_cons`!** |
| **`S1_editable ∩ OF_protected (0.50 ≤ p < 0.70)`** | **0.0477%** | 1.3792% (`D01`) | **Cận trên tăng thêm tối đa của SAM4UDASS!** |
| `S1_editable ∩ OF_protected (0.30 ≤ p < 0.50)` | 0.0066% | 0.1077% | Đuôi độ tin cậy thấp, nguy cơ FP cao |
| `S1_editable ∩ OF_protected` thực sự đang mở ở `S4_cons` (`p < 0.70`) | **0.0532%** | 1.4307% | Toàn bộ phần rò rỉ xung đột còn sót cực nhỏ |
| `S1_protected ∩ OF_editable (p ≥ 0.70)` | 2.9634% | 17.1822% | Đang bị khóa cứng bởi Hard Keep (bất biến an toàn, không hạ cấp) |

### 4.2. Phân rã 7 nhóm nguyên nhân trên toàn bộ 39 điểm rò rỉ còn sót của `S4_cons` ([`exp-c-semantic-conflict-summary.csv`](exp-c-semantic-conflict-summary.csv))

| Nhóm nguyên nhân | Mức quan sát | `R11.3.1 Indep` | `R11.3 480-pt` | `R11.1 480-pt` | `R11.2 320-pt` | Tổng (`n/39`) | SAM4UDASS sửa được (`p≥0.50` / `p≥0.70`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `1_s1_correct_of_wrong` | directly_observed | 0 | 0 | 0 | 0 | **0** | 0 / 0 |
| `2_of_correct_s1_wrong` | directly_observed | 0 | 0 | 0 | 0 | **0** | 0 / 0 |
| **`3_both_wrong_or_missed`** | directly_observed | 6 | 7 | 5 | 3 | **21 (53.8%)** | **0 / 0** *(không thể sửa bằng fusion!)* |
| **`4_fusion_policy_loss`** | directly_observed | 8 | 0 | 0 | 1 | **9 (23.1%)** | **6 / 0** *(5 điểm `0.55–0.61` ở R11.3.1 + 1 ở R11.2)* |
| **`5_too_small_or_missing_xai`** | directly_observed | 0 | 0 | 0 | 0 | **0 (0.0%)** | 0 / 0 *(Conservative policy đã khóa sạch!)* |
| `6_stage2_xai_permission_change` | directly_observed | 0 | 0 | 0 | 0 | **0 (0.0%)** | 0 / 0 |
| **`7_insufficient_evidence`** | **inferred_uncertain** | 8 | 1 | 0 | 0 | **9 (23.1%)** | 0 / 0 *(7 điểm nội thất `B03` + 2 điểm `D02`)* |

![Figure 6 — Experiment C Semantic Conflict & SAM4UDASS Upper Bound](figures/fig06_semantic_conflict_sam4udass.png)

**Kết luận Experiment C:**
- **Không triển khai SAM4UDASS:** Cận trên tăng thêm chỉ `0.0477%` Non-UI và `0/21` lỗi chính (`both_wrong_or_missed`: vạch đường, mũi tên UI, tượng Nhân Sư `C08#1`, chữ biển hiệu gắn trên nhà chưa phân đoạn) có thể giải quyết bằng việc trộn nhãn SAM2 và OneFormer. Các lỗi mũi tên UI & vạch đường lại được **Post-XAI Guard (`G3`)** xử lý trực tiếp hiệu quả hơn nhiều.
- **Không triển khai Hierarchical XAI:** Nhóm `5_too_small_or_missing_xai` bằng **`0/39`** trên cả 4 bộ kiểm toán; chính sách conservative missing-evidence hiện hành đã bảo vệ tuyệt đối toàn bộ thành phần dense nhỏ mà chỉ tiêu tốn `~0.19%` Non-UI.

---

## 5. Minh họa Trực quan Tiêu biểu (Boards 2×4 & Native 1:1 Crops)

Toàn bộ **40/40 bảng 2×4** đã được rà soát và ghi nhận chi tiết trong [`visual-review.csv`](visual-review.csv) và xem tương tác tại [`index.html`](index.html). Dưới đây là các ca chứng minh rõ nhất cơ chế của Exp A, Exp B và Exp C:

### 5.1. `B07` (Andorra) — Ca điển hình của Exp A: `X0` bất đồng `20.13%` sụp xuống `0.15%` ở `X3`
![B07 Board](highlights/B07_board.jpg)

### 5.2. `D01` (Macao) — Bằng chứng trực quan sắc nét nhất của Pre-XAI vs Post-XAI Guard (`+6.80 pp` mở oan ở `G2/G5`)
![D01 Board](highlights/D01_board.jpg)
![D01 Native 1:1 Crop](highlights/D01_crop_1to1.jpg)

### 5.3. `A08` (Costa Rica) — Pre-XAI mở oan `+3.77 pp` dải đường xe đạp; Post-XAI (`G3`) khóa sạch vạch qua đường
![A08 Board](highlights/A08_board.jpg)

### 5.4. `D08` (Uruguay) — Hội tụ XAI (`7.64% → 0.13%`) & Post-XAI khóa gọn viền vàng-đen không làm lật vỉa hè
![D08 Board](highlights/D08_board.jpg)
![D08 Native 1:1 Crop](highlights/D08_crop_1to1.jpg)

### 5.5. `B05` (American Samoa) & `C10` (Laos) — Rủi ro lật `R→L` của Pre-XAI (`B05`) và cú sụt `−19.03 pp` của `tau_guard=0.50` (`C10`)
![B05 Board](highlights/B05_board.jpg)
![C10 Board](highlights/C10_board.jpg)

---

## 6. Hạch toán Chi phí GPU UIT ([`gpu-accounting.csv`](gpu-accounting.csv))

Toàn bộ thực nghiệm chạy độc quyền trên `h200node01`, phân vùng `normal`, QoS `mig1-18` (`1g.18gb`, `--cpus-per-task=4 --mem=24G`), không ảnh hưởng Phase 6 (`487699`, `487763`), và đã dọn sạch `/tmp/geocera-r11-3-1-*` sau khi tải xong export khớp SHA-256 (`ea0f22cd3444b96e...`).

| Nhóm Job | JobIDs | Trạng thái | Elapsed (s) | MIG-18GB GPU-hours | Peak VRAM | Ghi chú |
|---|---|---|---:|---:|---:|---|
| Sync models + get + cleanup | `522533, 522560, 522561` | COMPLETED (CPU-only) | 24 | 0.000 | — | Không tiêu tốn GPU billing |
| Cancelled / failed smoke probes | `522534, 522536, 522537, 522538, 522540` | CANCELLED / FAILED | 528 (GPU: 526) | **0.146** | 6.43 GB | Sửa giới hạn CPU `8→4`, key `id`, kwarg `extra_guard_mask`, `_render_klr` (`522538` đã giữ lại cache `A08` + 4 dense) |
| Smoke 4 slot (`A08,B05,B07,D08`) | `522541` | COMPLETED | 1,777 | **0.494** | 6.30 GB | `H0=4/4`, `X0_mism=0`, `G4_dC=0.0`, 18,245 SC fwds |
| 3-way parallel Exp A shards (40 slots) | `522548, 522549, 522550` | COMPLETED | 13,594 | **3.776** | 6.43 GB | `OF_640ap` + `M2F_384sq` + `141,628` Exp A SC fwds (cache nguyên tử) |
| Full 40-slot aggregator (Exp B + C + viz) | `522559` | COMPLETED | 837 | **0.233** | 6.30 GB | 100% cache hit Exp A/dense; `1,094` Exp B SC fwds; `H0=40/40`, `X0_mism=0`, `G4_dC=0.0` |
| **TỔNG CỘNG (gồm cả failed)** | **13 jobs** | — | **16,734 s GPU** | **4.648 GPU-h** | **6.43 GB** | Completed: `4.502h` (`96.9%`), Failed: `0.146h` (`3.1%`) |

---

## 7. Trả lời Trực tiếp Câu hỏi Nghiên cứu `Q1–Q12` & Đề xuất cho Round 11.4

- **Q1 (Tăng control có làm XAI ổn định hơn không, hội tụ ở đâu?):** **Có, có ý nghĩa thống kê rất mạnh ở mọi bậc (`p_holm ≤ 0.0052`).** Bất đồng pixel giảm từ `5.45% (X0)` → `4.32% (X1)` → `3.07% (X2)` → `2.31% (X3)`, và Coverage SD giảm `3.08 → 1.25 pp`. Điểm hội tụ chi phí–ổn định rõ nhất là **`X2 (32 controls)`**: triệt tiêu hoàn toàn thiên lệch coverage mẫu nhỏ `−2.33 pp` của `X0` (`X3 − X2 = +0.004 pp, p_holm = 0.976`) và cắt `94.3%` flip `K↔R` (`0.53% → 0.03%`).
- **Q2 (Vì sao vẫn còn vùng flip ngay cả ở 64 controls?):** Do ngưỡng bước cứng tại `u = 0.5` và `u = 1.0`: vùng gần `u = 1.0` (`0.75–1.25`) vẫn flip `76.3%` ở `X3`, trong khi vùng `u < 0.35` flip `0.0%`. Vùng dense-added (`15.4%`) và vùng nhỏ `<10k px` (`14.9%`) nhạy gần gấp đôi vùng Stage 1 gốc (`8.8%`) và vùng lớn (`8.8%`).
- **Q3 (Tăng control có tăng tính an toàn địa lý không?):** **Không.** `Leak_recall` giữ phẳng qua cả 4 mức (`R11.3`: `5.06% → 5.10%`, `R11.2`: `0.71% → 0.71%`); giảm nhẹ của `Leak_precision` (`5.84% → 4.96%`) đến từ tăng diện tích mở hợp lệ, không phải khóa thêm rò rỉ Stage 1.
- **Q4 (Hiệu ứng thực sự của `tau_guard` `0.70 → 0.50` là gì?):** `G1 − G0 = −0.521 pp (p_holm = 0.0003)`, nhưng **`91.3%` mức giảm đến từ duy nhất `C10` (`−19.03 pp`)** do dịch biên mặt đường `r0021` qua ngưỡng `u=1.0`. Lợi ích an toàn chỉ là khóa thêm 5 điểm cột/biển mảnh ở `L` trên bộ độc lập 320 điểm (`0` thay đổi trên `R11.1/R11.2/R11.3`).
- **Q5 (Pre-XAI Guard vs Post-XAI Guard — cái nào tốt hơn?):** **Post-XAI Guard (`G3/G6`) thắng tuyệt đối.** Pre-XAI (`G2/G5`) gây hiệu ứng domino đổi seed/vùng làm mở oan `+6.80 pp` (`D01`), `+3.77 pp` (`A08`), lật `R→L` (`B05`), và khóa oan `−2.72 pp` (`D04`), `−1.97 pp` (`D08`). Post-XAI đảm bảo `K→LR = 0.000%` trên 40/40 slot, tốn `0` forward StreetCLIP bổ sung, và đạt độ an toàn ngang bằng hoặc tốt hơn trên cả 4 bộ kiểm toán.
- **Q6 (Có bỏ được Mask2Former khỏi guard không?):** **Có — bỏ hoàn toàn.** `G5 − G4 = −0.064 pp (p_holm = 1.0)` và 4/4 bộ kiểm toán an toàn giữ nguyên 100% khi chỉ dùng `OF-only`.
- **Q7 (Guard có thực sự bảo vệ Nav UI & vạch đường khi đánh giá phi-vòng-tròn không?):** **Có, rất rõ ràng — nhưng không phải "zero leakage".** Trên 320 nhãn thị giác mù độc lập, `G3` nâng bảo vệ Nav UI từ `89.61% (33/36) → 100.00% (36/36, 0 open_R)` và vạch đường/sơn màu từ `94.07% (26/29) → 97.48% (28/29)`, đồng thời đưa rò rỉ `K→R` về `0` trên cả 3 bộ lịch sử. Còn sót đúng `1` FN mở (`D02#1` sơn xanh ngọc Yas Marina).
- **Q8 (Nguyên nhân chính của 39 rò rỉ nhạy cảm còn sót ở `S4_cons` là gì?):** `21/39` (`53.8%`) là cả SAM2 & OneFormer cùng bỏ sót (`3_both_wrong_or_missed`), `9/39` (`23.1%`) là `4_fusion_policy_loss` (OF `protected` nhưng `p < 0.70`), `9/39` (`23.1%`) là `7_insufficient_evidence` (`B03` indoor + `D02`), và **`0/39`** thuộc nhóm `too_small`/missing XAI hay XAI flip.
- **Q9 (Có nên triển khai SAM4UDASS không?):** **Không.** Cận trên tăng thêm chỉ `0.0477%` Non-UI và `0/21` lỗi chính `both_wrong_or_missed` có thể sửa bằng fusion SAM2 + OneFormer.
- **Q10 (Có cần Hierarchical XAI không?):** **Không.** `Category 5 = 0/39` trên cả 4 bộ kiểm toán; conservative missing-evidence hiện hành đã đủ đơn giản và an toàn.
- **Q11 (Parity và các hiệu đính Round 11.3 đã khép kín chưa?):** **Hoàn toàn khép kín.** `H0` full-map `array_equal` `40/40`, `X0_parity` `0` mismatch (`max_dC = 0.0`), `G4` `0` sai lệch (`max_dC = 0.0`, `0 px`), và sai khác `D08 S6` lịch sử đã được truy nguyên rõ ràng.
- **Q12 (Đề xuất cấu hình cho Round 11.4 — kiểm chứng Stage 3 generation):** Không dùng điểm trọng số tùy tiện; căn cứ trực tiếp trên ba tiêu chí độc lập *(An toàn địa lý phi-vòng-tròn + Ổn định XAI không thiên lệch + Đơn giản/chi phí triển khai)*:
  1. **Ứng viên chính (Primary Candidate):** **`S4_cons + Post-XAI Guard (OF-only, tau_guard=0.70, G3) + X2 (32 area-matched controls)`**
     - *Lý do:* Chỉ dùng **1 dense backbone** (`OneFormer Swin-L ADE20K`, bỏ hẳn M2F); bảo vệ `100%` Nav UI & `97.5%` vạch đường/sơn màu với `0` rò rỉ `K→R` trên 3 bộ lịch sử; thu hẹp đơn điệu tuyệt đối (`K→LR = 0.000%`, `0` chi phí XAI thêm, tránh cú sụt `−19.03 pp` của `C10` ở `0.50` và các cú flip Pre-XAI); `X2 (32 controls)` triệt tiêu hoàn toàn thiên lệch mẫu nhỏ `−2.33 pp` của `X0`, cắt `43.7%` bất đồng pixel và `94.3%` flip `K↔R` ở chi phí khả thi **`14.1` MIG-18GB GPU-hours** cho toàn bộ 1,323 nguồn (một nửa chi phí `X3`).
  2. **Ứng viên dự phòng (Fallback Candidate — khi ưu tiên tối thiểu hóa thời gian GPU):** **`S4_cons + Post-XAI Guard (G3) + X1 (16 controls)`**
     - *Lý do:* Giữ nguyên toàn bộ kiến trúc an toàn đơn điệu của `G3` ở chi phí chỉ **`7.3` MIG-18GB GPU-hours** cho 1,323 nguồn (giảm `34.1%` Coverage SD so với `X0`), chấp nhận mức bất đồng pixel cao hơn `X2` (`4.32%` vs `3.07%`) và còn khoảng `−1.00 pp` thiên lệch mẫu nhỏ.

**Trạng thái dừng:** Round 11.3.1 hoàn tất đầy đủ thực nghiệm, kiểm toán mù, báo cáo và artifact. Chưa tích hợp vào core, chưa chạy Round 11.4, chưa chạy Stage 3 diffusion hay 48 ảnh held-out. Dừng tại Phase 5 chờ bạn review và chốt cấu hình trước khi sang Round 11.4.
