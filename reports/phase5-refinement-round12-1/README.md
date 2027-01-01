# Phase 5 — Generation Refinement Round 12.1
## Stage 2 XAI Forensics, 7-Way Grid Boundary Attribution & Controlled 5-Seed Stability Replay

> **Stage 1 Baseline đã khóa:** `I6_noWF` (`reports/phase5-refinement-round11-11/selected-r12-stage1-baseline.json`), đồng thời đối chiếu thêm `I6` để kiểm chứng khớp từng pixel cả 10 trường hợp biên lưới của Codex.
> **Phạm vi:** Toàn bộ 200 nguồn khóa (`Dev-40` + `Val-160`) cho phần forensics CPU (`81,856` control offsets) + 16 nguồn biên lưới cao nhất (8 `Dev-40` + 8 `Val-160`) cho replay 5 seed độc lập (`34,078` lượt StreetCLIP trên GPU).

---

## 1. Kết luận điều hành

1. **Xác minh 10/10 trường hợp Codex báo cáo — khớp chính xác từng pixel (`codex-10-cases-verification.csv`):**
   - 8/10 ca (`V-D03`, `V-D19`, `V-B22`, `V-D25`, `V-C10`, `V-A07`, `V-C04`, `V-D11`) nằm **100% bên trong vùng bầu trời** dọc đường cắt ngang lưới `3×3` tại `y = 662 // 3 = 220`.
   - 2/10 ca (`V-A38`, `V-D21`) nằm trong **Building/Vegetation** (`KEEP ↔ LIGHT`) tại đường cắt dọc `x = 1536 // 3 = 512`.
   - **Phát hiện quan trọng trên `V-D19` (`H = 908 px`):** Đường cắt 908 px này **không phải cùng một parent bị chia 3×3**, mà là **rãnh tiếp giáp giữa `SAM2 sky` ở phía trên và `OneFormer dense sky (d_sky)` ở phía dưới (`coincidental_seg_frag_px = 951`)**. Điều này giải thích vì sao giải pháp tổng hợp theo thành phần liên thông bầu trời (`S2` trong R12.2) khắc phục được cả biên lưới 3×3 lẫn rãnh SAM2–OneFormer.
2. **Phân rã 7 chiều trên đủ 200 nguồn (`I6_noWF`):**
   - **`Dev-40`:** `11/40` nguồn (`27.5%`) có đường cắt lưới nhân tạo thực sự (`6,857 px`), trong đó **Sky chiếm `65.54%` (`4,494 px`)**, **Road chiếm `21.45%` (`1,471 px`)**, Other chiếm `13.01%` (`892 px`).
   - **`Val-160`:** `79/160` nguồn (`49.38%`) có đường cắt lưới nhân tạo thực sự (`52,630 px`), trong đó **Sky chiếm `66.13%` (`34,802 px`, trên `56/160` ảnh)**, **Road chiếm `7.98%` (`4,199 px`)**, Other chiếm `25.90%` (`13,629 px`).
   - **Nguyên nhân gốc áp đảo:** **`98.91%` (`Dev-40`) và `95.19%` (`Val-160`)** chiều dài đường cắt lưới nhân tạo xuất phát từ **XAI Threshold Divergence** (`u` giữa các ô `3×3` lân cận nhảy qua ngưỡng cứng `0.5` hoặc `1.0`, dẫn tới `L↔R` `45.6%–61.9%`, `K↔L` `13.0%–30.2%`, `K↔R` `24.2%–25.1%`), còn fallback `too_small / insufficient_controls` chỉ chiếm `1.09%–4.81%`.
3. **100% Control Offsets hợp lệ:** Kiểm toán **`81,856 / 81,856`** offsets trên 200 ảnh (`0` invalid, `0` wrap-around, `0` chồng UI) và **`34,078`** lượt StreetCLIP replay (`0` invalid).
4. **Replay 5 seed (`0..4`, 32 controls) trên Top-16 nguồn biên lưới cao nhất:**
   - Bất đồng pixel trung bình giữa các cặp seed vẫn là **`7.37%`** (đỉnh `17.31%` ở `V-A36`, `15.85%` ở `C03`, `15.30%` ở `V-D03`, `14.87%` ở `V-D31`), với biên độ `Editable Coverage` dao động tới **`30.15 pp` (`V-D31`) và `24.01 pp` (`C03`)** chỉ do đổi seed control!
   - Trong tổng số **`46` vùng bị lật quyền qua 5 seed**, có **`29/46` (`63.0%`) là ô bị cắt lưới `3×3`** và **`30/46` (`65.2%`) thuộc Sky (`24`) hoặc Road (`6`)**. Ngay trên `V-D03` (ca biên lưới dài nhất Val-160), 3 ô bầu trời `r0000:0:1`, `r0000:0:2`, `r0000:1:1` đều dao động sát ngưỡng `u = 0.40–0.75` và lật qua lại giữa `inpaint / light_only / keep`.

---

## 2. Phân rã 7 chiều đường biên trên lưới `3×3` (`grid-forensics-per-slot.csv`)

![R12.1 7-Way Grid Boundary Attribution](figures/fig01_r12_1_7way_grid_attribution.png)

| Split & Variant | Slots có cắt lưới thật | Tổng cắt lưới thật (px) | Sky (px / %) | Road (px / %) | Other (px / %) | Do XAI Threshold (%) | Do Fallback (%) | Trùng vật thể thật (px) | Trùng mảnh seg (px) | Trùng Post-Guard (px) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Dev-40` (`I6_noWF`)** | 11/40 (27.5%) | 6,857 | 4,494 (65.5%) | 1,471 (21.5%) | 892 (13.0%) | **98.91%** | 1.09% | 861 | 779 | 54 |
| **`Val-160` (`I6_noWF`)** | 79/160 (49.4%) | 52,630 | 34,802 (66.1%) | 4,199 (8.0%) | 13,629 (25.9%) | **95.19%** | 4.81% | 3,672 | 2,671 | 257 |
| `Dev-40` (`I6` đối chiếu) | 11/40 (27.5%) | 6,600 | 4,494 (68.1%) | 1,214 (18.4%) | 892 (13.5%) | 98.86% | 1.14% | 918 | 778 | 54 |
| `Val-160` (`I6` đối chiếu) | 78/160 (48.8%) | 52,005 | 34,802 (66.9%) | 3,574 (6.9%) | 13,629 (26.2%) | 95.20% | 4.80% | 3,876 | 2,672 | 266 |

### Đối chiếu chính xác 10 ca Codex (`codex-10-cases-verification.csv`, trên `I6_noWF` & `I6`)

| Slot | Cond | Hướng | Codex (px) | Quan sát Raw (px) | Khớp Codex | Cắt lưới thật (px) | Sky (px) | Other (px) | Trùng mảnh seg (px) | Nguyên nhân chính |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---|
| `V-D03` | D | H | 998 | **998** | **100%** | 995 (tổng 1,277) | 1,277 | 0 | 1 | 100% Sky `L↔R` (XAI threshold) |
| `V-D19` | D | H | 908 | **908** | **100%** | 0 | 0 | 0 | **951** | Rãnh SAM2 `sky` vs OneFormer `d_sky` dọc `y=220` |
| `V-B22` | B | H | 512 | **512** | **100%** | 512 (tổng 765) | 765 | 0 | 12 | 100% Sky `K↔L` + `L↔R` (XAI threshold) |
| `V-D25` | D | H | 512 | **512** | **100%** | 512 (tổng 826) | 826 | 0 | 0 | 100% Sky `K↔R` + `L↔R` (XAI threshold) |
| `V-C10` | C | H | 441 | **441** | **100%** | 439 (tổng 1,057) | 1,057 | 0 | 0 | 100% Sky `K↔L` + `L↔R` (89.5% XAI + 10.5% fallback) |
| `V-A07` | A | H | 391 | **391** | **100%** | 391 (tổng 489) | 489 | 0 | 0 | 100% Sky `K↔R` (XAI threshold) |
| `V-C04` | C | H | 367 | **367** | **100%** | 366 (tổng 550) | 550 | 0 | 7 | 100% Sky `L↔R` (81.1% XAI + 18.9% fallback) |
| `V-D11` | D | H | 334 | **334** | **100%** | 334 (tổng 425) | 425 | 0 | 3 | 100% Sky `L↔R` (XAI threshold) |
| `V-A38` | A | V | 301 | **301** | **100%** | 301 (tổng 460) | 0 | 460 | 7 | Building/Veg `K↔L` dọc `x=512` |
| `V-D21` | D | V | 292 | **292** | **100%** | 292 (tổng 647) | 0 | 647 | 21 | Building/Veg `K↔L` dọc `x=512` |

---

## 3. Kiểm toán Đối chiếu Tài liệu vs Code thực thi Stage 2 XAI

| Thành phần Stage 2 | Core (`src/geocera/evidence/`) | Experimental (`S4_cons` / `I6_noWF`) | Tác động thực tế đã kiểm chứng |
|---|---|---|---|
| **Chia lưới `3×3`** | `regions.py`: cắt khi `area_frac > 0.10` (`y=220,441`, `x=512,1024`) | Kế thừa nguyên vẹn `scoring_regions()` | Tạo đường cắt thẳng nhân tạo qua Sky (66%) và Road (8–21%) khi `u` giữa các ô nhảy ngưỡng |
| **Điều kiện loại UI khi lấy control** | `scoring.py` loại `u0` | `S4_cons` loại `u_guard` (`u0` + nadir/UI) | `81,856 / 81,856` control offsets đều hợp lệ (`0` wrap-around, `0` đè UI) |
| **CRN Seed & Controls** | `"area-control"`, `[image_id, region_id]`, `controls_max=8` | `"area-control-r11-3-1-stability"`, `[src_id, mask_sha256, 0]`, `controls_max=32` | Dù tăng lên 32 controls, vùng có `u` gần `0.5 / 1.0` vẫn lật quyền (`7.37%` pixel disagree trên top-16) |
| **Cờ `all_scores_uninformative`** | `scoring.py:81-82`: kiểm `all(abs(I) < 1e-4)` trên toàn bộ descriptors | `round11_3_1.py:143` dùng `base_cos` dummy (`I=0`) cho vùng `too_small` | Không kích hoạt nếu có ≥1 vùng `|I| ≥ 1e-4` dù vùng đó thiếu controls; đã sửa trong R12.2/R12.3 để không kích hoạt giả khi chấm riêng Sky/Road |
| **Fallback `too_small` / `insufficient_controls`** | Core gán `cap = "light_only"` | `S4_cons`: vùng dense mới (`d_*`) thiếu `u` bị khóa cứng `"keep"` | An toàn cao cho mảnh dense nhỏ, nhưng chiếm 4.8% biên lưới khi một góc ô dense bị cắt thành mảnh nhỏ |
| **Độ nhạy `mask_sha256`** | `controls.py` dùng `fftconvolve` dịch cả bounding box | Đổi 1 pixel biên (như lỗ FP của Exp D) -> đổi `mask_sha256` -> đổi toàn bộ 32 control seeds | Giải thích vì sao Exp D ở R11.11 gây 1.83 triệu px nhiễu gián tiếp và vì sao `S1_whole` bị khóa `dx=0` trên 40.8% ảnh sky |

---

## 4. Kết quả Controlled 5-Seed Stability Replay (Top-16 Slots)

![R12.1 5-Seed Stability Replay](figures/fig02_r12_1_stability_replay.png)

- **16 slots replay (5 seeds `0..4`, 32 controls, `34,078` lượt StreetCLIP, `0` invalid offsets):**
  - Mean pairwise pixel disagreement: **`7.366%`** (`C03: 15.85%`, `V-A36: 17.31%`, `V-D03: 15.30%`, `V-D31: 14.87%`, `V-B16: 14.61%`, `V-C17: 11.93%`).
  - Tổng vùng bị lật quyền ít nhất 1 lần qua 5 seed: **`46` vùng**, trong đó **`29` (`63.0%`) là ô bị cắt `3×3`**, **`24` (`52.2%`) là Sky/Cloud**, **`6` (`13.0%`) là Road/Sidewalk**.

---

## 5. Chi phí GPU & Artifact

- Job CPU forensics (`audit_cpu`): `463.28s` CPU (`0.0 GPU-h`).
- Job GPU lỗi trước sửa khóa dict: `557124` (`mig1-18`, `00:05:19`, `0.0886 GPU-h`).
- Job GPU chờ hủy để chuyển `1 CPU`: `557207` (`00:00:00`, `0.0000 GPU-h`).
- Job GPU chạm trần `45:00` trước khi nâng `1:30:00`: `557302` (`mig1-18`, `00:45:12`, `0.7533 GPU-h`).
- Job GPU hoàn tất 16/16 slots: `557768` (`mig1-18`, `01:00:10`, `1.0028 GPU-h`).
- **Tổng GPU R12.1 (đã gồm mọi lượt lỗi/timeout):** **`1.8447 GPU-h`**.
- Artifact: [grid-forensics-per-slot.csv](grid-forensics-per-slot.csv), [codex-10-cases-verification.csv](codex-10-cases-verification.csv), [tiled-parent-disagreements.csv](tiled-parent-disagreements.csv), [stability-replay-16slots.csv](stability-replay-16slots.csv), [stability-replay-flipped-regions.csv](stability-replay-flipped-regions.csv), [round12-1-audit-summary.json](round12-1-audit-summary.json), [stability-replay-summary.json](stability-replay-summary.json).
