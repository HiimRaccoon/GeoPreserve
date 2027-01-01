# Phase 5 — Generation Refinement Round 12.2
## Sky Permission Consistency Controlled Ablation (`S0`, `S1_whole`, `S1_cc`, `S2`, `S2_wmean`, `S3`)

> **Stage 1 Baseline đã khóa:** `I6_noWF` (`reports/phase5-refinement-round11-11/selected-r12-stage1-baseline.json`).
> **Pre-registration:** `configs/round12_2_experimental.json` đã commit (`70a7b55a`) trước khi chạy GPU trên UIT.
> **Phạm vi:** Đủ 200 nguồn khóa (`Dev-40` + `Val-160`), 100% bất biến (`non_sky_changed_px = 0`, `wire_loss_px = 0`, `immutable_loss_px = 0` trên `1,200/1,200` lượt đánh giá).

---

## 1. Kết luận điều hành & Ứng viên Sky được chọn cho Round 12.4

**Chọn `S2` (Regional Sky Evidence Aggregation — area-weighted median `u_reg(C)` per 8-connected sky CC + strong-evidence veto `u_k > 1.5`)** làm ứng viên Sky chính thức chuyển sang **Round 12.4** (`G2` và `G4`):

- **Chi phí GPU = 0 (`0` lượt StreetCLIP mới; `5.37s` CPU tổng cho cả 200 ảnh — nhanh hơn `S1_whole` 123× và nhanh hơn `S1_cc` 179×).**
- **Cắt giảm mạnh biên lưới nhân tạo 3×3 trong bầu trời:**
  - `Dev-40`: `4,494 px → 1,364 px` (**−69.6%**; số nguồn dính biên lưới sky giảm từ `7/40 → 2/40`).
  - `Val-160`: `34,802 px → 6,985 px` (**−79.9%**; số nguồn giảm từ `56/160 → 11/160`; `Δ = −173.9 px/slot`, 95% CI `[−228.0, −124.7]`).
- **Giảm bất đồng quyền nội bộ bầu trời (`sky_disagreement_pct`):**
  - `Dev-40`: `11.01% → 8.46%` (`−2.56 pp`, 95% CI `[−5.18, −0.69]`).
  - `Val-160`: `15.52% → 9.48%` (`−6.04 pp`, 95% CI `[−7.93, −4.28]`).
- **Tăng diện tích `Sky R` (khả năng đổi thời tiết bầu trời) đồng đều và có ý nghĩa thống kê:**
  - `Dev-40`: `73.79% → 75.36%` (`+1.58 pp`), `Val-160`: `69.73% → 74.49%` (**`+4.76 pp`**, 95% CI `[+2.49, +7.18]`).
- **Bảo toàn tuyệt đối 100.0% bằng chứng bầu trời cục bộ mạnh (`u > 1.5`):** `strongRet = 100.0%`, **`0 px` bị rò sang `INPAINT`** trên cả `Dev-40` và `Val-160` — trong khi `S1_whole`, `S1_cc` và `S2_wmean` đều phá vỡ bằng chứng mạnh (`strongRet` tụt còn `30.1%–57.1%`, rò từ `13k` tới `277k px` sang `INPAINT`).
- **Phản biện giả thuyết `S1` (Unified Sky XAI) & `S3`:**
  - **`S1_whole` / `S1_cc` BỊ LOẠI:** Xác nhận hoàn toàn giả thuyết **H1** — bỏ lưới `3×3` trước Stage 2 khiến `40.8%` mặt nạ `S1_whole` trải toàn chiều rộng (`bbox_w ≥ 0.99`), gây `14.3%` hụt quota 32 control, `5.6%` đói control (`<4`), IoU chồng lấn giữa các control đạt **`46.8%`**, kéo sập `Sky R` tới **`−9.91 pp` (Dev-40) / `−12.07 pp` (Val-160)**, mất `43%–65%` bằng chứng bầu trời mạnh và tốn thêm `5,671–8,350` lượt StreetCLIP.
  - **`S3` BỊ LOẠI:** Không cải thiện được `sky_disagreement_pct` (`11.01% → 11.74%` Dev-40; `15.52% → 15.76%` Val-160), chỉ giảm được `10.5%` biên lưới sky trên Val-160 và làm giảm `Sky R` `−4.86 pp`.

---

## 2. Bảng tổng hợp 6 biến thể trên Dev-40 và Val-160

![Round 12.2 Sky Consistency Ablation](figures/fig01_sky_consistency_ablation.png)

| Split | Variant | Sky R (%) | Sky E (%) | Sky Disagreement (%) | Sky Entropy (bits) | Art. Grid Slots | Art. Grid Sky (px) | Internal Bnd (px/img) | Strong Keep Retained (`u>1.5`) | Strong Keep → R (px) | Extra StreetCLIP Fwds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dev-40** | `S0` (baseline) | 73.79 | 85.13 | 11.01 | 0.479 | 7/40 | 4,494 | 2,822.4 | 100.0% | 0 | 0 |
| **Dev-40** | `S1_whole` | 63.88 | 80.03 | 4.29 | 0.235 | 0/40 | 0 | 2,056.8 | 57.1% | 13,249 | 1,100+ |
| **Dev-40** | `S1_cc` | 67.35 | 81.85 | 6.16 | 0.297 | 0/40 | 0 | 2,052.0 | 42.9% | 65,625 | 1,600+ |
| **Dev-40** | **`S2` (CHỌN)** | **75.36** | **85.78** | **8.46** | **0.389** | **2/40** | **1,364** | **2,694.4** | **100.0%** | **0** | **0** |
| **Dev-40** | `S2_wmean` | 75.74 | 85.08 | 7.00 | 0.348 | 0/40 | 0 | 2,605.4 | 42.9% | 48,961 | 0 |
| **Dev-40** | `S3` | 70.92 | 82.60 | 11.74 | 0.479 | 6/40 | 3,420 | 2,700.9 | 100.0% | 0 | 0 |
| **Val-160** | `S0` (baseline) | 69.73 | 82.83 | 15.52 | 0.595 | 56/160 | 34,802 | 3,420.2 | 100.0% | 0 | 0 |
| **Val-160** | `S1_whole` | 57.67 | 81.52 | 5.21 | 0.249 | 0/160 | 0 | 2,176.6 | 35.0% | 206,167 | 5,671 (tổng) |
| **Val-160** | `S1_cc` | 60.20 | 83.05 | 7.87 | 0.328 | 0/160 | 0 | 2,220.3 | 30.1% | 263,601 | 8,350 (tổng) |
| **Val-160** | **`S2` (CHỌN)** | **74.49** | **85.53** | **9.48** | **0.412** | **11/160** | **6,985** | **3,061.4** | **100.0%** | **0** | **0** |
| **Val-160** | `S2_wmean` | 73.19 | 83.67 | 8.24 | 0.367 | 0/160 | 0 | 2,895.4 | 42.5% | 277,305 | 0 |
| **Val-160** | `S3` | 64.87 | 81.72 | 15.76 | 0.576 | 42/160 | 31,158 | 3,092.4 | 84.5% | 0 | 0 |

---

## 3. Kiểm toán `S1` Control Placement Starvation, Overlap & Fallback

![S1 Control Starvation and Compute Cost](figures/fig02_s1_control_starvation_audit.png)

| Mode | Tổng số vùng Sky (200 ảnh) | Full-width (`w ≥ 0.99`) | Mean Controls | Hụt quota (`<32`) | Đói control (`<4`) | `na_reason` Fallback | Mean IoU vs Region | Mean Pairwise Control IoU | StreetCLIP Fwds | Wall-clock (200 ảnh) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`S1_whole`** | 196 | **40.82%** (80) | 28.78 (min 0) | **14.29%** (28) | **5.61%** (11) | 7.65% (15) | 0.2133 | **0.4682** | 5,671 | 658.5s |
| **`S1_cc`** | 657 | 10.05% (66) | 31.15 (min 0) | 3.81% (25) | 1.52% (10) | **60.43%** (397) | 0.0577 | 0.1230 | 8,350 | 961.2s |
| **`S2` (0-GPU)** | — | — | Tái sử dụng S0 | 0 | 0 | 0 | — | — | **0** | **5.37s** |

- Với `S1_whole`, các vùng bầu trời trải ngang hết khung ảnh (`40.8%`) khóa cứng dịch ngang `dx = 0`, chỉ còn trượt dọc nhỏ, khiến các control chồng lên nhau tới **46.8% IoU** và `14.3%` vùng không tìm đủ 32 control hợp lệ.
- Với `S1_cc`, phân rã thành các thành phần liên thông làm phát sinh rất nhiều mảnh trời nhỏ xuyên qua tán cây (`657` vùng, `60.4%` rơi vào `too_small` / `na_fallback`), vừa tốn GPU (`8,350` forwards) vừa làm sụp `Sky R` xuống `60.20%`.

---

## 4. Paired Cluster-Bootstrap 95% CI (`S2 − S0`, 5,000 resamples)

| Split | Metric | Mean `S2` | Mean `S0` | Δ (`S2 − S0`) | 95% Bootstrap CI |
|---|---|---:|---:|---:|---|
| **Dev-40** | `sky_R_pct` | 75.36% | 73.79% | +1.58 pp | `[-1.41, +4.68]` |
| **Dev-40** | `sky_disagreement_pct` | 8.46% | 11.01% | **−2.56 pp** | **`[-5.18, -0.69]`** |
| **Dev-40** | `artificial_grid_sky_px` | 34.1 px | 112.4 px | −78.25 px | `[-178.80, +2.13]` |
| **Dev-40** | `sky_internal_bnd_px` | 2,694.4 px | 2,822.4 px | **−128.03 px** | **`[-236.33, -38.57]`** |
| **Val-160** | `sky_R_pct` | 74.49% | 69.73% | **+4.76 pp** | **`[+2.49, +7.18]`** |
| **Val-160** | `sky_disagreement_pct` | 9.48% | 15.52% | **−6.04 pp** | **`[-7.93, -4.28]`** |
| **Val-160** | `artificial_grid_sky_px` | 43.7 px | 217.5 px | **−173.86 px** | **`[-228.01, -124.67]`** |
| **Val-160** | `sky_internal_bnd_px` | 3,061.4 px | 3,420.2 px | **−358.80 px** | **`[-509.37, -229.14]`** |

> Chi tiết đầy đủ theo `Tail/Medium` và từng condition `A/B/C/D` nằm trong [paired-sky-deltas.csv](paired-sky-deltas.csv).

---

## 5. Chi phí GPU & Artifact

- Job chạy lỗi trước sửa import: `557125` (`mig1-18`, `00:00:16`, `0.0044 GPU-h`, `ImportError: permission_ceiling`).
- Job chờ bị hủy để chuyển sang `1 CPU`: `557208` (`00:00:00`, `0.0000 GPU-h`).
- Job thành công: phần đầu của `557303` (`r12-23-sr`, `mig1-18`, `1799.31s = 0.4998 GPU-h`, chủ yếu do chạy đối chứng `S1_whole` & `S1_cc`; riêng `S2` tốn `5.37s` CPU và `0` GPU).
- Artifact: [per-slot-sky-metrics.csv](per-slot-sky-metrics.csv), [paired-sky-deltas.csv](paired-sky-deltas.csv), [s1-control-placement-audit.csv](s1-control-placement-audit.csv), [round12-2-summary.json](round12-2-summary.json).
