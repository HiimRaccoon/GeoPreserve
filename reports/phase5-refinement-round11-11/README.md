# Phase 5 — Generation Refinement Round 11.11
## Final Stage 1 Simplification & Ablation (`B_original`, `B_original_32`, `I0`, `I1`, `I6_noWF`, `I6`)

> **Phạm vi:** Thực nghiệm hoàn toàn trong namespace `experimental` trên đúng 200 nguồn khóa lịch sử (`Dev-40`: 40 nguồn từ `reports/phase5-qualitative-b3/sample.jsonl`; `Val-160`: 160 nguồn từ `reports/phase5-refinement-round11-8/locked-160-sources.jsonl`). Không đụng `1,123` nguồn unseen Train, không sửa core pipeline, `configs/base.json`, `configs/r42.json`, R4.2 Stage 3 hay các job Phase 6.
> **Pre-registration:** `configs/round11_11_experimental.json` đã được commit (`67776bf`) trước khi chạy thực nghiệm GPU trên UIT.

---

## 1. Kết luận điều hành & Quyết định khóa Stage 1 Baseline cho Round 12

**Quyết định khóa (`selected-r12-stage1-baseline.json`):** Chọn **`I6_noWF`** (`S4_cons + M4 + U_nav + Thin-B0 + S3`, **loại bỏ hoàn toàn Exp D Wide/Faded Paint**) làm **Stage 1 experimental baseline duy nhất** cho chuỗi `R12.1–R12.4`.

| Tiêu chí quyết định | `I6_noWF` (CHỌN) | `I6` (có Exp D Wide/Faded) | Nhận xét khoa học |
|---|---:|---:|---|
| Thành phần Stage 1 | `S4_cons + M4 + U_nav + Thin-B0 + S3` | `I6_noWF + Exp D (Wide/Faded)` | `I6_noWF` bỏ hoàn toàn heuristic dễ overfit Exp D |
| Strict Marking Precision của riêng Exp D (Blind Audit) | N/A | **16.22%** (Dev-40) / **8.79%** (Val-160) | `83.78%` / `74.73%` pure FP |
| Area-Weighted FP của riêng Exp D | N/A | **96.19%** (Dev-40) / **86.01%** (Val-160; **96.69%** non-marking) | Gần như toàn bộ diện tích Exp D là nhựa đường/nền đường sai |
| Nhiễu gián tiếp Stage 2 ngoài mask Exp D (`Dev-40` / `Val-160`) | **0 px / 0 px** | **540,298 px (4.76×)** / **1,826,205 px (4.14×)** | Exp D làm lật gián tiếp **260,872 px `KEEP → INPAINT`** trên Val-160! |
| Extra StreetCLIP forwards chỉ do Exp D | **0** | **8,284 fwds** (`1,914` Dev-40 + `6,370` Val-160) | `I6_noWF` tiết kiệm 100% chi phí XAI phát sinh của Exp D |
| Val-160 Set A Unweighted Marking Recall (`n=57`) | **89.47%** (Inpaint leak `1.75%`) | **96.49%** (Inpaint leak `0.00%`) | `I6_noWF` bằng đúng `B_original` (`89.47%`) và giảm một nửa Inpaint leak (`1.75%` vs `3.51%`) |
| Val-160 Set A HT Marking Recall (`n=57`) | **74.99%** (Inpaint leak `0.62%`) | **77.02%** (Inpaint leak `0.00%`) | Chênh `+2.03 pp` HT (chủ yếu 4 điểm vạch mờ/rộng); đánh đổi xứng đáng để loại 86–96% FP & 261k px `K→R` gián tiếp |
| Val-160 Thin Recall Unweighted (`n=29`, `Thin-B0`) | **93.10%** (`+34.48 pp` vs `I1`) | **93.10%** | `I6_noWF` giữ trọn 100% lợi ích của `Thin-B0` và `U_nav` (`0` hồi quy vs `I1`) |
| Mean Road Boundary px (`Dev-40` / `Val-160`) | **2,874 px / 3,560 px** | **3,296 px / 3,939 px** | `I6_noWF` sạch hơn (`-422 px` / `-379 px` biên phân mảnh mặt đường) |

> **Đánh giá trung thực về trade-off:** Bỏ Exp D (`I6 → I6_noWF`) làm mất bảo vệ trên 4 điểm marking mờ/rộng ở Val-160 Set A (`Inpaint leak` tăng từ `0.00%` lên `0.62%` HT / `1.75%` unw) và 25 điểm ở bộ Dev-40 R11.7 vốn được lấy mẫu có chủ đích quanh vạch mờ. Tuy nhiên, giữ Exp D đồng nghĩa đưa vào pipeline một heuristic có **86%–96% diện tích là false positive** và gây ra **260,872 pixel lật gián tiếp `KEEP → INPAINT`** trên Val-160 (`1.83 triệu px` lật gián tiếp tổng cộng). Theo định hướng giảm độ phức tạp và tránh overfitting, loại Exp D và khóa `I6_noWF` là quyết định có cơ sở định lượng vững chắc nhất.

---

## 2. Kết quả 6 biến thể trên Dev-40 và Val-160

![R11.11 6-Variant Stage 1 Ablation](figures/fig01_r11_11_ablation_comparison.png)

### 2.1. Tổng hợp Global / Sky / Road Coverage & Road Fragmentation (`per-variant-summary.csv`)

| Split | Variant | Global E (%) | Global R (%) | Sky E (%) | Sky R (%) | Road E (%) | Road R (%) | Road Keep CC / MP | Road Bnd / 1k Edit | Invariants Pass |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dev-40** | `B_original` | 44.54 ± 17.26 | 21.54 ± 11.43 | 82.69 ± 28.46 | 63.58 ± 38.66 | 60.59 ± 31.54 | 35.18 ± 36.63 | 537.7 ± 392.4 | 160.1 ± 362.0 | 11/40* |
| **Dev-40** | `B_original_32` | 45.84 ± 18.41 | 22.58 ± 11.85 | 82.97 ± 28.94 | 71.54 ± 35.62 | 65.02 ± 27.97 | 32.81 ± 36.14 | 585.7 ± 377.4 | 164.2 ± 360.7 | 10/40* |
| **Dev-40** | `I0` (`S4_cons`) | 56.98 ± 18.39 | 23.36 ± 11.99 | 85.29 ± 26.56 | 73.92 ± 33.97 | 64.43 ± 31.48 | 34.50 ± 37.55 | 570.9 ± 380.3 | 84.0 ± 92.6 | **40/40** |
| **Dev-40** | `I1` (`+M4`) | 58.97 ± 19.39 | 24.19 ± 12.15 | 85.29 ± 26.56 | 73.92 ± 33.97 | 76.88 ± 31.27 | 39.30 ± 43.00 | 318.5 ± 189.1 | **30.6 ± 45.5** | **40/40** |
| **Dev-40** | **`I6_noWF`** | **58.92 ± 19.36** | **24.15 ± 12.12** | **85.14 ± 26.51** | **73.79 ± 33.90** | **76.82 ± 31.24** | **39.27 ± 42.97** | **318.6 ± 189.1** | **30.6 ± 45.5** | **40/40** |
| **Dev-40** | `I6` (`+Exp D`) | 59.64 ± 18.92 | 24.36 ± 11.88 | 85.14 ± 26.51 | 73.79 ± 33.90 | 79.80 ± 25.73 | 41.38 ± 42.81 | 332.7 ± 183.2 | 32.6 ± 45.0 | **40/40** |
| **Val-160** | `B_original` | 46.18 ± 16.55 | 20.95 ± 16.28 | 74.58 ± 33.10 | 59.96 ± 37.60 | 46.55 ± 36.85 | 19.82 ± 31.44 | 500.6 ± 1118.8 | 150.3 ± 328.8 | 60/160* |
| **Val-160** | `B_original_32` | 48.27 ± 17.06 | 22.71 ± 16.64 | 77.75 ± 31.80 | 65.62 ± 36.68 | 49.92 ± 36.16 | 22.00 ± 32.39 | 514.7 ± 1115.3 | 147.7 ± 314.2 | 56/160* |
| **Val-160** | `I0` (`S4_cons`) | 57.11 ± 15.23 | 23.71 ± 16.71 | 83.00 ± 26.87 | 69.88 ± 33.38 | 57.39 ± 33.39 | 24.98 ± 34.18 | 576.0 ± 1112.4 | 159.9 ± 371.5 | **160/160** |
| **Val-160** | `I1` (`+M4`) | 58.77 ± 14.78 | 25.29 ± 17.63 | 83.00 ± 26.86 | 69.88 ± 33.38 | 65.94 ± 35.07 | 32.67 ± 40.47 | 534.3 ± 1129.4 | 82.1 ± 246.5 | **160/160** |
| **Val-160** | **`I6_noWF`** | **58.71 ± 14.77** | **25.25 ± 17.62** | **82.83 ± 26.85** | **69.73 ± 33.34** | **65.84 ± 35.01** | **32.63 ± 40.42** | **533.0 ± 1129.2** | **82.2 ± 246.5** | **160/160** |
| **Val-160** | `I6` (`+Exp D`) | 58.67 ± 15.07 | 25.09 ± 17.39 | 82.83 ± 26.85 | 69.73 ± 33.34 | 65.30 ± 33.25 | 32.55 ± 38.94 | 534.9 ± 1124.4 | 74.0 ± 200.7 | **160/160** |

*\*Ghi chú:* `B_original` và `B_original_32` có `invariants_pass < N` chỉ vì `p_immutable` bao gồm mặt nạ dense protected của OneFormer (phát hiện thêm xe/người/biển báo mà GroundingDINO gốc bỏ sót). Cả 4 biến thể `I0 / I1 / I6_noWF / I6` đều đạt **`100%` (`40/40` và `160/160`)** với `u0_loss = 0`, `other_t1_loss = 0`, `immutable_loss = 0`.

### 2.2. Paired Cluster-Bootstrap 95% CI (`paired-deltas.csv`, 5,000 resamples)

| Split | So sánh | Δ Global E (pp) [95% CI] | Δ Road E (pp) [95% CI] | Δ Road Keep CC/MP [95% CI] | Δ Road Bnd / 1k Edit [95% CI] |
|---|---|---:|---:|---:|---:|
| **Dev-40** | `I6 - I6_noWF` | +0.72 [-0.39, +2.39] | +2.98 [-2.15, +10.27] | +14.09 [-7.18, +36.98] | +2.01 [-1.63, +5.32] |
| **Dev-40** | `I6_noWF - I1` | -0.05 [-0.09, -0.01] | -0.06 [-0.12, -0.02] | +0.18 [0.00, +0.54] | +0.02 [-0.06, +0.09] |
| **Dev-40** | `I6_noWF - I0` | **+1.94 [+0.49, +3.47]** | **+12.38 [+5.20, +20.08]** | **-252.22 [-375.71, -134.78]** | **-53.35 [-82.76, -30.73]** |
| **Dev-40** | `I6_noWF - B_original` | **+14.38 [+9.20, +19.94]** | **+16.23 [+8.52, +24.57]** | **-219.08 [-345.62, -100.36]** | **-129.51 [-268.25, -30.87]** |
| **Val-160** | `I6 - I6_noWF` | -0.04 [-0.52, +0.48] | -0.54 [-3.69, +2.78] | +1.90 [-15.70, +19.81] | -8.19 [-43.59, +23.10] |
| **Val-160** | `I6_noWF - I1` | -0.06 [-0.08, -0.04] | -0.10 [-0.15, -0.07] | **-1.35 [-2.67, -0.43]** | +0.12 [+0.06, +0.21] |
| **Val-160** | `I6_noWF - I0` | **+1.59 [+0.64, +2.53]** | **+8.45 [+3.01, +13.65]** | -43.08 [-109.85, +25.17] | **-77.67 [-143.78, -20.53]** |
| **Val-160** | `I6_noWF - B_original` | **+12.52 [+10.56, +14.64]** | **+19.29 [+13.27, +25.22]** | +32.33 [-43.56, +109.91] | **-68.04 [-125.10, -15.54]** |

---

## 3. Phân tích chuyên sâu Exp D (Wide/Faded Paint): Tác động trực tiếp vs Gián tiếp

![Exp D Direct vs Indirect Churn & Blind Component Audit](figures/fig02_exp_d_direct_vs_indirect.png)

1. **Nhiễu gián tiếp lớn gấp 4.1×–4.8× tác động trực tiếp (`exp-d-direct-indirect-impact.csv`):**
   - Trên **Dev-40**: Exp D thay đổi trực tiếp `113,616 px` (`34/40` slot), nhưng làm thay đổi **gián tiếp `540,298 px` (`4.76×`)** ở ngoài mask Exp D trên `10/40` slot (`385,502 px K→L`, `148,225 px L→R`), kéo theo `256` vùng Stage 2 đổi biên và tốn thêm `1,914` lượt StreetCLIP.
   - Trên **Val-160**: Exp D thay đổi trực tiếp `440,760 px` (`120/160` slot), nhưng làm thay đổi **gián tiếp `1,826,205 px` (`4.14×`)** ở ngoài mask Exp D trên `32/160` slot — trong đó có **`260,872 px` lật gián tiếp `KEEP → INPAINT` (`K→R`)** và `484,501 px` `K→L`! Tổng cộng làm biến đổi `807` vùng Stage 2 và tốn thêm **`6,370` lượt StreetCLIP**.
   - **Cơ chế gốc:** Việc đục các lỗ false-positive trên mặt đường làm đổi `mask_sha256` của các vùng road/sidewalk xung quanh, từ đó đổi CRN control seed (`[source_id, mask_sha256, 0]`) và làm lật nhãn XAI trên cả một ô mặt đường lớn.
2. **Độ chính xác thực tế từ kiểm toán mù cấp thành phần (`component-audit` R11.7 & R11.8):**
   - **Dev-40 (38 components):** chỉ `6/37` strict marking TP (**16.22%**), `31/37` FP (**83.78%**), **96.19% area-weighted FP** (`36,811 / 38,271 px`).
   - **Val-160 (92 components):** chỉ `8/91` strict marking TP (**8.79%**), `23/91` broad geo (**25.27%**, gồm 7 nav UI + 8 đối tượng khác), `68/91` pure road-bg FP (**74.73%**), **86.01% area-weighted FP** (`96.69%` diện tích không phải marking).

---

## 4. Kiểm toán Safety & An toàn Địa lý (`marking-and-safety-recall.csv`, `critical-regression-transitions.csv`)

### 4.1. Val-160 Set A (`n=393` điểm critical đã adjudicate tại R11.9)

| Nhóm | `B_original` (HT / Unw) | `I0` (HT / Unw) | `I1` (HT / Unw) | **`I6_noWF` (HT / Unw)** | `I6` (HT / Unw) |
|---|---:|---:|---:|---:|---:|
| **Marking (`n=57`)** | 90.60% / 89.47% | 90.27% / 87.72% | 74.99% / 89.47% | **74.99% / 89.47%** (leak 0.62% / 1.75%) | 77.02% / 96.49% (leak 0.00% / 0.00%) |
| **Thin (`n=29`)** | 43.62% / 89.66% | 40.97% / 58.62% | 40.97% / 58.62% | **43.66% / 93.10%** (`+34.48 pp` unw vs I1) | 43.66% / 93.10% |
| **Navigation UI (`n=83`)** | 100.00% / 100.00% | 99.74% / 98.80% | 98.18% / 92.77% | **99.25% / 96.39%** (leak **0.00%**) | 99.25% / 96.39% (leak 0.00%) |
| **Vehicle/Person (`n=161`)** | 99.98% / 99.38% | 97.85% / 97.52% | 97.65% / 96.89% | **97.65% / 96.89%** | 97.68% / 97.52% |
| **All Critical (`n=393`)** | 88.68% / 96.69% | 84.30% / 93.13% | 83.12% / 91.86% | **83.50% / 95.17%** | 83.65% / 96.44% |

- **Chuyển dịch `I1 → I6_noWF` trên toàn bộ 3,200 điểm Val-160:** **`K→L = 0`, `K→R = 0`** (0 hồi quy tuyệt đối!), cứu **`22` điểm critical về `KEEP`** (`17` điểm `Thin` + `5` điểm `Navigation UI`).
- **Chuyển dịch `B_original → I6_noWF` trên 3,200 điểm Val-160:** `K→L = 16`, `K→R = 8`, đồng thời cứu `10` điểm (`L→K = 8`, `R→K = 2`). So với `B_original → I6` (`K→L = 12, K→R = 6`, cứu `11`), chênh lệch là `2` điểm marking `K→R` và `4` điểm `K→L` (đổi lại loại bỏ hoàn toàn 260,872 px `K→R` gián tiếp ngoài điểm audit và 86–96% FP).

---

## 5. Đối chiếu Parity lịch sử & Ghi nhận trung thực về Non-determinism của OneFormer

Kiểm tra hash bit-exact trên 960 cặp `(split, sample_id, variant)` so với R11.7 & R11.8 (`baseline-parity.csv`):
- **`B_original`:** **200/200 (`100.00%`) bit-exact** (`40/40` Dev-40 + `160/160` Val-160).
- **`B_original_32`:** **160/160 (`100.00%`) bit-exact** — chứng minh **StreetCLIP P2 trên GPU tái lập 100% bit-exact**.
- **`I0 / I1 / I6`:** **484/600 (`80.67%`) bit-exact** (`35/40` Dev-40 `I0`, `129/160` Val-160 `I0`).
- **Nguyên nhân đã kiểm chứng của 116 cặp sai khác:** `OF_640ap` (OneFormer Swin-L ADE20K) lần này được chạy trên slice `mig2-35` (trong các job `542596–542598`) thay vì `mig1-18` như R11.8 gốc, gây ra sai khác làm tròn ở `1–2 pixel` biên argmax (ví dụ `V-A08`: `60.7927%` vs `60.7926%`, `V-A18`: `72.7946%` vs `72.7945%`). Trên 2 nguồn (`V-A19`, `V-A36`), 1 pixel lệch này đổi `mask_sha256` -> đổi CRN seed của vùng. Tuy nhiên, **toàn bộ kết luận thống kê tổng hợp giữ nguyên tuyệt đối** (ví dụ `All Critical Set A HT I6 − B_original = −5.03 pp`, `Marking Set A HT I6 − I0 = −13.25 pp`, khớp 100% tới chữ số thập phân thứ hai với R11.9 & R11.10).

---

## 6. Ghi nhận đầy đủ chi phí GPU & Slurm (`gpu-accounting.csv`)

Ghi nhận trung thực **mọi job** kể cả job bị hủy, job lỗi và job chạm timeout:

| JobID | Tên | QOS / GRES | Trạng thái | Elapsed | GPU-h | Ghi chú |
|---:|---|---|---|---:|---:|---|
| `541805–541807` | `r1111-{dev40,v0,v1}` | `mig1-18` | `CANCELLED (PD)` | `00:00:00` | 0.0000 | Hủy lúc chờ sau job `m3v2` |
| `542596` | `r1111-dev40` | `mig2-35` | `FAILED (1:0)` | `00:02:44` | 0.0456 | Cache xong 40/40 `OF_640ap` & `raw_mark`; lỗi `KeyError` |
| `542597` | `r1111-v0` | `mig2-35` | `FAILED (1:0)` | `00:03:56` | 0.0656 | Cache xong 80/80 `OF_640ap` & `raw_mark`; lỗi `KeyError` |
| `542598` | `r1111-v1` | `mig2-35` | `FAILED (1:0)` | `00:03:16` | 0.0544 | Cache xong 80/80 `OF_640ap` & `raw_mark`; lỗi `KeyError` |
| `555983` | `r1111-dev40` | `mig1-18` | `COMPLETED` | `00:53:48` | 0.8967 | Hoàn tất 40/40 Dev-40 artifacts |
| `555984` | `r1111-v0` | `mig1-18` | `TIMEOUT` | `01:30:12` | 1.5033 | Lưu nguyên vẹn 66/80 Val-160 even artifacts |
| `555985` | `r1111-v1` | `mig1-18` | `TIMEOUT` | `01:30:12` | 1.5033 | Lưu nguyên vẹn 67/80 Val-160 odd artifacts |
| `556559` | `r1111-vtail` | `mig1-18` | `COMPLETED` | `00:36:15` | 0.6042 | Hoàn tất 26/26 Val-160 tail artifacts (`134:160`) |
| `556932` | `r1111-vtail` | `mig1-18` | `COMPLETED` | `00:02:07` | 0.0353 | Hoàn tất slot cuối `200/200` (`0:134` cache-resume) |
| **Tổng cộng** | | | | **4h 42m 30s** | **4.7084 GPU-h** | **200/200 unified cache dùng lại cho toàn bộ R12.1–R12.4** |

---

## 7. Artifact đã xuất

- [selected-r12-stage1-baseline.json](selected-r12-stage1-baseline.json) — Cấu hình Stage 1 khóa (`I6_noWF`) + SHA-256 cho R12.1–R12.4.
- [per-variant-summary.csv](per-variant-summary.csv), [per-slot-metrics.csv](per-slot-metrics.csv), [paired-deltas.csv](paired-deltas.csv)
- [exp-d-direct-indirect-impact.csv](exp-d-direct-indirect-impact.csv), [baseline-parity.csv](baseline-parity.csv)
- [marking-and-safety-recall.csv](marking-and-safety-recall.csv), [critical-regression-transitions.csv](critical-regression-transitions.csv), [val160-paired-recall-deltas.csv](val160-paired-recall-deltas.csv)
- [gpu-accounting.csv](gpu-accounting.csv)
