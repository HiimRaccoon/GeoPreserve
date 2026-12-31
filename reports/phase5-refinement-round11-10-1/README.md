# GeoCERA Phase 5 — Round 11.10.1: Methodology Errata & UIT `HG7` Verification

- **Nhánh:** `geocera/phases-1-3` (kế thừa Round 11.10 `51e7c43f492e16a6d67ab12a20ad231b3e336e41`)
- **Phạm vi tuân thủ tuyệt đối:**
  - **Không sửa** bất kỳ tệp báo cáo lịch sử nào trong `reports/phase5-refinement-round11-10/` (`0` file modified).
  - **Không khóa `N = 96`**, không khóa protocol validation mới, không chạy dense human annotation, không sửa core/R4.2/Phase 6.
  - **Chi phí UIT:** `36.11 s` CPU-only (`0.000 GPU-h`, `0` Slurm GPU jobs, `0` failed jobs, `0` re-segmentation).

> **Tài liệu liên quan:** [Bảng đối chiếu 9 mục hiệu đính (`errata-reconciliation.md`)](errata-reconciliation.md) · [`errata-discrepancy-table.csv`](errata-discrepancy-table.csv) · [`r118-redistribution-parity.csv`](r118-redistribution-parity.csv) · [`corrected-allocation-comparison.csv`](corrected-allocation-comparison.csv) · [`allocation-feasibility-audit.csv`](allocation-feasibility-audit.csv) · [`power-simulation-provenance-tagged.csv`](power-simulation-provenance-tagged.csv) · [`imperfect-detection-failure-bounds.csv`](imperfect-detection-failure-bounds.csv) · [`hg7-uit-verification.csv`](hg7-uit-verification.csv)

---

## 1. Hiệu đính lỗi mã nguồn & công cụ Annotation Export (`ERR-01` → `ERR-03`)

Toàn bộ các lỗi Codex phát hiện trong `src/geocera/experimental/round11_10.py` và `scripts/refinement_round11_10.py` đã được vá và kiểm thử hồi quy tại [`tests/unit/test_round11_10_1_errata.py`](../../tests/unit/test_round11_10_1_errata.py) (`15/15` unit tests PASS):

1. **Sửa lỗi parse boolean CSV (`parse_strict_bool`):** Khắc phục lỗi `bool("false") == True` khi đọc `human_uncertain` từ CSV. Nay `"false"`, `"False"`, `"0"`, `""` đều parse về `False`; chuỗi bất hợp lệ gây `ValueError`. Khi kiểm thử lại trên `54` dòng export với `human_uncertain="false"`, `n_uncertain = 0` (trước đây trả `54`).
2. **Chặn gán nhầm `HUMAN_GROUND_TRUTH` cho dòng chưa gán nhãn:** Sửa `buildExportRows()` trong `scripts/refinement_round11_10.py` sao cho dòng `human_label == ""` xuất `annotation_provenance = "PENDING_HUMAN_GROUND_TRUTH"`, chỉ dòng đã có nhãn người mới mang `"HUMAN_GROUND_TRUTH"`. `validate_human_annotation_export()` giờ **bác bỏ ngay** export kiểu R11.10 cũ (bắt đủ `54/54` lỗi).
3. **Bắt buộc uniqueness & completeness:** Validator mới kiểm tra trùng lặp `(sample_id, point_index)` và `human_review_id`, kiểm tra thiếu/thừa dòng so với tập khóa kỳ vọng (`expected_keys`, `expected_review_ids`), và hỗ trợ cờ `require_all_labeled=True`.

---

## 2. Hiệu đính Mô phỏng Phân bổ R11.8 (`ERR-04`) & Kiểm toán Khả thi Toán học (`ERR-06`)

### 2.1. Khớp chính xác `2,400/2,400` điểm của R11.8 Set A

Mô phỏng R11.10 cũ bỏ qua bước phân bổ lại `spare` của các tầng rỗng (`src/geocera/experimental/round11_8.py:524–549`), nên chỉ mô phỏng **`2,006`** điểm. Sau khi cài đặt `reallocate_r118_image_quotas()`:
- Tổng điểm mô phỏng khớp **`2,400 / 2,400`** với **`max_abs_diff = 0`** trên đủ `7/7` tầng so với `reports/phase5-refinement-round11-8/blinded-audit-points.csv` ([`r118-redistribution-parity.csv`](r118-redistribution-parity.csv)).

| Nhóm mục tiêu | Thiết kế phân bổ | Ngân sách thực mô phỏng | `E[pos_pts]` | `E[ESS]` | `max(w)/min(w)` (tầng dương) | `max(w)/min(w)` (mọi tầng) |
|---|---|---:|---:|---:|---:|---:|
| **marking** | R11.10 cũ (thiếu redistribute) | 2,006 | 46.5 | 10.66 | 12,419.5× | 12,419.5× |
| **marking** | **R11.8 chính xác (có redistribute)** | **2,400** | **56.9** | **11.59** | **12,419.5×** | **12,419.5×** |
| **marking** | Pooled PPS | 2,400 | 5.9 | 5.87 | 1.02× | 1.15× |
| **marking** | Pooled Neyman | 2,400 | 56.6 | 35.72 | 4.96× | 31.59× |
| **thin** | R11.10 cũ (thiếu redistribute) | 2,006 | 27.2 | 3.15 | 157,225.5× | 157,225.5× |
| **thin** | **R11.8 chính xác (có redistribute)** | **2,400** | **33.5** | **3.67** | **150,702.7×** | **150,702.7×** |
| **thin** | Pooled Neyman | 2,400 | 17.5 | 13.43 | 9.00× | 61.37× |
| **all_critical** | R11.10 cũ (thiếu redistribute) | 2,006 | 334.8 | 51.71 | 157,225.5× | 157,225.5× |
| **all_critical** | **R11.8 chính xác (có redistribute)** | **2,400** | **416.6** | **59.72** | **150,702.7×** | **150,702.7×** |
| **all_critical** | Pooled PPS | 2,400 | 101.0 | 100.95 | 1.15× | 1.15× |
| **all_critical** | Pooled Neyman | 2,400 | 220.9 | 147.68 | 11.52× | 11.52× |

### 2.2. Chứng minh bất khả thi toán học của tổ hợp ràng buộc R11.10

Từ diện tích thực của `Val-160` (`A7 / A2 = 943.3×`), bộ giải water-filling `check_stratified_allocation_feasibility()` ([`allocation-feasibility-audit.csv`](allocation-feasibility-audit.csv)) chứng minh:

| Kịch bản kiểm tra | Số tầng | Budget | `min_quota` | Trần `w_ratio` mục tiêu | **Cận dưới toán học `min(max w/min w)`** | Khả thi? | Budget tối thiểu để khả thi | `Neyman w_ratio` | `Neyman E[ESS]` |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **R11.10 Protocol (`B=1,920, q≥40, ≤15×`)** | 7 | 1,920 | 40 | `≤ 15×` | **`26.12×`** | **KHÔNG** | **3,264** | `30.04×` | 115.9 |
| **R11.10 README (`B=1,920, q≥40, ≤12×`)** | 7 | 1,920 | 40 | `≤ 12×` | **`26.12×`** | **KHÔNG** | **4,060** | `30.04×` | 115.9 |
| **R11.10 ExecSum (`B=1,800, q≥40, ≤12×`)** | 7 | 1,800 | 40 | `≤ 12×` | **`27.98×`** | **KHÔNG** | **4,060** | `32.17×` | 108.4 |
| Hạ `min_quota` (`7 tầng, B=1,920, q≥20`) | 7 | 1,920 | 20 | `≤ 15×` | `12.70×` | Có | 1,632 | `14.56×` | 118.0 |
| Gộp 3 tầng cực hiếm (`5 tầng, B=1,920, q≥40`) | 5 | 1,920 | 40 | `≤ 12×` | `1.19×` | Có | 310 | `3.62×` | 120.9 |

![Hiệu đính phân bổ và tính khả thi](figures/fig01_errata_allocation_and_feasibility.png)

---

## 3. Phân tách Tham số Thực nghiệm vs Giả định (`ERR-05`) & Detection Sensitivity (`ERR-07`)

1. **Không tuyên bố `84.7%` power là kết quả thực nghiệm:** Trong [`power-simulation-provenance-tagged.csv`](power-simulation-provenance-tagged.csv), mọi dòng đều được gắn nhãn nguồn `parameter_provenance` (`empirical_val160` vs `mixed_empirical_assumed` vs `assumed_hypothetical`). Con số `83.5%–84.7%` ở `N = 96` cho `Dense_Mask` dựa hoàn toàn trên **`SD = 8.5 pp`, `prevalence = 0.75` giả định** vì chưa có human dense GT thực tế. Khi quét độ nhạy trên `SD ∈ {6.0, 8.5, 11.0, 14.0}` và `prev ∈ {0.55, 0.65, 0.75}`, power giả định ở `N = 96` trải rộng từ **`32.95%`** (bi quan) tới **`98.55%`** (lạc quan).
2. **Phân biệt Source-Level Detection vs Tỷ lệ lỗi nguồn thực tế ([`imperfect-detection-failure-bounds.csv`](imperfect-detection-failure-bounds.csv)):** Khi chỉ chấm `m = 20` pixel/ảnh trên `N = 96` ảnh, quan sát **`0/96`** điểm lỗi chỉ tạo cận trên Clopper–Pearson `3.07%` trên **tích `p_true × p_det`**, KHÔNG phải trên `p_true`! Với vùng lỗi chiếm `f = 1.0%` diện tích miền audit, `p_det = 1 − (1 − 0.01)^20 = 18.21%` → cận trên thực sự cho `p_true` nới rộng tới **`16.87%`** (gấp `5.49×` mức `3.07%` của kiểm tra toàn ảnh!).

![Độ nhạy Power giả định và Cận phát hiện không hoàn hảo](figures/fig02_errata_power_and_detection_bounds.png)

---

## 4. Kiểm chứng trực tiếp `HG7` trên Metadata Stage 1 UIT (CPU-only, `0 GPU-h`)

Chạy trực tiếp trên UIT đọc locked `shared-manifest.jsonl` (`SHA256 = 6c0d0337e46694651713cd76e44dc43591b485b3b131abcd721bb88ff797f233`) và cache `shared/cache/segment/` bằng hàm `extract_original_text_t1_mask()` đã sửa ở `round11_9.py` (`0` lần chạy lại segmentation, `36.11 s` CPU):

| Tập nguồn | Số nguồn | Nguồn có `text+signs` T1 | Tổng pixel `text+signs` | Nguồn có `written_text` T1 | Tổng pixel `written_text` | Mất pixel vs `P_other_T1` | Mất pixel vs `I6 mask_final_K` | Trạng thái `HG7` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Dev-40** | 40 | 9 (22.5%) | **16,884 px** | 6 (15.0%) | **5,877 px** | **0 px** | — *(check qua `P_other_T1`)* | **`PASS_NON_VACUOUS`** |
| **Val-160** | 160 | 21 (13.1%) | **79,655 px** | 15 (9.4%) | **26,671 px** | **0 px** | **0 px (đủ `160/160` ảnh)** | **`PASS_NON_VACUOUS`** |

**Ý nghĩa khoa học:**
- Cổng `HG7` nay được xác minh **thực chất, không rỗng (`PASS_NON_VACUOUS`)**: `100.00%` toàn bộ `79,655 px` (`text+signs`, gồm `26,671 px` `written text` thuần) mà GroundingDINO T1 phát hiện trên `Val-160` đều được bảo toàn tuyệt đối trong `P_other_T1` và `I6 mask_final_K` (`0 px` thất thoát).
- Đồng thời dữ liệu cũng xác nhận rõ giới hạn cố hữu của `OCR OFF`: GroundingDINO T1 chỉ phát hiện nhãn chữ/biển báo trên `21/160` (`13.1%`) nguồn `Val-160` — các ca sót chữ như `V-C38#14` bắt nguồn từ miss-detection ở tầng GroundingDINO gốc, không phải do `I6` làm rò mặt nạ T1.

---

## 5. Tài khoản chi phí & Tái lập (`R11.10.1`)

- **CPU:** `36.11 s` trên UIT login (đọc cache `segment` cho `200` nguồn) + `< 10 s` cục bộ.
- **GPU / Slurm:** `0.000 GPU-h`, `0` Slurm jobs, `0` failed/cancelled jobs.
- **Tests:** `tests/unit/test_round11_10_1_errata.py` + `tests/unit/test_round11_10_methodology.py` + `tests/unit/test_round11_9_audit.py` (`15/15` PASS).
- **Lịch sử & Phase 6:** `0` thay đổi trong `reports/phase5-refinement-round11-10/`, core, R4.2 hoặc Phase 6.
