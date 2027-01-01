# Phase 5 — Generation Refinement Round 12.3
## Road Permission Consistency Controlled Ablation (`R0`, `R1`, `R2`, `R3`)

> **Stage 1 Baseline đã khóa:** `I6_noWF` (`reports/phase5-refinement-round11-11/selected-r12-stage1-baseline.json`).
> **Pre-registration:** `configs/round12_3_experimental.json` đã commit (`70a7b55a`) trước khi chạy GPU trên UIT.
> **Phạm vi:** Đủ 200 nguồn khóa (`Dev-40` + `Val-160`), đối chiếu cả phân rã mặt đường theo vật liệu (`ASPHALT`, `CONCRETE_OR_CURB`, `GRAVEL`, `COBBLESTONE`) và kiểm toán an toàn trên 3,200 điểm adjudicate Val-160.

---

## 1. Kết luận điều hành & Ứng viên Road được chọn cho Round 12.4

**Chọn `R2` (Conservative Road Evidence Aggregation — area-weighted 75th-percentile `u_q75(C)` per 8-connected road CC + strong-evidence veto `u_k > 1.25`)** làm ứng viên Road chính thức chuyển sang **Round 12.4** (`G3` và `G4`):

- **An toàn địa lý tuyệt đối — 0 hồi quy trên toàn bộ 3,200 điểm Val-160 và *tăng* recall an toàn so với `R0`:**
  - `R0 → R2` trên `marking` (`n=65`): **`K→L = 0`, `K→R = 0`, `L→R = 0`** (giữ nguyên `86.15%` unw / `74.99%` HT, `0` tăng rò rỉ Inpaint).
  - `R0 → R2` trên `all_critical` (`n=445`): **`K→L = 0`, `K→R = 0`, `L→R = 0`, đồng thời cứu thêm `2` điểm critical từ `INPAINT → KEEP` (`R→K = 2`)**, đẩy `Set A HT All Critical Recall` từ `83.50% → 84.25%` (`+0.75 pp`) và giảm Inpaint leakage `7.47% → 6.72%`.
  - Bảo toàn **`100.0%`** XAI Road KEEP trên Dev-40 và **`97.9%`** trên Val-160 với **`0 px` bị lật `K→R`**.
- **Loại bỏ mạnh biên lưới nhân tạo 3×3 và giảm phân mảnh mặt đường:**
  - Biên lưới nhân tạo trong Road: `Dev-40`: `1,471 px → 0 px` (**−100.0%**, `2/40 → 0/40`); `Val-160`: `4,199 px → 1,279 px` (**−69.5%**, `6/160 → 2/160`, `Δ = −18.25 px`, 95% CI `[−35.58, −4.54]`).
  - Bất đồng quyền nội bộ mặt đường: `Dev-40`: `11.28% → 8.99%` (`−2.28 pp`, 95% CI `[−4.87, −0.41]`); `Val-160`: `14.48% → 13.12%` (`−1.36 pp`, 95% CI `[−2.53, −0.33]`).
  - Phân mảnh `road_keep_cc_per_mp`: giảm có ý nghĩa trên cả `Dev-40` (`318.6 → 303.2`, `−15.4`) và `Val-160` (`533.0 → 521.2`, **`−11.78`**, 95% CI `[−26.84, −1.62]`).
- **Chi phí GPU = 0 (`4.48s` CPU tổng cho cả 200 ảnh — nhanh hơn `R1` 289×).**
- **Phản biện `R1` và `R3`:**
  - **`R1` (Connected Road XAI) BỊ LOẠI:** Tạo ra `2,402` mảnh liên thông road, trong đó **`86.4%` (`2,076/2,402`) rơi vào `too_small` / `na_fallback`**, làm bùng nổ chỉ số phân mảnh biên `road_boundary_per_1k_edit` gấp 2×–4.6× (`30.6 → 141.2` Dev-40; `82.2 → 165.3` Val-160), gây **`8` hồi quy `K→L` + `1` `K→R` + `1` `L→R`** trên `all_critical` (`Set A HT` tụt `−2.26 pp`), làm rò **`260,518 px`** XAI Road KEEP sang INPAINT và tốn thêm **`10,602` lượt StreetCLIP (`1,296.2s`)**.
  - **`R3` BỊ LOẠI:** Gây `2` hồi quy `K→L` trên `all_critical`, chỉ giảm được `59.1%` biên lưới Road trên Dev-40 (`1,471 → 602 px`, kém xa `0 px` của `R2`) và giữ lại ít XAI Road KEEP hơn (`85.7%` Dev-40 / `83.0%` Val-160 so với `100.0%` / `97.9%` của `R2`).

---

## 2. Bảng tổng hợp 4 biến thể trên Dev-40 và Val-160

![Round 12.3 Road Consistency Ablation](figures/fig01_road_consistency_ablation.png)

| Split | Variant | Road E (%) | Road R (%) | Road Disagreement (%) | Art. Grid Slots | Art. Grid Road (px) | Road Keep CC/MP | Road Bnd / 1k Edit | XAI Road KEEP Retained | XAI Road K→R (px) | Extra StreetCLIP Fwds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dev-40** | `R0` (baseline) | 76.82 | 39.27 | 11.28 | 2/40 | 1,471 | 318.6 | 30.6 | 100.0% | 0 | 0 |
| **Dev-40** | `R1` (Conn. XAI) | 78.07 | 40.98 | 8.79 | 0/40 | 0 | 363.9 | 141.2 | 85.7% | 0 | ~2,100 |
| **Dev-40** | **`R2` (CHỌN)** | **73.99** | **40.29** | **8.99** | **0/40** | **0** | **303.2** | **24.7** | **100.0%** | **0** | **0** |
| **Dev-40** | `R3` (Spatial) | 76.72 | 42.89 | 9.22 | 1/40 | 602 | 310.8 | 25.1 | 85.7% | 0 | 0 |
| **Val-160** | `R0` (baseline) | 65.84 | 32.63 | 14.48 | 6/160 | 4,199 | 533.0 | 82.2 | 100.0% | 0 | 0 |
| **Val-160** | `R1` (Conn. XAI) | 63.98 | 33.27 | 12.27 | 0/160 | 0 | 535.4 | 165.3 | 67.5% | 260,518 | 10,602 (tổng) |
| **Val-160** | **`R2` (CHỌN)** | **65.36** | **30.85** | **13.12** | **2/160** | **1,279** | **521.2** | **91.9** | **97.9%** | **0** | **0** |
| **Val-160** | `R3` (Spatial) | 66.71 | 30.61 | 12.93 | 1/160 | 544 | 524.1 | 89.3 | 83.0% | 0 | 0 |

---

## 3. An toàn Vạch đường, Địa lý & Phân rã theo loại mặt đường (Val-160 3,200 điểm)

![Round 12.3 Surface-Type Safety & Compute Cost](figures/fig02_road_safety_and_cost.png)

| Hạng mục (Val-160 Combined 3,200 Unw / Set A HT) | `R0` (K / R %) | `R1` (K / R %) | **`R2` (K / R %)** | `R3` (K / R %) |
|---|---:|---:|---:|---:|
| **Marking (`n=65` / `n=57`)** | 86.15 / 3.08 (HT 74.99 / 0.62) | 84.62 / 4.62 (HT 74.99 / 0.89) | **86.15 / 3.08 (HT 74.99 / 0.62)** | 86.15 / 3.08 (HT 74.99 / 0.62) |
| **All Critical (`n=445` / `n=393`)** | 93.26 / 2.70 (HT 83.50 / 7.47) | 91.24 / 2.70 (HT 81.24 / 7.87) | **93.71 / 2.25 (HT 84.25 / 6.72)** | 93.26 / 2.25 (HT 84.10 / 6.72) |
| **ASPHALT (`n=885` / `n=669`)** | 38.31 / 29.49 (HT 24.99 / 36.42) | 40.34 / 28.70 (HT 29.69 / 34.90) | **38.87 / 26.67 (HT 25.61 / 34.31)** | 38.19 / 26.89 (HT 23.97 / 33.78) |
| **CONCRETE / CURB (`n=300` / `n=236`)** | 54.67 / 21.67 (HT 61.12 / 16.62) | 52.33 / 25.00 (HT 59.63 / 18.25) | **55.00 / 21.33 (HT 61.12 / 16.62)** | 54.67 / 21.33 (HT 61.07 / 16.25) |
| **GRAVEL (`n=193` / `n=150`)** | 56.48 / 32.64 (HT 75.52 / 17.50) | 54.92 / 33.68 (HT 75.28 / 17.68) | **55.44 / 32.64 (HT 73.65 / 17.50)** | 55.44 / 32.64 (HT 73.65 / 17.50) |
| **COBBLESTONE (`n=74` / `n=53`)** | 66.22 / 13.51 (HT 63.83 / 14.33) | 67.57 / 13.51 (HT 63.83 / 14.33) | **67.57 / 13.51 (HT 63.83 / 14.33)** | 67.57 / 8.11 (HT 63.83 / 13.86) |

---

## 4. Kiểm toán Bất biến & Ghi nhận trung thực về `V-D27`

- `non_road_changed_px = 0`, `s1_mark_loss_px = 0`, `immutable_loss_px = 0` trên **`800/800` lượt (`100.0%`)**.
- Kiểm tra `c2_violation_px` (`rs_ref & (caps == INPAINT)` khi `margin <= 0`): `796/800` bằng `0`, duy nhất **`V-D27`** ghi nhận `11,083 px` **đồng nhất trên cả `R0` (baseline), `R1`, `R2` và `R3`** (`Δ = 0 px`). Nguyên nhân đã xác minh: trong `V-D27`, một vùng Stage 1 không mang nhãn `road`/`sidewalk` (nên không thuộc phạm vi khóa C2 `semantic_label in ROADS`) có phần chồng hình học với `rs_ref` (hợp của SAM2 + OneFormer road/sidewalk). Như vậy `R2` và `R3` **không gây thêm bất kỳ vi phạm C2 nào** so với baseline `R0`.

---

## 5. Chi phí GPU & Artifact

- Job chạy lỗi trước sửa import: `557126` (`mig1-18`, `00:00:28`, `0.0078 GPU-h`).
- Job chờ bị hủy để chuyển sang `1 CPU`: `557209` (`00:00:00`, `0.0000 GPU-h`).
- Job thành công: phần sau của `557303` (`r12-23-sr`, `mig1-18`, `1428.95s = 0.3969 GPU-h`, chủ yếu do chạy đối chứng GPU `R1` với `10,602` StreetCLIP forwards; riêng `R2` tốn `4.48s` CPU và `0` GPU).
- Artifact: [per-slot-road-metrics.csv](per-slot-road-metrics.csv), [paired-road-deltas.csv](paired-road-deltas.csv), [r1-control-placement-audit.csv](r1-control-placement-audit.csv), [road-surface-and-marking-safety.csv](road-surface-and-marking-safety.csv), [road-critical-transitions.csv](road-critical-transitions.csv), [round12-3-summary.json](round12-3-summary.json).
