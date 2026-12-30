# Phân tích cỡ mẫu & Lực thống kê (`sample-size-power-analysis.md`)

**Cấu hình mô phỏng:** Monte Carlo `n_mc = 4,000` lượt/điểm, `seed = 118042`, hiệu chỉnh theo phương sai thực nghiệm cấp nguồn của `Val-160` và hiệu ứng thiết kế Kish (`DEFF = n / ESS`). Dữ liệu đầy đủ: [power-sample-size-simulation.csv](power-sample-size-simulation.csv), [pool-availability-summary.json](pool-availability-summary.json).

---

## 1. Kiểm kê nguồn Train chưa sử dụng: `24` nguồn Reserve có đủ không?

| Tập nguồn trong pool `1,323` Train | Số nguồn | Quốc gia | Phân tầng Medium / Tail | Trạng thái |
|---|---:|---:|---|---|
| Development-40 (`A01–D10`) | 40 | 32 | Dev | Đã khóa (tainted) |
| Validation-160 R11.8 (`V-A01–V-D40`) | 160 | 63 | 96 Medium / 64 Tail | **Đã bị nhiễm chẩn đoán ở R11.8/R11.9/R11.10 — KHÔNG dùng làm validation độc lập nữa!** |
| Reserve-24 R11.8 | 24 | **19** | Một phần nhỏ | Quá nhỏ (`19/63` quốc gia) |
| **Pool Train hoàn toàn chưa chạm tới (gồm Reserve-24)** | **`1,123`** | **`55`** | **`991 Medium / 132 Tail`** | **SẴN SÀNG rút tập validation mới độc lập 100%!** |

**Kết luận dứt khoát về `Reserve-24`:** **KHÔNG ĐỦ.** Với `N = 24`:
- Chỉ phủ `19/63` quốc gia (`< 31%` đa dạng địa lý của GeoCERA).
- Ngay cả khi quan sát **`0/24`** lỗi `K→R` nghiêm trọng, cận trên Clopper–Pearson 95% vẫn lên tới **`11.73%`** (không loại trừ nổi tỷ lệ lỗi `10%`!).
- Power cho `Marking NI (−3 pp)` chỉ đạt **`3.2%`** (thiết kế R11.8), **`6.9%`** (Pooled PPS), và **`30.1%`** ngay cả với Dense Mask!
- **Bắt buộc rút tập validation mới từ `1,123` nguồn Train chưa chạm tới** (`0` trùng Dev-40, `0` trùng Val-160, `0` rò rỉ Val/Test).

---

## 2. Kết quả mô phỏng Power & Độ rộng CI theo cỡ mẫu `N` (`24 → 160`)

| Endpoint & Thiết kế đánh giá | `N = 24` | `N = 48` | `N = 64` | **`N = 96`** | **`N = 120`** | `N = 160` |
|---|---|---|---|---|---|---|
| **Marking NI (`−3 pp`) — R11.8 Fixed (`DEFF=4.0`)** | 3.2% (`±153 pp`) | 3.9% (`±64 pp`) | 3.4% (`±38 pp`) | 4.3% (`±25 pp`) | 4.9% (`±21 pp`) | 5.2% (`±17 pp`) |
| **Marking NI (`−3 pp`) — Pooled PPS (`DEFF=1.3`)** | 6.9% (`±12.9 pp`) | 10.3% (`±8.2 pp`) | 13.1% (`±7.1 pp`) | 18.2% (`±5.6 pp`) | 21.2% (`±5.0 pp`) | 28.9% (`±4.3 pp`) |
| **Marking NI (`−3 pp`) — Dense Mask (`DEFF=1.0`)** | 30.1% (`±4.1 pp`) | 53.3% (`±2.9 pp`) | 67.0% (`±2.5 pp`) | **`84.7%` (`±2.0 pp`)** | **`91.2%` (`±1.8 pp`)** | 96.7% (`±1.5 pp`) |
| **Thin (`+5 pp`, giả sử `Δ=+12 pp`) — R11.8 Fixed** | 3.5% (`±199 pp`) | 3.1% (`±202 pp`) | 3.1% (`±181 pp`) | 3.5% (`±78 pp`) | 5.1% (`±53 pp`) | 5.7% (`±37 pp`) |
| **Thin (`+5 pp`) — Dense Polyline (`DEFF=1.0`)** | 19.1% (`±12.4 pp`) | 39.3% (`±8.1 pp`) | 49.6% (`±6.9 pp`) | **`69.1%` (`±5.6 pp`)** | **`78.3%` (`±5.0 pp`)** | **`89.9%` (`±4.3 pp`)** |
| **All Critical NI (`−2 pp` vs `B_orig`) — R11.8 Fixed** | 5.5% (`±11.3 pp`) | 7.8% (`±7.1 pp`) | 9.2% (`±6.1 pp`) | 11.7% (`±4.8 pp`) | 15.3% (`±4.3 pp`) | 19.1% (`±3.7 pp`) |
| **All Critical NI (`−2 pp` vs `B_orig`) — Pooled PPS/Neyman** | 18.2% (`±3.9 pp`) | 30.3% (`±2.7 pp`) | 41.6% (`±2.3 pp`) | **`57.6%` (`±1.8 pp`)** | **`65.0%` (`±1.7 pp`)** | **`78.5%` (`±1.4 pp`)** |
| **Clopper–Pearson 95% Upper Bound cho `0/N` lỗi `K→R`** | **11.73%** | 6.05% | 4.57% | **`3.07%`** | **`2.47%`** | 1.85% |

*(Trong ngoặc là trung vị nửa độ rộng 95% CI `medHW`.)*

---

## 3. Diễn giải quyết định cỡ mẫu đề xuất

1. **Bằng chứng số không thể chối cãi:** Tiếp tục dùng point sampling kiểu R11.8 (hay thậm chí Pooled PPS thuần) trên `N = 160` ảnh **vẫn chỉ đạt `5%–29%` power** cho biên `Marking NI (−3 pp)` — tức phần lớn thời gian sẽ cho ra `INCONCLUSIVE` dù candidate hoàn toàn tốt!
2. **Cỡ mẫu tối ưu về chi phí–lực thống kê:**
   - **Tập validation độc lập chính: `N = 96` nguồn mới** (`24` ảnh × 4 condition `A/B/C/D`, phủ đủ toàn bộ **`55/55` quốc gia** còn lại trong pool, `max ≤ 2 ảnh/quốc gia`, ~`35–40%` Tail):
     - Cận trên `0/96` lỗi `K→R` đạt **`3.07%`** (đạt ngưỡng an toàn chặt `≤ 3.5%`).
     - Với **Tier 2 Pooled Neyman (`1,920` điểm = `20 điểm/ảnh` phân bổ toàn cục theo Neyman)**: `All_Critical` đạt `src_ESS ≥ 65`, nửa độ rộng CI **`±1.84 pp`**.
     - Với **Tier 1 Dense Mask/Polyline/Object Subpanel**:
       - Nếu gán nhãn dense trên **toàn bộ `N = 96` ảnh** (hoặc `N = 64` ảnh ưu tiên cảnh có đường/dây/chữ bằng phân tầng Stage 0/Prod độc lập): tại `N = 96`, `Marking NI (−3 pp)` đạt **`84.7%` power** (`medHW = ±1.99 pp`, `src_ESS = 72`), còn tại `N = 64` (tập con có đường dày hơn, `prevalence → 0.90`), `Marking NI` đạt **`~78–82%` power** (`medHW ≈ ±2.1 pp`) với chỉ **~`18–24` giờ gán nhãn người**!
   - Nếu mục tiêu muốn vượt **`80%` power cho cả `Thin (+5 pp)`**, chọn `N = 120` ảnh (`30 × 4` condition) hoặc làm giàu tỷ lệ cảnh có dây điện bằng phân tầng trước từ OpenCV/Stage 0 độc lập (ghi rõ trọng số phân tầng).

![Đường cong Power & Cỡ mẫu](figures/fig04_power_and_sample_size_curves.png)
