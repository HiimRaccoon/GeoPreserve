# Thiết kế lại phương pháp đánh giá Stage 1 cho GeoCERA (`evaluation-methodology-comparison.md`)

---

## 1. Giải phẫu thất bại của thiết kế Point Sampling hiện tại (R11.8)

Phân tích hồi cứu trực tiếp trên 2.400 điểm Set A của `Val-160` ([retrospective-stratum-diagnostics.csv](retrospective-stratum-diagnostics.csv)) phơi bày **4 khuyết tật cấu trúc** của thiết kế lấy mẫu điểm cố định theo ảnh:

| Tầng Set A (R11.8) | Tỷ trọng diện tích 160 ảnh | `w_min` | `w_median` | `w_max` | `w_max / w_min` | Tỷ lệ dương Marking | Tỷ lệ dương Thin |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A1_nav_ui_union` | 0.109% | 644 | 2,455 | 3,868 | 6.0× | 0.00% | 0.00% |
| `A2_thin_union` | 0.084% | 39 | 538 | 10,826 | **277.6×** | 0.00% | 21.74% |
| `A3_road_marking_union` | 1.564% | 10 | 2,780 | 98,677 | **9,867.7×** | 10.75% | 0.00% |
| `A4_road_released_union` | 3.260% | 11 | 6,537 | 124,195 | **11,290.4×** | 0.74% | 0.00% |
| `A5_unprotected_road` | 12.826% | 27 | 35,886 | 106,930 | **3,960.4×** | 0.39% | 0.00% |
| `A6_vehicle_person_imm` | 3.301% | 2 | 7,204 | 124,348 | **62,173.8×** | 0.00% | 1.87% |
| `A7_nonroad_sky_bld_veg_bg` | **78.855%** | 62,890 | 207,164 | 301,405 | 4.8× | 0.00% | 0.47% |

1. **Bùng nổ trọng số do quota cố định theo ảnh:** Mọi ảnh đều nhận cố định `2` điểm trong `A4` bất kể `A4` rộng `22 px` hay `207,733 px` (`V-C33`)! Hệ quả: 1 điểm vạch sơn lọt vào `A4` (`V-C33#6`, `w = 103,866.5`) nặng gấp **`37×`** trung vị `A3` và chiếm **`22.8%` trọng số điểm / `28.1%` trọng số nguồn**, kéo `Marking Gini = 0.602` và `src_ESS = 8.24`!
2. **Hiệu ứng "con voi trong tầng nền `A7`" đối với lớp hiếm (`Thin`, `Physical Text`, `Nav UI`):** Chỉ cần `1–3` điểm dây điện hoặc chữ vật lý tình cờ rơi vào `A7` (`w ~ 200k–250k px`), chúng đè bẹp toàn bộ `25–80` điểm ở tầng `A1`/`A2` (`w ~ 500–2,500 px`), khiến `Thin` có `Gini = 0.817`, `src_ESS = 4.27`, và `Physical Text` bị 1 điểm `V-C38#14` chiếm **`89.2%`**!
3. **Điểm đơn không đo được hình học cấu trúc:** Lấy mẫu điểm hoàn toàn mù trước **độ liên tục (connectivity)** của dây điện, **bảo toàn biên & trục tâm (centerline/length)** của vạch đường, hay **tỷ lệ diện tích rò rỉ trên từng đối tượng** (xe, biển báo, bảng chữ).
4. **Rủi ro nhãn biên 1-pixel:** Nhiều bất đồng (`V-D03#7`, `V-C37#9`, `V-A20#8`, `V-C02#6`) xảy ra vì tâm chữ thập rơi cách mép vạch sơn hoặc mép UI đúng `1–4 px`.

---

## 2. So sánh có hệ thống 6 phương pháp đánh giá Stage 1

| Phương pháp | Khả năng chống bias | Phương sai / ESS | Chi phí annotation | Metric đo được | Hạn chế chính | Phù hợp với GeoCERA? |
|---|---|---|---|---|---|---|
| **1. Stratified Fixed/Image (R11.8)** | Không chệch lý thuyết (HT) nhưng cực nhạy lỗi nhãn ở tầng rộng | **RẤT KÉM** (`Marking E[ESS]=10.7`, `Thin=3.2`, `max/min > 10,000×`) | Thấp (~8–10h cho 2.400 điểm) | Pixel recall (nhiễu lớn) | Bùng nổ trọng số; mù hình học/đối tượng | **LOẠI BỎ** |
| **2. Pooled PPS Point Sampling** (`n_h ∝ A_h`) | Không chệch, trọng số gần đồng nhất (`1.0×`) | Tốt cho `All_Critical` (`E[ESS]=101`), **KÉM cho Marking (`E[ESS]=5.9`)** | Thấp (~8–10h) | Pixel recall lớp lớn | Lớp hẹp (<1% ảnh) nhận quá ít điểm | Chỉ dùng cho `All_Critical`, không đủ cho Marking/Thin |
| **3. Pooled Neyman Point Sampling** (`n_h ∝ A_h √(p_h(1-p_h))`) | Không chệch nếu dùng HT tầng gộp toàn tập | **TỐT** (`Marking E[ESS]=35.7`, `Thin=13.4`, `All_Critical=147.7`, `max/min ≤ 11.5×`) | Thấp (~8–10h) | Pixel recall toàn dân số | Vẫn có phương sai lấy mẫu trong ảnh; không đo được chiều dài/kết nối/đối tượng | **CHỌN cho Tier 2** (`All_Critical` & population safety) |
| **4. Object-Level Evaluation** (box/instance GT cho xe, người, biển báo, chữ, UI) | Cao nếu người vẽ độc lập với candidate | Rất thấp (đơn vị = instance / ảnh, `DEFF=1.0`) | Trung bình (~10–15 phút/ảnh) | Object protection recall, protected area fraction, Inpaint/Light leakage | Không mô tả tốt vạch đường phân nhánh hoặc dây mảnh dài | **CHỌN trong Tier 1** cho `Text`, `Signs`, `Vehicle/Person`, `UI` |
| **5. Connected-Component Audit** (phân tầng theo tứ phân vị diện tích) | Không thiên lệch diện tích (khắc phục lỗi top-5 của R11.8) | Tốt cho Precision / FP | Rất thấp (~3–4h cho 400 comp) | Precision & FP theo kích thước (`wide_or_faded_new`, `U_nav`, `Thin-B0`) | **Chỉ đo được Precision (dương dự đoán)**, không đo được Recall! | **CHỌN cho Tier 3** (bổ sung cho FP/Precision) |
| **6. Pixel-Level Dense / Polyline Annotation trên tập con đại diện** | **CAO NHẤT** (vẽ hoàn toàn độc lập với mọi candidate, không dùng mask dự đoán làm GT!) | **TỐI ƯU (`DEFF = 1.0`, phương sai trong ảnh = `0`)** | Trung bình–Cao (~18–25 phút/ảnh → `~16–22h` cho `48–60` ảnh) | **ĐỦ MỌI METRIC:** pixel recall, boundary, centerline/length, connectivity, sub-type marking, Light/Inpaint leakage | Tốn công vẽ ban đầu, nhưng **tái sử dụng vô hạn** cho mọi candidate Stage 1/2 tương lai! | **CHỌN làm XƯƠNG SỐNG Tier 1** |

![So sánh phân bổ R11.8 Fixed vs Pooled PPS vs Pooled Neyman](figures/fig03_weight_explosion_vs_pps.png)

---

## 3. Bộ Metric thiết kế riêng cho GeoCERA (Phân tách 3 tầng: Mask → K/L/R → Geographic Preservation)

**Quy tắc bất biến chống tự khẳng định:** *Tuyệt đối không dùng mask dự đoán của `I0`/`I1`/`I6` làm ground truth để chứng minh candidate đó tốt.* Mọi ground truth `G` trong bảng dưới phải do con người tạo độc lập trên ảnh gốc `X` (hoặc trên ảnh chưa che mặt nạ candidate).

### 3.1. Phân tách 3 tầng đo lường
1. **Tầng 1 — Mask-level Protection (`M_prot`):** Tỷ lệ đối tượng/pixel địa lý được các guard Stage 1 (`T1`, `M4`, `U_nav`, `Thin-B0`, `G3`, `dense_guard`) khóa trực tiếp **trước Stage 2 XAI**.
2. **Tầng 2 — Final Permission (`K / L / R`):** Phân bố cuối cùng sau Stage 2 XAI (`KEEP`, `LIGHT`, `INPAINT`) — bắt buộc báo cáo riêng **`Inpaint leakage`** (`G ∩ R`, rủi ro xóa/bịa cấu trúc địa lý cao nhất) và **`Light exposure`** (`G ∩ L`, rủi ro đổi sáng thấp hơn nhưng có thể làm nhòe tương phản chữ/vạch sơn).
3. **Tầng 3 — Real Geographic Evidence Preservation (chỉ đo ở Stage 3 / Downstream):** Sai số ảnh sinh thực tế (LPIPS cục bộ trên `G`, DINOv3, StreetCLIP/classifier confidence drop, đánh giá trực quan) — **Stage 1 audit chỉ đo Tầng 1 và Tầng 2, không tự đồng nhất với Tầng 3!**

### 3.2. Bộ metric cụ thể theo nhóm địa lý

- **Road Marking** *(phân tách bắt buộc 7 lớp con: `white_line`, `yellow_line`, `faded_marking`, `wide_paint/crosswalk`, `road_arrow/symbol`, `painted_curb`)*:
  1. `Pixel Preservation Recall`: `|G_mk ∩ K| / |G_mk|` (và `Inpaint Leakage Rate = |G_mk ∩ R| / |G_mk|`, `Light Exposure Rate = |G_mk ∩ L| / |G_mk|`).
  2. `Boundary Preservation (BF-score @ tol=2px)`: độ khớp biên giữa `K` quanh `G_mk` và biên vạch sơn thật — nhạy với hiện tượng xén mép/răng cưa.
  3. `Centerline / Skeleton Length Recall`: tỷ lệ chiều dài trục tâm 1-pixel `skel(G_mk)` được bảo toàn trong `K` — không bị ảnh hưởng bởi độ dày nét sơn (giúp vạch kẻ hẹp quan trọng ngang mảng sơn rộng như `V-C33#6`!).
  4. `Connectivity Preservation`: tỷ số số thành phần liên thông của `G_mk ∩ K` trên `G_mk` (phát hiện lỗi cắt đứt vạch sơn thành nhiều đoạn rời) kết hợp `Road Keep CC Density` trên vùng đường nền `Road \ G_mk` (đo riêng fragmentation nền!).
- **Thin Structures (dây điện, cáp treo, cột mảnh trên nền trời):**
  1. `Length Recall`: `|skel(G_thin) ∩ K| / |skel(G_thin)|` (đo theo chiều dài thay vì diện tích pixel — khắc phục hoàn toàn việc dây rộng 1–2 px bị chìm trước `A7`!).
  2. `Connectivity Ratio`: số đoạn đứt gãy trên mỗi dây điện thật trong `K`.
  3. `Sky False-Protection Rate`: `|(M_thin \ dilate(G_thin, 3px)) ∩ Sky| / |Sky|` (kiểm soát trực tiếp chi phí khóa nhầm bầu trời/mây).
- **Physical Text, Signs, Vehicle/Person & UI (Object-Level):**
  1. `Object Protection Recall @ τ` (với `τ = 0.90` cho `text/sign/UI`, `τ = 0.80` cho `vehicle/person`): tỷ lệ instance `o ∈ O_GT` có `|o ∩ K| / |o| ≥ τ`.
  2. `Mean Protected Area Fraction`: trung bình `|o ∩ K| / |o|` theo từng đối tượng (mỗi biển hiệu / xe trọng số bằng nhau, không bị 1 xe lớn che lấp 5 biển chữ nhỏ!).
  3. `Object Inpaint Leakage Rate` (`∃ > 5%` diện tích đối tượng rơi vào `R`) & `Light Exposure Rate` (`> 10%` rơi vào `L`).

---

## 4. Chẩn đoán hồi cứu tính khả thi từ artifact Val-160 hiện có (Không giả lập GT!)

Từ [retrospective-metric-feasibility.csv](retrospective-metric-feasibility.csv) (tính trên 160 mask hiện có — chỉ nhằm ước lượng mật độ đối tượng & chi phí gán nhãn, **tuyệt đối không phải đánh giá chất lượng candidate**):
- **Độ phức tạp cảnh đường để ước lượng công vẽ Dense GT:**
  - `145/160` ảnh có `road` (trung bình `147,120 px/ảnh` ≈ `14.5%` khung hình).
  - `131/160` ảnh có marking candidate (`I6` trung bình `28.1` mảnh / trung vị `15` mảnh / `6,995 px` mỗi ảnh) → vẽ polygon/brush vạch sơn thật + 7 lớp con tốn trung bình **`8–12 phút/ảnh`**.
  - `92/160` ảnh có dây/cấu trúc mảnh (`Thin-B0` trung bình `2.3` thành phần, trung vị chiều dài proxy `31 px`, trung bình `195.5 px/ảnh`) → vẽ polyline dây điện tốn **`2–4 phút/ảnh`**.
  - `62/160` ảnh có `other_T1` (trung bình `0.7` mảnh/ảnh) và `90/160` ảnh có `vehicle` (trung vị `1`, trung bình `2.6` đối tượng/ảnh) → gắn bounding box / mask cho text, biển báo, xe/người, capture-car nadir và UI ngoài `U0` tốn **`5–8 phút/ảnh`**.
- **Tổng chi phí ước lượng cho Dense Subpanel `N = 48` ảnh (hoặc `N = 64` ảnh):** **`~15–25 phút/ảnh` → `12–20 giờ người` cho `48` ảnh (`16–26 giờ` cho `64` ảnh)** — hoàn toàn khả thi bằng 1 lần đầu tư và **dùng lại miễn phí cho mọi candidate `B_original`, `B_original_32`, `I0`, `I1`, `I6_noWF`, `I6` và cả Round 12**!
- **Thiếu dữ liệu cần bổ sung:** Hiện chưa có dense GT mask/polyline/box do con người vẽ độc lập trên tập ảnh mới; phải xây dựng ở bước khởi tạo validation mới trước khi chấm điểm candidate.
