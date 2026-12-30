# Kiểm toán độ đầy đủ nhãn & Danh sách Human Review (`annotation-completeness-audit.md`)

> **NGUYÊN TẮC CỐT LÕI:** Phân biệt tuyệt đối giữa **AI Adjudication** (`AI_PASS1`, `AI_PASS2`, `AI_DUAL_ADJUDICATION`) và **Human Ground Truth** (`HUMAN_GROUND_TRUTH`). Toàn bộ `54` mục trong [human-review-queue.csv](human-review-queue.csv) đều để trống trường `human_label` chờ người dùng trực tiếp xác nhận trên [human-annotation-gallery.html](human-annotation-gallery.html).

---

## 1. Kiểm toán toàn bộ 3.200 điểm kiểm toán mù

| Nhóm trạng thái nhãn trên 3.200 điểm | Số điểm | Ghi chú nguồn gốc & tác động |
|---|---:|---|
| Điểm có nhãn xác nhận từ Pass-1 (không bất đồng, không `AMBIGUOUS`) | 3.034 | Gồm `2.910` điểm chưa vào R11.9 adj + `124` điểm đã được Alpha × Beta xác nhận (`116` exact + `8` group). |
| **Unresolved từ R11.9 (`AMBIGUOUS_FOR_HUMAN_REVIEW`)** | **20** | Alpha × Beta bất đồng nhóm hoặc có độ tin cậy `LOW` / `AMBIGUOUS`. |
| **Unresolved từ R11.8 Pass-1 bị sót ngoài R11.9 (`P1 = AMBIGUOUS`)** | **8** | **Xác nhận phát hiện của Codex!** Không lọt vào tập 144 điểm của R11.9 vì không nằm trong 640 điểm nhãn kép bất đồng critical hay top-weight marking/`A4`. |
| **Tổng điểm bất định cốt lõi bắt buộc Human Review (`P0`)** | **28** | Đủ 100% trong [human-annotation-gallery.html](human-annotation-gallery.html) (`P0_MANDATORY_UNRESOLVED_28`). |
| *Phát hiện bổ sung R11.10:* Pass-2 = `AMBIGUOUS` nhưng Pass-1 là nền | *14* | Ghi nhận đầy đủ trong [annotation-completeness-audit.csv](annotation-completeness-audit.csv); riêng **`V-D25#8`** (`w=1,935.5`, `B=KEEP → I0=LIGHT → I1=INPAINT → I6=LIGHT`) được đưa vào hàng đợi kiểm tra người dùng (`P2`). |

---

## 2. Chi tiết 8 điểm `AMBIGUOUS` của R11.8 bị sót ngoài 20 điểm R11.9

| Điểm | Tầng (`stratum`) | Tọa độ `(x, y)` | Trọng số HT | Pass-1 | Pass-2 | `B_orig` | `I0` | `I1` | `I6` | Tác động tiềm ẩn |
|---|---|---|---:|---|---|---|---|---|---|---|
| **`V-B19#15`** | `A7_nonroad_sky_bld_veg_bg` | `(694, 333)` | **`251,634.33`** | `AMBIGUOUS` | — | **`KEEP`** | **`LIGHT`** | **`LIGHT`** | **`LIGHT`** | **CỰC LỚN:** Nếu là critical, đẩy `All_Critical` HT `I6 − B_original` từ **`−5.03 pp` → `−8.27 pp` (`−3.24 pp`)**! |
| `V-A30#14` | `A7_nonroad_sky_bld_veg_bg` | `(153, 332)` | `208,484.00` | `AMBIGUOUS` | — | `KEEP` | `KEEP` | `KEEP` | `KEEP` | Trọng số cực lớn nhưng 4 variant cùng `KEEP` (chỉ pha loãng mẫu số nếu là critical). |
| `V-A26#12` | `A7_nonroad_sky_bld_veg_bg` | `(1505, 623)` | `127,178.43` | `AMBIGUOUS` | `ASPHALT` | `KEEP` | `KEEP` | `KEEP` | `KEEP` | 4 variant cùng `KEEP`; Pass-2 gọi `ASPHALT`. |
| `V-D01#12` | `A6_vehicle_person_imm` | `(894, 399)` | `4,692.00` | `AMBIGUOUS` | — | `KEEP` | `KEEP` | `KEEP` | `KEEP` | 4 variant cùng `KEEP`. |
| `V-D30#1` | `A2_thin_union` | `(892, 194)` | `1,592.00` | `AMBIGUOUS` | — | `KEEP` | `KEEP` | `KEEP` | `KEEP` | 4 variant cùng `KEEP`. |
| `V-A35#12` | `A6_vehicle_person_imm` | `(1347, 276)` | `334.50` | `AMBIGUOUS` | — | `KEEP` | `KEEP` | `KEEP` | `KEEP` | 4 variant cùng `KEEP`. |
| `V-C04#11` | `A6_vehicle_person_imm` | `(1404, 325)` | `149.00` | `AMBIGUOUS` | — | `KEEP` | `KEEP` | `KEEP` | `KEEP` | 4 variant cùng `KEEP`. |
| `V-D21#2` | `A2_thin_union` | `(1083, 198)` | `103.00` | `AMBIGUOUS` | — | `KEEP` | `KEEP` | `KEEP` | `KEEP` | 4 variant cùng `KEEP`. |

---

## 3. Phân tách đầy đủ Confirmed vs Unresolved vs Overturned Regressions (`I6 vs B_original`)

Dữ liệu đầy đủ tại [regression-classification.csv](regression-classification.csv) và biểu đồ `fig05`:

| Trạng thái phân định (`I6` vs `B_original`, mọi điểm từng là critical hoặc ambiguous) | `KEEP → INPAINT` (`HIGH_INPAINT`) | `KEEP → LIGHT` (`MODERATE_LIGHT`) | Danh sách điểm `K→R` chi tiết |
|---|---:|---:|---|
| **Confirmed Regression (AI Dual Adj.)** | **`6`** (`5` nguồn) | **`12`** (`10` nguồn) | `V-A34#18` (thin), `V-B13#8`, `V-B13#10`, `V-B22#6`, `V-B25#16` (capture car nadir), `V-D36#16` (nav X) |
| **Unresolved Regression (`AMBIGUOUS`, chờ Human GT)** | **`5`** (`3` nguồn) | **`5`** (`5` nguồn) | `V-B04#6`, `V-C02#6`, `V-C11#6`, `V-C11#9`, `V-C11#18` *(tất cả nằm quanh dải biên `U0` bottom-right!)* |
| **Label-Overturned to Background (AI Dual Adj.)** | **`3`** (`3` nguồn) | **`9`** (`8` nguồn) | `V-B18#16` (`COBBLESTONE`), `V-C37#16` (`ASPHALT`), `V-D03#7` (`ASPHALT`) |

---

## 4. Điểm có ảnh hưởng thống kê lớn nhất (`LOPO`) & Cấu trúc hàng đợi `54` điểm

Từ [top-influential-points.csv](top-influential-points.csv), các điểm có tác động đơn lẻ lớn nhất đến kết luận:
1. **`V-C33#6`** (`w = 103,866.5`, `TRUE_WIDE_PAINT`, `KEEP → LIGHT`): **ảnh hưởng LOPO `−25.67 pp`** trên `Marking I6 − I0` (bỏ ra → `+12.42 pp`) và `−1.40 pp` trên `All_Critical I6 − B_original`.
2. **`V-C38#14`** (`w = 216,290.0`, `TRUE_PHYSICAL_TEXT`, `B=KEEP → I0/I6=LIGHT`): **ảnh hưởng LOPO `−97.12 pp`** trên `Physical_Text I6 − B_original` và **`−2.97 pp`** trên `All_Critical I6 − B_original`!
3. **`V-B19#15`** (`w = 251,634.33`, `AMBIGUOUS` chưa phân xử, `B=KEEP → I0/I6=LIGHT`): nếu người dùng xác nhận là critical → đẩy `All_Critical I6 − B_original` từ **`−5.03 pp` xuống `−8.27 pp` (`−3.24 pp`)**.
4. **`V-B25#15`** (`w = 204,361.33`, `AMBIGUOUS` R11.9, `B=KEEP → I0/I6=LIGHT`) và **`V-D01#13`** (`w = 198,401.67`, `AMBIGUOUS` R11.9, `B=KEEP → I0/I6=LIGHT`) và **`V-C37#9`** (`w = 75,606.33`, `AMBIGUOUS` R11.9, `B=KEEP → I0=INPAINT → I6=LIGHT`): bộ ba điểm bất định trọng số lớn quyết định biên độ `Plausible Worst-Case` (`−14.11 pp` trên `All_Critical I6 − B_original`).
5. **`V-D01#5`** (`w = 24,905.0`, `LIGHT → KEEP`, ảnh hưởng `+6.56 pp` trên Marking `I6 − I0`), **`V-B08#7`** (`w = 62,704.0`), **`V-A30#8`** (`w = 46,825.7`), **`V-D11#14`** (`w = 243,913.3` trên `Thin`).

### Hướng dẫn thực hiện Human Annotation trên [human-annotation-gallery.html](human-annotation-gallery.html)
- Mở file `reports/phase5-refinement-round11-10/human-annotation-gallery.html` trực tiếp trên trình duyệt (offline hoàn toàn).
- **Giữ nguyên `Blind Mode: ĐANG BẬT`** trong lúc gắn nhãn toàn bộ **`28` điểm `P0`** (và khuyến nghị gắn nhãn thêm **`P1`** — các điểm AI-adjudicated có tác động LOPO lớn như `V-C33#6`, `V-C38#14`, 6 ca `K→R`).
- Dùng **Pixel Zoom `8×/16×` (nearest-neighbor)** kết hợp **tắt/bật Crosshair** để kiểm tra chính xác pixel trung tâm `(x, y)` cùng mã màu RGB *(lưu ý kỹ thuật: crop PNG và giá trị RGB được trích từ `viz/<sid>/orig_X.jpg` JPEG quality=88 đã lưu tại R11.8 vì PNG lossless gốc nằm trên UIT)*.
- Sau khi hoàn tất, nhấn **Export JSON** và **Export CSV** (`human-annotations-r11-10.json` / `.csv`) để nạp trực tiếp vào vòng kiểm định kế tiếp với `annotation_provenance = "HUMAN_GROUND_TRUTH"`.
