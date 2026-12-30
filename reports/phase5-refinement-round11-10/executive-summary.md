# GeoCERA Phase 5 — Round 11.10: Tóm tắt điều hành (Executive Summary)

**Trạng thái chính thức của `I6`:** **GIỮ NGUYÊN `HOLD FOR TARGETED VALIDATION`** *(theo Round 11.9; không tuning `I6`, không tích hợp core, không triển khai bản vá trong vòng này, không chạy GPU/UIT mới).*

## 1. Xác minh độc lập toàn bộ phát hiện mới của Codex trên 3.200 điểm

Mọi phép tính của Codex đối với Round 11.9 được kiểm chứng độc lập và **khớp chính xác 100%**:

| Hạng mục kiểm chứng | Kết quả Codex | Xác minh độc lập R11.10 | Ý nghĩa khoa học |
|---|---|---|---|
| Điểm `AMBIGUOUS` từ R11.8 còn sót ngoài 20 điểm R11.9 | `8` điểm | **KHỚP CHÍNH XÁC (`8` điểm Pass-1)** → tổng **`28` điểm bất định cốt lõi** *(cộng thêm `14` điểm Pass-2 `AMBIGUOUS` nơi Pass-1 là nền, gồm `V-D25#8` `K→L`)* | `V-B19#15` (`w = 251,634.33`, `B=KEEP → I0/I1/I6=LIGHT`) bị bỏ sót vì Pass-1=`AMBIGUOUS` nhưng không nằm trong 640 điểm nhãn kép. |
| `Adjudicated_Strict` Marking HT `I6 − I0` | `−13.25 pp` | **KHỚP (`77.02% − 90.27% = −13.25 pp`)** | CI `[−44.84, +26.79 pp]`, `src_ESS = 8.24`, `Gini = 0.602`. |
| Chỉ đổi `V-C33#6` thành `ASPHALT` (Marking HT `I6 − I0`) | `+12.42 pp` | **KHỚP (`99.81% − 87.39% = +12.42 pp`)** | **Một điểm đơn lẻ gây dao động `25.67 pp`!** |
| Nếu `V-B19#15` là critical (`All_Critical` HT `I6 − B_original`) | `−5.03 pp → −8.27 pp` | **KHỚP (`−5.03 pp → −8.27 pp`, tức `−3.24 pp`)** | Một điểm chưa phân xử làm dịch chuyển toàn cục `All_Critical` tới `−3.24 pp` (biên worst-case của 28 điểm lên tới **`−14.11 pp`**). |
| Các ca `K→R` (`B_original=KEEP → I6=INPAINT`) | `6` confirmed + `5` unresolved | **KHỚP (`6` confirmed AI-adj + `5` unresolved `AMBIGUOUS` + `3` overturned background)** | Còn `5` ca `K→R` (`V-B04#6`, `V-C02#6`, `V-C11#6/#9/#18`) và `5` ca `K→L` (`V-B19#15`, `V-B25#15`, `V-D01#13`, `V-C37#9`, `V-B02#17`) đang chờ **Human Ground Truth**. |

## 2. Công cụ Human Ground-Truth Annotation sẵn sàng bàn giao

Đã xây dựng **[human-annotation-gallery.html](human-annotation-gallery.html)** (offline 100%, `0` CDN, `54` điểm gồm đủ **`28` điểm bất định bắt buộc (`P0`)** + **`26` điểm ảnh hưởng LOPO / `K→R` lớn nhất (`P1/P2`)**):
- **Ảnh toàn cảnh** (`overview`), **Crop native 1:1** (`160×160 PNG` lossless từ `orig_X.jpg`), **Pixel-level Nearest-Neighbor Zoom** (`4× / 8× / 16×` trên HTML5 `<canvas>`), **Crosshair bật/tắt không che pixel trung tâm**, tọa độ `(x, y)` + RGB pixel gốc.
- **Blind Mode bật mặc định** (ẩn `sample_id`, variant, permission, weight, nhãn AI) + chọn nhãn, đánh dấu `Uncertain`, lưu tự động và **Export JSON/CSV** gắn nhãn `annotation_provenance = "HUMAN_GROUND_TRUTH"`. **Tuyệt đối không tự xác nhận thay người dùng.**

## 3. Phát hiện cốt lõi về thiết kế lại Evaluation & Sample Size

Mô phỏng hồi cứu trực tiếp trên diện tích tầng thực tế của 160 ảnh `Val-160` và mô phỏng Monte Carlo (`4,000` lượt, `seed = 118042`) chứng minh:
1. **R11.8 Fixed/Image Point Sampling bị vỡ trọng số cấu trúc:** `w_max / w_min` đạt `11,290×` (`A4`), `62,174×` (`A6`), khiến power cho `Marking NI (−3 pp)` chỉ **`5.2%`** ở `N = 160`!
2. **Pooled PPS thuần không giải quyết được lớp hẹp hiếm (`Marking`):** PPS đưa `w_max/w_min → 1.0×` và tăng `All_Critical` ESS (`52 → 101`), nhưng lại làm **giảm `Marking` ESS xuống `5.9`** (vì vạch sơn chỉ chiếm `< 0.5%` diện tích ảnh). **Pooled Neyman** (`n_h ∝ A_h √(p_h(1−p_h))`) nâng `Marking` ESS lên `35.7` và `All_Critical` ESS lên `147.7` ở cùng ngân sách `2,400` điểm, nhưng **vẫn chỉ đạt `~18–29%` power** cho biên hẹp `−3 pp` do phương sai lấy mẫu điểm trong ảnh và không đo được độ dài / biên / kết nối.
3. **`Reserve-24` KHÔNG ĐỦ:** Chỉ phủ `19/63` quốc gia, cận trên Clopper–Pearson cho `0/24` lỗi lên tới **`11.73%`**, power `Marking NI` dưới **`30%`** ngay cả với dense mask. Tuy nhiên pool Train hoàn toàn chưa chạm tới còn tới **`1,123` nguồn** (`55` quốc gia, `991` Medium + `132` Tail).
4. **Kiến trúc đánh giá tối ưu & khả thi nhất cho GeoCERA (Hybrid 3-Tier):**
   - **Tier 1 — Dense Ground-Truth Subpanel (`N = 48–96` ảnh phân tầng đường/dây/chữ, người vẽ mask/polyline/box độc lập với mọi candidate, `DEFF = 1.0`):** Cho phép đo trực tiếp pixel recall, boundary, centerline/length, connectivity, Light/Inpaint leakage với **`84.7%` power ở `N = 96`** cho `Marking NI (−3 pp)` (tài sản benchmark dùng lại nhiều vòng!).
   - **Tier 2 — Pooled Neyman Probability Point Audit (`N = 96–120` nguồn mới tinh, `~1,800` điểm, `max(w)/min(w) ≤ 12×`):** Bảo đảm ước lượng không chệch toàn cục `All_Critical` (`src_ESS ≥ 65`) và hạ cận trên `0/N` lỗi `K→R` xuống **`≤ 3.07%` (`N=96`) / `≤ 2.47%` (`N=120`)**.
   - **Tier 3 — Targeted Failure & Area-Stratified Component Audit:** Tách riêng hoàn toàn khỏi HT, vá thiên lệch top-5 diện tích của R11.8 ở `wide_or_faded_new`.

## 4. Phản biện độc lập cả Codex lẫn Round 11.9

- **Phản biện R11.9:** R11.9 bỏ sót `8` điểm Pass-1 `AMBIGUOUS` (nhất là `V-B19#15` `w=251,634.33`) và đề xuất dùng PPS/Neyman point sampling để đạt `src_ESS ≥ 25` — mô phỏng R11.10 chứng minh **PPS thuần thực tế làm giảm ESS của marking xuống `5.9`** và **point sampling thuần không bao giờ đo được độ dài/biên/kết nối vạch sơn và dây điện**.
- **Phản biện Codex:** Mọi con số Codex chỉ ra đều chính xác và cực kỳ giá trị, nhưng **việc chỉ bổ sung human annotation cho 28 điểm bất định trên Val-160 KHÔNG thể "cứu" Val-160 thành tập validation đủ lực hay độc lập** — vì Val-160 đã bị nhiễm chẩn đoán, trọng số HT lịch sử vẫn lệch `26×–175×` (`Gini = 0.60–0.82`), và ngay cả khi con người xác nhận 28 điểm, một điểm `V-C33#6` vẫn chi phối `25.67 pp`. Giải pháp triệt để là hoàn tất 28 nhãn người trên Val-160 để **đóng hồ sơ chẩn đoán**, sau đó dùng **tập validation mới (`N = 96`) với thiết kế Hybrid 3-Tier** cho các candidate đã vá.

## 5. Liên kết nhanh

- [README.md](README.md) · [annotation-completeness-audit.md](annotation-completeness-audit.md) · [evaluation-methodology-comparison.md](evaluation-methodology-comparison.md)
- [proposed-validation-protocol.md](proposed-validation-protocol.md) · [sample-size-power-analysis.md](sample-size-power-analysis.md) · [recommended-roadmap-and-technical-direction.md](recommended-roadmap-and-technical-direction.md)
- **Interactive Human Gallery:** [human-annotation-gallery.html](human-annotation-gallery.html) · [index.html](index.html)
