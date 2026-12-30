# Đánh giá lại mức độ sẵn sàng tích hợp Core Stage 1 (`integration-readiness-reassessment.md`)

> **TÀI LIỆU ĐÁNH GIÁ — KHÔNG SỬA CODE CORE, KHÔNG CHẠY GPU MỚI, KHÔNG CHUYỂN ROUND 12.**

## 1. Phán quyết cuối cùng cho `I6`

| Phương án | Chọn? | Lý do |
|---|---|---|
| `READY FOR INTEGRATION` | Không | Nhiều tiêu chí chưa đạt (`HG7` vacuous, `RT3` miss, `RT4`/`RT5` underpowered, hồi quy vs `B_original`). |
| `CONDITIONAL PASS` | **Hạ bậc (Rút lại từ R11.8)** | Phán quyết `CONDITIONAL PASS` của R11.8 dựa vào 4 tiền đề đã bị bác bỏ hoặc làm suy yếu ở R11.9 (`HG7 PASS`, `RT4 +7.47 pp PASS`, `RT5 +43.24 pp PASS`, và chưa đối chiếu đầy đủ với `B_original`). |
| **`HOLD FOR TARGETED VALIDATION`** | **CHỌN (CHÍNH THỨC)** | Phản ánh trung thực nhất: kiến trúc nền có giá trị thực rõ ràng (không `REJECT`), nhưng bằng chứng hiện tại **chưa đủ vững** để mở tích hợp core (ngay cả opt-in `refined_v2`) trước khi vá các lỗ hổng khu trú và hoàn tất kiểm chứng có mục tiêu. |
| `REJECT` | Không | Các thành phần cốt lõi (`S4_cons + M4 + U_nav + Thin-B0 + S3`) cho lợi ích thực chất, chi phí CPU cực thấp (`0.977 CPU-h`), và mọi điểm yếu phát hiện đều có nguyên nhân kỹ thuật rõ ràng, khắc phục trực tiếp được. |

---

## 2. Đánh giá lại giá trị từng module trong `I6` (Đặt lại thứ tự ưu tiên)

| Module | Đánh giá R11.8 | Đánh giá lại R11.9 | Quyết định đề xuất cho vòng targeted validation |
|---|---|---|---|
| **OneFormer `S4_cons` (`OF_640ap`, `τ=0.70`)** | Tích hợp bắt buộc | **Nguồn tăng coverage chính (+10.48 pp), NHƯNG cũng là nguồn chính của mức giảm an toàn vs `B_original` (`−4.35 pp` Adj HT)** vì lấp các vùng unsegmented chứa nadir xe chụp (`V-B13`, `V-B22`, `V-B25`, `V-C36`) và chữ cửa hiệu (`V-C38#14`). | **GIỮ — Bắt buộc bổ sung guard dải đáy xe chụp nadir (`y > 0.82 H`) trước khi tích hợp.** |
| **`M4` Road Marking (`I1`)** | Tích hợp bắt buộc | Tạo ra gần như **100%** mức tăng road editable (`+8.55 pp`) và giảm biên răng cưa (`−77.8/1k`), nhưng có rủi ro thả vạch sơn rộng màu nhạt như `V-C33#6` (mũi tên vàng trong hình oval). | **GIỮ — Bắt buộc kiểm chứng lại phân tầng trọng số `A4` và đánh giá bổ sung trên các biểu tượng sơn mặt đường rộng/màu vàng.** |
| **`Wide / Low-Sat / Faded Paint` (Exp D)** | Tùy chọn có cờ | **Điểm yếu lớn nhất về tỷ lệ lợi ích/chi phí của `I6` vs `I1`:** tăng nhẹ marking recall (`+2.03 pp` Set A HT, `[+0.23, +6.10]`; `+7.02 pp` Set A UW), **không cứu được `V-C33#6`**, không giảm `cc_per_mp_road` (`534.9` vs `534.3`), nhưng chiếm `645,126 px` trên `120/160` nguồn với **FP `73.91%` theo số component (`85.9%` theo diện tích trong 92 component lớn top-5)**. | **TẠM DỪNG / ĐÁNH GIÁ LẠI (so sánh `I1 + U_nav + Thin-B0 + S3` không có Exp D vs có Exp D đã hiệu chuẩn ngưỡng tương phản).** |
| **Post-XAI `U_nav`** | Tích hợp bắt buộc | **Module sạch nhất (`95.08%` precision, `58/61`, `0` mũi tên vật lý nhận nhầm)**, nhưng còn bỏ sót dấu X bán trong suốt (`V-A01`, `V-D27`, `V-D36`, `V-A14`, `V-C29`). | **GIỮ — Mở rộng nhẹ khả năng bắt crosshair X bán trong suốt & vá khe hở 10px `U0` ở Stage 0.** |
| **Post-XAI `Thin-B0` (OpenCV LSD)** | Tích hợp bắt buộc | Hiệu quả rõ ở cấp điểm có dây (`+31.0 pp` Set A UW / `+42.1 pp` Combined), tổn thất sky nhỏ (`−0.17 pp`), nhưng **Set A HT chỉ `+2.40 pp` (`src_ESS = 4.27`)** — cần thiết kế audit có kiểm soát trọng số nếu muốn chứng minh tác động dân số. | **GIỮ (tùy chọn cấu hình) — Khóa rõ estimator trước khi kiểm định lại.** |
| **Scene Eligibility `S3` (Routing-only)** | Tích hợp tầng routing | Vững (`158/160 = 98.75%`), chỉ bỏ sót `1` hầm tối (`V-D27`) và `1` FP hẻm phố (`V-D16`). | **GIỮ ở tầng routing — Bổ sung luật hầm tối cho `V-D27`.** |
| **Non-road OCR (Exp G, đang OFF)** | Loại bỏ | Phân xử mù phát hiện `V-C38#14` (chữ cửa hiệu, `w=216,290`, `B_orig=KEEP → I0/I6=LIGHT`), nâng số điểm chữ vật lý lên `5` (`4/5` KEEP, `1/5` LIGHT, `0` INPAINT). Không đủ bằng chứng để kết luận `OCR OFF` hoàn toàn an toàn, nhưng cũng chưa có `INPAINT` text nào. | **GIỮ TẮT tạm thời, nhưng bắt buộc kiểm toán lại `P_text_original` (đã vá bug) trên UIT và kiểm tra rủi ro chữ mặt tiền khi chạy Stage 3.** |

---

## 3. Lộ trình Targeted Validation đề xuất trước khi mở lại cổng tích hợp

Thay vì tích hợp ngay `I6` hay bỏ toàn bộ hướng đi, đề xuất lộ trình **4 bước kiểm định mục tiêu ngắn gọn (chưa thực thi trong Round 11.9)**:

1. **Bước 1 — Human Spot-Check `20` điểm `AMBIGUOUS_FOR_HUMAN_REVIEW` ngay trên [adjudication-gallery.html](adjudication-gallery.html):**
   - Người dùng review thủ công 20 điểm (mất ~5–10 phút, có thể bật *Blind Review Mode*), đặc biệt `V-C37#9` (`w=75,606`), `V-B25#15` (`w=204,361`), `V-C02#6` / `V-C11#6/#9/#18` (khe `U0`), `V-B02#17`, `V-C24#6` (`w=71,928`), `V-D01#13` (`w=198,402`) để chốt nhãn ground truth của con người.
2. **Bước 2 — 3 bản vá khu trú tối thiểu (`Stage 1 candidate v2.1`, không thay đổi Stage 2 XAI):**
   - *(a)* Vá khe hở 10px giữa minimap và nút `GUESS` ở lớp UI guard (`U_guard` / Stage 0), triệt tiêu cụm `V-C02` / `V-C11`.
   - *(b)* Bổ sung guard dải đáy xe chụp Google Street View (`y > 0.82 H`, nơi OneFormer gán `road` nhưng GDINO/SAM2 không gán `road` + dấu hiệu blur/thân xe), xử lý cụm `V-B13` / `V-B22` / `V-B25` / `V-C36`.
   - *(c)* Tách riêng cấu hình so sánh **`I6_noWF` (`I1 + U_nav + Thin-B0 + S3`)** với **`I6`** để quyết định dứt khoát có giữ `wide_or_faded_new` hay không (và xem xét bắt biểu tượng sơn màu vàng rộng kiểu `V-C33#6`).
3. **Bước 3 — Kiểm định thống kê đủ lực (Targeted Audit Redesign trên tập nguồn độc lập mới hoặc tái kiểm toán trên UIT):**
   - Chạy lại audit `P_text_original` bằng `extract_original_text_t1_mask()` đã sửa trên metadata Stage 1 UIT để khép cổng `HG7` không rỗng.
   - Sửa thiết kế lấy mẫu kiểm toán marking/thin: phân bổ điểm tỷ lệ theo diện tích tầng (`Neyman / PPS allocation`) thay vì cố định `2 điểm/ảnh` trong `A4_road_released_union` để loại bỏ hiện tượng 1 điểm mang `28%` tổng trọng số và đạt **`src_ESS ≥ 25`** cho cả `marking` và `thin`. Khóa rõ estimator (HT-ratio + ngưỡng CI) trong pre-registration.
   - Nếu muốn tách nhân quả Stage 1 vs 32-controls, chạy bổ sung 1 ô factorial nhỏ (`I6` với `8 controls`, CPU/GPU nhẹ trên một lát cắt cố định).
4. **Bước 4 — Mini Stage 3 Generation Impact Check (trước khi chạm Phase 6):**
   - Vì `66.5%` mức tăng editable của `I6 vs B_original` là `Light-only` (trong khi R4.2 đặt `S_L = 0`), chạy đối chứng **Stage 3 R4.2 generation** trên một tập nhỏ (`20–40` slot) so sánh **`B_original` vs `I6_noWF` vs `I6`** (đo LPIPS, DINOv3, Depth, visual weather diversity và geographic preservation) để kiểm chứng xem `+4.21 pp Inpaint + 8.36 pp Light` có thực sự tạo ra cải thiện ảnh sinh xứng đáng với đánh đổi `−5 pp` critical recall hay không.
