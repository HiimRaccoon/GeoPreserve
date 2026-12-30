# GeoCERA Phase 5 — Round 11.9: Tóm tắt điều hành (Executive Summary)

**Phán quyết cuối cùng cho ứng viên `I6`:** **`HOLD FOR TARGETED VALIDATION`** *(hạ bậc từ `CONDITIONAL PASS` của Round 11.8; KHÔNG `READY FOR INTEGRATION`, KHÔNG `CONDITIONAL PASS`, KHÔNG `REJECT`).*

## 1. Bối cảnh & Phương pháp kiểm toán

Round 11.9 kiểm toán độc lập toàn bộ bằng chứng định lượng, nhãn kiểm toán mù, bất biến bảo vệ và diễn giải khoa học của Round 11.8 dựa **100% trên artifact lịch sử đã khóa của Val-160** (không chạy GPU mới, không submit UIT, không tuning `I6`, giữ nguyên toàn bộ báo cáo và CSV gốc của Round 11.8).

Để tránh thiên kiến xác nhận (không mặc định Codex đúng và không bảo vệ kết luận R11.8 bằng mọi giá), Round 11.9 thực hiện:
- Tính toán lại độc lập toàn bộ ma trận chuyển trạng thái, ESS điểm/nguồn, Top-1/Top-5 weight share, LOSO, và **source-clustered / country-clustered bootstrap 95% CI** (`seed = 118042`, `B = 10,000`).
- **Phân xử mù độc lập kép (`Dual Blind Adjudication`, Alpha × Beta)** trên **144 điểm** bất đồng / trọng số lớn / hồi quy nghiêm trọng bằng ảnh RGB 3 tỷ lệ (`80px / 180px / 480px`), ẩn hoàn toàn `sample_id`, variant, permission, trọng số và nhãn Pass-1/Pass-2 (độ đồng thuận Alpha vs Beta: Fine `κ = 0.811`, Group `κ = 0.852`, **Marking `κ = 0.909`**, xác nhận `124/144`, gắn cờ **`20/144 AMBIGUOUS_FOR_HUMAN_REVIEW`** kèm gallery cho người kiểm tra thủ công). Lưu ý rõ: phân xử mù AI đa phiên bản không thay thế ground truth của con người.

## 2. Kết luận từng phản biện của Codex

| # | Phản biện của Codex | Phán quyết R11.9 | Bằng chứng xác minh độc lập |
|---|---|---|---|
| **C1** | Hồi quy an toàn `I6` so với production `B_original`: `12` K→L, `11` K→R (`8` nguồn), `11` cứu về K; Set A HT `All_Critical` giảm `88.84% → 82.78%` | **CONFIRMED** | Khớp 100% số liệu Pass-1 (`−6.06 pp`, CI `[−13.00, −1.09]`). Sau phân xử mù kép (`Adjudicated_Strict`): `12` K→L (`10` nguồn), `6` K→R (`5` nguồn), `11` cứu về K; Set A HT = **`88.68% → 83.65%` (`−5.03 pp`, CI `[−12.53, +0.29]`)**. Phần lớn mức giảm (`−4.35 pp`) phát sinh ở bước `B_original → I0` (OneFormer dense fallback). |
| **C2** | Bất đồng nhãn kép marking (`9` cả hai / `7` P1 / `12` P2); riêng lật `V-C33#6` (`w=103,866.5`) kéo `I6−I0` HT từ `+7.47 pp` xuống `−11.64 pp` (Pass-2 640: `−14.31 pp`) | **CONFIRMED (và tăng mạnh sau phân xử mù)** | Khớp 100% phép tính. Quan trọng hơn, **cả hai phân xử viên mù Alpha & Beta đều xác nhận `V-C33#6` (`ADJ_054`) là vạch sơn vàng hình oval có mũi tên vẽ trên đường**, không phải asphalt! Sau phân xử mù kép, `I6 − I0` Set A HT = **`−13.25 pp`, 95% CI `[−44.84, +26.79 pp]`** (`src_ESS = 8.24`, riêng `V-C33` chiếm `28.1%` trọng số). |
| **C3** | `P_text_original = 0` trên `160/160` nguồn & `mask_text_orig.png` rỗng toàn bộ | **CONFIRMED (lỗi đo lường / export ở R11.8, khiến HG7 vô hiệu)** | Lỗi code tại `scripts/refinement_round11_8.py:259` dùng tập khớp chính xác có dấu gạch dưới (`street_sign`, `traffic_sign`, ...) trong khi GroundingDINO sinh nhãn có khoảng trắng (`written text`, `shop sign`, `street sign`, `traffic sign`). Không phải lỗi làm mất mask T1 trong pipeline (`P_other_T1` vẫn bảo vệ `437,081 px` trên `62/160` nguồn, `0 px` mất trong `mask_final_K.png`), **nhưng `HG7 = PASS` trên mask rỗng là vô hiệu**; đồng thời với `OCR OFF`, phân xử mù phát hiện `V-C38#14` (chữ cửa hiệu, `w=216,290`) bị `B_orig=KEEP → I0/I6=LIGHT`. |
| **C4** | Suy yếu năng lực thống kê (ESS thấp) & nhập nhằng estimator cho `Marking` và `Thin` (Combined `+43.24 pp` vs Set A HT `+2.42 pp`, `ESS = 4.25`) | **CONFIRMED** | `Thin` Set A HT `I6−I0 = +2.40 pp` (Adj, `src_ESS = 4.27`, Top-5 = `90.6%`), không đạt `+5.0 pp`; `Combined` trộn Set B targeted (phi xác suất) nên không suy rộng cho tổng thể. `Marking` Set A HT `src_ESS = 8.24`, CI rộng `71.6 pp` xuyên sâu qua biên `−3.0 pp`. |
| **C5** | Lỗi quy gán `controlled-replay.csv`: `7/22` vùng `geometry` có `d_geom = d_ctrl = 0` do điều kiện `>=` | **CONFIRMED (+ 2 lỗi phụ)** | Phân loại lại 34 vùng: **`14` geometry-dominant (41.2%)**, **`6` control-dominant (17.6%)**, **`2` mixed/tie (5.9%)**, **`7` no_effect (20.6%)**, **`5` missing_u (14.7%)**. Chỉ **`22/34` vùng thực sự đổi permission** (`12` geom-only, `6` ctrl-only, `4` missing_u). Ngoài ra phát hiện tên cột ghi nhầm `I1` (thực chạy `I6_base`) và `12/34` vùng có rủi ro tính hợp lệ khi tái sử dụng offset control trên mask biến dạng mạnh (`IoU < 0.50`). |
| **C6** | Diễn giải nhân quả Stage 1 (83.4%) vs 32-ctrl (16.6%), tỷ trọng `Light` (`66.5%`), giá trị `I6 vs I1` và tính đại diện của FP `73.91%` ở `wide_or_faded_new` | **CONFIRMED** | Thiếu ô factorial `I6/S4_cons` với `8 controls`; `66.5%` mức tăng editable (`+8.36/+12.56 pp`) là `Light` (ít tác động thực tế trong R4.2 do `S_L=0`); `I6` gần như không tăng editable/giảm CC so với `I1` (`58.75%` vs `58.84%`, `534.9` vs `534.3`); `92` component `wide_or_faded_new` lấy mẫu thiên lệch top-5 lớn nhất (`6.9%` tổng diện tích `645,126 px`, FP diện tích = `85.9%` trong 92 component). |

## 3. Lý do chọn `HOLD FOR TARGETED VALIDATION`

- **Không giữ `CONDITIONAL PASS`:** Sau kiểm toán, chỉ còn **`8/9` Hard Gates PASS** (`HG7` là `VACUOUS_UNVERIFIED_DIRECTLY`) và chỉ **`2` Research Targets PASS trọn vẹn** (`RT2`, `RT6`), `1 PASS_WITH_CAVEAT` (`RT1`), `1 MISS` (`RT3`), và **`2 UNDERPOWERED / AMBIGUOUS`** (`RT4` marking NI = `−13.25 pp` Adj, `RT5` thin Set A HT = `+2.40 pp`).
- **Không `REJECT`:** Nền tảng `S4_cons + M4 + U_nav + Thin-B0 + S3` vẫn mang lại lợi ích rõ rệt về phủ chỉnh sửa (`+12.56 pp`), mặt đường (`+18.75 pp`), giảm biên răng cưa (`−53.7%`), precision `U_nav` (`95.08%`), `S3` (`98.75%`), chi phí CPU rất thấp (`0.977 CPU-h`), và recall marking không trọng số Set A vẫn đạt `96.49%` (`+8.77 pp`). Mọi lỗi an toàn phát hiện đều có nguyên nhân khu trú và khắc phục trực tiếp được trước một vòng kiểm định mục tiêu ngắn.

## 4. Liên kết nhanh

- Báo cáo chi tiết: [README.md](README.md) · Đối chiếu bằng chứng: [evidence-reconciliation.md](evidence-reconciliation.md)
- Báo cáo bất định thống kê: [statistical-uncertainty-report.md](statistical-uncertainty-report.md) · Ma trận tiêu chí: [updated-acceptance-matrix.md](updated-acceptance-matrix.md)
- Đánh giá lại sẵn sàng tích hợp: [integration-readiness-reassessment.md](integration-readiness-reassessment.md)
- Gallery offline: [index.html](index.html) · [adjudication-gallery.html](adjudication-gallery.html) · [safety-regression-gallery.html](safety-regression-gallery.html)
