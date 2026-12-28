# Kiểm toán Độ tin cậy Gán nhãn Round 11.6 (`annotation-reliability.md`)

## 1. Xác minh lại thống kê lịch sử

- **Tổng điểm kiểm toán mù Round 11.6:** `836` điểm trên `39/40` slot có mặt đường/vỉa hè (`D07` là pháo đài lịch sử không có mặt đường; `40/40` nguồn duy nhất, `0` trùng lặp nguồn giữa các slot).
- **Phân tách thực tế theo split:**
  - `Calibration_12` (`12` nguồn): **`232` tổng điểm** (`211` điểm nhị phân `pos+neg` gồm `24` vạch/sơn thật + `187` nền, cộng `9` `UI` và `12` `OTHER_PROTECTED`). Báo cáo Round 11.6 cũ ghi `"211 điểm"` là số điểm nhị phân `pos+neg`, chưa nêu rõ tổng `232` điểm trong CSV.
  - `Locked_Eval_28` (`28` nguồn): **`604` tổng điểm** (`522` điểm nhị phân `pos+neg` gồm `58` vạch/sơn thật + `464` nền, cộng `42` `UI` và `40` `OTHER_PROTECTED`). Báo cáo Round 11.6 cũ ghi `"522 điểm"` là số điểm nhị phân `pos+neg`, chưa nêu rõ tổng `604` điểm trong CSV.
- **Kiểm toán lặp lại 20% (`blinded-double-annotations.csv`):** `n = 167` điểm -> `agreement = 1.0000`, `Cohen's kappa = 1.0000`.
- **Kiểm toán thành phần (`component-level-audit.csv`):** `n = 120` thành phần (`62` released dưới `M5`, `58` retained dưới `M5`).

## 2. Đánh giá phương pháp luận & Giới hạn bắt buộc công khai

1. **Intra-rater consistency, KHÔNG phải independent human validation:** Cả vòng 1 (`836` điểm) lẫn vòng 2 (`167` điểm) trong Round 11.6 đều do **cùng một tác nhân AI (single-agent visual reviewer)** thực hiện trong cùng một phiên làm việc. Do đó `kappa = 1.0000` chỉ phản ánh độ ổn định lặp lại nội bộ (*intra-rater test-retest consistency*), **tuyệt đối không phải** độ đồng thuận giữa các chuyên gia con người độc lập (*inter-rater human agreement*).
2. **Đánh giá nguy cơ rò rỉ thông tin & ngữ cảnh phiên:** Mặc dù 6 sheet vòng 2 đã ẩn tên biến thể, ẩn mask, ẩn `sample_id` và `point_index` (chỉ gán ID ngẫu nhiên `P001..P167`), nhưng việc thực hiện trong cùng phiên khiến người/tác nhân đánh giá vẫn giữ ngữ cảnh hình ảnh vừa xem từ vòng 1 (hiệu ứng ghi nhớ ngắn hạn — *session memory carryover*), đồng thời cùng chia sẻ các thiên lệch nhận thức hệ thống (*shared systematic bias*).
3. **Không suy diễn `kappa = 1.0` thành độ chính xác ground truth tuyệt đối:** Nếu một điểm mơ hồ (ví dụ vạch xa có độ tương phản yếu như `B09#4` `confidence=medium`, hoặc tường đá sát lề đường `C09#7/#15/#20`) bị gán nhãn nhất quán theo cùng một quy tắc cảm tính ở cả hai vòng, `kappa` vẫn bằng `1.0` ngay cả khi nhãn có thể gây tranh luận giữa hai chuyên gia con người.
4. **Hàm ý cho Round 11.7 & Round 11.8:** Round 11.7 giữ nguyên 100% nhãn lịch sử Round 11.6 (không sửa nhãn để ép giảm lỗi!), bổ sung phân tích nhạy cảm cho điểm `confidence=medium` (`B09#4`), thiết kế bộ kiểm toán mới `>= 800` điểm độc lập phân tách rõ tầng xác suất và tầng failure mục tiêu, và khuyến nghị kiểm chứng với người đánh giá con người độc lập trên tập unseen ở Round 11.8.
