# Định hướng kỹ thuật & Lộ trình cho vòng tiếp theo (`recommended-roadmap-and-technical-direction.md`)

> **CHỈ PHÂN TÍCH VÀ ĐỀ XUẤT — TUYỆT ĐỐI CHƯA IMPLEMENT TRONG ROUND 11.10.**
> Không thêm threshold mới theo ca quan sát trên `Val-160` mà thiếu phân tích rủi ro overfitting.

---

## 1. Phân tích kỹ thuật 5 hạng mục cho vòng tiếp theo

### 1.1. Supplemental UI Protection tại Stage 1 (Giữ nguyên Stage 0 & dataset UI-masked đã khóa!)
- **Vấn đề quan sát (`V-C02#6`, `V-C11#6/#9/#18`, `V-B04#6`):** Có một dải hẹp ~`10 px` ở góc dưới-phải nằm ngoài hình chữ nhật `U0` đã khóa của Stage 0 (giữa mép dưới minimap và mép trên nút `GUESS`), nơi `M4/I6` thả blob marking cũ làm lộ `INPAINT`.
- **Thiết kế đề xuất (tuyệt đối không sửa Stage 0 hay tái tạo dataset UI-masked!):**
  - Áp dụng **Supplemental UI Guard `U_supp`** ngay tại tầng **Stage 1 (`U_guard_v2 = U0 ∪ U_supp`)**, chỉ mở rộng bảo vệ bổ sung theo **hình học tương đối với chính mask `U0` hiện hữu** (ví dụ: *morphological vertical bridge / closing* chỉ nối các khe hẹp `≤ 14 px` giữa các thành phần rời rạc của `U0` nằm trong góc bottom-right `x ≥ 0.80 W, y ≥ 0.85 H`!).
  - **Phân tích nguy cơ overfitting:** Khác với việc hard-code tọa độ pixel của `V-C02`/`V-C11`, phép đóng hình thái giữa các khối `U0` hiện có là **bất biến theo độ phân giải và vị trí hộp UI**, chỉ chạm diện tích cực nhỏ (`< 0.1%` ảnh) và phản ánh đúng bản chất hình học cố định của giao diện GeoGuessr. Cần kiểm chứng trên toàn bộ `1,323` mask `U0` trước khi khóa để bảo đảm không ăn lấn sang đường thực ở các tỷ lệ khung hình khác nhau.

### 1.2. Nadir / Capture-Car Guard có điều kiện (KHÔNG blanket Keep toàn bộ dải đáy ảnh!)
- **Vấn đề quan sát (`V-B13#8/#10`, `V-B22#6`, `V-B25#16`, `V-C36#10`):** Mũi/giá nóc/vùng mờ hình học của xe thu thập Google Street View ở đáy ảnh bị OneFormer gán nhầm `road`, chuyển từ `B_original = KEEP` (unsegmented) sang `I0/I6 = LIGHT/INPAINT`.
- **Vì sao KHÔNG được blanket Keep toàn bộ dải đáy (`y > 0.82 H`):** Đáy khung hình chứa phần lớn **tiền cảnh mặt đường gần camera** — nơi quan trọng nhất để tạo hiệu ứng mặt đường ướt (Condition B) và phản chiếu ánh sáng đêm (Condition D). Khóa cứng toàn bộ dải đáy sẽ làm mất ~`25–35%` diện tích road editable!
- **Thiết kế đề xuất có điều kiện (Conditional Nadir Guard):**
  - Chỉ kích hoạt trên **vùng dense-fallback OneFormer gán `road` mà GDINO/SAM2 KHÔNG gán `road`** (`M_of_road \ M_gdino_road`) nằm chạm biên đáy ảnh (`connected component` tiếp xúc `y = H − 1` và nằm trong băng tâm đáy `0.25 W ≤ x ≤ 0.75 W, y ≥ 0.80 H`), **đồng thời** thỏa ít nhất một dấu hiệu vật lý độc lập với màu đường: (i) **độ mờ Gaussian/blur nhân tạo đặc trưng của Google nadir** (phương sai Laplacian cục bộ thấp bất thường so với dải đường kế cận phía trên `0.65 H..0.78 H`), HOẶC (ii) **màu thân xe có độ bão hòa/phản xạ kim loại khác biệt rõ** so với mặt đường phía trên (`ΔE_Lab` lớn) + biên cong đối xứng tâm.
  - **Phân tích nguy cơ overfitting:** Tuyệt đối **không chọn ngưỡng `ΔE_Lab` hay ngưỡng Laplacian bằng cách fit trên 4 ảnh `V-B13/B22/B25/C36`**! Phải kiểm tra phân bố Laplacian ratio trên toàn tập `Dev-40 + Val-160` (so sánh ảnh có xe chụp vs ảnh đường nhựa phẳng trơn/bóng đổ sạch) và khóa ngưỡng bảo thủ (ưu tiên không khóa nhầm mặt đường sạch), sau đó kiểm chứng trên `Val-New-96` độc lập hoàn toàn.

### 1.3. Ablation trực diện `I6` vs `I6_noWF` (`I1 + U_nav + Thin-B0 + S3`)
- **Cơ sở dữ liệu R11.9/R11.10:** `wide_or_faded_new` (Exp D) đóng góp rất ít vào marking recall (`+2.03 pp` Set A HT, không cứu được `V-C33#6`), không giảm thêm `cc_per_mp_road` (`534.9` vs `534.3`), nhưng lại tạo `645,126 px` trên `120/160` nguồn với **`73.91%` FP component (`85.9%` diện tích FP trong 92 component lớn)**.
- **Đề xuất:** Đưa cả **`I6_noWF`** và **`I6`** vào ma trận kiểm định độc lập `Val-New-96`. Nếu `I6_noWF` vượt trội về tỷ lệ recall/FP và độ sạch đường nền, loại bỏ hoàn toàn Exp D để kiến trúc Stage 1 gọn nhẹ, ít tham số và ít rủi ro overfitting hơn. *(Nếu vẫn muốn bảo vệ biểu tượng sơn vàng lớn như `V-C33#6`, phải thiết kế bộ lọc chromaticity vàng riêng ở vòng phát triển có phân tích overfitting, không mở rộng nhánh nền xám/trắng đang gây 74% FP.)*

### 1.4. Khép cổng `HG7` bằng Metadata Stage 1 trên UIT
- Chạy **1 script CPU-only đọc metadata `shared/segment`** trên UIT (không cần GPU!) áp dụng hàm `extract_original_text_t1_mask()` đã vá ở `round11_9.py` lên `Val-160` (và `Val-New-96`) để:
  1. Đo chính xác số nguồn & số pixel của riêng `written text` / `shop sign` / `street sign` / `traffic sign` / `license plate` bên trong `P_other_T1`,
  2. Xác nhận `loss_px == 0` với trạng thái `PASS_NON_VACUOUS` (thay vì `VACUOUS_EMPTY_MASK`),
  3. Đo độ phủ thực tế của GroundingDINO trên chữ vật lý (so với human boxes ở Tier 1 `Val-New-96`) để đánh giá trung thực rủi ro `OCR OFF` (như ca `V-C38#14`).

### 1.5. Thiết kế Mini Stage 3 Generation Impact Check (chỉ chạy SAU KHI candidate Stage 1 đạt cổng!)
- **Vì sao bắt buộc có bước này trước khi chạm Phase 6:** `66.5%` mức tăng editable của `I6 vs B_original` là `Light-only` (`+8.36 pp` vs `+4.21 pp Inpaint`), trong khi R4.2 khóa `S_L = 0`. Nếu `+12.56 pp` editable không tạo ra cải thiện thực sự về đa dạng thời tiết ở Stage 3, việc chấp nhận rủi ro an toàn tăng thêm so với `B_original` là không xứng đáng!
- **Thiết kế đề xuất:** Trên **`32–40` slot** (`8–10` ảnh × `4` condition `A/B/C/D`, tái sử dụng noise seed cố định R4.2), chạy Stage 3 R4.2 cho đúng **`3` biến thể: `B_original`, `B_original_32`, và candidate thắng (`I6_noWF` hoặc `I6_v2.1`)** (~`96–120` ảnh sinh; tái sử dụng toàn bộ `B_original` đã có nếu trùng slot!). Đo:
  - LPIPS, DINOv3, Depth Consistency, Keep Error (`= 0`), Road Texture Ratio, Grid Seam Residual,
  - **Local LPIPS / DINOv3 riêng trên vùng `Light` mới mở vs vùng `Inpaint` mới mở** (trả lời trực tiếp câu hỏi `66.5% Light` có giá trị thực tế hay không!),
  - Direct visual blind A/B comparison về weather realism và geographic preservation.

---

## 2. Lộ trình đề xuất & Dự toán chi phí tính toán + nhân lực

| Giai đoạn | Nội dung chính | Chi phí con người | Chi phí tính toán (UIT) | Cổng dừng (Gate) |
|---|---|---|---|---|
| **GĐ 0 (Ngay sau R11.10)** | Người dùng gắn nhãn **`28` điểm `P0`** (và tùy chọn `P1`) trên [human-annotation-gallery.html](human-annotation-gallery.html), Export JSON/CSV | **~20–45 phút** | `0 GPU-h` (chạy script local cập nhật báo cáo) | Khóa Human Ground Truth cho `Val-160` + phê duyệt Protocol `Val-New-96`. |
| **GĐ 1 (R11.11 — Phát triển khu trú & `HG7`)** | Chạy audit CPU `HG7` trên UIT; cài đặt & kiểm thử trên `Dev-40 + Val-160` (tập chẩn đoán): `U_supp`, `Conditional Nadir Guard`, và `I6_noWF` vs `I6` | ~2–4 giờ review | `~0.1 CPU-h` (HG7) + `~1.5 GPU-h` (`mig1-18`) | Đóng băng cấu hình ứng viên v2.1; khóa pre-registration `Val-New-96` trước inference. |
| **GĐ 2 (R11.12 — Independent Validation `Val-New-96`)** | Rút `N = 96` nguồn mới từ `1,123` pool Train; người vẽ **Tier 1 Dense GT (`48–64` ảnh)** + **Tier 2 Pooled Neyman (`1,920` điểm)** + **Tier 3 Area-Stratified Components**; chạy đánh giá 6 candidate (`B_orig`, `B_orig_32`, `I0`, `I1`, `I6_noWF`, `I6`) | **~16–24 giờ** *(tài sản GT tái sử dụng nhiều vòng!)* | **`~3.0–3.5 GPU-h`** trên `mig1-18` (giảm 40% so với `5.07 GPU-h` của 160 ảnh!) | Đạt `100%` Hard Gates (gồm `HG7` không rỗng) + `P1–P4` ở cả Confirmed & Worst-Case Bound. |
| **GĐ 3 (Mini Stage 3 Impact Check)** | Chạy R4.2 generation trên `32–40` slot (`B_orig` vs `B_orig_32` vs candidate thắng), đo tác động thực tế của `Light` vs `Inpaint` & review trực quan | ~2–3 giờ visual review | **`~1.5–2.0 GPU-h`** trên `mig1-18` | Xác nhận lợi ích sinh ảnh vượt trội đánh đổi an toàn → Mở cổng tích hợp opt-in `refined_v2`! |

**Tổng chi phí UIT dự kiến cho cả lộ trình GĐ 1–3:** chỉ **`~6–7 GPU-h` trên `mig1-18`** (nhỏ hơn một đợt chạy Phase 6) nhưng giải quyết triệt để mọi khuyết điểm thống kê và an toàn của R11.8/R11.9!
