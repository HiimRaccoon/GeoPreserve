# Experiment J — Case Study B09 (Åland)
## Giải phẫu hồi quy gián tiếp B09#4 (KEEP → INPAINT): Cơ chế hợp nhất thành phần liên thông (`too_small → merged`)

## 1. Bối cảnh và câu hỏi nghiên cứu (Q2, Q3, Q20)

Trong báo cáo gốc Round 11.6, tác giả từng tuyên bố `M4` có *"0 critical KEEP → INPAINT regressions"* trên tập kiểm toán 836 điểm. Tuy nhiên, kiểm toán pháp y Experiment A của Round 11.7 đã phát hiện **1 trường hợp hồi quy gián tiếp cực kỳ quan trọng bị bỏ sót**:

- **Điểm:** `B09#4` tại tọa độ native `(x=708, y=343)` (vạch sơn trắng đứt nét rất xa ở lề phải quốc lộ Åland, gần đường chân trời).
- **Nhãn mù (Round 11.6):** `TRUE_MARKING` (`confidence = medium`).
- **Tầng bảo vệ Stage 1:**
  - `M0_mark = False`, `M0_prot = False` (không nằm trong mask vạch đường lẫn `P_immutable` của `M0`!).
  - `M4_mark = False`, `M4_prot = False` (cũng không nằm trong mask bảo vệ Stage 1 của `M4` hay `I6`!).
- **Tầng quyền cuối Stage 2:**
  - `M0 / I0`: **`KEEP`**
  - `M4 / I1 / I6`: **`INPAINT`** (chuyển trực tiếp **2 bậc: `KEEP → INPAINT`** dù không hề mất Stage 1 protection trực tiếp!)

## 2. Cơ chế toán học & topo gây ra lật gián tiếp

Đối chiếu trực tiếp từ [region-correspondence.csv](region-correspondence.csv), [controlled-frozen-ctrl-replay.csv](controlled-frozen-ctrl-replay.csv) và ảnh phóng đại 1:1 [highlight_B09_pt4_distant_dash.jpg](../crops/highlight_B09_pt4_distant_dash.jpg):

| Vùng Stage 2 | Nhãn ngữ nghĩa | `I0` (Area / `too_small` / `u` / Cap) | `I1` (Area / `too_small` / `u` / Cap) | `I2 / I6` (Area / `too_small` / `u` / Cap) | Trạng thái |
|---|---|---|---|---|---|
| `r0008` | `road` (SAM2) | `192,076 px` / `False` / `0.0` / `INPAINT` | `202,395 px` / `False` / `0.0` / `INPAINT` | `202,193 px` / `False` / `0.0` / `INPAINT` | `1to1_geometry_change` (`IoU=0.940`) |
| **`d_s4_road_000`** | **`road` (Dense OneFormer)** | **`7,656 px` / `False` / `0.0` / `INPAINT`** | **`9,587 px` / `False` / `0.0` / `INPAINT`** | **`9,434 px` / `False` / `0.0` / `INPAINT`** | **`merged` (`IoU=0.799`, tăng `+1,931 px`!)** |
| `d_s4_road_002 → 001` | `road` (Dense) | `421 px` / `True` / `NA` / `KEEP` | `1,436 px` / `True` / `NA` / `KEEP` | `1,151 px` / `True` / `NA` / `KEEP` | `merged` (còn dưới ngưỡng `too_small`) |

### Chuỗi nhân quả chính xác

1. **Ở `I0 (M0)`:** Xung quanh tọa độ `(708, 343)` ở lề đường xa có các đốm nhiễu/giản nở vạch đường giả của `M0` bóp nghẹt (pinch-off) dải đường dense OneFormer sát mép đường thành các mảnh liên thông nhỏ rời rạc (`< 1,500 px`). Do chính sách **Conservative Missing-Evidence** của kiến trúc `S4_cons` (Round 11.3), mọi vùng dense mới có `too_small = True` (không đủ diện tích chạy XAI) đều được gán mặc định **`KEEP`**. Vì vậy `B09#4` được hưởng quyền `KEEP` **một cách ngẫu nhiên nhờ bị cô lập topo**, không phải nhờ Stage 1 nhận diện được vạch sơn xa đó!
2. **Ở `I1 (M4)` và `I6`:** Khi `M4` dọn sạch dải đốm nhiễu giả vạch đường lân cận dọc rìa đường nhựa (rút Road Keep CC của B09 từ `165` xuống `46–47`), cầu nối (bridge) giữa túi đường chứa `B09#4` và thành phần liên thông lớn `d_s4_road_000` được mở thông! Túi nhỏ `too_small` **hợp nhất (`merged`)** vào `d_s4_road_000` (diện tích tăng từ `7,656 px` lên `9,587 px`, `IoU = 0.799`, `u = 0.000`). Vì `d_s4_road_000` đã có điểm XAI `u = 0.000` (`INPAINT`), toàn bộ phần mới gộp vào — bao gồm cả `B09#4` — lập tức chuyển từ `KEEP` sang **`INPAINT`**!
3. **Kiểm chứng bằng Frozen-Control Replay:** Cả `r0008` và `d_s4_road_000` đều có `u = 0.000` bất biến ở mọi chế độ (`I0`, `I1 frozen_ctrl`, `I1 new_ctrl`). Do đó **`B09#4` là 100% hồi quy gián tiếp do thay đổi topo kết nối (connected-component merging)**, hoàn toàn không phải do biến động điểm XAI hay control sampling!

## 3. Ý nghĩa phương pháp luận

- Đây là lý do bắt buộc mọi vòng đánh giá từ Round 11.7 trở đi phải tách biệt hoàn toàn **Stage 1 Protection (`P`)** và **Final Stage 2 Permission (`K/L/R`)**, đồng thời ghi log riêng mọi chuyển đổi gián tiếp `indirect_s2_release` (`M0_prot=False, M4_prot=False, M0_cap=KEEP -> M4_cap ∈ {LIGHT, INPAINT}`).
- Trên thực tế trực quan của **B09**, toàn bộ các vạch đứt ở tiền cảnh và trung cảnh đều được `I6` bảo vệ cực kỳ sắc nét (tốt hơn hẳn `I0` bị 165 đốm polka-dot), còn `B09#4` là một chấm vạch đứt rộng chỉ ~4 px sát đường chân trời; tuy nhiên theo nguyên tắc trung thực khoa học, chúng tôi giữ nguyên nhãn `TRUE_MARKING` và phân loại B09 là **`CONDITIONAL`**.

![B09#4 Distant Dash 1:1 Crop](../crops/highlight_B09_pt4_distant_dash.jpg)
![B09 Forensic Diagnostic](../errata-round11-6/B09_point4_diagnostic.jpg)
