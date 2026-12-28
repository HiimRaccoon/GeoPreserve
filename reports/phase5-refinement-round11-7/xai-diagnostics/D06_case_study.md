# Experiment J — Case Study D06 (Guatemala)
## Hiệu ứng vách ngưỡng (Cliff Effect): Vì sao thay đổi chỉ +2.6% diện tích mặt đường lại gây Δu = −1.250 và lật cả con đường KEEP → LIGHT?

## 1. Bối cảnh và câu hỏi nghiên cứu (Q22, Q23, Q24)

Tại **D06 (Guatemala)**, mặt đường bê tông sáng (`r0001`) ở `I0` bị Stage 2 XAI khóa cứng ở `KEEP` (`u = 1.95105`, `E = 74.6%`). Khi chuyển sang `I1 (M4)`, mặt đường `r0001` gần như không đổi nhiều về hình dạng (`92,781 -> 95,208 px`, tăng chỉ **`+2.6%` diện tích**, `IoU = 0.88294`), nhưng điểm XAI lại lao dốc **`Δu = −1.25002`** xuống `0.70103`, khiến toàn bộ con phố lật từ `KEEP` sang `LIGHT` (`E` tăng vọt `+10.0 pp` lên `84.6%` ở `I1`, và `+8.1 pp` lên `82.7%` ở `I6`).

D06 là ca trọng tâm trả lời **Q24**: *Có những vùng nào hình dạng thay đổi rất ít (`IoU > 0.85`) nhưng permission cuối vẫn thay đổi mạnh?*

## 2. Đối chiếu định lượng & Controlled Frozen-Control Replay

Trích xuất trực tiếp từ [region-correspondence.csv](region-correspondence.csv), [score-delta.csv](score-delta.csv) và [controlled-frozen-ctrl-replay.csv](controlled-frozen-ctrl-replay.csv):

| Vùng Stage 2 | Nhãn ngữ nghĩa | Variant | Diện tích (px) | IoU vs I0 | Điểm `u` | Biên so với `τ_keep = 1.0` | Quyền cuối |
|---|---|---|---:|---:|---:|---:|---|
| `r0001` | `road` | `I0` (V4/M0) | 92,781 | 1.0000 | `1.95105` | `+0.95105` | `KEEP` |
| `r0001` | `road` | `I1` (Frozen I0 Ctrls) | 95,208 | 0.8829 | **`1.06754`** | **`+0.06754`** | **`KEEP`** (sát vách!) |
| `r0001` | `road` | `I1` (New I1 Ctrls) | 95,208 | 0.8829 | **`0.70103`** | **`−0.29897`** | **`LIGHT`** (vượt ngưỡng!) |
| `r0001` | `road` | `I2 / I4 / I6` | 77,427 | 0.7344 | **`0.34509`** | **`−0.65491`** | **`LIGHT`** |
| `r0006` | `sidewalk` | `I0 -> I1 -> I2` | 28,712 → 28,721 | 0.9995 | `0.00000` | `−1.00000` | `LIGHT` |

### Phương trình phân rã cộng tính chính xác (`I0 -> I1` trên `r0001`)

$$\Delta u_{\text{total}} = 0.70103 - 1.95105 = -1.25002$$

$$\Delta u_{\text{geometry}} = 1.06754 - 1.95105 = -0.88351 \quad (70.7\%)$$

$$\Delta u_{\text{control\_realization}} = 0.70103 - 1.06754 = -0.36651 \quad (29.3\%)$$

## 3. Kết luận khoa học

1. **Cơ chế hai bước đẩy qua vách ngưỡng:**
   - **Bước 1 (Geometry — 70.7%):** Dù diện tích chỉ tăng `+2.6%` (`IoU = 0.8829`), việc `M4` gỡ bỏ các đốm nhiễu sát biên bóng râm và lề đường làm thay đổi biên vùng bị làm mờ khi StreetCLIP đánh giá `r0001`, kéo `u` giảm mạnh từ `1.951` xuống sát mép vực `1.068` — **chưa đủ để lật permission** nếu giữ nguyên bộ control của `I0`!
   - **Bước 2 (Control Realization — 29.3%):** Chính việc đổi `mask_sha256` sinh bộ 32 area-matched controls mới đã đóng vai trò **giọt nước tràn ly** (`−0.367`), đẩy `u` từ `1.068 (KEEP)` xuống `0.701 (LIGHT)`!
2. **Đánh giá trực quan và thương mại đánh đổi của `I6`:**
   - Chuyển lòng đường bê tông trơn sang `LIGHT` thực tế là có lợi cho nhiệm vụ tổng hợp ban đêm (vì ngôi nhà xanh, xe bán tải đỗ và dây điện vẫn được bảo vệ an toàn).
   - **Tuy nhiên**, trong `I2/I6`, nhánh `D1` wide-white lại bắt nhầm **17,034 px** dải bê tông nắng gắt sát rìa bóng nhà (làm diện tích `r0001` co từ `95,208` xuống `77,427 px`, `E` giảm từ `84.6%` xuống `82.7%`). Điều này giải thích vì sao D06 mang nhãn đánh giá trực quan **`CONDITIONAL`**.
3. **Hàm ý cho Round 12 XAI:** D06 xác nhận rằng kể cả với **32 area-matched controls** (đã ổn định hơn nhiều so với 8 controls ở Round 11.3.1), **độ lệch thực hiện control (`±0.35` quanh ngưỡng `τ_keep = 1.0`) vẫn đủ khả năng lật cả một vùng đường gần 100,000 px** khi geometry thay đổi nhẹ!

![D06 Native 1:1 Crop](../crops/highlight_D06_stage2_trans.jpg)
![D06 Downstream Board C](../boards/D06_boardC_downstream.jpg)
