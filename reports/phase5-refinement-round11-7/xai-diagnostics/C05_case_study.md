# Experiment J — Case Study C05 (Northern Mariana Islands)
## Phân rã nguyên nhân lật Stage 2 XAI: Vì sao M4/I1 làm tụt −14.8 pp Editable và I2/I6 đảo ngược lại +25.9 pp?

## 1. Bối cảnh và câu hỏi nghiên cứu (Q21, Q23)

Tại Round 11.6, biến thể `M4` (tương ứng `I1` trong Round 11.7) giải phóng một lượng lớn đốm polka-dot giả vạch đường trên mặt đường nhựa rộng của **C05 (Northern Mariana Islands)** ở Stage 1, nhưng đầu ra cuối Stage 2 lại chứng kiến **toàn bộ lòng đường nhựa chính lật từ `INPAINT` sang `KEEP`**, khiến tỷ lệ editable `E(Ω\U0)` tụt mạnh từ **66.1% (`I0`) xuống 51.3% (`I1`, −14.8 pp)**.

Câu hỏi cốt lõi của Experiment J: **Cú lật cực đoan này là do lỗi Stage 1, do thay đổi hình học mask đầu vào Stage 2, hay do đổi tập control ngẫu nhiên (CRN hash mới theo `mask_sha256`)?**

## 2. Đối chiếu định lượng Region Correspondence & Controlled Frozen-Control Replay

Dữ liệu trích xuất trực tiếp từ [region-correspondence.csv](region-correspondence.csv), [score-delta.csv](score-delta.csv) và [controlled-frozen-ctrl-replay.csv](controlled-frozen-ctrl-replay.csv):

| Vùng Stage 2 | Nhãn ngữ nghĩa | Variant | Diện tích (px) | IoU vs I0 | Trạng thái Topo | Điểm `u` | Quyền cuối | Ghi chú |
|---|---|---|---:|---:|---|---:|---|---|
| `r0007` | `road` | `I0` (V4/M0) | 142,105 | 1.0000 | `baseline` | `0.00000` | `INPAINT` | Bị đục 215 mảnh polka-dot |
| `r0007` | `road` | `I1` (Frozen I0 Ctrls) | 250,411 | 0.5674 | `1to1_geometry_change` | **`0.76646`** | **`LIGHT`** | Giữ nguyên 32 control của `I0`! |
| `r0007` | `road` | `I1` (New I1 Ctrls) | 250,411 | 0.5674 | `1to1_geometry_change` | **`1.10247`** | **`KEEP`** | Vượt ngưỡng `τ_keep = 1.0`! |
| `r0007` | `road` | `I2 / I4 / I6` | 248,140 | 0.5726 | `1to1_geometry_change` | **`0.55724`** | **`LIGHT`** | Giảm `u` dưới `1.0` -> mở lại đường! |
| `d_s4_road_000` | `road` (dense) | `I0 -> I1 -> I2` | 36,346 → 38,858 → 38,316 | 0.935 / 0.948 | `merged` | `0.00000` | `INPAINT` | Ổn định hoàn toàn |

### Phương trình phân rã cộng tính chính xác (`I0 -> I1` trên `r0007`)

$$\Delta u_{\text{total}} = u(I_1, C_{I_1}) - u(I_0, C_{I_0}) = 1.10247 - 0.00000 = +1.10247$$

$$\Delta u_{\text{geometry}} = u(I_1, C_{I_0}) - u(I_0, C_{I_0}) = 0.76646 - 0.00000 = +0.76646 \quad (69.5\%)$$

$$\Delta u_{\text{control\_realization}} = u(I_1, C_{I_1}) - u(I_1, C_{I_0}) = 1.10247 - 0.76646 = +0.33601 \quad (30.5\%)$$

## 3. Kết luận khoa học

1. **C05 KHÔNG phải lỗi bảo vệ của Stage 1:** Ngược lại, Stage 1 `M4/I1` đã dọn sạch rất tốt hơn 108,000 px đốm polka-dot trên mặt đường nhựa (`142,105 -> 250,411 px`).
2. **Nguyên nhân chính là biến động hình học Stage 2 (`69.5%`) cộng hưởng với thay đổi thực hiện control (`30.5%`):** Khi mặt đường `r0007` tăng diện tích thêm `+76.2%` (`IoU = 0.5674`), việc che mờ toàn bộ vùng đường liền khối (thay vì vùng đường bị đục rỗ) làm thay đổi đáng kể phân phối log-odds StreetCLIP so với baseline (`u: 0.000 -> 0.766`, đổi `INPAINT -> LIGHT` ngay cả khi **đóng băng 100% tập 32 control của `I0`**!). Tiếp theo, vì `mask_sha256` thay đổi, seed CRN sinh ra bộ 32 control mới, tạo thêm cú hích `+0.336` đẩy `u` từ `0.766` vượt qua vách ngưỡng `τ_keep = 1.0` lên `1.102` -> khóa cứng cả mặt đường thành `KEEP`!
3. **Vì sao `I2 / I4 / I6` đảo ngược ngoạn mục (`51.3% -> 77.2%`, `+25.9 pp` vs `I1`, `+11.1 pp` vs `I0`)?** Khi nhánh `D1/D2/D3` tinh chỉnh lại một phần vạch lề và mặt đường (`250,411 -> 248,140 px`, lệch chỉ `0.9%` diện tích!), `u` hạ xuống `0.55724` (`< 1.0`), đưa toàn bộ mặt đường về `LIGHT` mượt mà (thậm chí an toàn hơn `INPAINT` của `I0`) đồng thời `Thin-B0` khóa chặt `3,990 px` dây điện trên trời!
4. **Hàm ý cho Round 12 XAI:** Hai thay đổi cực nhỏ (`250,411` vs `248,140 px`, chênh `< 1%` diện tích) lại tạo ra chênh lệch `u` từ `1.102 (KEEP)` xuống `0.557 (LIGHT)` — bằng chứng thực nghiệm trực tiếp cho thấy cơ chế **CRN theo `mask_sha256`** và **ngưỡng cứng `τ_keep = 1.0`** có độ nhạy bất liên tục (cliff effect) cần được nghiên cứu ổn định hóa (ví dụ: control bất biến theo hình học thô hoặc phân vùng lưới ổn định) ở Round 12.

![C05 Native 1:1 Crop](../crops/highlight_C05_wires_and_road.jpg)
![C05 Downstream Board C](../boards/C05_boardC_downstream.jpg)
