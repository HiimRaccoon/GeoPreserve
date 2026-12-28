# Experiment J — Stage 2 XAI Stability & Pre- vs Post-XAI Placement Diagnostics

Thư mục này lưu toàn bộ dữ liệu chẩn đoán tương ứng vùng (region correspondence), biến động điểm bằng chứng XAI (`Δu`), vượt ngưỡng (`threshold crossings`), nguồn gốc control (`control-mask-provenance`), hợp nhất/tách vùng (`merge/split`), thực thi đối chứng đóng băng control (`controlled-frozen-ctrl-replay`) và 3 nghiên cứu tình huống chuyên sâu (`C05`, `D06`, `B09`).

## 1. Tổng hợp định lượng toàn bộ 40 slot (`xai-stability-summary.csv`)

So sánh đối chiếu giữa **Hậu-XAI (Post-XAI, `I1`, `I2/I4/I6`)** và **Tiền-XAI (Pre-XAI, `I4-P`)** trên cùng 40 slot B3:

| Variant | Vị trí đặt `U_nav` + `Thin-B0` | Tổng vùng S2 | Vùng bất biến | Vùng thay đổi | Merged | Split | Mean IoU (changed) | Mean `\|Δu\|` | **Permission Flips** | **Threshold Crossings** | High-Sens Regions | Control Changed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `I1` (M4) | Post-XAI (chỉ sửa marking) | 1,375 | 1,182 | 193 | 27 | 11 | 0.6056 | 0.1387 | **10** | **10** | 29 | 71 |
| `I2 / I4 / I6` | **Post-XAI** (khuyến nghị) | 1,391 | 1,171 | 220 | 23 | 36 | 0.5915 | 0.1731 | **12** | **12** | 30 | 76 |
| **`I4-P`** | **Pre-XAI** (BỊ LOẠI) | 1,417 | 1,099 | **318** | 23 | **87** | 0.5924 | **0.2292** | **33 (`2.75×`!)** | **34 (`2.83×`!)** | **45** | **144 (`1.89×`!)** |

### Kết luận kiến trúc then chốt (trả lời Q16)

Đặt các guard bảo vệ mảnh (`Thin-B0` dây điện trên bầu trời và `U_nav` chevron trên đường) vào **trước Stage 2 (`I4-P`)** cắt vụn các vùng bầu trời/đường thành mảnh nhỏ (`Split` nhảy vọt từ `36 -> 87`, `2.42×`), khiến số lần thay đổi control tăng gần gấp đôi (`76 -> 144`) và **làm số lần lật permission Stage 2 tăng vọt `2.75×` (`12 -> 33`)** mà **không tăng thêm 1 điểm recall nào** (thậm chí làm giảm nhẹ `E` từ `59.64%` xuống `59.60%`, `p_holm = 0.089`). Do đó, **bắt buộc giữ toàn bộ các guard cộng thêm (`U_nav`, `Thin-B0`, và tùy chọn `OCR3`) ở tầng POST-XAI** (như `I4/I6`).

## 2. Phân rã nguyên nhân từ Controlled Frozen-Control Replay (`C05`, `D06`, `B09`)

| Case Study | Vùng trọng tâm | `IoU` | `u(I0)` | `u(I1, frozen I0 ctrl)` | `u(I1, new ctrl)` | `Δ_geometry` | `Δ_control` | Quyền `I0 → Frozen → I1` | Cơ chế chi phối |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| [C05_case_study.md](C05_case_study.md) | `r0007` (road) | 0.5674 | 0.000 | 0.766 | 1.102 | `+0.766 (69.5%)` | `+0.336 (30.5%)` | `INPAINT → LIGHT → KEEP` | Geometry + Control đẩy qua `τ_keep=1.0`; `I2/I6` trả lại `0.557 (LIGHT)` |
| [D06_case_study.md](D06_case_study.md) | `r0001` (road) | 0.8829 | 1.951 | 1.068 | 0.701 | `−0.884 (70.7%)` | `−0.367 (29.3%)` | `KEEP → KEEP → LIGHT` | Geometry kéo sát vách `1.068`, Control đẩy lật sang `LIGHT` dù diện tích chỉ `+2.6%` |
| [B09_case_study.md](B09_case_study.md) | `d_s4_road_000` | 0.7986 | 0.000 | 0.000 | 0.000 | `0.000` | `0.000` | `INPAINT → INPAINT → INPAINT` | **Hợp nhất topo (`too_small → merged`)** kéo điểm `B09#4` từ `KEEP → INPAINT` |

## 3. Chỉ mục Artifact trong thư mục

- [region-correspondence.csv](region-correspondence.csv) — Ánh xạ đầy đủ vùng Stage 2 `I0 ↔ {I1, I2, I4-P}` kèm diện tích, IoU, `too_small`, merge/split.
- [score-delta.csv](score-delta.csv) — Biến động điểm `Δu`, khoảng cách tới ngưỡng `τ_keep = 1.0` và trạng thái đổi control.
- [threshold-crossings.csv](threshold-crossings.csv) — Toàn bộ vùng băng qua ngưỡng `τ_keep` hoặc `τ_light`.
- [control-mask-provenance.csv](control-mask-provenance.csv) — Truy nguyên hash mask vùng và hash tập 32 area-matched controls.
- [merge-split-analysis.csv](merge-split-analysis.csv) — Thống kê hợp nhất/tách vùng theo từng slot và biến thể.
- [indirect-permission-transitions.csv](indirect-permission-transitions.csv) — Pixel chuyển đổi permission gián tiếp ngoài vùng sửa Stage 1.
- [high-sensitivity-regions.csv](high-sensitivity-regions.csv) — Các vùng có `IoU >= 0.85` nhưng `|Δu| >= 0.25` hoặc lật permission (trả lời Q24).
- [controlled-frozen-ctrl-replay.csv](controlled-frozen-ctrl-replay.csv) — Kết quả thực nghiệm GPU chạy lại StreetCLIP với tập control `I0` bị đóng băng hoàn toàn.
