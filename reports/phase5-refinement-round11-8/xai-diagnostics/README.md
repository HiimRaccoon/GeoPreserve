# Experiment J — Chẩn đoán ổn định Stage 2 XAI & Controlled Frozen-Control Replay (Round 11.8)

Thư mục này chứa toàn bộ bằng chứng định lượng và 15 hồ sơ phân tách nhân quả (`representative-cases/*.md`) cho **Experiment J** trên **160 ảnh nguồn unseen độc lập** (không thay đổi thuật toán Stage 2 XAI; chỉ chẩn đoán).

## 1. Tổng hợp ổn định theo 3 cặp biến thể (`5,520–5,531` vùng Stage 2)

| Cặp so sánh | Tổng vùng | Vùng bit-identical | Vùng đổi hình học | Vùng vượt ngưỡng K/L/R | Số nguồn có lật ngưỡng | Tổng pixel lật | Vùng nhạy cảm cao (`IoU≥0.80`) | Gộp vùng nhỏ (`B09-type`) | Vùng `τ < 0.005` | Vùng `I_raw < 0` | Median `|Δu|` | P95 `|Δu|` | Lật kèm đổi control |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`I0 → I1`** | 5,520 | 4,713 (85.4%) | 623 | 78 | 50 / 160 | 5,171,487 | 48 | 94 | 1,302 | 921 | 0.0374 | 2.3662 | 58 / 78 (74.4%) |
| **`I1 → I6`** | 5,531 | 5,122 (92.6%) | 409 | 44 | 28 / 160 | 1,893,800 | 44 | 2 | 1,300 | 919 | 0.0237 | 1.0009 | 25 / 44 (56.8%) |
| **`I0 → I6`** | 5,531 | 4,689 (84.8%) | 683 | **83** | **46 / 160 (28.8%)** | **4,467,408** | **46** | **86** | **1,300 (23.5%)** | **919 (16.6%)** | **0.0420** | **2.2873** | **51 / 83 (61.4%)** |

## 2. Controlled Frozen-Control Replay trên 15 nguồn tác động cao nhất (`34` vùng đổi hình học)

Để tách bạch nguyên nhân lật ngưỡng giữa **(a) thay đổi hình học mask Stage 1** ($\Delta_{\text{geom}}$) và **(b) tái bốc mẫu control ngẫu nhiên do `mask_sha256` đổi** ($\Delta_{\text{ctrl}}$), chúng tôi chạy chẩn đoán cô lập trên top 16 nguồn tác động lớn nhất (15 nguồn có vùng ghép cặp hợp lệ, tổng `34` vùng trong [controlled-replay.csv](controlled-replay.csv)):

- **Chủ yếu do hình học (`geometry`):** **`22 / 34` (`64.7%`)** — ví dụ kinh điển [V-A36](representative-cases/V-A36.md) (`r0007` road, `IoU = 0.9773`, `u(I0) = 0.00` nhảy vọt lên `u(I6, frozen I0 ctrl) = 20.57` ngay cả khi **đóng băng hoàn toàn** tập 32 control của `I0`!).
- **Chủ yếu do tái tạo control (`control_realization`):** **`7 / 34` (`20.6%`)** — ví dụ kinh điển [V-A25](representative-cases/V-A25.md) (`r0002` road, `IoU = 0.9889`, `u(I0) = 0.763`, giữ nguyên control `I0` chỉ đổi nhẹ sang `0.848` (`+0.085`), nhưng khi hash `mask_sha256` đổi sinh tập control mới thì nhảy vọt lên `18.017` (`+17.17`) và lật `LIGHT → KEEP`!).
- **Thiếu điểm chứng cứ (`missing_u`):** **`5 / 34` (`14.7%`)**.

![XAI IoU vs Delta u](../figures/fig15_xai_iou_vs_delta_u.png)
![Controlled Replay Attribution](../figures/fig16_controlled_replay_attribution.png)

## 3. Danh sách 15 hồ sơ phân tách nhân quả

| Sample | Country | Cond | File |
|---|---|---|---|
| `V-A09` | Faroe Islands | A | [V-A09.md](representative-cases/V-A09.md) |
| `V-A12` | Greenland | A | [V-A12.md](representative-cases/V-A12.md) |
| `V-A25` | Montenegro | A | [V-A25.md](representative-cases/V-A25.md) |
| `V-A30` | Palestine | A | [V-A30.md](representative-cases/V-A30.md) |
| `V-A36` | Uganda | A | [V-A36.md](representative-cases/V-A36.md) |
| `V-A38` | Ukraine | A | [V-A38.md](representative-cases/V-A38.md) |
| `V-B12` | Eswatini | B | [V-B12.md](representative-cases/V-B12.md) |
| `V-B16` | Greenland | B | [V-B16.md](representative-cases/V-B16.md) |
| `V-B35` | Serbia | B | [V-B35.md](representative-cases/V-B35.md) |
| `V-C14` | Eswatini | C | [V-C14.md](representative-cases/V-C14.md) |
| `V-D10` | Dominican Republic | D | [V-D10.md](representative-cases/V-D10.md) |
| `V-D16` | Hong Kong | D | [V-D16.md](representative-cases/V-D16.md) |
| `V-D21` | Jordan | D | [V-D21.md](representative-cases/V-D21.md) |
| `V-D37` | Ukraine | D | [V-D37.md](representative-cases/V-D37.md) |
| `V-D38` | United Arab Emirates | D | [V-D38.md](representative-cases/V-D38.md) |

## 4. Hàm ý kiến trúc

1. **Bất ổn Stage 2 là hiện tượng mang tính hệ thống (28.8% nguồn unseen bị lật ngưỡng khi chỉ tinh chỉnh vạch đường):** không phải ngoại lệ cục bộ của 40 ảnh Dev.
2. **Cả hai cơ chế đều có thực:** 64.7% đến từ độ nhạy phi tuyến của tỷ số chuẩn hóa `u = I / τ` khi mẫu số `τ < 0.005` (`23.5%` tổng số vùng!), và 20.6% đến từ việc khóa seed control theo `mask_sha256` nguyên mảng (chỉ lệch 1% pixel đã đổi hoàn toàn tập 32 control).
3. **Kế hoạch cải tiến hậu Round 11.8 (chưa sửa trong Round này):** cần xem xét `spatial/centroid-anchored CRN` và sàn chuẩn hóa `τ_floor` trong một vòng thiết kế Stage 2 riêng có pre-registration trước khi bỏ cơ chế conservative fallback.
