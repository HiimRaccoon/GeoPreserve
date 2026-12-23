# Phase 5 — Generation Refinement Round 4 (Strength Calibration & XAI Ablation trên 40 slot B3 đã khóa)

> [!NOTE]
> Toàn bộ thí nghiệm Round 4 được triển khai trong namespace thử nghiệm độc lập (`src/geocera/experimental/round4.py`, `scripts/refinement_round4.py`, `scripts/refinement_round4_gallery.py`, `tests/unit/test_round4_experimental.py`), kế thừa nguyên vẹn `round3.py`. Không sửa `GeoCERA_Architecture_Pipeline_VI.md`, `docs/specs.md`, `docs/plan.md`, `docs/tasks.md`, `configs/base.json` (SHA-256 `09fdfda7...`), core pipeline hay bất kỳ artifact nào của Phase 4 / G0 / Round 1 / Round 2 / Round 3. Chưa tích hợp model mới, chưa chạy full generation, pilot hay classifier.

---

## 1. Thiết kế thí nghiệm & Công thức hiệu chuẩn Strength

Trên đúng **40 slot B3 đã khóa** (`reports/phase5-qualitative-b3/sample.jsonl`, SHA-256 `ea2a1fba73da9628db641eee4f6bcfeb2e5588e4d5a9ee59dfe7004a78df681a`), cả 4 biến thể giữ nguyên `u_norm = clip(u / 0.5, 0, 1)`, fallback bảo thủ khi thiếu `u` (`u_norm = 1.0 ⇒ s = 0.0`), `Keep`/`Light only = 0.0`, Neumann Spatial Smoothing, true Differential Diffusion (SD1.5 Inpainting 9 kênh + ControlNet Depth 4 kênh + DPM-Solver++ 50 bước), Light-aware Compositing 24px, prompt G1, CFG `7.5`, ControlNet scale `0.90`, source, routing, seed và độ phân giải native `1536×662`:

| Biến thể | Công thức Strength vùng `Inpaint` (`R`) | `sky/cloud` | `road` | `sidewalk` | Diffusion mới | Tái sử dụng `.npz` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **R4.0 (Baseline)** | Tái sử dụng nguyên **R3.3** ($s_{\max}(1 - u_{\text{norm}})^{1.0}$) | `[0.00, 0.80]`, $\gamma=1.0$ | `[0.00, 0.35]` | `[0.00, 0.30]` | **0/40** | **40/40** (từ R3.3) |
| **R4.1 (Semantic-only)** | Giữ quyền `K/L/R` từ XAI, **bỏ XAI modulation** khỏi strength | cố định `0.80` | cố định `0.35` | cố định `0.30` | **23/40** | **17/40** (khi $u=0$) |
| **R4.2 (Bounded Adaptive)** | $s_{\min} + (s_{\max} - s_{\min})(1 - u_{\text{norm}})^{1.0}$ | **`[0.45, 0.80]`**, $\gamma=1.0$ | `[0.00, 0.35]` | `[0.00, 0.30]` | **19/40** | **21/40** (khi sky $u=0$ hoặc không có sky) |
| **R4.3 (Nonlinear Adaptive)** | $s_{\max}(1 - u_{\text{norm}})^{\gamma}$ (không floor) | `[0.00, 0.80]`, **$\gamma=0.5$** | `[0.00, 0.35]`, $\gamma=1.0$ | `[0.00, 0.30]`, $\gamma=1.0$ | **19/40** | **21/40** (khi sky $u=0$ hoặc không có sky) |

---

## 2. Phân bố Strength & Active Denoising Steps theo vùng ngữ nghĩa

Chi tiết đầy đủ theo từng điều kiện lưu tại [strength-distribution.csv](strength-distribution.csv).

| Biến thể | `sky` (`n=31`) $S$ / Steps | `cloud` (`n=12`) $S$ / Steps | `road` (`n=18`) $S$ / Steps | `sidewalk` (`n=2`) $S$ / Steps | `Latent steps` (40 slot) | `Inpaint mean steps` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **R4.0** | `0.6610 [0.03..0.80]` / `32.76` | `0.7303 [0.04..0.80]` / `36.32` | `0.3168 [0.01..0.35]` / `15.32` | `0.2578 [0.23..0.30]` / `12.41` | `29.50 ± 12.75` | `25.68 ± 11.80` |
| **R4.1** | `0.8000 [0.80..0.80]` / `40.00` | `0.8000 [0.80..0.80]` / `40.00` | `0.3500 [0.35..0.35]` / `17.00` | `0.3000 [0.30..0.30]` / `15.00` | `34.75 ± 9.88` (`+5.25`) | `31.79 ± 10.03` (`+6.11`) |
| **R4.2** | **`0.7392 [0.46..0.80]` / `36.69`** | **`0.7695 [0.47..0.80]` / `38.34`** | `0.3168 [0.01..0.35]` / `15.32` | `0.2578 [0.23..0.30]` / `12.41` | `31.88 ± 10.88` (`+2.38`) | `28.60 ± 10.40` (`+2.92`) |
| **R4.3** | `0.7077 [0.16..0.80]` / `35.11` | `0.7524 [0.18..0.80]` / `37.44` | `0.3168 [0.01..0.35]` / `15.32` | `0.2578 [0.23..0.30]` / `12.41` | `30.95 ± 11.65` (`+1.45`) | `27.46 ± 11.05` (`+1.79`) |

- Strength bầu trời `sky` theo từng điều kiện (`R4.0 → R4.3 → R4.2 → R4.1`):
  - **A (Âm u):** `0.6173 → 0.6818 → 0.7201 → 0.8000` (`30.55 → 33.80 → 35.69 → 40.00` steps)
  - **B (Mưa nhẹ):** `0.6160 → 0.6989 → 0.7195 → 0.8000` (`30.43 → 34.66 → 35.76 → 40.00` steps)
  - **C (Chạng vạng):** `0.6227 → 0.6731 → 0.7224 → 0.8000` (`30.77 → 33.25 → 35.77 → 40.00` steps)
  - **D (Đêm):** `0.7815 → 0.7902 → 0.7919 → 0.8000` (`38.95 → 39.43 → 39.47 → 40.00` steps)

![Tổng quan hiệu chuẩn Strength Map R4.0–R4.3 trên 6 ca có u bầu trời cao](highlights/strength-calibration-overview.jpg)

---

## 3. Kết quả định lượng (Mean ± Std và Paired Delta so với R4.0 & R3.0)

Đầy đủ bảng số nằm tại [summary.csv](summary.csv), [per-slot.csv](per-slot.csv) (240 dòng) và [xai-ablation-r40-vs-r41.csv](xai-ablation-r40-vs-r41.csv). Mọi biến thể đều đạt **`keep_pixel_error = 0`** trên 40/40 ảnh.

### 3.1. Toàn bộ 40 slot (`All`) — Paired Delta so với **R4.0** (và **R3.0**)

| Biến thể | `LPIPS(O→Syn)` | `LPIPS(T→Syn)` | `LPIPS(R4.0→v)` | `DINOv3 cos` ↑ | `Depth cons.` ↑ | `Grid near` ↓ (`n=14`) | `Road R/T Lap` →1.0 (`n=18`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R3.0** | `0.1225 ± 0.0815` | `0.0380 ± 0.0263` | — | `0.9803 ± 0.0183` | `0.9864 ± 0.0132` | `0.2417 ± 0.1684` | `2.1760 ± 1.1613` |
| **R4.0 (R3.3)** | `0.1083 ± 0.0840` | `0.0206 ± 0.0199` | `0.0000` | **`0.9890 ± 0.0084`** | **`0.9905 ± 0.0066`** | **`0.1196 ± 0.0866`** | `1.0399 ± 0.1138` |
| **R4.1 (Semantic)** | `0.1145 ± 0.0836` (`+0.0063` / `-0.0079`) | **`0.0276 ± 0.0261`** (`+0.0070` / `-0.0104`) | `0.0066 ± 0.0135` | `0.9870 ± 0.0113` (`-0.0019` / `+0.0068`) | `0.9891 ± 0.0112` (`-0.0013` / `+0.0027`) | `0.1214 ± 0.0910` (`+0.0018` / `-0.1203`) | `1.0503 ± 0.1094` (`+0.0104` / `-1.1257`) |
| **R4.2 (Bounded)** | `0.1116 ± 0.0839` (`+0.0033` / `-0.0109`) | **`0.0242 ± 0.0230`** (`+0.0037` / `-0.0138`) | `0.0031 ± 0.0074` | **`0.9884 ± 0.0088`** (`-0.0006` / `+0.0081`) | **`0.9903 ± 0.0068`** (`-0.0001` / `+0.0039`) | `0.1209 ± 0.0888` (`+0.0012` / `-0.1209`) | **`1.0394 ± 0.1140`** (`-0.0005` / `-1.1366`) |
| **R4.3 (γ=0.5)** | `0.1102 ± 0.0837` (`+0.0020` / `-0.0122`) | `0.0227 ± 0.0216` (`+0.0022` / `-0.0153`) | `0.0015 ± 0.0033` | `0.9886 ± 0.0086` (`-0.0004` / `+0.0083`) | `0.9902 ± 0.0067` (`-0.0002` / `+0.0038`) | `0.1204 ± 0.0879` (`+0.0008` / `-0.1213`) | `1.0395 ± 0.1140` (`-0.0005` / `-1.1365`) |

*(Cặp số trong ngoặc là paired delta trung bình lần lượt so với **R4.0** / **R3.0**).*

### 3.2. Chi tiết theo từng điều kiện `A / B / C / D` (Delta vs R4.0)

| Mã | Biến thể | `LPIPS(T→Syn)` | `DINOv3 cos` | `Depth cons.` | `Grid near` | `Road R/T Lap` | `Inpaint steps` |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | R4.0 | `0.0178 ± 0.0185` | `0.9913 ± 0.0054` | `0.9948 ± 0.0034` | `0.1235 ± 0.0886` | `NA` | `26.68` |
| **A** | R4.1 | `0.0295 ± 0.0254` (`+0.0117`) | `0.9886 ± 0.0100` (`-0.0027`) | `0.9943 ± 0.0037` (`-0.0005`) | `0.1260 ± 0.0935` | `NA` | `40.00` |
| **A** | **R4.2** | **`0.0235 ± 0.0215`** (`+0.0057`) | **`0.9907 ± 0.0056`** (`-0.0007`) | **`0.9952 ± 0.0026`** (`+0.0004`) | `0.1247 ± 0.0902` | `NA` | `33.95` |
| **A** | R4.3 | `0.0216 ± 0.0206` (`+0.0038`) | `0.9910 ± 0.0051` (`-0.0004`) | `0.9948 ± 0.0028` (`-0.0000`) | `0.1239 ± 0.0888` | `NA` | `30.95` |
| **B** | R4.0 | `0.0121 ± 0.0080` | `0.9945 ± 0.0050` | `0.9934 ± 0.0066` | `0.2410 ± 0.0456` | `0.9815 ± 0.0825` | `16.18` |
| **B** | R4.1 | `0.0146 ± 0.0099` (`+0.0025`) | `0.9939 ± 0.0053` (`-0.0006`) | `0.9891 ± 0.0203` (`-0.0042`) | `0.2540 ± 0.0639` | `0.9980 ± 0.0808` | `20.07` |
| **B** | **R4.2** | **`0.0130 ± 0.0092`** (`+0.0009`) | **`0.9942 ± 0.0052`** (`-0.0003`) | **`0.9932 ± 0.0073`** (`-0.0002`) | `0.2470 ± 0.0540` | **`0.9814 ± 0.0827`** | `16.92` |
| **B** | R4.3 | `0.0128 ± 0.0089` (`+0.0007`) | `0.9943 ± 0.0051` (`-0.0002`) | `0.9932 ± 0.0072` (`-0.0002`) | `0.2455 ± 0.0519` | `0.9815 ± 0.0826` | `16.78` |
| **C** | R4.0 | `0.0280 ± 0.0285` | `0.9885 ± 0.0082` | `0.9872 ± 0.0053` | `0.0589 ± 0.0204` | `1.0813 ± 0.1337` | `27.40` |
| **C** | R4.1 | `0.0400 ± 0.0383` (`+0.0121`) | `0.9860 ± 0.0115` (`-0.0025`) | `0.9865 ± 0.0055` (`-0.0007`) | `0.0584 ± 0.0223` | `1.0931 ± 0.1307` | `33.56` |
| **C** | **R4.2** | **`0.0350 ± 0.0333`** (`+0.0070`) | **`0.9874 ± 0.0097`** (`-0.0011`) | `0.9866 ± 0.0055` (`-0.0006`) | **`0.0582 ± 0.0210`** | **`1.0810 ± 0.1337`** | `30.65` |
| **C** | R4.3 | `0.0313 ± 0.0311` (`+0.0033`) | `0.9878 ± 0.0091` (`-0.0007`) | `0.9866 ± 0.0053` (`-0.0006`) | `0.0585 ± 0.0205` | `1.0809 ± 0.1337` | `29.28` |
| **D** | R4.0 | `0.0243 ± 0.0181` | `0.9815 ± 0.0092` | `0.9865 ± 0.0065` | `0.0914 ± 0.0753` | `1.1197 ± 0.0994` | `32.44` |
| **D** | R4.1 | `0.0261 ± 0.0194` (`+0.0018`) | `0.9796 ± 0.0131` (`-0.0019`) | `0.9865 ± 0.0063` (`+0.0000`) | `0.0890 ± 0.0700` | `1.1147 ± 0.1043` | `33.51` |
| **D** | **R4.2** | **`0.0253 ± 0.0192`** (`+0.0010`) | **`0.9812 ± 0.0092`** (`-0.0003`) | `0.9864 ± 0.0064` (`-0.0000`) | `0.0916 ± 0.0752` | **`1.1180 ± 0.1019`** | `32.87` |
| **D** | R4.3 | `0.0252 ± 0.0190` (`+0.0009`) | `0.9812 ± 0.0092` (`-0.0003`) | `0.9864 ± 0.0064` (`-0.0000`) | `0.0916 ± 0.0752` | `1.1181 ± 0.1017` | `32.84` |

---

## 4. Phân tích chuyên sâu `R4.0` vs `R4.1` — Đóng góp thực sự của XAI Strength Modulation

Đối chiếu trực tiếp 23/40 slot có $u > 0$ (17 slot có $u = 0$ trùng bit giữa R4.0 và R4.1) tại [xai-ablation-r40-vs-r41.csv](xai-ablation-r40-vs-r41.csv):

| Tập con | Số slot | `ΔLPIPS(T)` (`R4.1 − R4.0`) | `ΔDINOv3` (`R4.1 − R4.0`) | `ΔDepth` (`R4.1 − R4.0`) | `ΔRoad R/T` (`R4.1 − R4.0`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Toàn bộ 40 slot** | 40 | `+0.0070` | `-0.0019` | `-0.0013` | `+0.0104` (`n=18`) |
| **Slot có $u > 0$ bất kỳ** | 23 | `+0.0122` | `-0.0033` | `-0.0023` | `+0.0208` (`n=9`) |
| **Slot có $u > 0$ trên `sky/cloud`** | 19 | `+0.0142` | `-0.0032` | `-0.0029` | `+0.0138` (`n=6`) |
| **Slot chỉ có $u > 0$ trên `road/sidewalk`** | 4 | `+0.0026` | **`-0.0040`** | `+0.0003` | **`+0.0350`** (`n=3`) |

**Kết luận nhân quả rõ ràng từ thí nghiệm tách biệt `R4.0 vs R4.1`:**
1. **Phần lớn lợi ích sạch đường & liền mạch biên lưới đến từ (a) trần ngữ nghĩa `road ≤ 0.35` và (b) True Differential Diffusion giữ `K/L = 0` + Light-aware 24px:** ngay cả khi bỏ XAI modulation ở `R4.1`, `Road R/T Lap` vẫn giữ ở `1.050` (so với `2.176` của R3.0) và `Grid near` vẫn giảm một nửa (`0.121` vs `0.242`), chứng minh kiến trúc Differential Diffusion + semantic cap là trụ cột chính.
2. **XAI strength modulation đóng góp bảo vệ địa lý THỰC SỰ và không thể bỏ trên `road` và các vùng nhạy cảm có $u$ cao:** khi `R4.1` loại bỏ XAI modulation, xuất hiện ngay hai điểm suy giảm bảo toàn nghiêm trọng ở đúng các vùng có $u$ cao:
   - **`B04` (Hong Kong):** Depth Consistency tụt mạnh **`-0.0435`** (`0.9751 → 0.9316`), kéo độ lệch chuẩn Depth của cả nhóm B tăng hơn 3 lần (`0.0066 → 0.0203`).
   - **`D02` (UAE đường đua F1):** Ô đường đua xa dưới cầu có $u \approx 0.49$ bị `R4.1` nâng từ $S \approx 0.01$ lên $0.35$, khiến DINOv3 tụt **`-0.0157`** (`0.963 → 0.948`).
   - **`A06` (`ΔDINO = -0.0212`), `C05` (`ΔDINO = -0.0082`), `C01` (`ΔDINO = -0.0065`, `ΔDepth = -0.0079`), `A08` (`ΔDepth = -0.0081`):** R4.1 làm suy giảm đồng thời ngữ nghĩa và hình học cục bộ.
3. **Ngược lại, XAI modulation tuyến tính không sàn (`R4.0`) lại kìm hãm quá tay trên `sky/cloud`:** hạ các bầu trời có $u \in [0.35, 0.48]$ xuống chỉ còn `4–18` bước denoising (`A04, A06, A08, C05`), khiến hiệu ứng thời tiết âm u/hoàng hôn gần như triệt tiêu.

→ Đây chính là lý do **hiệu chuẩn bất đối xứng theo ngữ nghĩa của `R4.2`** (giữ nguyên XAI modulation không sàn `[0, 0.35]` trên `road`/`sidewalk` để bảo vệ hoàn toàn `B04`, `D02`, đồng thời đặt sàn `0.45` trên `sky/cloud`) đánh bại cả `R4.0`, `R4.1` lẫn `R4.3`!

---

## 5. Đánh giá trực quan 40 nguồn & 10 ca trọng điểm (`1536×662` native + `1:1` crop)

Toàn bộ **40/40 bảng 8-panel** (`boards/A01.jpg`–`D10.jpg`) và **11 ảnh so sánh lớn** (`highlights/*.jpg`) đã được soi trực tiếp và ghi nhận từng ảnh tại [visual-review.csv](visual-review.csv) và gallery tương tác [index.html](index.html).

- **`A03` (Greenland):** `R4.2` (`35.5` steps) khôi phục mây xám nhiều lớp gần gấp đôi `R4.0` (`LPIPS_T: 0.031 → 0.060`) mà **DINOv3 còn tăng `0.987 → 0.988`** và Depth giữ vững (`0.993` vs `0.987` ở `R4.1`).
- **`A04` (Sri Lanka) & `A08` (Costa Rica):** `R4.0` gần như bất động (`4–6` steps); `R4.3` vẫn quá nhẹ (`13–15` steps); `R4.2` (`24–25` steps) khôi phục mây âm u tự nhiên, giữ sạch tán cây (`DINO = 0.997–0.998`) và không bị sắc xám nâu gắt như `R4.1` (`40` steps, `A08 ΔDepth = -0.0081`).
- **`A05` (Luxembourg, 1.201 cạnh XAI-R):** Tất cả `R4.0–R4.3` đều xóa sạch khung chữ nhật tối của R3.0 và giữ biên `R↔L` hoàn toàn liền mạch (`DINO = 0.987–0.988`).
- **`B08` (Slovenia) & `B09` (Åland):** Soi 1:1 xác nhận `R4.0–R4.3` giữ mặt đường sỏi trắng `B08` và nhựa đỏ `B09` hoàn toàn sạch hạt (`DINO = 0.992` và `0.982`), biên trời góc phải `B09` mịn hơn hẳn R3.0.
- **`C05` (Northern Mariana Islands):** Ca thể hiện sự vượt trội rõ nhất của **`R4.2`** so với **`R4.3`**. `R4.0` (`6.9` steps) mất hẳn ánh hoàng hôn; `R4.3` (`10.7` steps) chỉ tăng `LPIPS_T` lên `0.029` (khác biệt rất mờ); **`R4.2` (`20.8` steps) khôi phục rõ ánh cam hoàng hôn ấm (`LPIPS_T = 0.055`, gấp 3× R4.0) trong khi giữ mặt đường sạch 100% và `DINO = 0.974`** (so với `R4.1` tụt còn `0.966` và `R3.0` tụt còn `0.946`).
- **`D02` (UAE đường đua F1):** `R4.0 = R4.2 = R4.3` sạch 100% vạch trắng giả và giữ `DINO = 0.963`, trong khi `R4.1` tụt mạnh xuống `0.948` (`-0.0157`).
- **`D07` (Pakistan) & `D10` (Ecuador):** `D07` trùng bit trên cả 4 biến thể (`40` steps, biên `R↔K` mượt hoàn toàn, `Keep error = 0`). Trên `D10`, cả 4 biến thể đều giữ `DINO = 0.968–0.969`, tránh hoàn toàn núi tuyết giả của G6 và không làm nặng thêm bóng mây mờ rìa phải dưới hộp UI ở `R4.2`.

![A03 — Phục hồi mây âm u và tăng DINO ở R4.2](highlights/highlight-A03.jpg)

![A04 — Bầu trời u rất cao: R4.2 khôi phục mây mềm ở 24 steps](highlights/highlight-A04.jpg)

![A05 — Liền mạch biên lưới XAI R↔L trên cả R4.0–R4.3](highlights/highlight-A05.jpg)

![A08 — Khôi phục mây âm u sạch tán cây ở R4.2 vs gắt màu ở R4.1](highlights/highlight-A08.jpg)

![B08 — Đường sỏi trắng sạch hoàn toàn trên R4.0–R4.3](highlights/highlight-B08.jpg)

![B09 — Đường nhựa đỏ Åland sạch và biên trời mượt](highlights/highlight-B09.jpg)

![C05 — R4.2 khôi phục ánh hoàng hôn gấp 3x R4.0 mà giữ sạch đường 100%](highlights/highlight-C05.jpg)

![D02 — R4.2 giữ nguyên bảo vệ XAI trên đường đua (DINO 0.963 vs R4.1 0.948)](highlights/highlight-D02.jpg)

![D07 — Ổn định tuyệt đối biên trời đêm R↔K và Keep error = 0](highlights/highlight-D07.jpg)

![D10 — Bảo toàn địa lý trời đêm Ecuador và kiểm tra 1:1 rìa phải](highlights/highlight-D10.jpg)

---

## 6. Chi phí GPU & Hạch toán Slurm trên UIT

Toàn bộ thí nghiệm chạy trên worker `h200node01` (H200 MIG `1g.18gb`, `--qos=mig1-18`, offline cache từ `model-weights.lock.json` SHA-256 `4b53e188...`):

| Job ID | Tác vụ | Trạng thái | Thời gian 4 nhánh A/B/C/D (giây) | Tổng GPU giây | MIG-device-hours |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `483110_0..3` | `R4.0` (CPU tái sử dụng & xác minh R3.3) | `COMPLETED 0:0` (4/4) | `22 / 14 / 24 / 15` (CPU) | `0 s` | `0.000` |
| `483111_0..3` | `R4.1` (23 lượt mới + 17 tái sử dụng `.npz`) | `COMPLETED 0:0` (4/4) | `228 / 172 / 200 / 155` | `755 s` | `0.210` |
| `483112_0..3` | `R4.2` (19 lượt mới + 21 tái sử dụng `.npz`) | `COMPLETED 0:0` (4/4) | `214 / 131 / 198 / 129` | `672 s` | `0.187` |
| `483113_0..3` | `R4.3` (19 lượt mới + 21 tái sử dụng `.npz`) | `COMPLETED 0:0` (4/4) | `200 / 120 / 194 / 131` | `645 s` | `0.179` |
| **Tổng GPU** | **12/12 tác vụ GPU + 4/4 CPU `R4.0`** | **`16/16 COMPLETED 0:0`** | — | **`2.072 s`** | **`0.576`** |
| `483114` | Xuất 322 ảnh native + 40 board + 40 Strength + 11 highlights (CPU) | `COMPLETED 0:0` | `27 s` (0 GPU) | `0 s` | `0.000` |

---

## 7. Đề xuất cấu hình tốt nhất & Điểm dừng Phase 5

- **Đề xuất cấu hình thống nhất tốt nhất cho toàn bộ 4 điều kiện `A / B / C / D`:** **`R4.2 — Bounded Adaptive Strength`** (`sky/cloud ∈ [0.45, 0.80]`, `road ∈ [0.00, 0.35]`, `sidewalk ∈ [0.00, 0.30]`, $\gamma = 1.0$, Neumann Spatial Smoothing, true Differential Diffusion, Light-aware Compositing 24px, prompt G1).
  - **Lý do định lượng & trực quan:** `R4.2` nằm đúng trên đường biên Pareto tối ưu: khôi phục hơn **52% mức tăng đa dạng thời tiết của `R4.1`** (`A03` gần 2×, `C05` 3×, `A06` 2,8×), giữ gần như nguyên vẹn **99,94% độ bảo toàn địa lý của `R4.0`** (`DINO = 0.9884`, `Depth = 0.9903` — đứng đầu nhóm `A` với `0.9952`), tránh triệt để các cú tụt Depth/DINO của `R4.1` trên `B04` (`-0.0435`), `D02` (`-0.0157`) và `A06` (`-0.0212`), giữ `Road R/T Lap = 1.0394`, `Grid near = 0.1209`, `Keep error = 0`, và tiêu tốn trung bình chỉ **`28.6` active steps/pixel `R`** (`31.9` latent steps).
  - So với **`R4.3`** ($\gamma=0.5$, không floor): `R4.3` vẫn quá bảo thủ trên các bầu trời $u \in [0.40, 0.48]$ (`A04, A08, C05`), trong khi `R4.2` bảo đảm ngưỡng tối thiểu `23` bước denoising cho bầu trời `Inpaint` mà vẫn điều biến mượt theo bằng chứng XAI $u$.
- **Điểm dừng:** Giữ nguyên `configs/base.json`, core pipeline và mọi tài liệu kiến trúc/spec/plan/tasks. Dừng tại **Phase 5** chờ bạn review và quyết định trước khi khóa cấu hình hoặc chuyển bước tiếp theo.
