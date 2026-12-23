# Phase 5 — Generation Refinement Round 3 (Differential Diffusion Ablation trên 40 slot B3 đã khóa)

> [!NOTE]
> Toàn bộ thí nghiệm Round 3 được triển khai trong namespace thử nghiệm độc lập (`src/geocera/experimental/round3.py`, `scripts/refinement_round3.py`, `scripts/refinement_round3_gallery.py`, `tests/unit/test_round3_experimental.py`). Không thay đổi `GeoCERA_Architecture_Pipeline_VI.md`, `docs/specs.md`, `docs/plan.md`, `docs/tasks.md`, `configs/base.json`, code path chính thức hay bất kỳ artifact Phase 4 / G0 / Round 1 / Round 2 nào. Chưa chạy full generation, pool locking, pilot hay classifier.

---

## 1. Thiết kế thí nghiệm & Tham chiếu Differential Diffusion

Tham khảo *Differential Diffusion — Giving Each Pixel Its Strength* (Levin & Fried, Eurographics 2025, [arXiv:2306.00950](https://arxiv.org/pdf/2306.00950), [Project Page](https://differential-diffusion.github.io/)).

Bốn cấu hình ablation cộng dồn trên đúng **40 slot B3 đã khóa** (`reports/phase5-qualitative-b3/sample.jsonl`, SHA-256 `ea2a1fba73da9628db641eee4f6bcfeb2e5588e4d5a9ee59dfe7004a78df681a`), giữ nguyên source, noise seed, routing, segmentation, XAI scores `u`, depth map, prompt (G1), CFG (`7.5`), ControlNet Depth scale (`0.90`), scheduler `DPM-Solver++` 50 bước, và độ phân giải native `1536×662`:

| Biến thể | Thành phần cộng dồn | Diffusion mới | Tái sử dụng proposal |
| :--- | :--- | :---: | :---: |
| **R3.0 (Baseline)** | Mã `A` dùng proposal **G6** (prompt G1 + strength `0.80`), `B/C/D` dùng **G1** (prompt G1 + strength `0.65/0.70/0.80`), áp dụng **G7 feather 24px** | 0/40 | 40/40 (`.npz` từ Round 1/2) |
| **R3.1 (+ Adaptive DiffDiff)** | Kế thừa R3.0, thay global strength bằng **Adaptive Strength Map** và **true differential denoising** | 40/40 | 0/40 |
| **R3.2 (+ Spatial Smoothing)** | Kế thừa R3.1, làm mượt **Strength Map** giữa các ô XAI 3×3 thuộc cùng đối tượng ngữ nghĩa (ưu tiên bầu trời) | 9/40 | 31/40 (`.npz` từ R3.1 khi `S` trùng bit) |
| **R3.3 (+ Light-aware)** | Kế thừa R3.2, feather 24px **R–K về `T`** và **R–L về ảnh tham chiếu đã điều chỉnh theo `ratio_L` của vùng `L` lân cận** (`Keep error = 0`) | 0/40 | 40/40 (`.npz` từ R3.2) |
| **R3.3_R30 (Phụ trợ)** | Kiểm chứng tách biệt Light-aware Compositing áp trực tiếp lên proposal R3.0 (nơi `L` có `ratio_L ≠ 1` mạnh hơn) | 0/40 | 40/40 (`.npz` từ R3.0) |

### 1.1. Chuẩn hóa XAI score `u`, xử lý missing score và tương thích SD1.5 Inpainting + ControlNet Depth

1. **Chuẩn hóa `u` về `[0, 1]` (không cần siêu tham số tùy ý):**
   - Trong `src/geocera/evidence/scoring.py:calibrate()`, mọi vùng được phép `inpaint` đều thỏa chặt `u is not None` và `0.0 ≤ u ≤ light_boundary (0.5)` (vùng có `u > 0.5` hoặc thiếu `u` đã bị hạ xuống `light_only`/`keep`). Kiểm tra thực nghiệm trên toàn bộ 40 slot khóa xác nhận **0 vùng `inpaint` thiếu `u`**, giá trị `u` trải trong `[0.0000, 0.4817]`.
   - Chuẩn hóa tuyến tính theo ngưỡng biên bằng chứng:
     $$\text{normalized\_u}_i = \text{clip}\!\left(\frac{u_i}{\text{light\_boundary}},\; 0,\; 1\right), \quad \text{light\_boundary} = 0.5$$
   - Khi `u_i` bị thiếu (`None`), `NaN` hoặc không hữu hạn, áp dụng fallback bảo thủ $\text{normalized\_u}_i = 1.0 \Rightarrow s_i = 0.0$ (tuyệt đối không chỉnh sửa vùng thiếu bằng chứng).
   - Công thức Strength Map cho pixel $i \in \text{Inpaint}$ (`R`):
     $$s_i = s_{\max}(c_i) \times (1 - \text{normalized\_u}_i)^\gamma, \quad \gamma = 1.0$$
     với trần theo nhãn ngữ nghĩa: `sky`/`cloud` $= 0.80$, `road` $= 0.35$, `sidewalk` $= 0.30$. Khi nhiều vùng `R` chồng lấn (ví dụ `cloud` nằm trên `sky`), lấy giá trị nhỏ nhất (bảo thủ) giữa các vùng. Mọi pixel thuộc `Keep` (`K`) hoặc `Light only` (`L`) luôn giữ chặt $s_i = 0.0$.

2. **True Differential Diffusion tương thích SD1.5 Inpainting (U-Net 9 kênh) + ControlNet Depth (4 kênh) + DPM-Solver++ (50 bước):**
   - `inpaint_mask` (kênh 5 của U-Net 9 kênh) là $(S_{\text{lat}} > 0)$ và `masked_latent = VAE(T * (1 - (S > 0)))`, bảo đảm vùng `Keep` và `Light only` (`S = 0`) được giữ nguyên trong cả conditioning lẫn quá trình denoising (0 bước diffusion chỉnh sửa).
   - Từ `S_lat` (downscale `area` theo hệ số 8 về lưới latent), xác định $s_{\text{top}} = \max(S_{\text{lat}})$, tổng số bước hoạt động $N_{\text{act}} = \lfloor 50 \cdot s_{\text{top}} \rfloor$ (trần 40 bước tại $s_{\text{top}} = 0.80$, bắt đầu từ `timesteps[50 - N_act]`), sử dụng **một tensor nhiễu chuẩn duy nhất** $\epsilon$ gắn với `noise_seed`.
   - Tại mỗi bước $k = 0, \dots, N_{\text{act}} - 1$ với ngưỡng $\tau_k = (N_{\text{act}} - k) / 50$:
     - Mọi vị trí latent có $S_{\text{lat}} \ge \tau_k$ được cập nhật bằng bước denoising thực của `DPM-Solver++` (với ControlNet Depth 4 kênh ở độ phân giải native).
     - Mọi vị trí có $S_{\text{lat}} < \tau_k$ bị giữ nguyên theo trạng thái forward-noised đúng mức $z_{\text{orig}, t_{k+1}} = \text{add\_noise}(z_0, \epsilon, t_{k+1})$ (và $z_0$ sau bước cuối cùng).
   - Xác minh chính xác số bước hoạt động theo từng nhãn: `sky (0.80)` → **40 bước**, `road (0.35)` → **17 bước**, `sidewalk (0.30)` → **15 bước**, `Keep/Light-only (0.00)` → **0 bước**. Không dùng alpha blending hậu kỳ để mô phỏng strength.

3. **Spatial Smoothing bảo toàn biên (R3.2):**
   - Áp dụng **phương trình khuếch tán nhiệt 5 điểm biên Neumann (zero-flux)** chỉ trong hai miền độc lập: (i) miền bầu trời `SKY ∩ INPAINT` (`sky` + `cloud`, `140` vòng lặp) và (ii) từng đối tượng `parent_region_id` của `road`/`sidewalk` trong `INPAINT` (`40` vòng lặp).
   - Tại mọi cạnh tiếp giáp `Keep`, `Light only`, `T1`, hoặc đối tượng ngữ nghĩa khác, thông lượng bằng `0` → **tuyệt đối không lan qua biên vật thể, cột điện, dây điện hay mặt đường** (`non_inpaint_max = 0.000000` trên đủ 40/40 slot).

4. **Light-aware Compositing (R3.3):**
   - Trong cùng đối tượng có chia lưới XAI 3×3: xác định cạnh nhân tạo `R–K` và `R–L` riêng biệt trong bán kính `24px` về phía trong vùng `R`.
   - Tại biên `R–K`: feather về `T` gốc (bảo toàn byte `Keep` tuyệt đối, `Keep error = 0`).
   - Tại biên `R–L`: lan truyền tỷ số chiếu sáng `ratio_L` đã clamp từ vùng `L` kề biên vào dải 24px trong `R`, rồi feather về ảnh tham chiếu đã điều biến ánh sáng `rgb_bytes(linear(T) × ratio_L)`.

---

## 2. Phân bố Adaptive Strength Map theo vùng ngữ nghĩa

Bảng phân bố Strength Map trên 40 slot khóa (`strength-distribution.csv`):

| Nhãn ngữ nghĩa | Số slot có `R` | Tổng số pixel `R` | `s_max` thiết kế | Mean theo pixel (R3.1) | Khoảng `[min .. max]` | Mean theo pixel (R3.2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **sky** | 31 | 5.690.888 | `0.80` | **0.6610** | `[0.03 .. 0.80]` | **0.6610** |
| **cloud** | 12 | 1.146.998 | `0.80` | **0.7273** | `[0.04 .. 0.80]` | **0.7303** |
| **road** | 18 | 2.313.419 | `0.35` | **0.3168** | `[0.01 .. 0.35]` | **0.3168** |
| **sidewalk** | 2 | 150.086 | `0.30` | **0.2578** | `[0.23 .. 0.30]` | **0.2578** |
| **Keep / Light only** | 40 | toàn bộ `~R` | `0.00` | **0.0000** | `[0.00 .. 0.00]` | **0.0000** |

- Phân bố theo điều kiện của `sky`: `A = 0.6173`, `B = 0.6160`, `C = 0.6227`, `D = 0.7815` (cảnh đêm D có `u` trên bầu trời rất thấp nên giữ gần tối đa trần `0.80`).
- **9/40 slot** có độ chênh lệch Strength Map giữa các ô XAI hoặc giữa `sky` và `cloud` đủ để R3.2 làm mượt thực sự: `A03, A05, C01, C07, C08, C09, D02, D09, D10`. **31/40 slot** còn lại giữ nguyên hash `S` và tái sử dụng trực tiếp `.npz` của R3.1.

![Tổng quan Strength Map R3.1 vs R3.2 trên 8 slot tiêu biểu](highlights/strength-maps-overview.jpg)

---

## 3. Kết quả định lượng (Mean ± Std và Paired Delta theo A/B/C/D và All)

Chi tiết đầy đủ nằm tại [summary.csv](summary.csv), [per-slot.csv](per-slot.csv) (240 dòng) và [r-grid-subset.csv](r-grid-subset.csv). Mọi biến thể đều đạt **`keep_pixel_error = 0`** trên 40/40 ảnh.

### 3.1. Tổng hợp toàn bộ 40 slot (`All`)

| Biến thể | `LPIPS(O→Syn)` | `LPIPS(T→Syn)` | `DINOv3 cos` ↑ | `Depth cons.` ↑ | `Grid near` ↓ (`n=14`) | `Road R/T Lap` →1.0 (`n=18`) | `Keep err` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **G0** (Baseline gốc) | `0.1188 ± 0.0882` | `0.0346 ± 0.0275` | `0.9796 ± 0.0251` | `0.9872 ± 0.0099` | `0.3344 ± 0.2379` | `2.2120 ± 1.3217` | `0` |
| **R3.0** (A:G6, BCD:G1 + 24px) | `0.1225 ± 0.0815` | `0.0380 ± 0.0263` | `0.9803 ± 0.0183` | `0.9864 ± 0.0132` | `0.2417 ± 0.1684` | `2.1760 ± 1.1613` | `0` |
| **R3.1** (+ Adaptive DiffDiff) | `0.1083 ± 0.0840` (`-0.0142`) | `0.0206 ± 0.0198` (`-0.0175`) | **`0.9891 ± 0.0082`** (`+0.0088`) | **`0.9905 ± 0.0066`** (`+0.0040`) | **`0.1182 ± 0.0871`** (`-0.1235`) | **`1.0400 ± 0.1138`** (`-1.1360`) | `0` |
| **R3.2** (+ Spatial Smooth) | `0.1083 ± 0.0840` (`-0.0142`) | `0.0206 ± 0.0199` (`-0.0175`) | `0.9889 ± 0.0084` (`+0.0087`) | **`0.9905 ± 0.0066`** (`+0.0040`) | **`0.1181 ± 0.0870`** (`-0.1236`) | **`1.0399 ± 0.1138`** (`-1.1361`) | `0` |
| **R3.3** (+ Light-aware) | `0.1083 ± 0.0840` (`-0.0142`) | `0.0206 ± 0.0199` (`-0.0175`) | `0.9890 ± 0.0084` (`+0.0087`) | **`0.9905 ± 0.0066`** (`+0.0040`) | `0.1196 ± 0.0866` (`-0.1221`) | **`1.0399 ± 0.1138`** (`-1.1361`) | `0` |
| **R3.3_R30** (Light-aware trên R3.0) | `0.1223 ± 0.0815` (`-0.0001`) | `0.0379 ± 0.0263` (`-0.0002`) | `0.9803 ± 0.0183` (`+0.0000`) | `0.9863 ± 0.0131` (`-0.0002`) | `0.2417 ± 0.1562` (`-0.0001`) | `2.1760 ± 1.1613` (`0.0000`) | `0` |

*(Số trong ngoặc là paired delta trung bình so với **R3.0**).*

### 3.2. Chi tiết theo từng điều kiện `A / B / C / D` (Paired Delta vs R3.0)

| Mã | Biến thể | `LPIPS(O→Syn)` | `LPIPS(T→Syn)` | `DINOv3 cos` | `Depth cons.` | `Grid near` | `Road R/T Lap` |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | R3.0 | `0.0555 ± 0.0288` | `0.0412 ± 0.0292` | `0.9844 ± 0.0110` | `0.9904 ± 0.0073` | `0.2878 ± 0.1999` (`n=5`) | `NA` |
| **A** | R3.1 / R3.2 / R3.3 | `0.0327 ± 0.0182` (`-0.0228`) | `0.0178 ± 0.0185` (`-0.0234`) | **`0.9913 ± 0.0054`** (`+0.0069`) | **`0.9948 ± 0.0034`** (`+0.0044`) | **`0.1235 ± 0.0886`** (`-0.1643`) | `NA` |
| **B** | R3.0 | `0.0543 ± 0.0142` | `0.0266 ± 0.0143` | `0.9887 ± 0.0116` | `0.9877 ± 0.0177` | `0.4489 ± 0.0454` (`n=2`) | `1.5621 ± 0.2986` (`n=9`) |
| **B** | R3.1 / R3.2 / R3.3 | `0.0411 ± 0.0104` (`-0.0132`) | `0.0121 ± 0.0080` (`-0.0145`) | **`0.9945 ± 0.0050`** (`+0.0058`) | **`0.9934 ± 0.0066`** (`+0.0057`) | **`0.2410 ± 0.0456`** (`-0.2078`) | **`0.9815 ± 0.0825`** (`-0.5806`) |
| **C** | R3.0 | `0.1419 ± 0.0403` | `0.0463 ± 0.0340` | `0.9800 ± 0.0165` | `0.9857 ± 0.0058` | `0.1537 ± 0.1601` (`n=2`) | `2.4389 ± 0.7157` (`n=5`) |
| **C** | R3.1 / R3.2 / R3.3 | `0.1287 ± 0.0346` (`-0.0132`) | `0.0280 ± 0.0285` (`-0.0183`) | **`0.9885 ± 0.0082`** (`+0.0085`) | **`0.9872 ± 0.0053`** (`+0.0015`) | **`0.0508 ± 0.0319`** (`-0.1029`) | **`1.0813 ± 0.1337`** (`-1.3576`) |
| **D** | R3.0 | `0.2382 ± 0.0252` | `0.0380 ± 0.0236` | `0.9680 ± 0.0256` | `0.9819 ± 0.0175` | `0.1480 ± 0.0791` (`n=5`) | `3.2287 ± 1.9996` (`n=4`) |
| **D** | R3.1 / R3.2 / R3.3 | `0.2306 ± 0.0214` (`-0.0076`) | `0.0243 ± 0.0181` (`-0.0136`) | **`0.9815 ± 0.0092`** (`+0.0135`) | **`0.9865 ± 0.0065`** (`+0.0046`) | **`0.0876 ± 0.0675`** (`-0.0604`) | **`1.1197 ± 0.0994`** (`-2.1091`) |

---

## 4. Phân tích định tính toàn bộ 40 nguồn & Ảnh minh họa tiêu biểu

Toàn bộ **40/40 bảng tổng quan** (`boards/A01.jpg`–`D10.jpg`) và **9 ảnh so sánh native `1536×662` + cận cảnh 1:1** (`highlights/*.jpg`) đã được xem trực tiếp và ghi nhận từng ảnh trong [visual-review.csv](visual-review.csv) và gallery tương tác [index.html](index.html).

### 4.1. Đột phá triệt tiêu hạt đường & vạch đường giả (`road s_max = 0.35`)
- Tỷ số độ nhám bề mặt đường `Road R/T Lap` giảm từ **`2.176 ± 1.161`** (R3.0) về **`1.040 ± 0.114`** (R3.1–R3.3) — gần như khớp hoàn toàn độ mịn thực của ảnh tham chiếu `T` và giảm độ lệch chuẩn tới **10 lần**.
- **D02 (UAE — đường đua F1):** Ca thắng lợi rõ nhất toàn bộ nghiên cứu. R3.0 bịa vạch kẻ trắng/chữ giả lớn dọc bên trái đường đua và chấm xanh nhiễu (`DINO = 0.921`); R3.1–R3.3 xóa sạch 100% vạch giả (`DINO = 0.965`, `+0.044`).
- **C03, C05, C06, C07, B08, B09, D04, D05:** Toàn bộ hạt trắng giả trên nhựa đường (`C03, C05`), vệt chữ `"R"` giả (`C06`), chấm đen trên đường sỏi trắng (`B08`), mảng loang tối trên đường nhựa đỏ Åland (`B09`, DINO `+0.025`), vân gạch giả (`D04`), và vệt bẩn đường phố Việt Nam (`D05`, DINO `+0.048`) đều biến mất hoàn toàn ở R3.1–R3.3.

![D02 — Triệt tiêu 100% vạch trắng giả trên đường đua F1](highlights/highlight-D02.jpg)

![C05 — Triệt tiêu 100% hạt trắng giả trên mặt đường chạng vạng](highlights/highlight-C05.jpg)

![B08 — Làm sạch đốm hạt giả trên đường sỏi trắng Slovenia](highlights/highlight-B08.jpg)

![B09 — Làm sạch mặt đường đỏ Åland và làm mượt biên trời XAI](highlights/highlight-B09.jpg)

### 4.2. Biên lưới XAI 3×3, Spatial Smoothing (R3.2) & Light-aware Compositing (R3.3)
- Trên 14 slot có biên chia lưới XAI, `grid_residual_near` giảm **51% so với R3.0** (`0.2417 → 0.1181`) và **65% so với G0** (`0.3344 → 0.1181`).
- **A05 (Luxembourg, 1.201 cạnh XAI-R):** Ở cận cảnh 1:1, **R3.3_R30** chứng minh rõ cơ chế light-aware compositing xóa sạch dải sọc xanh sáng màu `T` nằm ngay dưới khối mây giữa của R3.0. Khi kết hợp đầy đủ với Differential Diffusion + Neumann Smoothing (**R3.2 / R3.3**), bầu trời trở nên hoàn toàn liền mạch, không còn khung chữ nhật XAI (tương tự trên **A10**, **C08** và **D07**).
- **Ghi chú kỹ thuật về `R3.3` trên `R3.2`:** Vì R3.1/R3.2 đã giữ vùng `Light only` (`L`) tại `S = 0` trong suốt diffusion, `ratio_L` thực tế ở R3.2 rất gần `1.0` (chỉ có sai lệch rất nhỏ từ biên giải mã VAE ở **7/40 slot**: `A02, A05, A10, B09, C07, C08, D02`). Do đó tác dụng trực quan của light-aware compositing thể hiện mạnh nhất khi vùng `L` có biến đổi chiếu sáng đáng kể (như minh chứng trên `R3.3_R30` của A05). Lưu ý nhỏ: `grid_residual_on` tăng nhẹ từ `0.000` lên `0.026` (`< 0.1/255` mức xám, không thấy bằng mắt) là vì nhánh `L` vẫn dùng feather lõi 3px về `T` trong khi `R` feather thẳng về `ratio_L × T`.

![A05 — Đối chiếu trực tiếp R3.0, R3.3_R30, R3.2 và R3.3 tại biên XAI R↔L](highlights/highlight-A05.jpg)

![D07 — Biên R↔K trên trời đêm mượt hoàn toàn, giữ Keep error = 0](highlights/highlight-D07.jpg)

### 4.3. Đánh đổi giữa Mức độ đổi thời tiết và Bảo toàn địa lý (nhìn trung thực, không dựa riêng LPIPS)
- **A03, A04, A06, A08, A09, C05 (bầu trời có `u > 0`):** Khi XAI chấm điểm `u` cao cho bầu trời, công thức tuyến tính $s_i = 0.80 \times (1 - u / 0.5)$ kéo strength bầu trời xuống `0.04–0.55`, giúp DINOv3 vọt lên `0.984–0.998` nhưng làm mây âm u (`A03, A04, A08`) hoặc ánh hoàng hôn (`C05`) dịu hơn rõ rệt so với R3.0. Ngược lại, ở các ảnh bầu trời có `u ≈ 0` (`A01, A07, C01, C04, C09, D01–D10`), Differential Diffusion vẫn tạo mây âm u / chạng vạng / đêm rất tốt (`C09` thậm chí đẹp và giàu không khí hơn R3.0).
- **D10 (Ecuador — kiểm tra hallucination địa lý):** Xóa được khối mây tam giác `L` tách rời giả tạo ở giữa trời của R3.0 (`DINO 0.947 → 0.969`) và tránh được hallucination dãy núi tuyết khổng lồ như Round-2 G6. Tuy nhiên, soi cận cảnh 1:1 ở rìa phải dưới hộp UI vẫn thấy một dải mây dày tạo bóng dáng hơi giống sườn đồi mờ — đây là điểm cần theo dõi nếu tăng thêm strength trời đêm.
- **Giới hạn chung của B và D (ngoài phạm vi Round 3):** Do chưa triển khai Relighting/IntrinsicWeather, ảnh **B** vẫn ít phản xạ mặt đường ướt rõ rệt và ảnh **D** vẫn mang cảm giác ban ngày giảm sáng ở các tòa nhà/cây cối thuộc vùng `Keep`/`Light only`.

![A03 — Đánh đổi giữa độ đậm mây âm u và làm mượt Strength Map bầu trời](highlights/highlight-A03.jpg)

![D10 — Bảo toàn địa lý trời đêm Ecuador và soi 1:1 rìa chân trời phải](highlights/highlight-D10.jpg)

---

## 5. Chi phí GPU & Hạch toán Slurm trên UIT

Toàn bộ thí nghiệm chạy trên worker `h200node01` (H200 MIG `1g.18gb`, `--qos=mig1-18`, offline cache từ `model-weights.lock.json` SHA-256 `4b53e188...`, `configs/base.json` SHA-256 `09fdfda7...`):

| Job ID | Tác vụ | Trạng thái | Thời gian 4 nhánh A/B/C/D (giây) | Tổng GPU giây | MIG-device-hours |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `483062_0..3` | `R3.0` + `R3.3_R30` (0 diffusion mới) | `COMPLETED 0:0` (4/4) | `115 / 106 / 104 / 113` | `438 s` | `0.122` |
| `483063_0..3` | `R3.1` (40 lượt Differential Diffusion) | `COMPLETED 0:0` (4/4) | `255 / 213 / 264 / 293` | `1.025 s` | `0.285` |
| `483064_0..3` | `R3.2` (9 lượt mới + 31 tái sử dụng `.npz`) | `COMPLETED 0:0` (4/4) | `106 / 53 / 168 / 129` | `456 s` | `0.127` |
| `483065_0..3` | `R3.3` (0 diffusion mới, light-aware) | `COMPLETED 0:0` (4/4) | `78 / 66 / 71 / 58` | `273 s` | `0.076` |
| **Tổng GPU** | **16/16 tác vụ H200 MIG 18 GB** | **`16/16 COMPLETED 0:0`** | — | **`2.192 s`** | **`0.609`** |
| `483089` | Xuất 232 ảnh native + 40 board + 40 Strength + 9 highlights (CPU) | `COMPLETED 0:0` | `28 s` (0 GPU) | `0 s` | `0.000` |

- Lưu ý vận hành: Do quota `/datastore` chạm ngưỡng 0 byte, toàn bộ bản sao mã chạy thử và log tạm đặt tại `<UIT_WORKER_TMP>` trên worker `h200node01`; không ghi thêm byte nào vào `/datastore` và giữ nguyên toàn bộ artifact đã khóa.

---

## 6. Kết luận & Đề xuất cho Review cuối Phase 5

1. **Differential Diffusion với trần strength theo nhãn (`road ≤ 0.35`, `sidewalk ≤ 0.30`, `sky/cloud ≤ 0.80`) giải quyết dứt điểm bài toán lớn nhất của Phase 5 Round 1–2:** triệt tiêu hoàn toàn hạt đường giả và vạch đường giả (`Road R/T Lap: 2.18 → 1.04`), giảm 51% độ lệch biên lưới XAI (`0.242 → 0.118`), nâng `DINOv3` lên `0.9890` và `Depth` lên `0.9905`, giữ `Keep error = 0` với tổng chi phí chỉ **0.609 MIG-device-hours**.
2. **Đề xuất cấu hình theo điều kiện (cân bằng giữa đa dạng thời tiết và bảo toàn địa lý):**
   - **B (Mưa nhẹ), C (Chạng vạng), D (Đêm):** **Chọn `R3.3` (đầy đủ R3.1 + R3.2 + R3.3)** — lợi ích làm sạch đường + triệt tiêu hallucination + làm mượt biên lưới vượt trội hoàn toàn so với R3.0/G1.
   - **A (Âm u):** **Chọn `R3.3` cho chất lượng liền mạch & bảo toàn cao nhất**; tuy nhiên cần lưu ý công thức tuyến tính $\gamma = 1.0$ làm dịu mây âm u trên các ảnh có `u` bầu trời cao (`A03, A04, A06, A08`). Nếu người dùng muốn tăng độ đậm mây âm u ở mã `A` mà không quay lại lỗi đường của R3.0, có thể xem xét đặt **sàn tối thiểu (floor) cho bầu trời `sky_min ≈ 0.45–0.50`** hoặc giảm $\gamma < 1.0$ riêng cho `sky` trong vòng tinh chỉnh tiếp theo (nếu được duyệt).
3. **Điểm dừng:** Giữ nguyên `configs/base.json` và cấu hình benchmark chính thức. Chưa chuyển sang full generation, pool locking, pilot hay classifier — dừng tại Phase 5 chờ người dùng review.
