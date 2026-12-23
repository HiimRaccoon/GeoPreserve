# GeoCERA Phase 5 — Generation Refinement Round 2 (G3, G6 và G7 trên 40 slot khóa)

[Gallery tương tác 40 nguồn native 1536×662 (có kéo so sánh Trước/Sau)](index.html) · [Bảng tổng hợp 12 biến thể](summary.csv) · [Tổng hợp riêng 7 slot biên XAI-R (G7)](g7-grid-subset.csv) · [Số đo từng slot (480 dòng)](per-slot.csv) · [Ghi chú xem trực tiếp 40 ảnh](visual-review.csv) · [Manifest ảnh native 1536×662](native-manifest.json)

> **Kiểm kê artifact native `1536×662`:** Đủ **40/40 nguồn khóa** (`missing = 0`), gồm **341 file JPEG native `1536×662`** trong `native/<ID>/` (đủ `Original`, `T`, `G0`, `G1`, `G2`, `G3`, `G4`, `G6` cho cả 40 nguồn và `G7_G0_24`, `G7_G2_24`, `G7_G6_24` riêng cho 7 nguồn có biên XAI-R; 33 nguồn còn lại đã kiểm chứng trùng từng bit với bản 3px gốc `G0`/`G2`/`G6`). Mọi ảnh đều xuất trực tiếp từ PNG gốc đã xác minh pixel hash, **không upscale từ board**.

## Ảnh minh họa kích thước lớn tiêu biểu (Native 1536×662 + Cận cảnh 1:1)

Click trực tiếp vào từng ảnh bên dưới để phóng to full-resolution trên GitHub, hoặc mở từng phiên bản `1536×662` trong thư mục `native/<ID>/`.

### 1. Thời tiết âm u — `A03` (Greenland · G6 phủ mây nhiều lớp tốt nhất từ trời xanh)

![A03 Greenland — Original, T, G2, G6 native 1536x662](highlights/highlight-A03.jpg)

Ảnh native `1536×662`: [Original](native/A03/Original.jpg) · [T](native/A03/T.jpg) · [G0](native/A03/G0.jpg) · [G1](native/A03/G1.jpg) · [G2](native/A03/G2.jpg) · [G3](native/A03/G3.jpg) · [G4](native/A03/G4.jpg) · [G6](native/A03/G6.jpg)

### 2. Biên chữ nhật XAI 3×3 (R↔L) — `A05` (Luxembourg · G7-24px làm mềm cạnh sắc & lộ dải màu T)

![A05 Luxembourg — Biên lưới XAI 3x3 trước/sau G7 12px/24px](highlights/highlight-A05.jpg)

Ảnh native `1536×662`: [Original](native/A05/Original.jpg) · [T](native/A05/T.jpg) · [G0](native/A05/G0.jpg) · [G6 (3px)](native/A05/G6.jpg) · [G7-G0 (24px)](native/A05/G7_G0_24.jpg) · [G7-G2 (24px)](native/A05/G7_G2_24.jpg) · [G7-G6 (24px)](native/A05/G7_G6_24.jpg)

### 3. Texture mặt đường sỏi bất thường — `B08` (Slovenia · G1 sạch hơn G2/G6)

![B08 Slovenia — Đốm tối bất thường trên đường sỏi trắng](highlights/highlight-B08.jpg)

Ảnh native `1536×662`: [Original](native/B08/Original.jpg) · [T](native/B08/T.jpg) · [G0](native/B08/G0.jpg) · [G1](native/B08/G1.jpg) · [G2](native/B08/G2.jpg) · [G3](native/B08/G3.jpg) · [G4](native/B08/G4.jpg) · [G6](native/B08/G6.jpg)

### 4. Vạch đường giả & Biên XAI — `B09` (Åland · G6 xóa sạch vạch giả của G2, G7-24px mượt biên trời)

![B09 Aland — G6 xóa vạch trắng giả của G2 và G7-24px mượt biên trời](highlights/highlight-B09.jpg)

Ảnh native `1536×662`: [Original](native/B09/Original.jpg) · [T](native/B09/T.jpg) · [G1](native/B09/G1.jpg) · [G2](native/B09/G2.jpg) · [G6 (3px)](native/B09/G6.jpg) · [G7-G2 (24px)](native/B09/G7_G2_24.jpg) · [G7-G6 (24px)](native/B09/G7_G6_24.jpg)

### 5. Hạt mặt đường ở chạng vạng — `C05` (Northern Mariana Islands · G1 giữ đường sạch hơn G2/G6)

![C05 Northern Mariana Islands — Hạt trắng mặt đường ở G2 và G6](highlights/highlight-C05.jpg)

Ảnh native `1536×662`: [Original](native/C05/Original.jpg) · [T](native/C05/T.jpg) · [G0](native/C05/G0.jpg) · [G1](native/C05/G1.jpg) · [G2](native/C05/G2.jpg) · [G3](native/C05/G3.jpg) · [G4](native/C05/G4.jpg) · [G6](native/C05/G6.jpg)

### 6. Vạch đường giả cảnh đêm — `D02` (UAE · G1 triệt tiêu tốt nhất, G6 tái xuất hiện một phần)

![D02 UAE — Vạch trắng giả trên đường đua ở G0/G6 so với G1](highlights/highlight-D02.jpg)

Ảnh native `1536×662`: [Original](native/D02/Original.jpg) · [T](native/D02/T.jpg) · [G0](native/D02/G0.jpg) · [G1](native/D02/G1.jpg) · [G2](native/D02/G2.jpg) · [G6](native/D02/G6.jpg) · [G7-G0 (24px)](native/D02/G7_G0_24.jpg) · [G7-G6 (24px)](native/D02/G7_G6_24.jpg)

### 7. Biên chữ nhật XAI (R↔K) cảnh đêm — `D07` (Pakistan · G7-24px xóa gần hết biên trời, giữ Keep = 0)

![D07 Pakistan — G7-24px xóa gần hoàn toàn biên chữ nhật R-K trên trời đêm](highlights/highlight-D07.jpg)

Ảnh native `1536×662`: [Original](native/D07/Original.jpg) · [T](native/D07/T.jpg) · [G0 (3px)](native/D07/G0.jpg) · [G1](native/D07/G1.jpg) · [G7-G0 (24px)](native/D07/G7_G0_24.jpg) · [G7-G2 (24px)](native/D07/G7_G2_24.jpg) · [G7-G6 (24px)](native/D07/G7_G6_24.jpg)

### 8. Hallucination địa lý nghiêm trọng ở G6 — `D10` (Ecuador · G6 bịa dãy núi tuyết giả, G1 sạch)

![D10 Ecuador — G6 bịa dãy núi tuyết giả trên vùng trời phải](highlights/highlight-D10.jpg)

Ảnh native `1536×662`: [Original](native/D10/Original.jpg) · [T](native/D10/T.jpg) · [G0](native/D10/G0.jpg) · [G1](native/D10/G1.jpg) · [G2](native/D10/G2.jpg) · [G3](native/D10/G3.jpg) · [G4](native/D10/G4.jpg) · [G6](native/D10/G6.jpg)

---

## 1. Thiết kế thí nghiệm và đối chiếu khóa

Round 2 giữ nguyên **đúng 40 slot B3 đã khóa** của G0 ([sample.jsonl](../phase5-qualitative-b3/sample.jsonl), SHA-256 `ea2a1fba73da9628db641eee4f6bcfeb2e5588e4d5a9ee59dfe7004a78df681a`; 40 nguồn Train duy nhất, 10 mẫu mỗi mã A/B/C/D, 5 Tail và 5 Medium mỗi mã), giữ nguyên **G0, G1, G2, G4** ở chế độ chỉ đọc để đối chiếu trực tiếp, tạm bỏ qua G5 và giữ nguyên cấu hình benchmark chính thức [configs/base.json](../../configs/base.json) (SHA-256 `09fdfda72c9017dc5a8564992b37110eeb599c176f12e9dafb5d0f75b2ce263b`).

Toàn bộ source, noise seed, routing C2, segmentation, XAI, depth, kích thước ảnh gốc (`1536×662`), SD1.5 Inpainting, ControlNet Depth và DPM-Solver++ 50 bước đều bất biến.

| Biến thể | Thành phần thay đổi so với G0 | A | B | C | D | Diffusion mới |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **G0** | Baseline khóa (`configs/base.json`) | `cfg 6.5 / s 0.60 / d 0.85` | `7.0 / 0.65 / 0.90` | `7.0 / 0.70 / 0.90` | `7.5 / 0.80 / 1.00` | 0 (đọc lại) |
| **G1** | Prompt điều kiện & negative bổ sung (Round 1) | 56/49 tok | 62/58 tok | 59/55 tok | 59/59 tok | 0 (đọc lại) |
| **G2** | Strength / active steps (Round 1) | `0.80 / 40` | `0.78 / 39` | `0.82 / 41` | `0.86 / 43` | 0 (đọc lại) |
| **G3** *(mới)* | Chỉ đổi CFG (`guidance_scale`) | `8.0` | `8.5` | `8.0` | `8.5` | 40 |
| **G4** | ControlNet depth scale (Round 1) | `0.65` | `0.80` | `0.70` | `0.80` | 0 (đọc lại) |
| **G6** *(mới)* | Prompt G1 + Strength G2 (`active_steps` tương ứng) | `G1 + 0.80 / 40` | `G1 + 0.78 / 39` | `G1 + 0.82 / 41` | `G1 + 0.86 / 43` | 40 |
| **G7** *(mới)* | Feather **12px** và **24px** vào trong vùng Inpaint (R) tại biên nhân tạo lưới XAI 3×3 (trên proposal `.npz` đã lưu của **G0, G2, G6**) | `G7_G0_{12,24}` | `G7_G2_{12,24}` | `G7_G6_{12,24}` | 6 cấu hình ghép | **0** (tái dùng `.npz`) |

### Thiết kế thuật toán G7 (`grid_inpaint_feather`)

Cài đặt trong [composite.py](../../src/geocera/generation/composite.py) và kiểm thử đơn vị tại [test_composite.py](../../tests/unit/test_composite.py):

1. Chỉ đặt hạt giống (seed) tại các pixel `INPAINT` (`R`) nằm sát đường cắt lưới 3×3 (`k·H//3`, `k·W//3`) mà pixel đối diện qua đường cắt thuộc **cùng một `parent_region_id` đã chia ô** (`tile is not None`) nhưng có quyền `KEEP` hoặc `LIGHT`.
2. Tính khoảng cách geodesic 8-liên thông **bên trong tuyệt đối `INPAINT & parent_mask`** đến tối đa `radius + 1` bước (12px hoặc 24px), lấy `blend = min(blend_base_3px, blend_grid)`.
3. **Bảo toàn tuyệt đối:** Không chạm bất kỳ pixel `Keep` nào (`keep_pixel_error = 0` trên toàn bộ 480/480 bản ghi), không đổi bất kỳ pixel `Light-only` nào, và không feather xuyên qua ranh giới đối tượng địa lý (kể cả vật cản mỏng như cột/biển báo hay hai đối tượng khác `parent_region_id` nằm trùng vạch lưới).
4. Trên 40 slot khóa, có đúng **7 slot** có biên lưới XAI 3×3 tiếp xúc vùng Inpaint: `A02` (1.179 cạnh), `A05` (1.201), `A10` (310), `B09` (1.020), `C08` (279), `D02` (39) và `D07` (613). Cả **33 slot còn lại** cho ảnh G7 trùng từng bit với biến thể gốc (`changed=False`), và toàn bộ 120 proposal `.npz` tải lại từ G0/G2/G6 đều tái lập chính xác `output_pixel_hash` gốc trước khi ghép G7.

### Accounting UIT (H200 MIG 18 GB)

- `482937_0`–`482937_7`: Sinh và đo G3 + G6 (80 lượt diffusion mới), tất cả `COMPLETED (0:0)`, tổng cấp phát **2.471 giây** (`0,686 MIG-device-hours`).
- `482938_0`–`482938_3`: Tái ghép G7 (6 cấu hình × 40 slot = 240 ảnh, **0 lượt diffusion mới**) và đo đủ GPU metrics, tất cả `COMPLETED (0:0)`, tổng cấp phát **1.283 giây** (`0,356 MIG-device-hours`).
- `482939_0`–`482939_3`: Dựng 40 board 16-panel (`2048×1080`) và 7 ảnh cận cảnh 1:1 (`2000×846`) trên CPU, tất cả `COMPLETED (0:0)` (54 giây CPU).
- Tổng cấp phát GPU Round 2: **3.754 giây** (`1,043 MIG-device-hours`). Bộ CPU test đầy đủ đạt **133/133 pass** trên UIT.

---

## 2. Kết quả định lượng theo điều kiện (Mean ± Std và Paired Delta vs G0)

Tất cả 480/480 bản ghi (40 slot × 12 biến thể) đều đạt **Keep max pixel error = 0**. Giá trị trong ngoặc là **mean paired delta so với G0** trên cùng slot.

### Toàn bộ 40 slot (`All`)

| Biến thể | LPIPS gốc–cuối | LPIPS T–cuối | LPIPS G0–V | DINOv3 cos | Depth | Biên lưới B3 (n=14) | Texture đường R/T (n=18) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G0 | 0,1188 ± 0,0882 | 0,0346 ± 0,0275 | 0,0000 ± 0,0000 | 0,9796 ± 0,0251 | 0,9872 ± 0,0099 | 0,3344 ± 0,2379 | 2,2120 ± 1,3217 |
| G1 | 0,1180 ± 0,0849 (-0,0008) | 0,0334 ± 0,0247 (-0,0012) | 0,0051 ± 0,0089 | **0,9811 ± 0,0182 (+0,0015)** | **0,9874 ± 0,0111 (+0,0001)** | 0,3355 ± 0,2347 (+0,0011) | **2,1760 ± 1,1613 (-0,0360)** |
| G2 | 0,1277 ± 0,0860 (+0,0090) | 0,0456 ± 0,0327 (+0,0110) | 0,0092 ± 0,0094 | 0,9759 ± 0,0289 (-0,0037) | 0,9861 ± 0,0115 (-0,0011) | 0,3515 ± 0,2585 (+0,0171) | 2,8571 ± 1,7354 (+0,6451) |
| **G3** | 0,1200 ± 0,0884 (+0,0012) | 0,0362 ± 0,0285 (+0,0016) | 0,0006 ± 0,0008 | 0,9792 ± 0,0252 (-0,0004) | 0,9871 ± 0,0097 (-0,0001) | 0,3324 ± 0,2381 (-0,0021) | 2,2345 ± 1,3519 (+0,0225) |
| G4 | 0,1185 ± 0,0883 (-0,0003) | 0,0346 ± 0,0280 (+0,0000) | 0,0012 ± 0,0024 | 0,9794 ± 0,0268 (-0,0002) | 0,9872 ± 0,0099 (+0,0000) | 0,3259 ± 0,2373 (-0,0085) | 2,2385 ± 1,3340 (+0,0265) |
| **G6** | 0,1271 ± 0,0831 (+0,0083) | 0,0445 ± 0,0316 (+0,0099) | 0,0130 ± 0,0139 | 0,9744 ± 0,0379 (-0,0052) | 0,9858 ± 0,0126 (-0,0014) | 0,3508 ± 0,2560 (+0,0164) | 2,7744 ± 1,5123 (+0,5624) |
| **G7_G0_12** | 0,1187 ± 0,0882 (-0,0001) | 0,0345 ± 0,0274 (-0,0001) | 0,0001 ± 0,0003 | 0,9796 ± 0,0251 (+0,0000) | 0,9871 ± 0,0103 (-0,0001) | 0,3015 ± 0,2142 (-0,0330) | 2,2120 ± 1,3217 (-0,0000) |
| **G7_G0_24** | 0,1186 ± 0,0883 (-0,0002) | 0,0344 ± 0,0274 (-0,0002) | 0,0002 ± 0,0006 | 0,9796 ± 0,0251 (+0,0000) | 0,9870 ± 0,0107 (-0,0002) | **0,2299 ± 0,1468 (-0,1045)** | 2,2120 ± 1,3217 (-0,0000) |
| **G7_G2_12** | 0,1276 ± 0,0861 (+0,0088) | 0,0455 ± 0,0325 (+0,0109) | 0,0093 ± 0,0094 | 0,9759 ± 0,0289 (-0,0037) | 0,9859 ± 0,0122 (-0,0014) | 0,3378 ± 0,2810 (+0,0034) | 2,8571 ± 1,7354 (+0,6450) |
| **G7_G2_24** | 0,1274 ± 0,0861 (+0,0087) | 0,0453 ± 0,0324 (+0,0107) | 0,0092 ± 0,0094 | 0,9759 ± 0,0289 (-0,0036) | 0,9857 ± 0,0128 (-0,0015) | **0,2442 ± 0,1586 (-0,0902)** | 2,8570 ± 1,7354 (+0,6450) |
| **G7_G6_12** | 0,1269 ± 0,0831 (+0,0082) | 0,0443 ± 0,0313 (+0,0097) | 0,0130 ± 0,0138 | 0,9744 ± 0,0379 (-0,0052) | 0,9855 ± 0,0141 (-0,0017) | 0,3589 ± 0,3223 (+0,0245) | 2,7743 ± 1,5123 (+0,5623) |
| **G7_G6_24** | 0,1267 ± 0,0832 (+0,0079) | 0,0441 ± 0,0311 (+0,0095) | 0,0129 ± 0,0136 | 0,9745 ± 0,0379 (-0,0051) | 0,9854 ± 0,0147 (-0,0018) | **0,2516 ± 0,1730 (-0,0828)** | 2,7743 ± 1,5124 (+0,5623) |

### Theo từng điều kiện A, B, C, D

#### A · Âm u (n=10; biên lưới n=5; đường R: NA)

| Biến thể | LPIPS gốc–cuối | LPIPS T–cuối | LPIPS G0–V | DINOv3 cos | Depth | Biên lưới B3 (n=5) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G0 | 0,0340 ± 0,0158 | 0,0190 ± 0,0160 | 0,0000 | 0,9889 ± 0,0066 | 0,9920 ± 0,0052 | 0,3499 ± 0,2154 |
| G1 | 0,0370 ± 0,0168 (+0,0031) | 0,0222 ± 0,0173 (+0,0032) | 0,0025 | 0,9878 ± 0,0074 (-0,0011) | 0,9920 ± 0,0045 (-0,0000) | 0,3537 ± 0,2101 (+0,0039) |
| G2 | 0,0519 ± 0,0242 (+0,0180) | 0,0375 ± 0,0246 (+0,0186) | 0,0155 | 0,9854 ± 0,0105 (-0,0036) | 0,9898 ± 0,0080 (-0,0022) | 0,4000 ± 0,2740 (+0,0502) |
| **G3** | 0,0356 ± 0,0162 (+0,0016) | 0,0206 ± 0,0164 (+0,0016) | 0,0007 | 0,9887 ± 0,0065 (-0,0003) | 0,9917 ± 0,0055 (-0,0003) | 0,3514 ± 0,2203 (+0,0015) |
| G4 | 0,0333 ± 0,0158 (-0,0007) | 0,0185 ± 0,0159 (-0,0005) | 0,0003 | 0,9890 ± 0,0069 (+0,0000) | 0,9917 ± 0,0057 (-0,0004) | 0,3488 ± 0,2165 (-0,0011) |
| **G6** | **0,0565 ± 0,0306 (+0,0225)** | **0,0422 ± 0,0311 (+0,0233)** | 0,0213 | 0,9843 ± 0,0111 (-0,0047) | 0,9903 ± 0,0072 (-0,0018) | 0,3977 ± 0,2613 (+0,0479) |
| **G7_G0_24** | 0,0336 ± 0,0150 (-0,0004) | 0,0185 ± 0,0152 (-0,0004) | 0,0003 | 0,9889 ± 0,0066 (-0,0000) | 0,9923 ± 0,0053 (+0,0002) | **0,2291 ± 0,1498 (-0,1208)** |
| **G7_G2_24** | 0,0513 ± 0,0230 (+0,0173) | 0,0368 ± 0,0234 (+0,0179) | 0,0154 | 0,9855 ± 0,0104 (-0,0034) | 0,9900 ± 0,0081 (-0,0020) | **0,2745 ± 0,1804 (-0,0753)** |
| **G7_G6_24** | 0,0555 ± 0,0288 (+0,0216) | 0,0412 ± 0,0292 (+0,0223) | 0,0208 | 0,9844 ± 0,0110 (-0,0045) | 0,9904 ± 0,0073 (-0,0016) | **0,2878 ± 0,1999 (-0,0620)** |

#### B · Mưa nhẹ (n=10; biên lưới n=2; đường R n=9)

| Biến thể | LPIPS gốc–cuối | LPIPS T–cuối | LPIPS G0–V | DINOv3 cos | Depth | Biên lưới B3 (n=2) | Texture R/T (n=9) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G0 | 0,0542 ± 0,0151 | 0,0264 ± 0,0150 | 0,0000 | 0,9889 ± 0,0108 | 0,9881 ± 0,0154 | 0,6992 ± 0,3019 | 1,5218 ± 0,2649 |
| G1 | 0,0547 ± 0,0152 (+0,0005) | 0,0270 ± 0,0151 (+0,0005) | 0,0019 | 0,9887 ± 0,0118 (-0,0003) | 0,9877 ± 0,0177 (-0,0004) | 0,6954 ± 0,3032 (-0,0038) | 1,5621 ± 0,2986 (+0,0403) |
| G2 | 0,0601 ± 0,0216 (+0,0059) | 0,0330 ± 0,0220 (+0,0066) | 0,0055 | 0,9854 ± 0,0163 (-0,0036) | 0,9866 ± 0,0182 (-0,0016) | 0,6716 ± 0,3679 (-0,0276) | 1,9495 ± 0,3952 (+0,4277) |
| **G3** | 0,0550 ± 0,0158 (+0,0009) | 0,0274 ± 0,0159 (+0,0010) | 0,0004 | 0,9885 ± 0,0111 (-0,0005) | 0,9883 ± 0,0146 (+0,0001) | 0,7049 ± 0,3090 (+0,0057) | 1,5372 ± 0,2767 (+0,0154) |
| G4 | 0,0542 ± 0,0153 (+0,0000) | 0,0265 ± 0,0152 (+0,0001) | 0,0001 | 0,9891 ± 0,0109 (+0,0001) | 0,9882 ± 0,0154 (+0,0000) | 0,6972 ± 0,3099 (-0,0020) | 1,5287 ± 0,2831 (+0,0069) |
| **G6** | 0,0597 ± 0,0182 (+0,0055) | 0,0327 ± 0,0186 (+0,0063) | 0,0056 | 0,9861 ± 0,0157 (-0,0029) | 0,9870 ± 0,0167 (-0,0011) | 0,6910 ± 0,3578 (-0,0082) | 1,9822 ± 0,4534 (+0,4604) |
| **G7_G0_24** | 0,0538 ± 0,0140 (-0,0004) | 0,0260 ± 0,0141 (-0,0004) | 0,0003 | 0,9890 ± 0,0105 (+0,0001) | 0,9881 ± 0,0154 (+0,0000) | **0,4549 ± 0,0437 (-0,2443)** | 1,5218 ± 0,2649 (+0,0000) |
| **G7_G2_24** | 0,0596 ± 0,0203 (+0,0054) | 0,0326 ± 0,0208 (+0,0061) | 0,0056 | 0,9855 ± 0,0161 (-0,0035) | 0,9866 ± 0,0183 (-0,0015) | **0,4527 ± 0,0583 (-0,2465)** | 1,9495 ± 0,3952 (+0,4277) |
| **G7_G6_24** | 0,0592 ± 0,0169 (+0,0050) | 0,0322 ± 0,0175 (+0,0057) | 0,0057 | 0,9862 ± 0,0154 (-0,0028) | 0,9871 ± 0,0168 (-0,0011) | **0,4842 ± 0,0653 (-0,2150)** | 1,9822 ± 0,4534 (+0,4604) |

#### C · Chạng vạng (n=10; biên lưới n=2; đường R n=5)

| Biến thể | LPIPS gốc–cuối | LPIPS T–cuối | LPIPS G0–V | DINOv3 cos | Depth | Biên lưới B3 (n=2) | Texture R/T (n=5) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G0 | 0,1432 ± 0,0420 | 0,0472 ± 0,0355 | 0,0000 | 0,9795 ± 0,0162 | 0,9844 ± 0,0069 | 0,1810 ± 0,1205 | 2,3632 ± 0,6891 |
| G1 | 0,1419 ± 0,0403 (-0,0013) | 0,0463 ± 0,0340 (-0,0008) | 0,0031 | **0,9800 ± 0,0165 (+0,0005)** | **0,9857 ± 0,0058 (+0,0013)** | 0,1833 ± 0,1183 (+0,0023) | 2,4389 ± 0,7157 (+0,0757) |
| G2 | 0,1525 ± 0,0489 (+0,0093) | 0,0601 ± 0,0439 (+0,0130) | 0,0110 | 0,9743 ± 0,0246 (-0,0052) | 0,9845 ± 0,0080 (+0,0001) | 0,1839 ± 0,1166 (+0,0029) | 3,2369 ± 1,2765 (+0,8737) |
| **G3** | 0,1444 ± 0,0435 (+0,0012) | 0,0490 ± 0,0374 (+0,0019) | 0,0008 | 0,9786 ± 0,0178 (-0,0009) | 0,9844 ± 0,0070 (+0,0001) | 0,1866 ± 0,1088 (+0,0056) | 2,3619 ± 0,6865 (-0,0013) |
| G4 | 0,1428 ± 0,0419 (-0,0004) | 0,0473 ± 0,0353 (+0,0001) | 0,0019 | 0,9798 ± 0,0152 (+0,0003) | 0,9851 ± 0,0067 (+0,0007) | 0,1751 ± 0,1152 (-0,0059) | 2,3794 ± 0,7089 (+0,0162) |
| **G6** | 0,1510 ± 0,0471 (+0,0078) | 0,0588 ± 0,0431 (+0,0117) | 0,0118 | 0,9764 ± 0,0205 (-0,0031) | 0,9843 ± 0,0071 (-0,0000) | 0,1877 ± 0,1303 (+0,0067) | 3,2576 ± 1,2088 (+0,8944) |
| **G7_G0_24** | 0,1432 ± 0,0420 (-0,0000) | 0,0471 ± 0,0355 (-0,0000) | 0,0000 | 0,9795 ± 0,0162 (+0,0000) | 0,9844 ± 0,0069 (-0,0000) | **0,1569 ± 0,1546 (-0,0241)** | 2,3632 ± 0,6891 (+0,0000) |
| **G7_G2_24** | 0,1524 ± 0,0489 (+0,0093) | 0,0600 ± 0,0440 (+0,0129) | 0,0109 | 0,9743 ± 0,0246 (-0,0052) | 0,9845 ± 0,0080 (+0,0001) | **0,1623 ± 0,1472 (-0,0187)** | 3,2369 ± 1,2765 (+0,8737) |
| **G7_G6_24** | 0,1509 ± 0,0471 (+0,0078) | 0,0588 ± 0,0431 (+0,0116) | 0,0118 | 0,9764 ± 0,0205 (-0,0031) | 0,9844 ± 0,0072 (+0,0000) | **0,1651 ± 0,1622 (-0,0159)** | 3,2576 ± 1,2088 (+0,8944) |

#### D · Đêm (n=10; biên lưới n=5; đường R n=4)

| Biến thể | LPIPS gốc–cuối | LPIPS T–cuối | LPIPS G0–V | DINOv3 cos | Depth | Biên lưới B3 (n=5) | Texture R/T (n=4) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G0 | 0,2438 ± 0,0280 | 0,0458 ± 0,0296 | 0,0000 | 0,9609 ± 0,0417 | 0,9844 ± 0,0083 | 0,2344 ± 0,1412 | 3,5761 ± 2,2652 |
| **G1** | 0,2382 ± 0,0252 (-0,0056) | 0,0380 ± 0,0236 (-0,0079) | 0,0127 | **0,9679 ± 0,0256 (+0,0070)** | **0,9841 ± 0,0112 (-0,0003)** | 0,2343 ± 0,1371 (-0,0001) | **3,2290 ± 1,9993 (-0,3471)** |
| G2 | 0,2465 ± 0,0286 (+0,0027) | 0,0517 ± 0,0328 (+0,0058) | 0,0050 | 0,9584 ± 0,0459 (-0,0025) | 0,9836 ± 0,0093 (-0,0008) | 0,2419 ± 0,1469 (+0,0075) | 4,4244 ± 2,9137 (+0,8483) |
| **G3** | 0,2450 ± 0,0284 (+0,0012) | 0,0477 ± 0,0301 (+0,0018) | 0,0007 | 0,9610 ± 0,0414 (+0,0001) | 0,9840 ± 0,0086 (-0,0004) | 0,2226 ± 0,1158 (-0,0118) | 3,6440 ± 2,3216 (+0,0679) |
| G4 | 0,2436 ± 0,0287 (-0,0002) | 0,0461 ± 0,0314 (+0,0003) | 0,0027 | 0,9596 ± 0,0455 (-0,0013) | 0,9840 ± 0,0087 (-0,0004) | 0,2147 ± 0,1114 (-0,0197) | 3,6593 ± 2,2281 (+0,0832) |
| **G6** | 0,2413 ± 0,0268 (-0,0025) | 0,0443 ± 0,0276 (-0,0016) | 0,0133 | 0,9508 ± 0,0676 (-0,0101) | 0,9817 ± 0,0160 (-0,0027) | 0,2331 ± 0,1315 (-0,0013) | 3,9526 ± 2,5182 (+0,3765) |
| **G7_G0_24** | 0,2438 ± 0,0280 (-0,0000) | 0,0458 ± 0,0296 (-0,0000) | 0,0000 | 0,9610 ± 0,0417 (+0,0001) | 0,9832 ± 0,0113 (-0,0012) | **0,1698 ± 0,0930 (-0,0646)** | 3,5759 ± 2,2654 (-0,0002) |
| **G7_G2_24** | 0,2465 ± 0,0286 (+0,0027) | 0,0517 ± 0,0329 (+0,0058) | 0,0051 | 0,9585 ± 0,0459 (-0,0025) | 0,9817 ± 0,0143 (-0,0027) | **0,1634 ± 0,0921 (-0,0711)** | 4,4242 ± 2,9140 (+0,8481) |
| **G7_G6_24** | 0,2413 ± 0,0268 (-0,0025) | 0,0443 ± 0,0276 (-0,0016) | 0,0133 | 0,9508 ± 0,0676 (-0,0101) | 0,9797 ± 0,0219 (-0,0047) | **0,1568 ± 0,0775 (-0,0776)** | 3,9523 ± 2,5185 (+0,3762) |

*(Các dòng `G7_*_12` đầy đủ nằm trong [summary.csv](summary.csv).)*

### Tác động G7 riêng trên 7 slot có biên lưới XAI 3×3 vùng Inpaint (`A02, A05, A10, B09, C08, D02, D07`)

| Biến thể | Biên lưới B3 (n=7) | Mức giảm vs bản 3px | LPIPS T–cuối | DINOv3 cos | Depth |
| --- | ---: | ---: | ---: | ---: | ---: |
| G0 (3px) | 0,3927 ± 0,3123 | — | 0,0429 ± 0,0267 | 0,9740 ± 0,0323 | 0,9887 ± 0,0101 |
| **G7_G0_12** | 0,3268 ± 0,2843 | -16,8% | 0,0424 ± 0,0264 | 0,9741 ± 0,0322 | 0,9880 ± 0,0127 |
| **G7_G0_24** | **0,1836 ± 0,1568** | **-53,2%** | 0,0416 ± 0,0264 | 0,9741 ± 0,0321 | 0,9873 ± 0,0146 |
| G2 (3px) | 0,4309 ± 0,3407 | — | 0,0553 ± 0,0322 | 0,9697 ± 0,0327 | 0,9883 ± 0,0108 |
| **G7_G2_12** | 0,4036 ± 0,3834 | -6,3% | 0,0546 ± 0,0314 | 0,9698 ± 0,0327 | 0,9869 ± 0,0154 |
| **G7_G2_24** | **0,2165 ± 0,1968** | **-49,8%** | 0,0534 ± 0,0309 | 0,9702 ± 0,0327 | 0,9860 ± 0,0181 |
| G6 (3px) | 0,4249 ± 0,3367 | — | 0,0531 ± 0,0325 | 0,9738 ± 0,0258 | 0,9852 ± 0,0200 |
| **G7_G6_12** | 0,4411 ± 0,4399 | +3,8% | 0,0521 ± 0,0311 | 0,9738 ± 0,0259 | 0,9833 ± 0,0258 |
| **G7_G6_24** | **0,2264 ± 0,2180** | **-46,7%** | 0,0508 ± 0,0300 | 0,9742 ± 0,0258 | 0,9828 ± 0,0276 |

---

## 3. Đánh giá trực tiếp trên toàn bộ 40 gallery và 7 ảnh cận cảnh 1:1

1. **Thay đổi thời tiết và ánh sáng so với ảnh gốc và T:**
   - **G3 (CFG `[8.0, 8.5, 8.0, 8.5]`):** Thay đổi rất nhỏ so với G0 (`LPIPS G0–G3 = 0,0006` toàn tập), hầu như không thể phân biệt bằng mắt thường trên 40 ảnh; không cải thiện độ chân thực mây âm u, mưa hay cảnh đêm.
   - **G6 (prompt G1 + strength G2):** Tạo thay đổi thời tiết rõ nhất ở **A** (`A02`, `A03`, `A07` chuyển từ trời xanh sang mây xám nhiều lớp rõ hơn hẳn G0/G1/G2) và tăng sắc xanh tím chiều muộn ở một số ca **C** (`C01`, `C07`, `C09`). Tuy nhiên lợi ích này đi kèm đánh đổi rất khác nhau giữa các mã (xem mục 3).
2. **Dấu hiệu mưa, mặt đường ướt và tính chân thực của cảnh đêm:**
   - **Mã B (mưa nhẹ):** Trên cả 10 ảnh B, không có biến thể nào tạo được vệt mưa rơi rõ hay mặt đường phản chiếu ướt thuyết phục trên cảnh nắng khô (`B02`, `B04`, `B07`, `B10`); `B05` vốn đã có đường ướt từ ảnh gốc; `B03` vẫn là hành lang trong nhà. Điểm sáng lớn của **G6** ở mã B là **`B09`**: kết hợp negative prompt G1 đã **xóa sạch vạch kẻ trắng dài giả** mà G2 từng vẽ giữa đường trong khi vẫn giữ mây mưa đậm. Dù vậy, trên mặt đường sỏi/nhựa (`B06`, `B08`, `B10`), cả G2 và G6 vẫn tăng hạt/đốm tối (`Texture R/T` tăng từ `1,52` lên `1,95–1,98`).
   - **Mã D (đêm):** Hầu hết ca có nắng gắt (`D04`, `D06`, `D08`, `D09`) vẫn mang cảm giác **ban ngày giảm sáng** vì bóng đổ nắng và phản xạ sáng trên kiến trúc/xe/đường nằm trong `L`/`K` (theo `T` với `gain = 0,18`). Không biến thể CFG (G3) hay strength cao (G2/G6) nào khắc phục được giới hạn vật lý này; ngược lại, strength `0,86` ở G6 làm hỏng nặng bảo toàn địa lý ở `D10`.
3. **Biên chữ nhật XAI (G7 12px vs 24px), texture bất thường, vạch giả và biến đổi địa lý:**
   - **G7 cận cảnh 1:1 ([seam-D07](seam-D07.jpg), [seam-A02](seam-A02.jpg), [seam-A05](seam-A05.jpg), [seam-A10](seam-A10.jpg), [seam-B09](seam-B09.jpg), [seam-C08](seam-C08.jpg), [seam-D02](seam-D02.jpg)):**
     - Trên biên **`R ↔ K`** (`D07`, phần trên `A02`), **G7-24px** xóa gần như hoàn toàn cạnh chữ nhật sắc trên bầu trời, trong khi đường viền pháo đài (`D07`) và mái nhà/tán cây (`A02`) giữ nguyên sắc nét tuyệt đối (Keep = 0, không lem qua biên địa lý).
     - Trên biên **`R ↔ L`** (`A05`, `A10`, `B09`, `C08`), **G7-24px** làm mềm đáng kể cạnh cắt sắc (giảm `grid_residual_near` 47%–53% trên 7 slot), vượt trội rõ **12px** (vốn quá hẹp, ở `cut ± 8` vẫn nằm trong dốc gắt). Tuy nhiên, soi cận cảnh 1:1 chỉ ra một giới hạn cơ chế: vì `R` feather về `T` gốc còn ô `L` kề bên đã bị điều biến về `ratio × T` (và tự feather về `T` trong 3px), nên G7-24px tạo một dải chuyển sáng mảnh màu `T` dọc biên `R ↔ L` (rõ nhất ở `A05` khi mây âm u đậm đối lập trời xanh).
   - **Lỗi biến đổi địa lý nghiêm trọng ở G6 (`D10` Ecuador):** Trên [D10](D10.jpg), `G6` (prompt G1 + strength `0,86`) **bịa ra cả một dãy núi tuyết giả lớn** trên vùng trời R bên phải — phá vỡ tính chân thực địa lý và kéo tụt DINOv3 (`0,9508` so với `0,9679` của G1) lẫn Depth (`0,9817`). Đây là minh chứng rõ vì sao không thể dùng LPIPS đơn lẻ để chọn cấu hình.
   - **Vạch đường giả & texture hạt:** `G1` là biến thể kiểm soát tốt nhất cả hai lỗi này ở D (`D02` bỏ vạch giả, `D05` giảm hạt quanh xe máy; `Texture R/T = 3,23`) và C (`C03`, `C05` giữ đường sạch; `2,44` so với `3,24–3,26` của G2/G6).

---

## 4. Đề xuất cấu hình tốt nhất theo điều kiện (cân bằng Diversity & Geographic Preservation)

| Điều kiện | Cấu hình đề xuất cho review | Lý do định lượng & trực quan | Lưu ý / Đánh đổi |
| --- | --- | --- | --- |
| **A · Âm u** | **G6 + G7 (24px)** *(phương án thận trọng: G2 + G7 24px)* | Đổi trời xanh sang mây xám rõ và thuyết phục nhất (`A02`, `A03`, `A07`; `LPIPS T–B3 = 0,0412`), giữ vững DINOv3 (`0,9844`) và Depth (`0,9904`); G7-24px giảm mạnh biên chữ nhật trời (`0,3977 → 0,2878`). | Còn đốm nhỏ trên khoảng trời hẹp `A01` và tương phản R–L ở `A05` (G2 dịu hơn một chút ở 2 ca này nhưng trời kém âm u hơn ở `A02`/`A03`/`A07`). |
| **B · Mưa nhẹ** | **G1 + G7 (24px)** *(nếu chấp nhận hạt đường mạnh hơn: G6 + G7 24px)* | Bảo toàn mặt đường sạch (`Texture R/T = 1,56` vs `1,95–1,98` ở G2/G6), tránh đốm giả trên sỏi `B08`, DINOv3 cao (`0,9887`), G7-24px làm mượt biên trời `B09`. Nếu cần diversity cao hơn, **G6 vượt trội G2** vì xóa được vạch trắng giả ở `B09`. | Tín hiệu mưa/đường ướt còn yếu trên ảnh nắng khô; `B03` trong nhà là vấn đề routing, không phải diffusion. |
| **C · Chạng vạng** | **G1 + G7 (24px)** | Đạt cân bằng tốt nhất: sắc chiều tự nhiên (`C01`, `C04`, `C09`), DINOv3 (`0,9800`) và Depth (`0,9857`) cao nhất, không sinh hạt trắng nặng trên mặt đường `C03`/`C05` như G2 và G6 (`2,44` vs `3,24–3,26`), G7-24px làm dịu biên trời `C08`. | Độ chuyển sắc bầu trời nhẹ hơn G6 một chút ở `C01`/`C07`. |
| **D · Đêm** | **G1 + G7 (24px)** | Rõ ràng vượt trội mọi biến thể khác: DINOv3 cao nhất (`0,9679`), hạt đường thấp nhất (`3,23`), bỏ vạch giả `D02`, giảm nhiễu quanh xe máy `D05`, tránh hoàn toàn lỗi bịa núi giả của G6 trên `D10`, và G7-24px xóa gần hết khung chữ nhật trời `D07`. | Cảnh nắng gắt (`D04`, `D06`, `D08`) vẫn giống ban ngày giảm sáng do bóng nắng nằm trong `L`/`K`. |

- **G3** bị loại (tác động quá nhỏ, `LPIPS G0–G3 = 0,0006`).
- **G7 (24px)** nên bật bổ trợ cho mọi mã (chỉ tác động các slot có biên nhân tạo lưới XAI 3×3 vùng R, Keep error = 0, không chạm biên địa lý, không tốn thêm diffusion).

**Trạng thái dừng:** Cấu hình benchmark chính thức [configs/base.json](../../configs/base.json) vẫn giữ nguyên G0. Chưa chạy full generation, pool locking chính thức, pilot hoặc classifier. Dừng tại Phase 5 để người dùng review.
