# GeoCERA — Phase 5 Generation Refinement Round 11.6
## Road Marking Refinement & Fragmentation Reduction: Semantic, Photometric, Geometric and Spatial Verification

- **Repository:** `https://github.com/HiimRaccoon/GeoPreserve`
- **Branch:** `geocera/phases-1-3`
- **Reference Commit (Round 11.5):** `579ad31a96383f2f77b0b4145a304115d85c3d9c`
- **Phạm vi dữ liệu:** Đúng **40 slot B3 đã khóa** (`A01–A10`, `B01–B10`, `C01–C10`, `D01–D10`, 40 ảnh nguồn duy nhất từ `reports/phase5-qualitative-b3/sample.jsonl`), tách tiền thực nghiệm thành **12 nguồn Calibration** và **28 nguồn Locked Evaluation** (`configs/round11_6_experimental.json`).
- **Baseline chính thức:** `M0 == Round 11.5 F0` (`S4_cons` + 32-ctrl StreetCLIP P2 CRN + Post-XAI Guard `G3`), xác minh **bit-exact parity 40/40** (`baseline-parity.csv`).
- **Quyết định thực nghiệm:** Chọn **`M4` (Revised Overlap Gate + Multi-scale Masked CIELAB D65 + 17-Feature CC Geometry + Spatial Continuity Graph, giữ nguyên circular dilation gốc `r = 3`)** là **Best Experimental Candidate** với trạng thái nghiệm thu **`CONDITIONAL`** (chưa promote vào core, chưa chạy Stage 3 SD1.5 diffusion hoặc pilot 48 ảnh). **Loại bỏ `M5` (Adaptive Dilation)** và **`M6` (Auxiliary Depth)** do bằng chứng thực nghiệm mù cho thấy `M5` làm giảm mạnh recall vạch đường và tăng ngược lại phân mảnh, còn `M6` không mang lại cải thiện recall nào.
- **Interactive Offline Gallery:** Mở trực tiếp [`index.html`](index.html) trong trình duyệt (0 CDN, 0 API ngoài) để duyệt đủ **40/40 slot**, **80 board 12-panel** (`40 Board A Stage 1` + `40 Board B Downstream`), **80 crop 1:1 native**, **6 biểu đồ đa panel**, và **live mask toggles**.

---

## 1. Tóm tắt điều hành (Executive Summary)

1. **Khám phá nguyên nhân gốc rễ (Forensic Audit Stage 1, Exp A & B):**
   - Pipeline gốc `src/geocera/models/segmentation.py` có **109 ứng viên T1** thuộc `MARKING_CANDIDATES = {"road marking", "lane marking", "unknown:road", "unknown:lane"}` trên 40 slot (`53 lane marking`, `28 road marking`, `28 unknown:road`). Tái chạy forensic `GroundingDINO + SAM2` đạt **IoU = 1.00000** trên **109/109 ứng viên** so với cache gốc.
   - **Hiệu đính quy gán Round 11.5:** Script chẩn đoán Round 11.5 chỉ khớp chuỗi `"marking" in label` (bỏ sót toàn bộ **28 ứng viên `unknown:road`**) và dùng `ndimage.binary_dilation(..., iterations=3)` (hình thoi Manhattan `25 px/điểm`) thay vì đĩa tròn core `x² + y² <= 9` (`29 px/điểm`), làm thiếu **`290,679 px`** bảo vệ vạch đường thực tế (`1,279,874 px` báo cáo cũ so với **`1,570,553 px`** chính xác; sai lệch riêng do kernel hình thoi vs đĩa tròn là **`49,852 px`**).
   - **Ba cơ chế gây phân mảnh & khóa giả:** (i) Cổng overlap `2 * overlap < road.sum()` khiến **36/109 ứng viên** (như `A08 m0001`, `D01`, `D09`) bỏ qua hoàn toàn bộ lọc sơn và khóa cả mặt đường; (ii) Bộ lọc White Top-Hat `9×9` RGB mất sạch vạch trắng rộng `>= 9 px` (**0.0% recall** trên synthetic `white_width_09px..48px` và `zebra_crossing_18px`) và bỏ sót vạch màu có độ sáng tương đương mặt đường (**12.1% recall** trên `arrow_and_colored_lane`, bỏ sót viền xanh F1 `D02`), trong khi cho lọt các hạt đá/sỏi/bóng nắng; (iii) Phép giãn đĩa tròn `r = 3` khuếch đại mỗi hạt nhiễu `1 px` lên **29×** (`200 speckles -> 5,800 px` kiểm chứng chính xác; trung bình thực tế trên 40 ảnh là **`3.44×`**, tổng `774,867 -> 1,570,553 px = 2.03×`).

2. **Kết quả Ablation 10 biến thể × 40 slot = 400 đánh giá (tái tính Stage 2 StreetCLIP P2 FP32 thực sự):**
   - **Bất biến an toàn 100%:** `0 px` vi phạm trên `UI`, `P_other_T1` và `P_immutable` across tất cả `400/400` cặp `(slot, variant)` (`immutable-protection-audit.csv`).
   - **Đột phá của `M4` trên bộ kiểm toán mù 836 điểm (39/40 slot có đường; 167 điểm double-annotation mù hoàn toàn tráo thứ tự đạt `kappa = 1.0000`, intra-rater):**
     - **Marking Recall vượt cả baseline `M0`:** Toàn bộ 40 slot **`82.9%` (`68/82`)** so với `M0` `80.5%` (`66/82`, **`+2.4 pp`**); trên **28 slot Locked Evaluation** đạt **`84.5%` (`49/58`)** không trọng số (`+8.6 pp` so với `M0` `75.9%`) và **`85.4%`** có trọng số Horvitz-Thompson (`+9.5 pp` so với `M0` `75.9%`).
     - **0 (ZERO) điểm vạch đường / sơn màu / bó vỉa sơn thật bị đẩy từ `Keep -> Inpaint`** dưới `M4` trên toàn bộ 836 điểm! Chỉ 5 điểm vạch/sơn thật chuyển `Keep -> Light-only` (`A08#2`, `A08#10`, `A08#20`, `A09#5`, `B07#22`).
     - **Giảm phân mảnh cực mạnh & có ý nghĩa thống kê (Holm-Bonferroni):** Tổng số `Road Keep CC` giảm **`2,939 -> 1,372` (`-53.3%`, `Δmean = -39.18`, `95% CI [-59.10, -21.75]`, `p_holm = 0.0004`)**; trên 20 slot phân mảnh cao nhất giảm **`-59.9%` (`2,597 -> 1,042`)**; mật độ biên giảm **`-52.8%` (`95.4 -> 45.0`, `32 thắng / 8 hòa / 0 thua`, `p_holm = 0.0004`)**.
     - **Giảm False Protection Rate (FPR) rõ rệt:** `FPR = FP/(FP+TN)` giảm **`64.1% -> 43.6%` (`-20.5 pp`)** không trọng số và giảm **`21.0% -> 5.8%` (`-72.4%` tương đối)** có trọng số HT (trên Locked-Eval-28: `22.2% -> 5.7%`, với độ chính xác giải phóng nền **`BG Release Precision = 99.1%`** HT-weighted!).
     - **Khôi phục diện tích đường chỉnh sửa thực tế sau Stage 2 XAI:** `road_editable_frac` tăng **`64.43% -> 76.88%` (`+12.45 pp`, `p_holm = 0.0018`)**, `E_frac` toàn ảnh tăng **`56.98% -> 58.97%` (`+1.99 pp`, `p_holm = 0.0089`)**, với **`827,166 / 1,109,287 px` (`74.6%`)** thực sự chuyển sang editable sau tái chấm điểm StreetCLIP P2 32-ctrl.
   - **Phát hiện bác bỏ `M5` (Adaptive Dilation) và `M6` (Auxiliary Depth):**
     - `M5` thu hẹp bán kính giãn xuống `r = 1–2 px` trên các vạch mảnh/xa đã làm **sụt mạnh Marking Recall từ `82.9% -> 70.7%` (`-12.2 pp`; Locked-Eval-28 sụt `84.5% -> 69.0%`)**, đẩy 2 điểm vạch thật (`B06#10`, `D02#16`) vào `Inpaint` và làm **tăng ngược lại phân mảnh (`keepCC 1,372 -> 1,598`, `p_holm = 0.0044`, 24/40 slot tệ hơn!)** do tách rời các mảnh gần nhau. Đối chứng `M0-D` khẳng định quy luật này: chỉ giảm bán kính giãn không lọc nhiễu làm `keepCC` **bùng nổ `2,939 -> 9,189` (`3.13×`, `p_holm = 0.0002`)**.
     - `M6` chỉ cứu thêm `38` component (`+1,043 px` toàn tập, `5/40` fallback), **0 cải thiện** trên toàn bộ 836 điểm kiểm toán (`Recall 70.7% -> 70.7%`, `CritRel 20 -> 20`).

![Figure 1 — Blinded Audit Protection Quality & Pareto Frontier](figures/fig01_recall_precision_pareto.png)

---

## 2. Động lực nghiên cứu & Giới hạn kiến trúc từ Round 11.5

Round 11.5 xác nhận rằng khi bổ sung lớp phủ đường bằng OneFormer (`S4_cons`), mặt đường trong 40 slot B3 vẫn bị lỗ chỗ ("hiệu ứng polka-dot") bởi hàng nghìn vùng `Keep` nhỏ (`Road Keep CC = 2,939`, diện tích bảo vệ gắn với ứng viên vạch đường chiếm tới **`1.57 M px`**), làm giảm tỷ lệ mặt đường chỉnh sửa xuống `64.43%` và cản trở các vòng sinh hiệu ứng mặt đường ướt/tối sau này. Tuy nhiên, Round 11.5 chưa cô lập chính xác nguồn gốc từng pixel bảo vệ (dùng khớp chuỗi `"marking"` và dilation hình thoi), chưa kiểm chứng cơ chế bypass cổng overlap, và chưa tái tính Stage 2 XAI thực tế sau khi tinh chỉnh Stage 1. Round 11.6 giải quyết triệt để các câu hỏi này mà không thêm bất kỳ model checkpoint mới nào và không chạm core pipeline.

---

## 3. Cơ sở khoa học & Đối chiếu tài liệu gốc

Tất cả công trình tham khảo được xác minh nguồn gốc sơ cấp trước khi khóa cấu hình (`configs/round11_6_experimental.json`), phân biệt rõ thành phần kế thừa từ tài liệu gốc và đề xuất mới của GeoCERA:

| STT | Tài liệu gốc đã xác minh | Nguyên lý kế thừa trực tiếp | Điều chỉnh / Đề xuất riêng của GeoCERA Round 11.6 |
|---|---|---|---|
| 1 | Meyer (1978/1979); Soille (2003), *Morphological Image Analysis*, Springer | Phép biến đổi White Top-Hat (`I - open(I, B)`) loại bỏ nền biến thiên chậm nhưng bị giới hạn băng thông bởi kích thước phần tử cấu trúc `B` (`w < |B|`). | Chứng minh định lượng giới hạn băng thông `9×9` của core (`0%` recall khi `w >= 9 px`) và thay bằng hệ đa tỷ lệ có mặt nạ nền sạch `S = {5, 9, 17, 33, 65}`. |
| 2 | Aly (IEEE IV 2008, `arXiv:1411.7113`), *Real time Detection of Lane Markers in Urban Streets* | Độ tương phản sáng cục bộ theo chiều ngang và tính thẳng hàng/liên tục dọc theo vạch đứt. | Kết hợp chuẩn hóa MAD cục bộ hai pha trong CIELAB D65 (bất biến hướng) và đồ thị liên tục không gian `G = (V, E)` không vẽ bắc cầu qua khoảng trống. |
| 3 | Borkar, Hayes & Smith (ICIP 2009 / IEEE T-ITS 2012), *A Novel Lane Detection System with Efficient Ground Truth Generation* | Mô hình chuẩn hóa độ sáng nền thích nghi và liên kết các đoạn vạch đứt tuyến tính. | Chuẩn hóa nền hai pha loại bỏ pixel nghi sơn ở pha 1 để tránh vạch rộng tự làm phồng ngưỡng nền cục bộ (`MAD`). |
| 4 | Wu & Ranganathan (IEEE IV 2012), *A Practical System for Road Marking Detection and Recognition* | Đặc trưng hình học thành phần liên thông (độ dài, độ mảnh, hình chữ nhật, tỷ lệ khung) cho vạch kẻ, mũi tên và ký hiệu mặt đường. | Mở rộng thành 17 đặc trưng hình học + chính sách an toàn 3 trạng thái (`CONFIRMED / UNCERTAIN / CONFIRMED_BACKGROUND`), cấm tuyệt đối ngưỡng `area < 100` đơn thuần. |
| 5 | Bar Hillel et al. (MVA 2014), *Recent progress in road and lane detection: a survey* | Phân loại thách thức thực địa: bóng đổ, vạch phai mờ, đa màu (trắng/vàng/xanh/đỏ), sỏi đá, cobblestone. | Thiết kế bộ kiểm thử tổng hợp Exp A5 có đối chứng và bảng nhãn 14 lớp mù bao phủ toàn bộ vật liệu và sơn màu thực tế. |
| 6 | Liu et al. (ECCV 2024, `arXiv:2303.05499`), *Grounding DINO*; Ravi et al. (2024, `arXiv:2408.00714`), *SAM 2* | Hiểu cơ chế gán nhãn mở (`box_threshold`, `text_threshold`) và sự phóng đại mask ở mức đối tượng/mặt đường của SAM 2. | Sử dụng nguyên mask/box khóa từ cache Stage 1 + replay `marking_prompts` để đối chiếu forensic 1:1 (không thay đổi trọng số). |
| 7 | Yang et al. (NeurIPS 2024, `arXiv:2406.09414`), *Depth Anything V2* | Độ sâu nghịch đảo tương đối đơn ảnh (relative inverse depth) chỉ ổn định về mặt thứ tự tương quan cục bộ, không phải độ sâu mét tuyệt đối. | Đưa vào nhánh phụ trợ `M6` kèm cơ chế fallback tất định về `M5` khi hồi quy tuyến tính `log(width) ~ log(depth)` không đạt độ tin cậy; không bao giờ xóa vạch đã xác nhận chỉ vì depth. |

---

## 4. Kiến toán nguồn gốc & Bất biến bảo vệ (Exp A & Exp B)

### 4.1. Kiểm toán forensic pipeline gốc (`candidate-audit.csv`, `overlap-gate-audit.csv`)
- **Tổng ứng viên T1 thuộc `MARKING_CANDIDATES`:** **109 ứng viên** trên 40 slot (`53 lane marking`, `28 road marking`, `28 unknown:road`; `0` ứng viên bị lọc về rỗng hoàn toàn).
- **Parity tái lập raw SAM2:** Tái chạy `marking_prompts` trên UIT kết hợp `prior_segment_sha256` từ `runs/baseline` khớp **IoU = 1.00000** trên **109/109 ứng viên** so với mask đã lưu trong cache `c2-markings-checked-09fdfda72c90`.
- **Phân rã cổng overlap của core (`filter_road_marking`):**
  - `filtered_by_core_gate`: **73/109** ứng viên đi qua White Top-Hat `9×9`.
  - `bypass_zero_overlap`: **23/109** ứng viên không giao với T2 road/sidewalk.
  - `bypass_road_cov_lt_0.5`: **7/109** ứng viên giao mặt đường nhưng `2 * overlap < road.sum()`.
  - `bypass_both_cov_lt_0.5`: **6/109** ứng viên rơi vào vùng biên thấp cả hai tỷ lệ.
  - Tổng cộng **36/109 ứng viên (33.0%)** bỏ qua bộ lọc sơn, gây ra các khối khóa khổng lồ trên mặt đường trống như `A08 m0001` (`79,078 px`), `D01` (`173,229 px` khóa gần như toàn bộ phố Macao), `A04` (`119,221 px`), `D09` (`39,669 px`).

### 4.2. Hiệu đính quy gán Round 11.5 (`attribution-correction.csv`) & Provenance độc lập (`source-provenance.csv`)
- **Round 11.5 (khớp chuỗi `"marking"` + dilation hình thoi `25 px/pt`):** `1,279,874 px`, `81` ứng viên, `3,292` Road CCs.
- **Core Labels + dilation hình thoi:** `1,520,701 px` (tăng **`+240,827 px`** nhờ bổ sung **28 ứng viên `unknown:road`** bị bỏ sót, ví dụ `D02 m0000` từ `235 px` lên `3,395 px`).
- **Core Labels + Exact Circular Disk `r = 3` (`29 px/pt`):** **`1,570,553 px`**, `109` ứng viên, `3,241` Road CCs (**`+49,852 px`** chênh lệch thuần do đĩa tròn vs hình thoi; tổng thiếu hụt của Round 11.5 = **`290,679 px`**).
- **Provenance độc lập (`P_other_T1` xây riêng, không dùng `P_orig & ~P_marking`):** Độ giao thực tế `P_marking_dilated ∩ P_other_T1` chỉ là **`688 px`** toàn tập; kiểm tra hợp `P_marking_dilated ∪ P_immutable` khớp **40/40 bit-exact** với `protected_union` gốc (`union_exact_parity = 40/40`).
- **Khuếch đại dilation (`dilation-audit.csv`):** Tổng `P_marking_raw = 5,706,759 px` -> `P_marking_filtered = 774,867 px` -> `P_marking_dilated = 1,570,553 px` (**`2.03×`** toàn tập, trung bình theo ảnh **`3.44×`**, đỉnh **`8.72×`**).

![Figure 4 — Dilation Amplification & Round 11.5 Attribution Correction](figures/fig04_dilation_amp_and_r115_correction.png)

---

## 5. Bộ kiểm thử tổng hợp có đối chứng (Exp A5 — `synthetic-tests.csv`)

16 kịch bản tổng hợp tất định (`0` diffusion, ground-truth chính xác đến từng pixel) chứng minh cơ chế toán học của từng tầng `M0 -> M5`:

| Nhóm kiểm thử | Kịch bản tiêu biểu | `M0` Recall / FP / CC | `M1` | `M2` (CIELAB) | `M3/M4` (Geom+Spat) | `M5` (AdDil) | Kết luận cơ chế |
|---|---|---|---|---|---|---|---|
| Bypass gate (`01%–25%` road) | `bypass_asphalt_25pct` (GT=0) | FP=`26,512 px`, CC=1 | **FP=0, CC=0** | **FP=0, CC=0** | **FP=0, CC=0** | **FP=0, CC=0** | M1 bịt hoàn toàn lỗ hổng `2*overlap < road.sum()`. |
| Băng thông độ rộng (`1–64 px`) | `white_width_09px..48px` | **Recall = 0.0%** | 0.0% | **100.0%** | **100.0%** | **100.0%** | Core `9×9` mất sạch vạch `>= 9 px`; đa tỷ lệ `S={5..65}` khôi phục `100%` tới `48 px` (`65.0%` tại `64 px`). |
| Vạch ngựa vằn rộng | `zebra_crossing_18px` (6 thanh) | **Recall = 0.0%** (0 px) | 0.0% | **100.0%** (6 CC) | **100.0%** (6 CC) | **100.0%** (6 CC) | Xác nhận lỗi bỏ sót vạch rộng của core và năng lực khôi phục của đa tỷ lệ. |
| Sơn màu + mũi tên | `arrow_and_colored_lane` | **Recall = 12.1%** | 12.1% | **100.0%** | **100.0%** | **100.0%** | Kênh sắc độ bất biến tông màu `ΔC*` phát hiện làn xanh zero-shot không hardcode màu. |
| Khuếch đại nhiễu hạt | `isolated_200_speckles` (GT=0) | FP=**`5,800 px` (`29.0×`)**, CC=200 | FP=5,800 | FP=5,800 | **FP=0, CC=0** | **FP=0, CC=0** | Hình học CC (`M3`) loại sạch 200 hạt `1 px` trước khi giãn nở. |
| Bóng râm & vạch phai | `shadow_dapple_and_dashed`, `faded_perspective_dashes` | Recall=100% | 100% | 100% | 100% | 100% | Không làm mất vạch đứt trong bóng râm hoặc phối cảnh xa. |

![Synthetic Proof — Zebra Crossing 18px](synthetic/synth_zebra_crossing_18px.png)
![Synthetic Proof — Arrow & Colored Lane](synthetic/synth_arrow_and_colored_lane.png)
![Synthetic Proof — 200 Isolated Speckles](synthetic/synth_isolated_200_speckles.png)

---

## 6. Thiết kế thuật toán `M1–M6` và các đối chứng chẩn đoán

- **`M0` (Baseline):** Tái tạo bit-exact `Round 11.5 F0` (`40/40` khớp `caps_sha256`).
- **`M1` (Revised Semantic Overlap Gate):** Loại bỏ quy tắc bypass `road_coverage < 0.5`. Dùng tỷ lệ bao phủ ứng viên trên mặt đường/vỉa hè `S_rs = |C ∩ (road ∪ sidewalk)| / |C|`: vùng nội đường `S_rs >= 0.80` luôn qua lọc sơn; vùng chuyển tiếp `[0.30, 0.80)` chỉ lọc phần nằm trên đường/vỉa hè và bảo toàn phần ngoài đường; `< 0.30` bảo toàn bảo thủ.
- **`M2` (+ Two-Pass Multi-Scale Masked CIELAB D65):** Chuyển sRGB tuyến tính sang CIE L*a*b* (D65), tính tương phản sáng cục bộ `ΔL*`, điểm chuẩn hóa `z_L` (theo MAD cục bộ hai pha loại bỏ pixel nghi sơn ở pha 1), và độ lệch sắc độ bất biến tông màu `ΔC* = sqrt((a* - μ_a)² + (b* - μ_b)²)` trên 5 tỷ lệ `S = {5, 9, 17, 33, 65}` chỉ trong nền đường hợp lệ.
- **`M3` (+ 17-Feature CC Geometry & 3-State Safety Policy):** Trích xuất 17 đặc trưng thành phần liên thông (diện tích, chu vi, góc PCA, trục chính/phụ, độ mảnh, độ đặc, tính chữ nhật, độ gọn, chiều dài khung xương, bề rộng cục bộ trung vị, CV bề rộng, độ đồng nhất màu, `ΔL*`, `ΔC*`, `ΔE*`, `z_L`, độ sắc nét biên, khoảng cách tới biên đường/bảo vệ khác). Phân loại 3 trạng thái: `CONFIRMED_MARKING` (giữ), `UNCERTAIN` (bảo toàn bảo thủ!), `CONFIRMED_BACKGROUND` (loại bỏ — chỉ xả các hạt cô lập hoặc vết nhiễu đa chiều xác định, tuyệt đối không dùng quy tắc `area < 100` đơn thuần).
- **`M4` (+ Spatial Continuity Graph `G = (V, E)`, giữ `r = 3`):** Xây đồ thị kết nối giữa các thành phần cùng hướng modulo 180° (đứt nét thẳng hàng / cong mượt) và song song (vạch đôi / ngựa vằn), cứu các thành phần vạch phai/đứt yếu (`478` thành phần được cứu trên 40 ảnh) mà **không bao giờ vẽ nối qua khoảng trống nền đường**.
- **`M5` (+ Component-Width Adaptive Circular Dilation):** Áp dụng `r_i = clip(round(α · w_i), 1, 3)` (`α = 0.20`) chỉ trên nhánh `CONFIRMED_MARKING` (`UNCERTAIN` và `P_other_T1` giữ `r = 3`).
- **`M6` (+ Auxiliary Depth Consistency):** Kiểm tra tương quan đơn điệu giữa bề rộng thành phần và inverse depth từ Depth Anything V2 (fallback tất định về `M5` trên 5/40 slot không đủ độ tin cậy).
- **Đối chứng chẩn đoán:** `M0-D` (chỉ adaptive dilation trên `M0`), `M2-S` (`M2` + spatial graph không có lọc hình học đầy đủ), `M0-U` (chẩn đoán cận trên bỏ toàn bộ nhánh bảo vệ vạch đường nhưng giữ nguyên 100% `P_immutable` — **chỉ để chẩn đoán, cấm dùng sinh ảnh**).

---

## 7. Kết quả định lượng tổng hợp trên 40 slot (`per-variant-summary.csv`)

| Variant | Vai trò | `E_mean ± SD` (%) | `ΔE vs M0` (pp) | `Road Editable` (%) | `Road Keep CC` (mean) | `Marking Dilated` (px) | `S1 Rel -> S2 Rec` (px, %) | `Bnd / 1k Edit` | Audit Rec (All40 / Eval28) | Audit Prec / F1 (All40) | `FPR` (All40 / HT) | `FDR` (All40 / HT) | `CritRel` (All40) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`M0`** | Baseline (`F0`) | `56.98 ± 18.39` | `+0.00` | `64.43` | `2,939` (`73.5`) | `1,570,553` | `0 -> 0` (`—`) | `95.4` | `80.5%` / `75.9%` | `13.7%` / `0.234` | `64.1%` / `21.0%` | `86.3%` / `90.7%` | `0` |
| `M1` | Overlap Gate | `57.43 ± 19.35` | `+0.45` | `66.58` | `2,972` (`74.3`) | `1,190,268` | `378,459 -> 262,782` (`69.4%`) | `95.8` | `80.5%` / `75.9%` | `15.0%` / `0.252` | `57.6%` / `16.6%` | `85.0%` / `88.5%` | `0` |
| `M2` | + Multi-Scale Lab | `59.79 ± 18.64` | `+2.81` | `79.98` | `1,671` (`41.8`) | `435,106` | `1,156,169 -> 983,666` (`85.1%`) | `42.1` | `73.2%` / `74.1%` | `22.1%` / `0.340` | `32.4%` / `4.9%` | `77.9%` / `77.0%` | `20` |
| `M3` | + CC Geometry | `59.72 ± 19.52` | `+2.74` | `79.78` | **`1,337`** (`33.4`) | `480,250` | `1,127,581 -> 963,071` (`85.4%`) | `45.9` | `79.3%` / `79.3%` | `19.9%` / `0.319` | `40.1%` / `5.5%` | `80.1%` / `77.5%` | `17` |
| **`M4` ★** | **+ Spatial (`r=3`)** | **`58.97 ± 19.39`** | **`+1.99`** | **`76.88`** | **`1,372` (`34.3`)** | **`504,646`** | **`1,109,287 -> 827,166` (`74.6%`)** | **`45.0`** | **`82.9%` / `84.5%`** | **`19.3%` / `0.313`** | **`43.6%` / `5.8%`** | **`80.7%` / `78.1%`** | **`12` (`0` Inp)** |
| `M5` | + Adaptive Dil | `59.98 ± 18.80` | `+3.00` | `80.53` | `1,598` (`40.0`) | `395,873` | `1,193,510 -> 1,023,210` (`85.7%`) | `51.8` | `70.7%` / `69.0%` | `20.4%` / `0.316` | `34.9%` / `4.8%` | `79.6%` / `76.5%` | `20` (`2` Inp) |
| `M6` | + Aux Depth | `59.62 ± 18.55` | `+2.64` | `78.03` | `1,585` (`39.6`) | `396,916` | `1,192,733 -> 1,015,473` (`85.1%`) | `55.1` | `70.7%` / `69.0%` | `20.4%` / `0.316` | `34.9%` / `4.8%` | `79.6%` / `76.5%` | `20` (`2` Inp) |
| `M0-D` | Ctrl: Dil Only | `58.45 ± 19.00` | `+1.47` | `73.30` | `9,189` (`229.7`) | `1,037,805` | `521,981 -> 451,818` (`86.6%`) | `87.6` | `63.4%` / `58.6%` | `16.1%` / `0.257` | `41.5%` / `13.8%` | `83.9%` / `89.6%` | `24` |
| `M2-S` | Ctrl: No Geom | `59.68 ± 19.59` | `+2.71` | `79.54` | `1,275` (`31.9`) | `477,458` | `1,128,210 -> 950,758` (`84.3%`) | `41.4` | `78.0%` / `77.6%` | `20.2%` / `0.321` | `38.9%` / `5.5%` | `79.8%` / `77.6%` | `18` |
| `M0-U` | Diag Upper Bnd | `60.78 ± 19.03` | `+3.80` | `85.34` | `1,302` (`32.5`) | `0` | `1,503,984 -> 1,155,555` (`76.8%`) | `31.5` | `35.4%` / `27.6%` | `26.4%` / `0.302` | `12.4%` / `0.9%` | `73.6%` / `49.8%` | `70` |

![Figure 2 — Fragmentation Connected-Component Distribution & Protected Area](figures/fig02_false_cc_and_area.png)
![Figure 3 — Downstream Stage 2 Conversion & Road Mask Smoothness](figures/fig03_road_recovery_and_boundary.png)

---

## 8. Kiểm toán mù độc lập 836 điểm & Kiểm toán 120 thành phần (`blinded-audit-summary.csv`)

### 8.1. Quy trình mù tuyệt đối & Intra-rater Consistency
- Toàn bộ **836 điểm** (`39/40` slot có pixel đường/vỉa hè; `D07` không có mặt đường) được xuất ra **75 contact sheet mù** (`audit/blind_sheets/`) hoàn toàn ẩn tên biến thể, ẩn mask và ẩn tầng lấy mẫu. Toàn bộ **836 nhãn 14 lớp** (`blinded-audit-annotations.csv`) và **120 nhãn thành phần** (`component-audit-annotations.csv`, 8 sheet viền vàng thuần `audit/comp_sheets/`) được gán nhãn hoàn chỉnh **trước khi mở bất kỳ bảng metric hay overlay biến thể nào**.
- Phân bố nhãn thực tế của 836 điểm: `ASPHALT` (301), `CONCRETE` (182), `GRAVEL` (79), `TRUE_MARKING` (65), `OTHER_PROTECTED` (52), `UI` (51 — mũi tên điều hướng & dấu `X` của Google Street View), `SHADOW` (35), `SUNLIGHT` (30), `COBBLESTONE` (24), `TRUE_COLORED_PAINT` (11), `TRUE_CURB_PAINT` (6). Tổng điểm dương tính vạch/sơn thật = **`82`**, tổng điểm nền âm tính = **`651`**, tổng điểm `UI`/`OTHER_PROTECTED` = **`103`**.
- **Double-annotation mù 20% (`167 điểm`):** Tái xuất 6 sheet tráo ngẫu nhiên (`P001..P167`, ẩn cả `sample_id` và `point_index`) và gán nhãn độc lập vòng 2 (`blinded-double-annotations.csv`) -> đạt **`agreement = 1.0000`, `Cohen's kappa = 1.0000`**. *Lưu ý minh bạch:* Đây là kiểm chứng độ nhất quán nội bộ của cùng một tác nhân gán nhãn trong cùng phiên (single-agent intra-rater test-retest), **không phải** kiểm chứng độc lập đa chuyên gia con người.

### 8.2. Phân tách nghiêm ngặt `FPR` vs `FDR` và Calibration-12 vs Locked-Eval-28
- **Phân biệt định nghĩa:** `FPR = FP / (FP + TN)` đo tỷ lệ nền đường bị khóa nhầm; `FDR = FP / (TP + FP)` đo tỷ lệ báo động giả trong tổng số pixel được bảo vệ (bị chi phối mạnh bởi tỷ lệ nền/vạch thấp tự nhiên ~1:40 trên mặt đường).
- **Locked Evaluation 28 slot (522 điểm chưa chạm trong sensitivity):**
  - Không trọng số: `M4` đạt **`Recall = 84.5%` (`49/58`, `+8.6 pp` trên `M0`)**, **`FPR = 42.9%` (`-22.2 pp` vs `M0` `65.1%`)**, `FDR = 80.2%`, **`RelPos = 3`**, **`BG Release Precision = 94.6%`**. Trong khi `M5/M6` rớt xuống **`Recall = 69.0%` (`-15.5 pp` so với `M4`)**!
  - Có trọng số Horvitz-Thompson: `M4` đạt **`Recall = 85.4%` (`+9.5 pp` trên `M0` `75.9%`)**, **`FPR = 5.7%` (`-16.5 pp`, giảm `-74.3%` tương đối so với `M0` `22.2%`)**, **`BG Release Precision = 99.1%`**!
- **Calibration 12 slot (211 điểm):** `M4` đạt `Recall = 79.2%` không trọng số (`M0 = 91.7%`), nhưng HT-weighted giảm `91.6% -> 52.6%`. Phân tích truy nguyên cho thấy **100% sụt giảm HT-weighted ở Calibration-12 xuất phát từ 3 điểm duy nhất trong khối bypass khổng lồ của `A08`** (`A08#2` mép bó vỉa vàng, `A08#10` làn xe đạp xanh lá nhạt có `ΔC* < 9.5`, `A08#20` tâm thanh ngựa vằn tiền cảnh rộng `> 64 px`) cộng 1 điểm vạch tim đường rất mờ `A09#5`.

### 8.3. Bảo vệ theo từng danh mục (`per-category-metrics.csv`) & Kiểm toán 120 thành phần (`component-level-audit.csv`)
- **Theo danh mục trên 836 điểm (`M0 -> M4 -> M5`):**
  - `TRUE_MARKING` (`n=65`): `55/65 (84.6%) ->` **`56/65 (86.2%)`** `-> 49/65 (75.4%)` — **`M4` cao hơn cả `M0`!**
  - `TRUE_COLORED_PAINT` (`n=11`): `6/11 (54.5%) ->` **`8/11 (72.7%)`** `-> 5/11 (45.5%)` — **`M4` khôi phục viền xanh F1 `D02` và vạch đỏ `B07` zero-shot!**
  - `TRUE_CURB_PAINT` (`n=6`): `5/6 -> 4/6 -> 4/6`.
  - `ASPHALT` (`n=301`, nền): `191/301 (63.5%) -> 110/301 (36.5%) -> 80/301`.
  - `CONCRETE` (`n=182`, nền): `109/182 (59.9%) -> 84/182 (46.2%) -> 68/182`.
  - `GRAVEL` (`n=79`, nền): `61/79 (77.2%) -> 41/79 (51.9%) -> 41/79`.
  - `UI` (`n=51`, mũi tên/`X` Street View): `50/51 -> 48/51` (còn giữ cao vì chưa nằm trong `U_guard` Stage 0).
- **Kiểm toán mù 120 thành phần (`released_M5` 62 CC vs `retained_M5` 58 CC):** Trong 62 thành phần bị giải phóng dưới `M5`, có **48/62 (77.4%)** là nhiễu nền thuần (`39` asphalt/concrete texture + `7` cobblestone/gravel + `2` shadow/sunlight), `7` là UI/vật thể ngoài, `1` hỗn hợp (`A08`), và **`6` là vạch đường thật** (bằng chứng trực quan trực tiếp lý giải vì sao `M5` adaptive dilation quá hung hãn và phải bị loại để giữ `M4`!).

---

## 9. Kiểm định thống kê ghép cặp Holm-Bonferroni (`paired-comparisons.csv`)

Tất cả kiểm định dùng permutation test ghép cặp 10,000 lần + bootstrap CI 95% (10,000 lần) + hiệu chỉnh Holm-Bonferroni theo từng họ giả thuyết trên `n = 40` nguồn độc lập:

| Họ giả thuyết | Cặp so sánh | Chỉ số | `Δmean` | `95% CI` | `Δmedian` | `Cohen d_z` | Thắng / Hòa / Thua | `p_holm` |
|---|---|---|---:|---|---:|---:|---:|---:|
| `vs_baseline` | **`M4 - M0`** | `road_keep_cc` | **`-39.18`** | `[-59.10, -21.75]` | `-11.00` | `-0.65` | `25 / 9 / 6` | **`0.0004`** |
| `vs_baseline` | **`M4 - M0`** | `cc_density_per_mp_road` | **`-213.96`** | `[-311.29, -124.69]` | `-84.36` | `-0.69` | `25 / 9 / 6` | **`0.0004`** |
| `vs_baseline` | **`M4 - M0`** | `boundary_len_per_1k_edit` | **`-44.08`** | `[-68.75, -25.17]` | `-17.48` | `-0.62` | **`32 / 8 / 0`** | **`0.0004`** |
| `vs_baseline` | **`M4 - M0`** | `marking_dilated_px` | **`-26,648`** | `[-40,139, -15,495]` | `-8,453` | `-0.66` | `34 / 3 / 3` | **`0.0004`** |
| `vs_baseline` | **`M4 - M0`** | `road_editable_frac` | **`+12.45 pp`** | `[+5.2, +20.2]` | `+5.1 pp` | `+0.54` | `28 / 3 / 4` | **`0.0018`** |
| `vs_baseline` | **`M4 - M0`** | `E_frac` | **`+1.99 pp`** | `[+0.5, +3.5]` | `+0.4 pp` | `+0.41` | `28 / 7 / 5` | **`0.0089`** |
| `incremental` | `M2 - M1` | `road_keep_cc` | `-32.53` | `[-51.75, -14.95]` | `-8.50` | `-0.54` | `24 / 8 / 8` | **`0.0035`** |
| `incremental` | `M3 - M2` | `road_keep_cc` | `-8.35` | `[-13.55, -4.50]` | `-2.50` | `-0.55` | `30 / 10 / 0` | **`0.0006`** |
| `incremental` | **`M5 - M4`** | `road_keep_cc` | **`+5.65` (tệ hơn!)** | `[+2.47, +9.28]` | `+2.50` | `+0.50` | **`1 / 15 / 24`** | **`0.0044`** |
| `controls` | **`M0-D - M0`** | `road_keep_cc` | **`+156.25` (nổ CC!)** | `[+78.92, +254.15]` | `+34.50` | `+0.53` | **`0 / 11 / 29`** | **`0.0002`** |

---

## 10. Tái tính Stage 2 XAI & Phân nhóm theo điều kiện / phân mảnh (`stage2-recomputation.csv`, `per-group-metrics.csv`)

- **Tái tính Stage 2 thực sự (32,374 StreetCLIP P2 FP32 forwards, 0 ước lượng giả lập):** Dưới `M4`, có **`193` vùng Stage 2** đổi `mask_sha256` trên 40 slot. Trong **`1,109,287 px`** được Stage 1 giải phóng từ `P_marking_exclusive`, **`827,166 px` (`74.6%`)** thực sự chuyển sang `Light-only/Inpaint`, còn `282,121 px` vẫn bị Stage 2 giữ `Keep`.
- **Hiệu ứng nhạy biên `mask_sha256` ở Stage 2 (phát hiện thực nghiệm quan trọng):** Dưới `M4`, tổng `ind_LR2K = 178,876 px`, chủ yếu đến từ **`C05` (Northern Mariana Islands)** — nơi `M4` xóa sạch `112,926 px` nhiễu polka-dot mặt đường (`CC 215 -> 45`), nhưng khi ô đường hợp nhất đổi `mask_sha256`, điểm StreetCLIP vượt nhẹ ngưỡng nên cả ô đường lật sang `Keep` (`RdE 59.0% -> 12.8%`). Ngược lại, trên **`D06` (Guatemala)** ô đường bê tông mở khóa (`RdE 2.6% -> 85.6%`). Điều này chứng minh **tái tính Stage 2 là bắt buộc** — không bao giờ được suy diễn trực tiếp diện tích xả Stage 1 thành diện tích chỉnh sửa thực tế.
- **Theo phân nhóm (`per-group-metrics.csv`, `M0 -> M4`):**
  - Điều kiện: **A** (`E +1.18 pp`, `CC 450 -> 220`), **B** (`E +2.89 pp`, `CC 997 -> 415`), **C** (`E -0.00 pp` do riêng `C05`, `CC 917 -> 336`), **D** (`E +3.88 pp`, `CC 575 -> 401`).
  - Nhóm tần suất: **Medium** (`E +2.12 pp`, `CC 1,187 -> 599`), **Tail** (`E +1.85 pp`, `CC 1,752 -> 773`).
  - Mức phân mảnh gốc: **20 slot phân mảnh cao (`high_frag`)** giảm **`-59.9%` (`2,597 -> 1,042`)**, trong khi **20 slot phân mảnh thấp (`low_frag`)** giảm nhẹ `342 -> 330` (ngược lại `M5` làm xấu `low_frag` từ `342 -> 377`!).

![Figure 5 — Per-Slot ΔE and Road Keep CC Heatmap](figures/fig05_per_slot_delta_heatmap.png)

---

## 11. Phân tích nhạy cảm tham số OFAT (Calibration-12) & Chi phí tính toán (`parameter-sensitivity.csv`, `gpu-accounting.csv`)

- **Độ ổn định tham số (OFAT trên 12 slot Calibration):** `overlap_s_min ∈ [0.6, 0.9]` bất biến hoàn toàn (`86,541 px` không đổi); `min_elongation ∈ [1.8, 3.2]` dao động `< 0.5%` (`86,344–86,773 px`); `colored_delta_C ∈ [7.5, 13.5]` dao động `< 1.6%`; `spatial_edge_w ∈ [0.18, 0.50]` dao động `< 0.9%`. Hai tham số có độ nhạy có ý nghĩa nhất nhưng đơn điệu mượt là `white_delta_L ∈ [10, 18]` (`91,759 -> 83,695 px`) và `dilation_alpha ∈ [0.10, 0.30]` (`84,885 -> 90,401 px`). Không có cliff hoặc bất ổn đột ngột nào.
- **Chi phí CPU cho toàn bộ tập 1,323 nguồn:** Chạy toàn bộ 10 biến thể trên 40 slot hết trung bình `1.665 s/slot` CPU; riêng triển khai độc lập `M4` ước tính **`~0.40 CPU-giờ`** cho toàn bộ 1,323 nguồn và **0 GPU model mới**.
- **Kế toán GPU Slurm UIT đầy đủ (bao gồm cả các lần thất bại, `gpu-accounting.csv`):**
  - Tổng cộng **14 Slurm jobs** (`522690–522764`) trên `h200node01` (`MIG 1g.18gb`, peak VRAM `6.43 GB`):
    - **Hoàn tất thành công (`COMPLETED`):** `522702` (smoke 6 slot, 220s), `522706` (shard 0/4, 775s), `522709` (shard 1/4, 869s), `522710` (shard 2/4, 973s), `522711` (shard 3/4, 494s), `522742` (streamed 40-slot aggregator, 886s) -> **`1.1714 MIG-18GB GPU-h`** (cộng 4 CPU utility jobs `522690, 522693, 522705, 522764` tổng 16s).
    - **Thất bại / Debug đã ghi nhận đầy đủ:** `522691` (smoke 1 TF32 parity mismatch, 967s), `522694` (smoke 2 `_save_jpg` arg order, 1,011s), `522700` (smoke 3 pre-H1 provenance on B02, 317s), `522738` (40-slot aggregator OOM RAM > 24G trước khi chuyển sang streaming từng slot, 467s) -> **`0.7672 MIG-18GB GPU-h`**.
    - **Tổng chi phí thực tế Round 11.6:** **`1.9386 MIG-18GB GPU-h`**. Toàn bộ `/tmp/geocera-r11-6-*` trên UIT đã được dọn sạch sau khi xác minh SHA-256 gói tải về (`59.78 MB`).

![Figure 6 — OFAT Parameter Sensitivity & Compute-Efficiency Trade-Off](figures/fig06_sensitivity_and_cost.png)

---

## 12. Đánh giá trực quan 40/40 slot & Hình ảnh minh họa tiêu biểu (`visual-review.csv`)

Toàn bộ **40/40 slot** đã được kiểm tra trực quan trực tiếp trên Board A, Board B và 1:1 crop: **12 `STRONGLY_IMPROVED`**, **16 `IMPROVED`**, **9 `NEUTRAL`** (chủ yếu slot không có mặt đường hoặc đường bị Stage 2 khóa `Keep`), **2 `CONDITIONAL`** (`A08`, `B07`), và **1 `STAGE2_REGRESSION`** (`C05`).

### 12.1. Các ca thắng nổi bật (Fragmentation Cleanup, Bypass Recovery, Zero-Shot Colored Paint & Spatial Rescue)

**1. `B02` (Palestine) — Xóa polka-dot bãi đỗ xe (`CC 168 -> 107`, `RdE 36.9% -> 88.9%`, `E +14.9 pp`, `142,997 px` khôi phục):**
![B02 Downstream Impact](boards/B02_boardB_downstream.jpg)

**2. `C03` (Lebanon) — Xóa polka-dot đường đá lát cobblestone (`CC 293 -> 92`, `RdE 64.8% -> 95.9%`, `E +10.9 pp`, `102,844 px` khôi phục):**
![C03 Downstream Impact](boards/C03_boardB_downstream.jpg)

**3. `D01` (Macao) — Vá lỗ hổng bypass khóa cả phố (`RdE 4.9% -> 85.8%`, `E +16.7 pp`, `152,791 px` khôi phục) trong khi giữ sắc nét 100% vạch đứt & crosswalk:**
![D01 Downstream Impact](boards/D01_boardB_downstream.jpg)

**4. `D02` (UAE, Yas Marina F1) — Khôi phục zero-shot toàn bộ viền xanh teal F1 & vạch trắng (`3,395 -> 9,500 px`, `CC 61 -> 32`; so sánh `M4` Panel 8 vượt trội `M5` Panel 9):**
![D02 Stage 1 Refinement](boards/D02_boardA_stage1.jpg)

**5. `B09` (Åland) — Xóa sạch `11,583 px` nhiễu nhựa đường đỏ (`CC 165 -> 46`), giữ sắc nét 100% vạch biên & tim đường đứt nét:**
![B09 Downstream Impact](boards/B09_boardB_downstream.jpg)

**6. `B04` (Hong Kong) — Giảm `CC 166 -> 24` (`-85.5%`), bảo toàn 100% vạch vàng đôi & vạch trắng đứt nét:**
![B04 Downstream Impact](boards/B04_boardB_downstream.jpg)

**7. `B10` (Estonia) — Giảm `CC 249 -> 60` (`-75.9%`), khôi phục `42,595 px` mặt đường nắng sáng:**
![B10 Downstream Impact](boards/B10_boardB_downstream.jpg)

**8. `D05` (Việt Nam) — Đồ thị liên tục không gian `M4` cứu vạch vàng mờ (`D05#20, #22`) mà `M2/M3` đã bỏ sót vào `Inpaint`, đồng thời giảm `CC 128 -> 67`:**
![D05 Downstream Impact](boards/D05_boardB_downstream.jpg)

**9. `D10` (Ecuador) — Giữ sắc nét 100% vạch biên trắng, vạch vàng đôi & ký hiệu xe đạp xa (`6/6` điểm vạch bảo toàn) sau khi xóa `38,254 px` nhiễu lề đường:**
![D10 Downstream Impact](boards/D10_boardB_downstream.jpg)

### 12.2. Các ca thất bại / hạn chế trung thực (Failure Modes & Stage 2 Tile Sensitivity)

**10. `A08` (Costa Rica — `CONDITIONAL`) — Giới hạn bề rộng thanh ngựa vằn tiền cảnh `> 64 px` (`A08#20`) & làn xe đạp xanh độ bão hòa thấp (`A08#10`, cả hai đều về `Light-only`, `0` về `Inpaint`):**
![A08 Stage 1 Refinement](boards/A08_boardA_stage1.jpg)

**11. `B07` (Andorra — `CONDITIONAL`) — Giữ sắc nét vạch cong chính, vạch dừng & crosswalk đỏ, nhưng vạch ô đỗ xe mờ tiền cảnh (`B07#22`) bị cắt một phần về `Light-only`:**
![B07 Downstream Impact](boards/B07_boardB_downstream.jpg)

**12. `C05` (Northern Mariana Islands — `STAGE2_REGRESSION`) — `M4` xóa sạch `112,926 px` nhiễu nhựa đường (`CC 215 -> 45`), nhưng ô đường hợp nhất vượt ngưỡng Stage 2 XAI và lật sang `Keep` (`RdE 59.0% -> 12.8%`):**
![C05 Downstream Impact](boards/C05_boardB_downstream.jpg)

---

## 13. Trả lời trực tiếp 22 câu hỏi nghiên cứu (`Q1–Q22`)

| ID | Câu hỏi nghiên cứu | Kết luận định lượng trực tiếp từ thực nghiệm Round 11.6 |
|---|---|---|
| **Q1** | Có bao nhiêu ứng viên vạch đường thực sự ở Stage 1 và sai lệch của Round 11.5 là gì? | **109 ứng viên T1** (`53 lane marking`, `28 road marking`, `28 unknown:road`); Round 11.5 thiếu **28 `unknown:road`** (`+240,827 px`) và dùng kernel hình thoi thay đĩa tròn (`+49,852 px`), tổng thiếu **`290,679 px`** (`1.280M` vs `1.571M px`). |
| **Q2** | Có bao nhiêu ứng viên vượt qua cổng overlap `2*overlap < road.sum()` mà không qua lọc sơn? | **36/109 ứng viên (33.0%)** (`23` zero-overlap, `7` `road_cov < 0.5`, `6` thấp cả hai), trực tiếp gây các khối khóa mặt đường ở `A08`, `D01`, `A04`, `D09`. |
| **Q3** | Bộ lọc White Top-Hat `9×9` RGB có mất vạch rộng và vạch màu không? | **Có — mất hoàn toàn:** trên Exp A5, `M0` đạt **`0.0%` recall** với vạch trắng rộng `9–48 px` và `zebra_crossing_18px`, và chỉ **`12.1%` recall** với `arrow_and_colored_lane` (trên ảnh thật bỏ sót viền xanh F1 `D02`). |
| **Q4** | Phép giãn đĩa tròn `r = 3` khuếch đại nhiễu hạt đến mức nào? | Mỗi hạt `1 px` phình đúng **`29×`** (`200 speckles -> 5,800 px`); trên 40 ảnh thật tổng diện tích tăng **`2.03×`** (`774,867 -> 1,570,553 px`), trung bình theo ảnh **`3.44×`**. |
| **Q5** | Chỉ sửa cổng overlap (`M1`) có đủ giảm phân mảnh không? | **Không.** `M1` an toàn tuyệt đối (`0` điểm vạch mất, `BG_Rel_Prec = 100%`) và giải phóng `378,459 px` (`RdE +2.15 pp`), nhưng `Road Keep CC` gần như không đổi (`2,939 -> 2,972`, `p_holm = 1.0`). |
| **Q6** | Bộ lọc đa tỷ lệ CIELAB D65 hai pha (`M2`) đóng góp gì và thiếu gì? | `M2` là nguồn giảm diện tích/phân mảnh chính (`mkPx -63.4%`, `CC 2,972 -> 1,671`, `p_holm = 0.0035`, `FPR 57.6% -> 32.4%`), nhưng một mình `M2` làm giảm recall (`80.5% -> 73.2%`) và còn lọt nhiễu điểm. |
| **Q7** | Đặc trưng hình học CC + chính sách 3 trạng thái (`M3`) đóng góp gì? | `M3` loại sạch nhiễu điểm (`isolated_200_speckles: 5,800 -> 0 px`), kéo `CC` giảm thêm **`-8.35/slot` (`1,671 -> 1,337`, `p_holm = 0.0006`)** đồng thời hồi phục mạnh recall **`73.2% -> 79.3%` (`+6.1 pp`)**. |
| **Q8** | Đồ thị liên tục không gian (`M4`) có cứu vạch thật mà không vẽ qua khoảng trống? | **Có.** `M4` cứu **`478` thành phần** vạch đứt/phai (tiêu biểu `D05#20,#22`, `B07`, `D02`), đẩy recall lên đỉnh **`82.9%` All-40 / `84.5%` Locked-Eval-28** (vượt cả `M0`) mà **0 vẽ nối qua khoảng trống** (`CC` chỉ tăng nhẹ không đáng kể `1,337 -> 1,372`, `p_holm = 1.0`). |
| **Q9** | `M2-S` (bỏ hình học đầy đủ) có sánh được với `M4` không? | **Không về độ an toàn:** `M2-S` có recall thấp hơn `M4` rõ rệt (`78.0%` vs `82.9%` All-40; `77.6%` vs `84.5%` Locked-Eval-28; `CritRel = 18` vs `12`). |
| **Q10** | Phép giãn thích nghi theo bề rộng (`M5`) có cải thiện hơn `M4` không? | **KHÔNG — bị bác bỏ.** `M5` làm sụt recall **`-12.2 pp`** (`82.9% -> 70.7%`; Locked-Eval-28 `-15.5 pp`), tạo 2 ca `Keep -> Inpaint` trên vạch thật (`B06#10`, `D02#16`), và làm **tăng phân mảnh `CC 1,372 -> 1,598` (`p_holm = 0.0044`, 24/40 slot xấu hơn)**. |
| **Q11** | Đối chứng `M0-D` (chỉ adaptive dilation) chứng minh điều gì? | Chứng minh thu hẹp bán kính dilation khi chưa lọc nhiễu làm **vỡ cụm và nổ phân mảnh `3.13×` (`2,939 -> 9,189`, `p_holm = 0.0002`, 0 thắng / 29 thua)** và rớt recall xuống `63.4%`. |
| **Q12** | Bổ sung Depth Anything V2 (`M6`) có xứng đáng độ phức tạp không? | **Không.** `M6` cứu thêm đúng `38` component (`+1,043 px`), `5/40` fallback, **0 cải thiện** trên cả 836 điểm kiểm toán (`Recall 70.7% -> 70.7%`). Không nên phụ thuộc depth ở Stage 1. |
| **Q13** | Các bất biến bảo vệ (`UI`, `P_other_T1`, `P_immutable`) có được giữ nguyên 100%? | **100% PASS:** `0 px` vi phạm trên tất cả `400/400` cặp `(slot, variant)` (`immutable-protection-audit.csv`). |
| **Q14** | Vì sao phải tái tính Stage 2 XAI thực tế thay vì giả định `S1_rel == Editable_gain`? | Vì chỉ **`74.6%`** (`M4`) đến `85.7%` (`M5`) pixel xả ở Stage 1 thực sự thành editable sau tái chấm StreetCLIP P2, và thay đổi biên `mask_sha256` gây lật ô đường ở `C05` (`59.0% -> 12.8%`) và `D06` (`2.6% -> 85.6%`). |
| **Q15** | Tách biệt `FPR` và `FDR` cho thấy bức tranh thực tế nào? | Trên `M4`, **`FPR`** giảm cực mạnh (`64.1% -> 43.6%` unweighted; **`21.0% -> 5.8%`** HT-weighted), trong khi **`FDR`** vẫn ở `80.7%` (`78.1%` HT) do nền đường chiếm diện tích áp đảo so với diện tích vạch sơn, cộng với tồn dư của UI Street View và bó vỉa bê tông sáng. |
| **Q16** | Kết quả có tổng quát hóa sang 28 nguồn `Locked Evaluation` không? | **Tổng quát hóa rất mạnh:** Trên 28 slot unseen, `M4` đạt **`Recall = 84.5%`** unweighted / **`85.4%`** HT-weighted (`+8.6/+9.5 pp` trên `M0`), `FPR_HT = 5.7%`, và **`BG Release Precision = 99.1%`** HT-weighted! |
| **Q17** | Sơn màu (`TRUE_COLORED_PAINT`) và bó vỉa sơn (`TRUE_CURB_PAINT`) có được bảo vệ không? | `M4` tăng `TRUE_COLORED_PAINT` từ `6/11 -> 8/11` (khôi phục viền xanh F1 `D02` và crosswalk đỏ `B07` zero-shot); hạn chế còn lại là làn xanh độ bão hòa thấp `A08#10` (`Light-only`, không `Inpaint`). |
| **Q18** | Những loại false positive nào còn tồn dư dưới `M4`? | (1) **Mũi tên & dấu `X` điều hướng Google Street View** (`48/51` điểm UI vẫn giống sơn trắng); (2) **Bó vỉa / rãnh bê tông không sơn sáng màu** (`A06`, `B01`, `C07`); (3) **Vệt nắng gắt / biên bóng đổ sắc nét** (`D06`, `D08`, `C06`). |
| **Q19** | Những trường hợp nào `M4` làm mất bảo vệ điểm quan trọng? | Toàn bộ 836 điểm có đúng **5 điểm vạch/sơn thật** chuyển `Keep -> Light-only` (`A08#2`, `A08#10`, `A08#20`, `A09#5`, `B07#22`) và **`0` điểm** chuyển `Keep -> Inpaint`. (`B07#9` và `C10#1` được Stage 2 giữ `Keep`). |
| **Q20** | Các tham số của phương pháp có ổn định dưới phân tích nhạy cảm OFAT không? | **Rất ổn định:** `overlap_s_min`, `min_elongation`, `colored_delta_C`, `spatial_edge_w` thay đổi `< 1.6%` trên toàn dải quét Calibration-12; `white_delta_L` biến thiên đơn điệu mượt. |
| **Q21** | Chi phí tính toán có khả thi cho 1,323 nguồn chính thức không? | **Hoàn toàn khả thi:** `M4` thuần CPU (`~0.40 CPU-giờ` cho 1,323 ảnh, 0 model mới, 0 VRAM thêm). |
| **Q22** | Trạng thái nghiệm thu cuối cùng và bước tiếp theo đề xuất là gì? | **`M4` đạt `CONDITIONAL` (Best Experimental Candidate).** Chưa tích hợp core ngay; đề xuất người dùng duyệt: (a) đưa nhận diện mũi tên/`X` Street View vào `U_guard` Stage 0 nếu muốn triệt tiêu nhóm FP UI lớn nhất; (b) kiểm chứng sinh ảnh Stage 3 (R4.2) so sánh trực tiếp `M0` vs `M4` trên 40 slot (đặc biệt Condition B/D) trước khi quyết định tích hợp core. |

---

## 14. Đánh giá thẳng thắn giới hạn & Kiểm soát rủi ro khoa học

1. **Chưa sinh ảnh Stage 3 (Mask-level Evidence Only):** Round 11.6 đánh giá trên phân đoạn Stage 1, tái chấm điểm Stage 2 StreetCLIP P2 32-ctrl và kiểm toán mù điểm/thành phần — **chưa chạy SD1.5/ControlNet**, nên chưa khẳng định định lượng về độ chân thực ảnh mưa/đêm hay mức giảm artifact biên feather sau sinh.
2. **Kiểm toán mù một tác nhân (Single-Agent Blinded Audit):** Dù 75 sheet điểm, 8 sheet thành phần và 6 sheet double-annotation 20% tráo thứ tự đều được gán nhãn mù tuyệt đối trước khi mở bất kỳ bảng metric nào (`kappa = 1.0000`), đây vẫn là đánh giá một tác nhân AI, chưa thay thế thẩm định độc lập của nhiều chuyên gia con người.
3. **Bốn chế độ lỗi còn tồn dư cần ghi nhận minh bạch:**
   - Mũi tên / dấu `X` điều hướng Street View nằm ngoài `U_guard` (`48/51` điểm UI vẫn bị giữ như sơn trắng).
   - Bó vỉa / rãnh bê tông sáng không sơn (`A06`, `B01`, `C07`) và biên nắng/bóng đổ sắc nét (`D06`, `D08`).
   - Vạch tiền cảnh quá rộng (`> 64 px`, `A08#20`) vượt giới hạn cửa sổ lớn nhất `S_max = 65` và sơn màu độ bão hòa rất thấp (`A08#10`).
   - Độ nhạy ranh giới `mask_sha256` ở Stage 2 XAI có thể lật ô đường giáp ngưỡng (`C05`).

---

## 15. Hướng dẫn mở Interactive Gallery Offline & Kiểm chứng tái lập

- **Xem gallery tương tác:** Mở tệp [`reports/phase5-refinement-round11-6/index.html`](index.html) trực tiếp bằng Chrome/Edge/Firefox cục bộ (không cần server, không cần internet). Hỗ trợ lọc theo Condition (`A/B/C/D`), Group (`Tail/Medium`), Split (`Calibration/Locked Eval`), chuyển đổi Board A / Board B / Native 1:1 Crops / Live Mask Toggles, và tra cứu bảng số liệu đầy đủ từng slot.
- **Tái lập bộ kiểm thử:**
  ```bash
  pytest -q tests/unit/test_round11_6_experimental.py tests/integration/test_round11_6_integration.py
  ```
- **Tất cả artifact chuẩn hóa trong thư mục này:** `experimental-config.json`, `reproducibility-manifest.json`, `artifact-manifest.json`, `gpu-accounting.csv`, `baseline-parity.csv`, `locked-slots.csv`, `source-provenance.csv`, `candidate-audit.csv`, `overlap-gate-audit.csv`, `dilation-audit.csv`, `attribution-correction.csv`, `synthetic-tests.csv`, `per-slot-metrics.csv`, `per-component-metrics.csv`, `per-variant-summary.csv`, `per-group-metrics.csv`, `per-category-metrics.csv`, `road-fragmentation.csv`, `permission-transitions.csv`, `immutable-protection-audit.csv`, `stage2-recomputation.csv`, `paired-comparisons.csv`, `parameter-sensitivity.csv`, `runtime-profile.csv`, `blinded-audit-points.csv`, `blinded-audit-annotations.csv`, `blinded-double-subset.csv`, `blinded-double-annotations.csv`, `blinded-audit-summary.csv`, `component-audit-meta.csv`, `component-audit-annotations.csv`, `component-level-audit.csv`, `failure-cases.csv`, `visual-review.csv`.

---

## Round 11.7 Errata — Protection-Level vs Final Permission-Level Evaluation, Weighted Recall and Critical Release Corrections

> **Ghi chú append-only (Round 11.7 Experiment A):** Toàn bộ nội dung lịch sử phía trên và mọi CSV/mask gốc của Round 11.6 được giữ nguyên chỉ đọc để bảo toàn dấu vết tái lập. Các hiệu đính khoa học dưới đây được tính lại trực tiếp từ CSV gốc và lưu đầy đủ tại [`../phase5-refinement-round11-7/errata-round11-6/`](../phase5-refinement-round11-7/errata-round11-6/README.md).

1. **Hiệu đính số điểm theo split:** Tổng số điểm trong `blinded-audit-points.csv` là **`836` điểm** = **`232` điểm ở `Calibration_12`** (`211` điểm `pos+neg` + `9 UI` + `12 OTHER_PROTECTED`) + **`604` điểm ở `Locked_Eval_28`** (`522` điểm `pos+neg` + `42 UI` + `40 OTHER_PROTECTED`). Các con số `211` và `522` nêu ở Mục 8.2 chỉ là số điểm nhị phân `pos+neg`, không phải tổng điểm của từng split.
2. **Hiệu đính tuyên bố `"0 Keep -> Inpaint trên vạch/sơn thật"` ở `M4`:** Logic `failure-cases.csv` của Round 11.6 chỉ ghi nhận *Direct Stage 1 Release* (`M0_prot=True ∧ M4_prot=False`) nên đã bỏ sót *Indirect Stage 2 Release* tại **`B09#4` (Åland, `(708, 343)`, `TRUE_MARKING`, `confidence=medium`)**: cả `M0` và `M4` đều không bảo vệ điểm này ở Stage 1 (`M0_prot=False, M4_prot=False`), nhưng `M0_cap=KEEP -> M4_cap=INPAINT` do ô đường Stage 2 đổi `mask_sha256`. Ở tầng **Final Permission (`_cap`)** trên 82 điểm dương tính: `M0 = 75 KEEP / 4 LIGHT / 3 INPAINT` so với `M4 = 76 KEEP / 5 LIGHT / 1 INPAINT` (`7` điểm mới khôi phục lên `KEEP`, `5` điểm `KEEP->LIGHT`, **`1` điểm mới `KEEP->INPAINT` là `B09#4`** -> Net `+1 KEEP`, nhưng **không phải 0 gross `KEEP->INPAINT`**).
3. **Giải thích `C09#7, #15, #20` (`OTHER_PROTECTED`, tường đá chắn ven đường):** Cả 3 điểm chuyển `KEEP -> LIGHT` dưới `M4` mặc dù `immutable_protection_violation == 0`, vì Stage 1 `GroundingDINO` gốc đã gán nhầm bức tường đá thành `"road marking"` nên tường đá không nằm trong `P_other_T1` mà chỉ được bảo vệ tình cờ trong `P_marking_exclusive`.
4. **Hiệu đính báo cáo `UI` (`51` điểm):** Tỷ lệ `50/51 -> 48/51` là ở tầng Stage 1 protection mask (`_prot`); ở tầng **Final Permission (`_cap`)**, toàn bộ **`51/51` (100%)** điểm UI đều giữ `KEEP` dưới cả `M0` và `M4`.
5. **Hiệu đính diễn giải Horvitz-Thompson Weighted Recall & ảnh hưởng `A08`:** Tỷ số tổng trọng số HT (`ratio estimator`) trên All-40 giảm từ `86.03% (M0)` xuống `64.26% (M4)` (Calibration-12 `91.57% -> 52.64%`, Locked-Eval-28 **`75.95% -> 85.43%`**) trong khi unweighted All-40 tăng `80.49% -> 82.93%`. Phân tích độ nhạy chứng minh chỉ riêng 3 điểm `A08#2, A08#10, A08#20` (mỗi điểm `w = 14,087.7 px/pt`) chiếm **`24.6%`** tổng trọng số dương tính All-40 (`Kish ESS = 28.46`). Chúng tôi giữ nguyên `A08` trong báo cáo chính vì đây là giới hạn thật về vạch rộng `> 64 px` và sơn bão hòa thấp của `M4`.
6. **Làm rõ giới hạn độ tin cậy gán nhãn (`kappa = 1.0000`):** Kết quả trên `167` điểm lặp lại chỉ là *single-agent intra-rater test-retest consistency*, **không phải** independent human ground-truth validation và không chứng minh độ chính xác tuyệt đối.
7. **Đầy đủ bằng chứng hiệu đính:** Xem [`../phase5-refinement-round11-7/errata-round11-6/README.md`](../phase5-refinement-round11-7/errata-round11-6/README.md), [`corrected-audit-summary.csv`](../phase5-refinement-round11-7/errata-round11-6/corrected-audit-summary.csv), [`corrected-critical-release.csv`](../phase5-refinement-round11-7/errata-round11-6/corrected-critical-release.csv), [`weighted-recall-analysis.csv`](../phase5-refinement-round11-7/errata-round11-6/weighted-recall-analysis.csv) và các hình chẩn đoán [`B09_point4_diagnostic.jpg`](../phase5-refinement-round11-7/errata-round11-6/B09_point4_diagnostic.jpg), [`C09_diagnostic.jpg`](../phase5-refinement-round11-7/errata-round11-6/C09_diagnostic.jpg), [`A08_weight_diagnostic.jpg`](../phase5-refinement-round11-7/errata-round11-6/A08_weight_diagnostic.jpg).
