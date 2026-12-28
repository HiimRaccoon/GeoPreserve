# GeoCERA — Phase 5 Generation Refinement Round 11.5
## Fine-grained Geographic Protection & Scene Eligibility

**Trạng thái:** Hoàn thành thực nghiệm trên UIT, chấm điểm mù độc lập `400` điểm ảnh (`10 điểm/slot`), đánh giá trực quan đủ `40/40` slot, hiệu đính mẫu số chung Round 11.4 và dừng tại Phase 5 chờ review.
**Nhánh / Commit kế thừa:** `geocera/phases-1-3` kế thừa Round 11.4 tại `3a5dcdfeec55c74563fe8ec4f96c99fc921ce048`.
**Phạm vi dữ liệu:** Đúng `40` slot B3 đã khóa (`A01–A10`, `B01–B10`, `C01–C10`, `D01–D10`) từ [`reports/phase5-qualitative-b3/sample.jsonl`](../phase5-qualitative-b3/sample.jsonl). **Không** chạy 48 ảnh held-out, **không** chạy diffusion/SD1.5/ControlNet mới (`0` lượt), **không** tích hợp vào core, **không** thay đổi `configs/base.json`, `configs/r42.json`, 4 tài liệu dự án hay Phase 6. **R4.2 vẫn là baseline chính thức.**

> [!IMPORTANT]
> **Tóm tắt phát hiện cốt lõi (không giả định `F6` thắng):**
> 1. **Bit-exact parity & bất biến:** `F0 == V4 (R11.4)` đạt parity bit-exact **`40 / 40`** `caps_sha256` (`E = 56.979 ± 18.389%`, `L = 33.615%`, `R = 23.364%`, `K = 43.021%` trên mẫu số chung `Ω \ U_guard`). Toàn bộ `F1–F6` giữ `K → L/R = 0 px`, `UI changed = 0 px`, `0` lượt SD1.5/ControlNet mới.
> 2. **Phát hiện bất ngờ ở Thin Structure (`Exp B`):** Bộ lọc thin-ridge vuông góc triệt tiêu `~90%` cạnh bước mái nhà/đường chân trời (`0.483 → 0.037 pp` ở `B0`, `0.434 → 0.040 pp` ở `B1`). Trên kiểm toán mù `400` điểm, **OpenCV LSD cổ điển + thin-ridge (`B0`, CPU `0.078s/ảnh`, `0` model mới)** vượt trội **DeepLSD (`B1`, GPU `0.95s/ảnh`)** trên mọi chỉ số: recall dây điện cao hơn (**`48.1%` vs `33.3%`**), tỷ lệ khóa nhầm có trọng số thấp hơn một nửa (**`6.4%` vs `14.5%`**), mất coverage ít hơn (**`-0.037 pp` vs `-0.040 pp`**) và nhanh hơn **`12×`**!
> 3. **Hạn chế định lượng của Text Guard (`F1`) và Road Paint Guard (`F3`):**
>    - `F1` (`PP-OCRv5_server_det`) bắt đúng `4/5` (`80.0%`) điểm chữ/biển hiệu (`B06 PUB RESTO`, `B07` banner dọc, `D04` chữ tường) với chỉ `-0.035 pp`, nhưng dính **1 lỗi khóa nhầm lớn trên dấu `X` tọa độ camera Google Street View trên mặt đường `C06` (`7,978 px` = `60%` tổng pixel khóa mới của `F1`, đẩy `FPR_w = 93.2%`)** và tốn **`8.03s/ảnh` CPU** (`2.95` CPU-giờ cho `1,323` nguồn).
>    - `F3` (`CIELAB D65`) nâng recall vạch đường/sơn lề lên **`92.3%`** (`12/13` điểm — khóa chuẩn làn xe đạp xanh `A08`, đường biên xanh ngọc F1 `D02`, bó vỉa vàng-đen `D08` không hardcode màu), nhưng nhánh độ sáng `ΔL* ≥ 18` khóa nhầm nhiều mảng **nắng–bóng cây loang trên đường/vỉa hè** (`B10: -0.63 pp`, `D04: -0.66 pp`, `D09: -0.52 pp`), dẫn tới **`FPR_u = 75.5%`**, **`FPR_w = 82.6%`**.
> 4. **Truy nguyên phân mảnh mặt đường (`Exp C2` — chẩn đoán thuần túy):** **`85.1%` số lỗ Keep trên mặt đường (`2,523 / 2,964` CCs; `54.1%` diện tích)** xuất phát từ `orig_t1_marking` của Stage 1 gốc (GroundingDINO+SAM2), **không phải** từ `G3` (`3.3%` CCs, `0.36%` diện tích) hay `dense_prot` (`1` CC). Lỗ vi mô asphalt độ tương phản thấp chỉ chiếm `68` CCs (`3,519 px` trên cả 40 ảnh = `0.09%` đường), nên **không** áp dụng closing hình thái học (rủi ro xóa vạch đứt `290,537 px`).
> 5. **Scene Eligibility (`Exp D`):** `D3` (StreetCLIP `P2` + bằng chứng ngữ nghĩa ADE20K có sẵn, đồng thuận `40/40` giữa `P2` và `P3`, chỉ `~0.04` GPU-giờ cho `1,323` ảnh) loại chính xác bảo tàng trong nhà **`B03`** (dù có `8.41%` sky giả), phân loại chuẩn hầm cầu **`D02`** (`underpass`: cho phép Night `D`, chặn Rain `B`) và giữ nguyên **`100%`** rừng rậm `B08` (`sky=0.03%`) và hẻm núi `C06` (`sky=0.55%`). Ghi nhận trung thực **1 ca biên**: cầu vượt đi bộ phía trước trên đường mở **`B04`** (`overhead_ade = 10.73%`, `m_cov = -0.000`) bị gắn `underpass`.
> 6. **Đề xuất thực nghiệm (không chọn `F6` nguyên khối):** Chọn **Ứng viên chính** = `V4 + Thin-B0 (OpenCV LSD + ridge, r=2px) + Scene Eligibility D3` (`0` checkpoint mới, `+0.03` CPU-h + `0.04` GPU-h cho `1,323` nguồn) làm nền Stage 1+2 cho Round 12; **Ứng viên dự phòng** = thêm `F1_nonroad` (giới hạn `PP-OCRv5` ngoài `road ∪ sidewalk` để loại hoàn toàn lỗi `C06`) nếu ưu tiên bảo vệ chữ trên công trình.

---

## 1. Kiến trúc, Nguồn gốc Thuật toán, Checkpoint & License

Toàn bộ cấu hình thực nghiệm đã khóa trước khi chạy full 40 slot tại [`configs/round11_5_experimental.json`](../../configs/round11_5_experimental.json) và sao lưu trong [`experimental-config.json`](experimental-config.json). Mọi thành phần đều phân biệt rạch ròi nguồn gốc (**Paper / Official Default / GeoCERA Heuristic**):

| Thành phần | Mô hình / Thuật toán | Checkpoint / Phiên bản & SHA-256 | License | Provenance & Tham số khóa |
|---|---|---|---|---|
| **Baseline `F0`** | `V4` (R11.4): GDINO Base + SAM2.1-L + H1 + OneFormer Swin-L ADE20K (`640×1484`) + `U_guard` + StreetCLIP P2 `32` controls CRN `rep=0` + `G3` | Tái sử dụng 100% cache R11.4 (`27,556` Stage 2 hits, `0` mới) | MIT / Apache-2.0 | Kế thừa nguyên trạng R11.4 (`40/40` bit-exact `caps_sha256`) |
| **Exp A — Text Guard (`F1`)** | PaddleOCR `PP-OCRv5_server_det` (`PPHGNetV2 + DBNet`, detection-only, không OCR text/quốc gia) | `PP-OCRv5_server_det_infer.tar` SHA-256 `22a33e0b...7328fc859073045d` (`PaddleOCR 3.4.0`, `PaddlePaddle 3.3.1`, `enable_mkldnn=False`) | **Apache-2.0** | **Official defaults** (`inference.yml`): `BGR`, `resize_long=960`, `thresh=0.3`, `box_thresh=0.6`, `unclip_ratio=1.5`. **GeoCERA heuristic**: dilation `r = max(2, round(0.004·min(H,W))) = 3 px`, loại đa giác trong `UI` hoặc diện tích `> 10%` khung hình. |
| **Exp B0 — Classical Thin Guard** | OpenCV Line Segment Detector (LSD, von Gioi et al. TPAMI 2010) | OpenCV `4.10.0`, `LSD_REFINE_STD` (CPU) | **Apache-2.0** | **Official default** LSD + **GeoCERA heuristic**: kiểm tra vùng hỗ trợ sky (`collar 6 px`, `sky_support ≥ 0.45`, `length ≥ 16 px`) + **bộ lọc thin-ridge vuông góc** (so cường độ đỉnh/đáy ở đường tâm vs hai sườn đối xứng `±d`, loại step-edge mái nhà/đường chân trời) + `r_wire = 2 px`. |
| **Exp B1 — Learned Thin Guard (`F2`)** | DeepLSD (Pautrat et al., CVPR 2023) | `cvg/DeepLSD` @ `f7d9d625...` + `deeplsd_md.tar` SHA-256 `56e9bae2...2083` (`pytlsd` build trong env độc lập `/tmp/geocera-r11-5-det-env`) | **MIT** | **Official MegaDepth weights** + cùng pipeline sky-support + thin-ridge filter + `r_wire = 2 px` như `B0` để so sánh công bằng `B0 vs B1`. |
| **Exp C1 — Road Paint Guard (`F3`)** | CIELAB D65 local photometric contrast trên `road ∪ sidewalk` (cộng tính trên `G3`, không hardcode màu/quốc gia) | Thuần OpenCV / NumPy FP32 (CPU) | — | **GeoCERA heuristic** (phương pháp chuẩn CIELAB D65): `|ΔL*| ≥ 18` hoặc `ΔC* ≥ 12` hoặc `ΔE_ab ≥ 22` so với nền local Gaussian (`σ=21 px`), lọc CC theo diện tích `[16, 15000] px` và tỉ lệ hình học PCA/compactness. |
| **Exp C2 — Road Fragmentation** | Truy nguyên nhân quả 6 nguồn gốc lỗ Keep + chẩn đoán vi lỗ asphalt | Thuần chẩn đoán (không sửa `F0–F6`) | — | Phân rã từng CC Keep trong `road` theo `orig_t1_marking`, `orig_t1_other`, `dense_prot`, `xai_keep`, `g3`, `unseg`. |
| **Exp D — Scene Eligibility (`F6`)** | Zero-shot StreetCLIP (`P2` chính, `P3` sensitivity) + kết hợp ngữ nghĩa ADE20K sẵn có (`D0–D3`) | Tái sử dụng checkpoint StreetCLIP & OneFormer đã khóa (`max_tokens = 16 / 77`, `0` truncation) | MIT / Apache-2.0 | `D1`: đối chứng `outdoor vs indoor` R9.1; `D2`: 3 lớp cân bằng `outdoor / indoor / covered`; `D3`: kết hợp `D2` + tỷ lệ lớp indoor/overhead ADE20K (không dùng luật `sky==0 ⇒ indoor`, không tune trên `B03`). |

---

## 2. Kết quả Ma trận `F0–F6` & Tác động Coverage (Mẫu số cố định `Ω \ U_guard`)

Tất cả các phép đo coverage dưới đây được tính trên **cùng một mẫu số chung cố định `Ω \ U_guard`** (`n = 40` slot). Luôn giữ bất biến `K → L/R = 0 px` và `UI changed = 0 px`. Dữ liệu gốc tại [`per-slot-metrics.csv`](per-slot-metrics.csv), [`per-class-coverage.csv`](per-class-coverage.csv) và [`paired-comparisons.csv`](paired-comparisons.csv).

| Biến thể | Mô tả | `E = L+R` (%) | `L` (%) | `R` (%) | `K` (%) | `ΔE vs F0` (pp) | Median `ΔE` | Worst Slot `ΔE` | Số slot bị ảnh hưởng | `p_perm` (Holm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`F0`** | `V4` Baseline (`40/40` parity) | `56.979 ± 18.389` | `33.615 ± 22.147` | `23.364 ± 11.990` | `43.021` | `0.000` | `0.000` | `0.000` | `0 / 40` | — |
| **`F1`** | `V4 + Text Guard (PP-OCRv5)` | `56.944 ± 18.400` | `33.601 ± 22.130` | `23.343 ± 12.016` | `43.056` | **`-0.035`** | `0.000` | `-0.846` (`C06`) | `5 / 40` | `0.0589` |
| **`F2`** | `V4 + Thin Guard (B1 DeepLSD)` | `56.939 ± 18.373` | `33.610 ± 22.144` | `23.329 ± 11.951` | `43.061` | **`-0.040`** | `-0.003` | `-0.816` (`C05`) | `23 / 40` | `0.0003` |
| **`F2-B0`** | `V4 + Thin Guard (B0 OpenCV LSD)` | `56.942 ± 18.378` | — | — | `43.058` | **`-0.037`** | `0.000` | `-0.552` (`C07`) | `18 / 40` | — |
| **`F3`** | `V4 + Road Paint Guard (CIELAB)` | `56.867 ± 18.350` | `33.566 ± 22.122` | `23.301 ± 11.986` | `43.133` | **`-0.112`** | `-0.014` | `-0.660` (`D04`) | `27 / 40` | `0.0003` |
| **`F4`** | `V4 + Text + Thin (B1)` | `56.903 ± 18.384` | `33.596 ± 22.127` | `23.307 ± 11.978` | `43.097` | **`-0.076`** | `-0.004` | `-0.846` (`C06`) | `24 / 40` | `0.0003` |
| **`F5`** | `V4 + Text + Thin (B1) + Paint` | `56.792 ± 18.344` | `33.547 ± 22.101` | `23.245 ± 11.974` | `43.208` | **`-0.188`** | `-0.059` | `-0.860` (`C06`) | `34 / 40` | `0.0003` |
| **`F6`** | `F5 + Scene Eligibility (D3)` | `56.792 ± 18.344` | `33.547 ± 22.101` | `23.245 ± 11.974` | `43.208` | **`-0.188`** | `-0.059` | `-0.860` (`C06`) | `34 / 40` (+`2` routing flags) | `0.0003` |

- **Theo điều kiện A/B/C/D (`F0 → F5`):** `A: 50.93% → 50.84% (-0.09 pp)`, `B: 63.25% → 63.01% (-0.25 pp)`, `C: 59.17% → 58.96% (-0.21 pp)`, `D: 54.56% → 54.36% (-0.21 pp)`. Tổng diện tích khóa mới của cả ba guard cộng lại chưa tới `0.19 pp` (`1,770 px/ảnh` trung bình).
- **Tính trực giao tuyệt đối giữa 3 guard ([`guard-overlap.csv`](guard-overlap.csv)):** `text ∩ thin = 0.0 px`, `text ∩ paint = 0.0 px`, `thin ∩ paint = 0.0 px`, `triple_overlap = 0.0 px` trên toàn bộ 40 ảnh! Mỗi guard tác động vào một miền ngữ nghĩa hoàn toàn tách biệt (`F1`: `building/house` và lỗi `road C06`; `F2`: `sky -0.036 pp`, `cloud -0.006 pp`; `F3`: `sidewalk -0.104 pp`, `road -0.076 pp`).

![Figure 1 — Fine-Grained Guard Coverage Cost & Per-Class Breakdown](figures/fig01_coverage_and_class_loss.png)

---

## 3. Phân tích Chi tiết Từng Thí nghiệm (`Exp A, B, C1/C2, D`)

### 3.1. Experiment A — Text Detection Guard (`PP-OCRv5_server_det`)

Dữ liệu đầy đủ tại [`text-detection-audit.csv`](text-detection-audit.csv).

| Cấu hình (`box_thresh × dilation`) | Raw polys (40 ảnh) | UI skipped | Kept polys (slots) | Slot bị đổi `E` | Mean `ΔE` (pp) | Max `ΔE` (pp) | Tổng `new_px` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0.50 × 0 px / 3 px / 6 px` | `82` | `72` | `8 (5 slots)` | `5 / 40` | `-0.059 / -0.070 / -0.082` | `-1.622 / -1.827 / -2.027` | `22,285 / 26,407 / 30,884` |
| **`0.60 × 3 px` (Official Primary)** | **`82`** | **`62`** | **`5 (5 slots)`** | **`5 / 40`** | **`-0.035`** | **`-0.846` (`C06`)** | **`13,354`** |
| `0.60 × 0 px / 6 px` | `82` | `62` | `5 (5 slots)` | `5 / 40` | `-0.029 / -0.043` | `-0.735 / -0.957` | `10,828 / 16,239` |
| `0.70 × 0 px / 3 px / 6 px` | `82` | `41` | `4 (4 slots)` | `4 / 40` | `-0.025 / -0.031 / -0.038` | `-0.735 / -0.846 / -0.957` | `9,387 / 11,622 / 14,193` |

- **Lọc UI hoạt động chính xác tuyệt đối:** `62 / 82` đa giác raw ở `box_thresh=0.60` là chữ giao diện Google (`© 2021 Google / Terms of Use / GUESS`) và đều bị loại sạch trước khi tạo mask.
- **Chi tiết 5 slot bị tác động ở `F1`:** `B06` (`PUB RESTO`, `264 px`, `L`, **TP xuất sắc**), `D04` (chữ tường, `645 px`, `L`, **TP tốt**), `B07` (banner dọc màu cam, `2,735 px`, `L`, **TP tốt** nhưng bỏ sót biển `HOTEL OROS` nhỏ tương phản thấp), `B02` (biển hiệu/tường xa, `1,732 px`, `L`, **hỗn hợp**), và **`C06` (`7,978 px` = `-0.846 pp`, `R`, FP điển hình)** — `PP-OCRv5` nhận nhầm dấu `X` màu trắng đánh dấu vị trí camera Street View trên mặt đường là chữ cái `"X"`, chiếm **`59.7%`** tổng pixel khóa mới của `F1`!

### 3.2. Experiment B — Thin Structure Guard (`B0 Classical LSD` vs `B1 DeepLSD`)

Dữ liệu đầy đủ tại [`thin-structure-audit.csv`](thin-structure-audit.csv).

| Backend | Thin-Ridge Filter | Bán kính `r` | Raw seg/ảnh | Sky seg/ảnh | Kept seg/ảnh | Step-edge bị loại/ảnh | Mean `ΔE` (pp) | Max `ΔE` (pp) | Slot bị đổi | Blinded Thin Recall | Blinded `FPR_u / FPR_w` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_LSD` | `OFF` | `2 px` | `2,334.3` | `47.1` | `47.1` | `0.0` | `-0.483` | `-4.671` (`C05`) | `38 / 40` | — | — |
| `B0_LSD` | `ON` | `1 px` | `2,334.3` | `47.1` | `3.0` | `44.2` | `-0.023` | `-0.344` (`C07`) | `15 / 40` | — | — |
| **`B0_LSD`** | **`ON`** | **`2 px`** | **`2,334.3`** | **`47.1`** | **`3.0`** | **`44.2`** | **`-0.037`** | **`-0.552` (`C07`)** | **`18 / 40`** | **`48.1%` (`11` TP)** | **`50.0% / 6.4%`** |
| `B0_LSD` | `ON` | `3 px` | `2,334.3` | `47.1` | `3.0` | `44.2` | `-0.053` | `-0.768` (`C07`) | `18 / 40` | — | — |
| `B1_DeepLSD` | `OFF` | `2 px` | `682.9` | `31.1` | `31.1` | `0.0` | `-0.434` | `-4.560` (`C05`) | `39 / 40` | — | — |
| `B1_DeepLSD` | `ON` | `1 px` | `682.9` | `31.1` | `3.8` | `27.2` | `-0.023` | `-0.485` (`C05`) | `23 / 40` | — | — |
| **`B1_DeepLSD` (`F2`)** | **`ON`** | **`2 px`** | **`682.9`** | **`31.1`** | **`3.8`** | **`27.2`** | **`-0.040`** | **`-0.816` (`C05`)** | **`23 / 40`** | **`33.3%` (`7` TP)** | **`78.8% / 14.5%`** |
| `B1_DeepLSD` | `ON` | `3 px` | `682.9` | `31.1` | `3.8` | `27.2` | `-0.059` | `-1.158` (`C05`) | `25 / 40` | — | — |

- **Chứng minh vai trò quyết định của Thin-Ridge Filter:** Khi tắt `ridge_filter`, cả `B0` và `B1` đều khóa `~0.43–0.48 pp` trên `38–39/40` ảnh do bám vào biên nhà–trời và biên núi–trời. Bật `ridge_filter` loại `93.8%` đoạn biên giả của `B0` (`44.2 / 47.1`) và `87.5%` của `B1` (`27.2 / 31.1`), giữ sạch hoàn toàn đường viền tượng Nhân Sư `C08` và mái tòa nhà `C10`.
- **Tại sao `B0 Classical LSD` thắng `B1 DeepLSD`?** Trên `C07` (5 sợi cáp song song chéo trời), `B0` bắt trọn cả **5 sợi cáp** còn `DeepLSD` chỉ bắt **1 sợi**; trên `B05`, `B06`, `B07`, `D08`, `A09`, `B0` bắt sắc nét dây điện và cột cờ/ăng-ten mỏng, trong khi `DeepLSD` nối nhầm cạnh mái nhà/đường chân trời xa (`B02`, `B09`, `B10`, `C03`, `C04`, `C08`, `D02`, `D04`, `D05` — gây `26` FP so với chỉ `11` FP ở `B0`). Hai detector có IoU thấp (`0.084` — bổ sung nhau vì `B1` mạnh ở cáp dày `A04/C02/C05`), nhưng với tư cách guard đơn lẻ tối ưu hiệu năng/chi phí, **`B0` vượt trội toàn diện**.

![Figure 2 — Sensitivity Analysis for Exp A (Text) & Exp B (Thin Structure)](figures/fig02_text_and_thin_sensitivity.png)

### 3.3. Experiment C1 (Road Paint `F3`) & Experiment C2 (Road Fragmentation — Chẩn đoán thuần túy)

Dữ liệu đầy đủ tại [`road-fragmentation.csv`](road-fragmentation.csv).

- **Road Paint Guard (`F3`):** Trên kiểm toán mù `400` điểm, `F3` đẩy recall vạch đường trắng/vàng từ `1/8 → 7/8` và sơn màu đường/bó vỉa từ `1/5 → 5/5` (tổng recall marking+paint **`92.3%`**, đồng thời bảo vệ thêm `1` nav chevron và `2` biên xe) mà không hardcode bất kỳ dải màu hay quốc gia nào (đặc biệt khóa sạch vạch xanh ngọc đường đua F1 `D02`, làn xanh `A08`, bó vỉa vàng–đen `D08`). **Tuy nhiên**, trong `53` điểm mới khóa của `F3`, có tới **`40` điểm phi nhạy cảm (`37` điểm asphalt/vỉa hè thường — `FPR_u = 75.5%`, `FPR_w = 82.6%`)** vì các vệt nắng gắt xuyên qua tán cây trên đường/vỉa hè (`B10: -0.63 pp`, `D04: -0.66 pp`, `D09: -0.52 pp`) kích hoạt nhánh `|ΔL*| ≥ 18`.
- **Truy nguyên nhân quả phân mảnh mặt đường (`Exp C2` — trên `34/40` ảnh có đường, `31/40` có đường editable):**
  - Tổng cộng có **`2,964` connected components (lỗ Keep)** nằm trong vùng đường (`mean = 74.1 CCs/ảnh`, **`452.0 lỗ / MP đường`**, `largest_editable_cc_frac = 0.8964`, `fragmentation_ratio = 0.1036`, tối đa `270` lỗ ở `C05`, `258` ở `C03`, `244` ở `B10`, `167` ở `B02`).
  - Phân bố nguồn gốc của `2,964` lỗ Keep (`1,620,625 px`):
    1. **`orig_t1_marking` (Stage 1 GDINO+SAM2 `road marking` T1):** **`2,523 CCs (85.1%)`**, **`877,495 px (54.1%)`** — **thủ phạm chính gây hiệu ứng lỗ rỗ (polka-dot)!**
    2. **`origin_xai_keep` (Stage 2 XAI `u > 1` hoặc `too_small`):** `101 CCs (3.4%)`, **`644,171 px (39.7%)`** (tạo khối lớn, vd. `C10`).
    3. **`orig_t1_other` (xe cộ/vật thể T1 chồng mặt đường):** `240 CCs (8.1%)`, `93,110 px (5.7%)`.
    4. **`origin_g3` (Post-XAI Guard `G3`):** chỉ **`97 CCs (3.3%)`**, **`5,839 px (0.36%)`**.
    5. **`origin_dense_prot` & `origin_unseg`:** cộng lại chỉ **`3 CCs (0.1%)`**, **`10 px (0.00%)`**.
  - **Chẩn đoán vi lỗ asphalt vs vạch sơn thật:** Số lỗ thực sự nhỏ (`≤ 400 px`) và tương phản thấp (`ΔL* < 8, ΔC* < 6`) chỉ có **`68 CCs` (`3,519 px` toàn bộ 40 ảnh = `0.09%` đường editable)**, so với **`896,345 px`** lỗ vạch sơn thật. Trong khi đó, morphological closing `r=5 px` sẽ tác động tới **`290,537 px`** (gồm nhiều vạch kẻ đứt thật). **Kết luận:** Không nên áp dụng đóng lỗ hình thái học; phân mảnh đường ở `V4` đến từ `orig_t1_marking` của Stage 1 gốc chứ không do `G3` hay OneFormer.

![Figure 3 — Guard Complementarity & Road Fragmentation Causal Attribution](figures/fig03_guard_overlap_and_road_frag.png)

### 3.4. Experiment D — Scene Eligibility (`D0–D3`, `P2` chính vs `P3` sensitivity)

Dữ liệu đầy đủ tại [`scene-eligibility.csv`](scene-eligibility.csv). Lưu ý: quyết định Scene Eligibility ở `F6` được tách thành **cổng routing độc lập**, tuyệt đối không cộng trộn vào diện tích `K/L/R`.

| Slot đặc biệt (Cond, Quốc gia) | `sky_frac` | `indoor_ade` | `overhead_ade` | `D1 (P2)` | `D2 (P2)` (`m_in` / `m_cov`) | `D3 (P2)` | `D3 (P3)` | Eligibility `A/B/C/D` | Đánh giá trực quan |
|---|---:|---:|---:|---|---|---|---|---|---|
| **`B03`** (B, China — bảo tàng) | `8.41%` | **`46.24%`** | `10.85%` | `indoor (-0.038)` | `indoor (-0.050 / +0.023)` | **`indoor`** | **`indoor`** | **`i / i / i / i`** | **ĐÚNG 100%** (loại bảo tàng dù `sky_frac > 0`) |
| **`D02`** (D, UAE — hầm cầu F1) | `1.40%` | `34.26%` | **`34.26%`** | `outdoor (+0.025)` | `outdoor (+0.017 / +0.012)` | **`underpass`** | **`underpass`** | **`e / i / e / e`** | **ĐÚNG 100%** (hợp lệ Night `D`, chặn Rain `B`) |
| **`B04`** (B, Hong Kong — cầu vượt) | `17.46%` | `0.00%` | `10.73%` | `outdoor (+0.083)` | `covered (+0.059 / -0.000)` | **`underpass`** | **`underpass`** | **`e / i / e / e`** | **CA BIÊN / FP nhẹ cho `B`** (camera đang ở đường mở hướng về cầu vượt đi bộ phía trước; `m_cov = -0.000`) |
| **`B08`** (B, Slovenia — rừng rậm) | **`0.03%`** | `0.00%` | `0.00%` | `outdoor (+0.050)` | `outdoor (+0.055 / +0.037)` | **`open_outdoor`** | **`open_outdoor`** | `e / e / e / e` | **ĐÚNG 100%** (không dính lỗi giả định `sky==0`) |
| **`C06`** (C, Puerto Rico — hẻm núi) | **`0.55%`** | `0.00%` | `0.00%` | `outdoor (+0.044)` | `outdoor (+0.043 / +0.016)` | **`open_outdoor`** | **`open_outdoor`** | `e / e / e / e` | **ĐÚNG 100%** (giữ nguyên cảnh rừng/hẻm núi) |
| **35 slot còn lại** | `3.1%–51.5%` | `0.0%` | `0.0%–0.1%` | `outdoor` | `outdoor` | **`open_outdoor`** | **`open_outdoor`** | `e / e / e / e` | **ĐÚNG 100%** |

- **Đồng thuận `P2 vs P3`:** **`40 / 40`** slot trùng khớp hoàn toàn kết quả phân loại `D3` và trạng thái eligibility theo điều kiện (`38 / 40` giữ nguyên, `2 / 40` bị chặn ở Condition B gồm `B03` đúng tuyệt đối và `B04` ca biên cầu vượt). Với `D2` thuần StreetCLIP (chưa fusion ADE20K), `P3` phân loại `B04` là `outdoor` còn `P2` có biên độ `-0.0004` sát ngưỡng `0` — cho thấy chỉ cần đặt biên an toàn cho `underpass` (ví dụ yêu cầu đồng thời `sky_frac < 0.12` hoặc gắn nhãn `caution` thay vì chặn cứng khi `overhead_ade < 0.20`) là loại bỏ hoàn toàn ca biên `B04`.

![Figure 4 — Experiment D: Scene Eligibility & Routing Simulation](figures/fig04_scene_eligibility.png)

---

## 4. Kiểm toán An toàn: 4 Bộ Lịch sử (`1,600` điểm) & Kiểm toán Mù Mới (`400` điểm)

> [!NOTE]
> **Giới hạn phương pháp luận:** Cả `1,600` bản ghi lịch sử và `400` điểm mới đều được **agent tự gán nhãn độc lập theo quy trình mù** (chỉ xem ảnh gốc `X` + crop `1:1`, hoàn toàn ẩn biến thể, tầng mẫu và mask guard trước khi gán nhãn), **không phải** ground truth mật độ cao do nhiều người chấm độc lập, nên tuyệt đối không tuyên bố mIoU hay độ an toàn tuyệt đối. Các điểm nằm trên cùng `40` ảnh nguồn không phải mẫu độc lập hoàn toàn.

### 4.1. Kiểm toán mù mới (`400` điểm phân tầng, `10` điểm/slot, Horvitz-Thompson weighted)

Phân bố nhãn thật sau khi mở niêm phong (`400` điểm, [`blinded-audit.csv`](blinded-audit.csv), [`blinded-audit-summary.csv`](blinded-audit-summary.csv)): `ordinary_sky_cloud=110`, `ordinary_road_asphalt_gravel=81`, `ordinary_tree_vegetation=67`, `ordinary_building_facade=65`, `thin_wire_cable_pole=27`, `other_ambiguous=12`, `indoor_covered_structure=10` (toàn bộ `B03`), `road_marking_white_yellow=8`, `nav_ui_chevron=6`, `colored_road_curb_paint=5`, `text_sign_billboard=5`, `vehicle_person_landmark=4` — tổng **`55` điểm nhạy cảm mục tiêu** (không tính `indoor_covered_structure` vốn thuộc routing `Exp D`).

| Biến thể | Sensitive Protected (`K / 55`) | Mới bảo vệ thêm (`newSensK`) | Rò rỉ còn lại (`L / R`) | Sens Recall (`unw / w`) | Tổng điểm mới khóa (`newTot`) | Khóa nhầm phi nhạy cảm (`FP`) | `FPR` trong khóa mới (`unw / w`) | Text Recall (`n=5`) | Thin Recall (`n=27`) | Marking+Paint Recall (`n=13`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`F0` (`V4`)** | `9 / 55` | `0` | `17 / 29` | `16.4% / 26.3%` | `0` | `0` | `0.0% / 0.0%` | `0.0%` | `7.4%` | `15.4%` |
| **`F1` (+Text)** | `13 / 55` | `+4` | `13 / 29` | `23.6% / 26.4%` | `10` | `6` | `60.0% / 93.2%` | **`80.0%`** | `7.4%` | `15.4%` |
| **`F2` (+B1 DeepLSD)** | `16 / 55` | `+7` | `17 / 22` | `29.1% / 27.6%` | `33` | `26` | `78.8% / 14.5%` | `0.0%` | `33.3%` | `15.4%` |
| **`F2-B0` (+OpenCV LSD)** | **`20 / 55`** | **`+11`** | **`14 / 21`** | **`36.4% / 27.2%`** | **`22`** | **`11`** | **`50.0% / 6.4%`** | `0.0%` | **`48.1%`** | `15.4%` |
| **`F3` (+Paint)** | `22 / 55` | `+13` | `12 / 21` | `40.0% / 27.0%` | `53` | `40` | `75.5% / 82.6%` | `0.0%` | `7.4%` | **`92.3%`** |
| **`F4` (+Text+B1)** | `20 / 55` | `+11` | `13 / 22` | `36.4% / 27.7%` | `43` | `32` | `74.4% / 50.1%` | `80.0%` | `33.3%` | `15.4%` |
| **`F5` (+All 3)** | `33 / 55` | `+24` | `8 / 14` | `60.0% / 28.4%` | `96` | `72` | `75.0% / 69.2%` | `80.0%` | `33.3%` | `92.3%` |

### 4.2. Tái đánh giá 4 bộ kiểm toán lịch sử (`1,600` bản ghi)

Dữ liệu đầy đủ tại [`safety-audit-historical-3sets.csv`](safety-audit-historical-3sets.csv) và [`safety-audit-r11-3-1-320pt.csv`](safety-audit-r11-3-1-320pt.csv):
- **Bất biến đơn điệu tuyệt đối:** `0` điểm mở mới (`K → L/R = 0`) trên toàn bộ `1,600` điểm ở tất cả `F0–F5`.
- **Rò rỉ quyền tồn dư (residual leakage — tách bạch với `0` rò rỉ mới):** `R11.1 (480pt)` còn `5` điểm ở `L` (`0` ở `R`), `R11.2 (320pt)` còn `3 L + 1 R = 4` điểm, `R11.3 (480pt)` còn `6` điểm ở `L` (`0` ở `R`), và `R11.3.1 (320pt)` còn `11 L + 7 R = 18` điểm (bảo vệ nav+marking `64/65` = `97.6%` weighted). Các guard mới `F1–F5` chủ yếu tác động vào các tầng mịn đặc thù (`S1–S3` ở bộ 400 điểm mới) nên hầu như không làm thay đổi số điểm rò rỉ trên các bộ mẫu ngẫu nhiên cũ (`F3` khóa thêm `1` điểm nền trên `R11.1` và `1` điểm nền `L` trên `R11.3.1`).

![Figure 5 — Safety Verification: New 400-pt Blinded Audit & Historical 1,600-Record Audits](figures/fig05_safety_and_blinded_audit.png)

---

## 5. Minh họa Trực quan & Crop `1:1` (Review Đủ `40 / 40` Slot)

Toàn bộ log đánh giá trực quan đủ `40/40` slot được lưu tại [`visual-review.csv`](visual-review.csv), và gallery tương tác cho phép **bật/tắt trực tiếp từng lớp mask (`K/L/R`, Text, Thin B0/B1, Paint, Newly Locked, Step-Edge Rejected)** kèm chế độ Blind Review & Native `1:1` tại [`index.html`](index.html).

| Ca tiêu biểu | Minh họa 9-Panel / Crop `1:1` | Nhận xét trực quan cốt lõi |
|---|---|---|
| **`B06` (Reunion) — Text TP + B0 Wire Win** | ![B06 Board](highlights/B06_board.jpg) | `PP-OCRv5` khóa chính xác biển `PUB RESTO` (`-0.03 pp` trên `L`); `B0 LSD` bắt tốt dây điện mỏng vắt ngang trời hơn `DeepLSD`. |
| **`C05` (Northern Mariana) — Overhead Wire Grid** | ![C05 1:1 Crop](highlights/C05_crop_1to1.jpg) | Toàn bộ lưới dây điện vắt ngang trời được khắc chuẩn vào `K` (`-0.82 pp`), giữ nguyên bầu trời/mây để sinh thời tiết. |
| **`C07` (Dominican Rep.) — Bằng chứng `B0 vs B1`** | ![C07 Board](highlights/C07_board.jpg) | Panel 9 chứng minh trực quan: `B0 LSD` (vàng) bắt cả **5 sợi cáp song song** chéo góc trên trái, trong khi `DeepLSD` (Panel 4) chỉ bắt **1 sợi**. |
| **`D02` (UAE Yas Marina) — Paint Zero-Shot + Underpass** | ![D02 1:1 Crop](highlights/D02_crop_1to1.jpg) | `F3` CIELAB khóa chính xác đường viền sơn xanh ngọc F1 không hardcode màu; `D3` phân loại chuẩn `underpass` (hợp lệ Night `D`, chặn Rain `B`). |
| **`B03` (China Museum) — Indoor Rejection** | ![B03 Board](highlights/B03_board.jpg) | `V4` mở nhầm `49.0%` tường/sàn bảo tàng (có `8.41%` sky giả); `D3` chặn sạch tại tầng routing (`indoor`, không hợp lệ A/B/C/D). |
| **`B10` (Estonia) — Lỗi FP điển hình của `F3`** | ![B10 Board](highlights/B10_board.jpg) | Nhánh độ sáng `ΔL* ≥ 18` của `F3` khóa nhầm mảng nắng–bóng cây loang trên mặt đường (`-0.63 pp` đỏ ở Panel 7). |
| **`C06` (Puerto Rico) — Lỗi FP điển hình của `F1`** | ![C06 Board](boards/C06_board.jpg) | `PP-OCRv5` nhận nhầm dấu `X` tọa độ camera Street View trên mặt đường là chữ `"X"` (`7,978 px = -0.85 pp`, chiếm `60%` tổng diện tích khóa của `F1`). |
| **`B04` (Hong Kong) — Ca biên `D3 underpass`** | ![B04 Board](highlights/B04_board.jpg) | Đường mở tiến về cầu vượt đi bộ phía trước (`sky=17.46%`, `overhead_ade=10.73%`, `m_cov=-0.000`) bị `D3` gắn `underpass` — cần bổ sung ngưỡng biên khi áp dụng. |

---

## 6. Mục 9.1 — Hiệu đính Khoa học Round 11.4 (Errata Audit)

Không chỉnh sửa bất kỳ CSV lịch sử nào của Round 11.4; toàn bộ kết quả tính lại được lưu riêng tại [`r11-4-errata-common-denom-summary.csv`](r11-4-errata-common-denom-summary.csv), [`r11-4-errata-common-denom-per-slot.csv`](r11-4-errata-common-denom-per-slot.csv) và [`r11-4-errata-common-denom-paired.csv`](r11-4-errata-common-denom-paired.csv) (kèm ghi chú hiệu đính đã bổ sung tại mục 10 của [`reports/phase5-refinement-round11-4/README.md`](../phase5-refinement-round11-4/README.md)):

1. **Tính lại coverage trên mẫu số chung cố định `Ω \ U_guard`:** Trong báo cáo Round 11.4, `V0_original/V0/V1` dùng mẫu số `Ω \ U_orig` (`44.175%`) còn `V2/V3/V4` dùng `Ω \ U_guard` (`56.979%`), khiến hiệu số `V4 − V0_original` bị phóng đại nhẹ `+0.367 pp` do `U_guard` rộng hơn `U_orig`. Khi đồng nhất **cùng mẫu số `Ω \ U_guard`**:
   - `V0_original = 44.542 ± 17.262%` (`L = 23.005%`, `R = 21.537%`)
   - `V0 = 44.706 ± 17.734%`, `V1 = 45.836 ± 18.408%`, `V2 = 55.535 ± 17.943%`, `V3 = 57.036 ± 18.422%`, `V4 = 56.979 ± 18.389%`.
   - Hiệu số paired chính xác: **`V4 − V0_original = +12.437 pp`** (`95% CI [+7.692, +17.725]`, `p_perm = 0.0001`), **`V4 − V0 = +12.273 pp`** (`p = 0.0001`), **`V4 − V3 = -0.057 pp`** (`p = 0.0001`). Kết luận định tính `+12.4 pp` giữ nguyên vững chắc nhưng nay chuẩn xác về toán học.
2. **Làm rõ tỷ lệ `VAE_only` (`96.2%`):** Đây là **tỷ số độ lớn sai số tái tạo chuẩn hóa** `MAE(VAE_only, T) / MAE(F, T)` trên vùng `L`, **không** phải một phép phân rã nhân quả tuyến tính độc lập (vì phép nén–giải mã VAE là phi tuyến). Kết luận rằng `Light-only` thụ động ở `S_L = 0` hầu như không tạo relighting thực tế từ UNet vẫn giữ nguyên nhờ bằng chứng đồng thời `r(h, h_vae) = 0.970` và `MAE(F, VAE_only) < 0.25 / 255`.
3. **Tách bạch rò rỉ mới bị ảnh hưởng (`0` điểm `≥ 4` RGB) với rò rỉ quyền tồn dư:** Trong các bộ kiểm toán lịch sử ở R11.4, `V4` không tạo thêm điểm nhạy cảm nào bị sửa `≥ 4` RGB, nhưng **vẫn còn rò rỉ quyền tồn dư** (`5` điểm ở `R11.1`, `4` ở `R11.2`, `6` ở `R11.3`, `18` ở `R11.3.1` — chủ yếu trong `L` hoặc biên nhỏ).
4. **Kiểm toán điểm biên `C08 pt#1 (459, 149)`:** Xác minh trực tiếp tọa độ pixel `(459, 149)` nằm ngay tại **biên tiếp giáp đầu tượng Nhân Sư – bầu trời** (`1–2 px` độ dịch biên mask), phản ánh nhiễu biên raster hóa chứ không phải việc `V4` mở vùng thân tượng Nhân Sư.

---

## 7. Chi phí Tính toán Thực tế (`sacct`) & Dự phóng `1,323` Nguồn Train

Toàn bộ lịch sử job Slurm trên `h200node01` (kể cả job smoke lỗi `522623`) lưu tại [`gpu-accounting.csv`](gpu-accounting.csv):

| Slurm JobID | Job Name | State | Exit | Wall Time | MIG-18GB GPU-h | Mục đích |
|---|---|---|---:|---:|---:|---|
| `522622` | `r11-5-sync` | COMPLETED | `0:0` | `00:00:29` | `0.0000` | Đồng bộ `OF_ADE + PP-OCRv5 + DeepLSD + det-env` lên `h200node01:/tmp` |
| `522623` | `r11-5-smk` | **FAILED** | `1:0` | `00:00:30` | `0.0083` | Smoke 4 slot lần 1 (lỗi Paddle 3.3 CPU oneDNN PIR; sửa bằng `enable_mkldnn=False`) |
| `522624` | `r11-5-smk` | COMPLETED | `0:0` | `00:05:26` | `0.0906` | Smoke 4 slot đạt chuẩn (`4/4` `F0 == V4` parity) |
| `522627` | `r11-5-s0of3` | COMPLETED | `0:0` | `00:18:46` | `0.3128` | Shard 0/3 (`14` slot: `OF_640ap + PP-OCRv5 + LSD + DeepLSD + Stage 2 cache`) |
| `522628` | `r11-5-s1of3` | COMPLETED | `0:0` | `00:20:32` | `0.3422` | Shard 1/3 (`13` slot) |
| `522629` | `r11-5-s2of3` | COMPLETED | `0:0` | `00:14:01` | `0.2336` | Shard 2/3 (`13` slot) |
| `522647` | `r11-5-run` | COMPLETED | `0:0` | `00:06:25` | `0.1069` | Tổng hợp đủ 40 slot (`100%` cache hit, `F0–F6`, `C2`, `Exp D`, `400` sheets, viz) |
| `522626/48/49` | `get/cln` | COMPLETED | `0:0` | `00:00:06` | `0.0000` | Kéo tarball (`SHA-256` verified) và dọn sạch `/tmp/geocera-r11-5-*` |
| **TỔNG CỘNG** | **6 GPU Jobs** | **5 OK / 1 FAIL** | — | **`01:05:40`** | **`1.0944`** | **Tổng chi phí thực tế (gồm `522623`), `0` lượt SD1.5/ControlNet** |

- **Độ trễ đo thực tế trên 40 ảnh & dự phóng `1,323` ảnh nguồn (đứng riêng):**
  - `PP-OCRv5_server_det` (CPU, `enable_mkldnn=False`): `8.03 s/ảnh` → **`2.95` CPU-giờ** (`0` GPU-giờ).
  - `Thin B0 (OpenCV LSD + ridge)` (CPU): `0.078 s/ảnh` → **`0.03` CPU-giờ** (`0` GPU-giờ).
  - `Thin B1 (DeepLSD + ridge)` (GPU MIG 18GB, peak VRAM `2.35 GB`): `0.95 s/ảnh` → **`0.35` GPU-giờ**.
  - `Road Paint CIELAB` (CPU): `~0.30 s/ảnh` → **`0.11` CPU-giờ**.
  - `Scene Eligibility D3` (StreetCLIP `P2+P3`, `160` forwards / 40 ảnh, peak VRAM `1.74 GB`): `~0.10 s/ảnh` → **`0.04` GPU-giờ** (`0.01` GPU-giờ nếu chỉ chạy `P2`!).

![Figure 6 — Cost Projection for 1,323 Sources & Round 11.4 Errata Verification](figures/fig06_cost_and_r114_errata.png)

---

## 8. Trả lời Trực tiếp 12 Câu hỏi Nghiên cứu (`Q1–Q12`)

- **Q1 — Text Detection Guard (`F1`, `PP-OCRv5`) có bảo vệ hiệu quả chữ/biển hiệu nhỏ bị gộp vào building/storefront mà ít khóa nhầm không?**
  **Có hiệu quả cao trên công trình (`80%` text recall: `B06 PUB RESTO`, `B07` banner dọc, `D04` chữ tường; chỉ `-0.035 pp`), nhưng còn 2 điểm yếu rõ rệt:** (i) dính lỗi khóa nhầm lớn trên dấu `X` tọa độ Street View ở mặt đường `C06` (`7,978 px` = `60%` tổng diện tích khóa mới của `F1`, kéo `FPR_w` lên `93.2%`), và (ii) bỏ sót biển chữ rất nhỏ/tương phản thấp như `HOTEL OROS` (`B07`) ở `box_thresh=0.60`, kèm chi phí CPU nặng nhất (`8.03 s/ảnh`).
- **Q2 — Giữa `B0 (OpenCV LSD)` và `B1 (DeepLSD)` cho Thin Structure Guard, phương án nào vượt trội hơn và vai trò của bộ lọc thin-ridge là gì?**
  **Bộ lọc thin-ridge vuông góc là bắt buộc** (giảm `~90%` cạnh bước giả ở mái nhà/đường chân trời cho cả hai). Khi bật thin-ridge ở `r=2 px`, **`B0 (OpenCV LSD)` vượt trội `B1 (DeepLSD)` toàn diện**: recall dây điện cao hơn (`48.1% vs 33.3%`, bắt đủ `5/5` dây `C07`), khóa nhầm ít hơn một nửa (`FPR_w = 6.4% vs 14.5%`, `FPR_u = 50.0% vs 78.8%`), mất coverage ít hơn (`-0.037 vs -0.040 pp`), nhanh hơn `12×` trên CPU và không cần thêm model/dependency mới.
- **Q3 — Road Paint Guard (`F3`, CIELAB D65) có bảo vệ tốt vạch sơn màu/trắng/vàng mà không gây khóa nhầm quá mức không?**
  **Bảo vệ tốt nhưng khóa nhầm quá cao trên bóng cây–nắng gắt.** `F3` đạt **`92.3%` recall** trên vạch đường và sơn màu (`A08` làn xanh, `D02` đường biên xanh ngọc, `D08` bó vỉa vàng–đen) không cần hardcode màu, với chi phí diện tích nhỏ (`-0.112 pp`). Nhưng `75.5%` điểm mới khóa (`82.6%` weighted) là asphalt/vỉa hè thường có ranh giới bóng cây–ánh nắng kích hoạt nhánh `ΔL* ≥ 18` (`B10`, `D04`, `D09`).
- **Q4 — Ba guard (`F1`, `F2`, `F3`) có chồng lấn hay bổ sung trực giao cho nhau?**
  **Trực giao `100%` (`0.0 px` chồng lấn trên cả 40 ảnh).** Tổng diện tích khóa mới của `F5` là đúng tổng rời rạc của ba guard (`-0.188 pp`, tác động `34/40` ảnh).
- **Q5 — Nguyên nhân thực sự gây phân mảnh mặt đường (`polka-dot`) ở `V4` là gì (`Exp C2`)?**
  **`85.1%` số lỗ (`2,523 / 2,964 CCs`) và `54.1%` diện tích Keep trong đường đến từ `orig_t1_marking` của Stage 1 gốc (GroundingDINO+SAM2)**, kèm `39.7%` diện tích từ khối `XAI Keep`. `G3` chỉ chiếm `3.3%` số lỗ (`0.36%` diện tích) và `dense_prot` chỉ `1` CC.
- **Q6 — Có nên thêm bước vá lỗ (fragmentation refinement) vào pipeline chính không?**
  **KHÔNG.** Vi lỗ asphalt độ tương phản thấp chỉ có `68` CCs (`3,519 px` toàn bộ 40 ảnh = `0.09%` đường), không đáng để phá bất biến chỉ-thu-hẹp của guard, trong khi morphological closing `r=5 px` sẽ chạm tới `290,537 px` sát các vạch kẻ đường đứt thật.
- **Q7 — Scene Eligibility (`Exp D`) có loại được cảnh trong nhà (`B03`) và phân biệt hầm cầu (`D02`) mà không loại nhầm rừng/hẻm núi (`B08`, `C06`) không?**
  **Có.** `D3` (StreetCLIP + ADE20K) chặn sạch `B03` (dù `sky=8.41%`), phân loại chính xác `D02` là `underpass` (chặn `B`, giữ `D`), và giữ nguyên `100%` `B08` (`sky=0.03%`) và `C06` (`sky=0.55%`), với `40/40` đồng thuận giữa `P2` và `P3`. Tuy nhiên cần ghi nhận **1 ca biên FP ở `B04`** (đường mở hướng về cầu vượt đi bộ phía trước, `overhead_ade=10.73%`, `m_cov=-0.000`).
- **Q8 — Tách Scene Eligibility khỏi pixel coverage ở `F6` mang lại ý nghĩa phương pháp gì?**
  Ngăn việc bóp méo thống kê diện tích `K/L/R` (vốn giữ nguyên `56.792%` như `F5`), cho phép đánh giá rạch ròi giữa **độ tinh bảo vệ mức pixel** và **tính hợp lệ mức ngữ cảnh routing** theo từng điều kiện thời tiết `A/B/C/D`.
- **Q9 — Các guard mới có cải thiện các bộ kiểm toán lịch sử (`1,600` điểm) hay chỉ giải quyết điểm mù mới (`400` điểm)?**
  Chủ yếu giải quyết **điểm mù mịn chưa được lấy mẫu đặc thù trong quá khứ** (dây điện mảnh, chữ trên facade, sơn lề màu ở bộ `400` điểm mới: tăng sensitive recall từ `16.4% → 36.4%` với `B0` và `60.0%` với `F5`), đồng thời giữ **`0` hồi quy** trên toàn bộ `1,600` điểm lịch sử.
- **Q10 — Hiệu đính mẫu số chung `Ω \ U_guard` có làm thay đổi kết luận khoa học của Round 11.4 không?**
  **Không đổi kết luận, nhưng chuẩn hóa chính xác độ lớn:** `V4 − V0_original` điều chỉnh từ `+12.804 pp` (mẫu số lệch) về **`+12.437 pp`** (`p = 0.0001`), và `V4 − V0` về **`+12.273 pp`** (`p = 0.0001`). Đồng thời đã minh bạch hóa tỷ lệ `VAE_only`, rò rỉ tồn dư và tọa độ biên `C08 pt#1`.
- **Q11 — Chi phí tính toán tăng thêm khi mở rộng lên `1,323` nguồn ảnh huấn luyện có chấp nhận được không?**
  - `Thin-B0 (LSD)` + `Scene Eligibility D3 (P2)`: **gần như miễn phí** (`+0.03` CPU-h + `0.01–0.04` GPU-h, `0` model mới).
  - `Thin-B1 (DeepLSD)`: `+0.35` GPU-h (chấp nhận được nhưng kém hiệu quả hơn `B0`).
  - `Text Guard (PP-OCRv5 CPU)`: **`+2.95` CPU-h** + cần env PaddlePaddle độc lập (`enable_mkldnn=False`) — chỉ nên bật nếu cần bảo vệ chữ nghiêm ngặt và đã giới hạn ngoài mặt đường.
- **Q12 — Đề xuất cấu hình thực nghiệm (Primary & Fallback) và bước tiếp theo (Round 12)?**
  1. **Không chọn `F6` nguyên khối** (vì `F3` có `82.6%` weighted FPR trên bóng cây, `B1 DeepLSD` thua `B0 LSD`, và `F1` không giới hạn bị dính lỗi `C06`).
  2. **Ứng viên chính (Primary Experimental Candidate cho nền Stage 1+2 Round 12):**
     **`V4 + Thin-B0 (OpenCV LSD + thin-ridge, r=2px) + Scene Eligibility D3 (P2)`** (với chính sách `indoor → skip`, `underpass → caution / chặn B khi sky_frac < 0.12` để tránh ca biên `B04`). Lý do: `0` checkpoint mới, `+0.03 CPU-h + 0.01–0.04 GPU-h / 1,323 ảnh`, mất chỉ `-0.037 pp` coverage, nâng wire recall lên `48.1%` ở `6.4%` weighted FPR, và chặn sạch cảnh trong nhà `B03`.
  3. **Ứng viên dự phòng (Fallback Experimental Candidate):**
     **`V4 + F1_nonroad (PP-OCRv5 loại trừ road ∪ sidewalk) + Thin-B0 + Scene Eligibility D3`** — nếu ưu tiên bảo vệ chữ/biển hiệu (`80%` text recall, loại hoàn toàn FP `C06`) và chấp nhận thêm `~2.95` CPU-h.
  4. **Trạng thái chốt:** Giữ **`R4.2`** làm baseline chính thức; dừng tại Phase 5 chờ review trước khi chuyển sang **Round 12 (Structure-Preserving Relighting trên vùng `L`)** hoặc tích hợp core.

---

## 9. Danh mục Artifact trong Thư mục Báo cáo

- [`README.md`](README.md) — Báo cáo khoa học tiếng Việt (file này).
- [`index.html`](index.html) — Gallery tương tác 40 slot có **Live Mask Toggles** (`K/L/R`, Text, Thin B0/B1, Paint, Newly Locked, Step-Edge Rejected), **Blind Review**, **Reveal ID**, thanh trượt Before/After và zoom `1:1`.
- [`experimental-config.json`](experimental-config.json), [`reproducibility.json`](reproducibility.json), [`gpu-accounting.csv`](gpu-accounting.csv) — Cấu hình khóa, checksum parity `40/40`, hạch toán `sacct`.
- [`per-slot-metrics.csv`](per-slot-metrics.csv), [`per-class-coverage.csv`](per-class-coverage.csv), [`paired-comparisons.csv`](paired-comparisons.csv), [`guard-overlap.csv`](guard-overlap.csv) — Số liệu chính `F0–F6`.
- [`text-detection-audit.csv`](text-detection-audit.csv), [`thin-structure-audit.csv`](thin-structure-audit.csv), [`road-fragmentation.csv`](road-fragmentation.csv), [`scene-eligibility.csv`](scene-eligibility.csv) — Kết quả chi tiết `Exp A, B, C2, D`.
- [`blinded-audit.csv`](blinded-audit.csv), [`blinded-audit-annotations.csv`](blinded-audit-annotations.csv), [`blinded-audit-points-meta.csv`](blinded-audit-points-meta.csv), [`blinded-audit-summary.csv`](blinded-audit-summary.csv) — Kiểm toán mù mới `400` điểm.
- [`safety-audit-historical-3sets.csv`](safety-audit-historical-3sets.csv), [`safety-audit-r11-3-1-320pt.csv`](safety-audit-r11-3-1-320pt.csv), `audit-points-*.csv` — Tái đánh giá `1,600` điểm lịch sử.
- [`r11-4-errata-common-denom-summary.csv`](r11-4-errata-common-denom-summary.csv), [`r11-4-errata-common-denom-per-slot.csv`](r11-4-errata-common-denom-per-slot.csv), [`r11-4-errata-common-denom-paired.csv`](r11-4-errata-common-denom-paired.csv) — Hiệu đính mẫu số chung Round 11.4.
- [`visual-review.csv`](visual-review.csv) — Log đánh giá trực quan đủ `40/40` slot.
- `figures/` (`6` biểu đồ), `boards/` (`40` board 9-panel), `highlights/` (`17` slot tiêu biểu + crop `1:1`), `blinded_sheets/` (`40` phiếu chấm mù), `viz/` (`40` thư mục lớp mask & chẩn đoán).
