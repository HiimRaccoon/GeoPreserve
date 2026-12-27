# GeoCERA — Phase 5 Generation Refinement Round 11.2
## Hybrid Semantic Segmentation & Geographic Evidence Re-evaluation (`H0–H6`)

- **Nhánh thực nghiệm:** `geocera/phases-1-3` (kế thừa commit Round 11.1 `10cc6ca3a8216fd7cac2b95b2bb58a3276c1dc64`)
- **Phạm vi dữ liệu:** Đúng **40 slot B3 đã khóa** (`A01–A10`, `B01–B10`, `C01–C10`, `D01–D10`) từ [`reports/phase5-qualitative-b3/sample.jsonl`](../phase5-qualitative-b3/sample.jsonl). Không đọc hay thử nghiệm trên 48 ảnh mới.
- **Trạng thái pipeline chính thức:** Giữ nguyên **R4.2** làm baseline chính thức; giữ nguyên `A8.2` và `R8.6` là candidate lịch sử; chưa bật Soft Keep, chưa chạy Stage 3 diffusion, chưa sinh synthetic pool mới, chưa sửa core pipeline / `configs/base.json` / `configs/r42.json` / Architecture / Specs / Plan / Tasks / Phase 6.
- **Gallery tương tác native 1536×662 (H0–H6 switcher, before/after slider, 1:1 zoom, 21 lớp overlay):** [`index.html`](index.html)
- **Tài liệu khóa cấu hình & mã nguồn:** [`configs/round11_2_experimental.json`](../../configs/round11_2_experimental.json), [`src/geocera/experimental/round11_2.py`](../../src/geocera/experimental/round11_2.py), [`scripts/refinement_round11_2.py`](../../scripts/refinement_round11_2.py), [`scripts/refinement_round11_2_gallery.py`](../../scripts/refinement_round11_2_gallery.py), [`scripts/uit_round11_2.sh`](../../scripts/uit_round11_2.sh), [`tests/unit/test_round11_2_experimental.py`](../../tests/unit/test_round11_2_experimental.py)

---

## Tóm tắt điều hành (Executive Summary)

Round 11.2 kiểm chứng thực nghiệm trên UIT (MIG 18GB, `h200node01`) liệu việc nâng cấp Stage 1 bằng các quy tắc tất định (`H1`, `H2`), tách prompt GroundingDINO (`H3`), hoặc bổ sung dense semantic segmentation theo nguyên tắc **chỉ bổ sung vùng unsegmented + strictest-wins + bắt buộc chạy lại Stage 2 StreetCLIP P2 XAI** (`H4`, `H5`, `H6`) có thực sự tăng diện tích chỉnh sửa hợp lệ sau XAI mà vẫn bảo vệ bằng chứng địa lý hay không.

### Kết quả then chốt (trên mẫu số chuẩn thống nhất $A = |\Omega \setminus U_{\text{guard}}| = 943{,}353\text{ px/ảnh}$, $n = 40$)

| Variant | Mô tả cấu hình | `C_pre` (%) | `C_post B3` (%) | $\Delta$ `B3` vs `H0_Guard` (pp) | `C_post B2` (%) | `K_unseg` (%) | `M_add` (%) | XAI Ret. `M_add` (%) | `M_guard` (%) | Shadow Cov. (%) | Blinded Leak (320 pt) | R11.1 Leak (480 pt) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`H0`** | Baseline R4.2 (`U0`, kiểm chứng parity) | 50.23 | **44.54** | 0.00 | 42.20 | 33.42 | 0.00 | — | 0.00 | 27.95 | — | 0.00% (0) |
| **`H0_Guard`** | `H0` + `U_guard = U0 ∪ U_extra` | 50.23 | **44.54** | 0.00 | 41.92 | 33.42 | 0.00 | — | 0.00 | 27.95 | — | 0.00% (0) |
| **`H1`** | `H0_Guard` + sửa nhãn ghép tất định | 51.97 | **46.06** | **+1.51** | 42.88 | 33.42 | 0.00 | — | 0.00 | 29.00 | **0.00%** (0/3) | **0.00%** (0) |
| **`H2`** | `H1` + tinh chỉnh vạch đường (`H2a` + `H2b`) | 52.79 | **47.17** | **+2.63** | 43.79 | 34.29 | 0.00 | — | 0.00 | 29.54 | 3.72% (3/22) | **0.00%** (0) |
| **`H3`** | `H2` + tách prompt `T2` GroundingDINO (5 nhóm) | 51.38 | **45.40** | +0.86 (`-1.77` vs H2) | 43.64 | 31.92 | 0.00 | — | 0.00 | 27.84 | 6.97% (5/49) | 0.48% (1) |
| **`H4`** | `H2` + Mask2Former Swin-L Mapillary Vistas ($\tau{=}0.70$) | 69.69 | **60.36** | **+15.82** | 57.57 | 15.80 | 17.11 | 78.0 | 1.60 | **45.00** | **10.77%** (8/104) | **27.24%** (19) |
| **`H5`** | `H2` + Mask2Former Swin-L ADE20K ($\tau{=}0.70$) | 67.29 | **57.98** | **+13.44** | 55.58 | 18.11 | 14.51 | 72.4 | **1.69** | 40.96 | 3.33% (8/94) | **4.69%** (11) |
| **`H6`** | `H2` + OneFormer Swin-L ADE20K ($\tau{=}0.70$, MIT) | 65.24 | **57.78** | **+13.23** | 53.60 | 21.24 | 12.45 | **85.5** | 0.61 | 41.39 | **0.83%** (4/83) | 9.62% (16) |

> [!IMPORTANT]
> **Bốn phát hiện khoa học trọng yếu của Round 11.2:**
> 1. **Stage 1 hybrid với dense fallback (`H4–H6`) mở rộng đáng kể diện tích chỉnh sửa thực tế SAU Stage 2 XAI** (`44.54% → 57.78–60.36%`, tăng ghép cặp **+10.60 đến +13.19 pp so với `H2`**, `p_holm = 0.0003`, thắng `39/40` nguồn), cắt giảm hơn một nửa vùng unsegmented (`34.29% → 15.80–21.24%`) và nâng phủ shadow-edge proxy từ **`27.95% → 40.96–45.00%`**. Quan trọng hơn, **`91.8–94.2%` diện tích pixel `M_add` thực sự trải qua chấm điểm XAI đầy đủ với 4–8 control**, và Stage 2 B3 chủ động giữ lại (`K_xai`) **`14.8–25.4%`** diện tích `M_add` mang tín hiệu địa lý mạnh.
> 2. **Bẫy phân bố cảnh trong nhà (Indoor Open-World Safety Trap) của `H4` (Mapillary Vistas):** Dù `H4` đạt độ phủ cao nhất (`60.36%`), Mapillary Vistas là bộ dữ liệu 100% đường phố ngoài trời và **không có lớp nội thất** (`wall`, `floor`, `ceiling`, `painting`, `display case`). Trên ảnh bảo tàng trong nhà **`B03` (China)**, `H4` phân loại nhầm toàn bộ tủ kính, tranh trưng bày và bảng chữ bảo tàng thành `building` với độ tin cậy **`0.986–0.999`**, đẩy `B03` từ `49.2% → 90.4%` và gây ra **6/8 ca rò rỉ mù (blinded)** và **9/19 ca rò rỉ Round 11.1 (`27.24%`)** của `H4`! Ngược lại, **cả hai mô hình ADE20K (`H5` và `H6`) chặn 100% rò rỉ nội thất trên `B03` (`49.2% → 49.2%`)** nhờ taxonomy 150 lớp có sẵn lớp nội thất ánh xạ vào `unknown_keep`/`protected`.
> 3. **So sánh `H6` (OneFormer ADE20K, MIT) vs `H5` (Mask2Former ADE20K):** Độ phủ Post-XAI B3 tương đương về mặt thống kê (`57.78%` vs `57.98%`, $\Delta = -0.20\text{ pp}$, $p = 0.7404$). Tuy nhiên `H6` có **độ chính xác mở mới trên kiểm toán mù 320 điểm cao nhất (`97.85%`)**, **tỷ lệ rò rỉ địa lý nhạy cảm mù thấp nhất (`0.83%`, 4/83 điểm, 0 mở nhầm `K_semantic`)**, **XAI retention cao nhất (`85.5%`)**, và **giấy phép MIT sạch** — một phần quan trọng nhờ preprocessing chính thức giữ nguyên tỷ lệ khung hình ở `640×1484` (tránh mờ cột đèn/cột điện mảnh như `H5` ở `384×384`). Ngược lại, `H5` có `M_guard` mạnh hơn (`1.69%` vs `0.61%`) và rò rỉ Round 11.1 480 điểm thấp hơn (`4.69%` vs `9.62%`).
> 4. **Kết quả âm tính rõ ràng cho `H3` (tách prompt GroundingDINO):** Tách prompt `T2` thành 5 nhóm **làm giảm trung bình `-1.77 pp` so với `H2`** (`22 thắng / 1 hòa / 17 thua`, $p = 0.328$), làm tụt `paired_shade_editable` từ `67.00% → 37.27%`, đánh mất `-11` hộp `car` (`-169,484 px`), phình `soil` giả (`+10` hộp, `+1.07M px`) và gây sụp đổ cục bộ nặng trên `D02` (`33.8% → 2.4%`), `B03` (`49.2% → 11.1%`) và `D08` (`80.7% → 55.0%`). **Quyết định: NO-GO cho `H3`.**

---

## 1. Xác minh mô hình, giấy phép, tiền xử lý chính thức & Parity

### 1.1. Kiểm toán tiền thực nghiệm 3 checkpoint dense (`H4`, `H5`, `H6`)

Toàn bộ trọng số được tải về thư mục cô lập `/tmp/geocera-r11-2-models` trên UIT (không dùng quota `/home` hay `/datastore`), khóa chặt revision SHA và xác minh checksum SHA-256 trước khi chạy inference:

| Variant | HuggingFace Repo & Revision SHA | Kiến trúc & Số lớp | Trọng số & SHA-256 (16 hex đầu) | Input chính thức cho `1536×662` | Giấy phép Code / Weights / Dataset | `official_argmax_parity` |
|---|---|---|---|---|---|---|
| **`H4`** | `facebook/mask2former-swin-large-mapillary-vistas-semantic`<br>`4772b6bf101d91f2534c106dc524d906aeb3c68a` | `Mask2FormerForUniversalSegmentation`<br>65 lớp (`ignore=65`) | `model.safetensors`<br>`72721afb6894c0b1...` (866.0 MB) | **`(3, 384, 384)`** (vuông, méo tỷ lệ $2.32\times$) | Code: MIT<br>Weights/Data: `other` (Mapillary Vistas, phi thương mại/nghiên cứu) | **`True`** (100% khớp) |
| **`H5`** | `facebook/mask2former-swin-large-ade-semantic`<br>`aa25c92404a40599614215e76514c79b427c7527` | `Mask2FormerForUniversalSegmentation`<br>150 lớp (`ignore=255`) | `model.safetensors`<br>`5eb3582c324a3047...` (866.0 MB) | **`(3, 384, 384)`** (vuông, méo tỷ lệ $2.32\times$) | Code: MIT<br>Weights/Data: `other` (ADE20K BSD-3-Clause) | **`True`** (100% khớp) |
| **`H6`** | `shi-labs/oneformer_ade20k_swin_large`<br>`4a5bac8e64f82681a12db2e151a4c2f4ce6092b2` | `OneFormerForUniversalSegmentation`<br>150 lớp (`ignore=255`), `task="semantic"` | `pytorch_model.bin`<br>`c0b2fe11dfecee6f...` (879.5 MB) | **`(3, 640, 1484)`** (giữ tỷ lệ khung hình, gấp $6.4\times$ pixel của H5) | Code/Weights: **MIT**<br>Dataset: ADE20K BSD-3-Clause | **`True`** (100% khớp) |

> [!WARNING]
> **Lưu ý phương pháp luận quan trọng cho so sánh `H6 − H5`:**
> Dù `H5` và `H6` cùng dùng backbone Swin-Large và cùng tập huấn luyện ADE20K (150 lớp), **tiền xử lý chính thức** của `Mask2FormerImageProcessor` co ảnh `1536×662` về **`384×384`**, trong khi `OneFormerImageProcessor` giữ tỷ lệ khung hình về **`640×1484`** (gấp `6.4×` số pixel đầu vào). Do đó mọi chênh lệch giữa `H6` và `H5` (đặc biệt khả năng giữ vật thể mảnh như cột đèn và độ nét biên) là **tác động đồng thời của kiến trúc OneFormer và độ phân giải đầu vào chính thức**, không được quy kết thuần túy cho kiến trúc.

Chi tiết ánh xạ toàn bộ **215 lớp** (`65` lớp Mapillary Vistas + `150` lớp ADE20K) về 10 bucket GeoCERA (giữ nguyên `protected`, `semantic_keep`, `unknown_keep` trong mẫu số chuẩn hóa xác suất $\sum_j S_j(p)+\epsilon$ để không tạo ảo giác độ tin cậy) được lưu đầy đủ tại [`taxonomy-mapping.csv`](taxonomy-mapping.csv).

### 1.2. Kiểm toán `E0` (UI Mask Guard) & Xác minh Parity `H0`

- **Phân tích ảnh trung bình & độ lệch chuẩn 40 ảnh gốc (`1536×662` = `1,016,832 px`):**
  - `|U0| = 62,636 px` (`6.16%` toàn ảnh, $|\Omega \setminus U_0| = 954,196\text{ px}$).
  - Phát hiện hai phần tử UI tĩnh ngoài `U0` ở góc dưới phải: nút capsule `GUESS` bán trong suốt (`x0=1274.5, x1=1487.5, y=629.5, r=17.5`) và dải chữ bản quyền `© 2021 Google | Terms of Use` (`[1375, 647, 1536, 662]`), tạo thành **`|U_extra| = 10,843 px`** (`1.07%` toàn ảnh, `1.14%` của non-UI cũ).
  - Các mũi tên điều hướng StreetView màu trắng giữa đường dịch chuyển động theo hướng đường nên **không** được che bằng mask cố định (ghi nhận minh bạch là nhiễu nền động khi kiểm toán).
  - Mẫu số thống nhất cho toàn bộ so sánh `H0–H6`: **`A = |Ω \ U_guard| = 943,353 px`** (`|U_guard| = 73,479 px`, `7.23%` toàn ảnh).
- **Xác minh Bit-Exact Parity `H0`:**
  - Trên **40/40 slot**, `H0` tái tạo **khớp tuyệt đối từng pixel (`40/40`)** với mặt nạ `K/L/R` Round 11.0, sai lệch điểm XAI **`max_du = 0.00e+00`**, và sai lệch cosine StreetCLIP P2 chạy mới trên GPU so với cache Stage 2 cũ là **`5.96e-08`** (nhiễu FP32 thuần túy).
  - Đối chứng **`H0_Guard` vs `H0`:** Ảnh hưởng của riêng `U_extra` lên `C_post B3` là **`0.0000 pp` trên đủ 40/40 slot** (`44.54% → 44.54%`); trên `B2` chỉ thay đổi nhẹ ở 1 slot duy nhất (`A02`, `-11.11 pp` do dịch offset control, kéo tổng B2 từ `42.20% → 41.92%`). Có `22/480` điểm benchmark Round 11.1 rơi vào `U_extra` và đã được loại nhất quán khỏi mẫu số khi chấm đối chiếu Round 11.1.

---

## 2. Kết quả định lượng tổng hợp (`H0–H6`) & Kiểm định thống kê

### 2.1. Phễu bao phủ Stage 1 → Stage 2 & Ma trận chuyển dịch `K/L/R`

![Figure 1 — Stage 1 to Stage 2 Coverage Funnel H0-H6](figures/fig01_stage12_coverage_funnel_h0_h6.png)

![Figure 2 — Pre-XAI vs Post-XAI Coverage & M_add Retention](figures/fig02_pre_vs_post_xai_coverage.png)

![Figure 3 — K/L/R Transition Matrix & Condition Breakdown](figures/fig03_klr_transition_matrix.png)

**Chuyển dịch `K/L/R` so với `H0_Guard` (pooled % trên 40 slot):**

| Variant | `K → L` (%) | `K → R` (%) | `L → K` (%) | `R → K` (%) | Net $\Delta(L{+}R)$ (pp) | `R_sky` (%) | `R_road` (%) | `R_sidewalk` (%) | `orig_PV` Ret. (%) | `orig_T1` Ret. (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`H1`** | 1.53 | 0.00 | 0.02 | 0.00 | **+1.51** | 16.0 | 6.1 | 0.4 | **100.00** | **100.00** |
| **`H2`** | 1.74 | 0.91 | 0.02 | 0.00 | **+2.63** | 16.0 | 7.0 | 0.4 | **100.00** | 83.35 *(do H2a/H2b)* |
| **`H3`** | 4.77 | 0.93 | **3.41** | **1.42** | +0.86 | 16.0 | 5.2 | 0.6 | **100.00** | 78.93 |
| **`H4`** | 14.07 | 2.02 | 0.23 | 0.05 | **+15.82** | 16.0 | 7.3 | 0.9 | **100.00** | 81.33 |
| **`H5`** | 11.49 | 1.99 | 0.03 | 0.01 | **+13.44** | 16.2 | 7.5 | 0.7 | **100.00** | 80.44 |
| **`H6`** | 11.51 | 1.75 | 0.03 | 0.00 | **+13.23** | 16.1 | 7.4 | 0.7 | **100.00** | 80.59 |

*(Ghi chú: `orig_T1` giảm từ `100% → 83.35%` ngay tại `H2` phản ánh chính xác lượng pixel nhựa đường thô chưa trim được `H2a` tách ra và đốm sỏi nhiễu bị `H2b` loại; `orig_PV` — toàn bộ người và xe của Stage 1 — được giữ **100.00%** ở mọi biến thể; lỗi UI = **0 px** trên 100% ảnh.)*

### 2.2. Kiểm định ghép cặp cấp nguồn (Paired Source-Level Tests, 10,000 Bootstrap & Permutation + Holm-Bonferroni)

Trích xuất trực tiếp từ [`paired-comparisons.csv`](paired-comparisons.csv) cho chỉ tiêu chính **`C_post_B3_frac`** ($n = 40$):

| Họ giả thuyết | Phép so sánh | $\Delta$ Mean (pp) | $\Delta$ Median (pp) | 95% Boot CI (pp) | $p_{\text{perm}}$ | $p_{\text{Holm}}$ | W / T / L | LOSO Range (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `stage1_rule_and_prompt` | **`H1 − H0_Guard`** | +1.51 | 0.00 | [+0.07, +3.61] | 0.1280 | 0.2560 | 4 / 36 / 0 | [+0.83, +1.55] |
| `stage1_rule_and_prompt` | **`H2 − H1`** | **+1.12** | +0.23 | **[+0.52, +1.93]** | **0.0001** | **0.0003** | **31 / 9 / 0** | [+0.81, +1.15] |
| `stage1_rule_and_prompt` | **`H3 − H2`** | **-1.77** | +0.01 | [-5.39, +1.55] | 0.3280 | 0.3280 | 22 / 1 / 17 | [-2.26, -0.84] |
| `dense_fallback_vs_h2` | **`H4 − H2`** | **+13.19** | +4.80 | **[+8.67, +18.18]** | **0.0001** | **0.0003** | **39 / 0 / 1** | [+12.19, +13.59] |
| `dense_fallback_vs_h2` | **`H5 − H2`** | **+10.81** | +3.74 | **[+6.66, +15.64]** | **0.0001** | **0.0003** | **39 / 1 / 0** | [+9.70, +11.08] |
| `dense_fallback_vs_h2` | **`H6 − H2`** | **+10.60** | +4.35 | **[+6.47, +15.64]** | **0.0001** | **0.0003** | **39 / 1 / 0** | [+9.25, +10.87] |
| `dense_backbone_comparisons` | **`H4 − H5`** | +2.38 | +0.98 | [+0.14, +5.07] | 0.0621 | 0.1863 | 26 / 0 / 14 | [+1.38, +2.91] |
| `dense_backbone_comparisons` | **`H6 − H5`** | -0.20 | -0.37 | [-1.37, +1.00] | 0.7404 | 0.7404 | 12 / 1 / 27 | [-0.50, +0.07] |
| `dense_backbone_comparisons` | **`H4 − H6`** | +2.58 | +1.41 | [-0.22, +5.66] | 0.0989 | 0.1978 | 29 / 0 / 11 | [+1.59, +3.23] |

### 2.3. Phân tích độ nhạy theo Condition, Tail/Medium & Nhóm nguồn ảnh hưởng lớn

| Tập con (Scope) | `H0_Guard` | `H1` | `H2` | `H3` | `H4` | `H5` | `H6` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All (`n=40`)** | 44.54 | 46.06 | 47.17 | 45.40 | 60.36 | 57.98 | 57.78 |
| **Cond A — Overcast (`n=10`)** | 43.39 | 43.69 | 44.26 | 46.95 | 54.10 | 52.59 | 51.32 |
| **Cond B — Light Rain (`n=10`)** | 37.63 | 40.45 | 41.51 | 36.99 | 65.29 | 60.66 | 62.85 |
| **Cond C — Twilight (`n=10`)** | 46.97 | 49.59 | 51.71 | 50.14 | 61.91 | 60.87 | 60.19 |
| **Cond D — Night (`n=10`)** | 50.18 | 50.51 | 51.21 | 47.54 | 60.13 | 57.81 | 56.74 |
| **Tail (`n=20`)** | 47.52 | 49.14 | 50.61 | 48.51 | 65.65 | 61.78 | 60.60 |
| **Medium (`n=20`)** | 41.56 | 42.97 | 43.74 | 42.30 | 55.07 | 54.18 | 54.95 |
| **Loại `{B06, B07, B08}` (`n=37`)** | 46.74 | 48.38 | 49.57 | 47.35 | 60.09 | 57.16 | 56.74 |
| **Loại `{B02, C03}` (`n=38`)** | 45.46 | 45.62 | 46.61 | 44.78 | 60.38 | 57.83 | 57.57 |

**Nhận xét độ bền vững:**
- Khi loại `{B02, C03}` (2 ảnh quyết định phần lớn `H1`), lợi ích `H1 − H0_Guard` thu hẹp về `+0.16 pp` (chứng tỏ `H1` là bản vá tất định có mục tiêu rõ rệt cho lỗi nhãn ghép hiếm gặp nhưng tác động lớn khi xảy ra).
- Khi loại `{B06, B07, B08}` (3 ảnh Cond B có vùng unsegmented khổng lồ), **`H4/H5/H6` vẫn tăng rất mạnh (+10.52 / +7.59 / +7.17 pp so với `H2`)**, chứng tỏ lợi ích dense fallback không phụ thuộc vào vài ngoại lệ đơn lẻ.

---

## 3. Phân tích chuyên sâu từng cơ chế (`H1–H6`), XAI, Confidence & Shadow

### 3.1. Phục hồi theo lớp ngữ nghĩa & So sánh `H1`, `H2a/H2b`, `H3`

![Figure 4 — Semantic Recovery by Editable Class](figures/fig04_semantic_recovery_by_class.png)

![Figure 7 — Road-Marking Refinement (H2a/H2b) & Mask Fragmentation](figures/fig07_mask_fragmentation_and_road_marking.png)

- **`H1` (Compound-label correction):** Mở khóa tập trung vào `building` (`3.62% → 5.53%`, chủ yếu `B02 +28.2 pp`, `C03 +26.2 pp`) và `tree` (`8.57% → 8.72%`, `A07 +2.9 pp`). **0 rò rỉ địa lý** trên cả 320 điểm mù lẫn 480 điểm Round 11.1; chi phí CPU gần như 0.
- **`H2` (`H2a` vs `H2b` tách riêng trong [`tau-sensitivity-metrics.csv`](tau-sensitivity-metrics.csv) & [`h2-marking-diagnostics.csv`](h2-marking-diagnostics.csv)):**
  - **`H2a_only` (`46.25%`, `+0.19 pp` vs `H1`):** Kích hoạt tách nền nhựa đường thô trên đúng **5 ảnh** có mặt nạ `T1` đường chưa trim: **`D01`** (`165,418 px` tách ra từ cả `m0000 unknown:road` và `m0001 lane marking`, giữ lại `2,472 px` vạch sơn trắng), **`A04`** (`110,696 px`, giữ `4,968 px`), **`A08`** (`58,186 px`, giữ `20,892 px`), **`A03`** (`50,784 px`, giữ `3,459 px`), **`D09`** (`34,131 px`, giữ `814 px`). Tổng `419,215 px` nền nhựa được trả về **unsegmented `U`** (tuyệt đối không tự hạ cấp `T1` thành `road` chỉnh sửa!), mở đường cho dense fallback ở `H4–H6` cứu `D01` từ `51.5% → 82.4% / 83.7% / 72.8%`.
  - **`H2b_only` (`46.98%`, `+0.92 pp` vs `H1`):** Giảm **50.1%** số thành phần liên thông (CC) của vạch đường `T1` trên 40 ảnh (**`39,895 → 19,923` CCs**, loại `19,972` đốm sỏi tương phản thấp = `28,829 px` gốc; giữ nguyên **`4,225` vùng trung gian bất định = `62,566 px`** ở chế độ bảo vệ `candidate_only_mask`). Nhờ đó diện tích `T1` giãn nở giảm **`37.2%`** (`1,710,799 → 1,074,050 px`), giảm mạnh hiện tượng polka-dot trên `C05`, `C03`, `B04`, `B02`, `D03`. Tuy nhiên `H2b` có `3` điểm rò rỉ biên nhỏ trên kiểm toán mù (`A08 #4` vạch đi bộ mờ sát mép đáy, `B02 #7` mũi tên StreetView, `D02 #7` dải sơn xanh-trắng mép đường đua F1).
- **`H3` (Split `T2` prompts — [`h3-split-detections.csv`](h3-split-detections.csv)):**
  - *Tăng phát hiện:* `sidewalk` (`3 → 12`, `+375k px`), `vegetation` (`4 → 12`, `+1.21M px`), `tree` (`114 → 140`), `storefront` (`0 → 2`).
  - *Suy thoái nghiêm trọng:* mất **`-11` hộp `car`** (`-169,484 px`), mất diện tích `building` (`-278,969 px`, sập `D08 -25.7 pp`) và `road` (`-251,122 px`), đồng thời **bùng phát `soil` (+10 hộp, `+1.07M px`) và `mountain` (+4 hộp, `+944k px`)** biến đường đua `D02` (`33.8% → 2.4%`) và cột bảo tàng `B03` (`49.2% → 11.1%`) thành `K_semantic`! Không thể che giấu bằng union vì bản thân việc tách prompt làm hỏng cân bằng softmax từ vựng của GroundingDINO.

### 3.2. Độ nhạy ngưỡng độ tin cậy (`τ ∈ {0.50, 0.70, 0.90}`) & Đối chứng Coverage-Matched

![Figure 5 — Confidence Threshold Sensitivity & Coverage-Matched Parity](figures/fig05_confidence_sensitivity_tau.png)

| Variant @ $\tau$ | `C_pre` (%) | `C_post B3` (%) | `M_add` (%) | `M_guard` (%) | `K_unseg` (%) | XAI Ret. `M_add` (%) |
|---|---:|---:|---:|---:|---:|---:|
| `H4 @ 0.50 / 0.70 / 0.90` | 72.51 / **69.69** / 67.50 | 62.52 / **60.36** / 58.94 | 20.08 / **17.11** / 14.80 | 2.13 / **1.60** / 0.97 | 12.45 / **15.80** / 18.62 | 77.6 / **78.0** / 76.4 |
| `H5 @ 0.50 / 0.70 / 0.90` | 69.73 / **67.29** / 63.96 | 61.35 / **57.98** / 55.93 | 16.99 / **14.51** / 11.18 | 2.06 / **1.69** / 1.29 | 15.29 / **18.11** / 21.83 | 78.4 / **72.4** / 82.3 |
| `H6 @ 0.50 / 0.70 / 0.90` | 68.60 / **65.24** / 61.13 | 60.38 / **57.78** / 54.32 | 15.87 / **12.45** / 8.34 | 0.96 / **0.61** / 0.36 | 17.52 / **21.24** / 25.60 | 83.7 / **85.5** / 88.9 |

**Đối chứng Coverage-Matched tại cùng ngân sách pixel `M_add` của `H4(τ=0.70)` ([`coverage-matched-dense.csv`](coverage-matched-dense.csv)):**
- Để khớp ngân sách pixel `M_add` của `H4(τ=0.70)`, `H5` cần hạ $\tau_{\text{match}} = 0.591$ (trung vị `0.611`, độ tin cậy TB `0.878`, entropy `0.150`), và `H6` cần $\tau_{\text{match}} = 0.511$ (trung vị `0.469`, độ tin cậy TB `0.814`, entropy `0.222`).
- **Kết quả then chốt tại cùng ngân sách bao phủ:** Trên 480 điểm khóa Round 11.1, **`H5` thu hồi được `79.29%` vùng editable (cao hơn cả `H4` `78.78%`) nhưng chỉ rò rỉ `4.80%` geo-sensitive — thấp hơn gần `5.7×` so với `H4` (`27.24%`)!** `H6` đạt `73.67%` thu hồi editable với rò rỉ **`7.05%`** (`3.9×` an toàn hơn `H4`). Điều này bác bỏ hoàn toàn giả thuyết "H4 hơn H5/H6 chỉ vì ngưỡng confidence" — khoảng cách an toàn là **do thiết kế taxonomy ngoài trời vs nội thất**.

### 3.3. Tác động bắt buộc của Stage 2 StreetCLIP P2 XAI & Phân rã `too_small`

![Figure 8 — Stage 2 StreetCLIP XAI Evidence Distribution](figures/fig08_xai_evidence_distribution.png)

Phân tích chi tiết từ [`per-region-xai.csv`](per-region-xai.csv) trên các vùng `M_add` do dense sinh ra:
- **Theo số lượng vùng:** `H4` có `1,078` vùng (`213` vùng hợp lệ `u_b3` + `865` mảnh `< 0.25%` khung hình là `too_small`), `H5` có `931` vùng (`199` hợp lệ + `732` `too_small`), `H6` có `1,006` vùng (`170` hợp lệ + `836` `too_small`).
- **Theo diện tích pixel (đại lượng thực chất quyết định ảnh hưởng sinh ảnh!):**
  - **`H4 M_add`:** **`94.2%` diện tích được chấm điểm XAI đầy đủ** (`6.5%` → Inpaint `R`, `66.9%` → Light-only `L`, **`20.8%` bị XAI bác bỏ về Keep `u > 1`**); chỉ **`5.8%`** diện tích `M_add` (`0.92%` Non-UI) rơi vào `too_small` (mặc định `L` theo luật lõi Stage 2).
  - **`H5 M_add`:** **`93.5%` chấm XAI đầy đủ** (`7.4% R`, `60.7% L`, **`25.4%` bị XAI bác bỏ về Keep**); `6.5%` (`0.87%` Non-UI) là `too_small`.
  - **`H6 M_add`:** **`91.8%` chấm XAI đầy đủ** (`6.7% R`, `70.3% L`, **`14.8%` bị XAI bác bỏ về Keep**); `8.2%` (`0.95%` Non-UI) là `too_small`.
- Trung vị `u_b3` trên vùng `M_add` hợp lệ (`0.044–0.153`) cùng cấu trúc phân bố với vùng Stage 1 gốc (`H2`: trung vị `0.049`, trung bình `0.850`), chứng minh Stage 2 StreetCLIP XAI hoạt động hiệu quả như lớp lọc bằng chứng thứ hai (ví dụ khóa cứng toàn bộ mặt tiền đặc trưng trên `B06`, bụi cây đặc trưng Pakistan trên `D07`, và tòa nhà hậu cảnh Macao trên `D01`).

### 3.4. Phủ bóng đổ (Shadow Coverage Proxy) & Chi phí GPU

![Figure 9 — Shadow Coverage Proxy H0_Guard-H6](figures/fig09_shadow_coverage_h0_h6.png)

![Figure 10 — Marginal Compute Cost vs Coverage Gain](figures/fig10_compute_cost_vs_coverage_gain.png)

- **Shadow-Edge Proxy Editable Coverage (`macro mean` 40 ảnh):** Tăng từ **`27.95%` (`H0_Guard`) → `29.54%` (`H2`, `p_holm=0.049`) → `45.00%` (`H4`, `+15.46 pp` vs H2, `p_holm=0.0003`) / `40.96%` (`H5`, `+11.41 pp`) / `41.39%` (`H6`, `+11.85 pp`)**. Điều này trực tiếp gỡ nút thắt lớn nhất mà Round 11.1 chỉ ra (`50.98%` biên bóng đổ từng bị kẹt trong unsegmented), mở rộng đáng kể miền áp dụng tiềm năng cho các phương pháp relighting/shadow attenuation trong tương lai.
- **Kế toán GPU thực tế trên UIT (`h200node01`, `mig1-18`, xem [`gpu-accounting.csv`](gpu-accounting.csv)):**
  - Tổng 5 job GPU (gồm 3 lần thử smoke thất bại sớm `522222/522223/522224` tổng `178s`, smoke 4 slot thành công `522225` mất `20m34s`, và full 40 slot `522229` mất `57m44s`) = **`1.3544` MIG-18GB device-hours** (~`0.1935` full-H200 eq-hours); Peak VRAM tối đa = **`6.50 GB`** (`H6` OneFormer) << `18 GB`. Bộ test hồi quy CPU (`248 passed, 2 skipped`) và `finalize`/`gallery` dùng `0.0000` GPU-hours.
  - **Ước lượng chi phí biên triển khai cho tập train pool (`1,323` nguồn chính thức theo [`reports/phase4-c2-refresh/README.md`](../phase4-c2-refresh/README.md), và chuẩn hóa theo `1,000` ảnh) trên MIG 18GB:**
    - Giả định đo trực tiếp từ Job `522229`: `H4` `0.53s/ảnh`, `H5` `0.64s/ảnh`, `H6` `1.31s/ảnh`, `H3` `3.11s/ảnh`; StreetCLIP P2 FP32 `0.0892s/forward` (batch 96, bỏ qua control của vùng `too_small` bit-exact).
    - **`H1`:** `~0.40s/ảnh` → **`0.11h / 1,000 ảnh`** (`0.15h / 1,323 nguồn`).
    - **`H2`:** `~0.78s/ảnh` → **`0.22h / 1,000 ảnh`** (`0.29h / 1,323 nguồn`).
    - **`H4`:** `0.53s` (dense) + `7.38s` (82.8 fwd XAI) = `7.92s/ảnh` → **`2.20h / 1,000 ảnh`** (**`2.91h / 1,323 nguồn`**).
    - **`H5`:** `0.64s` (dense) + `5.70s` (64.0 fwd XAI) = `6.35s/ảnh` → **`1.76h / 1,000 ảnh`** (**`2.33h / 1,323 nguồn`**).
    - **`H6`:** `1.31s` (dense) + `5.12s` (57.4 fwd XAI) = `6.43s/ảnh` → **`1.79h / 1,000 ảnh`** (**`2.36h / 1,323 nguồn`**).
    - **80–93% chi phí biên nằm ở bước chấm lại XAI Stage 2**, không phải ở backbone dense (`< 1.31s/ảnh`). Toàn bộ 1,323 nguồn chính thức của `H5` hoặc `H6` chỉ tốn thêm **~2.35 giờ MIG-18GB (~20 phút quy đổi H200 đầy đủ)**.

---

## 4. Kiểm toán trực quan mù 320 điểm (Blinded 1:1) & Đối chiếu 480 điểm Round 11.1

> [!CAUTION]
> **Khai báo minh bạch về bản chất gán nhãn:** Toàn bộ 320 điểm kiểm toán mù mới ([`blinded-audit-annotations.csv`](blinded-audit-annotations.csv), gắn nhãn tường minh `agent_qualitative_visual_annotation_not_human_ground_truth`) và 480 điểm khóa Round 11.1 đều là **gán nhãn định tính trực quan bởi AI agent ở độ phân giải gốc 1:1**, **không phải human ground-truth benchmark và không báo cáo thành mIoU chuẩn**. Tuy nhiên quy trình làm mù được tuân thủ nghiêm ngặt 100%: toàn bộ 40 tờ liên hệ [`blinded_audit/{sid}_blinded.jpg`](blinded_audit/A01_blinded.jpg) (ẩn hoàn toàn tên biến thể, tầng mẫu và xác suất) được đọc và ghi nhãn xong trước khi chạm tới [`blinded-audit-points-meta.csv`](blinded-audit-points-meta.csv).

![Figure 6 — Safety vs Coverage Pareto](figures/fig06_safety_vs_coverage_pareto.png)

### 4.1. Chi tiết từng điểm rò rỉ địa lý nhạy cảm (Blinded 320 điểm)

| Variant | Số điểm mới mở (`K→L/R`) | True Editable (weighted %) | Wall/Grass (pts) | `K_semantic` mở nhầm (pts) | Geo-Sensitive Leak (weighted %, pts) | Bản chất chính xác của các ca rò rỉ |
|---|---:|---:|---:|---:|---:|---|
| **`H1`** | 3 | **100.00%** (3) | 0 | 0 | **0.00%** (0) | Không có rò rỉ |
| **`H2`** | 22 | 96.24% (18) | 1 | 0 | 3.72% (3) | `A08 #4` (vạch đi bộ mờ sát mép), `B02 #7` (mũi tên StreetView), `D02 #7` (viền xanh-trắng đường đua F1) |
| **`H3`** | 49 | 93.03% (44) | 0 | 0 | 6.97% (5) | `A03 #8` (vệt mờ tripod nadir), `A08 #4`, `A09 #3` (cần đèn đường), `B02 #7`, `D04 #2` (cột biển cấm đỗ) |
| **`H4`** | 104 | 80.74% (82) | 13 | 1 | **10.77%** (8) | **6/8 ca là ảnh bảo tàng trong nhà `B03` (`#1–#6`: tủ kính, tranh, bảng chữ bảo tàng ở conf `0.986–0.999`!)**, `B02 #7`, `D01 #2` (vết ghép gương xe) |
| **`H5`** | 94 | 93.30% (76) | 9 | 1 | 3.33% (8) | **0 ca nội thất `B03`!** Nhưng rò **4 cột đèn/cột điện mảnh** (`A02 #1`, `C01 #3`, `C05 #5`, `D01 #3`) + `C10 #6` (nóc xe tuk-tuk) do co vuông `384×384` + `A08 #4`, `B02 #7`, `D02 #7` |
| **`H6`** | 83 | **97.85%** (76) | 3 | **0** | **0.83%** (4) | **0 ca nội thất `B03`, 0 mở nhầm `K_semantic`, chặn được 3/4 cột mảnh mà H5 bỏ lọt!** Chỉ còn `D01 #3` (cột đèn trước nhà trắng), `A08 #4`, `B02 #7`, `D02 #7` (3/4 ca kế thừa từ `H2`!) |

- **Điểm mạnh của `M_guard` ở `H4` trên ảnh ngoài trời:** Trong kiểm toán mù, `H4` khóa thêm `4` điểm đang mở của `H0_Guard`, trong đó **`3/4` là đối tượng bảo vệ thật** (biển quảng cáo, xe, người); trên `B06` (`M_guard = 9.6%`) và `C08` (`M_guard = 7.3%`), `H4` tự động khóa biển hiệu `PUB RESTO`, biển tròn treo tường, biển quảng cáo số trên `C03` và du khách bị Stage 1 bỏ sót.
- **Đối chiếu 480 điểm khóa Round 11.1 ([`r11-1-480pt-summary.csv`](r11-1-480pt-summary.csv)):**
  - `H4`: thu hồi `60.20%` editable, rò **`27.24%`** (`19` điểm — trong đó **`9/19` là nội thất `B03`**!).
  - `H5`: thu hồi **`60.78%`** editable, rò **`4.69%`** (`11` điểm — `0` ca `B03`, chủ yếu `other_ambiguous` / góc khuất nhỏ).
  - `H6`: thu hồi `51.87%` editable, rò `9.62%` (`16` điểm — `0` ca `B03`, gồm `4` điểm `vehicle_person` trên `C10`/`D05` do `H6` có `M_guard = 0.61%` yếu hơn `H5` `1.69%`!).

---

## 5. Đánh giá trực quan 19 Highlight Slots & Ảnh minh họa tiêu biểu

Bảng tổng hợp đủ **19 highlight slots** (toàn bộ 40/40 ảnh có bảng chẩn đoán tại [`boards/`](boards/) và nhận xét chi tiết tại [`visual-review.csv`](visual-review.csv)):

| Slot | Điều kiện & Quốc gia | `H0_Guard` | `H1` | `H2` | `H3` | `H4` | `H5` | `H6` | Điểm nhấn trực quan & an toàn chính |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`A03`** | A, Greenland | 31.9 | 31.9 | 31.9 | 41.4 | 32.0 | 32.2 | 32.0 | `H2a` tách 50.8k px nền đường; `H4–H6` bảo vệ tuyệt đối vách đá & ống thủy điện (`H4` khóa ống bằng `M_guard`); `H3` mở nhầm vết mờ nadir |
| **`A07`** | A, Jersey | 55.4 | 58.3 | 58.6 | 56.3 | 63.2 | 62.5 | 61.8 | `H1 +2.9pp`, `H4–H6` cứu phố ven cảng sạch, giữ nguyên dàn xe máy, biển tốc độ `10` và cột đèn |
| **`A10`** | A, Mongolia | 27.9 | 27.9 | 27.9 | 27.9 | 28.2 | 28.1 | 28.1 | Thảo nguyên/đồi khô: `H4–H6` bảo toàn 100% địa hình tự nhiên (`K_semantic`/`unknown_keep`) |
| **`B02`** | B, Palestine | 22.2 | **50.4** | **55.1** | 55.3 | 56.7 | 57.1 | 59.6 | Chiến thắng lớn của `H1` (`+28.2pp`) + `H2b` (giảm CC vạch `3,834→2,168`); dàn xe đậu được bảo vệ nguyên vẹn |
| **`B03`** | B, China *(Indoor)* | 49.2 | 49.2 | 49.2 | **11.1** | **90.4** | **49.2** | **49.2** | **Ca stress-test quyết định:** `H4` sập an toàn (mở tủ kính/bảng chữ bảo tàng); `H5/H6` khóa 100%; `H3` gán nhầm cột đá thành núi |
| **`B06`** | B, Reunion | 16.1 | 16.1 | 16.1 | 18.9 | **68.3** | **69.9** | **79.5** | Cứu toàn bộ mặt tiền nhà gỗ bị GDINO bỏ sót; `M_guard` khóa biển `PUB RESTO` & `TELESPORT`; XAI khóa ban công đặc trưng |
| **`B07`** | B, Andorra | 25.8 | 25.8 | 26.1 | 34.6 | **76.8** | **70.0** | **63.0** | Cứu toàn bộ khách sạn & vỉa hè trái; `H4` `M_guard` khóa bảng `HOTEL ORO` & vạch đi bộ; XAI khóa chân tường đá |
| **`B08`** | B, Slovenia | 10.3 | 10.3 | 10.8 | 10.7 | **46.1** | **64.4** | **69.0** | Cứu tán rừng thông bị GDINO bỏ sót hoàn toàn; XAI lọc khóa các ô rừng có độ đặc trưng địa lý cao |
| **`B09`** | B, Aland | 62.8 | 62.8 | 63.7 | 60.7 | 68.7 | 67.5 | 66.3 | `H2b` cắt CC vạch `1,182→346`; `H4–H6` cứu cây ven hồ, giữ an toàn mặt nước hồ & vạch đứt trắng |
| **`C01`** | C, Curacao | 58.4 | 58.4 | **71.6** | 71.8 | 75.1 | 74.0 | 73.1 | `H2b` mở thêm `+13.2pp` nhờ gỡ đốm mặt đường; `H5` lọt cột đèn mảnh (`384²`), `H6` (`640×1484`) giữ sạch |
| **`C03`** | C, Lebanon | 31.9 | **58.1** | **60.7** | 59.1 | 63.3 | 64.5 | 63.7 | `H1 +26.2pp` cứu chung cư Beirut; `H2b` giảm CC `4,704→2,670`; `M_guard` khóa màn hình billboard quảng cáo |
| **`C08`** | C, Egypt | 42.4 | 42.4 | 42.4 | 43.0 | 45.0 | 43.3 | 44.0 | **Giza Sphinx & đám đông du khách:** `H4–H6` giữ khóa 100% tượng Nhân sư & du khách (`H4` `M_guard` bảo vệ thêm `+7.3%`) |
| **`C10`** | C, Laos | 46.7 | 46.7 | 46.7 | 53.6 | 55.9 | 58.1 | 57.2 | Cứu mặt kính tòa nhà & cây; bảo vệ xe buýt xanh; `H5` lọt khung nóc tuk-tuk, `H6` có vài điểm xe/người ở Round 11.1 |
| **`D01`** | D, Macao | 51.5 | 51.5 | 51.5 | 69.0 | **82.4** | **83.7** | **72.8** | **Hiệp đồng `H2a` + Dense:** `H2a` tách 165.4k px nhựa đường `T1` (giữ vạch trắng), giúp `H4–H6` mở sạch lòng đường & vỉa hè, XAI khóa chung cư xa |
| **`D02`** | D, UAE | 33.7 | 33.7 | 33.8 | **2.4** | 35.8 | 33.9 | 33.8 | `H3` sập còn `2.4%` (gán nhầm đường đua F1 thành `soil`); `H5` dùng `M_guard` khóa cầu khách sạn cong; `H2b` hơi hở viền sơn xanh-trắng |
| **`D05`** | D, Vietnam | 51.9 | 51.9 | 52.4 | 57.7 | 63.0 | 62.1 | 61.2 | Phố đông xe máy: mở thêm lòng đường & tán cây, bảo toàn người đi xe máy và vùng làm mờ riêng tư StreetView |
| **`D07`** | D, Pakistan | 42.6 | 42.6 | 42.6 | 42.8 | 43.8 | 44.6 | 43.1 | Pháo đài đá cổ & nghĩa trang: giữ khóa tuyệt đối toàn bộ pháo đài và mộ đá; Stage 2 XAI tự động bác bỏ bụi cây tiền cảnh |
| **`D08`** | D, Uruguay | 80.7 | 80.7 | 80.7 | **55.0** | 84.6 | 85.5 | 86.5 | `H3` đánh rơi toàn bộ tòa nhà tân cổ điển phải (`-25.7pp`); `H4–H6` bổ sung sạch dải vỉa hè còn thiếu |
| **`D09`** | D, Guam | 56.5 | 56.5 | 59.9 | 55.6 | 66.6 | 64.4 | 64.1 | `H2a` tách 34.1k px đường `T1` (`+3.4pp`), `H4–H6` mở sạch lối vào tòa nhà văn phòng & bảo vệ xe đậu |

### Ảnh minh họa thành công và thất bại tiêu biểu

#### Ca thành công nổi bật — `B06` (Reunion) & `D01` (Macao) (Board + Native 1:1 Crop)

![B06 Diagnostic Board](highlights/B06_board.jpg)
![B06 Native 1:1 Crop](highlights/B06_crop_1to1.jpg)

![D01 Diagnostic Board](highlights/D01_board.jpg)
![D01 Native 1:1 Crop](highlights/D01_crop_1to1.jpg)

#### Ca thất bại / đối chứng an toàn quan trọng — `B03` (Indoor Museum: H4 rò rỉ vs H5/H6 chặn 100%) & `D02` / `D08` (H3 sụp đổ)

![B03 Indoor Safety Stress Test Board](highlights/B03_board.jpg)

![D02 H3 Failure Board](highlights/D02_board.jpg)

![D08 H3 Regression Board](highlights/D08_board.jpg)

#### Ca bảo toàn di tích / đám đông — `C08` (Giza Sphinx) & `D07` (Pakistan Fortress)

![C08 Giza Sphinx Safety Board](highlights/C08_board.jpg)

![D07 Pakistan Fortress XAI Rejection Board](highlights/D07_board.jpg)

---

## 6. Trả lời trực tiếp 12 câu hỏi nghiên cứu (`Q1–Q12`)

- **Q1. `U_extra` (`E0`) có ảnh hưởng đáng kể tới baseline không?**
  Không làm thay đổi `C_post B3` ở cả 40/40 ảnh (`44.54% → 44.54%`, $\Delta = 0.0000\text{ pp}$). `U_extra` chiếm đúng `10,843 px` (`1.14%` non-UI cũ) cho nút `GUESS` và bản quyền Google, loại sạch 22 điểm UI lọt lưới cũ mà không làm sai lệch bất kỳ so sánh `B3` nào.
- **Q2. `H1` (compound-label correction) đóng góp bao nhiêu và có an toàn tuyệt đối không?**
  Đóng góp **`+1.51 pp`** Post-XAI B3 (`+1.74 pp` Pre-XAI, `4 thắng / 36 hòa / 0 thua`), tập trung lớn trên `B02 (+28.2 pp)` và `C03 (+26.2 pp)`. Đạt **0.00% rò rỉ** trên cả kiểm toán mù 320 điểm lẫn 480 điểm Round 11.1, giữ `100%` `T1` và `PV`, chi phí CPU gần 0.
- **Q3. `H2` (`H2a` + `H2b`) giải quyết polka-dot và đường `T1` chưa trim tốt tới mức nào?**
  `H2 − H1 = +1.12 pp` Post-XAI (`31 thắng / 9 hòa / 0 thua`, `p_holm = 0.0003`, LOSO `[+0.81, +1.15]`), cắt giảm **50.1%** CC vạch đường (`39,895 → 19,923`) và `37.2%` diện tích `T1` giãn nở. `H2a` tách sạch `419,215 px` nhựa đường thô trên 5 ảnh (`A03, A04, A08, D01, D09`) về unsegmented mà vẫn giữ nguyên `32,605 px` sơn trắng/vàng thật. Hạn chế duy nhất là `3` ca hở nhỏ (`3.72%` weighted leak) tại vạch mờ mép đáy `A08`, mũi tên StreetView `B02` và viền sơn xanh-trắng `D02`.
- **Q4. `H3` (tách prompt `T2` GroundingDINO) có cải thiện recall không?**
  **Không — kết quả âm tính rõ ràng (`H3 − H2 = -1.77 pp`, `22 thắng / 17 thua`, `p = 0.328`).** Dù tăng số hộp `sidewalk/vegetation/tree`, việc tách prompt làm mất `-11` hộp `car`, gây sụp đổ nặng trên `D02 (-31.4 pp)`, `B03 (-38.1 pp)`, `D08 (-25.7 pp)` và làm tụt `paired_shade_editable` từ `67.0% → 37.3%`.
- **Q5. Dense fallback (`H4–H6`) tăng diện tích chỉnh sửa thực tế SAU Stage 2 XAI bao nhiêu?**
  Tăng rất mạnh và có ý nghĩa thống kê cao trên `39/40` ảnh: **`H4 = 60.36% (+13.19 pp vs H2, +15.82 pp vs H0_Guard)`**, **`H5 = 57.98% (+10.81 pp vs H2)`**, **`H6 = 57.78% (+10.60 pp vs H2)`**, cả ba đều đạt **`p_holm = 0.0003`**, giữ nguyên chiều dương kể cả khi loại `{B06, B07, B08}` hay `{B02, C03}`.
- **Q6. Stage 2 StreetCLIP XAI phản ứng thế nào với các vùng mới `M_add`? Có bị "mở ồ ạt" không?**
  Không hề mở ồ ạt: **`91.8–94.2%` diện tích pixel `M_add` đều trải qua chấm XAI đầy đủ (4–8 control)**; Stage 2 B3 chủ động khóa lại `20.8%` (`H4`), `25.4%` (`H5`) và `14.8%` (`H6`) diện tích `M_add` có `u > 1` (ví dụ `B06`, `D01`, `D07`, `B08`). Tỷ lệ giữ lại (XAI retention) đạt `78.0% / 72.4% / 85.5%`. Cần lưu ý một điểm tinh tế: các mảnh `too_small` (`< 0.25%` ảnh) chiếm ~80% số lượng mảnh nhưng chỉ **`5.8–8.2%`** diện tích `M_add` (`0.87–0.95%` Non-UI), và theo luật lõi Stage 2 hiện tại mặc định nhận `light_only` không qua control.
- **Q7. So sánh `H4` (Mapillary Vistas) vs `H5` (Mask2Former ADE20K) vs `H6` (OneFormer ADE20K)?**
  `H4` phủ cao nhất (+2.4–2.6 pp so với `H5/H6`, chưa đạt ý nghĩa sau Holm `p_holm = 0.186–0.198`) nhưng **thất bại nghiêm trọng về an toàn trên cảnh nội thất (`B03`: 49.2% → 90.4%)** và vướng giấy phép `other` (Mapillary Vistas). **`H5` và `H6` (ADE20K) chặn 100% rò rỉ nội thất `B03`**, cùng đạt ~58% độ phủ (`H6 − H5 = -0.20 pp`, `p = 0.7404`). Trong cặp ADE20K: **`H6` vượt trội ở kiểm toán mù (rò `0.83%` vs `3.33%`, chính xác `97.85%` vs `93.30%`, giấy phép MIT, giữ độ phân giải `640×1484` tránh mất cột đèn mảnh)**, còn **`H5` vượt trội ở `M_guard` (`1.69%` vs `0.61%`) và rò rỉ Round 11.1 (`4.69%` vs `9.62%`)**.
- **Q8. Ngưỡng tin cậy $\tau \in \{0.50, 0.70, 0.90\}$ và đối chứng Coverage-Matched cho thấy điều gì?**
  Độ phủ giảm mượt và đơn điệu khi tăng $\tau$ (`H4: 62.5→60.4→58.9%`, `H5: 61.4→58.0→55.9%`, `H6: 60.4→57.8→54.3%`). Ở cùng ngân sách pixel `M_add` của `H4(0.70)`, `H5` đạt độ thu hồi editable cao hơn (`79.3%` vs `78.8%`) với rò rỉ Round 11.1 thấp hơn **`5.7×`** (`4.80%` vs `27.24%`), chứng minh ưu thế an toàn của ADE20K là bản chất taxonomy chứ không phải do chọn $\tau$.
- **Q9. `M_guard` (strictest-wins protection từ dense) có thực sự giúp ích không?**
  Có! Dù chỉ chiếm `0.61–1.69%` Non-UI (chỉ `0.01–0.22%` lấn vào Stage 1 editable), `M_guard` tự động khóa chính xác nhiều đối tượng địa lý quan trọng mà GroundingDINO bỏ sót: biển hiệu `PUB RESTO` & `TELESPORT` (`B06`), `HOTEL ORO` (`B07`), billboard số (`C03`), ống thủy điện (`A03`), cầu cong khách sạn (`D02`), dàn xe máy (`D01`) và du khách (`C08`). Đây cũng là lý do `H5` (`M_guard = 1.69%`) rò ít điểm xe/người hơn `H6` (`M_guard = 0.61%`) trên tập 480 điểm Round 11.1.
- **Q10. Độ phủ bóng đổ (Shadow-Edge Proxy) cải thiện thế nào?**
  Tăng mạnh và có ý nghĩa thống kê ở cả 3 nhánh dense: từ **`27.95%` (`H0_Guard`) → `45.00%` (`H4`) / `40.96%` (`H5`) / `41.39%` (`H6`)** (`+11.4` đến `+15.5 pp` so với `H2`, `p_holm = 0.0003`), cải thiện đồng đều trên cả 4 điều kiện A/B/C/D (mạnh nhất ở Cond B: `20.0% → 40.0–46.2%`).
- **Q11. Chi phí GPU biên có chấp nhận được ở quy mô train pool không?**
  Hoàn toàn chấp nhận được: trên MIG 18GB (`peak VRAM ≤ 6.50 GB`), toàn bộ 1,323 nguồn chính thức chỉ tốn thêm **`~2.33–2.36` MIG-18GB giờ (~0.34 giờ H200 đầy đủ)** cho `H5` hoặc `H6`, trong đó backbone dense chỉ tốn `0.64–1.31s/ảnh` (tổng 14–29 phút cho 1,323 ảnh) và phần còn lại là Stage 2 StreetCLIP XAI cho vùng mới.
- **Q12. Khuyến nghị Go / No-Go cho bước tiếp theo?**
  Xem Mục 7 bên dưới: **GO có điều kiện cho `H1 + H2` (tinh chỉnh biên `H2b`) + `H6` (OneFormer ADE20K, MIT) hoặc `H5` (Mask2Former ADE20K)** để bước sang pilot kiểm chứng chất lượng ảnh sinh Stage 3 & downstream; **NO-GO cho `H3`** và **NO-GO cho `H4` chưa có bộ lọc Indoor/Covered-Scene**.

---

## 7. Hạn chế trung thực & Khuyến nghị Go / No-Go

### Hạn chế cần ghi nhận rõ
1. **Không có human ground-truth segmentation:** Cả bộ kiểm toán mù 320 điểm lẫn 480 điểm Round 11.1 đều do AI agent gán nhãn trực quan 1:1; kết quả là bằng chứng kiểm toán định tính có hệ thống, không thay thế human benchmark hay mIoU chuẩn.
2. **Chênh lệch độ phân giải đầu vào chính thức `H5` (`384×384`) vs `H6` (`640×1484`):** Đã tuân thủ trung thành `preprocessor_config.json` chính thức của từng checkpoint, nên so sánh `H6 − H5` bao hàm cả khác biệt độ phân giải.
3. **Chưa đánh giá ảnh sinh Stage 3 hay hiệu quả classifier downstream:** Round 11.2 mới chứng minh tăng diện tích chỉnh sửa hợp lệ sau XAI Stage 2 (`+13.2–13.4 pp`) và độ an toàn mặt nạ; tác động thực tế lên LPIPS, DINOv3, độ tự nhiên thời tiết và độ chính xác định vị địa lý cần kiểm chứng riêng ở vòng pilot Stage 3.
4. **Mảnh `too_small` dense (`5.8–8.2%` diện tích `M_add`):** Các mảnh rất nhỏ (`64–2,542 px`) hiện nhận mặc định `light_only` theo luật lõi Stage 2. Nếu tích hợp vào core sau này, nên đặt ngưỡng diện tích tối thiểu `min_new_cc_pixels` của dense fallback bằng đúng `tiny_fraction` (`~2,542 px`) hoặc ép các mảnh dưới `tiny_fraction` giữ `Keep` để 100% pixel mở mới đều có điểm XAI kiểm định.

### Bảng quyết định Go / No-Go đề xuất (dừng để người dùng review)

| Thành phần | Quyết định | Lý do ngắn gọn |
|---|---|---|
| **`E0` (`U_extra` guard)** | **GO (Khuyến nghị)** | Bịt sạch nút `GUESS` + bản quyền Google (`10,843 px`), `0.00 pp` nhiễu `B3`. |
| **`H1` (Compound-label)** | **GO (Khuyến nghị)** | `+1.51 pp` không rủi ro (`0` rò rỉ, `0` thua, ~0 chi phí). |
| **`H2` (`H2a` + `H2b`)** | **GO có điều kiện** | `+1.12 pp` (`p_holm=0.0003`), giảm 50% polka-dot & giải phóng `419k px` đường `T1` thô; cần giữ ngưỡng màu/kích thước chặt cho vạch sơn sáng màu mép đường (`A08`, `D02`). |
| **`H3` (Split GDINO prompts)** | **NO-GO (Loại bỏ)** | Giảm `-1.77 pp`, mất 11 xe, sập `D02/B03/D08`, tốn `3.11s/ảnh` vô ích. |
| **`H4` (Mapillary Vistas)** | **NO-GO (khi chưa có Indoor Guard & vướng license)** | Rò rỉ nội thất nghiêm trọng (`B03: 49.2%→90.4%`, `27.24%` R11.1 leak) và license `other` phi thương mại. |
| **`H6` (OneFormer ADE20K, MIT) / `H5` (M2F ADE20K)** | **CONDITIONAL GO — Ứng viên chính cho bước Pilot Stage 3** | **Ưu tiên `H6` (MIT license, rò mù `0.83%`, XAI ret `85.5%`, giữ nét cột đèn `640×1484`, 0 rò nội thất)**, có thể cân nhắc tăng cường `M_guard` (học từ `H5`, hoặc nâng ngưỡng lọc `min_new_cc_pixels` lên `tiny_fraction`) rồi chạy thử pilot sinh ảnh Stage 3 trên 40 slot khóa trước khi bàn tích hợp core. |

---

## 8. Chỉ mục tệp xuất bản (`reports/phase5-refinement-round11-2/`)

- **Báo cáo & Gallery:** [`README.md`](README.md), [`index.html`](index.html), [`reproducibility.json`](reproducibility.json)
- **Bảng dữ liệu định lượng (CSV):**
  - [`per-slot-metrics.csv`](per-slot-metrics.csv) (`320` dòng = `40` slot × `8` biến thể chính)
  - [`summary-metrics.csv`](summary-metrics.csv), [`paired-comparisons.csv`](paired-comparisons.csv)
  - [`tau-sensitivity-metrics.csv`](tau-sensitivity-metrics.csv) (`H2a_only`, `H2b_only`, `H4/H5/H6 @ τ ∈ {0.50, 0.70, 0.90}`)
  - [`coverage-matched-dense.csv`](coverage-matched-dense.csv), [`per-class-coverage.csv`](per-class-coverage.csv), [`per-region-xai.csv`](per-region-xai.csv)
  - [`h2-marking-diagnostics.csv`](h2-marking-diagnostics.csv), [`h3-split-detections.csv`](h3-split-detections.csv)
  - [`blinded-audit-points-meta.csv`](blinded-audit-points-meta.csv), [`blinded-audit-annotations.csv`](blinded-audit-annotations.csv), [`blinded-audit-summary.csv`](blinded-audit-summary.csv)
  - [`r11-1-480pt-agreement.csv`](r11-1-480pt-agreement.csv), [`r11-1-480pt-summary.csv`](r11-1-480pt-summary.csv)
  - [`taxonomy-mapping.csv`](taxonomy-mapping.csv) (`215` lớp), [`visual-review.csv`](visual-review.csv) (`40` slot), [`gpu-accounting.csv`](gpu-accounting.csv)
- **Hình ảnh:** `figures/fig01..fig10.png` (10 biểu đồ khoa học), `boards/{sid}_board.jpg` (40 bảng 2×4), `highlights/{sid}_{board,crop_1to1}.jpg` (19 highlight slots), `blinded_audit/{sid}_blinded.jpg` (40 tờ kiểm toán mù), `viz/{sid}/*.jpg` (21 lớp overlay cho gallery tương tác).
