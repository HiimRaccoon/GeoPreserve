# GeoCERA — Phase 5 Generation Refinement Round 11.7
# Integrated Stage 1 Segmentation & Geographic Protection: Historical Metric Correction, Module Integration, Remaining Failure Refinement và Downstream Stability Audit

**Trạng thái hoàn tất:** **`CONDITIONAL`** *(Hoàn tất 100% kỹ thuật, thực nghiệm GPU 40/40 slot, kiểm toán mù độc lập 800 điểm + 120 thành phần + 160 điểm pass-2 và đối chiếu trực quan 40/40 ảnh; **CHƯA production-ready**, sẵn sàng đóng băng ứng viên `I6` để kiểm chứng tổng quát hóa độc lập trên tập ảnh mới ở Round 11.8).*

- **Nhánh:** `geocera/phases-1-3`
- **Parent commit (Round 11.6):** `2f991465f8508ab05c54dd0f65b28967f84b22c4` (Round 11.5: `579ad31a96383f2f77b0b4145a304115d85c3d9c`)
- **Phạm vi dữ liệu:** Đúng **40 slot B3 đã khóa** (`A01–D10`, 40 ảnh nguồn độc nhất, phân giải native `1536×662`); **0** ảnh từ tập held-out 48 ảnh, **0** lượt sinh diffusion SD1.5/ControlNet mới, **0** thay đổi core pipeline hay Phase 6.
- **Ứng viên chính đề xuất đóng băng cho Round 11.8:** **`I6`** (`M4 + Wide/Low-Sat/Faded Paint + Navigation UI U_nav + Thin-B0 [Post-XAI] + Scene Eligibility S3`, **không bật OCR mặc định**).
- **Ứng viên dự phòng bảo thủ (Conservative Fallback):** **`I1`** (Round 11.6 `M4`, độ phân mảnh thấp nhất `1,372 CC`, FPR thấp nhất `43.6%`).
- **Interactive Gallery (offline, zero-CDN, native 1:1 zoom/pan, slider, 40/40 giải thích tiếng Việt):** [`index.html`](index.html)
- **Hồ sơ hiệu đính pháp y Round 11.6:** [`errata-round11-6/README.md`](errata-round11-6/README.md)
- **Chẩn đoán ổn định Stage 2 XAI (`C05`, `D06`, `B09`):** [`xai-diagnostics/README.md`](xai-diagnostics/README.md)

---

## 1. Executive Summary

Round 11.7 giải quyết đồng thời bốn nút thắt khoa học còn tồn đọng sau các vòng thực nghiệm Stage 1 (`Round 11.2–11.6`):

1. **Hiệu đính pháp y đánh giá lịch sử Round 11.6 (Experiment A):** Tách bạch tuyệt đối hai tầng đánh giá — **Stage 1 Protection (`P`)** và **Final Stage 2 Permission (`K/L/R`)** — và phát hiện **1 hồi quy gián tiếp `KEEP → INPAINT`** bị bỏ sót trước đây tại `B09#4 (708, 343)` (vạch đứt xa ở chân trời Åland, bị hợp nhất topo từ mảnh `too_small` vào `d_s4_road_000`). Đồng thời xác định rõ vì sao **HT-weighted recall All-40 giảm −21.77 pp (`86.03% → 64.26%`)** trong khi **unweighted recall tăng +2.44 pp (`80.49% → 82.93%`)**: riêng `A08` (Costa Rica) chiếm **53.93% (`92,721 px`)** tổng trọng số dương All-40 (và nếu bỏ `A08` làm chẩn đoán phụ, HT-recall tăng **`+6.11 pp`** từ `80.52% → 86.63%`).
2. **Tích hợp đầy đủ các module bảo vệ địa lý Stage 1 trên 12 biến thể (`I0–I7, I1-T, I1-N, I1-O, I4-P` = 480 lượt đánh giá) cùng đối chứng `B_original`:**
   - **Ứng viên chính `I6`** đạt **Editable Coverage `E(Ω\U0) = 59.64%` (`+2.66 pp` vs `I0`, `p_holm = 0.0006`; `+15.10 pp` vs `B_original`)**, **Road Editable = `79.80%` (`+15.37 pp`, `p_holm = 0.0006`)**, giảm phân mảnh đường **−48.3%** (`Road Keep CC: 2,939 → 1,519`, `p_holm = 0.0006`), với **0 vi phạm bất biến (`480/480` PASS)**.
   - **Phục hồi vạch sơn rộng, độ bão hòa thấp và mờ (Experiment D):** Trên tập kiểm toán lịch sử 836 điểm, `I6` nâng Stage 1 unweighted recall lên **`85.37%`**, HT-ratio recall từ `64.26%` (`M4`) lên **`77.45%` (`+13.19 pp`)**, và Final `KEEP` recall lên **`93.90%` (`77/82`)** — đặc biệt phục hồi thành công làn xe đạp xanh lá `A08#10 (LIGHT → KEEP)` và bảo vệ liền mạch dải sơn xanh ngọc đường đua Yas Marina (`D02`, `4,021 px`). Trên tập kiểm toán mù độc lập mới 800 điểm, `I6` nâng Final `KEEP` recall vạch đường từ **`48.15%` (`M4`) lên `94.44%` (`51/54`)** (với đánh đổi minh bạch: FPR trên nền lịch sử tăng nhẹ từ `43.6%` lên `47.5%`, vẫn thấp hơn `I0` là `64.1%` tới `-16.6 pp`, và còn báo động giả nắng gắt trên `B10` và `D06`).
   - **Mở rộng UI điều hướng (`U_nav`, Experiment E):** Khóa `28,875 px` trên `15/40` ảnh (`25,823 px` vốn đã `KEEP`, `3,052 px` khóa mới), đạt **0/42 (`0%`)** lỗi nhầm mũi tên mặt đường vật lý thành UI, độ chính xác thành phần `12/18 (66.7%)`, nhưng trung thực ghi nhận **0 px** phát hiện được dấu `X` bán trong suốt (`C06#5/#6`, `D03#18`).
   - **Cấu trúc mảnh trên trời (`Thin-B0`, Experiment F):** Nâng recall dây điện mảnh trên kiểm toán mới từ **`61.29%` lên `96.77%` (`30/31`, `+35.5 pp`)** chỉ với **`-0.04 pp E`** và **`+0.05 CPU-h`** cho 1,323 ảnh, đồng thời giữ `0 px` báo động giả trên biên núi/tượng (`A03`, `C04`, `C08`).
   - **OCR ngoài đường (`OCR3`, Experiment G):** Phản chứng mạnh mẽ việc bật mặc định — `PP-OCRv5` CPU warm tốn **`29.12 s/ảnh` (`10.70 CPU-h` cho 1,323 ảnh, làm tổng CPU tăng `11.5×` từ `1.02` lên `11.76 CPU-h`)**, vẫn để lọt `16,217 px` trên `C06`, làm tăng mạnh FP trên tường nhà (`35% → 70%`) và cây cối (`61% → 89%`), và **không tăng thêm điểm recall vạch đường nào**. Do đó `OCR3` được phân loại **OPTIONAL**, không nằm trong `I6`.
   - **Scene Eligibility `S3` (Experiment H):** Khắc phục triệt để `B04` (`caution / partially_covered_outdoor` thay vì loại oan `ineligible` như `S1`), giữ nguyên `B03 = ineligible/indoor`, `B08 = eligible/open_outdoor`, `C06 = eligible/open_outdoor`, `D02 = eligible/underpass` cho Night (`D`), với **bit-exact pixel parity 40/40** giữa `I6` và `I4`.
3. **Bằng chứng kiến trúc về vị trí đặt Guard (`I4` Post-XAI vs `I4-P` Pre-XAI, Experiment J):** Đặt `U_nav` + `Thin-B0` vào **trước Stage 2 (`I4-P`)** làm chẻ vùng Stage 2 tăng `2.42×` (`36 → 87` splits), số vùng đổi control tăng `1.89×` (`76 → 144`) và **số lần lật permission Stage 2 tăng vọt `2.75×` (`12 → 33`)** mà **không tăng thêm 1 điểm recall nào**. Do đó, mọi guard cộng thêm **BẮT BUỘC đặt hậu-XAI (`Post-XAI`)**.
4. **Phân rã thực nghiệm độ nhạy Stage 2 XAI bằng Controlled Frozen-Control Replay (`C05`, `D06`, `B09`):** Chứng minh sự lật ở `C05` (`I1`, `Δu = +1.102`) gồm **69.5% do đổi hình học vùng** (`+0.766`) và **30.5% do đổi bộ 32 control** (`+0.336`); còn ở `D06` (`IoU = 0.883`, diện tích chỉ tăng `+2.6%`, `Δu = -1.250`), hình học kéo điểm xuống sát vách `1.068 (KEEP)` (**70.7%**) và chính bộ control mới đẩy vượt ngưỡng `τ_keep = 1.0` xuống `0.701 (LIGHT)` (**29.3%**). Trong khi đó, `I2/I6` đảo ngược ngoạn mục cú tụt `−14.8 pp` của `I1` trên `C05` lên **`+11.1 pp` vs `I0` (`+25.9 pp` vs `I1`)**.

---

## 2. Research Motivation

Chuỗi nghiên cứu Stage 1 của GeoCERA đi qua bốn chặng liên tiếp:
- **Round 11.0–11.1:** Phát hiện 33.84% diện tích non-UI bị khóa bởi unsegmented background và nhận diện tình trạng phân mảnh mặt đường (`polka-dot`) do GroundingDINO + SAM2 nhận nhầm sỏi, nắng và vết nhựa thành `"road marking"`.
- **Round 11.2–11.4:** Xây dựng kiến trúc lai `S4_cons` (GroundingDINO + SAM2 + `H1` + OneFormer Swin-L ADE20K + Conservative Missing-Evidence + 32 area-matched controls + Post-XAI Guard `G3`), nâng editable lên `~57%` (`V4 / I0`) nhưng vẫn còn rỗ mặt đường (`2,939 Road Keep CC`).
- **Round 11.5–11.6:** Phát triển rời rạc các module `Thin-B0`, `PP-OCRv5`, `D3 Scene Eligibility` (R11.5) và bộ lọc vạch sơn đa đặc trưng `M4` (R11.6). Tuy nhiên, đánh giá sau Round 11.6 chỉ ra 6 lỗ hổng cần xử lý trước khi dám chuyển sang kiểm chứng độc lập trên tập ảnh mới: (1) chưa tách bạch Stage 1 protection với Final Stage 2 permission (bỏ sót `B09#4` và `C09`); (2) chưa phân tích trọng số HT và độ ảnh hưởng cực trị của `A08`; (3) `M4` còn làm lộ vạch rộng `A08`, sơn màu độ bão hòa thấp và vạch mờ; (4) `Thin-B0`, `U_nav`, `OCR` và `D3` chưa bao giờ được tích hợp chung với `M4` và đo tương tác/xung đột; (5) chưa có quy trình đánh giá mù hai lượt độc lập (R11.6 từng báo `κ = 1.000` cùng phiên); và (6) chưa giải phẫu định lượng nguyên nhân lật Stage 2 mạnh tại `C05` và `D06`.

Round 11.7 được thiết kế để giải quyết triệt để cả 6 khoảng trống này trong một khung thực nghiệm thống nhất, có kiểm soát và có thể tái lập 100%.

---

## 3. Scope and Frozen Components

Toàn bộ các bất biến kiến trúc và giới hạn phạm vi được khóa cứng và xác minh tự động trong quá trình chạy:

| Thành phần | Trạng thái trong Round 11.7 | Xác minh |
|---|---|---|
| Core pipeline (`src/geocera/` ngoài `experimental/`), `configs/base.json`, `configs/r42.json`, 4 tài liệu dự án chính | **Đóng băng tuyệt đối — KHÔNG SỬA** | Kiểm tra `git diff` trước commit |
| 40 slot B3 (`A01–D10`, 40 ảnh nguồn độc nhất `1536×662`) | **Đóng băng tuyệt đối** | [`locked-slots.csv`](locked-slots.csv) |
| Stage 2 XAI (StreetCLIP P2 letterbox, 32 area-matched controls, CRN stream `area-control-r11-3-1-stability`, `τ_keep=1.0`, `τ_light=0.5`, batch 128, FP32 deterministic) | **Đóng băng tuyệt đối** | `I0 = 40/40`, `I1 = 40/40` bit-exact parity |
| Stage 3 Generation (R4.2 Bounded Adaptive Strength, SD1.5 + ControlNet Depth) | **KHÔNG CHẠY SINH ẢNH MỚI** | `0` lượt SD1.5/ControlNet |
| Model Checkpoints | Chỉ tái sử dụng GroundingDINO, SAM2, OneFormer Swin-L ADE20K, StreetCLIP P2, PP-OCRv5 (`SHA 22a33e0b...`) | `0` checkpoint mới |
| Artifact CSV/mask lịch sử Round 1–11.6 | **KHÔNG GHI ĐÈ** (chỉ append mục Errata vào cuối `reports/phase5-refinement-round11-6/README.md`) | Kiểm tra `git diff` |
| Dữ liệu/code/Slurm jobs Phase 6 (`487699`, `487763`) & tập held-out 48 ảnh | **KHÔNG CAN THIỆP / KHÔNG TRUY CẬP** | Tách biệt hoàn toàn |

---

## 4. Round 11.6 Errata (Trả lời Q1, Q2, Q3, Q4, Q5)

Toàn bộ tính toán pháp y được thực hiện lại từ mask nhị phân lossless gốc và bảng điểm mù 836 điểm của Round 11.6 bởi [`scripts/refinement_round11_6_errata.py`](../../scripts/refinement_round11_6_errata.py), xuất 13 artifact độc lập tại [`errata-round11-6/`](errata-round11-6/README.md) và đã append phần Errata vào cuối [`reports/phase5-refinement-round11-6/README.md`](../phase5-refinement-round11-6/README.md).

### Trả lời Q1 — Những metric nào của Round 11.6 cần hiệu đính?
1. **Nhầm lẫn giữa Stage 1 protection và Final Stage 2 permission:** Báo cáo Round 11.6 đánh giá chính trên Stage 1 marking mask và tuyên bố *"0 critical KEEP → INPAINT regressions"*, bỏ qua chuyển đổi gián tiếp ở tầng quyền cuối (`K/L/R`).
2. **Đếm phân tách `Calibration_12 / Locked_Eval_28 / All_40`:** Cần ghi rõ đủ cả `UI` (51 điểm) và `OTHER_PROTECTED` (52 điểm) bên cạnh `pos+neg` (733 điểm): `All_40 = 836 = 733 + 51 + 52`; `Calibration_12 = 232 = 211 + 9 + 12`; `Locked_Eval_28 = 604 = 522 + 42 + 40` (trên 39/40 ảnh có đường, `D07` không có đường; `0` trùng lặp, `0` thiếu, `0` lệch mask).
3. **Weighted recall (HT-ratio estimator) bị chi phối mạnh bởi `A08`:** Báo cáo cũ chưa tách rõ nghịch lý All-40 weighted giảm `-21.77 pp` trong khi Locked-Eval-28 weighted tăng `+9.48 pp` và All-40 unweighted tăng `+2.44 pp`.
4. **Độ tin cậy gán nhãn (`κ = 1.000`):** Con số `κ = 1.000` ở Round 11.6 là đánh giá lại cùng phiên/cùng trí nhớ, **không phải** độc lập đa kiểm định viên và không phải ground truth của con người.

### Trả lời Q2 — Vì sao `B09#4` chuyển `KEEP → INPAINT` dù không mất Stage 1 protection trực tiếp?
Tại `B09#4 (x=708, y=343)` (vạch sơn đứt xa trên quốc lộ Åland, `TRUE_MARKING`, `confidence=medium`), cả `M0` và `M4` đều có **`M0_prot = False` và `M4_prot = False`**. Tuy nhiên, trong `M0`, các đốm giả vạch đường bao quanh đã kẹp chặt túi đường dense OneFormer chứa `B09#4` thành thành phần quá nhỏ (`too_small < 1,500 px`), được hưởng mặc định **`KEEP`** theo chính sách Conservative Missing-Evidence. Khi `M4` dọn sạch đốm nhiễu xung quanh, túi nhỏ này **hợp nhất topo (`merged`)** vào vùng dense road lớn `d_s4_road_000` (`7,656 → 9,587 px`, `u = 0.0`, **`INPAINT`**), kéo `B09#4` chuyển gián tiếp 2 bậc `KEEP → INPAINT`! *(Xem phân tích đầy đủ tại [`xai-diagnostics/B09_case_study.md`](xai-diagnostics/B09_case_study.md) và ảnh chẩn đoán [`errata-round11-6/B09_point4_diagnostic.jpg`](errata-round11-6/B09_point4_diagnostic.jpg)).*

### Trả lời Q3 — Có bao nhiêu critical permission regressions bị bỏ sót trong historical failure logging?
Trên 836 điểm lịch sử (185 điểm địa lý quan trọng = `82` positive markings + `51 UI` + `52 OTHER_PROTECTED`), tổng hợp đầy đủ 4 tầng cho `M0 → M4`:
- **82 positive markings:** `M0 = 75 KEEP / 4 LIGHT / 3 INPAINT (91.5%)` → `M4 = 76 KEEP / 5 LIGHT / 1 INPAINT (92.7%)`: phục hồi mới `7` điểm (`A09#14, B07#3/#4/#21, B09#1/#17, D02#22`), lọt trực tiếp `5` điểm `KEEP → LIGHT` (`A08#2/#10/#20, A09#5, B07#22`), và **1 điểm lọt gián tiếp `KEEP → INPAINT` bị bỏ sót là `B09#4`**.
- **52 `OTHER_PROTECTED`:** Có **3 điểm trên tường đá chắn đất `C09#7, #15, #20`** chuyển trực tiếp `KEEP → LIGHT` (bị bỏ qua ở thống kê vạch đường vì không thuộc `TRUE_*` marking). Nguyên nhân: `in_P_immutable = False` nhưng `in_P_marking_excl = True` do Stage 1 GroundingDINO từng gán nhầm tường đá thành `"road marking"`.
- **51 `UI`:** Tầng Stage 1 prot giảm `50/51 → 48/51`, nhưng **tầng Final Permission giữ 100% (`51/51 KEEP`)** ở cả `M0` và `M4`.
- Tổng cộng trên tập lịch sử 836 điểm, `M4` có **8 điểm `KEEP → LIGHT`** (`5` marking + `3` tường đá `C09`) và **1 điểm `KEEP → INPAINT`** (`B09#4` gián tiếp) — tức **4 trường hợp (`B09#4` + `C09#7/#15/#20`)** đã bị ẩn hoặc chưa tách rõ trong tổng hợp ngắn của Round 11.6!

### Trả lời Q4 & Q5 — Nghịch lý Weighted vs Unweighted Recall & Mức độ ảnh hưởng của `A08`
| Tập đánh giá (`Stage 1 combined prot`) | `M0` Unw | `M4` Unw | `Δ Unw` | `M0` HT-Ratio | `M4` HT-Ratio | `Δ HT-Ratio` |
|---|---:|---:|---:|---:|---:|---:|
| **All-40 (`n_pos = 82`)** | 80.49% | **82.93%** | **+2.44 pp** | 86.03% | 64.26% | **−21.77 pp** |
| **Calibration-12 (`n_pos = 27`)** | 91.57% | 79.17% | −12.40 pp | 91.57% | 52.64% | −38.93 pp |
| **Locked-Eval-28 (`n_pos = 55`)** | 75.95% | **84.48%** | **+8.53 pp** | 75.95% | **85.43%** | **+9.48 pp** |
| **All-40 bỏ `A08` (chẩn đoán phụ)** | 78.67% | **85.33%** | **+6.67 pp** | 80.52% | **86.63%** | **+6.11 pp** |

- **Nguyên nhân (Q4 & Q5):** Trọng số Horvitz-Thompson của mỗi điểm bằng tỷ số `N_stratum / n_stratum`. Trên `A08` (nơi `M0` có diện tích `marking_released` khổng lồ), chỉ 3 điểm bị `M4` để lọt (`A08#2, #10, #20`, mỗi điểm mang trọng số `14,087.7 px/điểm`) và riêng 7 điểm dương trên **`A08` chiếm tới `53.93%` (`92,721 px`) tổng trọng số dương của toàn bộ 40 ảnh**! Bỏ `A08` làm đảo chiều `Δ HT-Ratio` tới **`+27.88 pp`** (`-21.77 pp → +6.11 pp`; và Final KEEP HT đạt `93.10% → 96.08%`).
- **Quyết định trung thực khoa học:** Chúng tôi **KHÔNG loại `A08`** khỏi kết quả chính (vì `A08#10/#20` là điểm yếu thật sự của `M4` đối với sơn rộng/độ bão hòa thấp), đồng thời trình bày song song cả hai ước lượng và thiết kế trực tiếp Experiment D để khắc phục `A08`.

![Errata Recall Layers and Pareto](figures/fig01_errata_and_pareto.png)

---

## 5. Historical Metric Reproduction

Tái lập 100% nguyên bản bảng điểm Round 11.6 (`M0` và `M4`) bằng kiểm tra chữ ký SHA-256 trên permission map đầy đủ 40/40 ảnh (`baseline-parity.csv`):
- **`I0` vs Round 11.6 `M0`:** **`40/40` bit-exact `caps_sha256` match (`100%`)**.
- **`I1` vs Round 11.6 `M4`:** **`40/40` bit-exact `caps_sha256` match (`100%`)**.
- **`B_original` (Production Stage 1+2):** Tái tạo trực tiếp trên 40/40 ảnh làm mốc lịch sử (`E_u0 = 44.54%`, `Road Editable = 60.59%`, `Road Keep CC = 2,830`).

---

## 6. Stage 1 vs Final Permission Distinction

Mọi bảng đánh giá của Round 11.7 bắt buộc tách bạch 4 tầng không bao giờ gộp chung:
1. **Layer 1 — Raw Marking Mask (`M_mark`):** Chỉ các pixel được module vạch đường (`M0`, `M4`, hoặc `M4+D1+D2+D3`) đánh dấu trực tiếp.
2. **Layer 2 — Combined Stage 1 Protection (`P_S1`):** Hợp của `M_mark ∪ P_immutable ∪ P_add_guards` (trước khi chạy Stage 2 XAI).
3. **Layer 3 — Final Stage 2 Permission (`K / L / R`):** Bản đồ quyền cuối sau StreetCLIP XAI (`32 controls`) + Post-XAI Guard `G3` + các Post-XAI guards (`U_nav`, `Thin-B0`, tùy chọn `OCR3`).
4. **Layer 4 — Transition Decomposition:** Tách rõ chuyển đổi **trực tiếp (`Direct Stage 1 release`)** và **gián tiếp (`Indirect Stage 2 flip`)**, đồng thời tách riêng hai mức độ rủi ro **`KEEP → LIGHT`** (chỉ đổi ánh sáng, giữ nguyên hình học) và **`KEEP → INPAINT`** (cho phép diffusion vẽ lại nội dung).

---

## 7. Baseline Reconstruction

- Toàn bộ 40 ảnh nguồn lossless Stage 0 (`1536×662`) cùng cache Stage 1 GroundingDINO + SAM2, OneFormer Swin-L ADE20K (`official 640×1484`), Stage 2 StreetCLIP P2 (`22,640` cache hits trên UIT) và Raw Marking Replay được tái dựng nhất quán.
- Quy ước mẫu số chung (Common Denominator): mọi phép so sánh diện tích editable chính giữa các biến thể đều tính trên mẫu số chung `Ω \ U_0` (không bao gồm UI gốc `U_0`), đồng thời báo cáo bổ sung cả `Ω \ U_1` (loại thêm `U_nav`) và `Ω` toàn ảnh trong [`per-slot-metrics.csv`](per-slot-metrics.csv) để tránh sai lệch mẫu số.

---

## 8. Integrated Architecture

Kiến trúc tích hợp đề xuất của Round 11.7 (`I6`) được tổ chức thành 2 tầng rạch ròi nhằm tối đa hóa bảo vệ địa lý trong khi giữ nguyên sự ổn định của Stage 2 XAI:

```
Input Lossless RGB (1536x662) + Stage 0 UI (U0)
  │
  ├─[Stage 1 Core Frozen]─► GroundingDINO + SAM2 + H1 + OneFormer Swin-L ADE20K (S4_cons)
  │                          ├─ Immutable Protection: P_immutable = U0 ∪ P_other_T1 ∪ P_text_orig
  │                          └─ Road/Sidewalk Union: M_road, M_sidewalk
  │
  ├─[Stage 1 Marking Refinement — Pre-XAI]
  │   ├─ M4 Multi-Cue Road Marking (Exp C, Round 11.6 parity 40/40)
  │   └─ Wide / Low-Sat Colored / Faded Paint Refinement (Exp D: D1 + D2 + D3)
  │        └─ M_mark_final = M4 ∪ D1_wide ∪ D2_lowsat ∪ D3_faded  (dilated 3px)
  │
  ├─[Stage 2 Frozen XAI]───► StreetCLIP P2 Letterbox, 32 Area-Matched Controls (CRN mask-SHA256)
  │                          + Post-XAI Guard G3  ──► Base Permission Map (K / L / R)
  │
  ├─[Stage 1 Additive Guards — STRICTLY POST-XAI (chứng minh bởi Exp J vs I4-P)]
  │   ├─ Navigation UI Guard (Exp E: U_nav — 12-angle V-chevron detector)  ──► force KEEP
  │   ├─ Thin Structure Guard (Exp F: Thin-B0 — LSD + sky contrast + step-edge reject) ──► force KEEP
  │   └─ [OPTIONAL — OFF in I6, ON in I5/I7] Non-Road OCR3 (Exp G: PP-OCRv5) ──► force KEEP
  │
  └─[Scene-Level Routing Only — ZERO pixel edit]
      └─ Scene Eligibility S3 (Exp H: indoor / partially_covered_outdoor [caution] / underpass / open_outdoor)
```

---

## 9. Road Marking M4 (Trả lời Q6)

`I1` tái lập chính xác 100% (`40/40` bit-exact) biến thể `M4` của Round 11.6 (`morphological white/yellow top-hat + local CIE-Lab contrast + geometric filtering`).

### Trả lời Q6 — Sau khi bổ sung kiểm toán mới, `M4` có thực sự bảo vệ vạch đường tốt hơn `M0` không?
**Câu trả lời trung thực: KHÔNG — `M4` mạnh vượt trội về giảm phân mảnh và giảm báo động giả, nhưng lại YẾU HƠN `M0` về recall trên các vạch rộng, sơn màu độ bão hòa thấp và vạch mờ khi kiểm tra bằng kiểm toán mù mở rộng!**
- Trên **Hist-836 (unweighted)**: `M4` cao hơn nhẹ (`S1: 80.5% → 82.9%`, `Final KEEP: 91.5% → 92.7%`), cắt FPR từ `64.1% → 43.6%` và giảm CC mạnh `2,939 → 1,372 (-53.3%)`.
- **Tuy nhiên**, trên **Hist-836 HT-ratio**, `M4` tụt `86.0% → 64.3% (-21.8 pp)` do bỏ sót vạch rộng/màu nhạt ở `A08`.
- Trên **New-800 Blinded Audit** (gồm cả Set A xác suất lẫn Set B đánh vào các ca khó rộng/mờ/màu nhạt):
  - **Set A Probability Final KEEP Recall:** `I0 = 91.3% (HT 96.3%)` → **`I1 (M4) = 73.9% (HT 77.3%)`**!
  - **Set B Targeted Final KEEP Recall:** `I0 = 71.0%` → **`I1 (M4) = 29.0%`** (bỏ sót `0/7` `TRUE_WIDE_PAINT`, `0/5` `TRUE_PHYSICAL_ROAD_ARROW`, `4/11` `TRUE_LOW_SAT_COLORED_PAINT`, gây `18` lỗi `K→L` và `11` lỗi `K→R`)!
- Chính phát hiện sắc bén này chứng minh sự cần thiết tuyệt đối của **Experiment D (`I2/I6`)**: bổ sung nhánh wide/low-sat/faded đẩy **New-800 Final KEEP Recall từ `48.1% (M4)` nhảy vọt lên `94.4%` (`Set A = 87.0% / HT 91.0%`, `Set B = 100.0%`)**, vượt cả `I0` (`79.6%`) lẫn `M4` (`48.1%`)!

---

## 10. Wide and Faded Paint Refinement (Experiment D — Trả lời Q7, Q8)

Module `detect_wide_and_faded_paint()` trong [`src/geocera/experimental/round11_7.py`](../../src/geocera/experimental/round11_7.py) bổ sung ba nhánh chuyên biệt trên vùng road/sidewalk đã xác minh (loại trừ `P_immutable` và `U_0`, tuyệt đối không dùng global morphological closing):
- **D1 — Wide White Paint (`36,001 px` trên 40 ảnh):** Multi-scale top-hat mở rộng (`97, 129, 193 px`) kết hợp kiểm tra độ sáng tương đối CIE-Lab `ΔL`, tính đồng nhất nội vùng và ngưỡng tỷ lệ cạnh/diện tích để bắt sọc ngựa vằn bản rộng và mũi tên lớn.
- **D2 — Low-Saturation Colored & Curb Paint (`53,070 px`):** Đo độ lệch sắc độ cục bộ `ΔC_ab` và góc màu `hue` so với nền nhựa xám lân cận (không yêu cầu độ bão hòa cao tuyệt đối), nhằm bắt làn xe đạp sơn xanh lá (`A08#10`), sơn xanh ngọc đường đua (`D02`) và bó vỉa sơn màu (`D08`).
- **D3 — Faded & Distant Collinear Paint (`10,474 px`):** Giảm nhẹ ngưỡng tương phản có điều kiện khi đoạn mờ đồng tuyến (collinear) với các vạch cốt lõi của `M4` đã xác nhận, giúp nối liền vạch đứt (`D05`, `D10`).

### Trả lời Q7 — Wide-paint refinement có khắc phục được zebra crossing rộng lớn tại `A08` không?
**Khắc phục ĐƯỢC MỘT PHẦN QUAN TRỌNG nhưng CHƯA TRIỆT ĐỂ 100%:**
- Trên `A08`, nhánh `D1+D2+D3` phục hồi tổng cộng `8,838 px` (`D1 wide = 3,826 px`, `D2 low-sat = 4,133 px`, `D3 faded = 879 px`):
  - **Thành công rõ rệt:** Khôi phục hoàn toàn làn xe đạp xanh lá **`A08#10 (LIGHT → KEEP)`** và phần lớn rìa/sọc vạch ngựa vằn (đẩy `TRUE_WIDE_PAINT` trên kiểm toán mới từ `0/7` ở `I1` lên **`6/7 = 85.7%`** ở `I2/I6` và `TRUE_PHYSICAL_ROAD_ARROW` từ `0/5` lên **`4/5 = 80.0%`**!).
  - **Giới hạn trung thực:** Phần lõi giữa của vạch ngựa vằn tiền cảnh đã bị mòn loang lổ ở sát mép đáy ảnh (`A08#20 (506,657)` và `New#5 (565,656)`) cùng 1 điểm bó vỉa vàng sát rìa phải (`A08#2 (1416,406)`) vẫn dừng ở mức **`LIGHT`** (không bị `INPAINT`). Nguyên nhân vật lý: bề rộng hiệu dụng sát mép dưới vượt quá `193 px` và lớp sơn bong tróc để lộ nhựa xám loang lổ bên trong nên đáp ứng top-hat suy giảm.

### Trả lời Q8 — Có thể bảo vệ low-saturation colored paint mà không làm tăng đáng kể sunlight/shadow false positives không?
**Trong khung lọc trắc quang thuần (pure-CV, không có model segmentation vạch sơn riêng), câu trả lời trung thực là CÓ ĐÁNH ĐỔI RÕ RỆT:**
- **Lợi ích bảo vệ rất mạnh:** `TRUE_LOW_SAT_COLORED_PAINT` nhảy vọt từ `4/11 (36%)` lên **`11/11 (100%)`**; `TRUE_YELLOW_MARKING` từ `7/10 (70%)` lên **`10/10 (100%)`**; dải sơn xanh ngọc Yas Marina `D02` (`4,021 px`) được bảo vệ liền mạch tuyệt đối!
- **Chi phí đánh đổi báo động giả (báo cáo minh bạch):**
  - Trên **Hist-836**: FPR tăng `+3.84 pp` từ `43.63% (I1)` lên **`47.47% (I2/I6)`** (vẫn thấp hơn nhiều so với `I0 = 64.06%`).
  - Trên **New-800** (tập giàu ca nắng/bóng khó): `SUNLIGHT (n=30)` tăng từ `14/30 (47%)` lên `27/30 (90%)`; `TREE_SHADOW (n=28)` tăng từ `7/28 (25%)` lên `20/28 (71%)`; trong 38 thành phần kiểm toán `wide_or_faded_new`, có `6/38` vạch thật, `17/38` kết cấu nhựa/bê tông và `13/38` bóng nắng (cụ thể rõ nhất là dải bê tông nắng gắt `17,034 px` ở `D06`, dải nắng `13,557 px` ở `B10`, và mảng đường tối `7,724 px` ở `C06`).
  - Tuy nhiên, trên toàn cục 40 ảnh, `I2/I6` vẫn **giữ nguyên +2.66 pp E** (`+15.37 pp` Road Editable) và **giảm −48.3% CC** so với `I0`!

![Fragmentation and Wide/Faded Paint](figures/fig02_fragmentation_and_wide_faded.png)

---

## 11. Navigation UI Extension (Experiment E — Trả lời Q9, Q10)

Module `detect_navigation_ui_overlays()` trong [`src/geocera/experimental/round11_7.py`](../../src/geocera/experimental/round11_7.py) tìm các mũi tên điều hướng Google Street View bằng đối sánh mẫu chữ V xoay 12 góc (`NCC >= 0.72`) kết hợp kiểm tra độ tương phản trắng-xám (`L ∈ [38, 88]`) và viền đổ bóng đặc trưng của overlay đồ họa (cố ý đặt ngưỡng nghiêm ngặt để ưu tiên độ chính xác tuyệt đối).

### Trả lời Q9 — Navigation UI detection có phân biệt được digital overlays với physical road arrows không?
**CÓ — phân tách SẠCH 100% giữa chevron kỹ thuật số và mũi tên sơn vật lý trên đường:**
- Trên toàn bộ kiểm toán điểm và 18 thành phần `nav_ui_pred`: **`0/42 (0%)`** điểm mũi tên mặt đường vật lý (`TRUE_PHYSICAL_ROAD_ARROW_OR_SYMBOL`) hoặc vạch sơn thật bị phân loại nhầm thành `U_nav`!
- Độ chính xác điểm trên mask `U_nav`: `29/42 (69.0%)` chính xác vào thân chevron (13 điểm còn lại nằm trên quầng giãn nở 3px sát rìa nhựa ngay cạnh mũi tên). Độ chính xác thành phần: **`12/18 (66.7%)` `NAV_UI_OVERLAY`**, 4 nền nhựa sát mép, 1 sỏi, 1 chấm 3px chạm bóng xe (`A07`).
- **Hạn chế trung thực:** Do yêu cầu độ chính xác cao chống báo động giả trên vạch X vật lý, detector `crosshair_x_px` và `oval_px` trả về **`0 px`** trên cả 40 ảnh — do đó các dấu `X` điều hướng bán trong suốt (`C06#5/#6`, `D03#18`) chưa được `U_nav` bảo vệ.

### Trả lời Q10 — Bao nhiêu UI pixel đã được bảo vệ từ trước? Bao nhiêu pixel thực sự mới được bảo vệ?
Trích xuất chính xác từ [`navigation-ui-audit.csv`](navigation-ui-audit.csv) trên toàn bộ 40 ảnh:
- **UI gốc (`U_0`):** `2,939,160 px` (`40/40` ảnh).
- **Tổng `U_nav` phát hiện:** **`28,875 px`** trên **`15/40` ảnh** (`A01, A03, A04, A05, A07, C01, C02, C03, C04, C07, D02, D04, D06, D07, D09`; 21 cụm chevron xác nhận).
- **Đã là `KEEP` sẵn trong `I2`:** **`25,823 px` (`89.43%`)** (trong đó `14,831 px` trùng với `M4` marking, `5,519 px` trùng với `G3`, phần còn lại nằm trong XAI `KEEP`).
- **Thực sự MỚI được bảo vệ thành `KEEP` bởi `U_nav`:** **`3,052 px` (`10.57%`)** — gồm **`1,340 px` từ `LIGHT → KEEP`** và **`1,712 px` từ `INPAINT → KEEP`** (làm `E` giảm chỉ `-0.008 pp`, không đáng kể, nhưng tách bạch rõ provenance `P_UI_navigation` để không còn phụ thuộc may rủi vào vạch đường!).

---

## 12. Thin Structure Integration (Experiment F — Trả lời Q11)

`Thin-B0` kế thừa trực tiếp nguyên lý OpenCV LSD + lọc trong vùng bầu trời (`sky_full = S1_sky ∪ OF_sky`) + kiểm tra tương phản hai phía âm (`signed contrast`) + từ chối biên bậc thang mái nhà/đỉnh núi (`step-edge rejection`), được đặt ở tầng **Post-XAI**.

### Trả lời Q11 — `Thin-B0` có duy trì hiệu quả sau khi tích hợp cùng `M4` không?
**CÓ — DUY TRÌ HIỆU QUẢ RẤT CAO và gần như miễn phí về chi phí tính toán lẫn diện tích editable:**
- **Recall dây điện/cấu trúc mảnh (`TRUE_OVERHEAD_CABLE_OR_THIN`, `n=31`):** Nhảy vọt từ **`19/31 (61.29%)`** (`I0/I1/I2`) lên **`30/31 (96.77%, +35.48 pp)`** ở `I4/I6`!
- **Từ chối biên giả (Mái nhà & Đỉnh núi):** `A03 = 0 px` (từ chối 33 đoạn), `C04 = 0 px` (37 đoạn), `C08 = 0 px` (34 đoạn) — **0 px báo động giả trên 3 ảnh đối chứng biên sắc**!
- **Bảo vệ thực tế trên các ca dây điện tiêu biểu:** `C07 = 6,014 px` (chùm 5 dây song song), `A06 = 4,837 px`, `C05 = 3,990 px`, `B06 = 1,148 px`, `D05 = 964 px`, `B09 = 947 px`.
- **Độ chính xác thành phần (`component-level-audit.csv`):** `8/12 (66.7%)` là dây điện thật (`TRUE_OVERHEAD_CABLE_THIN`), `4/12` là rìa tán cây/mái mảnh sát chân trời (ví dụ `A05`, `248 px`, `N118`).
- **Chi phí:** Chỉ tốn **`-0.039 pp E`** (`59.68% → 59.64%`), **`0 px` giao với vạch đường (`overlap_road_marking_px = 0`)**, và **`0.136 s/ảnh` (`+0.05 CPU-h` cho 1,323 ảnh)**!
- **Đối chiếu parity vs Round 11.5 (`thin-structure-audit.csv`):** Khớp chính xác `21/40` ảnh; 19 ảnh còn lại chênh dương nhỏ (`+3` đến `+429 px`, ví dụ `C07: 6,014 vs 5,888`) do `run_thin_b0_guard` áp dụng trên `sky_full = S1_sky ∪ OF_sky` sạch nhất quán theo phiên bản OpenCV thực thi trên UIT mà không thay đổi bất kỳ kết luận từ chối biên giả nào.

---

## 13. Non-Road OCR (Experiment G — Trả lời Q12, Q13)

Kiểm chứng chuỗi cắt bỏ `OCR0 (OFF) → OCR1 (PP-OCRv5 nguyên bản) → OCR2 (loại trừ road/UI) → OCR3 (lọc ngữ cảnh ngoài đường)` sử dụng lại đúng checkpoint `PP-OCRv5_server_det` đã xác minh SHA-256 (`22a33e0b...`) từ Round 11.5.

### Trả lời Q12 — `OCR_nonroad` (`OCR3`) có khắc phục lỗi `C06` mà vẫn giữ `PUB RESTO` (`B06`) và chữ tường (`D04`) không?
**KẾT QUẢ THỰC NGHIỆM TRUNG THỰC: CHỈ KHẮC PHỤC ĐƯỢC MỘT PHẦN — VẪN BỊ LỌT LỚN TRÊN `C06` VÀ BÙNG PHÁT BÁO ĐỘNG GIẢ TRÊN NHÀ/CÂY!**
- `OCR3` loại bỏ đúng `11,286 px` hộp `OCR1` đè trực tiếp trên đường (`C06` nav `X`), và giữ được chữ mặt tiền `B02 (4,454 px)`, `B06 PUB RESTO (4,922 px — nhưng 4,658 px vốn đã KEEP bởi XAI, chỉ thêm 264 px mới!)`, `B07 (2,735 px)`, và chữ tường `D04 (2,857 px; 2,821 px mới)`.
- **Tuy nhiên**, `OCR3` lại **phát sinh `16,217 px` (`13,687 px` mới thành `KEEP`) trên `C06`** (nhận nhầm vách đá/rìa hẻm núi + viền hộp UI), tổng cộng `318,201 px` trên 40 ảnh (`84,501 px` khóa mới thành `KEEP`), đẩy `BUILDING_EDGE_OR_WALL` trong kiểm toán mới từ `35% → 70% (+21 FP)` và `VEGETATION_OR_TERRAIN` từ `61% → 89% (+31 FP)`! Thậm chí 14/15 thành phần audit `ocr1_or_ocr3` rơi vào viền hộp bản đồ/UI (`NAV_UI_OVERLAY`) thay vì chữ cửa hàng địa lý thật!

### Trả lời Q13 — Chi phí OCR có xứng đáng với incremental protection không?
**KHÔNG XỨNG ĐÁNG ĐỂ BẬT MẶC ĐỊNH!**
- Thời gian chạy đo thực tế trên UIT CPU (`reproducibility-manifest.json`): **Cold start = `27.48 s`**, **Warm inference = `1,164.78 s` trên 40 ảnh = `29.12 s/ảnh`** (trong đó 2 ảnh có nhiều chi tiết tường/cây `B03 = 127.0 s` và `C07 = 162.2 s` gây đuôi dài cực lớn!).
- Quy đổi cho **1,323 ảnh nguồn training pool**: `OCR3` tiêu tốn thêm **`+10.70 CPU-giờ`**, làm tổng chi phí Stage 1 tăng **`11.5×`** (từ **`1.019 CPU-h` của `I6`** lên **`11.756 CPU-h` của `I7`**), trong khi:
  - Giảm editable `-0.224 pp` (`p_holm = 0.0008`),
  - Tăng mạnh báo động giả trên tường/cây (`+52` điểm FP trong kiểm toán 800 điểm),
  - **Không tăng thêm 1 điểm recall nào** trên vạch đường hay UI!
- Do đó, `OCR3` được xếp hạng **OPTIONAL** (chỉ bật khi có GPU OCR tốc độ cao và bộ lọc text-recognition xác nhận có chữ thật ở các nhánh nghiên cứu sau), **KHÔNG đưa vào mặc định `I6`**.

---

## 14. Scene Eligibility (Experiment H — Trả lời Q14)

Đối chiếu 4 chế độ routing (`S0` gốc, `S1` D3 Round 11.5, `S2` D3+Caution, `S3` D3+Caution+Geometry) trên đủ 40 ảnh mà **không sửa đổi bất kỳ pixel permission nào** (`I6 == I4` và `I7 == I5` bit-exact 40/40):

| Slot | Quốc gia | Điều kiện | `S0` (Gốc) | `S1` (R11.5 D3) | `S2` | **`S3` (Selected)** | Phân loại cảnh `S3` |
|---|---|---|---|---|---|---|---|
| **`B03`** | China | B (Rain) | `eligible` *(SAI!)* | `ineligible` | `ineligible` | **`ineligible`** | `indoor` |
| **`B04`** | Hong Kong | B (Rain) | `eligible` | `ineligible` *(LOẠI OAN!)* | `caution` | **`caution`** | `partially_covered_outdoor` |
| **`B08`** | Slovenia | B (Rain) | `eligible` | `eligible` | `eligible` | **`eligible`** | `open_outdoor` |
| **`C06`** | Puerto Rico | C (Twilight) | `eligible` | `eligible` | `eligible` | **`eligible`** | `open_outdoor` |
| **`D02`** | UAE | D (Night) | `eligible` | `eligible` | `eligible` | **`eligible`** | `underpass` *(ineligible cho Rain, eligible cho Night)* |
| 35 slot khác | Đa dạng | A/B/C/D | `eligible` | `eligible` | `eligible` | **`eligible`** | `open_outdoor` |

### Trả lời Q14 — Chính sách `D3 caution` (`S3`) có xử lý được `B04` mà vẫn giữ đúng `B03`, `B08`, `C06` và `D02` không?
**CÓ — ĐẠT ĐỘ CHÍNH XÁC 5/5 CA TRỌNG TÂM (và 40/40 toàn tập):** `S3` phân loại chính xác `B04` (đại lộ có cầu vượt đi bộ che một phần nhưng vẫn lộ bầu trời rộng) thành **`caution / partially_covered_outdoor`** thay vì loại oan như `S1`, đồng thời vẫn chặn cứng `B03` (`ineligible / indoor`) và giữ nguyên `eligible` cho `B08` (rừng cây), `C06` (hẻm núi) và `D02` (hầm chui đường đua trong điều kiện Đêm).

![UI, Thin-B0, OCR and Scene Routing](figures/fig03_ui_thin_ocr_routing.png)

---

## 15. Protection Composition and Provenance (Experiment I — Trả lời Q15)

Mỗi pixel trong bản đồ cuối được theo dõi đầy đủ trên **15 lớp provenance độc lập** ([`independent-provenance.csv`](independent-provenance.csv), [`guard-overlap.csv`](guard-overlap.csv), [`module-contribution.csv`](module-contribution.csv)):

| Lớp bảo vệ (`I5/I7` tổng 40 ảnh) | Tổng diện tích (px) | Diện tích ĐỘC QUYỀN (`excl`, px) | Giao lớn nhất với lớp khác |
|---|---:|---:|---|
| `P_UI_original` (`U_0`) | 2,939,160 | — *(bất biến)* | Không bao giờ bị ghi đè |
| `P_other_T1` (xe, biển báo, người, cột...) | 104,785 | 99,795 | `OCR3` (`3,256 px`), `Thin-B0` (`882 px`) |
| `P_marking_M4` | 504,646 | 388,521 | `G3` (`56,647 px`), `Wide` (`26,913 px`), `Faded` (`19,710 px`), `U_nav` (`14,831 px`) |
| `P_wide_paint` (`D1+D2`) | 143,465 | 112,817 | `M4` (`26,913 px`), `G3` (`7,006 px`) |
| `P_faded_paint` (`D3`) | 65,164 | 42,571 | `M4` (`19,710 px`), `G3` (`2,074 px`) |
| `P_UI_navigation` (`U_nav`) | 28,875 | 10,803 | `M4` (`14,831 px`), `G3` (`5,519 px`) |
| `P_thin` (`Thin-B0`) | 27,269 | 26,387 (**96.8% độc quyền!**) | `Other T1` (`882 px`), **`0 px` với road marking!** |
| `P_text_OCR` (`OCR3`, optional) | 318,201 | 253,167 | `Other T1` (`3,256 px`), `M4` (`1,460 px`) |
| `P_XAI` (Stage 2) | 10,115,297 | — | Lớp chi phối lớn nhất |
| `P_G3` (Post-XAI Guard) | 131,702 | 66,767 | `M4` (`56,647 px`) |

### Trả lời Q15 — Các module mới có xung đột hoặc bảo vệ dư thừa lẫn nhau không?
- **KHÔNG có xung đột phá hủy** (mọi guard đều cộng tính đơn điệu về `KEEP`; `480/480` bất biến an toàn đạt PASS; `covered_by_1_guard = 1,068,453 px`, `2_guards = 115,819 px`, `3+_guards = 8,003 px`).
- **Tính trực giao xuất sắc giữa các miền ngữ nghĩa:** `Thin-B0` gần như **100% trực giao** (`96.8%` độc quyền, `0 px` trùng với vạch đường hay `U_nav`).
- **Phần giao lành mạnh (intentional overlap):** `U_nav` giao `14,831 px` (`51.4%`) với `M4` vì trước đây chevron trắng trên đường vô tình bị coi là vạch sơn; tách riêng `P_UI_navigation` giúp loại bỏ sự phụ thuộc ngẫu nhiên này. Tương tự, `M4` giao `56,647 px` với `G3` và `26,913 px` với `Wide Paint` là biên nối mong muốn ở viền giãn nở 3px.

![Module Contribution and Guard Overlap](figures/fig04_module_contrib_and_overlap.png)

---

## 16. Mathematical Formulation

1. **Tổng hợp bảo vệ Stage 1 trước Stage 2 (cho `I2–I7`):**
   $$M_{\text{mark}}^{\text{final}} = \operatorname{Dilate}_3\big(M_4 \cup D_1^{\text{wide}} \cup D_2^{\text{lowsat}} \cup D_3^{\text{faded}}\big) \setminus (U_0 \cup P_{\text{other\_T1}})$$
2. **Áp dụng Post-XAI Additive Guards (cho `I6`):**
   $$K_{\text{final}} = K_{\text{S2+G3}} \cup U_{\text{nav}} \cup P_{\text{thin}}, \qquad L_{\text{final}} = L_{\text{S2+G3}} \setminus (U_{\text{nav}} \cup P_{\text{thin}}), \qquad R_{\text{final}} = R_{\text{S2+G3}} \setminus (U_{\text{nav}} \cup P_{\text{thin}})$$
3. **Ba mẫu số đo diện tích Editable (Common Denominator Discipline):**
   $$E_{\Omega\setminus U_0} = \frac{|(L_{\text{final}} \cup R_{\text{final}}) \setminus U_0|}{|\Omega \setminus U_0|}, \qquad E_{\Omega\setminus U_1} = \frac{|(L_{\text{final}} \cup R_{\text{final}}) \setminus U_1|}{|\Omega \setminus U_1|}, \qquad U_1 = U_0 \cup U_{\text{nav}}$$
4. **Ước lượng tỷ số Horvitz-Thompson cho tập lấy mẫu xác suất phân tầng (Set A & Hist-836):**
   $$\widehat{\text{Recall}}_{\text{HT}} = \frac{\sum_{i \in \mathcal{S}} w_i \mathbf{1}[y_i = 1 \wedge \hat{y}_i = 1]}{\sum_{i \in \mathcal{S}} w_i \mathbf{1}[y_i = 1]}, \qquad w_i = \frac{N_{h(i)}}{n_{h(i)}}$$
   *(Tuyệt đối KHÔNG áp dụng trọng số HT cho Set B Targeted Failure — chỉ báo cáo unweighted cho Set B và Combined).*
5. **Phân rã cộng tính Controlled Frozen-Control Replay (Experiment J):**
   $$\Delta u_{\text{total}} = \underbrace{\big[u(I_v, C_{I_0}) - u(I_0, C_{I_0})\big]}_{\Delta u_{\text{geometry}}} + \underbrace{\big[u(I_v, C_{I_v}) - u(I_v, C_{I_0})\big]}_{\Delta u_{\text{control\_realization}}}$$

---

## 17. Scientific References

Chỉ liệt kê các công trình khoa học gốc đã đối chiếu và sử dụng trực tiếp trong pipeline Stage 1–2 và phương pháp thống kê của Round 11.7 (không chế tác trích dẫn hay DOI):

1. **Liu et al. (2024)** — *Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection*, ECCV 2024 (`arXiv:2303.05499`). Backbone phát hiện nhãn mở Stage 1.
2. **Ravi et al. (2024)** — *SAM 2: Segment Anything in Images and Videos* (`arXiv:2408.00714`). Backbone phân đoạn mặt nạ vật thể Stage 1 (SAM 2.1 Hiera Large).
3. **Jain et al. (2023)** — *OneFormer: One Transformer to Rule Universal Image Segmentation*, CVPR 2023 (`arXiv:2211.06220`). Backbone dense semantic fallback `shi-labs/oneformer_ade20k_swin_large`.
4. **Haas et al. (2023)** — *Learning Generalized Zero-Shot Learners for Open-Domain Image Geolocalization* (StreetCLIP), `arXiv:2302.00275`. Backbone đánh giá bằng chứng địa lý Stage 2 (`geolocal/StreetCLIP`).
5. **von Gioi et al. (2010)** — *LSD: A Fast Line Segment Detector with a False Detection Control*, IEEE TPAMI 32(4):722–732. Cơ sở thuật toán phát hiện đoạn thẳng cho `Thin-B0`.
6. **PaddleOCR (PP-OCRv5)** — *PP-OCRv5 Server Text Detection Model* (`PP-OCRv5_server_det`, Apache-2.0, checkpoint SHA-256 `22a33e0b...`). Dùng để kiểm chứng thực nghiệm đối chứng `OCR1–OCR3` (Experiment G).
7. **Horvitz & Thompson (1952)** — *A Generalization of Sampling Without Replacement From a Finite Universe*, JASA 47(260):663–685. Cơ sở ước lượng tỷ số có trọng số xác suất nghịch đảo cho kiểm toán phân tầng.
8. **Holm (1979)** — *A Simple Sequentially Rejective Multiple Test Procedure*, Scandinavian Journal of Statistics 6(2):65–70. Hiệu chỉnh đa kiểm định theo họ so sánh cặp.
9. **Cohen (1960)** — *A Coefficient of Agreement for Nominal Scales*, Educational and Psychological Measurement 20(1):37–46. Đo mức đồng thuận kiểm toán mù hai lượt độc lập (`κ`).

---

## 18. Experimental Setup

- **Cấu hình khóa trước khi chạy:** [`configs/round11_7_experimental.json`](../../configs/round11_7_experimental.json) (được sao chép thành [`experimental-config.json`](experimental-config.json)).
- **Phần cứng UIT:** Cụm `h200node01`, phân vùng `normal`, MIG `1g.18gb` (`4 CPUs`, `24 GB RAM` mỗi job) cho Stage 2 StreetCLIP P2 FP32 deterministic + controlled frozen-control replay; CPU riêng cho tiền xử lý phụ trợ (`LSD` + `PP-OCRv5` warm/cached).
- **Quản lý bộ nhớ chống OOM (khắc phục lỗi OOM Round 11.6):** Áp dụng kiến trúc streaming theo từng slot (`4 shards × 10 slots` nạp cache Stage 2 trước, sau đó aggregator chạy dòng giải phóng bộ nhớ sau từng ảnh), giữ Peak RAM chỉ **`3.93–5.35 GB`** (dưới 25% hạn mức `24 GB`, **0 lỗi OOM**!).
- **Tái sử dụng cache:** `40/40` OneFormer cache hits, `40/40` Raw Marking Replay cache hits, `22,640` Stage 2 StreetCLIP embedding/cosine cache hits.

---

## 19. Variant Matrix

Toàn bộ 12 biến thể chính thức + 1 mốc lịch sử `B_original` chạy trên đủ 40 slot (`480` đánh giá biến thể + `40` đánh giá mốc gốc):

| Variant | Vai trò | Marking | Wide/Faded (D) | Nav UI (E) | Thin-B0 (F) | OCR (G) | Routing (H) | Vị trí Guard |
|---|---|---|---|---|---|---|---|---|
| `B_original` | Mốc production gốc | Prod | OFF | OFF | OFF | OFF | S0 | — |
| `I0` | Baseline (`V4/M0`) | M0 | OFF | OFF | OFF | OFF | S0 | — |
| `I1` | Fallback (`M4`, R11.6) | M4 | OFF | OFF | OFF | OFF | S0 | — |
| `I2` | + Wide/Low-Sat/Faded | M4 | **ON** | OFF | OFF | OFF | S0 | Pre-XAI (marking) |
| `I3` | + Navigation UI | M4 | ON | **ON** | OFF | OFF | S0 | Post-XAI |
| `I4` | + Thin-B0 | M4 | ON | ON | **ON** | OFF | S0 | Post-XAI |
| `I5` | + Non-Road OCR3 | M4 | ON | ON | ON | **OCR3** | S0 | Post-XAI |
| **`I6`** | **Primary Candidate** | **M4** | **ON** | **ON** | **ON** | **OFF** | **S3** | **Post-XAI** |
| `I7` | Primary + Optional OCR3 | M4 | ON | ON | ON | OCR3 | S3 | Post-XAI |
| `I1-T` | Đối chứng độc lập Thin | M4 | OFF | OFF | **ON** | OFF | S0 | Post-XAI |
| `I1-N` | Đối chứng độc lập UI | M4 | OFF | **ON** | OFF | OFF | S0 | Post-XAI |
| `I1-O` | Đối chứng độc lập OCR3 | M4 | OFF | OFF | OFF | **OCR3** | S0 | Post-XAI |
| `I4-P` | Đối chứng vị trí Pre-XAI | M4 | ON | ON | ON | OFF | S0 | **Pre-XAI** *(BỊ LOẠI)* |

---

## 20. Calibration and Sensitivity

Thực hiện phân tích độ nhạy OFAT (One-Factor-At-a-Time) trên 10 ảnh trọng tâm ([`parameter-sensitivity.csv`](parameter-sensitivity.csv), `fig07` Panel A) mà **không dùng kết quả để tự tinh chỉnh lại tham số đã khóa**:
- `D1_wide_paint (max_kernel_px: 97 / 129 / 193)`: diện tích mask biến thiên tuyến tính mượt (`0.78× / 1.00× / 1.60×`), cho thấy mức `129` (mặc định dùng dải `{97,129,193}` có khóa độ sáng) cân bằng giữa vạch rộng và dải nắng.
- `D2_low_sat (delta_C_min)`: `1.34× → 1.00× → 0.73×`, phản ứng đơn điệu sạch.
- `E_nav_ui (chevron_ncc)`: nhạy mạnh (`1.99× → 1.00× → 0.45×`); ngưỡng khóa cao (`0.72`) là lý do đạt **0% nhầm mũi tên vật lý**.
- `F_thin_b0 (min_signed_contrast_l)`: `1.85× → 1.00× → 0.74×`; ngưỡng khóa giúp giữ `0 px` biên núi ở `A03/C04/C08`.
- `G_ocr3 (box_thresh)`: phẳng từ primary lên high (`1.34× → 1.00× → 1.00×`), cho thấy báo động giả trên tường/cây của `PP-OCRv5` có độ tự tin cao và khó loại chỉ bằng nâng ngưỡng điểm hộp.
- `H_scene_S3 (sky_frac_max)`: ổn định 100% trên cả 3 mức ngưỡng (`B03=ineligible`, `B04=caution`, `B08/C06/D02=eligible`).

---

## 21. Independent Audit Protocol

Để khắc phục triệt để hạn chế `κ = 1.000` (cùng phiên) của Round 11.6, Round 11.7 triển khai giao thức kiểm toán mù độc lập hai tầng mới hoàn toàn:
1. **Hai tập điểm mới tách biệt (`800` điểm độc nhất, KHÔNG trộn vào ước lượng HT):**
   - **Set A — Probability Stratified (`465` điểm):** Lấy mẫu xác suất có trọng số nghịch đảo trên toàn ảnh/đường/trời, dùng cho cả ước lượng unweighted lẫn **HT-ratio estimator**.
   - **Set B — Targeted Failure (`335` điểm):** Đánh trực diện vào các vùng nhạy cảm (vạch rộng, sơn màu nhạt, vạch mờ, dây điện trên trời, vùng UI/chevron/X, hộp OCR mới). Chỉ tính unweighted.
2. **Kiểm toán cấp thành phần (`120` thành phần liên thông mới `N001–N120`):** Phủ đủ 5 nguồn (`m4_road_marking: 37`, `wide_or_faded_new: 38`, `nav_ui_pred: 18`, `ocr1_or_ocr3: 15`, `thin_b0_pred: 12`).
3. **Cách ly mù nghiêm ngặt & Đánh giá hai lượt độc lập (Pass-1 vs Pass-2):**
   - 4 subagent trực quan riêng biệt (`A01–A10`, `B01–B10`, `C01–C10`, `D01–D10`) chấm **800/800 điểm** CHỈ dựa trên ảnh gốc + tâm chữ thập mà **không được truy cập bất kỳ file CSV, mask hay tên biến thể nào**.
   - 1 subagent thứ 5 trong **ngữ cảnh hoàn toàn mới, xáo trộn thứ tự (`P001–P160`, không mang trí nhớ phiên 1)** chấm lại **160 điểm ngẫu nhiên (20%)** + **120 thành phần**!
   - **Kết quả đồng thuận trung thực (`artifact-manifest.json`):**
     - **25 lớp chi tiết:** Đồng thuận chính xác **`69.4% (111/160)`**, **Cohen's `κ = 0.6470`** (mức *Substantial Agreement* — thay thế trung thực cho con số `κ = 1.000` phi thực tế của Round 11.6!).
     - **4 nhóm thô (`TRUE_FEATURE / UI / OTHER_PROTECTED / BACKGROUND`):** Đồng thuận **`86.9% (139/160)`**.
   - **Giới hạn minh bạch:** Kiểm toán vẫn được thực hiện bởi các phiên AI độc lập có cách ly mù, **không phải** người gắn nhãn (human ground truth); vẫn tồn tại độ mơ hồ tự nhiên giữa các nhãn sát ranh như `CONCRETE_OR_CURB` vs `ASPHALT` hay `SHADOW` vs `ASPHALT`.

---

## 22. Quantitative Results (Trả lời Q18, Q26)

### Bảng tổng hợp chính 12 biến thể + `B_original` trên 40 slot B3 (`per-variant-summary.csv`)

| Variant | `E(Ω\U0)` % | `ΔE` vs `I0` (pp) | Road Edit % | Road Keep CC | Hist836 S1 Unw | Hist836 S1 HT | Hist836 Final KEEP | Hist836 S1 FPR | New800 Final KEEP | Thin Recall | UI Recall | CPU s/img | CPU-h (1,323) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B_original` | 44.54 | −12.44 | 60.59 | 2,830 | — | — | — | — | — | — | — | 0.00 | 0.00 |
| `I0` (V4/M0) | 56.98 | 0.00 | 64.43 | 2,939 | 80.5% | 86.0% | 91.5% | 64.1% | 79.6% | 61.3% | 95.5% | 0.00 | 0.00 |
| `I1` (M4) | 58.97 | +1.99 | 76.88 | **1,372** | 82.9% | 64.3% | 92.7% | **43.6%** | 48.1% | 61.3% | 79.6% | 1.77 | 0.65 |
| `I2` (+W/F) | 59.68 | +2.71 | 79.86 | 1,518 | **85.4%** | **77.5%** | **93.9%** | 47.5% | **94.4%** | 61.3% | 84.1% | 2.42 | 0.89 |
| `I3` (+UI) | 59.68 | +2.70 | 79.80 | 1,519 | **85.4%** | **77.5%** | **93.9%** | 47.5% | **94.4%** | 61.3% | 84.1% | 2.49 | 0.92 |
| `I4` (+Thin) | 59.64 | +2.66 | 79.80 | 1,519 | **85.4%** | **77.5%** | **93.9%** | 47.5% | **94.4%** | **96.8%** | 84.1% | 2.77 | 1.02 |
| `I5` (+OCR3) | 59.41 | +2.43 | 79.78 | 1,521 | 85.4% | 77.5% | 93.9% | 47.8% | 94.4% | 96.8% | 84.1% | 31.99 | 11.76 |
| **`I6` (Selected)** | **59.64** | **+2.66** | **79.80** | **1,519** | **85.4%** | **77.5%** | **93.9%** | **47.5%** | **94.4%** | **96.8%** | **84.1%** | **2.77** | **1.02** |
| `I7` (+OCR3+S3) | 59.41 | +2.43 | 79.78 | 1,521 | 85.4% | 77.5% | 93.9% | 47.8% | 94.4% | 96.8% | 84.1% | 31.99 | 11.76 |
| `I1-T` | 58.93 | +1.95 | 76.88 | 1,372 | 82.9% | 64.3% | 92.7% | 43.6% | 48.1% | **96.8%** | 79.6% | 2.05 | 0.76 |
| `I1-N` | 58.96 | +1.98 | 76.82 | 1,373 | 82.9% | 64.3% | 92.7% | 43.6% | 48.1% | 61.3% | 79.6% | 1.84 | 0.68 |
| `I1-O` | 58.74 | +1.76 | 76.85 | 1,376 | 82.9% | 64.3% | 92.7% | 43.9% | 48.1% | 61.3% | 79.6% | 30.99 | 11.39 |
| `I4-P` (Pre-XAI) | 59.60 | +2.62 | 79.80 | 1,519 | 85.4% | 77.5% | 93.9% | 47.5% | 94.4% | 96.8% | 84.1% | 2.77 | 1.02 |

### Trả lời Q18 — Integrated candidate (`I6`) bảo vệ true geographic features tốt hơn hay chỉ thay đổi editable coverage?
**BẢO VỆ TỐT HƠN RÕ RỆT ĐỒNG THỜI MỞ RỘNG MẠNH EDITABLE COVERAGE:**
- So với `I0 (V4/M0)`: `I6` vừa nâng `E` `+2.66 pp` (`Road Editable +15.37 pp`, giảm `-48.3% CC`), vừa nâng **Hist-836 S1 recall (`80.5% → 85.4%`)**, **Hist-836 Final KEEP recall (`91.5% → 93.9%`)**, **New-800 Final KEEP recall (`79.6% → 94.4%`)**, và **Thin cable recall (`61.3% → 96.8%`)**!
- So với `I1 (M4)`: `I6` nâng **Hist-836 HT-recall thêm `+13.2 pp`** (`64.3% → 77.5%`), nâng **New-800 Final KEEP recall thêm `+46.3 pp`** (`48.1% → 94.4%`), nâng **Thin cable recall thêm `+35.5 pp`**, giảm lỗi critical `K→L` trên kiểm toán mới từ `18 → 4` và `K→R` từ `11 → 7`, đồng thời **đảo ngược cú tụt `C05` của `M4`**!
- Ghi nhận trung thực hai đánh đổi: `Hist-836 HT-recall` (`77.5%`) vẫn thấp hơn `I0` (`86.0%`) do `A08#20/#2`, và `I6` có FPR cao hơn `I1` `+3.8 pp` (nhưng thấp hơn `I0` `-16.6 pp`).

### Trả lời Q26 — Variant nào có Pareto trade-off tốt nhất?
**`I6` nằm trên biên Pareto tối ưu** cho cân bằng Safety Recall × Thin Preservation × Fragmentation Reduction × Scene Routing × CPU Cost (`1.02 CPU-h`), vượt trội `I5/I7` (bị chi phối mạnh vì tốn gấp `11.5×` CPU và tăng mạnh FP trên tường/cây), vượt trội `I4-P` (bị chi phối hoàn toàn vì gây `2.75×` bất ổn định Stage 2), và vượt trội `I1` về bảo vệ vạch rộng/màu nhạt/dây điện cũng như khắc phục `C05/B04`. `I1` vẫn giữ một góc biên Pareto bảo thủ riêng (CC thấp nhất `1,372` và FPR thấp nhất `43.6%`), do đó được chọn làm **Conservative Fallback**.

---

## 23. Per-category Results

Thống kê chi tiết tỷ lệ được bảo vệ `Final KEEP` theo từng nhãn mù độc lập trên 800 điểm mới ([`per-category-metrics.csv`](per-category-metrics.csv)):

| Nhóm nhãn mù (`New-800`) | `n` | `I0` | `I1` (M4) | `I2` (+W/F) | **`I4 / I6`** | `I5 / I7` (+OCR3) | Nhận xét |
|---|---:|---:|---:|---:|---:|---:|---|
| `TRUE_LOW_SAT_COLORED_PAINT` | 11 | 36% (4/11) | 36% (4/11) | **100% (11/11)** | **100% (11/11)** | 100% | Thắng lợi lớn của `D2` |
| `TRUE_WIDE_PAINT` | 7 | 100% (7/7) | 0% (0/7) | **86% (6/7)** | **86% (6/7)** | 86% | Phục hồi 6/7 từ 0% của `M4` |
| `TRUE_YELLOW_MARKING` | 10 | 70% (7/10) | 70% (7/10) | **100% (10/10)** | **100% (10/10)** | 100% | Phục hồi tuyệt đối |
| `TRUE_WHITE_MARKING` | 16 | 94% (15/16) | 69% (11/16) | **94% (15/16)** | **94% (15/16)** | 94% | Chỉ còn `D02#5` (x=3) |
| `TRUE_PHYSICAL_ROAD_ARROW` | 5 | 100% (5/5) | 0% (0/5) | **80% (4/5)** | **80% (4/5)** | 80% | `0` mũi tên bị nhầm thành UI |
| `TRUE_CURB_PAINT` | 4 | 100% (4/4) | 100% (4/4) | 100% (4/4) | **100% (4/4)** | 100% | Bảo toàn tuyệt đối |
| `TRUE_FADED_MARKING` | 1 | 100% (1/1) | 0% (0/1) | **100% (1/1)** | **100% (1/1)** | 100% | Khôi phục bởi `D3` |
| `TRUE_OVERHEAD_CABLE_OR_THIN` | 31 | 61% (19/31) | 61% (19/31) | 61% (19/31) | **97% (30/31)** | 97% | Thắng lợi lớn của `Thin-B0` |
| `NAV_UI_ARROW_OR_CHEVRON` | 34 | 100% (34/34) | 100% (34/34) | 100% (34/34) | **100% (34/34)** | 100% | Provenance độc lập bởi `U_nav` |
| `NAV_UI_CROSSHAIR_X_OR_OVAL` | 6 | 83% (5/6) | 17% (1/6) | 50% (3/6) | **50% (3/6)** | 50% | Giới hạn đã biết (`C06`, `D03`) |
| `OTHER_PROTECTED` | 38 | 76% (29/38) | 71% (27/38) | **84% (32/38)** | **84% (32/38)** | 84% | Cao hơn cả `I0` lẫn `I1` |
| *Background:* `ASPHALT` | 230 | 59% | 23% | 46% | 47% | 47% | Giảm khóa nhầm −12 pp vs `I0` |
| *Background:* `COBBLESTONE` | 13 | 54% | 8% | 31% | 38% | 38% | Giảm mạnh khóa nhầm gạch lát |
| *Background:* `SUNLIGHT` | 30 | 63% | 47% | 90% | 90% | 90% | Đánh đổi FP của `D1/D2` |
| *Background:* `TREE_SHADOW` | 28 | 36% | 25% | 71% | 71% | 71% | Đánh đổi FP của `D2` |
| *Background:* `BUILDING_EDGE_OR_WALL` | 60 | 33% | 30% | 30% | **35%** | **70% (+35 pp FP!)** | Bằng chứng loại `OCR3` mặc định |
| *Background:* `VEGETATION_OR_TERRAIN` | 109 | 58% | 58% | 60% | **61%** | **89% (+28 pp FP!)** | Bằng chứng loại `OCR3` mặc định |

---

## 24. Per-condition and Group Analysis

Tổng hợp từ [`per-condition-metrics.csv`](per-condition-metrics.csv) và [`per-group-metrics.csv`](per-group-metrics.csv):

| Phân nhóm | `n` | `I0` E % | `I1` E % | **`I6` E %** | `ΔE` (`I6 − I0`) | `I0` RdE % | **`I6` RdE %** | `I0` CC | **`I6` CC** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Cond A — Overcast** | 10 | 50.93 | 52.11 | **51.84** | **+0.91 pp** | 59.11 | **65.67** | 450 | **255 (−43.3%)** |
| **Cond B — Light Rain** | 10 | 63.25 | 66.15 | **65.65** | **+2.39 pp** | 73.38 | **84.74** | 997 | **460 (−53.9%)** |
| **Cond C — Twilight** | 10 | 59.17 | 59.17 | **61.48** | **+2.31 pp** | 70.59 | **79.84** | 917 | **383 (−58.2%)** |
| **Cond D — Night** | 10 | 54.56 | 58.44 | **59.58** | **+5.02 pp** | 54.06 | **87.38** | 575 | **421 (−26.8%)** |
| **Group: Medium** | 20 | 53.30 | 55.43 | **55.73** | **+2.43 pp** | — | — | 1,187 | **644 (−45.7%)** |
| **Group: Tail** | 20 | 60.66 | 62.51 | **63.54** | **+2.89 pp** | — | — | 1,752 | **875 (−50.1%)** |

- **Điểm nhấn:** Lợi ích lớn nhất rơi vào **Condition D (Night: `+5.02 pp E`, Road Editable nhảy vọt `54.06% → 87.38%`, `+33.32 pp`!)** và **Tail group (`+2.89 pp E`, giảm `-50.1% CC`)** — khớp trực tiếp với sứ mệnh long-tailed augmentation của GeoCERA! Tại Condition C, `I1` từng đứng yên (`-0.004 pp`) do cú tụt `C05`, nhưng `I6` đẩy Condition C lên **`+2.31 pp`** và giảm `-58.2% CC`!

---

## 25. Fragmentation Analysis (Trả lời Q17)

### Trả lời Q17 — Integrated candidate (`I6`) giảm fragmentation bao nhiêu so với original (`B_original`), `V4` (`I0`) và `M4` (`I1`)?
Từ [`road-fragmentation.csv`](road-fragmentation.csv) và [`per-variant-summary.csv`](per-variant-summary.csv):
- **So với `B_original` (Production, `2,830 CC`):** Giảm **`−1,311 CC` (`−46.3%`)** xuống **`1,519 CC`** (`mean = 37.98 CC/ảnh`).
- **So với `I0` (`V4/M0`, `2,939 CC`):** Giảm **`−1,420 CC` (`−48.3%`, `p_holm = 0.0006`, 95% CI `[−54.0, −18.9]` CC/ảnh)**. Các ca xóa polka-dot ấn tượng nhất: `C07 (117 → 14, -88.0%)`, `B04 (166 → 27, -83.7%)`, `A06 (52 → 10, -80.8%)`, `B10 (249 → 51, -79.5%)`, `A09 (61 → 15, -75.4%)`, `D04 (165 → 42, -74.5%)`, `B09 (165 → 47, -71.5%)`, `C03 (293 → 106, -63.8%)`.
- **So với `I1` (`M4`, `1,372 CC`):** Tăng nhẹ **`+147 CC` (`+10.7%`, `p_holm = 0.081`, không có ý nghĩa thống kê ở mức `α = 0.05`)** — đây là cái giá rất nhỏ để đổi lấy việc khôi phục `+46.3 pp` recall trên vạch rộng/màu nhạt/mờ (`48.1% → 94.4%`) và `+13.2 pp` HT-recall!

---

## 26. Module Interaction Analysis (Trả lời Q16)

So sánh trực tiếp các đối chứng độc lập (`I1-T`, `I1-N`, `I1-O`) và chuỗi cộng dồn (`I0 → I1 → I2 → I3 → I4 → I5 → I6 → I7`) cùng đối chứng vị trí `I4-P`:
- **Tính cộng tính gần như hoàn hảo ở tầng Post-XAI:** `ΔE(I1-T − I1) = −0.039 pp` giống hệt `ΔE(I4 − I3) = −0.039 pp`; `ΔE(I1-N − I1) = −0.008 pp` giống hệt `ΔE(I3 − I2) = −0.008 pp`; `ΔE(I1-O − I1) = −0.224 pp` giống hệt `ΔE(I5 − I4) = −0.224 pp`! Điều này khẳng định **3 guard hậu-XAI hoàn toàn không gây nhiễu chéo hay triệt tiêu lẫn nhau**.

### Trả lời Q16 — Pre-XAI guard (`I4-P`) và Post-XAI guard (`I4/I6`) khác nhau thế nào về segmentation quality, region geometry và final permissions?
| Chỉ số ổn định Stage 2 (`xai-stability-summary.csv`) | `I4 / I6` (**Post-XAI**) | `I4-P` (**Pre-XAI**) | Tỷ lệ (`I4-P / I4`) |
|---|---:|---:|---:|
| Tổng vùng Stage 2 | 1,391 | 1,417 | `1.02×` |
| Vùng thay đổi hình học | 220 | **318** | **`1.45×`** |
| Số vùng bị chẻ nhỏ (`Split`) | 36 | **87** | **`2.42×`** |
| Mean `\|Δu\|` | 0.1731 | **0.2292** | **`1.32×`** |
| **Số vùng lật permission (`Permission Flips`)** | **12** | **33** | **`2.75×` tệ hơn!** |
| **Số lần băng ngưỡng (`Threshold Crossings`)** | **12** | **34** | **`2.83×` tệ hơn!** |
| Số vùng đổi bộ 32 control | 76 | **144** | **`1.89×` tệ hơn!** |
| Hist-836 / New-800 / Thin Recall | 93.9% / 94.4% / 96.8% | 93.9% / 94.4% / 96.8% | **0% lợi ích thêm!** |

**Kết luận dứt khoát:** `I4-P` bị loại bỏ hoàn toàn; toàn bộ additive guards (`U_nav`, `Thin-B0`, tùy chọn `OCR3`) **phải giữ ở Post-XAI**.

---

## 27. Final Permission Safety (Trả lời Q19, Q20)

### Bất biến an toàn & Ma trận chuyển đổi 3×3 (`I6` vs `I0` trên `Ω\U0`, [`permission-transitions.csv`](permission-transitions.csv))
- **Bất biến bất khả xâm phạm (`immutable-protection-audit.csv`):** **`480/480` lượt đánh giá PASS (`0` vi phạm `U_0`, `0` vi phạm `P_other_T1`, `0` vi phạm `P_text_orig`)**.
- **Ma trận chuyển đổi pixel 3×3 (`I6` vs `I0`):**
  - `KEEP → KEEP`: `15.114M px` | **`KEEP → LIGHT`**: `0.641M px` | **`KEEP → INPAINT`**: `0.478M px`
  - `LIGHT → KEEP`: `0.030M px` | `LIGHT → LIGHT`: `12.456M px` | `LIGHT → INPAINT`: `0.199M px`
  - `INPAINT → KEEP`: `0.087M px` | `INPAINT → LIGHT`: `0.213M px` | `INPAINT → INPAINT`: `8.516M px`

### Trả lời Q19 — Bao nhiêu vùng Stage 1 giải phóng thực sự trở thành editable sau Stage 2?
- Đối với `I6`: Stage 1 giải phóng tổng cộng **`1,059,853 px`** (`raw_s1_released_px`) khỏi lớp độc quyền vạch đường `I0`; sau Stage 2 XAI, **`918,968 px` (`86.71%`)** thực sự chuyển hóa thành editable (`LIGHT` hoặc `INPAINT`), còn **`140,885 px` (`13.29%`)** vẫn bị Stage 2 XAI giữ lại ở `KEEP` (điển hình `A02`, `A04`, `C10`). (Ở `I1/M4`, tỷ lệ chuyển hóa thấp hơn — `824,884 / 1,106,331 = 74.56%` — chủ yếu vì cú lật `C05` chặn lại!)

### Trả lời Q20 — Bao nhiêu pixel thay đổi permission gián tiếp?
- Đối với `I6`: Tổng cộng **`200,823 px`** chuyển gián tiếp `KEEP → LIGHT/INPAINT` (chủ yếu là lòng đường mở khóa có lợi ở `D06` và `D10`), và **`31,614 px`** chuyển gián tiếp `LIGHT/INPAINT → KEEP` (so với `172,566 px` ở `I1` do cú tụt `C05`!).
- **Danh sách đầy đủ và trung thực các điểm critical regression của `I6` (`critical-regressions.csv`):**
  - **Trên Hist-836 (`7 K→L`, `1 K→R`):**
    - `KEEP → LIGHT` (7 trực tiếp): `A08#2` (bó vỉa vàng), `A08#20` (lõi ngựa vằn sờn đáy ảnh), `A09#5` (vạch tim mờ), `B07#22` (vạch đỗ mờ), `C09#7/#15/#20` (gờ tường đá bị GDINO gán nhầm road marking).
    - `KEEP → INPAINT` (1 gián tiếp): **`B09#4`** (`(708,343)`, vạch đứt xa hợp nhất topo vào `d_s4_road_000`).
  - **Trên New-800 (`4 K→L`, `7 K→R`, `1 L→R`):**
    - `KEEP → LIGHT` (4 trực tiếp): `A08#5` (lõi ngựa vằn rộng), `B07#6` (góc mũi tên), `C01#5/#6` (`OTHER_UI` sát mép dưới).
    - `KEEP → INPAINT` (7 trực tiếp): `B03#5/#6` (sàn bảo tàng — **đã bị `S3 = ineligible` chặn hoàn toàn**), `B05#5` (`OTHER_UI` mép dưới phải), `C06#5/#6` (dấu `X` mờ Street View), **`D02#5`** (`(3,520)` điểm sát biên ảnh x=3), `D05#6` (rìa xa giữa dòng xe máy).
    - `LIGHT → INPAINT` (1 gián tiếp): `D03#18` (dấu `X` mờ khi đường đèo lật `L→R`).
  - *(So sánh: `I1/M4` có tới `18 K→L` và `11 K→R` trên New-800 — `I6` đã loại bỏ 18/29 lỗi nặng này, đặc biệt xóa sạch các lỗi `INPAINT` trên vạch đường của `B09#23, D02#16, D05#19`!)*

![Transition Matrix and Direct vs Indirect](figures/fig05_transitions_and_direct_indirect.png)

---

## 28. Stage 2 Stability Diagnostics (Experiment J — Trả lời Q21, Q22, Q23, Q24, Q25)

Chi tiết từng bảng đối chiếu nằm trong [`xai-diagnostics/`](xai-diagnostics/README.md).

- **Trả lời Q21 (`C05`):** Không phải lỗi Stage 1 mà là **độ nhạy Stage 2** (`r0007`: `142k → 250k px`, `IoU = 0.5674`; `u(I0) = 0.000 → u(I1, frozen_ctrl) = 0.766 (LIGHT) → u(I1, new_ctrl) = 1.102 (KEEP)`). Trong `I2/I6`, chỉnh mask nhẹ `0.9%` (`248k px`) hạ `u` xuống `0.557 (LIGHT)`, đảo ngược hoàn toàn hồi quy `−14.8 pp` của `I1` thành `+11.1 pp` vs `I0` (`+25.9 pp` vs `I1`)! Xem [`xai-diagnostics/C05_case_study.md`](xai-diagnostics/C05_case_study.md).
- **Trả lời Q22 (`D06`):** Mặt đường bê tông `r0001` chỉ đổi `+2.6%` diện tích (`92,781 → 95,208 px`, `IoU = 0.8829`), nhưng `u` rơi từ `1.951 (KEEP) → 1.068 (frozen_ctrl, KEEP) → 0.701 (new_ctrl, LIGHT)`, mở khóa `+10.0 pp E` ở `I1` (`+8.1 pp` ở `I6`). Xem [`xai-diagnostics/D06_case_study.md`](xai-diagnostics/D06_case_study.md).
- **Trả lời Q23 (Vai trò của geometry, merging, control realization & threshold crossing):**
  - Controlled Frozen-Control Replay xác định rõ tỷ trọng: **`Δ_geometry` chi phối ~70%** (`69.5%` ở `C05`, `70.7%` ở `D06`), còn **`Δ_control_realization` chi phối ~30%** (`30.5%` ở `C05`, `29.3%` ở `D06`) — nhưng chính `30%` từ đổi bộ control lại là **tác nhân quyết định đẩy điểm băng qua ngưỡng cứng `τ_keep = 1.0`** ở cả hai ca!
  - Hợp nhất thành phần (`too_small → merged`) là cơ chế độc lập gây hồi quy gián tiếp ngay cả khi `Δu = 0.000` (như `B09#4`).
- **Trả lời Q24 (Các vùng hình dạng đổi rất ít `IoU >= 0.85` nhưng `u` hoặc permission đổi mạnh):** Phát hiện **`29` vùng ở `I1`**, **`30` vùng ở `I2/I6`** và **`45` vùng ở `I4-P`** ([`xai-diagnostics/high-sensitivity-regions.csv`](xai-diagnostics/high-sensitivity-regions.csv)), điển hình: `D06 r0001` (`IoU=0.883, Δu=-1.250, KEEP→LIGHT`), `A08 d_s4_sidewalk_000` (`IoU=0.9999, Δu=+0.680`), `A02 r0002` (`IoU=0.957, Δu=+0.535`), `A06 d_s4_sky_002` (`I4-P: split, KEEP→LIGHT`).
- **Trả lời Q25 (Bằng chứng XAI đang bảo vệ quá mức mặt đường/vật thể phổ biến):** **CÓ BẰNG CHỨNG RÕ RÀNG!** Trên các ảnh `A02`, `A04`, `C10`, `D06 (I0)` và `D10 (I0/I1)`, những mặt đường nhựa/bê tông trơn không hề có vạch sơn hay chữ viết đặc thù vẫn bị XAI gán `u >= 1.0 (KEEP)` (khiến `140,885 px` mặt đường đã làm sạch ở Stage 1 bị chặn hoàn toàn thành `0%` chuyển hóa ở `A02/A04/C10`), trong khi một thay đổi nhỏ `< 3%` diện tích ở `D06` hoặc `D10` đủ làm điểm `u` sụp xuống dưới `0.7`! Đây là trọng tâm nghiên cứu số 1 cho Round 12 XAI.

![XAI Stability and Per-Slot Heatmap](figures/fig06_xai_stability_and_heatmap.png)

---

## 29. Paired Statistical Comparisons

Trích xuất từ [`paired-comparisons.csv`](paired-comparisons.csv) (permutation test `10,000` lần + bootstrap 95% CI + hiệu chỉnh Holm-Bonferroni theo họ trên mẫu số chung `Ω\U0`, `n = 40`):

| Họ kiểm định | So sánh | Metric | `Δ Mean` | 95% Bootstrap CI | `p_perm_holm` | Kết luận |
|---|---|---|---:|---|---:|---|
| `vs_baselines` | **`I6 − I0`** | `E(Ω\U0)` | **+2.66 pp** | `[+1.36, +4.18] pp` | **`0.0006`** | Tăng có ý nghĩa thống kê rất cao |
| `vs_baselines` | **`I6 − I0`** | `Road Editable` | **+15.37 pp** | `[+8.66, +23.28] pp` | **`0.0006`** | Tăng rất mạnh |
| `vs_baselines` | **`I6 − I0`** | `Road Keep CC` | **−35.50 CC/ảnh** | `[−53.98, −18.87]` | **`0.0006`** | Giảm phân mảnh rất mạnh |
| `incremental_chain` | `I1 − I0` | `E(Ω\U0)` | +1.99 pp | `[+0.51, +3.57] pp` | `0.0408` | Có ý nghĩa thống kê |
| `vs_baselines` | `I4 − I1` | `E(Ω\U0)` | +0.67 pp | `[−0.44, +2.39] pp` | `0.9809` | Không khác biệt có ý nghĩa (do bù trừ `C05/D10` vs `B10/D06`) |
| `vs_baselines` | `I4 − I1` | `Road Keep CC` | +3.68 CC/ảnh | `[+0.45, +7.48]` | `0.0810` | Xu hướng tăng nhẹ, chưa vượt ngưỡng `0.05` |
| `independent_controls` | `I1-T − I1` | `E(Ω\U0)` | −0.039 pp | `[−0.081, −0.007] pp` | `0.0004` | Chi phí diện tích cực nhỏ |
| `independent_controls` | `I1-N − I1` | `E(Ω\U0)` | −0.008 pp | `[−0.015, −0.003] pp` | `0.0124` | Chi phí diện tích gần như bằng 0 |
| `independent_controls` | `I1-O − I1` | `E(Ω\U0)` | −0.224 pp | `[−0.354, −0.116] pp` | `0.0004` | Chi phí mất editable lớn nhất do FP tường/cây |
| `independent_controls` | `I4-P − I4` | `E(Ω\U0)` | −0.034 pp | `[−0.079, −0.001] pp` | `0.0889` | Kém ổn định Stage 2 gấp `2.75×` |

---

## 30. Visual Results (Direct 40/40 Review & 18 Visual Highlights)

Toàn bộ **40/40 ảnh** đã được kiểm tra trực quan trực tiếp qua các bảng so sánh 12 khung (`boardC_downstream.jpg` gồm `Original | B_orig | V4/I0 | M4/I1 | I6 | Stage 1 Released | Actual Recovery | Direct K→L | Direct K→R | Indirect S2 | XAI-Only KEEP | Critical Regression Overlay`) cùng 17 ảnh phóng đại native 1:1 và lưu chi tiết với 40 giải thích tiếng Việt duy nhất tại [`visual-review.csv`](visual-review.csv):

- **`STRONGLY_IMPROVED`: 14/40** (`A01, A06, B02, B03, B04, B08, C01, C03, C05, C07, D01, D02, D09, D10`)
- **`IMPROVED`: 11/40** (`A05, A07, A09, B01, B06, B07, C02, C04, D04, D05, D08`)
- **`NEUTRAL`: 7/40** (`A02, A03, A04, A10, C08, C10, D07`)
- **`CONDITIONAL`: 7/40** (`A08, B05, B09, B10, C09, D03, D06`)
- **`STAGE1_REGRESSION`: 1/40** (`C06`)
- **`STAGE2_REGRESSION`: 0/40** *(trên `I6`; lưu ý `I1` có hồi quy Stage 2 nặng trên `C05` đã được `I6` đảo ngược)*
- **`SAFETY_REGRESSION`: 0/40** *(0 vi phạm bất biến; các điểm lọt cụ thể như `B09#4`, `C06#5/#6` được phân loại nghiêm ngặt ở `CONDITIONAL` / `STAGE1_REGRESSION`)*

### 18 Visual Highlights tiêu biểu (bao gồm Thắng lợi, Trung tính, Có điều kiện và Hồi quy)

1. **`A08` (Costa Rica — `CONDITIONAL` | Wide Zebra & Low-Sat Green Bike Lane):** `E: 60.7% → 67.5% (I1) → 66.0% (I6, +5.3 pp)`, `CC: 84 → 95`. `I6` khôi phục thành công làn xe đạp xanh lá `A08#10 (LIGHT → KEEP)` và nhiều phần sọc trắng, nhưng lõi vạch ngựa vằn sờn đáy ảnh (`A08#20`, `New#5`) và điểm bó vỉa vàng `A08#2` vẫn dừng ở `LIGHT`.
   - Boards: [Board C](boards/A08_boardC_downstream.jpg) · [Board B](boards/A08_boardB_preservation.jpg) · Crops 1:1: [A08#10 Bike Lane](crops/highlight_A08_pt10_bikelane.jpg) · [A08#20 Zebra](crops/highlight_A08_pt20_zebra.jpg) · [A08#2 Curb](crops/highlight_A08_pt2_curb.jpg)
   ![A08#10 Low-Sat Bike Lane](crops/highlight_A08_pt10_bikelane.jpg)

2. **`C05` (Northern Mariana Islands — `STRONGLY_IMPROVED` | Stage 2 Reversal + Powerline Grid):** `E: 66.1% (I0) → 51.3% (I1, -14.8 pp!) → 77.2% (I6, +11.1 pp vs I0, +25.9 pp vs I1)`, `CC: 215 → 85`. `I6` đảo ngược hoàn toàn cú tụt Stage 2 của `M4` và dùng `Thin-B0` khóa chặt `3,990 px` dây điện trên trời! Giới hạn: minh họa độ nhạy cao của `τ_keep = 1.0`.
   - Boards: [Board C](boards/C05_boardC_downstream.jpg) · [Board A](boards/C05_boardA_stage1.jpg) · Crop 1:1: [C05 Wires & Road](crops/highlight_C05_wires_and_road.jpg)
   ![C05 Wires and Road](crops/highlight_C05_wires_and_road.jpg)

3. **`D02` (United Arab Emirates — `STRONGLY_IMPROVED` | Yas Marina Teal Track Paint + Underpass S3):** `E: 33.7% → 32.7%`, `CC: 61 → 27 (-55.7%)`. `D2` (`4,021 px`) khóa liền mạch dải sơn xanh ngọc đặc trưng mà cả `I0` lẫn `I1` đều để rỗ lỗ xanh lá `INPAINT`, `U_nav` khóa hai chevron, và `S3` phân loại đúng `eligible/underpass` cho Night (`D`). Giới hạn: 1 điểm sát mép ảnh trái (`D02#5` tại `x=3`) lọt `INPAINT`.
   - Boards: [Board C](boards/D02_boardC_downstream.jpg) · [Board B](boards/D02_boardB_preservation.jpg) · Crop 1:1: [D02 Teal Border](crops/highlight_D02_teal_border.jpg)
   ![D02 Yas Marina Teal Track Paint](crops/highlight_D02_teal_border.jpg)

4. **`B09` (Åland — `CONDITIONAL` | Dashed Highway Cleanup vs Indirect `B09#4`):** `E: 66.7% → 67.9% (+1.3 pp)`, `CC: 165 → 47 (-71.5%)`. Xóa sạch 118 đốm polka-dot, giữ sắc mọi vạch đứt gần/trung cảnh và khóa `947 px` dây điện, nhưng vạch đứt xa `B09#4 (708,343)` bị lộ gián tiếp `KEEP → INPAINT` do hợp nhất vào `d_s4_road_000`.
   - Boards: [Board C](boards/B09_boardC_downstream.jpg) · Crops 1:1: [B09 Dashed Lines](crops/highlight_B09_dashed_lines.jpg) · [B09#4 Distant Dash](crops/highlight_B09_pt4_distant_dash.jpg)
   ![B09#4 Distant Dash](crops/highlight_B09_pt4_distant_dash.jpg)

5. **`C06` (Puerto Rico — `STAGE1_REGRESSION` | Missed Translucent Nav X + Shadow FP):** `E: 39.2% → 38.7% (-0.5 pp)`, `CC: 15 → 19`. Ca hồi quy Stage 1 trung thực: `U_nav` bỏ sót dấu `X` bán trong suốt (`C06#5/#6 KEEP → INPAINT`) và `D2` khóa nhầm `7,724 px` mặt đường trong bóng râm (ngay cả `OCR3` ở `I7` cũng bị lọt `16,217 px`).
   - Boards: [Board C](boards/C06_boardC_downstream.jpg) · Crop 1:1: [C06 Nav X](crops/highlight_C06_nav_x.jpg)
   ![C06 Nav X Regression](crops/highlight_C06_nav_x.jpg)

6. **`D06` (Guatemala — `CONDITIONAL` | Stage 2 High-Sensitivity Cliff + Wide-White Sunlight FP):** `E: 74.6% → 84.6% (I1) → 82.7% (I6, +8.1 pp)`, `CC: 13 → 33`. Thay đổi chỉ `+2.6%` diện tích đường gây `Δu = -1.250 (KEEP → LIGHT)`; ở `I6`, `D1` tạo `17,034 px` FP trên dải bê tông nắng gắt rìa phải.
   - Boards: [Board C](boards/D06_boardC_downstream.jpg) · Crop 1:1: [D06 Stage 2 Flip](crops/highlight_D06_stage2_trans.jpg)
   ![D06 Stage 2 Transition](crops/highlight_D06_stage2_trans.jpg)

7. **`B06` (Réunion — `IMPROVED` | `PUB RESTO` Storefront + Double Yellow Lines + Overhead Cables):** `E: 79.2% → 79.1%`, `CC: 9 → 8`. Vạch đôi vàng và chữ `PUB RESTO` giữ nguyên `KEEP`, đồng thời `Thin-B0` khóa thêm `1,148 px` dây điện trên trời.
   - Boards: [Board C](boards/B06_boardC_downstream.jpg) · Crop 1:1: [B06 PUB RESTO](crops/highlight_B06_pub_resto.jpg)
   ![B06 PUB RESTO](crops/highlight_B06_pub_resto.jpg)

8. **`C07` (Dominican Republic — `STRONGLY_IMPROVED` | Five Parallel Cables + 88% CC Reduction):** `E: 87.4% → 89.0% (+1.6 pp)`, `CC: 117 → 14 (-88.0%)`. `Thin-B0` bảo vệ cao nhất cả tập (`6,014 px`), `U_nav` khóa hai chevron, xóa gần sạch polka-dot mặt đường.
   - Boards: [Board C](boards/C07_boardC_downstream.jpg) · Crop 1:1: [C07 Five Cables](crops/highlight_C07_five_cables.jpg)
   ![C07 Five Cables](crops/highlight_C07_five_cables.jpg)

9. **`C09` (Isle of Man — `CONDITIONAL` | Stone Retaining Wall Accidental Marking Loss):** `E: 77.5% → 77.5%`, `CC: 77 → 48 (-37.7%)`. Xóa nhiễu ven đường và bảo vệ dây điện (`369 px`), nhưng 3 điểm gờ tường đá (`C09#7/#15/#20`) chuyển `KEEP → LIGHT` do lỗi phân loại gốc của GDINO.
   - Boards: [Board C](boards/C09_boardC_downstream.jpg) · Crops 1:1: [C09#15 Wall](crops/highlight_C09_pt15_wall.jpg) · [C09#7 Wall](crops/highlight_C09_pt7_wall.jpg)
   ![C09#15 Stone Retaining Wall](crops/highlight_C09_pt15_wall.jpg)

10. **`D05` (Vietnam — `IMPROVED` | Motorbike Traffic & Faded Lane Stripe Recovery):** `E: 58.3% → 60.8% (+2.5 pp)`, `CC: 128 → 71 (-44.5%)`. `I6` nối lại vạch đứt cạnh xe máy bị đứt vụn ở `M4` (xóa lỗi `INPAINT` trên vạch), giữ nguyên người đi xe máy và khóa `964 px` dây điện; ghi nhận 1 điểm rìa xa `New#6`.
    - Boards: [Board C](boards/D05_boardC_downstream.jpg) · Crop 1:1: [D05 Vietnam Road](crops/highlight_D05_vietnam_road.jpg)
    ![D05 Vietnam Road](crops/highlight_D05_vietnam_road.jpg)

11. **`A06` (North Macedonia — `STRONGLY_IMPROVED`):** `E: 70.1% → 70.4% (+0.3 pp)`, `CC: 52 → 10 (-80.8%)`, `Thin-B0 = 4,837 px` bảo vệ trọn hệ thống dây điện cắt ngang trời. [Board C](boards/A06_boardC_downstream.jpg) · [Crop](crops/A06_geo_preserve.jpg)
12. **`B02` (Palestine — `STRONGLY_IMPROVED`):** `E: 53.9% → 68.4% (+14.5 pp)`, xóa rừng chấm polka-dot trên bãi xe rộng; còn dấu `X` mờ bên phải chưa có detector. [Board C](boards/B02_boardC_downstream.jpg) · [Crop](crops/B02_seg_improve.jpg)
13. **`B03` (China — `STRONGLY_IMPROVED` Routing):** `S3 = ineligible/indoor` chặn chính xác bảo tàng trong nhà. [Board C](boards/B03_boardC_downstream.jpg)
14. **`B04` (Hong Kong — `STRONGLY_IMPROVED`):** `E: 57.0% → 59.2% (+2.2 pp)`, `CC: 166 → 27 (-83.7%)`, và `S3 = caution/partially_covered_outdoor` giải oan cho cầu vượt đi bộ. [Board C](boards/B04_boardC_downstream.jpg)
15. **`B10` (Estonia — `CONDITIONAL`):** `CC: 249 → 51 (-79.5%)`, `E: 55.1% → 57.4% (+2.3 pp)`, nhưng `D1` tạo `13,557 px` FP trên dải nắng gắt bên phải (`-1.8 pp` so với `I1`). [Board C](boards/B10_boardC_downstream.jpg)
16. **`C03` (Lebanon — `STRONGLY_IMPROVED`):** `E: 62.4% → 72.9% (+10.5 pp)`, `CC: 293 → 106 (-63.8%)`, dọn sạch mặt đường lát gạch đô thị. [Board C](boards/C03_boardC_downstream.jpg)
17. **`D01` (Macao — `STRONGLY_IMPROVED`):** Mức tăng lớn nhất cả tập (`E: 64.3% → 80.8%, +16.4 pp`), giải phóng toàn bộ lòng đường bóng râm trong khi giữ sắc từng vạch đứt/qua đường. [Board C](boards/D01_boardC_downstream.jpg)
18. **`D10` (Ecuador — `STRONGLY_IMPROVED`):** Bước nhảy lớn thứ hai (`E: 23.0% → 37.6%, +14.6 pp`), mở khóa toàn bộ đường quốc lộ sang `LIGHT` trong khi giữ sắc nét vạch liền trắng và vạch sơn lề đường; cùng ca đối chứng **`A03` (Greenland — `NEUTRAL`)** đạt `0 px` FP trên núi đá. [D10 Board C](boards/D10_boardC_downstream.jpg) · [A03 Board C](boards/A03_boardC_downstream.jpg)

---

## 31. Failure Cases

Tổng hợp trung thực 5 dạng thất bại còn lại của `I6` ([`failure-cases.csv`](failure-cases.csv)):
1. **Dấu `X` điều hướng bán trong suốt (`C06#5/#6`, `D03#18`):** `U_nav` chỉ kích hoạt trên chevron trắng (`crosshair_x_px = 0`), chưa bắt được `X` mờ độ tương phản thấp.
2. **Lõi vạch ngựa vằn bản rất rộng đã mòn (`A08#20`, `New#5`) và vạch mờ cực yếu (`A09#5`, `B07#22`):** Vẫn dừng ở `LIGHT` (không bị `INPAINT`).
3. **Báo động giả của `D1/D2` trên dải bê tông/nhựa nắng gắt (`D06: 17,034 px`, `B10: 13,557 px`, `C06: 7,724 px`, `B03` sàn bóng):** Đánh đổi nội tại của lọc trắc quang rộng/low-sat.
4. **Hợp nhất topo gián tiếp ở vạch đứt rất xa (`B09#4`, `KEEP → INPAINT`) và biên ảnh (`D02#5` tại `x=3`):** Chưa thể triệt tiêu hoàn toàn bằng bộ lọc đơn ảnh mà không bóp nghẹt lại mặt đường.
5. **Lỗi gán nhãn semantic gốc của GDINO (`C09#7/#15/#20` gờ tường đá):** Thuộc tầng nhận diện vật thể T1 chứ không thuộc tầng vạch đường.

---

## 32. Efficiency and GPU Accounting (Trả lời Q28)

### Thống kê toàn bộ 10 Slurm GPU Jobs trên UIT (tính đủ cả 4 job debug lỗi — [`gpu-accounting.csv`](gpu-accounting.csv))

| Slurm Job ID | Tên Job | Trạng thái | MIG Profile | CPU / RAM | Elapsed | Peak RAM | GPU-hours | Ghi chú |
|---|---|---|---|---|---:|---:|---:|---|
| `522827` | `r117-smoke` | `FAILED` | `1g.18gb` | 4 / 24G | 00:00:47 | 2.19 GB | 0.0131 | Thiếu import `evaluate_revised_overlap_gate` |
| `522828` | `r117-smoke` | `FAILED` | `1g.18gb` | 4 / 24G | 00:02:41 | 4.03 GB | 0.0447 | Kiểm tra parity `I0` bắt đúng lệch `crn_seed_stream` |
| `522829` | `r117-smoke` | `FAILED` | `1g.18gb` | 4 / 24G | 00:05:24 | 4.18 GB | 0.0900 | `KeyError: ious → iou_to_region` trong isolated replay |
| `522830` | `r117-smoke` | **`COMPLETED`** | `1g.18gb` | 4 / 24G | 00:03:27 | 3.65 GB | 0.0575 | **6/6 smoke PASS** (`I0=6/6, I1=6/6`, 0 vi phạm) |
| `522831` | `r117-shard-0of4` | **`COMPLETED`** | `1g.18gb` | 4 / 24G | 00:09:15 | 4.59 GB | 0.1542 | Shard 0/4 (10 slots cached) |
| `522832` | `r117-shard-1of4` | **`COMPLETED`** | `1g.18gb` | 4 / 24G | 00:10:01 | 4.79 GB | 0.1669 | Shard 1/4 (10 slots cached) |
| `522833` | `r117-shard-2of4` | **`COMPLETED`** | `1g.18gb` | 4 / 24G | 00:11:52 | 5.35 GB | 0.1978 | Shard 2/4 (10 slots cached) |
| `522834` | `r117-shard-3of4` | **`COMPLETED`** | `1g.18gb` | 4 / 24G | 00:06:15 | 4.52 GB | 0.1042 | Shard 3/4 (10 slots cached) |
| `522835` | `r117-run` | `FAILED` | `1g.18gb` | 4 / 24G | 00:00:48 | 2.41 GB | 0.0133 | Early return ảnh không đường thiếu key `wide_paint_dilated` |
| `522837` | `r117-run` | **`COMPLETED`** | `1g.18gb` | 4 / 24G | 00:07:27 | 3.93 GB | 0.1242 | **40/40 aggregator + replay PASS (`22,640` cache hits)** |
| **TỔNG CỘNG** | **10 jobs (6 OK, 4 failed)** | — | `1g.18gb` | — | **57m 57s** | **5.35 GB** | **`0.9658 GPU-h`** | **Completed: `0.8047`, Failed: `0.1611 GPU-h`** |

*(Thư mục staging tạm `/datastore/binhvp/BuiTrongTan/GeoCERA/diagnostics/r11_7_stage` và `/tmp/geocera-r11-7-*` trên UIT đã được dọn sạch sau khi tải và xác minh SHA-256 gói export; giữ nguyên toàn bộ shared cache).*

### Trả lời Q28 — Chi phí thực tế ước tính của integrated candidate (`I6`) cho 1,323 nguồn training pool là bao nhiêu?
Tách biệt rõ chi phí thực nghiệm (`0.9658 MIG-18GB GPU-h` + `~0.33 CPU-h` đo OCR warm/LSD cho 40 ảnh) khỏi **chi phí dự phóng tăng thêm (incremental) cho 1,323 nguồn**:
- **`I6` (Primary, Pure-CV Stage 1 mới + Routing S3, KHÔNG OCR):** **`2.774 s/ảnh` = `1.019 CPU-giờ` tổng cộng** (`M4: 1.770s + Wide/Faded: 0.652s + Nav UI: 0.068s + Thin-B0 [LSD 0.136s + filter 0.148s]: 0.284s`), **`0.00 GPU-giờ` tăng thêm** cho Stage 1 (chạy song song 8 core CPU mất dưới **8 phút** cho toàn bộ 1,323 ảnh!).
- **`I1` (Conservative Fallback):** `1.770 s/ảnh` = **`0.650 CPU-giờ`**.
- **`I5 / I7` (nếu bật `OCR3` CPU warm `29.12 s/ảnh`):** `31.989 s/ảnh` = **`11.756 CPU-giờ`** (gấp **`11.5×`** so với `I6`!).

![Parameter Sensitivity and Computational Cost](figures/fig07_sensitivity_and_cost.png)

---

## 33. Candidate Selection (Trả lời Q27, Q29)

### Trả lời Q27 — Module nào nên giữ mặc định, module nào optional, module nào nên loại?
- **GIỮ MẶC ĐỊNH trong `I6` (`selected-candidate.json`):**
  1. **`M4` Road Marking Refinement** (`−53.3% CC`, `+12.4 pp` Road Editable).
  2. **`Wide / Low-Sat / Faded Paint` (`D1+D2+D3`)** (nâng `New-800 Final KEEP` từ `48.1% → 94.4%`, `Hist-836 HT` từ `64.3% → 77.5%`, đảo ngược cú tụt `C05` và bảo vệ sơn xanh ngọc `D02`).
  3. **`Navigation UI Guard` (`U_nav`, Post-XAI)** (`0%` nhầm mũi tên vật lý, `3,052 px` khóa mới, `+0.025 CPU-h`).
  4. **`Thin-B0` (`Post-XAI`)** (nâng recall dây mảnh `61.3% → 96.8%`, `0 px` FP biên núi, chỉ `-0.04 pp E` và `+0.05 CPU-h`).
  5. **`Scene Eligibility S3` (Routing-only)** (`B03=ineligible`, `B04=caution`, `D02=underpass`, 0 thay đổi pixel).
- **GIỮ DỰ PHÒNG BẢO THỦ (`conservative-fallback.json`):** **`I1` (`M4`)** — chỉ dùng nếu kiểm chứng trên 120–200 ảnh mới ở Round 11.8 phát hiện FP nắng gắt của `D1/D2` vượt ngưỡng cho phép.
- **XẾP LOẠI OPTIONAL (KHÔNG bật mặc định):** **`OCR3` (`I5/I7`)** — quá đắt trên CPU (`+10.70 CPU-h`), FP nặng trên tường/cây và rò rỉ `C06`.
- **LOẠI BỎ DỨT KHOÁT:** **`I4-P` (Pre-XAI placement)** — gây bất ổn Stage 2 gấp `2.75×` mà `0%` lợi ích recall; và **`S1` (`D3` không có `caution`)** — loại oan `B04`.

### Trả lời Q29 — Stage 1 đã đủ điều kiện để chuyển sang generalization validation Round 11.8 chưa?
**CÓ — ĐỦ ĐIỀU KIỆN ĐỂ ĐÓNG BĂNG `I6` VÀ CHUYỂN SANG ROUND 11.8 (VỚI TRẠNG THÁI `CONDITIONAL`, CHƯA PROMOTE CORE).**
Lý do bằng chứng rõ ràng: (1) mọi đánh giá sai lệch Round 11.6 đã được hiệu đính; (2) toàn bộ 480 lượt đánh giá đạt `0` vi phạm bất biến; (3) `I6` vượt trội đồng thời trên editable coverage (`+2.66 pp`, `p_holm=0.0006`), fragmentation (`-48.3%`), marking/thin/routing safety và chỉ tốn `1.02 CPU-h` cho 1,323 ảnh; (4) tiếp tục tinh chỉnh thêm trên đúng 40 ảnh phát triển sẽ gây **overfitting nguy hiểm** vào 40 ảnh cũ thay vì đo khả năng tổng quát hóa thật.

---

## 34. Limitations

1. **40 ảnh B3 là tập phát triển (development set), KHÔNG phải tập kiểm định độc lập unseen.** Kết quả tích cực của `I6` cần được kiểm chứng không tinh chỉnh trên 120–200 ảnh mới ở Round 11.8.
2. **Đánh giá mù thực hiện bởi nhiều phiên AI độc lập (`κ = 0.647` 25 lớp, `86.9%` 4 nhóm thô), chưa phải human ground truth.**
3. **Chưa đo chất lượng ảnh sinh Stage 3 hay độ chính xác classifier downstream Phase 6** — cải thiện mask Stage 1 không đồng nghĩa tự động cải thiện độ chính xác định vị.
4. **Còn các ca hạn chế cục bộ chưa giải quyết hoàn toàn:** dấu `X` mờ Street View (`C06`, `D03`), lõi ngựa vằn rộng mòn nặng (`A08#20`), FP nắng gắt của `D1/D2` (`D06`, `B10`), và độ nhạy ngưỡng `τ_keep = 1.0` của Stage 2 XAI (`C05`, `D06`, `D10`).

---

## 35. Proposed Round 11.8 Validation Protocol (PROPOSAL ONLY — CHƯA TRIỂN KHAI)

> **Lưu ý:** Mục này CHỈ là đề xuất thiết kế thực nghiệm. Không có bất kỳ ảnh mới nào được chọn, xem trước hay chạy thử trong Round 11.7.

1. **Đóng băng cấu hình tuyệt đối (Zero-Tuning Freeze):**
   - Khóa ứng viên **`I6`** (cùng `I0` baseline và `I1` fallback để đối chiếu 3 chiều) đúng theo [`selected-candidate.json`](selected-candidate.json) và [`configs/round11_7_experimental.json`](../../configs/round11_7_experimental.json) (SHA-256 ghi trong [`artifact-manifest.json`](artifact-manifest.json)). **Tuyệt đối cấm sửa bất kỳ ngưỡng nào sau khi xem dữ liệu Round 11.8.**
2. **Mẫu kiểm định mới (`120–200` ảnh nguồn độc nhất từ training pool):**
   - **Loại trừ 100%** 40 ảnh phát triển và **tuyệt đối không chạm** tập validation/test chính thức.
   - **Phân tầng đa dạng (Stratified by unique source):** bao phủ đủ `Head / Medium / Tail`, địa lý đa châu lục, cùng 14 nhóm cảnh khó: `Urban`, `Rural`, `Road-heavy`, `No-road`, `Forest`, `Mountain`, `Indoor`, `Underpass`, `Dense text`, `Thin wires`, `Wide markings`, `Low-saturation paint`, `Strong shadows`, `Low-light scenes`, `UI overlays`.
3. **Giao thức đánh giá & kiểm toán:**
   - Chạy `I0` vs `I1` vs `I6` trên 3 mẫu số chung (`Ω\U0`, `Ω\U1`, `Ω`), kiểm tra 100% bất biến an toàn (`0` vi phạm).
   - Lấy mẫu xác suất phân tầng (HT-ratio) kết hợp kiểm toán mù độc lập hai lượt (khuyến khích bổ sung 10–20% mẫu kiểm định bởi con người nếu có điều kiện).
4. **Ngưỡng chấp nhận (Acceptance Gates để chuyển sang cân nhắc tích hợp core):**
   - **An toàn bất biến:** `0` vi phạm `U_0`, `P_other_T1`, `P_text_orig`.
   - **Recall bảo vệ (Final KEEP):** `I6 ≥ I0 − 1.0 pp` trên Probability Set (HT & unweighted), và `Thin Recall ≥ 90%`, `Nav UI physical-arrow FP = 0%`.
   - **Hiệu quả phân mảnh & Editable:** Giảm `Road Keep CC ≥ 35%` vs `I0` (`p_holm < 0.01`), tăng `Road Editable ≥ +8 pp`, và `D1/D2` sunlight FP trên nền khô không vượt `+8 pp` so với `I1`.
   - **Routing S3:** `Recall ≥ 90%` với cảnh `indoor` và không loại oan cảnh ngoài trời có cầu vượt/rừng.
5. **Dự trù tài nguyên UIT:** Với `160` ảnh mới (3 variants: `I0`, `I1`, `I6`), dự kiến **~`0.12 CPU-h`** cho Stage 1 mới + **~`1.8–2.5 MIG-18GB GPU-h`** cho OneFormer + StreetCLIP P2 Stage 2.

---

## 36. Proposed Questions for Round 12 XAI (Trả lời Q30)

### Trả lời Q30 — Cần kiểm chứng những giả thuyết nào ở Round 12 XAI?
Từ bằng chứng định lượng của Experiment J (`C05`, `D06`, `B09`, `D10` và `A02/A04/C10`), đề xuất 5 giả thuyết cốt lõi cho Round 12 XAI:
1. **H12.1 (Control Invariance):** Thay đổi cơ chế sinh seed control từ `mask_sha256` (nhạy từng pixel) sang seed dựa trên khung bao thô/định danh vùng cha có triệt tiêu được `~30%` biến động `Δu_control` đã làm lật `C05` và `D06` không?
2. **H12.2 (Soft/Continuous Thresholding vs Cliff Effect):** Thay ngưỡng cứng bậc thang `τ_keep = 1.0` bằng biên chuyển tiếp mềm hoặc ước lượng khoảng tin cậy bootstrap trên 32 controls có loại bỏ được hiện tượng nhảy vách `IoU > 0.85` lật toàn bộ mặt đường không?
3. **H12.3 (Over-Protection of Plain Roads):** Vì sao StreetCLIP gán `u >= 1.0` cho những mặt đường nhựa/đất trơn hoàn toàn thiếu tín hiệu địa lý đặc thù (`A02`, `A04`, `C10`, `D06 I0`, `D10 I0`) — có phải do hiệu ứng che mờ diện tích lớn làm đổi ngữ cảnh bối cảnh ảnh (context shift) chứ không phải bằng chứng địa lý thực sự?
4. **H12.4 (Topological Isolation & `too_small` Merging):** Làm thế nào để chính sách Conservative Missing-Evidence không tạo ra hồi quy gián tiếp kiểu `B09#4` khi các mảnh `too_small` hợp nhất vào vùng `INPAINT`?
5. **H12.5 (Photometric Soft Keep):** Kiểm chứng lại giả thuyết cho phép điều chỉnh ánh sáng (`LIGHT`) trên các vùng nền phổ biến có bằng chứng cấu trúc trung bình nhưng bằng chứng trắc quang thấp.

---

## 37. Reproduction Instructions

```bash
# 1. Tái lập Experiment A (Round 11.6 Forensic Errata) trên máy local
python scripts/refinement_round11_6_errata.py --append-r6-readme

# 2. Chạy toàn bộ unit + integration tests Round 11.7
pytest -q tests/unit/test_round11_7_experimental.py tests/integration/test_round11_7_integration.py

# 3. Chạy đầy đủ 40 slot trên UIT (4 MIG 18GB shards + streamed aggregator + controlled replay)
# Xem script Slurm chuẩn LF: scripts/uit_round11_7.sh

# 4. Tổng hợp bảng thống kê, Holm-Bonferroni, audit summaries và manifest checksum
python scripts/refinement_round11_7.py finalize \
  --r11-7-config configs/round11_7_experimental.json \
  --report-dir reports/phase5-refinement-round11-7 \
  --selected-variant I6 --fallback-variant I1

# 5. Tạo 120 comparison boards, 17 mandatory crops, 7 figures & interactive offline index.html
python scripts/refinement_round11_7_gallery.py \
  --report-dir reports/phase5-refinement-round11-7 \
  --selected-variant I6 --fallback-variant I1
```

---

## 38. Artifact Index

| Nhóm | Đường dẫn | Mô tả |
|---|---|---|
| **Báo cáo & Gallery** | [`README.md`](README.md), [`index.html`](index.html), [`gallery-validation.json`](gallery-validation.json) | Báo cáo 39 mục + giao diện tương tác offline (zero CDN, JS checked) |
| **Cấu hình & Ứng viên** | [`experimental-config.json`](experimental-config.json), [`selected-candidate.json`](selected-candidate.json), [`conservative-fallback.json`](conservative-fallback.json), [`reproducibility-manifest.json`](reproducibility-manifest.json), [`artifact-manifest.json`](artifact-manifest.json) | Cấu hình khóa, ứng viên `I6`, dự phòng `I1`, log compute và SHA-256 mọi file |
| **Hiệu đính Round 11.6** | [`errata-round11-6/`](errata-round11-6/README.md) | 13 file chẩn đoán pháp y `B09#4`, `C09`, `A08` HT weight, reliability |
| **Metrics & Thống kê** | [`locked-slots.csv`](locked-slots.csv), [`baseline-parity.csv`](baseline-parity.csv), [`per-slot-metrics.csv`](per-slot-metrics.csv), [`per-variant-summary.csv`](per-variant-summary.csv), [`per-category-metrics.csv`](per-category-metrics.csv), [`per-condition-metrics.csv`](per-condition-metrics.csv), [`per-group-metrics.csv`](per-group-metrics.csv), [`paired-comparisons.csv`](paired-comparisons.csv), [`parameter-sensitivity.csv`](parameter-sensitivity.csv), [`candidate-pareto.csv`](candidate-pareto.csv) | Toàn bộ bảng tổng hợp 480 đánh giá + Holm-Bonferroni + OFAT |
| **Audit từng Module** | [`module-contribution.csv`](module-contribution.csv), [`guard-overlap.csv`](guard-overlap.csv), [`independent-provenance.csv`](independent-provenance.csv), [`road-marking-audit.csv`](road-marking-audit.csv), [`wide-paint-audit.csv`](wide-paint-audit.csv), [`faded-paint-audit.csv`](faded-paint-audit.csv), [`navigation-ui-audit.csv`](navigation-ui-audit.csv), [`thin-structure-audit.csv`](thin-structure-audit.csv), [`ocr-audit.csv`](ocr-audit.csv), [`scene-eligibility.csv`](scene-eligibility.csv), [`road-fragmentation.csv`](road-fragmentation.csv) | Phân rã provenance 15 lớp, chồng lấn và đánh giá riêng từng module |
| **An toàn & Kiểm toán mù** | [`permission-transitions.csv`](permission-transitions.csv), [`direct-release-audit.csv`](direct-release-audit.csv), [`indirect-release-audit.csv`](indirect-release-audit.csv), [`critical-regressions.csv`](critical-regressions.csv), [`immutable-protection-audit.csv`](immutable-protection-audit.csv), [`historical-audit-summary.csv`](historical-audit-summary.csv), [`blinded-audit-points.csv`](blinded-audit-points.csv), [`blinded-audit-annotations.csv`](blinded-audit-annotations.csv), [`blinded-double-annotations.csv`](blinded-double-annotations.csv), [`blinded-audit-summary.csv`](blinded-audit-summary.csv), [`component-level-audit.csv`](component-level-audit.csv), [`targeted-failure-audit.csv`](targeted-failure-audit.csv), [`visual-review.csv`](visual-review.csv), [`failure-cases.csv`](failure-cases.csv) | 4-layer safety audit, 800 điểm mới + 160 pass-2 + 120 thành phần + 40/40 review |
| **Chẩn đoán Stage 2 XAI** | [`xai-diagnostics/`](xai-diagnostics/README.md), [`stage2-recomputation.csv`](stage2-recomputation.csv), [`xai-stability-summary.csv`](xai-stability-summary.csv) | Case studies `C05`, `D06`, `B09` và controlled frozen-control replay |
| **Hiệu năng & Hình ảnh** | [`runtime-profile.csv`](runtime-profile.csv), [`gpu-accounting.csv`](gpu-accounting.csv), `figures/` (7 PNG), `boards/` (120 JPG), `crops/` (137 JPG), `viz/` (40 slot overlays) | Toàn bộ hình ảnh và kế toán tài nguyên đầy đủ |

---

## 39. Git and Test Verification

- **Unit & Integration Tests Round 11.7:** `16/16 PASSED` (`tests/unit/test_round11_7_experimental.py` + `tests/integration/test_round11_7_integration.py`).
- **Full Tracked Suite trên UIT locked core env:** `297 passed, 2 skipped, 0 failed` (không vô hiệu hóa bất kỳ test cũ nào).
- **Gallery Validation:** `gallery-validation.json` báo `all_checks_pass = true` (`40/40` slots, `120/120` boards, `17/17` mandatory crops, `7/7` figures, `0` missing assets, `0` CDN), `node --check` trên inline `<script>` trả exit code `0`.
- **Phạm vi Git:** Tách riêng thành 2 commit độc lập (Commit 1: Errata Round 11.6; Commit 2: Round 11.7 Implementation, Tests & Report), bảo toàn 100% core pipeline, 4 tài liệu dự án chính, `configs/base.json`, `configs/r42.json`, các artifact lịch sử và toàn bộ công việc Phase 6 của người dùng.
