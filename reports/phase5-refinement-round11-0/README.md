# GeoCERA — Phase 5 Generation Refinement Round 11.0
## Nghiên cứu Khả thi Soft Keep & Kiểm toán Bằng chứng Quang trắc Phản thực (40 Slot B3 Đã Khóa)

> [!IMPORTANT]
> **Trạng thái & Phạm vi:** Đây là **nghiên cứu khả thi và kiểm toán chẩn đoán phản thực** (`experiment_id = phase5-refinement-round11-0-soft-keep-feasibility`, `algorithm_version = round11-0-v1`) trên đủ **40 slot B3 đã khóa** (`A01–A10, B01–B10, C01–C10, D01–D10`).
> - **Baseline chính thức giữ nguyên:** `R4.2 — Bounded Adaptive Strength` (không thay đổi core pipeline, `configs/base.json`, `configs/r42.json`, Hard Keep, quyền `K/L/R`, hay bất kỳ artifact lịch sử nào).
> - **Toàn bộ ảnh probe làm thay đổi vùng `K` đều được gắn nhãn rõ là `DIAGNOSTIC PROBE ONLY (NOT OFFICIAL)`** và không thuộc pool sinh ảnh chính thức.
> - **0 lượt inference mới** cho SD1.5 Inpainting, ControlNet Depth, GroundingDINO, SAM2, DiffusionRenderer và SOLO.
> - **Kết luận điều hành (Q10):** **NO-GO** cho việc triển khai Soft Keep toàn cục (`K -> L`) ở giai đoạn này. Nút thắt lớn nhất của `K` là vùng **chưa được Stage 1 phân đoạn (`33.84%` diện tích non-UI, chiếm `54.23%` tổng `K`)** và cơ chế `Light-only (h_i)` hiện tại gần như bất động (`0.036 EV`, `Δgap = -0.006 EV`) trên vùng `L` đã mở sẵn (`22.81%` non-UI), trong khi trần diện tích `K_xai_candidate` an toàn về mặt quang trắc chỉ đạt **`2.50%` non-UI** (`1.51%` ở ngưỡng chặt `u_photo <= 0.5`).

---

## Mục lục nhanh & Tài nguyên trực quan

- **Gallery HTML tương tác (40/40 slot, slider so sánh trước/sau, zoom native 1:1, thang màu cố định):** [index.html](index.html)
- **7 biểu đồ khoa học:** [fig1](figures/fig1_k_decomposition_by_condition.png) · [fig2](figures/fig2_blur_vs_photo_quadrants.png) · [fig3](figures/fig3_photometric_dose_response.png) · [fig4](figures/fig4_soft_keep_coverage_by_class.png) · [fig5](figures/fig5_x_vs_f_and_p2_vs_p3_sensitivity.png) · [fig6](figures/fig6_shadow_coverage_and_edge_preservation.png) · [fig7](figures/fig7_illumination_vs_geo_tradeoff.png)
- **Dữ liệu CSV & Tái lập:**
  - **E1 (Phân rã `K`):** [e1-per-slot.csv](e1-per-slot.csv) · [e1-by-condition-group.csv](e1-by-condition-group.csv) · [e1-by-class.csv](e1-by-class.csv) · [e1-by-parent.csv](e1-by-parent.csv) · [e1-cause-overlaps.csv](e1-cause-overlaps.csv)
  - **E2 (Quang trắc phản thực):** [e2-per-region-ev.csv](e2-per-region-ev.csv) · [e2-region-summary.csv](e2-region-summary.csv) · [e2-quadrant-summary.csv](e2-quadrant-summary.csv) · [e2-source-stats.csv](e2-source-stats.csv) · [e2-representative-gpu-metrics.csv](e2-representative-gpu-metrics.csv)
  - **E3 (CCR & Bóng đổ):** [e3-per-slot.csv](e3-per-slot.csv) · [e3-quantile-sensitivity.csv](e3-quantile-sensitivity.csv) · [e3-shadow-coverage.csv](e3-shadow-coverage.csv)
  - **E4 (Relighting vật lý):** [e4-surfaces.csv](e4-surfaces.csv) · [e4-per-slot-probes.csv](e4-per-slot-probes.csv) · [e4-paired-stats.csv](e4-paired-stats.csv)
  - **Kiểm tra trực quan, Kế toán GPU & Reproducibility:** [visual-review.csv](visual-review.csv) · [gpu-accounting.csv](gpu-accounting.csv) · [reproducibility.json](reproducibility.json)
- **Mã nguồn thực nghiệm & Cấu hình khóa trước:** [round11_0_experimental.json](../../configs/round11_0_experimental.json) · [round11_0.py](../../src/geocera/experimental/round11_0.py) · [test_round11_0_experimental.py](../../tests/unit/test_round11_0_experimental.py) · [refinement_round11_0.py](../../scripts/refinement_round11_0.py) · [refinement_round11_0_gallery.py](../../scripts/refinement_round11_0_gallery.py) · [uit_round11_0.sh](../../scripts/uit_round11_0.sh)

---

## 1. Động lực, Cơ sở Khoa học & Ranh giới Phương pháp

Trong các vòng tinh chỉnh Round 5–10.2, `R4.2` tạo ra bầu trời và khí quyển hợp lý nhưng vẫn bộc lộ hạn chế về tính đồng nhất ánh sáng tiền cảnh: bóng nắng gắt ban ngày vẫn tồn tại trên mặt tiền/mặt đường trong Overcast (`A`), Twilight (`C`) và Night (`D`). Round 11.0 kiểm chứng trực tiếp giả thuyết cốt lõi của **Soft Keep**:

> *Một vùng quan trọng đối với nhận diện địa lý khi bị làm mờ cấu trúc ($u_{\text{blur}} > 1$) có thể vẫn cho phép điều chỉnh ánh sáng đơn thuần mà không làm suy giảm đáng kể bằng chứng địa lý hay không — và biên độ hưởng lợi thực tế của việc mở khóa vùng này lớn đến đâu?*

Để giữ tính trung thực khoa học, bảng dưới đây tách bạch rạch ròi ba lớp nguồn gốc phương pháp:

| Lớp phương pháp | Thành phần cụ thể trong Round 11.0 | Nguồn / Trạng thái |
|---|---|---|
| **(A) Kế thừa trực tiếp từ tài liệu khoa học & GeoCERA Core** | 1. **Meaningful Perturbation** (Fong & Vedaldi, ICCV 2017): đo mức đóng góp bằng sự suy giảm điểm số khi can thiệp có kiểm soát theo vùng.<br>2. **Cross Color Ratios — CCR** trong miền log linear RGB (Das et al., *PIE-Net*, CVPR 2022): $D_{RG}(p,q) = \log(R_p+\varepsilon)-\log(G_p+\varepsilon)-\log(R_q+\varepsilon)+\log(G_q+\varepsilon)$ bất biến với hệ số chiếu sáng vô hướng cục bộ.<br>3. **Paired Lit/Shade Region Verification** (Guo et al., CVPR 2011 / TPAMI 2013): chỉ ước lượng bóng đổ khi cùng vật liệu (chromaticity), cùng kết cấu và hình học liên tục.<br>4. **Physics-prior photometric invariance** (Lengyel et al., *CIConv*, ICCV 2021) & **Diffuse Intrinsic Decomposition / Shadow Shading** (Careaga & Aksoy, SIGGRAPH Asia 2024; Lee et al., *PhaSR*, CVPR 2026; Zhu et al., *IntrinsicWeather*, CVPR 2026 Highlight; Gong et al., *SPL*, WACV 2026): tách biến đổi chiếu sáng tần số thấp khỏi cấu trúc/vật liệu tần số cao.<br>5. **GeoCERA Core Stage 1–3**: phân vùng `s2_rows`, hiệu chuẩn `core_calibrate()` cho $u_{\text{blur}}$, tiền xử lý StreetCLIP `P2` (`prepare_image` letterbox) và `P3` (3-crop từ Round 10.2; cấm `P0` center crop), làm mượt biên địa lý vào trong $f_{\text{rad}} = 3\text{ px}$ tại `1536×662`. | Đã công bố / đã khóa trong repo |
| **(B) Suy ra từ mô hình tạo ảnh vật lý** | Trên bề mặt khuếch tán phẳng đồng nhất vật liệu $A(p)$ dưới ánh sáng môi trường $E_{\text{amb}}$ và ánh sáng mặt trời trực tiếp có hệ số che khuất $V(p)\in[0,1]$:<br>$$X(p) = A(p)\cdot\big[E_{\text{amb}} + V(p)\,E_{\text{sun}}\big],\qquad r = \max\!\left(0,\,\frac{\operatorname{median}(Y_{\text{lit}})}{\operatorname{median}(Y_{\text{shade}})} - 1\right)$$<br>Điều chỉnh tỷ lệ nắng trực tiếp còn lại $\rho \in \{1.0, 0.5, 0.0\}$ cho ra phép biến đổi tỷ lệ tuyến tính cục bộ:<br>$$I_\rho(p) = F(p)\cdot\frac{1 + \rho\,r\,V(p)}{1 + r\,V(p)}$$<br>với $\rho=1.0$ là đồng nhất bit-exact ($I_{1.0}\equiv F$) và $\rho=0.0$ triệt tiêu hoàn toàn thành phần $V(p)E_{\text{sun}}$. | Suy diễn trực tiếp từ mô hình Lambertian 2-nguồn sáng |
| **(C) Đề xuất chẩn đoán mới của Round 11.0 (chưa phải core)** | 1. **E1:** Phân rã thứ bậc tuyệt đối rời nhau của `K` (9 nguyên nhân theo thứ tự nghiêm ngặt nhất trước), tách riêng `K_hard_unsegmented`, `K_hard_unknown_empty`, `K_semantic`, `K_xai_sky`, `K_xai_candidate`.<br>2. **E2:** Can thiệp phơi sáng tuyến tính $X_{\text{photo}}(i,d)=X\cdot 2^{d\cdot f(M_i)}$ trên $d\in\{-1.0,-0.5,0,+0.5,+1.0\}$ EV cho cả `X` và `F`, hiệu chuẩn trên 4–8 vùng đối chứng dịch chuyển tránh `UI ∪ T1`: $\tau_{\text{photo}}=\max(10^{-4}, Q_{0.90}(|\Delta_{\text{ctrl}}|))$, $u_{\text{photo}}=\max(0, m(Z)-m(Z_{\text{photo}}))/\tau_{\text{photo}}$ và $u_{\text{photo,abs}}=|m(Z)-m(Z_{\text{photo}})|/\tau_{\text{photo}}$.<br>3. **E3:** Proxy biên bóng đa manh mối (`G_luma` mạnh + `E_CCR` yếu + `G_depth` liên tục + không thuộc `B_sem` + không tối/cháy sáng) với lưới nhạy cảm 3×3 khóa trước.<br>4. **E4:** So sánh ghép cặp `Physical (ρ=0.5, 0.0)` với `R4.2`, `Light-only h_i` trên cùng miền, và đối chứng **`Uniform Exposure Matched`** khớp chính xác `mean |Δlog2 Y|`, bổ sung kiểm chứng độc lập bằng **log-luminance Harris + ZNCC** (không phụ thuộc StreetCLIP). | Probe thực nghiệm, khóa trước khi chạy |

---

## 2. Trả lời trực diện Q1–Q10

### Q1. Trong vùng `K` hiện tại, phần nào thực sự là `K_xai_candidate` có thể hưởng lợi từ Soft Keep?

**Trả lời ngắn:** **Rất nhỏ.** `K_xai_candidate` chỉ chiếm **`7.12%` tổng pixel `K`** (`8.39%` trung bình theo nguồn; median **`3.21%`**) và chỉ tương đương **`4.44%` tổng diện tích non-UI** (median **`1.78%`**, chỉ xuất hiện ở **24/40 slot**). Ngược lại, **`K_hard` chiếm `80.06%` của `K`** — trong đó riêng **vùng chưa được Stage 1 phân đoạn (`K_hard_unsegmented`) chiếm tới `54.23%` tổng `K` (`33.84%` toàn bộ diện tích non-UI)**, lớn gấp **7.6 lần** toàn bộ `K_xai_candidate`.

![Figure 1 — Phân rã vùng K theo điều kiện A/B/C/D](figures/fig1_k_decomposition_by_condition.png)

**Kiểm chứng tái tạo bit-exact:** `reconstructs_K_bit_exact = True` trên **40/40 slot** (tổng 9 thành phần rời nhau khớp chính xác `23,813,032 / 23,813,032` pixel `K`). Lưu ý phân biệt mẫu số: tính trên toàn ảnh (`40,673,280 px`), `K` chiếm `58.55 ± 16.03%`; loại `UI` (`2,505,440 px` = `6.16%` toàn ảnh), phân hoạch chính xác `100.00%` diện tích non-UI (`38,167,840 px`) gồm `K_non_ui = 55.83 ± 17.08%`, `L = 22.81%`, `R = 21.37%`.

| Phạm vi | n | `K` / non-UI (gồm UI) | `L` / non-UI | `R` / non-UI | `K_hard` / `K` | `K_sem` / `K` | `K_xai` / `K` | `K_cand` / `K` (Mean / Med / IQR) | `K_cand` / non-UI (Mean / Med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All** | **40** | **62.39 ± 17.08%** | **22.81%** | **21.37%** | **80.06%** | **9.75%** | **10.19%** | **8.39% / 3.21% / 9.63%** | **4.44% / 1.78%** |
| Cond A (Overcast) | 10 | 63.57 ± 15.12% | 23.14% | 19.86% | 68.21% | 15.05% | 16.74% | 12.98% / 6.07% / 20.53% | 6.70% / 4.33% |
| Cond B (Light Rain) | 10 | 69.10 ± 18.58% | 20.41% | 17.06% | 90.65% | 2.05% | 7.31% | 5.12% / 0.24% / 2.99% | 3.16% / 0.19% |
| Cond C (Twilight) | 10 | 60.07 ± 11.61% | 20.15% | 26.34% | 83.55% | 7.32% | 9.13% | 8.39% / 3.51% / 6.07% | 4.56% / 2.13% |
| Cond D (Night) | 10 | 56.82 ± 21.54% | 27.53% | 22.21% | 77.83% | 14.58% | 7.58% | 7.05% / 2.45% / 10.29% | 3.35% / 1.32% |
| Tail | 20 | 59.48 ± 14.41% | 22.07% | 25.01% | 83.25% | 5.79% | 10.96% | 9.23% / 3.89% / 9.63% | 4.68% / 2.17% |
| Medium | 20 | 65.30 ± 19.33% | 23.54% | 17.72% | 76.86% | 13.71% | 9.43% | 7.54% / 0.56% / 8.54% | 4.20% / 0.26% |

**Phân rã gộp 9 nguyên nhân rời nhau trên toàn bộ 40 slot (`23,813,032 px` thuộc `K`):**

| Nguyên nhân (thứ tự nghiêm ngặt) | Tổng pixel | % của tổng `K` | % của non-UI | Chi tiết taxonomy thực tế |
|---|---:|---:|---:|---|
| `K_hard_unsegmented` | **12,914,329** | **54.23%** | **33.84%** | Nền, tường đá, bờ kè, cầu vượt, mặt đường/tòa nhà không được Stage 1 phủ |
| `K_semantic` | 2,835,535 | 11.91% | 7.43% | `mountain` (`2,211,209 px`) + `soil` (`624,326 px`) |
| `K_hard_ui` | 2,505,440 | 10.52% | — (UI) | Overlay giao diện Google Street View & copyright |
| `K_hard_t1` | 1,710,799 | 7.18% | 4.48% | Vạch kẻ đường, biển báo, chữ viết, cột điện + halo giãn nở `protected_seg` |
| **`K_xai_candidate`** | **1,695,246** | **7.12%** | **4.44%** | `road` (528k), `house` (520k), `tree` (386k), `vegetation` (221k), `building` (40k); `sidewalk`/`storefront` = 0 |
| `K_hard_person_vehicle` | 1,037,057 | 4.35% | 2.72% | `car`, `bus`, `motorcycle`, `pedestrian` |
| `K_hard_unknown_empty` | 654,692 | 2.75% | 1.72% | Nhãn ghép GroundingDINO không thuộc `EDITABLE`: `unknown:building house` (595,998 px) & `unknown:tree vegetation` (58,694 px) |
| `K_xai_sky` | 459,934 | 1.93% | 1.21% | `sky` / `cloud` bị XAI khóa (`u_blur > 1`) |
| `K_hard_missing_evidence` | 0 | 0.00% | 0.00% | Không có vùng nào thiếu dữ liệu B3 evidence |

**Độ mơ hồ chồng lấn đa vùng trong `K_candidate`:** `98.85%` (`1,675,761 / 1,695,246 px`) là đơn nghĩa (không chồng lấn nhiều tile Stage 2; chỉ `19,485 px = 1.15%` chồng lấn đa vùng, trong đó `19,484 px` chồng lấn `keep` vs `non-keep`). Chồng lấn nguyên nhân thô lớn nhất là `c_t1 ∩ c_s1_editable_raw` (`1,068,855 px`, chủ yếu là vạch đường/biển báo nằm trên đường/nhà) và `c_unknown_empty ∩ c_s1_editable_raw` (`206,470 px`) — khẳng định chính sách ưu tiên nguyên nhân nghiêm ngặt nhất hoạt động nhất quán.

---

### Q2. Giả thuyết cốt lõi: Bao nhiêu vùng có `u_blur > 1` nhưng `u_photo` thấp?

**Trả lời ngắn:** **Đúng một phần (khoảng một nửa số vùng), nhưng không đủ để coi mọi `K_xai` là an toàn quang trắc — và trần diện tích thu được rất hẹp.**
Trên **368 vùng Stage 2** (`53` vùng có $u_{\text{blur}} > 1$, gồm **`40` vùng thuộc `K_xai_candidate`** và `13` vùng `sky/cloud`), tương quan hạng giữa $u_{\text{blur}}$ và $u_{\text{photo,worst}}$ là **dương yếu đến trung bình** trên `P2` (source-level mean Spearman $\bar{\rho} = +0.2767$, `p_holm = 0.0028` trên `X`; $\bar{\rho} = +0.1940$, `p_holm = 0.0369` trên `F`; LOSO cùng dấu 100%). Điều đó xác nhận cấu trúc (blur) và quang trắc (exposure) **tách biệt đáng kể**, nhưng **vẫn có 42–49% vùng High-Blur (P2) vượt ngưỡng $u_{\text{photo}} > 1.0$**!

![Figure 2 — Biểu đồ phân tán 4 góc phần tư u_blur vs u_photo](figures/fig2_blur_vs_photo_quadrants.png)
![Figure 4 — Phân bố diện tích K_xai và phân tách quang trắc theo lớp ngữ nghĩa](figures/fig4_soft_keep_coverage_by_class.png)

| Tham chiếu & Tiền xử lý | Tập vùng | Ngưỡng | `HB / HP` | `HB / LP` (Soft Keep Target) | `LB / HP` | `LB / LP` | `NA` | `P(Low Photo \| High Blur)` | Diện tích `K_cand` thỏa điều kiện (% non-UI) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `X`, `P2` (chính) | All (368) | `worst_b10` ($\le 1.0$) | 22 | **31** | 73 | 191 | 51 | **58.5%** | 23/40 vùng · `906,739 px` (**2.38%**) |
| `X`, `P2` (chính) | All (368) | `worst_b05` ($\le 0.5$) | 36 | **17** | 143 | 121 | 51 | **32.1%** | 12/40 vùng · `624,735 px` (**1.64%**) |
| `F`, `P2` (chính) | All (368) | `worst_b10` ($\le 1.0$) | 26 | **27** | 72 | 192 | 51 | **50.9%** | 20/40 vùng · `953,992 px` (**2.50%**) |
| `F`, `P2` (chính) | Clean only (252) | `worst_b10` ($\le 1.0$) | 23 | **21** | 59 | 149 | 0 | **47.7%** | — |
| `F`, `P2` (chính) | All (368) | `worst_b05` ($\le 0.5$) | 38 | **15** | 142 | 122 | 51 | **28.3%** | 12/40 vùng · `575,249 px` (**1.51%**) |
| `F`, `P2` (chính) | All (368) | `abs_worst_b10` (2 phía) | 33 | **20** | 113 | 151 | 51 | **37.7%** | 15/40 vùng · `680,917 px` (**1.78%**) |
| `F`, `P2` (chính) | All (368) | `median_b10` | 9 | **44** | 16 | 248 | 51 | **83.0%** | — |
| `X`, `P3` (3-crop) | All (368) | `worst_b10` ($\le 1.0$) | 14 | **39** | 70 | 194 | 51 | **73.6%** | 27/40 vùng · `1,294,670 px` (**3.39%**) |
| `F`, `P3` (3-crop) | All (368) | `worst_b10` ($\le 1.0$) | 17 | **36** | 66 | 198 | 51 | **67.9%** | 24/40 vùng · `1,322,325 px` (**3.46%**) |

**Phân tách theo lớp ngữ nghĩa (`F, P2, worst_b10`):** `building` (`2/2 = 100%` LP), `cloud` (`3/5 = 60.0%`), `house` (`8/15 = 53.3%`), `road` (`2/4 = 50.0%`), `sky` (`4/8 = 50.0%`), `tree` (`8/18 = 44.4%`), `vegetation` (`0/1 = 0.0%`). Trên **1,472 probe không-không trên `F, P2`**: `0` probe vô hình trong tensor (`invis = 0`), `0` probe chạm sàn `tau_photo = 1e-4` (`floor = 0`), nhưng có `5` ca đảo dấu margin (`margin_sign_flip = 5`, so với `42` trên `X, P2` và `0` trên `P3`), `140` ca giảm hạng target (tệ nhất tụt `59` bậc trên `P2`, `6` bậc trên `P3`), `52` ca clipping > 5% (so với `241` trên `X` do `F` đã được giảm phơi sáng trước bởi `T`).

![Figure 3 — Đường cong đáp ứng liều lượng quang trắc theo EV](figures/fig3_photometric_dose_response.png)

Trên **40 cặp probe đại diện ±1.0 EV (`e2-representative-gpu-metrics.csv`)**, phép đổi phơi sáng cục bộ giữ rất cao các chỉ số cấu trúc toàn ảnh (`DINOv3 F→P = 0.9928` ở `-1 EV` và `0.9910` ở `+1 EV`; `Depth F→P = 0.9978 / 0.9969`), nhưng **Harris 2px repeatability** chỉ còn `0.718 / 0.724` và **ZNCC match rate** `0.625 / 0.630` do thay đổi tương phản tại biên vùng và clipping (`preClip = 5.88%` ở `+1 EV`, `0.00%` ở `-1 EV`).

---

### Q3. Bộ phát hiện biên bất biến quang trắc (E3: PIE-Net CCR + manh mối đồng hành) đáng tin đến đâu?

**Trả lời ngắn:** **Hữu ích như bộ lọc bảo vệ cấu trúc (đặc biệt trên `T1`), nhưng còn nhiều hạn chế làm bộ phát hiện bóng đổ đơn lẻ trên ảnh đường phố.**
- **Điểm mạnh (Case 3 — Bảo vệ `T1`):** Trong vùng `T1` (biển báo, vạch kẻ đường, chữ viết), **`96.50%` (median `99.82%`)** các biên luminance mạnh được phân loại đúng là `material_edge`, không bị nhầm thành bóng đổ — nhờ sự kết hợp của `E_CCR`, `G_depth` và `B_sem`.
- **Hạn chế lớn nhất (Achromatic & Bóng đen):** Trên toàn bộ 40 ảnh, `14.35 ± 9.28%` pixel non-UI là achromatic (`sat < 0.08`, chủ yếu mặt đường nhựa, bê tông, tường xám) và `5.56 ± 3.97%` là vùng tối (`Y < 0.02`). Hậu quả là **`42.53 ± 25.95%`** toàn bộ pixel `shadow_edge_all` (mức chính `Q_luma=0.85, Q_ccr=0.50`) rơi vào vùng **achromatic**, nơi CCR không còn phân biệt chắc chắn giữa bóng đổ và vạch/vật liệu xám-trắng! Điển hình là **`D06` (Guatemala)**: bóng nhà đen gắt đổ ngang đường bê tông xám rơi vào `flag_dark` / `material_edge` nên bị E3/E4 bỏ sót.
- **Độ nhạy với ngưỡng quantile 3×3:** Khi quét lưới khóa trước $Q_{\text{luma}} \in \{0.80,0.85,0.90\} \times Q_{\text{ccr}} \in \{0.40,0.50,0.60\}$, tỷ lệ `shadow_edge` biến thiên tới **18.6 lần** (từ `0.09%` ở `0.90/0.40` tới `1.67%` ở `0.80/0.60`, mức chính `0.85/0.50` đạt `0.48 ± 0.39%`), trong khi `material_edge` ổn định hơn (`10.26% – 20.86%`, mức chính `15.52 ± 1.06%`). Vì vậy E3 **chỉ là proxy tự động để sàng lọc**, không thể thay thế ground-truth bóng đổ.

---

### Q4. Bóng đổ tự động nằm ở đâu trên `K_hard / K_semantic / K_candidate / L / R`?

**Trả lời ngắn:** **Phần lớn biên bóng đổ nằm trong `K_hard` (`60.20%`) và `L` (`23.65%`), chỉ `6.48%` nằm trong `K_candidate`.**
- Trên toàn bộ **40 ảnh** (automated shadow-edge proxy — **không phải nhãn người**):
  - **`K_hard`: `60.20%`** (median `62.82%`) — chủ yếu do bề mặt tiền cảnh có bóng đổ (đường, tường, bãi đỗ xe, đá, bậc thang trong `A03, B04, B08, C07, D06, D07, D09`) chưa được Stage 1 phân đoạn!
  - **`L (Light-only)`: `23.65%`** (median `16.29%`) — đã được phép điều chỉnh ánh sáng!
  - **`K_semantic`: `7.49%`** (median `0.00%`)
  - **`K_xai_candidate`: `6.48%`** (median `0.31%`)
  - **`R (Inpaint)`: `2.12%`** · **`K_xai_sky`: `0.07%`**
- Trên **15 ảnh E4-eligible** (nơi vùng trong bóng `paired_shadow_interior` được xác minh vật lý và đã loại bỏ `K_hard`/`K_semantic`): **`56.27%` (median `65.69%`) nằm sẵn trong `L`**, **`33.00%` (median `2.61%`) nằm trong `K_candidate`**, và `10.74%` trong `R`. Điều này khẳng định cải thiện relighting ngay trên `L` mang lại độ phủ lớn hơn Soft Keep mà không cần đụng tới Hard Keep.

![Figure 6 — Phân bố bóng đổ trên K/L/R và đối chiếu E4 Physical Relighting vs đối chứng](figures/fig6_shadow_coverage_and_edge_preservation.png)

---

### Q5. Relighting vật lý bảo thủ (E4) có vượt trội hơn `Light-only h_i` và `Uniform Exposure Matched` không?

**Trả lời ngắn:** **Có — về khả năng làm dịu chênh lệch nắng/bóng (vượt trội tuyệt đối ở cả hai đối chứng), nhưng đi kèm đánh đổi cấu trúc rõ rệt khi đẩy $\rho \to 0.0$ và không tạo mức tăng có ý nghĩa trên điểm thời tiết toàn cục StreetCLIP.**

**Tính bảo thủ của khâu xác minh bề mặt ghép cặp (`e4-surfaces.csv`):** Trong **86 bề mặt ứng viên Stage 1**, chỉ **24 bề mặt trên 15/40 slot** (`A06, A07, B01, B05, B07, B10, C02, C07, C09, C10, D01, D04, D06, D08, D09`: `18 house, 4 road, 2 building`; median $r_{\text{est}} = 2.26$, dải `0.53–9.62`) vượt qua đủ 5 kiểm tra vật lý. **62 bề mặt (25/40 slot)** nhận `NA` + đầu ra đồng nhất `F`: `insufficient_shadow_edges` (38), `domain_too_small` (8), `ratio_out_of_bounds` (7), `texture_mismatch` (4), `material_chroma_mismatch;texture_mismatch` (3), `insufficient_lit_or_shade_area` (2).

**Bảng tổng hợp 6 biến thể trên 15 slot E4-eligible (`e4-per-slot-probes.csv`):**

| Biến thể | `\|Δlog2 Y\|` (EV) | Giảm chênh Lit–Shade (EV, ↑) | Suy giảm biên bóng (↑) | Giữ biên vật liệu (→1.0) | Highpass Corr (↑) | Chromaticity Drift (↓) | Harris 2px Rep. (↑) | Harris ZNCC (↑) | StreetCLIP P2 Margin | StreetCLIP P2 Weather | DINOv3 `F→P` (↑) | Depth `F→P` (↑) | Lỗi UI/T1/Out |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R4.2_baseline_rho10` | 0.000 | +0.000 | +0.000 | 1.000 | 1.0000 | 0.0000 | 1.000 | 1.000 | +0.0339 | -0.0149 | 1.0000 | 1.0000 | **0 / 0 / 0** |
| `E4_light_only_hi` | **0.036** | **-0.006** | **-0.053** | 1.021 | 0.9710 | 0.0035 | 0.934 | 0.914 | +0.0343 | -0.0150 | 0.9999 | 0.9998 | **0 / 0 / 0** |
| **`E4_physical_rho05`** | **0.296** | **+0.435** | **+0.044** | **0.969** | **0.9886** | **0.0026** | **0.905** | **0.844** | **+0.0333** | **-0.0147** | **0.9958** | **0.9985** | **0 / 0 / 0** |
| `E4_uniform_matched_rho05` | 0.296 | -0.004 | -0.002 | 0.998 | 0.9931 | 0.0042 | 0.932 | 0.887 | +0.0331 | -0.0149 | 0.9979 | 0.9989 | **0 / 0 / 0** |
| `E4_physical_rho00` | 0.831 | +1.327 | +0.118 | 0.924 | 0.9278 | 0.0036 | **0.758** | **0.595** | +0.0328 | -0.0146 | **0.9755** | 0.9966 | **0 / 0 / 0** |
| `E4_uniform_matched_rho00` | 0.832 | -0.019 | +0.000 | 1.004 | 0.9530 | 0.0058 | 0.855 | 0.780 | +0.0326 | -0.0148 | 0.9895 | 0.9978 | **0 / 0 / 0** |

**Kiểm định ghép cặp cấp nguồn (n = 15, 10,000 bootstrap CI, permutation + Holm-Bonferroni, `e4-paired-stats.csv`):**
1. **`Phys ρ=0.5` vs `Light-only h_i`:** Giảm chênh lit–shade vượt trội `+0.4404 EV` (`CI [+0.3307, +0.5549]`, `p_holm = 0.00025`, `15W/0L`); suy giảm biên bóng `+0.0965` (`p_holm = 0.00025`, `15W/0L`). Xác nhận định lượng nguyên nhân cơ chế `h_i` hiện tại thất bại: nó chỉ tạo mức thay đổi `0.036 EV` (median `0.020 EV`) và không làm dịu bóng nắng.
2. **`Phys ρ=0.5` vs `Uniform Matched (0.5)` (cùng ngân sách `0.296 EV`):** `Phys ρ=0.5` vượt trội tuyệt đối về giảm chênh lit–shade (`+0.4384 EV`, `p_holm = 0.00025`, `15W/0L`), suy giảm biên bóng (`+0.0458`, `p_holm = 0.00025`, `15W/0L`), và giữ màu sắc tốt hơn (`chromaticity drift -0.0017`, `p_holm = 0.00025`, `15/15` thấp hơn). **Tuy nhiên**, nó phải trả giá nhẹ về độ tương đồng cấu trúc cục bộ so với Uniform: `DINOv3 X→P` thấp hơn `-0.0020` (`p_holm = 0.0003`, `1W/14L`), `Harris 2px` thấp hơn `-0.0270` (`p_holm = 0.0179`, `1W/14L`), `ZNCC` thấp hơn `-0.0432` (`p_holm = 0.0103`, `1W/14L`) và `material_edge_retention` thấp hơn `-0.0294` (`p_holm = 0.00025`).
3. **StreetCLIP Geo Margin & Weather (`Phys ρ=0.5` vs `R4.2`):** `ΔP2_margin = -0.0006` (`CI [-0.0019, +0.0006]`, `p = 0.44`, `8W/7L`), `ΔP3_margin = -0.0002` (`p = 0.92`, `10W/5L`); `ΔP2_weather = +0.0002` (`p = 0.22`, `p_holm = 0.90`). Không thấy suy giảm margin lớn ở mức trung bình, nhưng cũng **không có cải thiện điểm thời tiết toàn cục đáng kể**.
4. **Cảnh báo nặng tại `Phys ρ=0.0`:** Dù đóng được `+1.327 EV` chênh lệch lit–shade (`1.71 -> 0.38 EV`), `ρ=0.0` làm suy giảm mạnh `DINOv3 X→P` (`-0.0246`, `p_holm = 0.00025`, `0W/15L`), `Harris repeatability` (`-0.2423`, tụt xuống `0.758`), và `ZNCC` (`-0.4052`, tụt xuống `0.595`, kém Uniform Matched `-0.1852`, `p_holm = 0.00075`), đồng thời gây tụt hạng StreetCLIP nghiêm trọng trên **`D01` (Macao: hạng `4 → 5 → 32`)**, **`D08` (`2 → 2 → 11`)** và **`C10` (`19 → 23 → 25`)**.

![Figure 7 — Đánh đổi giữa biên độ chiếu sáng và bảo toàn cấu trúc/địa lý](figures/fig7_illumination_vs_geo_tradeoff.png)

---

### Q6. Độ ổn định của `u_photo` theo tham chiếu (`X` vs `F`), tiền xử lý (`P2` vs `P3`), chiều phơi sáng và biên độ EV?

**Trả lời ngắn:** **Ổn định về trung bình ở cấp nguồn giữa `X/F` và `P2/P3`, nhưng vẫn có phương sai cấp vùng đáng kể (`22%–32%` vùng đổi góc phần tư), nên không được coi $u_{\text{photo}}$ như ngưỡng cứng tuyệt đối.**

![Figure 5 — Độ ổn định u_photo giữa X vs F và P2 vs P3](figures/fig5_x_vs_f_and_p2_vs_p3_sensitivity.png)

| Phép so sánh cấp nguồn (n = 40) | Mean Δ | SD | Median Δ | 95% Bootstrap CI | `p_perm` | `p_holm` | Wins/Ties/Losses | Spearman ρ (nguồn) | Đồng thuận Quadrant (`b=1.0`) |
|---|---:|---:|---:|---|---:|---:|---|---:|---:|
| `F - X` (`u_photo_worst`, `P2`) | -0.0006 | 0.4269 | -0.0295 | `[-0.1305, +0.1296]` | 0.9935 | 1.000 | 19 / 0 / 21 | +0.6758 | **77.6%** (246/317) |
| `P3 - P2` (`u_photo_worst`, `X`) | -0.1077 | 0.5699 | -0.0916 | `[-0.2783, +0.0703]` | 0.2426 | 0.971 | 14 / 1 / 25 | +0.5398 | — |
| `P3 - P2` (`u_photo_worst`, `F`) | -0.0529 | 0.5720 | -0.0378 | `[-0.2242, +0.1253]` | 0.5627 | 1.000 | 19 / 0 / 21 | +0.4715 | **68.1%** (216/317) |
| `Dark (-EV) - Bright (+EV)` (`F, P2`) | -0.0304 | 0.4334 | -0.0261 | `[-0.1706, +0.1002]` | 0.6664 | 1.000 | 18 / 0 / 22 | +0.2946 | — |
| **`±1.0 EV - ±0.5 EV`** (`F, P2`) | **+0.0931** | 0.2135 | **+0.1028** | **`[+0.0276, +0.1603]`** | **0.0076** | **0.038** | **28 / 0 / 12** | +0.8533 | Ổn định qua 4 EV: **60.6%** (223/368) |

Nhận xét quan trọng:
1. Hiệu ứng liều lượng là thật (`±1.0 EV` cao hơn `±0.5 EV` có ý nghĩa thống kê với `p_holm = 0.038`, 28/40 nguồn dương, LOSO `[+0.0766, +0.1078]`).
2. `P3` (3-crop) cho xu hướng `u_photo` thấp hơn `P2` (do trung bình hóa 3 crop làm giảm biên độ dịch chuyển đơn vùng — xem Figure 3A: `|Δ margin|` trên `P3` bằng ~50% của `P2`!), dẫn tới `P(LP|HB)` cao hơn trên `P3` (`67.9%` vs `50.9%` trên `F`).
3. Chỉ **60.6%** vùng giữ nguyên góc phần tư qua cả 4 mức EV trên `F, P2` — điều này giải thích vì sao cần lấy **worst-case EV** (bảo thủ) thay vì median EV (`83.0%` LP) nếu muốn sàng lọc an toàn.

---

### Q7. Cảnh báo phương pháp luận: Đánh giá vòng tròn, Bất biến đại số CCR và Non-significance ≠ Equivalence

1. **Nguy cơ đánh giá vòng tròn (Circular Evaluation):** StreetCLIP được sử dụng trong cả Stage 2 ($u_{\text{blur}}$), E2 ($u_{\text{photo}}$) và E4 (`p2/p3_geo_margin`). Do đó, kết quả StreetCLIP không bao giờ được dùng làm bằng chứng độc lập duy nhất. Trong Round 11.0, ba chỉ số hoàn toàn độc lập với StreetCLIP — **DINOv3**, **Depth Anything V2**, và **log-luminance Harris + ZNCC** — đã phát hiện chính xác sự suy giảm cấu trúc tại `E4_physical_rho00` (`DINO F→P = 0.9755`, `Harris = 0.758`, `ZNCC = 0.595`) ngay cả khi StreetCLIP trung bình chưa đạt ý nghĩa thống kê (`p = 0.56`)!
2. **Bất biến đại số của CCR (KHÔNG phải bằng chứng bảo toàn địa lý):** Về mặt toán học, với mọi phép nhân vô hướng thuần túy $I(p) = g(p)\,F(p)$ trong linear RGB (trước clipping và lượng tử hóa uint8), các tỷ số log-màu $R/G, R/B, G/B$ triệt tiêu $g(p)$ tại mọi điểm trong cùng vùng hằng số, khiến `ccr_drift` nhỏ gần như bằng 0 một cách tất yếu (`0.0124` tại `ρ=0.5`, `0.0192` tại `ρ=0.0`, chủ yếu do lượng tử hóa 8-bit và độ dốc mịn của `V(p)`). **Tuyệt đối không diễn giải `ccr_drift ≈ 0` là bằng chứng độc lập chứng minh bảo toàn địa lý.**
3. **Không có ý nghĩa thống kê ≠ Chứng minh tương đương:** Với cỡ mẫu `n = 15` slot E4-eligible, kết quả `p_perm = 0.44` cho `ΔP2_margin` (`Phys ρ=0.5` vs `R4.2`, `CI [-0.0019, +0.0006]`) **chỉ có nghĩa là dữ liệu chưa đủ bác bỏ giả thuyết không**, hoàn toàn KHÔNG chứng minh hai cấu hình tương đương về hiệu năng định vị hạ nguồn. Bằng chứng cuối cùng cho bài toán geolocation phải đến từ classifier Phase 6.

---

### Q8. Kiểm tra trực quan toàn bộ 40/40 Board & 15/15 Crop 1:1 — Thành công và 6 Chế độ Thất bại

> [!NOTE]
> **Miễn trừ đánh giá trực quan:** Toàn bộ 40/40 diagnostic boards (`boards/A01_board.jpg .. D10_board.jpg`) và 15/15 native 1:1 crops (`A03, A07, A08, B04, B08, B09, B10, C01, C05, C07, C10, D01, D06, D08, D09`) đã được agent kiểm tra trực tiếp và ghi nhận từng ảnh trong [visual-review.csv](visual-review.csv). Đây là **đánh giá định tính của agent (`agent_qualitative_review_not_human_eval`), KHÔNG phải đánh giá bởi người (human evaluation)**.

**Các ca thành công tiêu biểu (`Phys ρ=0.5`):**
- **`B10` (Estonia — Ca tốt nhất trên `K_candidate`):** Mặt tiền chung cư nắng gắt (`22.7%` non-UI, `High-Blur / Low-Photo`) dịu tương phản nắng/bóng rõ rệt (`Δgap = +0.64 EV`, `DINO_F = 0.9896`, `Harris = 0.92`, hạng giữ `3→3`) mà giữ nguyên khung cửa sổ, phào chỉ. Nhưng khi đẩy sang **`ρ=0.0`**, do `V(p)` làm mờ Gaussian $\sigma=10\text{ px}$ không bám kịp **bóng lá cây nhỏ lốm đốm**, mặt tường bị loang tối bất tự nhiên!
- **`A07` (Jersey — Bảo toàn chi tiết đá 1:1):** Mặt tường đá granite (`11.8%` `K_candidate`, `High-Blur / Low-Photo`) giữ sắc nét từng mạch vữa, cửa chớp xanh và tán cọ `K_hard` (`Δgap = +0.34 EV`, `DINO_F = 0.9964`, `Harris = 0.94`, hạng giữ `1→1`).
- **`D08` (Uruguay — Dịu mượt ở `ρ=0.5`):** Mặt tiền kiến trúc (`L + 8% K_cand`) dịu đều tự nhiên ở `ρ=0.5` (`Harris = 0.95`, hạng `2→2`), trong khi `ρ=0.0` làm xuất hiện viền sáng nhẹ quanh thân cây `K_hard` và tụt hạng `2→11`.

**6 chế độ thất bại cốt lõi phát hiện trực tiếp ở độ phân giải 1:1:**
1. **Ranh giới hộp lưới 3×3 XAI (`A01, A03, A10, D07`):** Khi chỉ điều chỉnh một tile đơn lẻ (ví dụ tán rừng `A01` hay bầu trời `A03, A10`), cạnh hình chữ nhật sắc nét lập tức xuất hiện giữa vùng đối tượng liên tục → **mọi Soft Keep tương lai bắt buộc phải truyền mượt trên toàn parent object, không bao giờ can thiệp theo từng ô 3×3 rời rạc**.
2. **Mảng cắt dán sáng do lỗ hổng mask `K_hard` + Otsu nhầm cửa sổ lõm (`D01` Macao — Thất bại nặng nhất của `ρ=0.0`):** Mặt tiền chung cư có cửa sổ/ban công lõm tối nên Otsu 1D nhận nhầm tường bê tông trắng là "vùng nắng" còn ô cửa tối là "bóng"; đẩy `ρ=0.0` dìm cả tòa nhà xuống màu xám tối (hạng StreetCLIP rơi từ **`4 → 32`**), đồng thời làm lộ các **mảng trắng răng cưa cắt dán** ngay tại các lỗ hổng chưa được Stage 1 phân đoạn trên hàng rào sắt!
3. **Hào quang & viền cắt quanh vạch kẻ đường `T1` (`C10` Laos, `ρ=0.0`):** Trên mặt đường nắng gắt (`19.3%` `K_candidate`, được E2 cảnh báo trước là `High-Blur / High-Photo`!), `ρ=0.0` dìm mặt đường nhựa tối sẫm quanh vạch kẻ trắng `T1` giữ nguyên sáng ban ngày, tạo ra dải vạch phát sáng giả và làm `Harris` rơi xuống `0.32` (hạng `19→25`).
4. **Hiệu ứng chấm bi (polka-dot) tại lỗ nhỏ `T1`/unsegmented (`C01` Curacao, `B08` Slovenia):** Tại crop 1:1 của `C01` và `B08`, các đốm nhỏ thuộc `prot_union` nằm rải rác trên mặt đường không đổi độ sáng tạo thành các chấm sáng/tối nổi rõ trong probe `±1.0 EV`.
5. **Viền hào quang quanh tán cây/dây điện (`C05` N. Mariana Islands):** Vùng viền mảnh `K_hard` kẹp giữa tán cọ/dây điện và bầu trời tạo ra viền halo rõ rệt khi đổi phơi sáng bầu trời `±1.0 EV`.
6. **Bỏ sót bóng đổ lớn nằm trong `K_hard` hoặc trên bê tông achromatic (`A03, B08, D06, D07, D09`):** Bóng nhà sắc nét đổ ngang đường bê tông ở `D06` rơi vào dải `K_hard` + biên achromatic/dark nên E4 bỏ lỡ hoàn toàn; toàn bộ bóng sân đỗ xe ở `D09` và bóng đá/mộ ở `A03, D07` nằm `100%` trong `K_hard_unsegmented`.

#### Ảnh minh họa trực tiếp (Board & Crop 1:1 tiêu biểu)

**1. `B10` (Estonia) — Trường hợp tốt nhất cho `E4 Phys ρ=0.5` trên `K_candidate` và giới hạn bóng lá mịn ở `ρ=0.0`:**
![B10 Board](boards/B10_board.jpg)
![B10 Crop 1:1](viz/B10/crop_1to1.jpg)

**2. `A07` (Jersey) — Bảo toàn chi tiết kiến trúc đá 1:1 trên vùng `High-Blur / Low-Photo`:**
![A07 Board](boards/A07_board.jpg)
![A07 Crop 1:1](viz/A07/crop_1to1.jpg)

**3. `D01` (Macao) — Chế độ thất bại nặng nhất của `ρ=0.0`: lỗ hổng mask hàng rào `K_hard` & nhầm cửa sổ lõm (rank `4→32`):**
![D01 Board](boards/D01_board.jpg)
![D01 Crop 1:1](viz/D01/crop_1to1.jpg)

**4. `C10` (Laos) — Ca `High-Blur / High-Photo` cảnh báo bởi E2 & hào quang quanh vạch kẻ `T1` ở `ρ=0.0`:**
![C10 Board](boards/C10_board.jpg)
![C10 Crop 1:1](viz/C10/crop_1to1.jpg)

**5. `D06` (Guatemala) & `D09` (Guam) — Bóng đổ gắt thực tế nằm trong `K_hard_unsegmented` / bề mặt achromatic:**
![D06 Crop 1:1](viz/D06/crop_1to1.jpg)
![D09 Crop 1:1](viz/D09/crop_1to1.jpg)

**6. `A03` (Greenland) & `C01` (Curacao) — Thống trị của `K_hard` (`68.4%` non-UI) và chấm bi lỗ nhỏ / cạnh hộp 3×3:**
![A03 Crop 1:1](viz/A03/crop_1to1.jpg)
![C01 Crop 1:1](viz/C01/crop_1to1.jpg)

---

### Q9. Bất biến tái lập, Parity & Kế toán GPU đầy đủ trên UIT

Toàn bộ thí nghiệm chạy ở chế độ **FP32 tất định tuyệt đối (`allow_tf32=False, deterministic=True`)** khớp chuẩn Stage 2, chia thành 3 shard song song (`522116, 522117, 522118`) trên 3 slice `mig1-18` độc lập của `h200node01` (tuyệt đối không can thiệp hàng đợi `mig3-71` của Phase 6) và hợp nhất bit-exact (`522131`).

- **Kiểm chứng bất biến (`reproducibility.json`):**
  - `R4.2 lossless PNG bit-exact parity`: **`40/40`** · `R4.2 FP32 proposals verified`: **`40/40`**
  - `E1 reconstructs K bit-exact`: **`True` (40/40)**
  - `Stage 2 u_blur parity max |diff|`: **`0.0`**
  - `P2 vs Stage 2 prepare_image max |diff|`: **`0.0`**
  - `P3 active-crop skip vs full 3-crop max |diff|`: **`1.79 × 10⁻⁷`** (`21,399` exact crop skips!)
  - `P0 center crop used`: **`False`**
  - `Zero new heavy generative inferences`: `SD1.5 = 0, ControlNet = 0, GroundingDINO = 0, SAM2 = 0, DiffusionRenderer = 0, SOLO = 0`
  - `Diagnostic GPU inferences`: `23,402` P2 fwds + `48,825` P3 crop fwds + `235` unique DINOv3 + `195` unique Depth (`170` probes), peak VRAM **`4.26 GB`** (`5.10 GB` reserved).
  - **Regression suite trên UIT login node (`0 GPU-s`):** `239 passed, 2 skipped` (gồm 6 test mới cho Round 11.0 trong `tests/unit/test_round11_0_experimental.py`).

**Kế toán Slurm đầy đủ từ `sacct` (gồm mọi job thử nghiệm, preflight, smoke lỗi và tải về — [gpu-accounting.csv](gpu-accounting.csv)):**

| JobID | JobName | QOS / Profile | State | Elapsed | Giây | MIG-1g-hours | Ghi chú |
|---|---|---|---|---:|---:|---:|---|
| `522099` | `r11-0-chk` | `mig1-18` (`1g.18gb`) | COMPLETED | `00:00:12` | 12 | 0.0033 | Kiểm tra cache 40 slot R4.2 |
| `522102` | `r11-0-chk2` | `mig1-18` (`1g.18gb`) | COMPLETED | `00:00:02` | 2 | 0.0006 | Xác minh gói Python (`scipy/cv2`) |
| `522103` | `r11-0-pf` | `mig1-18` (`1g.18gb`) | COMPLETED | `00:00:51` | 51 | 0.0142 | Preflight taxonomy & đếm 368 vùng |
| `522104` | `r11-0-smk` | `mig1-18` (`1g.18gb`) | **FAILED** | `00:15:11` | 911 | 0.2531 | Lỗi `dinov3` index trước khi tách `--metric-index` |
| `522105` | `r11-0-smk` | `mig1-18` (`1g.18gb`) | COMPLETED | `00:13:14` | 794 | 0.2206 | Smoke 4 slot (`A07,B08,C05,D08`) PASS |
| `522107` | `r11-0-prof` | `mig1-18` (`1g.18gb`) | COMPLETED | `00:00:02` | 2 | 0.0006 | Đọc `reproducibility.json` profiling |
| `522116` | `r11-0-s0of3` | `mig1-18` (`1g.18gb`) | COMPLETED | `00:42:20` | 2,540 | 0.7056 | Full audit Shard 0/3 (14 slot) |
| `522117` | `r11-0-s1of3` | `mig1-18` (`1g.18gb`) | COMPLETED | `00:44:14` | 2,654 | 0.7372 | Full audit Shard 1/3 (13 slot) |
| `522118` | `r11-0-s2of3` | `mig1-18` (`1g.18gb`) | COMPLETED | `00:35:29` | 2,129 | 0.5914 | Full audit Shard 2/3 (13 slot) |
| `522131` | `r11-0-mrg` | `mig1-18` (`1g.18gb`) | COMPLETED | `00:00:13` | 13 | 0.0036 | Merge bit-exact 3 shard & nén export |
| `522132` | `r11-0-dl` | `mig1-18` (`1g.18gb`) | COMPLETED | `00:00:22` | 22 | 0.0061 | Stream tải `160 MB` export & check SHA-256 |
| **Tổng cộng** | **11 jobs** | **`1g.18gb` (`h200node01`)** | **10 OK / 1 FAIL** | **Wall ~44m** | **9,130s** | **2.5361** | Chưa gồm CPU local publish & login pytest (`0 GPU-s`) |

---

### Q10. Kết luận Go / No-Go & Đề xuất Ưu tiên Tiếp theo

**Khuyến nghị chính thức:** **NO-GO cho việc triển khai Soft Keep toàn cục (`K → L`) ở giai đoạn hiện tại.** Giữ nguyên `R4.2` và **Hard Keep tuyệt đối** làm baseline chính thức.

**3 lý do định lượng & trực quan quyết định:**
1. **Trần tác động quá nhỏ so với các nút thắt thực sự:** Toàn bộ `K_xai_candidate` chỉ chiếm `4.44%` non-UI, và sau sàng lọc an toàn quang trắc E2 chỉ còn **`2.50%` non-UI** (`P2, u_photo ≤ 1.0`) hoặc **`1.51%`** (`P2, u_photo ≤ 0.5`). Trong khi đó, **`22.81%` non-UI đã nằm sẵn trong `L`** (với `56.27%` vùng bóng ghép cặp E4 nằm sẵn trong `L` nhưng `Light-only h_i` hiện tại gần như không tạo hiệu ứng: `0.036 EV`, `Δgap = -0.006 EV`) và **`33.84%` non-UI nằm trong `K_hard_unsegmented`** (chứa `60.20%` biên bóng tự động).
2. **Chi phí rủi ro & tạo tác thực tế cao nếu mở rộng thiếu kiểm soát:** Gần một nửa vùng `u_blur > 1` (`42–49%` trên `P2`) vẫn có $u_{\text{photo}} > 1.0$; can thiệp trên tile 3×3 tạo cạnh hộp (`A01, A10`), lỗ hổng mask Stage 1 tạo mảng cắt dán (`D01`), và relighting mạnh (`ρ=0.0`) làm suy giảm `Harris-ZNCC` (`0.595`), `DINOv3` (`0.9755`) và hạng StreetCLIP (`D01: 4→32`, `C10: 19→25`).
3. **Lợi ích điểm thời tiết hạn chế:** Ngay trên 15 ca có bóng ghép cặp lý tưởng nhất, `E4 Phys ρ=0.5` chỉ mang lại `ΔP2_weather = +0.0002` (`p = 0.22`).

**Thứ tự ưu tiên đề xuất sau khi người dùng review (chưa thực thi):**
1. **Ưu tiên 1 — Chờ kết quả classifier Phase 6 trước khi tinh chỉnh thêm Stage 3:** Xác minh xem `R4.2` hiện tại đã đủ mang lại cải thiện định vị địa lý hạ nguồn trên Tail/Medium hay chưa; tránh tối ưu hóa quá mức theo cảm quan trước khi có tín hiệu downstream.
2. **Ưu tiên 2 (nếu cần tăng photorealism cho A/C/D) — Cải thiện relighting ngay trong vùng `L` hiện có (`22.8%` non-UI, `56.3%` bóng ghép cặp, không nới Hard Keep):** Thay thế hoặc bổ sung cơ chế `Light-only h_i` hiện gần bằng đồng nhất bằng bộ lọc/relighting có biên độ giới hạn (`ρ ≥ 0.5`, có kiểm tra lỗ hổng mask và tránh nhầm cửa sổ lõm) trên bề mặt `L` được xác minh.
3. **Ưu tiên 3 — Kiểm toán phủ phân đoạn & lấp lỗ hổng Stage 1 (`33.84%` `K_hard_unsegmented` + `unknown:building house`):** Giải quyết nguyên nhân gốc khiến các tòa nhà/mặt đường lớn bị bỏ sót hoặc rỗ lỗ (`D01, B02, B06, D06, D09`) trước khi cân nhắc bất kỳ **Soft Keep hẹp, liên tục theo toàn bộ parent object và bị khóa bởi cổng quang trắc (`u_photo ≤ 0.5`, `ρ ≥ 0.5`)** trên các lớp kiến trúc `building/house`.
