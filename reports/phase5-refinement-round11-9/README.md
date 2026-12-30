# GeoCERA Phase 5 — Generation Refinement Round 11.9
## Independent Evidence Audit & Acceptance Reassessment

- **Nhánh:** `geocera/phases-1-3` (kế thừa snapshot Round 11.8 `64e0fa4f8727d98fd261255f52cbf8512cf9c121`)
- **Phạm vi:** Kiểm toán độc lập toàn bộ bằng chứng Round 11.8 trên đúng `160` nguồn unseen (`V-A01..V-D40`), `3,200` điểm kiểm toán mù, `640` điểm gán nhãn kép, `441` component và `34` vùng XAI controlled replay. **0 lượt GPU mới, 0 job UIT, 0 tuning, giữ nguyên 100% artifact & báo cáo lịch sử Round 11.8.**
- **Phán quyết cuối cùng cho `I6`:** **`HOLD FOR TARGETED VALIDATION`** *(hạ bậc từ `CONDITIONAL PASS` của Round 11.8)*.

> **Cổng điều hướng nhanh:**
> [Tóm tắt điều hành](executive-summary.md) · [Đối chiếu R11.8 vs R11.9 & Phản biện Codex](evidence-reconciliation.md) · [Báo cáo bất định thống kê](statistical-uncertainty-report.md) · [Ma trận tiêu chí cập nhật](updated-acceptance-matrix.md) · [Đánh giá lại sẵn sàng tích hợp](integration-readiness-reassessment.md) · [Hub Gallery Offline](index.html) · [Adjudication Gallery (144 điểm)](adjudication-gallery.html) · [Safety Regression Gallery (31 điểm)](safety-regression-gallery.html)

---

## 1. Hồi quy an toàn so với Production (`B_original`) & các mốc `I0`, `I1`

### 1.1. Xác minh độc lập số liệu Codex (`I6` vs `B_original`)

Phép tính độc lập trên `reports/phase5-refinement-round11-8/blinded-audit-points.csv` + `blinded-audit-annotations.csv` **xác nhận chính xác 100%** mọi số liệu Codex báo cáo trên bộ nhãn Pass-1 của Round 11.8:
- **Combined 3,200 điểm (`critical_geo_labels`, `n = 436`):** **`12` điểm `KEEP → LIGHT`** (`8` nguồn), **`11` điểm `KEEP → INPAINT`** (`8` nguồn), `0` `LIGHT → INPAINT`, và **`11` điểm được cứu về `KEEP`** (`10` nguồn: `8` `L→K`, `3` `R→K`).
- **Set A HT `All_Critical` Final Keep recall:** giảm từ **`88.84%` (`B_original`) → `82.78%` (`I6`)** (`−6.06 pp`, 95% source-clustered CI **`[−13.00, −1.09 pp]`**, country-clustered **`[−12.39, −0.77 pp]`**).
- **Minh bạch về `B_original_32`:** `B_original_32` được ghi đầy đủ ở mức pixel trong `per-slot-metrics.csv` (`E_u0 = 48.27%`), nhưng **không có cột `B_original_32_cap` trong `blinded-audit-points.csv`** nên không thể tính point-level critical recall cho `B_original_32` từ artifact R11.8.

### 1.2. Kết quả sau Phân xử mù kép (`Adjudicated_Strict`) & Phân rã theo 7 nhóm ngữ nghĩa

Sau khi 2 phân xử viên mù độc lập (`Alpha` & `Beta`) kiểm tra toàn bộ `144` điểm bất đồng/hồi quy/trọng số cao ở 3 tỷ lệ zoom (`80px / 180px / 480px`), số liệu hồi quy `I6 vs B_original` thay đổi như sau ([transition-matrices.csv](transition-matrices.csv), [safety-regressions-production.csv](safety-regressions-production.csv)):

| Nhóm ngữ nghĩa (`Combined 3,200`, `Adjudicated_Strict`) | `n` | `K→K` | `K→L` (nguồn) | `K→R` (nguồn) | `L→R` | Cứu `→K` (nguồn) | Set A HT `B_orig → I6` (`Δ`, 95% CI) |
|---|---:|---:|---:|---:|---:|---:|---|
| **marking** | 65 | 55 | 4 (4s) | **0 (0s)** | 0 | 6 (6s) | `90.60% → 77.02%` (`−13.58 pp`, `[−45.00, +26.29]`) |
| **vehicle_person** | 177 | 171 | 1 (1s) | **4 (3s)** | 0 | 1 (1s) | `99.98% → 97.68%` (`−2.30 pp`, `[−6.41, +0.02]`) |
| **thin** | 38 | 31 | 0 (0s) | 1 (1s) | 0 | 3 (2s) | `43.62% → 43.66%` (`+0.05 pp`, `[0.00, +0.32]`) |
| **physical_text** | 5 | 3 | 1 (1s) | 0 (0s) | 0 | 1 (1s) | `99.05% → 10.78%` (`−88.27 pp`, `n=5`, `V-C38=89.2%`) |
| **navigation_ui** | 98 | 91 | 6 (4s) | 1 (1s) | 0 | 0 (0s) | `100.00% → 99.25%` (`−0.75 pp`, `[−4.22, 0.00]`) |
| **other_ui** | 7 | 5 | 0 (0s) | 0 (0s) | 0 | 0 (0s) | `52.92% → 52.92%` (`+0.00 pp`) |
| **other_protected** | 55 | 55 | 0 (0s) | 0 (0s) | 0 | 0 (0s) | `100.00% → 100.00%` (`+0.00 pp`) |
| **ALL CRITICAL GEO** | **445** | **411** | **12 (10s)** | **6 (5s)** | **0** | **11 (10s)** | **`88.68% → 83.65%` (`−5.03 pp`, `[−12.53, +0.29]`)** |

### 1.3. Phân định nguyên nhân lỗi (Segmentation vs Protection vs XAI vs UI Gap vs Routing)

Kiểm tra trực tiếp toàn bộ `31` điểm hồi quy trong [safety-regressions-production.csv](safety-regressions-production.csv) (kèm ảnh 6-panel trong [safety-regression-gallery.html](safety-regression-gallery.html)) cho thấy 5 cơ chế riêng biệt:
1. **Lỗi Segmentation — OneFormer dense fallback (`B_original → I0`, chiếm `−4.35 pp` / `−5.03 pp` độ giảm HT):** `B_original` giữ mặc định `KEEP` trên mọi pixel unsegmented; khi `S4_cons` lấp nền, OneFormer gán nhầm **mũi/giá nóc xe chụp Google Street View** ở dải đáy thành `road` (`V-B13#8/#10`, `V-B22#6`, `V-B25#16`, `V-C36#10`), hấp thụ **chữ cửa hiệu** bị GDINO bỏ sót (`V-C38#14`, `w=216,290`, `KEEP → LIGHT`) và **vạch vàng** bị GDINO bỏ sót (`V-C37#19`).
2. **Lỗi Protection — M4/I6 thả vạch sơn thật & `U_nav` sót dấu X bán trong suốt:** `V-C33#6` (biểu tượng oval vàng + mũi tên sơn lớn, `w=103,866.5`, `KEEP → LIGHT`), `V-A31#6`, `V-A20#17`, cùng cụm dấu X bán trong suốt (`V-A01#8/#17`, `V-D27#6/#17`, `V-D36#16` `K→R`, `V-A14#6`, `V-C29#16`).
3. **Khe hở Stage 0 `U0` bottom-right (`V-C02#6`, `V-C11#6/#9/#18`):** dải 10px giữa minimap và nút `GUESS` không thuộc `U0`; `I0` tình cờ giữ nhờ blob marking rộng, còn `M4/I6` thả ra `INPAINT` *(4 điểm này đều rơi vào nhóm `AMBIGUOUS_FOR_HUMAN_REVIEW` trong phân xử mù do nằm sát biên vùng xám che UI)*.
4. **Lỗi XAI + Routing:** `V-D27` (hầm tối Montenegro bị `S3` gán nhầm `open_outdoor`); `V-C37#19` (`I0/I1=INPAINT → I6=LIGHT` do XAI).
5. **Lỗi nhãn Pass-1 bị phân xử mù bác bỏ (`7` điểm):** `V-D03#7` (điểm `HIGH_INPAINT` marking duy nhất của R11.8!), `V-D03#8`, `V-D03#17`, `V-B18#16`, `V-A09#9`, `V-A20#8`, `V-C36#9` đều được cả `Alpha` và `Beta` xác nhận là nền đường (`ASPHALT`/`GRAVEL`/`COBBLESTONE`).

![Biểu đồ hồi quy an toàn Production vs I0/I1/I6](figures/fig01_production_safety_transitions.png)

---

## 2. Road Marking Recall, Bất đồng nhãn kép & Phân xử mù độc lập (`144` điểm)

### 2.1. Xác minh 640 điểm double annotation & trường hợp `V-C33#6`

Kiểm tra độc lập `blinded-double-annotations.csv` (640 điểm) **xác nhận chính xác 100%** phát hiện của Codex:
- **`9`** điểm cả Pass-1 & Pass-2 đều xác nhận marking, **`7`** điểm chỉ Pass-1, **`12`** điểm chỉ Pass-2 (**`19`** bất đồng marking; tổng **`94`** bất đồng critical-vs-background).
- Riêng **`V-C33#6`** (`x=1165, y=517`, tầng `A4_road_released_union` diện tích `207,733 px`, `n=2`, **`point_pixel_weight = 103,866.5`**): Pass-1 = `ASPHALT`, Pass-2 = `TRUE_PHYSICAL_ROAD_ARROW_OR_SYMBOL`, `B_orig=KEEP`, `I0=KEEP`, `I1=LIGHT`, `I6=LIGHT`.
- Chỉ lật `V-C33#6` kéo `I6 − I0` Set A HT từ **`+7.47 pp` → `−11.64 pp`**; thay cả 640 nhãn kép bằng Pass-2 kéo xuống **`−14.31 pp`** — khớp 100% phép tính của Codex.

### 2.2. Kết quả Dual Blind Adjudication (`Alpha` × `Beta`) & Giới hạn AI Adjudication

- **Thiết kế không rò rỉ:** 144 điểm (`19` marking disagree + `94` critical disagree + `25` regression union + top `20` marking weight + top `15` `A4` weight, xáo trộn thành `ADJ_001..ADJ_144`) được render ở **3 tỷ lệ (`80px / 180px / 480px`)** từ `orig_X.jpg` với tâm chữ thập hở, giao cho **2 hội đồng phân xử AI cô lập hoàn toàn (`Alpha-1/2` và `Beta-1/2`)** không nhìn thấy bất kỳ metadata nào.
- **Độ tin cậy giữa hai phân xử viên (`n = 144`):** Fine exact **`83.33%` (`κ = 0.811`)**, Group exact **`88.89%` (`κ = 0.852`)**, **Binary Marking exact `97.22%` (`κ = 0.909`)**; xác nhận **`124/144`** (`116` exact + `8` group consensus) và gắn cờ **`20/144 AMBIGUOUS_FOR_HUMAN_REVIEW`**.
- **Kết quả then chốt trên `V-C33#6` (`ADJ_054`):** Cả `Alpha` (`TRUE_WIDE_PAINT`, `MEDIUM`) lẫn `Beta` (`TRUE_PHYSICAL_ROAD_ARROW_OR_SYMBOL`, `MEDIUM`) — và kiểm tra trực tiếp crop `ADJ_054_rgb.jpg` — đều **xác nhận tâm chữ thập nằm đúng lên mép khối sơn vàng hình oval có mũi tên đen vẽ vật lý trên mặt đường** (`CONFIRMED_GROUP`). Pass-1 đã gán sai `ASPHALT`.
- **Hệ quả định lượng ([marking-sensitivity.csv](marking-sensitivity.csv), [marking-loso.csv](marking-loso.csv)):**
  - `Pass-1 Original`: `+7.47 pp` (`[−0.62, +21.83]`, `src_ESS = 12.95`).
  - **`Adjudicated_Strict`**: **`−13.25 pp`** (`90.27% → 77.02%`, **95% CI `[−44.84, +26.79 pp]`**, **`src_ESS = 8.24`**, `V-C33` = **`28.1%`** trọng số, LOSO = **`[−19.81, +13.33 pp]`**).
  - `Adjudicated_Ambiguous_As_Marking`: `−11.85 pp` (`[−41.39, +21.27]`); `Adjudicated_Ambiguous_As_Background`: `−13.25 pp` (`[−44.84, +26.79]`).
  - Ngược lại, **Set A Unweighted (`n=57`, `33` nguồn)** đạt **`+8.77 pp`** (`87.72% → 96.49%`, CI `[−1.59, +19.05]`, `src_ESS = 26.41`).
- **Giới hạn minh bạch:** Phân xử mù AI đa phiên bản giảm đáng kể thiên kiến một lượt gán nhãn nhưng **không thay thế gán nhãn của con người**; toàn bộ `144` điểm (đặc biệt `20` điểm `AMBIGUOUS_FOR_HUMAN_REVIEW`) đã được xuất vào [adjudication-gallery.html](adjudication-gallery.html) kèm chế độ *Blind Review Mode* để người dùng kiểm tra thủ công.

![Biểu đồ độ nhạy Marking](figures/fig02_marking_sensitivity_and_vc33.png)

---

## 3. Kiểm toán bất biến bảo vệ chữ gốc (`P_text_original`)

Truy vết đầy đủ chuỗi provenance từ `configs/base.json` → `src/geocera/models/segmentation.py` → `round11_6.py` → `scripts/refinement_round11_7.py` → `scripts/refinement_round11_8.py` xác định đây là **LỖI ĐO LƯỜNG / AUDIT-EXPORT TRONG `scripts/refinement_round11_8.py:259`**, không phải lỗi làm mất mask T1 trong pipeline bảo vệ:

1. **GroundingDINO T1 Prompt (`configs/base.json:64`):** `"traffic sign. street sign. bollard. utility pole. license plate. traffic light. written text. shop sign."` — mọi nhãn ghép đều dùng **khoảng trắng**, không dùng gạch dưới.
2. **Core Normalization (`segmentation.py:170-171`):** chuẩn hóa khoảng trắng thành 1 dấu cách (`"written text"`, `"shop sign"`, `"street sign"`, `"traffic sign"`).
3. **Protection Pipeline (`round11_6.py:159-165`):** toàn bộ `tier == "T1"` phi-marking được gom vào **`P_other_T1 ⊆ P_immutable`**. Kiểm toán trực tiếp 160 file PNG ([text-invariant-audit.csv](text-invariant-audit.csv)) xác nhận **`mask_other_t1.png` khác rỗng trên `62/160` nguồn (`437,081 px`), và `0 px` bị mất ngoài `mask_final_K.png`** (`100%` bảo toàn).
4. **Điểm gãy đo lường:** Round 11.7 (`scripts/refinement_round11_7.py:657`) dùng substring matching (`"text"`, `"sign"`, `"plate"`, `"shop"`, ...) nên thu được `9/40` nguồn (`16,884 px`) có `P_text_original > 0`. Sang Round 11.8 (`scripts/refinement_round11_8.py:259`), code bị viết lại thành tập khớp chính xác có gạch dưới `{"text", "sign", "street_sign", "traffic_sign", "billboard"}` → **khớp `0/160` nguồn**, làm `mask_text_orig.png` rỗng toàn bộ!
5. **Kết luận kiểm toán:** Không thể tách riêng số pixel `written text`/`shop sign` khỏi `bollard`/`utility pole` trong `P_other_T1` từ artifact local (chỉ có trên UIT), và **tuyệt đối không công nhận `0 loss` trên mask rỗng là bằng chứng bảo vệ chữ** → hạ bậc `HG7` thành **`VACUOUS_UNVERIFIED_DIRECTLY`**. Đã vá code tại `extract_original_text_t1_mask()` (`round11_9.py`) + `scripts/refinement_round11_8.py:259` kèm regression test.

---

## 4. Hiệu lực thống kê & Đánh giá lại tiêu chí nghiệm thu

Chi tiết đầy đủ nằm tại [statistical-uncertainty-report.md](statistical-uncertainty-report.md) và [updated-acceptance-matrix.md](updated-acceptance-matrix.md). Ba điểm then chốt:
- **Năng lực thống kê Set A HT yếu trên phần lớn nhóm đơn lẻ:** Ngoài `all_critical` (`src_ESS = 41.87`) và `vehicle_person` (`src_ESS = 29.36`), mọi nhóm địa lý còn lại đều có `src_ESS < 15`: `marking` (`8.24`), `other_protected` (`6.02`), `thin` (`4.27`), `navigation_ui` (`3.09`), `other_ui` (`2.60`), `physical_text` (`1.25`).
- **`Thin` (`RT5`):** `Combined_3200_Unweighted` đạt `+42.11 pp` (Adj) / `+43.24 pp` (Pass-1) nhờ Set B targeted, **nhưng xác suất dân số Set A HT chỉ `+2.40 pp` (`[+0.54, +13.64]`, `src_ESS = 4.27`, Top-5 = `90.6%`)**. Pre-registration không khóa estimator → đánh giá `ESTIMATOR_AMBIGUOUS_AND_UNDERPOWERED_ON_SETA`.
- **Tổng kết Acceptance Matrix:** `8/9` Hard Gates `PASS` + `1 VACUOUS_UNVERIFIED_DIRECTLY (HG7)`; `2/6` Research Targets `PASS` (`RT2`, `RT6`) + `1 PASS_WITH_CAVEAT (RT1)` + `1 MISS (RT3)` + `2 UNDERPOWERED/AMBIGUOUS (RT4, RT5)`.

![Biểu đồ ESS & Tập trung trọng số](figures/fig03_semantic_group_uncertainty_ess.png)

---

## 5. Kiểm toán XAI Controlled Replay (`34` vùng)

Kiểm tra toàn bộ `34` dòng trong `reports/phase5-refinement-round11-8/xai-diagnostics/controlled-replay.csv` ([xai-replay-reattribution.csv](xai-replay-reattribution.csv)) **xác nhận 100%** lỗi `abs(d_geom) >= abs(d_ctrl)` và phát hiện thêm **2 lỗi chẩn đoán khác**:

1. **Hiệu đính kết luận `64.7%` do `geometry` (đã sai!):**
   - **Phân loại số học 5 chiều trên đủ `34` vùng:** **`14/34` (`41.2%`) `geometry_dominant`**, **`6/34` (`17.6%`) `control_dominant`**, **`2/34` (`5.9%`) `mixed_tie`** (`V-A12 r0007:2:2` `−1.064` vs `−1.062`; `V-A12 r0007:1:1` `+48.99` vs `−50.65`), **`7/34` (`20.6%`) `no_effect` (`d_geom = 0, d_ctrl = 0` bị gán nhầm `geometry`!)**, và **`5/34` (`14.7%`) `missing_invalid_u`** (`V-B16`). Tổng `9/34` vùng bị gán sai ở R11.8!
   - **Tách riêng các vùng thực sự đổi permission (`22/34` vùng; `12/34` vùng không đổi permission):** **`12/22` (`54.5%`) `flip_by_geometry_only`**, **`6/22` (`27.3%`) `flip_by_control_only`** (gồm cả `V-A12 r0007:2:2` vốn bị R11.8 gán `geometry`!), và **`4/22` (`18.2%`) `flip_under_missing_u`**.
2. **Lỗi nhất quán tên variant trong CSV:** `controlled-replay.csv` đặt tên cột `u_I1_frozen_I0_ctrl`, `u_I1_new_ctrl`, `perm_I1_*`, trong khi `scripts/refinement_round11_8.py:1153` thực chất truyền **`I6_base`** (không phải `I1`).
3. **Rủi ro tính hợp lệ của control offsets (`12/34` vùng):** `_run_controlled_frozen_ctrl_replay()` tái sử dụng nguyên `(dx, dy)` của `I0` trên `M_new` mà **không kiểm tra lại** xem mask dịch mới có đè vào `u_guard`, bị cắt biên khung ảnh hay vi phạm `max_iou` không, đồng thời sao chép `r_iou` cũ của `I0`. Trên `12/34` vùng có `IoU < 0.50` hoặc tỷ lệ diện tích thay đổi `> 2×` (như `V-A12` tách ô `IoU = 0.05–0.25`, `V-D16` gộp vùng `IoU = 0.02`, `V-B16` `IoU = 0.07–0.34`), phép tách cộng tính `d_geom + d_ctrl` chịu nhiễu hình học đáng kể. Đã vá logic quy gán & gắn cờ rủi ro trong `round11_9.py` + `refinement_round11_7.py` / `refinement_round11_8.py` kèm regression test.

![Biểu đồ XAI Controlled Replay Re-attribution](figures/fig04_xai_replay_reattribution.png)

---

## 6. Đánh giá lại diễn giải khoa học

Dữ liệu tổng hợp tại [scientific-decomposition.csv](scientific-decomposition.csv):

1. **Cô lập nhân quả `83.4%` Stage 1 vs `16.6%` 32-controls — CHƯA ĐƯỢC CÔ LẬP NHÂN QUẢ:** R11.8 chỉ có 3 ô trong thiết kế `2×2` (`B_original` [Prod, 8], `B_original_32` [Prod, 32], `I6` [NewS1, 32]) và **thiếu ô thứ 4 (`I6 / S4_cons` với `8 controls`)**. Mọi tương tác `Stage1 × Controls` bị gộp vào `I6 − B_original_32 = +10.48 pp`, đồng thời `I0 − B_original_32 = +8.92 pp` trộn chung `U_guard + H1 + OneFormer + G3`.
2. **`66.5%` mức tăng Editable đến từ `Light` — XÁC NHẬN:** `I6 − B_original = +12.56 pp = +8.36 pp Light (66.5%) + +4.21 pp Inpaint (33.5%)`. Riêng `Inpaint` chỉ tăng `+4.21 pp` (`20.95% → 25.16%`, trong đó `+1.76 pp` đã đạt được chỉ bằng `B_original_32` và chỉ `+2.45 pp` đến từ Stage 1). Vì kiến trúc Stage 3 R4.2 khóa `S_L = 0` khiến vùng `Light` tạo biến thiên ánh sáng rất nhỏ, **mức tăng `E_u0 = +12.56 pp` phóng đại đáng kể lợi ích sinh ảnh thực tế ở Stage 3**.
3. **Giá trị gia tăng thực sự của `I6` so với `I1`:** `I6` không tăng editable (`58.75%` vs `58.84%`, `−0.09 pp`), không tăng road editable (`65.30%` vs `65.94%`, `−0.64 pp`), và không giảm thêm `cc_per_mp_road` (`534.9` vs `534.3`). Đóng góp thực chất của `I6` vượt `I1` là 3 module sạch **`U_nav` (`95.08%`)**, **`Thin-B0`**, **`S3` routing (`98.75%`)**, và mức nhích nhỏ marking recall (`+2.03 pp` Set A HT / `+7.02 pp` Set A UW) — trong khi nhánh `wide_or_faded_new` thêm gánh nặng FP lớn mà vẫn không cứu được `V-C33#6`.
4. **Tính đại diện của FP `73.91%` (`68/92`) ở `wide_or_faded_new`:** `select_r11_8_components()` chọn ngẫu nhiên trong **top-5 component lớn nhất (`area ≥ 20 px`)** của mỗi ảnh, nên `92` component được kiểm toán chỉ đại diện **`44,721 / 645,126 px` (`6.9%`)** tổng diện tích `wide_or_faded_new` trên `120` nguồn và **thiên lệch về các mảng nền đường lớn** (FP median `151 px`, max `8,645 px`; tỷ lệ FP theo diện tích trong 92 component lên tới **`85.9%`**, `38,434 / 44,721 px`). Con số `73.91%` không phải tỷ lệ FP không chệch trên toàn bộ component mọi kích thước, nhưng lại phản ánh chính xác mức lãng phí diện tích lớn nhất mà nhánh này gây ra.
5. **Đánh đổi Coverage vs Geographic Preservation so với Production:** `B_original → I6` đổi **`+12.56 pp` editable (`+4.21 pp` Inpaint + `+8.36 pp` Light)** lấy mức giảm **`−5.03 pp`** (Adj, CI `[−12.53, +0.29]`) / **`−6.06 pp`** (Pass-1, CI `[−13.00, −1.09]`) trên Set A HT `All_Critical_Geo`, cùng `6` điểm `HIGH_INPAINT` trên `5` nguồn (sau phân xử mù).

![Biểu đồ Light vs Inpaint & Đánh đổi Coverage-Safety](figures/fig05_light_vs_inpaint_and_tradeoff.png)

---

## 7. Phán quyết & Lộ trình tiếp theo

- **Phán quyết chính thức cho `I6`:** **`HOLD FOR TARGETED VALIDATION`**.
- **Lộ trình đề xuất (chi tiết tại [integration-readiness-reassessment.md](integration-readiness-reassessment.md)):**
  1. Người dùng spot-check `20` điểm `AMBIGUOUS_FOR_HUMAN_REVIEW` trên [adjudication-gallery.html](adjudication-gallery.html) (có sẵn *Blind Review Mode*).
  2. Vá 3 lỗi khu trú (`10px U0 gap`, `capture-car nadir guard`, và tách so sánh `I6_noWF = I1 + U_nav + Thin-B0 + S3` vs `I6`).
  3. Khép lại `HG7` bằng chạy lại `extract_original_text_t1_mask()` trên metadata UIT, thiết kế lại lấy mẫu kiểm toán PPS/Neyman để đạt `src_ESS ≥ 25` cho `marking` & `thin` với estimator khóa trước.
  4. Chạy kiểm chứng mini **Stage 3 R4.2 generation** (`20–40` slot) để xác nhận lợi ích thực tế của `Light` + `Inpaint` trước khi mở lại cổng tích hợp core.

---

## 8. Danh mục artifact Round 11.9

- **Mã nguồn chẩn đoán & tests:** `src/geocera/experimental/round11_9.py`, `scripts/refinement_round11_9.py`, `tests/unit/test_round11_9_audit.py` (+ vá lỗi đo lường có regression test tại `scripts/refinement_round11_8.py` và `scripts/refinement_round11_7.py`).
- **CSVs:** `safety-regressions-production.csv`, `transition-matrices.csv`, `adjudication-annotations.csv`, `marking-sensitivity.csv`, `marking-loso.csv`, `semantic-group-metrics.csv`, `text-invariant-audit.csv`, `xai-replay-reattribution.csv`, `scientific-decomposition.csv`, `acceptance-matrix.csv`, `audit-summary.json`.
- **Galleries & Figures:** `index.html`, `adjudication-gallery.html`, `safety-regression-gallery.html`, `crops/adj/` (`288` ảnh), `crops/reg/` (`31` ảnh), `figures/fig01–fig05`.
