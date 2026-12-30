# Đối chiếu bằng chứng Round 11.8 vs Round 11.9 & Kiểm chứng phản biện Codex (`evidence-reconciliation.md`)

Tài liệu này đối chiếu tường minh từng kết luận của Round 11.8 (`64e0fa4f`), từng phản biện độc lập của Codex, và kết quả kiểm chứng lại từ dữ liệu gốc + phân xử mù kép trong Round 11.9. Không mặc định Codex đúng và không bảo vệ Round 11.8 bằng mọi giá.

---

## 1. Bảng phán quyết tổng hợp đối với từng phản biện của Codex

| Mã | Nội dung phản biện của Codex | Phán quyết R11.9 | Mức độ ảnh hưởng đến quyết định tích hợp `I6` |
|---|---|---|---|
| **C1** | Hồi quy an toàn `I6` vs `B_original` (`12` K→L, `11` K→R / `8` nguồn, `11` cứu K, Set A HT giảm `88.84% → 82.78%`) bị bỏ qua ở R11.8 | **CONFIRMED** | **CAO** — Buộc phải tách rõ rủi ro từ OneFormer dense fallback (`B_original → I0`) và chặn lỗi nadir xe chụp / khe `U0` trước khi tích hợp. |
| **C2** | Bất đồng nhãn kép marking (`9` cả hai / `7` P1 / `12` P2); riêng `V-C33#6` (`w=103,866.5`) lật `I6−I0` HT từ `+7.47 pp` xuống `−11.64 pp` (Pass-2 640: `−14.31 pp`) | **CONFIRMED** | **CHÍ MẠNG** — Cả hai phân xử viên mù Alpha & Beta đều xác nhận `V-C33#6` là vạch sơn thật (`TRUE_WIDE_PAINT` / `TRUE_PHYSICAL_ROAD_ARROW_OR_SYMBOL`), kéo `I6−I0` HT xuống `−13.25 pp` (CI `[−44.84, +26.79]`), bác bỏ kết luận `PASS` của R11.8 ở `RT4`. |
| **C3** | `P_text_original = 0` trên `160/160` nguồn & `mask_text_orig.png` rỗng toàn bộ | **CONFIRMED** *(lỗi đo lường / export R11.8; không phải lỗi bỏ mask trong pipeline T1)* | **CAO** — `HG7 = PASS` trên mask rỗng là vô hiệu (`VACUOUS_UNVERIFIED_DIRECTLY`). Dù `P_other_T1` vẫn giữ `437,081 px` (`0 px` mất), không thể dùng mask rỗng làm bằng chứng bảo vệ chữ. |
| **C4** | Năng lực thống kê yếu (ESS thấp), thiếu CI theo cụm nguồn cho recall, và nhập nhằng estimator `Thin` (Combined `+43.24 pp` vs Set A HT `+2.42 pp`, `ESS = 4.25`) | **CONFIRMED** | **CAO** — `RT5` không thể kết luận `PASS` ở cấp tổng thể; `marking`, `thin`, `navigation_ui`, `other_ui`, `other_protected`, `physical_text` đều có `src_ESS < 15`. |
| **C5** | Lỗi quy gán `controlled-replay.csv`: `7/22` vùng `geometry` có `d_geom = d_ctrl = 0` do `>=` | **CONFIRMED** *(kèm 2 lỗi phụ mới phát hiện)* | **TRUNG BÌNH** — Tỷ lệ `geometry` giảm từ `64.7%` (`22/34`) xuống **`41.2%` (`14/34`)** theo số học và **`54.5%` (`12/22`)** trên các vùng thực sự đổi permission. |
| **C6a** | Tỷ lệ `83.4%` Stage 1 vs `16.6%` 32-controls chưa cô lập nhân quả | **CONFIRMED** | **TRUNG BÌNH** — Thiếu ô factorial `I6 / S4_cons` với `8 controls`; `I0 − B_original_32` gộp chung `U_guard + H1 + OneFormer + G3`. |
| **C6b** | `~66.5%` mức tăng editable so với production đến từ `Light` (tác động thực tế yếu ở Stage 3) | **CONFIRMED** | **CAO** — Đúng chính xác **`66.5%`** (`+8.36 pp` Light vs `+4.21 pp` Inpaint trên tổng `+12.56 pp`). |
| **C6c** | Giá trị gia tăng thực sự của `I6` so với `I1` hẹp & `73.91%` FP của `wide_or_faded_new` không đại diện thuần cho toàn bộ component | **CONFIRMED** | **TRUNG BÌNH–CAO** — `I6` tương đương `I1` về editable/CC, nhưng trả giá bởi FP diện tích `85.9%` trong nhóm component lớn top-5 được kiểm toán (`6.9%` tổng diện tích `wide_or_faded_new`). |

---

## 2. Bảng đối chiếu trực tiếp chỉ số Round 11.8 vs Round 11.9

| Hạng mục | Báo cáo Round 11.8 (`64e0fa4f`) | Kiểm toán Round 11.9 (Độc lập) | Nguyên nhân sai lệch / hiệu đính |
|---|---|---|---|
| **Quyết định `I6`** | `CONDITIONAL PASS` (opt-in `refined_v2`) | **`HOLD FOR TARGETED VALIDATION`** | 1 hard gate vô hiệu (`HG7`), 2 research target thiếu năng lực/bất định (`RT4`, `RT5`), hồi quy an toàn vs `B_original` chưa vá. |
| **Hard Gates (`9`)** | `9/9 PASS` | **`8 PASS + 1 VACUOUS_UNVERIFIED_DIRECTLY (HG7)`** | `scripts/refinement_round11_8.py:259` dùng chuỗi gạch dưới (`street_sign`, `traffic_sign`) nên không khớp nhãn GroundingDINO có khoảng trắng (`written text`, `shop sign`, `street sign`, `traffic sign`). |
| **Research Targets (`6`)** | `5 PASS + 1 MISS` | **`2 PASS + 1 PASS_WITH_CAVEAT + 1 MISS + 2 UNDERPOWERED/AMBIGUOUS`** | Hiệu đính `RT1` (caveat Light/factorial), `RT4` (`−13.25 pp` Adj, CI rộng `71.6 pp`), `RT5` (`Set A HT +2.40 pp` vs `Combined +42.11 pp`). |
| **Hồi quy `I6 vs B_original` (`All_Critical`, Combined 3,200)** | Không báo cáo đầy đủ (chủ yếu báo cáo `I6 vs I0`) | **Pass-1:** `12` K→L (`8s`), `11` K→R (`8s`), `11` cứu K (`10s`)<br>**Adj. Strict:** `12` K→L (`10s`), `6` K→R (`5s`), `11` cứu K (`10s`) | R11.8 dùng `I0` làm tham chiếu chính; khi so trực tiếp với production `B_original`, OneFormer dense fallback làm lộ các vùng trước đây là unsegmented `KEEP`. |
| **`All_Critical` Set A HT Final Keep (`I6 vs B_original`)** | Không nổi bật ở tóm tắt | **Pass-1:** `88.84% → 82.78%` (`−6.06 pp`, CI `[−13.00, −1.09]`)<br>**Adj. Strict:** `88.68% → 83.65%` (`−5.03 pp`, CI `[−12.53, +0.29]`) | Phần lớn độ giảm (`−4.35 pp` Adj / `−6.65 pp` Pass-1) diễn ra ở bước `B_original → I0`. |
| **Marking Set A HT `I6 − I0`** | `+7.47 pp` (`67.19% → 74.66%`), `PASS` | **Pass-1:** `+7.47 pp` (`[−0.62, +21.83]`, `src_ESS=12.95`)<br>**Flip V-C33#6:** `−11.64 pp` (`[−38.22, +19.24]`)<br>**Pass-2 (640):** `−14.31 pp` (`[−39.31, +8.74]`)<br>**Adj. Strict:** **`−13.25 pp`** (`[−44.84, +26.79]`, `src_ESS=8.24`) | `V-C33#6` (`w=103,866.5`, `28.1%` tổng trọng số HT) là vạch sơn vàng mũi tên thật bị Pass-1 gán nhầm `ASPHALT` và bị `I1/I6` hạ `KEEP → LIGHT`. |
| **Marking Set A Unweighted `I6 − I0`** | `+6.78 pp` (`84.75% → 91.53%`) | **Adj. Strict:** **`+8.77 pp`** (`87.72% → 96.49%`, CI `[−1.59, +19.05]`, `src_ESS=26.41`) | Xác nhận ở mức điểm unweighted `I6` vẫn tốt, nhưng HT bị thống trị cực đoan bởi trọng số `A4_road_released_union` của `V-C33`. |
| **`Thin` `I6 − I0`** | Báo cáo `PASS` dựa trên Combined `+43.24 pp` (ghi chú Set A HT `+2.42 pp`) | **Set A HT (xác suất):** `+2.40 pp` Adj (`[+0.54, +13.64]`, `src_ESS=4.27`, Top-5=`90.6%`)<br>**Set A Unweighted:** `+31.03 pp` (`[+14.29, +50.00]`)<br>**Combined (phi xác suất):** `+42.11 pp` (`[+23.53, +60.61]`) | Pre-registration không khóa estimator; Combined trộn Set B targeted nên không được dùng để suy rộng dân số. |
| **XAI Controlled Replay (`34` vùng)** | `22/34` (`64.7%`) `geometry`, `7/34` (`20.6%`) `control`, `5/34` (`14.7%`) `missing_u` | **Số học (34 vùng):** `14` (`41.2%`) geom-dom, `6` (`17.6%`) ctrl-dom, `2` (`5.9%`) mixed/tie, **`7` (`20.6%`) no_effect (`0/0`)**, `5` (`14.7%`) missing_u<br>**Đổi permission thực (22 vùng):** `12` (`54.5%`) geom-only, `6` (`27.3%`) ctrl-only, `4` (`18.2%`) missing_u | Sửa lỗi `abs(d_geom) >= abs(d_ctrl)` tại `scripts/refinement_round11_7.py:415`, tách đổi số học vs đổi permission, phát hiện lỗi tên cột `I1`/`I6_base` và `12/34` vùng có rủi ro tái sử dụng offset control. |
| **Chữ vật lý (`OCR OFF`)** | `2/2` (`100%`) `KEEP`, `0` `INPAINT` | **Adj. Strict:** `5` điểm (`5` nguồn): `4/5` (`80%`) `KEEP`, `1/5` `LIGHT` (`V-C38#14`, `w=216,290`, `B_orig=KEEP → I0/I6=LIGHT`), `0` `INPAINT` | Phân xử mù phát hiện thêm `3` điểm chữ vật lý mà Pass-1 gán là tường/đường; mẫu vẫn cực nhỏ (`src_ESS = 1.25`). |

---

## 3. Các lỗi đo lường đã vá trong mã nguồn chẩn đoán (không đụng core & không ghi đè R11.8)

1. **`src/geocera/experimental/round11_9.py` + `scripts/refinement_round11_8.py:259`:** Thay điều kiện khớp gạch dưới bằng `extract_original_text_t1_mask()` chuẩn hóa khoảng trắng/gạch dưới khớp toàn bộ nhãn GroundingDINO T1 (`written text`, `shop sign`, `street sign`, `traffic sign`, `license plate`), đồng thời bổ sung `evaluate_text_invariant_non_vacuous()` từ chối xác nhận `PASS` trên mask rỗng (`VACUOUS_EMPTY_MASK`).
2. **`src/geocera/experimental/round11_9.py` + `scripts/refinement_round11_7.py:414` + `scripts/refinement_round11_8.py:1154`:** Thay quy tắc `>=` bằng `classify_replay_attribution()` tách 5 trạng thái số học, tách riêng `actual_permission_flip` / `permission_flip_driver`, gắn cờ `offset_replay_validity_risk`, và truyền đúng tên `variant_b_label="I6_base"`.
3. **Regression tests:** `tests/unit/test_round11_9_audit.py` (kèm toàn bộ suite `tests/unit/test_round11_8_*`, `tests/integration/test_round11_8_*`, `tests/unit/test_round11_7_*` — tổng `27/27 passed`, kiểm tra checksum đóng băng vẫn PASS 100%).
