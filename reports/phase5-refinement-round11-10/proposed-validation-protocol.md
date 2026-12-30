# Đề xuất Pre-Registration cho vòng Targeted Validation tiếp theo (`proposed-validation-protocol.md`)

> **TRẠNG THÁI: ĐỀ XUẤT DỰ THẢO (PROPOSED PROTOCOL — CHƯA ĐƯỢC PHÊ DUYỆT).**
> - Tài liệu này **KHÔNG** thay thế hay sửa đổi `reports/phase5-refinement-round11-8/preregistration/acceptance-criteria.json`.
> - Mọi tiêu chí dưới đây **KHÔNG áp dụng hồi tố** cho Round 11.8 / 11.9 và chỉ có hiệu lực sau khi người dùng phê duyệt & khóa hash trước khi chạy bất kỳ inference nào ở vòng tiếp theo.

---

## 1. Ma trận 6 ứng viên bắt buộc (Khóa hoàn toàn trước khi chạy)

| Candidate | Cấu hình Stage 1 | Stage 2 XAI | Routing | Vai trò khoa học |
|---|---|---|---|---|
| **`B_original`** | Production `legacy_v1` | 8 controls | `S0` | Mốc production chính thức (bắt buộc đối chiếu trực tiếp ở mọi endpoint an toàn & phủ chỉnh sửa). |
| **`B_original_32`** | Production `legacy_v1` | 32 controls | `S0` | Tách hiệu ứng nâng control (bổ sung đầy đủ cả cột point-level & dense-mask evaluation — khắc phục thiếu sót của R11.8!). |
| **`I0`** | `S4_cons` (`U_guard + H1 + OF_640ap + G3`) | 32 controls | `S0` | Cô lập đóng góp & rủi ro của OneFormer dense fallback. |
| **`I1`** | `I0 + M4` | 32 controls | `S0` | Mốc conservative fallback không có `wide_or_faded_new`, `U_nav`, `Thin-B0`. |
| **`I6_noWF`** | `I1 + U_nav + Thin-B0 + S3` *(không có Exp D `wide_or_faded_new`)* | 32 controls | `S3` | **Ablation then chốt:** kiểm chứng trực tiếp liệu bỏ nhánh FP `73.9%` có giữ được an toàn cao hơn mà vẫn đạt phủ đường/biên sạch hơn không. |
| **`I6`** | `I6_noWF + Exp D (wide_or_faded_new)` *(và/hoặc bản vá v2.1 nếu được duyệt ở vòng riêng)* | 32 controls | `S3` | Ứng viên đầy đủ đối chiếu trực tiếp với `I6_noWF`, `I1`, `I0`, `B_original`. |

*(Tùy chọn mở rộng factorial `I6_noWF_8ctrl` nếu muốn tách nhân quả đầy đủ tương tác `Stage1 × Controls`.)*

---

## 2. Phân tách nghiêm ngặt Development, Targeted Diagnostic và Independent Validation

1. **Development (`Dev-40`: `A01–D10`):** Chỉ dùng để phát triển/kiểm tra parity bit-exact.
2. **Targeted Diagnostic (`Val-160`: `V-A01–V-D40`):** **Đã bị nhiễm chẩn đoán ở R11.8/R11.9/R11.10!** Sau khi người dùng hoàn tất 28 nhãn trên gallery R11.10, `Val-160` chỉ được dùng làm **tập diagnostic nội bộ** (chẩn đoán bản vá, kiểm thử `HG7` trên UIT, ước lượng tỷ lệ tầng `p_h`), **tuyệt đối KHÔNG dùng để tuyên bố generalization pass!**
3. **Independent Validation mới (`Val-New-96`):** Rút mới hoàn toàn từ **`1,123` nguồn Train chưa từng chạm tới** (`0` Dev-40, `0` Val-160, `0` Val/Test, kiểm toán exact & near-duplicate tương tự R11.8), gồm **`N = 96` nguồn** (`24 × 4` condition `A/B/C/D`, phủ đủ **`55/55`** quốc gia còn lại, `max ≤ 2 ảnh/quốc gia`, ~`35%` Tail).

---

## 3. Khung lấy mẫu 3 tầng & Phân bổ (`Hybrid 3-Tier Evaluation`)

- **Tier 1 — Dense Ground-Truth Subpanel (`N_dense = 64` hoặc `96` ảnh thuộc `Val-New-96`, phân tầng trước bằng descriptor Stage 0 / Prod độc lập):**
  - Con người vẽ độc lập trên ảnh gốc `X` (ẩn hoàn toàn mọi candidate):
    - Mask + phân loại 7 lớp con cho **Road Marking**,
    - Polyline cho **Thin Overhead Structures**,
    - Bounding box / mask instance cho **Physical Text**, **Signs**, **Vehicles/Persons** (gồm riêng thẻ `capture_car_nadir`), và **Non-U0 UI**.
  - **Đơn vị phân tích:** Ảnh (`source-level paired macro mean` + `micro pixel/length/object ratio` với source-clustered bootstrap `B = 10,000`, `seed = 118042`). **`DEFF = 1.0`**!
- **Tier 2 — Pooled Neyman Probability Point Audit (`N = 96`, `1,920` điểm = `20 điểm/ảnh` phân bổ toàn cục theo Neyman trên 7 tầng rời rạc):**
  - Dùng tỷ lệ dương `p_h` từ `Val-160` (tập chẩn đoán độc lập!) để tính phân bổ Neyman cố định **trước khi xem `Val-New-96`**: `n_h ∝ A_h √(p_h (1 − p_h))`, áp dụng **cận dưới `n_h ≥ 40`** và **phân bổ tỷ lệ diện tích trong từng tầng** giữa các ảnh (để mọi điểm trong cùng tầng có **cùng trọng số `w_h = A_h / n_h`**!).
  - **Chặn bùng nổ trọng số theo thiết kế (KHÔNG clip hậu nghiệm!):** `max(w) / min(w) ≤ 15×`, mục tiêu **`src_ESS ≥ 30`** cho `All_Critical` (`≥ 60` dự kiến) và `Top-1 source share ≤ 12%`.
- **Tier 3 — Targeted Failure & Area-Stratified Component Audit (tách rời tuyệt đối khỏi HT):**
  - Audit riêng `K→R` transitions, dải đáy nadir `y > 0.82 H`, dải biên Stage-0 UI, và **`wide_or_faded_new` / `U_nav` / `Thin-B0` components phân tầng đều theo 4 tứ phân vị diện tích** (khắc phục lỗi thiên lệch top-5 diện tích của R11.8).

---

## 4. Primary Endpoints, Secondary Endpoints, NI Margins & Multiple Testing

### 4.1. Hard Engineering Gates (Bắt buộc 100%, không có ngoại lệ)
- `0` rò rỉ Dev-40 / Val-160 / Val-Test; `0` stale XAI reuse; `0` sửa core; `0 px` mất `U0`; `0 px` mất `P_other_T1`; **`HG7` xác minh trực tiếp KHÔNG RỖNG** bằng `extract_original_text_t1_mask()` trên metadata Stage 1 UIT (`mask_text_orig > 0` và `loss = 0 px`, từ chối `VACUOUS_EMPTY_MASK`).

### 4.2. Primary Endpoints (Họ kiểm định chính — hiệu chỉnh Holm–Bonferroni `α = 0.05`)

| Mã | Endpoint chính | Tầng đo & Estimator khóa trước | Đối chiếu | Tiêu chí PASS (95% Source-Clustered CI) |
|---|---|---|---|---|
| **P1** | **Inpaint + Total Editable Gain** (`R_u0` & `E_u0`) | Pixel exact trên đủ `N = 96` (`Ω\U0`) | `Cand − B_original` | `ΔE_u0 ≥ +8.0 pp` **VÀ** báo cáo tường minh `ΔR_u0` (mục tiêu `ΔR_u0 ≥ +2.5 pp`, không chỉ dựa vào `Light`!). |
| **P2** | **Road Marking Centerline & Pixel NI** | Tier 1 Dense GT (`DEFF = 1.0`), paired source-clustered 95% CI | `Cand − I0` & `Cand − B_original` | Cận dưới 95% CI **`≥ −3.0 pp`** (margin không thua kém khóa trước) **VÀ** `Inpaint Leakage Rate ≤ 2.0%`. |
| **P3** | **All Critical Safety NI vs Production** | Tier 2 Pooled Neyman HT (`src_ESS ≥ 30`, `Top-1 ≤ 12%`) | `Cand − B_original` | Cận dưới 95% CI **`≥ −2.5 pp`** **VÀ** tỷ lệ nguồn có `K→R` critical xác nhận **`≤ 3.5%`** (Clopper–Pearson 95% upper bound trên `N = 96`: `0/96 → 3.07%`!). |
| **P4** | **Object Protection (`Text/Sign`, `Vehicle/Person`, `UI`)** | Tier 1 Object-Level (`Recall @ τ` & `Inpaint Leakage`) | `Cand − B_original` | `0` hệ thống rò `INPAINT` vào chữ/biển hiệu/UI/nadir xe chụp; `Vehicle/Person` recall NI margin `−2.0 pp`. |

### 4.3. Secondary Endpoints (Hiệu chỉnh Holm–Bonferroni theo họ phụ)
- **S1:** `Thin Length Recall` (Tier 1 Dense Polyline): `Cand − I0 ≥ +5.0 pp` (cận dưới 95% CI `> 0 pp`) với `Sky False-Protection Rate ≤ 0.5%`.
- **S2:** `Road Editable Gain` (`Cand − I0 ≥ +5.0 pp`) & `Road Background Keep CC Density` (tính riêng trên `Road \ G_mk` để không phạt các vạch sơn thật!).
- **S3:** `I6` vs `I6_noWF` head-to-head (area-stratified component FP rate vs marking recall gain).
- **S4:** `S3` Scene Eligibility routing accuracy (`≥ 95%` trên human GT, kiểm tra riêng hầm tối).
- **S5:** Stage 1 incremental CPU cost (`≤ 3.0 CPU-h` cho `1,323` nguồn).

---

## 5. Quy tắc xử lý Ambiguous Labels & Quy tắc ra quyết định (Decision Rules)

- **Xử lý nhãn bất định (`Human Ground Truth`):**
  1. Mọi điểm/vùng gắn cờ `human_uncertain = true` hoặc `AMBIGUOUS` **KHÔNG được tự ý loại bỏ im lặng** hay gán mặc định thành background.
  2. Báo cáo bắt buộc **3 lớp kết quả:** (i) `Human Confirmed Only`, (ii) **Exact Dinkelbach Worst-Case Bound**, và (iii) **Exact Dinkelbach Best-Case Bound** (sử dụng `exact_fractional_bounds_for_delta()` từ `round11_10.py`).
  3. **Quy tắc quyết định nghiêm ngặt:**
     - **`GO FOR OPT-IN CORE INTEGRATION (`refined_v2`):** Đạt `100%` Hard Gates (gồm `HG7` không rỗng), đạt `P1–P4` ở cả `Human Confirmed` lẫn **Worst-Case Bound không vi phạm nghiêm trọng biên an toàn**, đạt `src_ESS ≥ 30` và `Top-1 ≤ 12%` ở Tier 2, và vượt qua mini Stage 3 check (xem mục 5).
     - **`HOLD / ITERATE`:** Bất kỳ endpoint chính nào rơi vào `UNDERPOWERED` (`src_ESS < 25` hoặc độ rộng bound bất định > `5 pp`), hoặc tồn tại lỗi khu trú chưa vá.
     - **`REJECT CANDIDATE`:** Vi phạm bất biến cứng, hoặc cận trên 95% CI cho thấy suy giảm an toàn hệ thống so với `B_original` vượt biên NI.
