# GeoCERA — Kế hoạch sẵn sàng tích hợp Core Stage 1 (`integration-readiness.md`)

> **TÀI LIỆU THIẾT KẾ — KHÔNG SỬA CODE CORE TRONG ROUND 11.8.**
> Tài liệu này tổng hợp đánh giá sẵn sàng tích hợp (Section 24) dựa trên bằng chứng độc lập từ 160 nguồn unseen (`Round 11.8`), 40 nguồn dev (`Round 11.7`), và các bất biến của Phase 4–6.

## 1. Quyết định sẵn sàng tích hợp

- **Trạng thái khuyến nghị:** **`CONDITIONAL PASS — STAGED OPT-IN INTEGRATION` (`stage1_profile: "refined_v2"` song song với `"legacy_v1"`).**
- **Không khuyến nghị** thay thế ngay `"legacy_v1"` làm mặc định duy nhất trước khi xử lý 3 điểm kỹ thuật nhỏ đã định vị rõ ở Round 11.8 và chạy kiểm chứng Stage 3 + Downstream Classifier trên pool chính thức.

## 2. Phân loại từng module của ứng viên `I6`

| Module | Bằng chứng Val-160 (Unseen) | Quyết định tích hợp | Ghi chú triển khai |
|---|---|---|---|
| **E0 `U_guard` + H1 Compound-Label Correction** | `0` lỗi U0, không tốn thêm GPU, tương thích 100% | **TÍCH HỢP BẮT BUỘC** | Bật mặc định trong `refined_v2`. |
| **OneFormer Swin-L ADE20K (`OF_640ap`, `τ=0.70`) + Conservative Missing-Evidence** | Đóng góp chính vào `+10.48 pp` Stage 1 gain vs `B_original_32` (`p_H=0.0002`), `VRAM=6.43 GB` (`1.28 s/img`) | **TÍCH HỢP BẮT BUỘC** | Khóa revision & SHA-256 trong `model-weights.lock.json`; bổ sung guard nadir xe chụp đáy ảnh! |
| **Post-XAI Guard `G3`** | Khóa bổ sung sơn/UI trên đường với `0` GPU | **TÍCH HỢP BẮT BUỘC** | Chạy sau Stage 2 XAI. |
| **M4 Road Marking Verification (Round 11.6)** | `+8.55 pp` road editable (`p_H=0.0023`), `−77.8` boundary/1k (`p_H=0.0093`), `1.63 s/img` CPU | **TÍCH HỢP BẮT BUỘC** | Yêu cầu giữ `raw_mark_replay` cache từ Stage 1 GDINO+SAM2. |
| **Post-XAI Navigation UI Extension (`U_nav`)** | **Precision cấp component `95.08%` (`58/61`)**, `0.062 s/img` CPU | **TÍCH HỢP BẮT BUỘC** | Bổ sung vá khe hở 10px giữa minimap và nút `GUESS` ở Stage 0 `U0`! |
| **Post-XAI Thin-B0 Overhead Wire Guard (OpenCV LSD)** | **Combined Thin Recall `+43.24 pp` (`45.95% → 89.19%`)**, precision component `52.17%`, `0.368 s/img` CPU (gồm LSD) | **TÍCH HỢP BẮT BUỘC (có cờ cấu hình)** | Chi phí rất nhỏ, tác động editable toàn cục gần như bằng 0 (`−0.17 pp` sky). |
| **Wide / Low-Sat / Faded Paint (Exp D)** | Tăng marking recall `+7.35 pp` so với `I1` (Combined) và `+1.92 pp` (Set A HT), **nhưng** FP cấp component cao (`73.91%`, `68/92`), khiến `cc_per_mp_road` không giảm thêm | **TÙY CHỌN CÓ CỜ (`enable_wide_faded_paint`, mặc định `true` trong `refined_v2_safe`, `false` trong `refined_v2_clean`)** | Khuyến nghị hiệu chuẩn lại một lần trước khi bật mặc định hoặc cho phép fallback sang `I1 + U_nav + Thin-B0`. |
| **Scene Eligibility `S3` (Routing-only)** | Độ chính xác nhị phân `158/160 = 98.75%` (`2/2` indoor, `1/1` underpass, `2/3` tunnel; bỏ sót `V-D27` tunnel, FP `V-D16`) | **TÍCH HỢP TẦNG ROUTING (CHỈ ĐỊNH TUYẾN, KHÔNG SỬA MASK)** | Giữ nghiêm bất biến routing-only; bổ sung ngưỡng độ tối toàn khung để bắt tunnel tối như `V-D27`. |
| **Non-road PP-OCRv5 (Exp G)** | `OCR OFF` giữ `2/2 (100%)` điểm chữ vật lý ở `KEEP`, `0` lộ sang `INPAINT`, tiết kiệm toàn bộ dependency PaddleOCR | **LOẠI BỎ (GIỮ TẮT)** | Không đưa PaddleOCR vào môi trường core. |
| **DeepLSD (Round 11.5 B1)** | Đã thay bằng OpenCV LSD `Thin-B0` nhẹ hơn & tránh dependency ngoài | **LOẠI BỎ** | Không tích hợp. |

## 3. Thiết kế cấu hình phiên bản hóa (`legacy_v1` vs `refined_v2`)

1. **Không sửa `configs/base.json` và `configs/r42.json` hiện có:** thêm trường tùy chọn `stage1_profile: "legacy_v1" | "refined_v2"` với giá trị mặc định `"legacy_v1"` khi vắng mặt để bảo đảm 100% tương thích ngược với mọi run Phase 4, Phase 5 R4.2 và Phase 6.
2. **Tạo cấu hình riêng** `configs/stage1_refined_v2.json` kế thừa `configs/r42.json`, ghi tường minh:
   - `stage1_profile = "refined_v2"`, `stage1_algorithm_version = "s1-refined-v2.0"`.
   - Danh sách tham số đóng băng M4, Wide/Faded (có cờ bật/tắt), `U_nav`, `Thin-B0`, `S3` routing.
   - Bổ sung tham chiếu checkpoint `OF_ADE` (`shi-labs/oneformer_ade20k_swin_large`, revision cố định, SHA-256 `c0b2fe11dfecee6f...`) vào `model-weights.lock.json` dưới mục tùy chọn `dense_fallback`.

## 4. Chính sách Cache, Invalidation & Rollback

- **Khóa cache phân tầng (`shared_identity`):**
  - `segment_v2` lưu ở namespace riêng (`artifacts/shared/runs/<run>/segment_v2/`), khóa bằng `hash(stage1_algorithm_version, stage1_profile, of_ade_revision, raw_marking_sha, module_flags)`. **Tuyệt đối không ghi đè cache `segment` của `legacy_v1`!**
  - `score_v2` khóa bằng `hash(segment_v2_sha, crn_stream, n_controls=32, streetclip_rev)`. Không bao giờ tái sử dụng `score` 8-control cũ cho `segment_v2` (`stale_xai_reuse = 0`).
  - `proposal_key` của Stage 3 tự động mất hiệu lực (invalidate) khi `strength_map_hash` hoặc `caps_sha256` thay đổi, bảo đảm không bao giờ trộn proposal sinh từ `legacy_v1` với mask `refined_v2`.
- **Rollback tức thời:** chỉ cần đổi cờ CLI/config `--stage1-profile legacy_v1` (mất 0 giây, giữ nguyên toàn bộ cache lịch sử và kết quả Phase 6).

## 5. Rủi ro tương thích Phase 6 & Dự toán tài nguyên trên 1,323 nguồn

- **Rủi ro Phase 6:** Phase 6 hiện huấn luyện classifier trên tập `legacy_v1` + R4.2. Vì `refined_v2` thay đổi `caps` (tăng `+12.56 pp` diện tích chỉnh sửa) và gắn cờ `ineligible` ở tầng routing cho ~`1.9%–3.8%` ảnh indoor/tunnel, **tuyệt đối không** trộn ảnh sinh từ `refined_v2` vào pool `legacy_v1` đang chạy Phase 6; phải khóa một `pool_lock` độc lập mới khi đánh giá downstream classifier.
- **Chi phí dự toán trên toàn bộ `1,323` nguồn Train:**
  - `OneFormer OF_640ap` (`1.28 s/img`, VRAM `6.43 GB`): **`0.47 GPU-h`** trên 1 slice `1g.18gb`.
  - `Raw marking replay` (`1.44 s/img`, VRAM `2.84 GB`): **`0.53 GPU-h`** (hoặc **`0.00 GPU-h`** nếu lưu thẳng `raw_marking_union` ngay trong bước `segment`!).
  - CPU hậu xử lý (`M4 + Wide/Faded + U_nav + Thin-B0 + OpenCV LSD = 2.657 s/img`): **`0.977 CPU-h`** (dưới 1 giờ CPU đơn nhân — rẻ hơn 3× so với trần `3.0 CPU-h`!).
  - `Stage 2 StreetCLIP P2` (`32 controls`, ~`792` forwards/ảnh trung bình trên Val-160, ~`1.05M` forwards cho `1,323` nguồn): ước tính **`~30 GPU-h`** trên `1g.18gb` (tương đương ~`5 giờ` wall-clock khi chạy song song 6 slice `1g.18gb` hoặc ~`10 giờ` trên 3 slice).

## 6. Checklist 4 miếng vá nhỏ đề xuất TRƯỚC khi nâng `refined_v2` thành mặc định

1. **Vá khe hở `U0` bottom-right (`V-C02`, `V-C11`):** nối kín dải 10px giữa khung minimap và nút `GUESS` trong cấu hình Stage 0 UI mask (triệt tiêu `3/7` điểm `HIGH_INPAINT`).
2. **Bảo vệ vùng nadir/mũi xe thu thập Google Street View (`V-B22`, `V-B25`):** cấm dense fallback OneFormer gán nhãn `road` vào vùng mờ hình học đặc trưng của xe chụp tại dải đáy `y > 0.82 H` khi GDINO/SAM2 không gán `road` (triệt tiêu `2/7` điểm `HIGH_INPAINT`).
3. **Bổ sung kiểm tra độ tối hầm cho `S3` (`V-D27`):** khi median luminance khung hình rất thấp kết hợp cấu trúc tường/trần bao quanh ở nửa trên, nâng cờ `tunnel/underpass` thay vì `open_outdoor`.
4. **Đánh giá vòng riêng cho độ ổn định Stage 2 XAI (không thuộc phạm vi Round 11.8):** kiểm chứng `centroid/grid-anchored CRN` và `τ_floor` để giảm tỷ lệ lật ngưỡng `28.8%` (`46/160` nguồn) và `86` ca gộp vùng nhỏ `B09-type`.
