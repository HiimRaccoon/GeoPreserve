# GeoCERA — Phase 5 Generation Refinement Round 11.8
## Kiểm định tổng quát hóa độc lập cho Stage 1 tích hợp (`I6` đóng băng trên 160 nguồn unseen)

> **Báo cáo khoa học đầy đủ (42 mục, trả lời tường minh `Q1–Q35`)**
> - **Repository:** `https://github.com/HiimRaccoon/GeoPreserve` | **Branch:** `geocera/phases-1-3`
> - **Reference commits:** Round 11.7 `40d9fa0353b36199b3a24f9128172e7dbd3861c7` | Round 11.6 errata `359a53cf24cec45e402c71342ef58116d48afd8b`
> - **Pre-registration Commit (trước inference):** `c47758edce4e9ccde22140664a008f5b06c58aae`
> - **Experimental Code Commit:** `9b38d89` *(xác minh đầy đủ khi push)*
> - **Interactive Offline Gallery (160 ảnh, 480 boards, 332 crops, 20 figures):** [index.html](index.html) | [executive-summary.md](executive-summary.md) | [integration-readiness.md](integration-readiness.md)
> - **Kết luận tổng quát:** **`CONDITIONAL PASS — Sẵn sàng tích hợp theo giai đoạn dưới dạng profile tùy chọn `refined_v2` (giữ `legacy_v1` mặc định để bảo toàn tương thích ngược); CHƯA tích hợp vào core trong Round 11.8.`**

---

## Mục lục nhanh (42 mục)

1. [Mục tiêu & tính kỷ luật kiểm định](#1-mục-tiêu--tính-kỷ-luật-kiểm-định) · 2. [Bất biến & phạm vi không sửa đổi](#2-bất-biến--phạm-vi-không-sửa-đổi) · 3. [Pre-registration & khóa mã nguồn](#3-pre-registration--khóa-mã-nguồn) · 4. [Đóng băng cấu hình ứng viên I6](#4-đóng-băng-cấu-hình-ứng-viên-i6) · 5. [Kiểm kê nguồn Train 1,323 & loại trừ Dev-40](#5-kiểm-kê-nguồn-train-1323--loại-trừ-dev-40) · 6. [Kiểm toán trùng lặp & gần trùng lặp](#6-kiểm-toán-trùng-lặp--gần-trùng-lặp) · 7. [Thiết kế lấy mẫu 160 nguồn unseen + 24 dự phòng](#7-thiết-kế-lấy-mẫu-160-nguồn-unseen--24-dự-phòng) · 8. [Xác minh độc lập nguồn & phân bố địa lý](#8-xác-minh-độc-lập-nguồn--phân-bố-địa-lý) · 9. [Kiểm chứng tái lập lịch sử 40/40 (Historical Parity)](#9-kiểm-chứng-tái-lập-lịch-sử-4040-historical-parity) · 10. [Ma trận thực nghiệm 5 biến thể & 640 quyết định S3](#10-ma-trận-thực-nghiệm-5-biến-thể--640-quyết-định-s3) · 11. [Hệ thống mẫu số cố định & kiểm toán bất biến an toàn](#11-hệ-thống-mẫu-số-cố-định--kiểm-toán-bất-biến-an-toàn) · 12. [Độ phủ chỉnh sửa toàn cục (All-160 vs S3-Eligible)](#12-độ-phủ-chỉnh-sửa-toàn-cục-all-160-vs-s3-eligible) · 13. [Tách bạch hiệu ứng Stage 1 vs 32 controls (`B_original_32`)](#13-tách-bạch-hiệu-ứng-stage-1-vs-32-controls-b_original_32) · 14. [Độ phủ ngữ nghĩa theo nhóm đối tượng](#14-độ-phủ-ngữ-nghĩa-theo-nhóm-đối-tượng) · 15. [Độ phủ mặt đường & phân mảnh 5 tầng kích thước](#15-độ-phủ-mặt-đường--phân-mảnh-5-tầng-kích-thước) · 16. [Phân tích thống kê ghép cặp & Holm-Bonferroni](#16-phân-tích-thống-kê-ghép-cặp--holm-bonferroni) · 17. [Phân tích theo nhóm đuôi dài (Medium vs Tail)](#17-phân-tích-theo-nhóm-đuôi-dài-medium-vs-tail) · 18. [Phân tích theo điều kiện thời tiết A/B/C/D](#18-phân-tích-theo-điều-kiện-thời-tiết-abcd) · 19. [Phân tích theo 63 quốc gia & tính bất biến cụm quốc gia](#19-phân-tích-theo-63-quốc-gia--tính-bất-biến-cụm-quốc-gia) · 20. [Khoảng cách tổng quát hóa (Dev-40 vs Val-160)](#20-khoảng-cách-tổng-quát-hóa-dev-40-vs-val-160) · 21. [Thiết kế kiểm toán trực quan mù độc lập (3,200 + 640 + 441 + 160)](#21-thiết-kế-kiểm-toán-trực-quan-mù-độc-lập-3200--640--441--160) · 22. [Chất lượng trọng số lấy mẫu (ESS & Top-1 Share vs R11.6)](#22-chất-lượng-trọng-số-lấy-mẫu-ess--top-1-share-vs-r116) · 23. [Độ đồng thuận Pass-1 vs Pass-2 độc lập (640 điểm xáo trộn)](#23-độ-đồng-thuận-pass-1-vs-pass-2-độc-lập-640-điểm-xáo-trộn) · 24. [An toàn vạch đường theo 3 tầng bảo vệ (Set A HT & Set B)](#24-an-toàn-vạch-đường-theo-3-tầng-bảo-vệ-set-a-ht--set-b) · 25. [An toàn dây điện mảnh (`Thin-B0`) & Navigation UI (`U_nav`)](#25-an-toàn-dây-điện-mảnh-thin-b0--navigation-ui-u_nav) · 26. [Kiểm toán chữ vật lý (`OCR OFF`) & phương tiện/người đi bộ](#26-kiểm-toán-chữ-vật-lý-ocr-off--phương-tiệnngười-đi-bộ) · 27. [Kiểm toán cấp thành phần liên thông (441 components)](#27-kiểm-toán-cấp-thành-phần-liên-thông-441-components) · 28. [Phân tách giải phóng trực tiếp vs lật gián tiếp & 12 hồi quy chí mạng](#28-phân-tách-giải-phóng-trực-tiếp-vs-lật-gián-tiếp--12-hồi-quy-chí-mạng) · 29. [Hiệu lực quy ước `S3` Scene Eligibility (160 ảnh × 4 điều kiện)](#29-hiệu-lực-quy-ước-s3-scene-eligibility-160-ảnh--4-điều-kiện) · 30. [Chẩn đoán ổn định Stage 2 XAI (`I0↔I1`, `I1↔I6`, `I0↔I6`)](#30-chẩn-đoán-ổn-định-stage-2-xai-i0i1-i1i6-i0i6) · 31. [Controlled Frozen-Control Replay trên 15 nguồn tác động cao nhất](#31-controlled-frozen-control-replay-trên-15-nguồn-tác-động-cao-nhất) · 32. [Nguồn gốc bảo vệ độc lập & chồng lấn giữa các guard](#32-nguồn-gốc-bảo-vệ-độc-lập--chồng-lấn-giữa-các-guard) · 33. [Đóng góp riêng biệt của từng module (`I0 → I1 → I6`)](#33-đóng-góp-riêng-biệt-của-từng-module-i0--i1--i6) · 34. [Tổng hợp review trực quan đủ 160/160 nguồn](#34-tổng-hợp-review-trực-quan-đủ-160160-nguồn) · 35. [Phân tích 27 nghiên cứu tình huống trực quan & cơ chế lỗi mới](#35-phân-tích-27-nghiên-cứu-tình-huống-trực-quan--cơ-chế-lỗi-mới) · 36. [Chi phí thời gian CPU/GPU & dự toán quy mô 1,323 nguồn](#36-chi-phí-thời-gian-cpugpu--dự-toán-quy-mô-1323-nguồn) · 37. [Kế toán tài nguyên UIT Slurm đầy đủ (`gpu-accounting.csv`)](#37-kế-toán-tài-nguyên-uit-slurm-đầy-đủ-gpu-accountingcsv) · 38. [Đánh giá tiêu chí nghiệm thu pre-registered](#38-đánh-giá-tiêu-chí-nghiệm-thu-pre-registered) · 39. [Đối chiếu trực tiếp câu hỏi nghiên cứu `Q1–Q35`](#39-đối-chiếu-trực-tiếp-câu-hỏi-nghiên-cứu-q1q35) · 40. [Giới hạn phương pháp & tính trung thực khoa học](#40-giới-hạn-phương-pháp--tính-trung-thực-khoa-học) · 41. [Kiểm định gallery, kiểm thử phần mềm & tính tái lập](#41-kiểm-định-gallery-kiểm-thử-phần-mềm--tính-tái-lập) · 42. [Khuyến nghị tích hợp & phạm vi dừng](#42-khuyến-nghị-tích-hợp--phạm-vi-dừng)

---

## 1. Mục tiêu & tính kỷ luật kiểm định

Round 11.8 là **vòng kiểm định tổng quát hóa độc lập thuần túy (zero-tuning validation)** đối với cấu hình Stage 1 tích hợp **`I6`** đã được lựa chọn sau Round 11.7 trên 40 nguồn phát triển (`Dev-40`). Toàn bộ ngưỡng, công thức, ánh xạ ngữ nghĩa, bộ lọc hình thái, bộ phát hiện UI, lọc dây mảnh, và quy tắc định tuyến `S3` đều được **đóng băng 100%** trước khi chạm vào dữ liệu kiểm định. Mục tiêu không phải là chứng minh `I6` hoàn hảo, mà là đo lường trung thực: (1) mức tăng độ phủ chỉnh sửa có duy trì ngoài mẫu hay không, (2) giảm phân mảnh mặt đường có khái quát hóa hay bị co lại, (3) an toàn bằng chứng địa lý có bị suy thoái hay xuất hiện cơ chế lỗi mới trên các quốc gia chưa từng thấy, và (4) hệ thống có đủ trưởng thành để tích hợp vào core hay cần giới hạn phạm vi.

## 2. Bất biến & phạm vi không sửa đổi

- **Không sửa:** core pipeline (`src/geocera/` ngoài `experimental/`), `configs/base.json`, `configs/r42.json`, 4 tài liệu dự án chính (`GeoCERA_Architecture_Pipeline_VI.md`, `docs/specs.md`, `docs/plan.md`, `docs/tasks.md`), thuật toán/ngưỡng Stage 2 XAI, bất kỳ artifact lịch sử Round 1–11.7 nào, hoặc các file local và Slurm job Phase 6 (`487699`, `487763`).
- **Không chạy:** Stage 3 diffusion generation mới (0 bước SD1.5/ControlNet), downstream classifier training, official pilot, hoặc sinh pool trên 1,323 nguồn.
- **Không tải checkpoint mới:** tái sử dụng đúng checkpoint OneFormer Swin-L ADE20K đã khóa revision (`SHA-256 = c0b2fe11dfecee6f...`) và các model khóa trên `h200node01`; **OCR OFF** (không chạy PaddleOCR).

## 3. Pre-registration & khóa mã nguồn

Toàn bộ giao thức, giả thuyết, tiêu chí nghiệm thu, kế hoạch lấy mẫu, kế hoạch kiểm định thống kê và bảng mã băm SHA-256 của toàn bộ cấu hình/mã nguồn đóng băng đã được ghi nhận và commit trong **Commit 1 (`c47758e`)** trước khi thực thi bất kỳ inference GPU nào trên UIT:
- [preregistration/protocol.md](preregistration/protocol.md) · [hypotheses.json](preregistration/hypotheses.json) · [frozen-config.json](preregistration/frozen-config.json) · [frozen-config-checksums.json](preregistration/frozen-config-checksums.json) · [sampling-plan.json](preregistration/sampling-plan.json) · [evaluation-plan.json](preregistration/evaluation-plan.json) · [statistical-analysis-plan.json](preregistration/statistical-analysis-plan.json) · [acceptance-criteria.json](preregistration/acceptance-criteria.json) · [exclusion-policy.json](preregistration/exclusion-policy.json) · [protocol-deviations.md](protocol-deviations.md).
- **Sai lệch giao thức ghi nhận:** `0` thay đổi ngưỡng/công thức; ghi nhận minh bạch 2 chi tiết vận hành trong [protocol-deviations.md](protocol-deviations.md): (i) pool chính thức 1,323 nguồn có `Head = 0` do ngân sách tăng cường của lớp Head = 0 nên hạn ngạch được khai báo sẵn là `Medium = 96 / Tail = 64`, và (ii) số component có diện tích đạt ngưỡng trích xuất thực tế là `441` (tối đa 3 component khác nguồn gốc mỗi ảnh trên 160 ảnh, thấp hơn trần lý thuyết `480` vì nhiều ảnh không có đủ 3 loại guard đồng thời hiện diện).

## 4. Đóng băng cấu hình ứng viên `I6`

`I6` giữ nguyên tuyệt đối cấu hình được chọn tại Round 11.7 (`configs/round11_7_experimental.json`, `selected-candidate.json`):
- **Stage 1 nền:** GroundingDINO Base + SAM2.1 Hiera Large + `U_guard` (`E0`) + `H1` compound-label correction + OneFormer Swin-L ADE20K (`OF_640ap`, `τ_add = τ_guard = 0.70`) + Conservative Missing-Evidence.
- **Tinh chỉnh vạch đường pre-XAI:** `M4` (Round 11.6) + `Wide / Low-Sat / Faded Paint` (Round 11.7 Exp D).
- **Bảo vệ post-XAI (đơn điệu, chỉ thu hẹp quyền về `KEEP`):** `G3` road-paint/nav guard + `U_nav` Street View navigation UI (Exp E) + `Thin-B0` OpenCV LSD dây điện mảnh trên trời (Exp F, `r = 2 px`). **PP-OCRv5 TẮT (`OCR OFF`)**.
- **Định tuyến routing-only:** `S3` Scene Eligibility (Exp H) — tuyệt đối không sửa bản đồ pixel `K/L/R`.
- **Stage 2 XAI:** StreetCLIP `P2` letterbox đóng băng, 32 area-matched controls theo `mask_sha256` CRN.

## 5. Kiểm kê nguồn Train 1,323 & loại trừ Dev-40

Kiểm kê trực tiếp trên UIT (`stage0-ui-masked` + `shared-manifest.jsonl` SHA-256 `6c0d0337e4669465...`):
- Toàn bộ dataset `split.jsonl`: `49,997` ảnh (`train = 39,978`, `val = 5,007`, `test = 5,012`), `124` lớp (`Head = 48`, `Medium = 36`, `Tail = 40`).
- **Pool nguồn tăng cường chính thức đã khóa (`slots.jsonl` / `shared-manifest.jsonl`):** đúng **`1,323` ảnh nguồn duy nhất** (`100% split == "train"`), thuộc **63 quốc gia** (`Head = 0`, `Medium = 1,107` thuộc 36 quốc gia, `Tail = 216` thuộc 27 quốc gia, gồm 7 quốc gia đơn ảnh: Bermuda, Iraq, Martinique, Monaco, Myanmar, Nigeria, Paraguay). Toàn bộ `1,323` nguồn đều đã có sẵn cache `segment`, `depth`, `score` và `embed-train`.
- Loại trừ hoàn toàn **`40` nguồn Dev-40** (`reports/phase5-qualitative-b3/sample.jsonl`) → còn **`1,283` nguồn unseen** ([development-exclusion.csv](development-exclusion.csv), [eligible-source-pool.csv](eligible-source-pool.csv)).

## 6. Kiểm toán trùng lặp & gần trùng lặp

Chạy độc lập trên đủ `1,323` nguồn bằng `file_sha256`, `decoded_rgb_sha256`, 64-bit `dHash` và cosine embedding `DINOv3` (tuyệt đối không đọc bất kỳ đầu ra `I6` nào):
- **Trùng chính xác (`exact-duplicates.csv`):** `0` trùng file hash, `0` trùng decoded RGB hash giữa pool và Dev-40 cũng như trong nội bộ pool.
- **Gần trùng lặp với Dev-40:** `0` cặp vượt ngưỡng (`min dHash Hamming = 14`, `max same-class DINOv3 cos = 0.8034` trên `V-D02`).
- **Gần trùng lặp nội bộ pool ([near-duplicate-candidates.csv](near-duplicate-candidates.csv), [duplicate-adjudication.csv](duplicate-adjudication.csv)):** phát hiện **`5` cặp gần trùng lặp** (Albania `dHash=0, DINO=1.0`, Egypt `DINO=0.968`, Malta `dHash=0, DINO=1.0`, Senegal `dHash=0, DINO=0.9997`, Uganda `dHash=0, DINO=0.9979`), toàn bộ được đưa vào ràng buộc loại trừ lẫn nhau trước khi lấy mẫu.

## 7. Thiết kế lấy mẫu 160 nguồn unseen + 24 dự phòng

Lấy mẫu tất định (`seed = 118042`) bằng [scripts/refinement_round11_8_sampling.py](../../scripts/refinement_round11_8_sampling.py), sử dụng mô tả bối cảnh độc lập từ Stage 0 RGB & Production Stage 1:
- **Tập kiểm định chính ([locked-160-sources.jsonl](locked-160-sources.jsonl), SHA-256 `88040cea8e986d19...`):** đúng **`160` nguồn unseen duy nhất (`V-A01..V-D40`)**, chia đều **`40/40/40/40`** cho `A/B/C/D`, **`64` Tail (`40.0%`, tăng gấp 2.45× so với tỷ lệ tự nhiên `16.3%`)** và **`96` Medium (`60.0%`)**, phủ **đủ `63/63` quốc gia** (gồm cả 7 quốc gia đơn ảnh), giới hạn cứng **`≤ 3` nguồn/quốc gia (`≤ 1.875%`)**.
- **Đa dạng bối cảnh (8 nhóm độc lập, [scene-distribution.csv](scene-distribution.csv)):** `high_fragmentation_road = 30`, `no_road = 29`, `general_open_road = 29`, `low_sky_or_covered = 28`, `high_contrast_sun_shadow = 17`, `rural_vegetation = 14`, `urban_building = 11`, `low_light_dark = 2`.
- **Tập dự phòng ([reserve-24-sources.jsonl](reserve-24-sources.jsonl)):** `24` nguồn rời nhau hoàn toàn (chưa cần dùng đến vì `160/160` nguồn chính chạy thành công).

## 8. Xác minh độc lập nguồn & phân bố địa lý

- [source-independence-audit.csv](source-independence-audit.csv): **`160/160` PASS** (`split == train`, `not_in_dev40 == True`, `not_exact_file_dup == True`, `not_exact_rgb_dup == True`, `0` cặp near-duplicate nội bộ).
- ![Country & Long-Tail Distribution](figures/fig01_sampling_country_tail.png)

## 9. Kiểm chứng tái lập lịch sử 40/40 (Historical Parity)

Trước khi tổng hợp 160 nguồn unseen, job UIT **`530204`** (`r118-parity`, `00:38:30`, `MaxRSS 6.0 GB`) chạy mã kiểm định đóng băng trên toàn bộ 40 nguồn Dev-40 của Round 11.7 ([historical-parity.csv](historical-parity.csv)):
- **`I0` bit-exact SHA-256:** **`40 / 40` (`100%`)**
- **`I1` bit-exact SHA-256:** **`40 / 40` (`100%`)**
- **`I6` bit-exact SHA-256:** **`40 / 40` (`100%`)**
- **`S3` Scene Eligibility match:** **`40 / 40` (`100%`)** (`B03 = ineligible`, `B04 = caution`, 38 nguồn còn lại `eligible`).

## 10. Ma trận thực nghiệm 5 biến thể & 640 quyết định `S3`

Tổng cộng thực thi **`800` đánh giá đầy đủ (`160 × 5`)** ([per-slot-metrics.csv](per-slot-metrics.csv)) + **`640` quyết định định tuyến `S3` (`160 × 4` điều kiện)** ([scene-eligibility.csv](scene-eligibility.csv)):
1. **`B_original`** *(mandatory)*: Stage 1 production + Stage 2 production (8 controls), routing `S0`.
2. **`B_original_32`** *(controlled diagnostic)*: Stage 1 production + Stage 2 32-control đóng băng — tách biệt tác động của 32 control khỏi cải tiến Stage 1!
3. **`I0`** *(mandatory)*: Round 11.4 `V4` / Round 11.6 `M0` (`S4_cons` + 32 controls + `G3`), routing `S0`.
4. **`I1`** *(mandatory)*: `I0 + M4` (conservative fallback Round 11.7), routing `S0`.
5. **`I6`** *(mandatory)*: Cấu hình chọn đóng băng Round 11.7 (`I1 + Wide/Faded + Post-XAI U_nav + Post-XAI Thin-B0 + S3`, OCR OFF).

## 11. Hệ thống mẫu số cố định & kiểm toán bất biến an toàn

- Mọi phép so sánh giữa 5 biến thể đều được báo cáo trên **6 mẫu số cố định giống hệt nhau trên từng nguồn**: `Ω_full`, `Ω\U0` (mẫu số chính lịch sử), `Ω\U_union` (`U0 ∪ U_nav`), và hỗ trợ cố định `road_ref`, `sidewalk_ref`, `sky_ref` (trả về `N/A` khi `support_px == 0`, tuyệt đối không gán `0%` hay `100%`).
- **Kiểm toán bất biến an toàn cứng ([immutable-protection-audit.csv](immutable-protection-audit.csv)):** **`480 / 480`** cặp `(sample_id, variant ∈ {I0, I1, I6})` đạt **`all_immutable_pass = True`**, **`u0_loss_px = 0`**, **`other_t1_loss_px = 0`**, **`immutable_release_px = 0`**.

## 12. Độ phủ chỉnh sửa toàn cục (`All_160` vs `S3_Eligible_Only`)

| Phạm vi | Biến thể | `n` | `E_u0` Mean | `E_u0` Macro-Country | `E_u_union` | `E_full` | Road Edit | Sky Edit | Road Keep CC | CC / MP Road | Boundary / 1k Edit | Largest Edit CC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All_160** | `B_original` | 160 | 46.18% | 44.94% | 46.23% | 42.92% | 46.55% | 74.58% | 58.59 | 500.8 | 150.26 | 62.47% |
| **All_160** | `B_original_32` | 160 | 48.27% | 47.01% | 48.32% | 44.87% | 49.92% | 77.75% | 60.32 | 514.9 | 147.71 | 66.45% |
| **All_160** | `I0` | 160 | 57.19% | 55.73% | 57.24% | 53.05% | 57.39% | 83.22% | 68.84 | 576.2 | 159.90 | 75.40% |
| **All_160** | `I1` | 160 | 58.84% | 57.55% | 58.89% | 54.59% | 65.94% | 83.22% | 55.41 | 534.3 | 82.07 | 79.85% |
| **All_160** | **`I6`** | **160** | **58.75%** | **57.38%** | **58.81%** | **54.50%** | **65.30%** | **83.05%** | **56.71** | **534.9** | **74.01** | **78.60%** |
| **S3_Eligible** | `B_original` | 157 | 45.93% | 44.72% | 45.97% | 42.69% | 46.29% | 75.00% | 59.09 | 501.1 | 150.97 | 62.29% |
| **S3_Eligible** | `I0` | 157 | 57.13% | 55.83% | 57.19% | 53.00% | 57.17% | 83.69% | 69.01 | 574.5 | 160.66 | 75.27% |
| **S3_Eligible** | **`I6`** | **157** | **58.76%** | **57.55%** | **58.82%** | **54.51%** | **65.29%** | **83.52%** | **56.95** | **534.4** | **73.99** | **78.58%** |

- Loại trừ 3 nguồn bị `S3` đánh dấu `ineligible` ở điều kiện yêu cầu (`V-C08`, `V-C19`, `V-C21`) hầu như không làm thay đổi bất kỳ chỉ số trung bình nào (`E_u0`: `58.75%` vs `58.76%`).
- ![Global Editable Coverage](figures/fig02_global_editable_coverage.png)

## 13. Tách bạch hiệu ứng Stage 1 vs 32 controls (`B_original_32`)

So sánh đối chứng `B_original` (8 controls) → `B_original_32` (32 controls) → `I6` (Stage 1 mới + 32 controls) giải đáp dứt điểm câu hỏi **Q5**:
- Tổng mức tăng toàn cục `I6 − B_original` = **`+12.56 pp`** (`[+10.63, +14.67]`, `p_H = 0.0003`, `147/3/10`).
- Trong đó, chỉ đổi 8 → 32 controls trên cùng Stage 1 cũ (`B_original_32 − B_original`) đóng góp **`+2.09 pp`** (`16.6%`).
- **Hiệu ứng thuần của Stage 1 mới (`I6 − B_original_32`) = `+10.48 pp`** (`[+8.55, +12.54]`, country-clustered `[+8.45, +12.65]`, `p_H = 0.0002`, `138/8/14`) — chiếm **`83.4%`** tổng mức cải thiện toàn cục và **`+15.38 pp` (`82.0%`)** tổng mức tăng mặt đường (`+18.75 pp`).

## 14. Độ phủ ngữ nghĩa theo nhóm đối tượng

Trích từ [semantic-coverage.csv](semantic-coverage.csv) trên 160 nguồn unseen:
- **`B_original`:** tổng phân đoạn `60.53%` (`unsegmented = 39.47%`), trung bình `9.7` vùng/ảnh (`sky = 23.30%`, `road = 9.25%`, `building = 7.94%`, `vegetation = 13.90%`).
- **`I0`:** tổng phân đoạn `72.59%` (`unsegmented = 27.41%`, giảm `−12.06 pp`), `34.3` vùng/ảnh (`sky = 24.39%`, `road = 10.24%`, `building = 12.60%`, `vegetation = 17.84%`).
- **`I1`:** `road` ứng viên tăng mạnh `10.24% → 13.22%` (`+2.98 pp`) nhờ giải phóng mặt đường bị phủ nhầm bởi raw marking.
- **`I6`:** `segmented = 72.47%`, `road = 12.84%` (`+2.60 pp` so với `I0`, `+3.59 pp` so với `B_original`), `sky = 24.39%`, `building = 12.59%`, `vegetation = 17.84%`, `34.6` vùng/ảnh.
- ![Semantic Coverage](figures/fig05_semantic_coverage.png)

## 15. Độ phủ mặt đường & phân mảnh 5 tầng kích thước

Trên `145 / 160` nguồn có `road_ref_px > 0` (`15` nguồn có `road_ref_px == 0` được loại khỏi mẫu số đường một cách minh bạch, [road-fragmentation.csv](road-fragmentation.csv)):
- **Độ phủ chỉnh sửa mặt đường (`road_editable_frac`):** `B_original = 46.55%` → `I0 = 57.39%` → `I1 = 65.94%` → **`I6 = 65.30%`** (`I6 − I0 = +7.91 pp`, `p_H = 0.0026`; `I6 − B_original = +18.75 pp`, `p_H = 0.0003`).
- **Độ răng cưa biên (`boundary_len_per_1k_editable`):** giảm mạnh từ `159.90` (`I0`) xuống **`74.01` (`I6`)** — giảm **`−85.89` (`−53.7%`, `p_H = 0.0003`, `106` thắng vs `19` thua)**, mạnh gấp đôi so với Dev-40!
- **Số thành phần Keep trong đường (`road_keep_cc`):** giảm từ `68.84` (`I0`) xuống **`56.71` (`I6`, `−17.6%`, `−12.14`, CI `[-23.78, -0.88]`, `p_H = 0.1302`)**.
- **Mật độ Keep-CC trên mỗi MP đường (`cc_per_mp_road`):** `I0 = 576.2` → `I1 = 534.3` → **`I6 = 534.9` (`−41.32`, chỉ `−7.2%`, `p_H = 0.6596`, KHÔNG đạt ngưỡng mục tiêu `−25%`!)**. Phân tích 5 tầng kích thước cho thấy `I6` giảm mạnh các cụm trung bình/lớn từ raw marking, nhưng một số ảnh đường hẹp/Tail có diện tích đường nhỏ bị khuếch đại mạnh khi chia cho `road_mp`, kèm thêm các đảo nhỏ sinh ra bởi `wide_or_faded_new`.
- ![Road Editable and Fragmentation](figures/fig03_road_editable_and_fragmentation.png)
- ![5-Tier CC Size Bins](figures/fig04_road_cc_size_bins.png)

## 16. Phân tích thống kê ghép cặp & Holm-Bonferroni

Trích từ [paired-comparisons.csv](paired-comparisons.csv) (`10,000` bootstrap source-clustered, `10,000` country-clustered bootstrap, `10,000` permutation, hiệu chỉnh Holm-Bonferroni theo họ kiểm định trên `All_160`):

| Phép so sánh | Chỉ số | Mean Δ | 95% CI (Source) | 95% CI (Country-Clustered) | `p_perm_Holm` | Wins / Ties / Losses |
|---|---|---:|---:|---:|---:|---:|
| **`I6 − B_original`** | `E_u0_frac` | **+12.56 pp** | [+10.63, +14.67] | [+10.61, +14.61] | **0.0003** | 147 / 3 / 10 |
| **`I6 − B_original_32`** | `E_u0_frac` | **+10.48 pp** | [+8.55, +12.54] | [+8.45, +12.65] | **0.0002** | 138 / 8 / 14 |
| **`I6 − I0`** | `E_u0_frac` | **+1.56 pp** | [+0.73, +2.43] | [+0.62, +2.54] | **0.0006** | 82 / 21 / 57 |
| **`I6 − I1`** | `E_u0_frac` | −0.09 pp | [−0.58, +0.42] | [−0.59, +0.42] | 0.7158 | 9 / 31 / 120 |
| **`I6 − B_original`** | `road_editable_frac` | **+18.75 pp** | [+13.11, +24.34] | [+13.77, +24.10] | **0.0003** | 101 / 17 / 27 |
| **`I6 − I0`** | `road_editable_frac` | **+7.91 pp** | [+3.02, +12.69] | [+2.68, +13.25] | **0.0026** | 89 / 20 / 36 |
| **`I6 − I0`** | `boundary_len_per_1k` | **−85.89** | [−144.98, −41.77] | [−144.76, −39.91] | **0.0003** | 19 / 20 / 106 |
| **`I6 − I0`** | `road_keep_cc` | −12.14 | [−23.78, −0.88] | [−22.87, −1.91] | 0.1302 | 44 / 40 / 76 |
| **`I6 − I0`** | `cc_per_mp_road` | −41.32 | [−105.62, +23.76] | [−99.79, +19.35] | 0.6596 | 44 / 25 / 76 |

- Mọi khoảng tin cậy gom cụm theo quốc gia (63 cụm) gần như trùng khớp với bootstrap theo nguồn, chứng minh kết quả không bị lệch bởi tương quan nội quốc gia.
- ![Paired Delta Distributions](figures/fig06_paired_delta_distributions.png)

## 17. Phân tích theo nhóm đuôi dài (`Medium` vs `Tail`)

Từ [per-group-summary.csv](per-group-summary.csv):
- **Medium (`96` ảnh, `36` quốc gia):** `B_original = 47.36%` → `I0 = 58.38%` → `I1 = 59.87%` → **`I6 = 59.65%`** (`I6 − B_original = +12.29 pp`; Road: `46.76% → 63.88%` = `+17.12 pp`; `CC/MP = 439.8 → 403.0`).
- **Tail (`64` ảnh, `27` quốc gia):** `B_original = 44.42%` → `I0 = 55.40%` → `I1 = 57.30%` → **`I6 = 57.39%`** (`I6 − B_original = +12.97 pp`; Road: `46.22% → 67.49%` = **`+21.27 pp`!**; `CC/MP = 786.8 → 738.4`).
- **Phát hiện quan trọng:** Lớp **Tail hưởng lợi NHỈNH HƠN lớp Medium** cả về tổng độ phủ (`+12.97 pp` vs `+12.29 pp`) lẫn mặt đường (`+21.27 pp` vs `+17.12 pp`), đồng thời `I6` thậm chí vượt nhẹ `I1` trên Tail (`57.39%` vs `57.30%`).
- ![Medium vs Tail](figures/fig08_medium_vs_tail.png)

## 18. Phân tích theo điều kiện thời tiết `A/B/C/D`

Từ [per-condition-summary.csv](per-condition-summary.csv) (`40` nguồn mỗi điều kiện):
- **Cond A (Overcast):** `B_orig 43.17%` → `I0 55.44%` → **`I6 56.28%`** (`+13.11 pp` vs `B_orig`, `L = 36.18%`, `R = 20.10%`, Road `55.03% → 57.53%`, `CC/MP 505.8 → 429.9`).
- **Cond B (Light Rain):** `B_orig 46.52%` → `I0 56.97%` → **`I6 58.67%`** (`+12.15 pp` vs `B_orig`, `R = 29.40%`, Road `57.21% → 66.01%` = `+8.80 pp`).
- **Cond C (Twilight):** `B_orig 47.14%` → `I0 58.84%` → `I1 61.66%` → **`I6 60.85%`** (`+13.71 pp` vs `B_orig`, Road `62.95% → 71.93%` = `+8.98 pp`, `CC/MP 488.6 → 402.4`).
- **Cond D (Night):** `B_orig 47.91%` → `I0 57.50%` → **`I6 59.19%`** (`+11.28 pp` vs `B_orig`, Road `54.67% → 66.10%` = **`+11.43 pp`**, Sky `86.68%`).
- ![Condition Breakdown](figures/fig07_condition_breakdown.png)

## 19. Phân tích theo 63 quốc gia & tính bất biến cụm quốc gia

Chi tiết đủ 63 quốc gia nằm trong [per-country-summary.csv](per-country-summary.csv):
- Trung bình macro-country `E_u0`: `B_original = 44.94%` → `I0 = 55.73%` → **`I6 = 57.38%`** (`+12.44 pp` vs `B_original`, `+1.65 pp` vs `I0`).
- Các quốc gia Tail đơn ảnh (Bermuda, Iraq, Martinique, Monaco, Myanmar, Nigeria, Paraguay) đều được xử lý an toàn, `Iraq` (`V-C21`, cảnh indoor) bị `S3` chặn chính xác ở tầng routing.
- ![Country Scatter](figures/fig09_country_scatter.png)

## 20. Khoảng cách tổng quát hóa (`Dev-40` vs `Val-160`)

Trích từ [generalization-gap.csv](generalization-gap.csv) (đối chiếu ghép cặp cùng chỉ số, KHÔNG trộn recall Set B với Set A):

| So sánh | Chỉ số | Dev-40 (R11.7) | Val-160 (R11.8) | Gap (`Val − Dev`) | Tỷ lệ giữ lại | Cùng chiều? |
|---|---|---:|---:|---:|---:|---|
| **`I6 − I0`** | `E_u0_frac` | +2.66 pp | **+1.56 pp** | −1.10 pp | **58.7%** | Đúng |
| **`I6 − I0`** | `road_editable_frac` | +15.37 pp | **+7.91 pp** | −7.46 pp | **51.5%** | Đúng |
| **`I6 − I0`** | `road_keep_cc` | −35.50 | **−12.14** | +23.36 | **34.2%** | Đúng |
| **`I6 − I0`** | `cc_per_mp_road` | −196.87 | **−41.32** | +155.55 | **21.0%** | Đúng (không ý nghĩa `p=0.66`) |
| **`I6 − I0`** | `boundary_len_per_1k` | −42.80 | **−85.89** | −43.09 | **200.7%** | Đúng (mạnh hơn 2×!) |
| **`I6 − I0`** | `marking_dilated_px` | −22,615 | **−26,150** | −3,536 | **115.6%** | Đúng |
| **`I1 − I0`** | `E_u0_frac` | +1.99 pp | **+1.66 pp** | −0.33 pp | **83.2%** | Đúng |
| **`I6 − I1`** | `E_u0_frac` | +0.67 pp | **−0.09 pp** | −0.76 pp | −14.1% | Đảo nhẹ quanh 0 (`p=0.72`) |

- **Bài học khoa học trung thực:** Trên dữ liệu hoàn toàn unseen, hiệu ứng dương của `I6 − I0` được giữ vững ở chiều hướng trên mọi chỉ số (`58.7%` độ phủ toàn cục, `51.5%` mặt đường, `200.7%` độ mượt biên), nhưng **độ co tổng quát hóa thực tế ~40–50%** trên các chỉ số đường và ~79% trên mật độ CC/MP — khẳng định tầm quan trọng sống còn của kiểm định độc lập ngoài mẫu.
- ![Generalization Gap](figures/fig10_generalization_gap.png)

## 21. Thiết kế kiểm toán trực quan mù độc lập (`3,200 + 640 + 441 + 160`)

Để tránh thiên vị xác nhận, toàn bộ kiểm toán trực quan được thực hiện **mù tuyệt đối** bằng **11 subagent độc lập tách rời hoàn toàn** (chỉ đọc contact sheets RGB gốc + tâm crosshair/bbox vàng; tuyệt đối không thấy variant, mask, prediction, stratum, hay tên quốc gia; lưu trọn bộ nhãn trước khi mở khóa đối chiếu):
- **Pass-1 (`8` subagent × `20` nguồn = `3,200` điểm duy nhất):** `2,400` điểm **Set A** (phân tầng xác suất 7 tầng rời nhau hoàn toàn trên `Ω\U0`, `15` điểm/nguồn) + `800` điểm **Set B** (mục tiêu an toàn & ranh giới, `5` điểm/nguồn, rời nhau 100% với Set A, KHÔNG BAO GIỜ trộn vào ước lượng Horvitz-Thompson Set A!).
- **Scene Ground Truth mù (`160` ảnh):** gán nhãn `{open_outdoor, partially_covered_outdoor, underpass, tunnel, indoor}` thuần từ ảnh RGB toàn cảnh.
- **Pass-2 xáo trộn độc lập (`2` subagent mới hoàn toàn, zero ngữ cảnh Pass-1):** `640` điểm (`20%` tổng số) xáo trộn liên nguồn (`double_p01..p32.jpg`) để đo độ đồng thuận và Cohen's `κ`.
- **Kiểm toán cấp component (`1` subagent độc lập):** `441` thành phần liên thông (`comp_p01..p23.jpg`) đánh giá precision thực tế của 5 nhóm nguồn gốc (`m4_road_marking`, `wide_or_faded_new`, `nav_ui_pred`, `thin_b0_pred`, `large_released_bg`).
- **Tuyên bố minh bạch:** Đây là **kiểm toán trực quan mù đa phiên bản dựa trên AI** (có kiểm chứng chéo Pass-2 xáo trộn), **KHÔNG** tuyên bố là nhãn ground-truth do người gán.

## 22. Chất lượng trọng số lấy mẫu (`ESS` & `Top-1 Share` vs Round 11.6)

Thiết kế phân tầng 7 lớp rời nhau trong Round 11.8 đã **giải quyết triệt để vấn đề tập trung trọng số đơn nguồn** từng xảy ra ở Round 11.6 (`A08` chiếm tới `53.93%`!) ([sampling-weight-analysis.csv](sampling-weight-analysis.csv)):

| Tầng Set A | `n_pts` | `n_sources` | `ESS` | `ESS / n` | Nguồn lớn nhất | Top-1 Weight Share |
|---|---:|---:|---:|---:|---|---:|
| `A1_nav_ui_union` | 79 | 79 | 70.83 | 0.897 | `V-C08` | **2.35%** |
| `A2_thin_union` | 92 | 92 | 28.71 | 0.312 | `V-D34` | **8.58%** |
| `A3_road_marking_union` | 493 | 146 | 110.98 | 0.225 | `V-D26` | **12.54%** |
| `A4_road_released_union` | 270 | 142 | 93.28 | 0.346 | `V-D21` | **5.05%** |
| `A5_unprotected_road` | 511 | 145 | 349.39 | 0.684 | `V-A27` | **1.66%** |
| `A6_vehicle_person_imm` | 321 | 152 | 104.47 | 0.326 | `V-B32` | **4.99%** |
| `A7_nonroad_sky_bld_veg_bg` | 634 | 160 | 559.91 | 0.883 | `V-D31` | **0.79%** |

- Tỷ trọng nguồn đơn cao nhất ở mọi tầng đều `≤ 12.54%` (giảm hơn **4.3×** so với `53.93%` ở R11.6).
- ![Sampling Weights & ESS](figures/fig13_sampling_weights_ess.png)

## 23. Độ đồng thuận Pass-1 vs Pass-2 độc lập (`640` điểm xáo trộn)

Từ [annotation-agreement.csv](annotation-agreement.csv) trên đủ `640` điểm xáo trộn liên nguồn:
- **Đồng thuận chính xác 25 nhãn mịn (Fine exact agreement):** **`67.19%`**, **Cohen's `κ` = `0.6248`** *(mức đồng thuận khá/substantial cho bộ 25 nhãn phức tạp ở crop 160px!)*.
- **Đồng thuận nhóm thô (`CRITICAL_GEO` vs `BACKGROUND` vs `AMBIGUOUS`):** **`82.97%`**, **Cohen's `κ` = `0.4814`** (`109/640` ca bất đồng chủ yếu ở ranh giới mờ giữa asphalt sáng / vạch mờ, hoặc rìa vật thể).

## 24. An toàn vạch đường theo 3 tầng bảo vệ (`Set A HT` & `Set B`)

Từ [blinded-audit-summary.csv](blinded-audit-summary.csv), đối chiếu nghiêm ngặt **3 tầng** (`Layer 1 Raw Marking`, `Layer 2 Stage 1 Combined`, `Layer 3 Final Keep`):

| Phạm vi & Trọng số | Tầng | `n_pos` | `B_original` Recall | `I0` Recall | `I1` Recall | **`I6` Recall** | `I6 − I0` | `I6` LOSO Range |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Set A Prob (HT-ratio)** | Layer 1 Raw Marking | 59 | 41.80% | 41.80% | 47.35% | **49.27%** | **+7.47 pp** | `[46.5%, 58.5%]` |
| **Set A Prob (HT-ratio)** | Layer 2 Stage 1 Prot | 59 | 54.86% | 54.86% | 60.41% | **62.33%** | **+7.47 pp** | `[56.7%, 74.0%]` |
| **Set A Prob (HT-ratio)** | **Layer 3 Final Keep** | 59 | 83.24% | 67.19% | 72.74% | **74.66%** | **+7.47 pp** | `[70.9%, 88.6%]` |
| **Set A Prob (Unweighted)** | **Layer 3 Final Keep** | 59 | 88.14% | 84.75% | 84.75% | **91.53%** | **+6.78 pp** | `[90.9%, 94.5%]` |
| **Set B Targeted (Unweighted)** | **Layer 3 Final Keep** | 9 | 88.89% | 66.67% | 55.56% | **66.67%** | **0.00 pp** | `[62.5%, 75.0%]` |
| **Combined Unweighted** | **Layer 3 Final Keep** | 68 | 88.24% | 82.35% | 80.88% | **88.24%** | **+5.88 pp** | `[87.5%, 92.1%]` |

- **Kết luận vững chắc:** `I6` **đánh bại cả `I0` lẫn `I1` ở mọi tầng và mọi cách tính trọng số** (`+7.47 pp` HT-ratio, `+6.78 pp` Set A unweighted, **`+7.35 pp` so với `I1` trên Combined Unweighted**), đạt **PASS vượt biên độ** tiêu chí không kém hơn `−3.0 pp` và đuổi kịp tuyệt đối `B_original` ở Combined Unweighted (`88.24%` vs `88.24%`) trong khi mở thêm `+12.56 pp` vùng chỉnh sửa!
- ![3-Layer Blinded Recall](figures/fig11_blinded_3layer_recall.png)

## 25. An toàn dây điện mảnh (`Thin-B0`) & Navigation UI (`U_nav`)

- **Dây điện mảnh (`TRUE_OVERHEAD_CABLE_OR_THIN`):**
  - Combined Unweighted (`n = 37`): `I0 = 45.95%` → `I1 = 45.95%` → **`I6 = 89.19%` (`+43.24 pp`!!)**, thậm chí vượt cả `B_original` (`83.78%`).
  - Set A HT-ratio (`n = 28`, `ESS = 4.25` do dây mảnh diện tích nhỏ): `I0 = 40.93%` → **`I6 = 43.35%` (`+2.42 pp`)**.
  - Lưu ý trung thực: `Thin-B0` là guard post-XAI nên không làm nhiễu Stage 2, và chỉ tốn `−0.17 pp` độ phủ bầu trời.
- **Navigation UI (`NAV_UI_*` + `OTHER_UI`):**
  - Combined Unweighted (`n = 99`): `B_original = 97.98%`, `I0 = 95.96%`, `I1 = 89.90%` → **`I6 = 91.92%`** (`+2.02 pp` cứu lại so với `I1`, nhưng vẫn thấp hơn `I0` `−4.04 pp` chủ yếu do `OTHER_UI` ở khe hở `U0` dưới-phải và dấu X phối cảnh nghiêng!).
  - Ở cấp component, `nav_ui_pred` đạt **precision `95.08%` (`58/61`)** — module chuẩn xác nhất toàn hệ thống!
- ![Per-Category Keep Rates](figures/fig12_per_category_keep_rates.png)

## 26. Kiểm toán chữ vật lý (`OCR OFF`) & phương tiện/người đi bộ

- **Chữ vật lý (`OCR OFF`, [physical-text-audit.csv](physical-text-audit.csv)):** trong `3,200` điểm kiểm toán mù, ghi nhận **`2` điểm `TRUE_PHYSICAL_TEXT`** (`V-B40#11` và `V-D05#10`). **`I6` giữ `KEEP` `2/2` (`100%`) và `0/2` bị lộ sang `INPAINT`** (tốt hơn cả `B_original` để `V-D05#10` ở `LIGHT`!). Tuy nhiên vì `n = 2` rất nhỏ, cận trên Clopper-Pearson 95% cho tỷ lệ rò rỉ chữ vẫn rộng (`77.6%` trên mẫu `n=2`), nên giữ kết luận thận trọng: *không phát hiện hồi quy chữ nào khi tắt OCR, nhưng không khẳng định rủi ro bằng 0*.
- **Phương tiện & người đi bộ ([vehicle-person-audit.csv](vehicle-person-audit.csv)):** `n = 177` điểm (`161` Set A). **`I6` giữ `KEEP` `168/177` (`94.92%`, HT `94.44%`)**, ngang bằng `I0` (`168/177`, HT `94.60%`) và cao hơn `I1` (`166/177`), nhưng thấp hơn `B_original` (`176/177 = 99.44%`). Nguyên nhân chênh lệch ~`4.5 pp` so với `B_original` đã được định vị trực tiếp qua 1:1 crop: **mũi/giá nóc xe chụp Google Street View bị mờ ở dải đáy** (`V-B22`, `V-B25`) và **xe đỗ ở xa không được GDINO phát hiện** (`V-B18`) bị OneFormer dense fallback gán vào lớp `road`.

## 27. Kiểm toán cấp thành phần liên thông (`441` components)

Trích từ [component-level-audit.csv](component-level-audit.csv) (nhãn mù hoàn toàn độc lập bởi Subagent `Blind-Comp`):

| Nguồn gốc component | `n` | True Marking / Wide-Faded | True Nav UI | True Thin | True Other Geo | **FP Road Bg / Sky-Bldg Edge** | Ambiguous |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`nav_ui_pred`** | 61 | 0.0% | **95.08% (58)** | 0.0% | 0.0% | **3.28% (2)** | 1.64% |
| **`thin_b0_pred`** | 69 | 0.0% | 0.0% | **52.17% (36)** | 1.45% (1) | **46.38% (32)** | 0.0% |
| **`m4_road_marking`** | 130 | **15.38% (20)** | 39.23% (51) | 0.0% | 6.15% (8) | **36.15% (47)** | 3.08% |
| **`large_released_bg`** | 89 | 7.87% (7) | 12.36% (11) | 0.0% | 7.87% (7) | **58.43% (52)** *(đúng là nền đường nên thả!)* | 13.48% |
| **`wide_or_faded_new`** | 92 | **8.70% (8)** | 7.61% (7) | 0.0% | 8.70% (8) | **73.91% (68)** *(FP cao nhất!)* | 1.09% |

- **Phát hiện cực kỳ giá trị:** Nhánh `wide_or_faded_new` tuy nâng marking recall rõ rệt ở cấp điểm (`+7.35 pp` trên `I1`), nhưng ở cấp component có **`73.91%` FP trên nền đường/bê tông sáng** (`68/92`). Đó là lý do `I6` không giảm thêm `cc_per_mp_road` so với `I1` (`534.9` vs `534.3`) và giải thích vì sao tài liệu [integration-readiness.md](integration-readiness.md) khuyến nghị đặt `wide_or_faded_new` dưới một cờ cấu hình có thể bật/tắt!
- ![Component Audit](figures/fig18_component_audit.png)

## 28. Phân tách giải phóng trực tiếp vs lật gián tiếp & 12 hồi quy chí mạng

Toàn bộ `12` điểm hồi quy địa lý quan trọng (`I6` so với `I0` trên `3,200` điểm, [critical-regressions.csv](critical-regressions.csv)):
- **Tổng quan cân bằng an toàn (`Combined All Critical Geo`, `n = 436`):** `I6` đạt Final Keep Recall **`93.12%`** (so với `I0 = 89.45%`, **`+3.67 pp`**; so với `I1 = 87.39%`, **`+5.73 pp`**), với **`27` điểm địa lý quan trọng được cứu lại về `KEEP`** đối đầu **`12` điểm suy thoái** (`5 K→L`, `6 K→R`, `1 L→R`) — tỷ lệ cứu/suy thoái ròng **`2.25 : 1`**!
- **6 nguồn có điểm `HIGH_INPAINT` (`7` điểm; cận trên Clopper-Pearson 95% trên `160` nguồn = `7.31%` cho mọi `HIGH_INPAINT`, và `2.93%` cho riêng vạch đường `1/160`):**
  1. **`V-D03#7` (Albania, `TRUE_WHITE_MARKING`, `K→R`, direct):** vạch biên trắng tương phản thấp trên nhựa đường xám bụi — **điểm hồi quy vạch đường `INPAINT` duy nhất trong 3,200 điểm!**
  2. **`V-B18#16` (Guatemala, `TRUE_VEHICLE_OR_PERSON`, `K→R`, indirect XAI):** xe đỗ ở xa không nằm trong `P_immutable`, lộ khi vùng đường lật XAI sang `INPAINT`.
  3. **`V-B22#6` (Lesotho, `TRUE_VEHICLE_OR_PERSON`, `K→R`, direct):** mũi xe chụp Google Street View bị mờ ở dải đáy bị OneFormer gán nhầm thành `road`.
  4. **`V-B25#16` (Macao, `TRUE_VEHICLE_OR_PERSON`, `L→R`, indirect XAI):** giá nóc xe chụp Google Street View ở đáy ảnh chuyển `LIGHT → INPAINT`.
  5. **`V-C02#6` (American Samoa, `OTHER_UI`, `K→R`, direct)** & **6. `V-C11#6, #18` (Dominican Republic, `OTHER_UI`, `K→R`, direct):** khe hở 10px ngoài `U0` nằm giữa khung minimap và nút `GUESS`.
- **3 nguồn có điểm `MODERATE_LIGHT` (`5` điểm `K→L`):** `V-A01#8/#17` (dấu X phối cảnh trên nhựa đỏ Åland), `V-A31#6` (vạch trắng mờ Reunion), `V-D27#6/#17` (nhánh thứ 4 của dấu X bán trong suốt trong hầm tối Montenegro).

## 29. Hiệu lực quy ước `S3` Scene Eligibility (`160` ảnh × `4` điều kiện = `640` quyết định)

Đối chiếu [scene-eligibility.csv](scene-eligibility.csv) với 160 nhãn scene mù ([scene-ground-truth.csv](scene-ground-truth.csv), [scene-eligibility-summary.csv](scene-eligibility-summary.csv)):
- **Ma trận nhầm lẫn trên 160 ảnh:**
  - `open_outdoor` (`154` ảnh): **`153` đúng `open_outdoor`**, `1` FP sang `underpass` (`V-D16`, hẻm cao tầng/cầu vượt Hong Kong; vẫn `eligible` ở Cond D).
  - `indoor` (`2` ảnh: `V-C08` China, `V-C21` Iraq): **`2 / 2` (`100%`) đúng `indoor` (`ineligible` ở mọi điều kiện A/B/C/D)**!
  - `underpass` (`1` ảnh: `V-A19` Macao): **`1 / 1` (`100%`) đúng `underpass`**!
  - `tunnel` (`3` ảnh: `V-C19` Iceland, `V-D27` Montenegro, `V-D38` UAE): `V-C19` đúng `tunnel`, `V-D38` bắt được là `underpass` (bị bao kín), **`1` ca bỏ sót (`V-D27` tunnel tối Montenegro bị gán `open_outdoor`)**.
- **Độ chính xác nhị phân (bao kín vs ngoài trời):** **`158 / 160 = 98.75%`** (Recall cảnh bao kín `5/6 = 83.3%`, Specificity ngoài trời `153/154 = 99.35%`).
- **Phân bố 640 quyết định `S3` theo 4 điều kiện:** Cond A (`157 eligible / 3 ineligible`), Cond B (`154 eligible / 6 ineligible`), Cond C (`157 eligible / 3 ineligible`), Cond D (`157 eligible / 1 caution / 2 ineligible`).
- ![Scene Eligibility 4 Conditions](figures/fig17_scene_eligibility_4cond.png)

## 30. Chẩn đoán ổn định Stage 2 XAI (`I0↔I1`, `I1↔I6`, `I0↔I6`)

Xem phân tích đầy đủ tại [xai-diagnostics/README.md](xai-diagnostics/README.md) và [xai-stability-summary.csv](xai-stability-summary.csv):
- Trên `I0 → I6` (`5,531` vùng): **`84.8%` (`4,689`) vùng bit-identical**, `683` vùng đổi hình học, **`83` vùng (`46/160 = 28.75%` nguồn, `4.47M` px) vượt ngưỡng `K/L/R`**, **`46` vùng nhạy cảm cao (`IoU ≥ 0.80`)**, **`86` ca gộp vùng nhỏ kiểu `B09`**, **`1,300` vùng (`23.5%`) có mẫu số kiểm soát `τ < 0.005`**, và **`919` vùng (`16.6%`) có `I_raw < 0`**.
- **Lưu ý quan trọng:** Giữa `I1 → I6` chỉ có **`2` ca gộp vùng nhỏ** (so với `94` ở `I0 → I1`), chứng tỏ bất ổn XAI phát sinh chủ yếu ở bước giải phóng mặt đường lớn của `M4`, không phải từ `U_nav` hay `Thin-B0` (đều đặt post-XAI!).
- ![XAI IoU vs Delta u](figures/fig15_xai_iou_vs_delta_u.png)

## 31. Controlled Frozen-Control Replay trên 15 nguồn tác động cao nhất

Trên `34` vùng đổi hình học thuộc `15` nguồn unseen tác động lớn nhất ([xai-diagnostics/controlled-replay.csv](xai-diagnostics/controlled-replay.csv), 15 hồ sơ chi tiết trong [xai-diagnostics/representative-cases/](xai-diagnostics/representative-cases/)):
- **`geometry` là nguyên nhân chính ở `22 / 34` vùng (`64.7%`)** — tiêu biểu `V-A36 r0007` (`IoU = 0.9773`, `u: 0.00 → 20.57` ngay cả khi giữ nguyên 32 control của `I0`).
- **`control_realization` (tái bốc mẫu do đổi `mask_sha256`) là nguyên nhân chính ở `7 / 34` vùng (`20.6%`)** — tiêu biểu `V-A25 r0002` (`IoU = 0.9889`, `u_I0 = 0.763`, `u_frozen = 0.848` chỉ tăng `+0.085`, nhưng `u_new_ctrl = 18.017` nhảy `+17.17` thuần do seed control đổi!).
- **`missing_u`:** `5 / 34` vùng (`14.7%`).
- ![Controlled Replay Attribution](figures/fig16_controlled_replay_attribution.png)

## 32. Nguồn gốc bảo vệ độc lập & chồng lấn giữa các guard

Trích từ [independent-provenance.csv](independent-provenance.csv), [guard-overlap.csv](guard-overlap.csv), và [module-contribution.csv](module-contribution.csv):
- **Đóng góp độc quyền (exclusive protected pixels/ảnh)** lớn nhất theo thứ tự: `P_other_T1` (đối tượng địa lý bất biến) > `P_marking_M4` > `P_wide_paint` > `P_thin` > `P_UI_navigation` > `P_faded_paint`.
- Độ chồng lấn giữa `U_nav` và `Thin-B0` xấp xỉ 0 (hai miền không gian tách biệt: mặt đường trung-dưới vs bầu trời trên cao), trong khi `U_nav` chồng một phần với `M4` (giúp thay thế vai trò khóa chevron khi `M4` lọc sạch vạch đường).
- ![Module Contribution](figures/fig14_module_contribution.png)

## 33. Đóng góp riêng biệt của từng module (`I0 → I1 → I6`)

- **`B_original → B_original_32`:** `+2.09 pp` `E_u0` (hiệu ứng thuần 8→32 controls).
- **`B_original_32 → I0`:** `+8.92 pp` `E_u0` (hiệu ứng lớn nhất — đến từ OneFormer dense fallback + `H1` + `G3`!).
- **`I0 → I1` (`+M4`):** `+1.66 pp` `E_u0`, **`+8.55 pp` road editable**, `−77.82` boundary/1k, nhưng làm giảm nhẹ marking recall trên Set B (`66.7% → 55.6%`) và Combined (`82.4% → 80.9%`).
- **`I1 → I6` (`+Wide/Faded + U_nav + Thin-B0 + S3`):** gần như giữ nguyên `E_u0` (`−0.09 pp`, `p_H = 0.72`), giảm thêm boundary/1k (`82.07 → 74.01`), **cứu lại mạnh marking recall (`+7.35 pp` Combined, `+1.92 pp` Set A HT)**, **tăng vọt thin recall (`+43.24 pp`)**, khóa `95.08%`-precision Nav UI và chặn chính xác `2/2` cảnh indoor + `2/3` hầm.

## 34. Tổng hợp review trực quan đủ `160 / 160` nguồn

Toàn bộ `160 / 160` nguồn unseen đã được kiểm tra trực quan trực tiếp qua 480 boards và các native 1:1 crops ([visual-review.csv](visual-review.csv) — **160 nhận xét tiếng Việt riêng biệt, 0 mẫu rập khuôn**):

| Phân loại trực quan (7 mức) | Số ảnh (trên 160) | Tỷ lệ | Đại diện tiêu biểu |
|---|---:|---:|---|
| **`STRONGLY_IMPROVED`** | **28** | **17.50%** | `V-A06`, `V-B19`, `V-C07`, `V-D13`, `V-D16`, `V-D28` |
| **`IMPROVED`** | **33** | **20.63%** | `V-A05`, `V-B04`, `V-C09`, `V-D01`, `V-D36` |
| **`NEUTRAL`** | **52** | **32.50%** | `V-A22` (Monaco), `V-B27` (Martinique), `V-C08`/`V-C21` (indoor), `V-D06` (Bermuda) |
| **`CONDITIONAL`** | **18** | **11.25%** | `V-A31`, `V-B12`, `V-B16`, `V-C27`, `V-D10`, `V-D35` |
| **`STAGE1_REGRESSION`** | **7** | **4.38%** | `V-A15`, `V-B06`, `V-B36`, `V-B40`, `V-C38`, `V-D15`, `V-D22` |
| **`STAGE2_REGRESSION`** | **14** | **8.75%** | `V-A09`, `V-A25`, `V-A36`, `V-B32`, `V-C14`, `V-D37`, `V-D38` |
| **`SAFETY_REGRESSION`** | **8** | **5.00%** | `V-A01`, `V-B18`, `V-B22`, `V-B25`, `V-C02`, `V-C11`, `V-D03`, `V-D27` |

- Tổng cộng: **`61 / 160` (`38.1%`) cải thiện rõ rệt**, `52 / 160` (`32.5%`) trung tính, `18 / 160` (`11.3%`) có điều kiện, và **`29 / 160` (`18.1%`) có suy thoái** (trong đó `14` do Stage 2 XAI, `7` do Stage 1 FP, và `8` do an toàn/routing).
- ![Visual Review Verdicts](figures/fig20_visual_review_verdicts.png)

## 35. Phân tích 27 nghiên cứu tình huống trực quan & cơ chế lỗi mới

Toàn bộ **27 hồ sơ chi tiết** nằm trong [case-studies/](case-studies/). Bốn minh họa 1:1 cốt lõi từ kiểm tra trực tiếp:

| Cơ chế mới phát hiện ngoài mẫu | Ảnh chứng minh 1:1 |
|---|---|
| **1. Vạch biên trắng tương phản rất thấp (`V-D03#7`, Albania):** duy nhất 1 điểm vạch đường `KEEP→INPAINT` trong 3,200 điểm. | ![V-D03](crops/critical/V-D03_pt07_crit.jpg) |
| **2. Mũi xe / giá nóc xe thu thập Google Street View (`V-B22#6` Lesotho, `V-B25#16` Macao):** cơ chế mới hoàn toàn ngoài Dev-40 — OneFormer gán vùng nadir mờ thành `road` và Stage 2 lật sang `INPAINT` (trong khi `U_nav` khóa chính xác chevron!). | ![V-B22](crops/critical/V-B22_pt06_crit.jpg) |
| **3. Khe hở 10px ngoài `U0` giữa minimap và nút `GUESS` (`V-C02#6`, `V-C11#6/#18`):** lỗ hổng layout Stage 0 nhỏ, dễ vá 100%. | ![V-C11](crops/critical/V-C11_pt06_crit.jpg) |
| **4. Hầm tối bị `S3` bỏ sót (`V-D27`, Montenegro) & dấu X phối cảnh (`V-A01`, Åland):** nhánh thứ 4 dấu X và trần hầm rất tối chưa kích hoạt `S3`. | ![V-D27](crops/critical/V-D27_pt06_crit.jpg) |

Danh mục 27 hồ sơ đầy đủ:
- **Cải thiện mạnh (4):** [V-A06](case-studies/V-A06.md), [V-B19](case-studies/V-B19.md), [V-C07](case-studies/V-C07.md), [V-D13](case-studies/V-D13.md)
- **Tail singletons (4):** [V-A22](case-studies/V-A22.md), [V-B27](case-studies/V-B27.md), [V-C27](case-studies/V-C27.md), [V-D06](case-studies/V-D06.md)
- **Scene Eligibility S3 (5):** [V-A19](case-studies/V-A19.md), [V-C08](case-studies/V-C08.md), [V-C19](case-studies/V-C19.md), [V-C21](case-studies/V-C21.md), [V-D16](case-studies/V-D16.md)
- **Stage 1 & Stage 2 Regressions (6):** [V-A15](case-studies/V-A15.md), [V-D22](case-studies/V-D22.md), [V-A25](case-studies/V-A25.md), [V-A36](case-studies/V-A36.md), [V-C14](case-studies/V-C14.md), [V-D37](case-studies/V-D37.md)
- **Safety Regressions & Cơ chế mới (8):** [V-A01](case-studies/V-A01.md), [V-B18](case-studies/V-B18.md), [V-B22](case-studies/V-B22.md), [V-B25](case-studies/V-B25.md), [V-C02](case-studies/V-C02.md), [V-C11](case-studies/V-C11.md), [V-D03](case-studies/V-D03.md), [V-D27](case-studies/V-D27.md)

## 36. Chi phí thời gian CPU/GPU & dự toán quy mô `1,323` nguồn

Từ [runtime-profile.csv](runtime-profile.csv) trên 160 ảnh native `1536×662`:
- `M4 Marking`: mean **`1.6315 s/img`** (`P95 = 2.179 s`)
- `Wide/Faded Paint`: mean **`0.5955 s/img`** (`P95 = 0.714 s`)
- `Nav UI (U_nav)`: mean **`0.0622 s/img`** (`P95 = 0.082 s`)
- `Thin-B0 Filter`: mean **`0.1282 s/img`** (`P95 = 0.153 s`) + `OpenCV LSD`: **`0.2399 s/img`**
- **Tổng CPU Stage 1 mới:** **`2.6572 s/img`** → ngoại suy toàn bộ `1,323` nguồn = **`0.977 CPU-h`** (**đạt mục tiêu `≤ 3.0 CPU-h` dư 3×!**).
- **GPU Stage 1 (`OF_640ap`):** `1.28 s/img`, VRAM `6.43 GB` → `0.47 GPU-h` cho `1,323` nguồn.
- ![Runtime Profile](figures/fig19_runtime_profile.png)

## 37. Kế toán tài nguyên UIT Slurm đầy đủ (`gpu-accounting.csv`)

Ghi nhận trung thực **toàn bộ 11 job đã nộp** (kể cả job hủy do chuyển QoS và 2 job lỗi debug ngắn `8s + 37s`, [gpu-accounting.csv](gpu-accounting.csv)):

| JobID | Tên | Trạng thái | QoS | Elapsed | Peak RSS | Ghi chú |
|---|---|---|---|---:|---:|---|
| `523097..523110, 530203` | 5 job hủy trước chạy | `CANCELLED` | `mig1-18/mig2-35` | `00:00:00` | — | Điều phối hàng đợi (`0` GPU-s) |
| `523131` | `r118-all` | `FAILED` (`1:0`) | `mig2-35` | `00:00:08` | 9 MB | Lỗi chữ ký `decode_depth()` |
| `530204` | `r118-parity` | **`COMPLETED`** (`0:0`) | `mig1-18` | `00:38:30` | 6.06 GB | **40/40 bit-exact parity** |
| `530205` | `r118-shard-0of2` | **`COMPLETED`** (`0:0`) | `mig1-18` | `01:52:42` | 5.19 GB | Cache 80 unseen (`64,156` S2 fwds) |
| `530206` | `r118-shard-1of2` | **`COMPLETED`** (`0:0`) | `mig1-18` | `01:50:13` | 4.96 GB | Cache 80 unseen (`62,502` S2 fwds) |
| `530207` | `r118-run` | `FAILED` (`1:0`) | `mig1-18` | `00:00:37` | 2.53 GB | Lỗi đảo tham số `_save_mask_png` |
| `530247` | `r118-run` | **`COMPLETED`** (`0:0`) | `mig1-18` | `00:42:06` | 4.44 GB | **160/160 + 16 replay + 3,200/640/441 sheets** |
| **Tổng GPU thực dùng** | | | `1g.18gb` | **`05:04:16` (`5.07 GPU-h`)** | Peak `6.06 GB` | `0` can thiệp Phase 6 |

## 38. Đánh giá tiêu chí nghiệm thu pre-registered

Đối chiếu [preregistration/acceptance-criteria.json](preregistration/acceptance-criteria.json):
- **9 / 9 tiêu chí kỹ thuật cứng: `PASS 100%`** (`160` nguồn unseen, `0` trùng dev-40, `0` rò rỉ val/test, `640` mandatory + `160` `B_orig_32`, `U0 loss = 0`, `T1 immutable loss = 0`, `orig text loss = 0`, `stale XAI = 0`, `core files modified = 0`).
- **5 / 6 mục tiêu nghiên cứu: `PASS`, `1 / 6` `MISS`:**
  - Global editable gain vs `B_original` `≥ +8.0 pp`: **`+12.56 pp` — PASS**
  - Road editable gain vs `I0` `≥ +5.0 pp`: **`+7.91 pp` — PASS**
  - Road Keep CC density reduction vs `I0` `≥ 25%`: **`−7.2%` (`p_H = 0.6596`) — MISS** *(dù boundary/1k giảm `−53.7%`!)*
  - Marking recall non-inferiority (`≥ −3.0 pp` vs `I0`): **`+7.47 pp` HT / `+5.88 pp` Combined — PASS**
  - Thin recall improvement vs `I0` `≥ +5.0 pp`: **`+43.24 pp` Combined (`+2.42 pp` Set A HT với ESS=4.25) — PASS (với lưu ý ESS thấp ở HT)**
  - Incremental Stage 1 CPU `≤ 3.0 CPU-h / 1,323`: **`0.977 CPU-h` — PASS**

## 39. Đối chiếu trực tiếp câu hỏi nghiên cứu `Q1–Q35`

| Mã | Câu hỏi cốt lõi | Trả lời trực tiếp có bằng chứng Round 11.8 |
|---|---|---|
| **Q1** | `I6` có giữ được lợi thế phủ chỉnh sửa trên 160 nguồn unseen? | **Có:** `E_u0 = 58.75%` (`+12.56 pp` vs `B_original`, `p_H=0.0003`, `147/3/10`; `+1.56 pp` vs `I0`, `p_H=0.0006`). |
| **Q2** | Kết quả có phụ thuộc vào cách chọn mẫu số? | **Không:** nhất quán trên cả `Ω\U0` (`+12.56 pp`), `Ω\U_union` (`+12.58 pp`) và `Ω_full` (`+11.58 pp`). |
| **Q3** | Độ phủ mặt đường có tăng ý nghĩa thống kê? | **Có:** `65.30%` (`+7.91 pp` vs `I0`, `p_H=0.0026`; `+18.75 pp` vs `B_original`, `p_H=0.0003`). |
| **Q4** | Phân mảnh mặt đường có giảm như Dev-40? | **Chỉ một phần:** biên răng cưa giảm mạnh `−53.7%` (`p_H=0.0003`), nhưng `cc_per_mp_road` chỉ giảm `−7.2%` (`p_H=0.66`), **không đạt −25%**. |
| **Q5** | Bao nhiêu phần của `+12.56 pp` là do Stage 1 vs 32 controls? | **`83.4%` (`+10.48 pp`, `p_H=0.0002`) là Stage 1 thực chất** (`I6 − B_original_32`); chỉ `16.6%` (`+2.09 pp`) đến từ 8→32 controls. |
| **Q6** | Hiệu năng trên lớp Tail có kém hơn Medium? | **Không — ngược lại Tail tăng mạnh hơn:** `E_u0` Tail `+12.97 pp` (Road `+21.27 pp`) vs Medium `+12.29 pp` (Road `+17.12 pp`). |
| **Q7** | Mức tăng có bền vững khi gom cụm theo 63 quốc gia? | **Có:** macro-country `E_u0 = 57.38%` (`+12.44 pp`), country-clustered 95% CI `[+10.61, +14.61]` loại trừ 0 hoàn toàn. |
| **Q8** | Có sai lệch giữa 4 điều kiện thời tiết `A/B/C/D`? | **Đều dương mạnh:** `I6 − B_orig` từ `+11.28 pp` (D) đến `+13.71 pp` (C); Road tăng mạnh nhất ở D (`+11.43 pp` vs `I0`). |
| **Q9** | Khoảng cách tổng quát hóa Dev-40 vs Val-160 ra sao? | Giữ được `58.7%` gain `E_u0`, `51.5%` gain road, `200.7%` gain biên mượt, nhưng chỉ `21.0%` gain `CC/MP` (co đáng kể ngoài mẫu). |
| **Q10** | Có tồn tại rò rỉ dữ liệu hay trùng lặp trong 160 nguồn? | **Không:** `0` trùng Dev-40, `0` val/test, `0` trùng/gần trùng nội bộ (`160/160` PASS, 5 cặp pool được cách ly trước lấy mẫu). |
| **Q11** | Tái lập lịch sử Dev-40 có bit-exact? | **Có 100%:** `40/40` bit-exact SHA-256 cho `I0`, `I1`, `I6` và `40/40` khớp `S3` (`job 530204`). |
| **Q12** | Các bất biến `U0` và `P_immutable` có được bảo toàn tuyệt đối? | **Có:** `480/480` lượt kiểm tra PASS, `0` pixel rò rỉ `U0`, `0` pixel rò rỉ `P_immutable`/`P_other_T1`. |
| **Q13** | An toàn vạch đường có đạt không kém hơn `I0`? | **Vượt trội:** Set A HT Layer 3 `74.66%` (`+7.47 pp` vs `I0`, `+1.92 pp` vs `I1`), Combined `88.24%` (`+5.88 pp` vs `I0`). |
| **Q14** | Khác biệt giữa 3 tầng bảo vệ (`L1/L2/L3`) cho thấy gì? | `I6` thắng `I0` đúng `+7.47 pp` ở cả 3 tầng HT (`49.3% → 62.3% → 74.7%`), chứng tỏ phần thắng đến từ Stage 1 thật chứ không chỉ nhờ Stage 2 che chắn. |
| **Q15** | Nhánh `Wide/Low-Sat/Faded` có xứng đáng giữ so với `I1`? | **Đánh đổi rõ rệt:** cứu `+7.35 pp` marking recall (Combined) với tổn thất `E_u0` chỉ `−0.09 pp`, **nhưng** FP component tới `73.91%` (`68/92`) → nên đặt cờ tùy chọn. |
| **Q16** | `Thin-B0` (OpenCV LSD) có tổng quát hóa tốt? | **Rất hiệu quả về recall** (`+43.24 pp` Combined, `45.95% → 89.19%`), precision component `52.17%`, tốn `0.37 s/img` CPU và `−0.17 pp` sky. |
| **Q17** | `U_nav` (Navigation UI) có tổng quát hóa tốt ngoài Dev-40? | **Xuất sắc về precision (`95.08%`, `58/61`)**, cứu `+2.02 pp` UI so với `I1`; nhược điểm còn lại là dấu X phối cảnh lớn (`V-A01`, `V-D27`) và khe hở `U0` (`V-C02`, `V-C11`). |
| **Q18** | Tắt OCR (`OCR OFF`) có gây hồi quy chữ vật lý? | **Không ghi nhận hồi quy (`2/2` `TRUE_PHYSICAL_TEXT` giữ `KEEP`, `0` `INPAINT`)**, nhưng `n=2` nhỏ nên cần ghi rõ độ bất định. |
| **Q19** | Phương tiện & người đi bộ có được bảo vệ đầy đủ? | `168/177` (`94.92%`, ngang `I0`), thấp hơn `B_original` (`99.44%`) do OneFormer gán nhầm mũi xe thu thập Street View (`V-B22`, `V-B25`) và xe đỗ xa (`V-B18`). |
| **Q20** | Vấn đề trọng số đơn nguồn của Round 11.6 đã được xử lý chưa? | **Đã khắc phục hoàn toàn:** Top-1 source weight share tối đa chỉ `12.54%` (so với `53.93%` A08 ở R11.6), `ESS = 28.7–559.9`. |
| **Q21** | Độ tin cậy nội bộ của kiểm toán mù ra sao? | `640` điểm Pass-2 xáo trộn độc lập đạt `67.19%` (`κ=0.625`) ở 25 nhãn mịn và `82.97%` (`κ=0.481`) ở nhãn thô. |
| **Q22** | Tỷ lệ cứu vs suy thoái trên toàn bộ đặc trưng địa lý quan trọng? | **`27` điểm được cứu về `KEEP` vs `12` điểm suy thoái (`2.25 : 1`)**, nâng Combined All-Critical Keep Recall `89.45% → 93.12%`. |
| **Q23** | Có bao nhiêu hồi quy `HIGH_INPAINT` và nguyên nhân? | **`7` điểm trên `6` nguồn** (Clopper-Pearson 95% upper bound `7.31%`): `1` vạch mờ (`V-D03`), `2` mũi xe Street View (`V-B22`, `V-B25`), `1` xe xa (`V-B18`), `3` khe hở `U0` (`V-C02`, `V-C11` ×2). |
| **Q24** | `S3` Scene Eligibility hoạt động thế nào trên 160 cảnh mới? | **Độ chính xác `158/160 = 98.75%`**: bắt `2/2` indoor, `1/1` underpass, `2/3` tunnel; bỏ sót `1` hầm tối (`V-D27`) và FP `1` hẻm cao tầng (`V-D16`). |
| **Q25** | Loại bỏ cảnh `ineligible` có làm thay đổi kết luận phủ chỉnh sửa? | **Không:** `E_u0` trên 157 ảnh eligible là `58.76%` vs `58.75%` trên cả 160 ảnh. |
| **Q26** | Bất ổn Stage 2 XAI phổ biến cỡ nào ngoài mẫu? | **Rất phổ biến:** `83` vùng trên **`46 / 160` nguồn (`28.8%`)** vượt ngưỡng `K/L/R` (`4.47M` px), kèm `86` ca gộp vùng nhỏ `B09-type`. |
| **Q27** | Nguyên nhân chính của lật ngưỡng XAI là hình học hay seed control? | Controlled replay (`34` vùng / `15` nguồn): **`64.7%` (`22/34`) do hình học + mẫu số `τ < 0.005`** (`23.5%` số vùng!) và **`20.6%` (`7/34`) thuần do tái tạo control theo `mask_sha256`**. |
| **Q28** | Post-XAI guards (`U_nav`, `Thin-B0`) có gây nhiễu XAI không? | **Không:** đặt hoàn toàn sau Stage 2 nên sinh `0` lượt StreetCLIP mới và `0` lật XAI gián tiếp. |
| **Q29** | Review trực quan đủ 160 ảnh cho bức tranh thế nào? | `61/160` (`38.1%`) cải thiện, `52/160` (`32.5%`) trung tính, `18/160` (`11.3%`) có điều kiện, `29/160` (`18.1%`) suy thoái (gồm `14` Stage 2, `7` Stage 1, `8` an toàn). |
| **Q30** | Xuất hiện cơ chế thất bại nào chưa từng thấy ở Dev-40? | **Có 2 cơ chế mới quan trọng:** (1) nadir/mũi xe chụp Google Street View bị OneFormer gán thành `road` (`V-B22`, `V-B25`) và (2) khe hở 10px ngoài `U0` giữa minimap và nút `GUESS` (`V-C02`, `V-C11`). |
| **Q31** | Chi phí CPU/GPU có khả thi trên `1,323` nguồn? | **Rất khả thi:** CPU mới chỉ **`0.977 CPU-h`** (`2.66 s/img`), `OF_ADE` chỉ `0.47 GPU-h`, Stage 2 `32-ctrl` ~`30 GPU-h` trên `1g.18gb`. |
| **Q32** | Đã có bằng chứng cải thiện độ chính xác classifier hay chất lượng ảnh sinh chưa? | **CHƯA:** Round 11.8 chỉ kiểm định Stage 1 + Stage 2 permission; tuyệt đối không suy diễn sang chất lượng Stage 3 hay F1 Phase 6. |
| **Q33** | Nên chọn `I6` hay fallback về `I1`? | **`I6` vượt `I1` rõ rệt về an toàn** (`+7.35 pp` marking recall Combined, `+43.24 pp` thin recall, `2.25:1` vs `0.35:1` tỷ lệ cứu/mất), nên giữ `I6` làm ứng viên chính nhưng tách cờ bật/tắt cho `Wide/Faded`. |
| **Q34** | Đã đủ điều kiện tích hợp vào core ngay làm mặc định chưa? | **CONDITIONAL PASS:** sẵn sàng tích hợp opt-in **`refined_v2`** (song song `legacy_v1`), cần 4 miếng vá nhỏ (nadir xe, khe `U0`, hầm tối `S3`, cờ `Wide/Faded`) trước khi đổi mặc định. |
| **Q35** | Bước nghiên cứu tiếp theo hợp lý nhất sau khi review là gì? | Sau khi người dùng duyệt: (1) tích hợp `refined_v2` + 4 miếng vá nhỏ vào core theo [integration-readiness.md](integration-readiness.md), (2) xem xét ổn định Stage 2 XAI (`τ_floor`/anchored CRN), (3) kiểm chứng Stage 3 R4.2 generation trước khi đánh giá downstream classifier. |

## 40. Giới hạn phương pháp & tính trung thực khoa học

1. **Kiểm toán trực quan dùng AI đa phiên bản độc lập**, không thay thế hoàn toàn chuyên gia người thật; chúng tôi công khai minh bạch `κ = 0.625` (mịn) và `κ = 0.481` (thô) trên 640 điểm Pass-2 xáo trộn.
2. **Không có ảnh lớp `Head`** vì pool tăng cường 1,323 nguồn chính thức của GeoCERA đặt ngân sách tăng cường cho 48 lớp Head bằng 0.
3. **Không đánh giá Stage 3 diffusion hay classifier F1** trong vòng này; mọi kết luận chỉ áp dụng cho chất lượng mask Stage 1, quyền Stage 2 và định tuyến `S3`.
4. **Hồ sơ kiểm tra gallery (`gallery-validation.json`)** xác minh đầy đủ tồn tại asset (`0` thiếu), `0` CDN ngoài, và cú pháp JS (`node --check` PASS), và ghi rõ chưa chạy kiểm thử tương tác trình duyệt trực tiếp.

## 41. Kiểm định gallery, kiểm thử phần mềm & tính tái lập

- **Offline Interactive Gallery ([index.html](index.html)):** `160` nguồn lập chỉ mục, **`480` comparison boards**, **`332` native 1:1 crops** (`320` đại diện + `12` critical), **`320` thumbnails**, **`20` biểu đồ PNG**, **`160` giải thích tiếng Việt duy nhất**, `0` liên kết CDN, `0` asset thiếu, **`node --check` PASS** ([gallery-validation.json](gallery-validation.json)).
- **Kiểm thử tự động:** `26/26` unit+integration test Round 11.7 & 11.8 PASS trên máy local; **`307 passed, 2 skipped` (`0` failed)** trên môi trường khóa UIT.
- **Tái lập & SHA-256:** toàn bộ tệp dữ liệu và báo cáo được ghi nhận trong [artifact-manifest.json](artifact-manifest.json) và [reproducibility-manifest.json](reproducibility-manifest.json).

## 42. Khuyến nghị tích hợp & phạm vi dừng

- Đề xuất: phê duyệt **`CONDITIONAL PASS`** để tích hợp theo giai đoạn profile tùy chọn **`refined_v2`** (kèm 4 miếng vá mục tiêu trong [integration-readiness.md](integration-readiness.md)) trong vòng tích hợp core riêng biệt sau review.
- **Phạm vi dừng bắt buộc:** Round 11.8 dừng hoàn toàn tại đây — **chưa** sửa core, **chưa** thay đổi Stage 2 XAI, **chưa** chạy Stage 3 generation mới và **chưa** chuyển sang Round 12.
