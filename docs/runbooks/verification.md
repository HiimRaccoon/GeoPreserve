# Kiểm chứng Phase 4 trên UIT

Kết quả sau khi chốt C2 và làm mới mask vạch đường nằm trong [báo cáo Phase 4](../../reports/phase4-c2-refresh/README.md). Đối chiếu routing, kiểm tra tái lập segmentation và smoke sinh ảnh P09–P13 nằm trong [báo cáo Phase 5](../../reports/phase5-smoke/README.md).

Phạm vi là P07, P08 và T076. Đầu vào là khóa Stage 0 sau UI Masking, SHA-256 `057e29c0a7185f8a7346496f0be854e4ff60b51625fe0f813baccde06f98ae82`. Khóa gồm 39.978 ảnh Train thật của 124 lớp và 1.323 source ID duy nhất từ 2.377 slot. Trong đó có 216 nguồn Tail và 1.107 nguồn Medium. Hai fixture smoke là PNG từ Train. Worker xác minh revision và toàn bộ checksum theo model lock SHA-256 `4b53e188973bdbbf188920a4971dece1e11777bef724db2e041d137501baa29d` trước khi nạp model offline.

## Kiểm thử local

```text
python -m pytest -q
```

85 test local đạt và 13 test GPU được bỏ qua ở môi trường local. Regression smoke trước sửa chọn 2/8 control giao UI ở 1030×703. Ở 1536×662, chuỗi độ dịch trước sửa cho thấy vẫn lấy mẫu từ toàn ảnh dù tám control tình cờ tránh UI. Regression kiểm đúng tập vị trí hợp lệ, pixel UI giữ nguyên ở các biến thể, tỷ lệ B2/B3 và ô có mẫu số 0. Fixture tích hợp xác minh báo cáo từ cache và phát hiện blob bị sửa.

GroundingDINO được resize ngoài processor để giữ đúng giới hạn 800/1333 và trả box ở kích thước ảnh gốc. Logit padding `-inf` của Transformers được phép, còn NaN, +inf và giá trị không hữu hạn của token đang dùng làm job thất bại. SAM 2.1 nhận box XYXY và trả logit đã chiếu về ảnh gốc. [GroundingDINO Transformers](https://huggingface.co/docs/transformers/v4.57.0/en/model_doc/grounding-dino) · [SAM 2 Transformers](https://huggingface.co/docs/transformers/v4.57.0/en/model_doc/sam2)

Cache depth lưu raw FP32 đúng kích thước gốc với mã hóa ngang XOR thuận nghịch và P2/P98. Cache StreetCLIP giữ riêng cosine thô, mask hiệu lực và đối chứng để có thể tính lại mức bằng chứng khi đổi ngưỡng. Mỗi vùng áp trần semantic và cờ chung trước khi áp trần riêng của B2/B3. Tỷ lệ giới hạn quyền ở báo cáo tính trên các vùng đã chấm, với tử số là vùng mà B2/B3 giảm quyền so với B1 trong ít nhất một mã A/B/C/D.

Chẩn đoán `permission_disagreement_b2_b3` so trực tiếp quyền hiệu lực B2 và B3 từ artifact Stage 2. Nhóm lớp lấy từ class summary khóa trước augmentation. Mỗi ô Tail/Medium × A/B/C/D × nhãn ngữ nghĩa ghi số vùng khác quyền, tổng vùng và tỷ lệ. Ô rỗng ghi `null`. Tỷ lệ chung đếm mỗi vùng đã chấm một lần nếu khác quyền ở ít nhất một mã. Trình kiểm chứng đọc artifact có sẵn và chạy trên CPU.

## Lịch sử job trước UI Masking

| Job | Công việc |
|---|---|
| 482489 | P07 smoke hai kích thước |
| 482490 | P08 smoke hai kích thước, sau P07 |
| 482491 | GroundingDINO và SAM 2.1 trên unique slot sources |
| 482492 | Depth trên cùng unique slot sources |
| 482493, 482494 | Hai shard DINOv3 bao phủ toàn bộ Train thật |
| 482495 | Prototype và top 5 confuser sau hai shard DINOv3 |
| 482496, 482497 | Hai shard StreetCLIP sau segmentation và prototype |
| 482501 | Đối chiếu hash, model lock, vùng, cosine, độ phủ, thống kê và chi phí |

Chuỗi trên dùng dữ liệu trước UI Masking và bị hủy trong khi chờ, với elapsed bằng 0. Các job `482482`, `482486` và `482498` cũng đã được thay thế khi còn chờ. Log ở `phase4/logs/` và registry ở `slurm/registry.sqlite`.

## UI Masking trước Phase 4

Đã khảo sát 18 ảnh, 9 ảnh mỗi kích thước, và xác minh checksum nguồn theo inventory đã khóa. Đường dẫn được nêu ban đầu không tồn tại trên UIT. Khảo sát dùng thư mục nguồn của Stage 0, có basename `Geo_LIFT_LT-Soups/data/cleaned_dataset`. Gốc tọa độ là góc trái trên.

| Nút | 1536×662, tâm hoặc trục | 1030×703, tâm hoặc trục | Bán kính (px) |
|---|---|---|---:|
| La bàn | (44, 406) | (44, 447) | 33,5 |
| Fullscreen | (44, 474) | (44, 515) | 21,5 |
| Report | (44, 530) | (44, 571) | 21,5 |
| Zoom | x=44, y=586–626 | x=44, y=627–667 | 21,5 |

Đã xuất sáu cặp PNG ở kích thước gốc, mỗi kích thước có một ảnh Train, một Validation và một Test. Vùng che mới gồm 9.580 pixel mỗi ảnh. Đã kiểm tra RGB `(128,128,128)` trên toàn bộ vùng đó và byte RGB trùng khớp trước/sau ở mọi pixel còn lại, kể cả vùng xám sẵn có. Bản preview trên UIT ở `artifacts/ui-masking-preview-v1/comparison/`. Người dùng đã duyệt mẫu ngày 22/12/2026.

T083 đạt ở job `482553`, elapsed 1.883 giây, exit `0:0`. Đã xác nhận 49.997 PNG và inventory khớp toàn bộ ID đã khóa. Trong đó có 39.978 Train, 5.007 Validation và 5.012 Test. Có 49.942 ảnh 1536×662 và 55 ảnh 1030×703. Kiểm tra mẫu lại ở hai kích thước trên cả ba tập xác nhận checksum, kích thước và toàn bộ 9.580 pixel che mới đúng RGB. Label map, split, class summary và slot khớp từng byte với khóa trước UI Masking.

## GPU smoke trên dataset đã che

Job CPU `482560` xác minh năm checkpoint theo revision và checksum khóa. DINOv3 lấy trực tiếp snapshot local revision `5931719e67bbdb9737e363e781fb0c67687896bc`. Cả hai smoke dùng H200 MIG 18 GB và mỗi job có hai test theo kích thước nguồn.

| Job | Kích thước | Kết quả | Compute (giây) | Peak allocated / reserved (GiB) |
|---|---|---|---:|---:|
| 482561 | 1536×662 | 10 mask 662×1536, depth 662×1536 chuẩn hóa [0,1], CLS 768 | 4,655 | 3,72 / 4,54 |
| 482561 | 1030×703 | 5 mask 703×1030, depth 703×1030 chuẩn hóa [0,1], CLS 768 | 3,112 | 3,71 / 5,95 |
| 482571 | 1536×662 | 124 cosine, 1 vùng, 8/8 control hợp lệ, 0 giao UI | 8,894 | 1,77 / 1,89 |
| 482571 | 1030×703 | 124 cosine, 1 vùng, 8/8 control hợp lệ, 0 giao UI | 2,507 | 1,78 / 1,89 |

Job `482561` đạt cả hai test với elapsed Slurm 26 giây. Job `482571` đạt cả hai test với elapsed 21 giây và thay bằng chứng smoke P08 của job `482562`, vốn chạy trước bản sửa UI exclusion. JSON smoke ở `phase4/smoke/p07-smoke-ui-masked/` và `phase4/smoke/p08-ui-exclusion-review/`. JSON P08 lưu cosine target/confuser trước và sau blur, offset, IoU, điểm đối chứng, `I/tau/u`, quyền theo mã và checksum layout. Regression xác nhận NaN làm chấm điểm thất bại. P07 log có cảnh báo thư mục cache kernel Torch của home không ghi được và cảnh báo lớp cấu hình SAM; inference thực tế và kiểm tra shape đều đạt.

## Job T076 trên dataset đã che

Lượt đầu bị hủy theo yêu cầu người dùng. Ba job đang chạy `482563–482565` dùng 417 giây cấp phát mỗi job. Các job `482566–482570` có elapsed bằng 0. Lượt tiếp tục giữ cache theo khóa dữ liệu, model và cấu hình cũ. Chuỗi dependency và ID nằm ở `phase4/locks/masked-review-jobs.json`.

| Job | Công việc và dependency |
|---|---|
| 482572 | GroundingDINO và SAM 2.1 sau smoke P08 |
| 482573 | Depth sau smoke P08 |
| 482574, 482575 | Hai shard DINOv3 trên toàn bộ Train sau smoke P08 |
| 482576 | Prototype và top 5 confuser sau cả hai shard DINOv3 |
| 482577, 482578 | Hai shard StreetCLIP sau segmentation và prototype |
| 482579 | Đối chiếu tất cả artifact sau depth và hai shard StreetCLIP |

Job depth `482573` đã phát hành manifest đủ đúng 1.323 source ID. Telemetry ghi 598 cache hit và 725 lượt tính mới. Đây là bằng chứng T028 cho tái sử dụng cache trên worker thật.

Manifest DINOv3 có 39.978 ID, 124 lớp và 39.977 blob theo hash pixel. Hai ID cùng lớp trong Train có cùng SHA-256 file gốc và cùng hash pixel, trái với giả định ảnh độc lập ở [Stage 0 của đặc tả](../specs.md#pipeline). Cả hai vẫn có dòng riêng trong manifest và giữ nguyên phân bổ theo split lock.

## Chi phí thực đo

Số giây trong bảng cộng theo shard hoàn tất. Peak lấy giá trị lớn nhất trong các shard. Thời gian compute được đo đồng bộ với GPU. Cột elapsed của Slurm tính thời gian cấp phát và tách khỏi thời gian chờ queue. Prototype chạy CPU và telemetry chỉ đo tổng wall time.

| Công việc | Wall telemetry (giây) | Compute (giây) | Load model (giây) | I/O (giây) | Peak allocated / reserved (GiB) | Slurm elapsed cộng shard (giây) |
|---|---:|---:|---:|---:|---:|---:|
| GroundingDINO + SAM 2.1 | 2.873,36 | 2.802,86 | 6,67 | 62,58 | 3,31 / 6,19 | 2.879 |
| Depth | 520,61 | 241,60 | 9,57 | 249,84 | 1,66 / 3,34 | 529 |
| DINOv3 | 3.285,69 | 1.658,51 | 10,13 | 1.582,33 | 0,77 / 1,06 | 3.299 |
| Prototype/confuser (CPU) | 72,19 | NA | NA | NA | NA | 74 |
| StreetCLIP và tính bằng chứng | 14.808,87 | 14.658,56 | 16,87 | 127,30 | 2,21 / 2,51 | 14.827 |

Accounting ghi 21.534 giây cấp phát cho các shard GPU T076 hoàn tất, tương đương 5,982 MIG-device-hours trên H200 MIG 18 GB. Ba lượt T076 bị hủy trong khi chạy dùng 1.251 giây cấp phát, tương đương 0,348 MIG-device-hours. Ba GPU smoke đã chạy dùng 65 giây, tương đương 0,018 MIG-device-hours. Tổng thực chi Phase 4 là 22.850 giây, tương đương 6,347 MIG-device-hours. Đọc các allocation chính từ `sacct -nXP` và tính một thiết bị cho mỗi job có yêu cầu GPU. Lượt hủy giữa chừng có số đo elapsed từ Slurm và thiếu telemetry compute. UI Masking, xác minh cache, prototype/confuser và audit chạy CPU.

## Kết quả kiểm chứng T076

Job CPU `482579` hoàn tất trong 142 giây với exit `0:0`. Đã xác minh hash và completion marker của shard, lineage từ split/model lock, đủ độ phủ theo ID, kích thước gốc, embedding, prototype, cosine hữu hạn và phần UI loại khỏi vùng chấm lẫn mask đối chứng. Phân vùng, depth và StreetCLIP phủ đúng 1.323 nguồn duy nhất. DINOv3 phủ đủ 39.978 ID Train, gồm cả lớp Head và singleton. Lượt chạy thực dùng mã nguồn commit `284390c` và truy cập pixel từ PNG Train.

- Shared manifest tại `artifacts/shared/runs/baseline/shared-manifest.jsonl` có SHA-256 `60d9d433b84a02060f2c451090c39dd5a2ce29ddcd812b5610dc2d04cc512abc`.
- Báo cáo JSON tại `artifacts/shared/runs/baseline/reports/736c7dd90438dd1910f9360f901ddf483ab4c65a87c1d51c71c168f9c7e496ec.json` có SHA-256 `736c7dd90438dd1910f9360f901ddf483ab4c65a87c1d51c71c168f9c7e496ec`. Báo cáo chứa danh sách confuser theo lớp, phân vị đầy đủ và nguồn gốc từng shard.
- Segmentation ghi **17.195 mask** gồm 1.650 T1, 8.767 T2, 3.777 T3 và 3.001 mask cảnh. Có **13.605 vùng hiệu lực**, 108.710 control và 123.638 lượt ảnh/biến thể chấm cosine trên 124 lớp.
- Có **124 prototype (768 chiều)** và 620 mục top-5. 60/124 lớp có confuser yếu. Gap confuser có min 0,000291, P25 0,006642, median 0,016393, P75 0,030534, P90 0,058536 và max 0,218909.
- Cache trước đó đáp ứng 164/1.323 segmentation, 598/1.323 depth và 4.528/39.978 embedding. Các job tiếp tục chỉ tính phần còn thiếu.

### Vùng hiệu lực và điểm bằng chứng

| Nhãn ngữ nghĩa | Vùng |
|---|---:|
| `building` | 376 |
| `cloud` | 1.786 |
| `house` | 1.103 |
| `road` | 1.187 |
| `sidewalk` | 118 |
| `sky` | 4.724 |
| `storefront` | 31 |
| `tree` | 4.199 |
| `vegetation` | 81 |

| Phương pháp | Đại lượng | Số vùng có giá trị | Min | P25 | Median | P75 | P90 | Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B2 | `I` | 13.605 | -0,034342 | -0,001266 | 0,000064 | 0,001605 | 0,004263 | 0,045562 |
| B2 | `u` | 11.714 | 0,000000 | 0,000000 | 0,040452 | 0,717629 | 2,241488 | 293,636173 |
| B3 | `I` | 13.605 | -0,057092 | -0,001166 | 0,000199 | 0,002089 | 0,004956 | 0,051430 |
| B3 | `u` | 11.714 | 0,000000 | 0,000000 | 0,082238 | 0,700472 | 1,986817 | 191,043214 |

Mỗi phương pháp có 1.891 vùng không có `u`. Trần bằng chứng B2 gồm 2.303 Keep, 3.128 Light only và 8.174 theo trần ngữ nghĩa. B3 tương ứng 2.195, 3.285 và 8.125.

### Cờ theo nguồn

| Chỉ báo | Nguồn | Tỷ lệ |
|---|---:|---:|
| Có ít nhất một cờ thận trọng | 966/1.323 | 73,02% |
| Confuser yếu | 659/1.323 | 49,81% |
| StreetCLIP top-1 khác nhãn thật | 649/1.323 | 49,06% |
| Margin không dương | 231/1.323 | 17,46% |
| Điểm vùng không cung cấp thông tin | 8/1.323 | 0,60% |

### Chênh lệch quyền hiệu lực

B2 giảm quyền so với B1 ở 3.520/13.605 vùng (25,87%) và B3 ở 3.498/13.605 vùng (25,71%), tính khi có ít nhất một mã A/B/C/D làm giảm quyền. So trực tiếp B2 với B3, **3.035/13.605 (22,31%)** vùng khác quyền ở ít nhất một mã.

| Nhóm | Ít nhất một mã | A | B | C | D |
|---|---:|---:|---:|---:|---:|
| Tail | 465/2.088 (22,27%) | 457/2.088 (21,89%) | 465/2.088 (22,27%) | 465/2.088 (22,27%) | 465/2.088 (22,27%) |
| Medium | 2.570/11.517 (22,31%) | 2.529/11.517 (21,96%) | 2.570/11.517 (22,31%) | 2.570/11.517 (22,31%) | 2.570/11.517 (22,31%) |

Mỗi ô dưới đây ghi số vùng có quyền B2 khác B3 trên số vùng của nhóm và nhãn, kèm tỷ lệ. Mỗi hàng dùng cùng mẫu số cho cả bốn mã.

| Nhóm | Nhãn ngữ nghĩa | A | B | C | D |
|---|---|---:|---:|---:|---:|
| Tail | `building` | 16/86 (18,60%) | 16/86 (18,60%) | 16/86 (18,60%) | 16/86 (18,60%) |
| Tail | `cloud` | 66/265 (24,91%) | 66/265 (24,91%) | 66/265 (24,91%) | 66/265 (24,91%) |
| Tail | `house` | 50/206 (24,27%) | 50/206 (24,27%) | 50/206 (24,27%) | 50/206 (24,27%) |
| Tail | `road` | 24/170 (14,12%) | 32/170 (18,82%) | 32/170 (18,82%) | 32/170 (18,82%) |
| Tail | `sidewalk` | 8/22 (36,36%) | 8/22 (36,36%) | 8/22 (36,36%) | 8/22 (36,36%) |
| Tail | `sky` | 171/655 (26,11%) | 171/655 (26,11%) | 171/655 (26,11%) | 171/655 (26,11%) |
| Tail | `storefront` | 0/1 (0,00%) | 0/1 (0,00%) | 0/1 (0,00%) | 0/1 (0,00%) |
| Tail | `tree` | 118/660 (17,88%) | 118/660 (17,88%) | 118/660 (17,88%) | 118/660 (17,88%) |
| Tail | `vegetation` | 4/23 (17,39%) | 4/23 (17,39%) | 4/23 (17,39%) | 4/23 (17,39%) |
| Medium | `building` | 55/290 (18,97%) | 55/290 (18,97%) | 55/290 (18,97%) | 55/290 (18,97%) |
| Medium | `cloud` | 359/1.521 (23,60%) | 359/1.521 (23,60%) | 359/1.521 (23,60%) | 359/1.521 (23,60%) |
| Medium | `house` | 191/897 (21,29%) | 191/897 (21,29%) | 191/897 (21,29%) | 191/897 (21,29%) |
| Medium | `road` | 149/1.017 (14,65%) | 185/1.017 (18,19%) | 185/1.017 (18,19%) | 185/1.017 (18,19%) |
| Medium | `sidewalk` | 15/96 (15,63%) | 20/96 (20,83%) | 20/96 (20,83%) | 20/96 (20,83%) |
| Medium | `sky` | 1.080/4.069 (26,54%) | 1.080/4.069 (26,54%) | 1.080/4.069 (26,54%) | 1.080/4.069 (26,54%) |
| Medium | `storefront` | 8/30 (26,67%) | 8/30 (26,67%) | 8/30 (26,67%) | 8/30 (26,67%) |
| Medium | `tree` | 657/3.539 (18,56%) | 657/3.539 (18,56%) | 657/3.539 (18,56%) | 657/3.539 (18,56%) |
| Medium | `vegetation` | 15/58 (25,86%) | 15/58 (25,86%) | 15/58 (25,86%) | 15/58 (25,86%) |

## Phase 5 Refinement Integration — R4.2

Dùng `--config configs/r42.json` để chạy Stage 3 adaptive. Profile kế thừa các khóa từ `configs/base.json`. Lệnh chạy lại G0 vẫn dùng `--config configs/base.json`. Chỉ thay profile Stage 3 giữ nguyên đầu vào và fingerprint Stage 1–2. T chỉ dùng gain B3 cùng slot và trả Exposure Only.

Trên UIT, triển khai snapshot mã nguồn từ commit đã xác minh. Đặt `GEOCERA_UIT_PROJECT`, `GEOCERA_UIT_DATASET`, `GEOCERA_R42_SNAPSHOT` và `GEOCERA_R42_EVIDENCE` theo vị trí thực tế. Dùng `scripts/uit_r42_verify.sh routing` cho CPU suite và dry routing, `scripts/uit_r42_verify.sh smoke` trên worker H200 MIG `1g.18gb`, rồi Slurm array 0–3 chạy `scripts/uit_r42_verify.sh parity`. Smoke và parity dùng model index do `phase5-handoff/check_index.py` xác minh trong môi trường UIT đã khóa. Đặt `GEOCERA_R42_ROUND3` và `GEOCERA_R42_ROUND4` nếu reference được lưu ngoài thư mục tạm mặc định. Kiểm tra trước rằng worker có thể đọc proposal FP32 gốc của Round 3–4.

Lượt kiểm chứng dùng snapshot `a6a17724d44d`, shared manifest C2 `6c0d0337...` và model lock `4b53e188...`. Quota filesystem dùng chung chặn ghi snapshot, nên job chuyển sang giải nén mã và ghi output trên vùng tạm của worker. Kết quả nhỏ và ảnh đối chiếu được xuất sau job. Giữ các khóa và artifact lịch sử ở chế độ chỉ đọc.

- `484463` exit `0:0`. Suite sạch trên UIT có 164 test CPU đạt. Dry routing khớp từng byte 9.508 dòng với SHA-256 khóa `e2ef31d7...` và T theo đúng gain B3 trên 2.377/2.377 slot.
- `484464` exit `0:0`. GPU smoke có 24 ca inference phủ đủ B1/B2/B3, A/B/C/D và hai kích thước, cùng bốn ca Exposure Only/T. Hậu kiểm đạt `1 passed`, toàn bộ Keep bằng 0 và UI nguyên byte. Peak allocated 5,94 GiB. [Bảng từng ca](../../reports/phase5-r42-integration/smoke.csv)
- `484475_0`–`484475_3` đều exit `0:0`. CPU parity 40/40 cho mask, Light ownership, strength pixel/latent, lịch hoạt động và PNG ghép từ proposal chung. GPU parity 40/40 chạy inference core mới, trùng byte tensor proposal và byte pixel đầu ra. Kiểm tra hồ sơ parity đạt `1 passed`. [Per-slot](../../reports/phase5-r42-integration/parity-per-slot.csv) · [SHA-256 tensor](../../reports/phase5-r42-integration/gpu-proposal-byte-parity.jsonl)
- Light-only khớp map `h_i` trên 37/37 slot có L. Trên cùng nhóm B/D với Round 5, `h_i` trung bình theo pixel là `0.94187` và Final–T lệch tuyệt đối trung bình `1.4384` RGB. Đây là mức nhất quán với độ lệch VAE đã đo. [Light-only](../../reports/phase5-r42-integration/light-only-summary.csv)
- Tổng cấp phát smoke và parity là 2.133 giây H200 MIG `1g.18gb`, tương đương 0,5925 MIG-device-hour. Bàn giao T102 chờ người dùng review. [Accounting](../../reports/phase5-r42-integration/slurm-cost.csv)

Xem cấu hình đã resolve, bảng routing, chi phí, kiểm chứng Light-only và đầu ra so sánh ảnh trong [báo cáo tích hợp](../../reports/phase5-r42-integration/README.md).
