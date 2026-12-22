# GeoCERA — Tasks

Nguồn: [specs](specs.md) và [plan](plan.md). Mỗi ID là một hành động và P01–P18 trỏ tới work package cùng tên trong plan. Checklist ghi phần đã có bằng chứng kiểm thử. Kết quả vận hành cho Phase 1–3 lưu trong [runbook UIT](runbooks/uit.md).

## Cách thực hiện và điều kiện đánh dấu

Đọc Global Constraints, interface và tests của package trong plan trước task tương ứng. Với mỗi package: viết test → chạy và xác nhận fail vì thiếu hành vi → implement → chạy lại đến pass. Không coi thiếu Python/pytest, lỗi cú pháp test hoặc GPU tests bị skip là bằng chứng test hành vi đã fail/pass đúng. Các giá trị expected được tính độc lập với implementation.

Khi bắt đầu implementation, xác minh Python 3.12 thật và môi trường dev; nếu `python` chỉ là alias không chạy được, tìm interpreter đã cài hoặc chuẩn bị môi trường phù hợp, báo blocker nếu cần. Các lệnh kiểm tra dưới đây là lệnh dự kiến, chưa được thực thi trong lượt viết tài liệu. Cài dev dependencies vào môi trường riêng sau khi có `pyproject.toml`; package core không cần torch để chạy CLI/help. Không tải trọng số/cài dependency trong lượt viết docs.

Task code chỉ hoàn tất khi file/interface và kiểm tra đạt; task vận hành chỉ hoàn tất khi có job/artifact/status thật. Khi thiếu quyết định nghiên cứu, ghi blocked cùng đường dẫn báo cáo liên quan, tiếp tục phần code độc lập nếu có. Không tự điền selection/budget decision. Sau mỗi package kiểm tra diff/phạm vi; chỉ commit nếu repo đã tồn tại và có quyền Git, không tự tạo repo như điều kiện bắt buộc.

## Quy tắc hoàn tất từng package

Ở bước viết test, thêm ca CLI của package vào `tests/integration/test_cli_packages.py` và ca cache cụ thể theo bảng trong [plan](plan.md). Ở bước triển khai, tích hợp lệnh qua `src/geocera/cli.py`. Với thư viện dùng chung, dùng lệnh gọi thư viện. Tại bước xác minh, chạy cả test của package và `python -m pytest tests/integration/test_cli_packages.py -k Pxx -q` với ID thực của package trong tên test. Phải có ca thành công và đầu vào lỗi, kiểm mã thoát, nội dung artifact và nhánh được dùng lại. P18 chạy lại toàn bộ cùng kiểm thử end-to-end.

## Implementation Phases

| Implementation Phase | Work packages | Đầu ra cần đạt |
|---|---|---|
| 1. Nền tảng phần mềm | P01, P02 | Core CLI, cấu hình, artifact và telemetry được kiểm thử. |
| 2. Chuẩn bị UIT và kiểm tra khả thi GPU | P05, P06 | Preflight thật → tạo môi trường/cache → GPU smoke. Có log model và diffusion trước khi chạy dữ liệu lớn. |
| 3. Khóa dữ liệu | P03, P04 | Inventory hợp lệ và split/slot theo ảnh độc lập đã khóa. |
| 4. Shared artifacts Stage 1–2 | P07, P08 | Chạy train thật, lưu mask, embedding/prototype/confuser, điểm vùng/cờ và depth nguồn với hash hợp lệ. |
| 5. Sinh ảnh, khóa pool và metric | P09, P10, P11, P12, P13 | Các lệnh sinh/khóa pool/metric và diagnostics được kiểm chứng. |
| 6. Classifier và phục hồi | P14, P15 | Smoke batch 128, forward/backward/optimizer step đạt, cùng checkpoint/resume và Test evaluator đã kiểm thử. |
| 7. Điều phối pilot và báo cáo | P16, P17 | Ngân sách, tiêu chí, mốc xác nhận và báo cáo sẵn sàng trước pilot thật. |
| 8. Kiểm thử toàn tuyến và vận hành thí nghiệm | P18 | End-to-end đạt, chạy pilot/chính thức qua các mốc quyết định đã thống nhất. |

Giữ nguyên ID task cũ T001–T075. Task Stage 1–2 thật là T076, các task vận hành pilot và sau đó chuyển thành T077–T081. ID hỗ trợ truy vết, thứ tự thực hiện theo phase và prerequisite.

**Thứ tự UIT** là P05/preflight T073 → P06 tạo script T023 → setup thật T074 → GPU smoke T024. T073/T074 là prerequisite vận hành bắt buộc trước GPU tests ở mọi package, không chờ tới P18. Các lệnh unit test CPU vẫn được chạy trước đó.

## Implementation Phase 1 — Nền tảng phần mềm

### P01 — Cấu hình, artifact, RNG và CLI

Prerequisite: chưa có. Independent acceptance: artifact không bị nhận nhầm khi ghi dở, cùng input cho cùng fingerprint/seed, CLI core chạy không cần GPU.

- [x] T001 [P01] Viết tests canonical UTF-8/key order/JSONL LF, NaN, file tạm/marker thiếu, lock overwrite và seed golden vector trong `tests/unit/test_core.py` theo P01.
- [x] T002 [P01] Chạy `python -m pytest tests/unit/test_core.py -q`; ghi đúng failure thiếu interface/hành vi P01, chưa đánh dấu bước này nếu chỉ thiếu interpreter/pytest.
- [x] T003 [P01] Tạo `pyproject.toml`, `src/geocera/{__init__,cli,config,records,artifacts,randomness}.py` và `configs/base.json`; implement interface P01, schema/datatypes dùng chung, optional GPU extras và scientific defaults đúng kiến trúc.
- [x] T004 [P01] Chạy lại `tests/unit/test_core.py` và `geocera --help`; xác minh pass, không import torch ở core/help và artifact completion marker luôn ghi cuối.

### P02 — Telemetry từ đầu pipeline

Prerequisite: T004. Independent acceptance: mỗi attempt có time/status/VRAM record đúng kể cả thất bại và thiếu telemetry.

- [x] T005 [P02] Viết fake clock/DeviceProbe tests GPU synchronization, exception, parent/child event, load/I/O missing, CPU not-applicable, peak max trong `tests/unit/test_telemetry.py`.
- [x] T006 [P02] Chạy `python -m pytest tests/unit/test_telemetry.py -q`; xác nhận fail do chưa có telemetry API/hành vi theo P02.
- [x] T007 [P02] Implement `measure_stage`, `CostRecorder` và cost schema trong `src/geocera/telemetry.py`, `src/geocera/records.py`; ghi phase/stage/method/candidate/job/attempt/input hashes và allocated/reserved VRAM có missing reason.
- [x] T008 [P02] Chạy lại `tests/unit/test_telemetry.py`; xác minh synchronize quanh GPU compute, failure event không mất, peaks 2/3 GiB gộp max3, không tự thay NA bằng 0.

## Implementation Phase 2 — Chuẩn bị UIT và kiểm tra khả thi GPU

### P05 — Preflight, Slurm và submit registry

Prerequisite: T008; có thể làm độc lập P03/P04 sau nền tảng, không có nghĩa được tự spawn agent. Independent acceptance: dry-run hợp lệ và không submit trùng khi mất response.

- [x] T017 [P05] Viết fake scheduler/registry tests time>72h/QoS, GRES validation, args có space, duplicate token, accepted-job/response-lost và accounting tạm thiếu trong `tests/unit/test_slurm.py`.
- [x] T018 [P05] Chạy `python -m pytest tests/unit/test_slurm.py -q`; xác nhận fail trước implementation.
- [x] T019 [P05] Implement `src/geocera/uit/{preflight,registry,slurm,worker}.py`, `scripts/uit_preflight.sh`, `configs/uit.json`; SQLite transaction/token idempotency, safe subprocess, dependency/log/resource records và allocation IDs không lẫn job step.
- [x] T020 [P05] Chạy lại `tests/unit/test_slurm.py` và CLI `submit --dry-run`; xác minh chưa gọi scheduler trong dry-run, unknown accounting không là success, lost response chỉ nhận lại cùng job, không submit lần hai.

### P06 — Model registry, preprocessing và setup UIT

Prerequisite: T020. Independent acceptance: các processor đúng fit/padding/normalize và từng model thật load đúng revision trên GPU.

- [x] T021 [P06] Viết preprocessing/letterbox tests trong `tests/unit/test_preprocess.py` và explicit GPU load checks trong `tests/gpu/test_model_load.py`; GPU không có phải báo skip/block, không pass giả. Thêm `tests/gpu/test_diffusion_feasibility.py` với mask/depth fixture, kiểm trực tiếp đầu vào hai model và ảnh đầu ra theo GEN-08.
- [x] T022 [P06] Chạy `python -m pytest tests/unit/test_preprocess.py -q` trước implementation; kiểm tra GPU-test configuration từ chối tuyên bố smoke đã pass khi chưa có log/device record.
- [x] T023 [P06] Implement `src/geocera/models/{registry,preprocess}.py` và `scripts/uit_setup.sh`; khi được giao triển khai, đọc nguồn chính thức để chọn version, pin model revisions/caches và ghi metadata môi trường; không thay model nếu quyền truy cập/API bị chặn. Tạo phần load SD1.5 Inpainting + ControlNet Depth dùng chung với P10 ở `src/geocera/models/diffusion.py`.
- [x] T024 [P06] Chạy `tests/unit/test_preprocess.py`, submit `tests/gpu/test_model_load.py` trên UIT sau khi T073 preflight và T074 environment setup đã hoàn tất; lưu actual environment export/checksums/job IDs trong `docs/runbooks/uit.md`, chỉ khóa dependency sau load/inference thật. Chạy thêm `python -m pytest tests/gpu/test_diffusion_feasibility.py -q` trong job UIT. Kiểm U-Net 9 và ControlNet 4 kênh, FP16/FP32, TF32 tắt, cả hai độ phân giải gốc, DPM-Solver++ A–D, peak VRAM và runtime. Lưu log, job ID, profile và PNG trước khi kết luận đạt.

## Implementation Phase 3 — Khóa dữ liệu

### P03 — Inventory ảnh độc lập

Prerequisite: T008. Nghiệm thu khi kiểm kê giữ đủ ảnh và label, không có bước phát hiện, gộp nhóm hoặc chờ duyệt gần trùng. Người dùng đã xác nhận dataset độc lập ngày 21/12/2026.

- [x] T009 [P03] Viết fixtures EXIF/RGB, Unicode/space paths, symlink thoát root, ảnh lỗi, ID lặp, label không hợp lệ và hash cache trong `tests/unit/test_inventory.py`, `tests/integration/test_inventory_cli.py`.
- [x] T010 [P03] Chạy `python -m pytest tests/unit/test_inventory.py tests/integration/test_inventory_cli.py -q`, xác nhận fail vì thiếu hành vi inventory theo P03.
- [x] T011 [P03] Tạo `src/geocera/data/inventory.py`, implement kiểm kê ảnh và label tường minh, ghi hash toàn vẹn và xác nhận dataset độc lập vào metadata. Tích hợp CLI inventory, không cần detector hoặc quyết định gần trùng.
- [x] T012 [P03] Chạy lại hai test file P03, kiểm đầy đủ bản ghi, lỗi theo file, stale hash bị từ chối, cache ảnh không đổi được tái dùng và CLI trả mã thoát đúng.

### P04 — Split lock, ngân sách và slot chung

Prerequisite: T012. Independent acceptance: ảnh không giao split, ngân sách và condition/noise plan đúng và tái lập.

- [x] T013 [P04] Viết cases m=1/2/3/14/15 ảnh, ID gán nhiều split và budget0/4/44/16/0, q/r medium, 4 mã tail trong `tests/unit/test_split_slots.py`.
- [x] T014 [P04] Chạy `python -m pytest tests/unit/test_split_slots.py -q`; xác nhận thiếu split/slot interfaces theo P04.
- [x] T015 [P04] Implement `make_split/build_slots/lock_split` trong `src/geocera/data/{split,slots}.py`; một RNG CPython3.12 seed42, label IDs/ngân sách tính từ manifest, mỗi ảnh là đơn vị độc lập, schema lock có inventory/split hashes và xác nhận dataset độc lập.
- [x] T016 [P04] Chạy lại `tests/unit/test_split_slots.py`; so golden manifest lặp lại/shard đảo thứ tự, không giao ID giữa các split và N_c khác n_c đúng spec.

## Implementation Phase 4 — Shared artifacts Stage 1–2

**Điều kiện vào Phase 4:** hoàn tất T083 sau khi người dùng duyệt mẫu ở T082. Các job Phase 4 dùng lock cũ đã được hủy. Xem [runbook kiểm chứng](runbooks/verification.md).

- [x] T082 [P04] Khảo sát ảnh thực tế ở hai kích thước, chuẩn bị layout và xuất ảnh trước/sau ở độ phân giải gốc. Kiểm tra byte ảnh ngoài mask mới và trình mẫu cho người dùng duyệt.
- [x] T083 [OPS] Sau xác nhận của người dùng, chạy `ui-mask-dataset --apply` cho đủ Train/Validation/Test vào `/datastore/binhvp/BuiTrongTan/data/Geo`. Xác minh độ phủ, kích thước và màu UI. Chỉ phát hành khóa split mới sau khi che xong. Kiểm tra label map, split, class summary và slot vẫn khớp từng byte. Job UIT `482553` và [bằng chứng kiểm chứng](runbooks/verification.md#ui-masking-trước-phase-4).

### P07 — Segmentation, depth và prototype train

Prerequisite: T016/T024 cho code và fixture. T083 cho các job dùng dataset thật. Independent acceptance: model adapter đúng masks/depth/embedding và artifact dùng chung có lineage/cost rõ.

- [x] T025 [P07] Viết tests độ phủ theo source ID duy nhất của slot manifest, gồm lớp Medium 90 ảnh/10 nguồn có slot và nguồn lặp bốn slot. Kiểm DINOv3 phủ toàn Train. Kiểm T1 empty→box/dilation, non-T1 empty giữ thận trọng, normalized prototype/top5/tie/weak confuser trong `tests/unit/test_shared_artifacts.py`. Kiểm cấu hình GroundingDINO Base/Swin-B, box/text 0,35/0,25, resize giữ tỷ lệ 800/max1333, NMS cùng nhãn IoU0,50 và box XYXY tọa độ gốc. Kiểm cache Tiny/ngưỡng cũ bị từ chối, embedding/depth độc lập vẫn dùng lại. Chuẩn bị kiểm tra pretrained/frozen/FP32/CUDA thực tế trong `tests/gpu/test_shared_models.py`.
- [x] T026 [P07] Chạy `python -m pytest tests/unit/test_shared_artifacts.py -q`; xác nhận fail theo P07.
- [x] T027 [P07] Implement `src/geocera/models/{segmentation,depth,embedding}.py` và cấu hình detector trong `configs/base.json`. Dùng `IDEA-Research/grounding-dino-base`, Swin-B pretrained/frozen, FP32 trên CUDA, resize giữ tỷ lệ 800/max1333, ngưỡng box/text 0,35/0,25, class-aware NMS IoU0,50, box XYXY gốc và cache theo revision/config/input hash. Giữ prompts, SAM 2.1 và biên T1 theo kiến trúc. Segmentation và depth chạy theo source ID duy nhất của slot manifest. Depth giữ tọa độ gốc. DINOv3 lấy embedding toàn Train thật của 124 lớp rồi tổng hợp prototype và confuser theo thứ tự đã chốt. Đo cost qua P02.
- [x] T028 [P07] Chạy lại unit và GPU smoke P07 ở hai kích thước nguồn; lưu masks/shapes/normalization/VRAM/runtime trong `docs/runbooks/verification.md`, kiểm tra cache hit không nhân lại compute shared artifacts. Job `482561` đạt cả hai kích thước. Job depth `482573` tái sử dụng 598 cache hợp lệ và tính 725 nguồn còn thiếu.

### P08 — Region evidence B2/B3 và cờ chung

Prerequisite: T028. Independent acceptance: mọi vùng và đối chứng có score/threshold/reason, NaN là lỗi.

- [x] T029 [P08] Viết tests I3=0,032; u=0,5/1/>1; Q90 tuyến tính; dưới 4 controls hoặc vùng nhỏ ở B2/B3; full-frame không có độ dịch; độ dịch nguyên pixel lấy mẫu đều, không hoàn lại, bỏ vị trí gốc và cho phép giao T1/mask gốc. Kiểm seed, IoU, blur-from-original và common flags trong `tests/unit/test_evidence.py`, GPU score check trong `tests/gpu/test_streetclip.py`.
- [x] T030 [P08] Chạy `python -m pytest tests/unit/test_evidence.py -q`; xác nhận fail interface và boundaries trước implementation.
- [x] T031 [P08] Implement `src/geocera/models/streetclip.py`, `src/geocera/evidence/{regions,controls,scoring}.py`; đủ124 cosine prompts, target truth giữ nguyên, lưới3×3/vùng cấm, controls chung B2/B3 và cờ thận trọng/uninformative theo specs. Dùng tập source ID duy nhất từ slot manifest, seed con cố định theo nguồn/vùng, lưu offset và IoU cho từng control.
- [x] T032 [P08] Chạy lại unit và GPU StreetCLIP check; xác minh NaN/inference fail không trở thành weak evidence/fallback và artifact ghi đầy đủ đối chứng/mask/cosine trước-sau. Job `482571` kiểm cả hai kích thước theo UI exclusion và ghi 0 control giao UI. Xem [runbook kiểm chứng](runbooks/verification.md#gpu-smoke-trên-dataset-đã-che).

### Làm mới Phase 4 sau khi chốt C2

- [x] T088 [P07] Dùng hai prompt độc lập cho vạch đường và lọc mask trùng đường. Regression, job làm mới và [so sánh S14/S24 trước/sau](../reports/phase4-c2-refresh/README.md#quan-sát-vạch-và-quyền-chỉnh-sửa).
- [x] T089 [P08] Áp C2 theo margin. Chấm mới 1.405 vùng và tái sử dụng cosine/đối chứng cho 12.237 vùng. Audit UIT 482714 hoàn tất với shared manifest mới, dùng lại depth/embedding/prototype.
- [x] T090 [OPS] UIT 482715 mô phỏng đủ 2.377 slot cho từng B1/B2/B3 với C2, bỏ Covered Scene, Edit và Inpaint 5%. [Bảng routing Tail/Medium và grid trước/sau](../reports/phase4-c2-refresh/README.md). Dừng để review trước Phase 5.

## Implementation Phase 5 — Sinh ảnh, khóa pool và metric

Đã kiểm chứng P09–P13 trên fixture local và GPU UIT. Job `482765` khớp routing Phase 4 cho 2.377 slot mỗi phương pháp. Job `482761` xuất tám ca smoke và job `482768` xác minh PNG cùng model metric thật. Xem [báo cáo Phase 5](../reports/phase5-smoke/README.md) và [gallery](../reports/phase5-smoke/index.html). T084 chờ khóa pool B3 chính thức của RQ1.

### P09 — Mask K/L/R, route và ghép pixel

Prerequisite: T016/T032. Independent acceptance: mask permission đúng và Keep pixel-error bằng 0 sau PNG.

- [x] T033 [P09] Viết tests quyền thấp nhất khi overlap, unknown/T1 và B1 giữ cờ chung nhưng bỏ hai giới hạn XAI theo vùng. Kiểm owner của mỗi pixel L theo score/ID, mask rỗng và $h_i$ sau phân tách. Kiểm E/latent, D dùng median $Y\prime$ sRGB trước gain quanh ngưỡng 0,25, fallback gain vòng riêng và RGB tuyến tính cho gain/Light only trong `tests/unit/test_generation_policy.py`, `tests/unit/test_composite.py`.
- [x] T034 [P09] Chạy `python -m pytest tests/unit/test_generation_policy.py tests/unit/test_composite.py -q`; xác nhận fail theo interface P09.
- [x] T035 [P09] Implement `src/geocera/generation/{policy,routing,color,composite}.py`; chọn quyền thấp nhất, dùng detector score rồi region ID để phân tách L, bỏ mask rỗng và tính $h_i$ trong RGB tuyến tính trên mask đã phân tách. Tính điều kiện sáng D trên sRGB nguồn trước gain, route trước sinh, gain trên RGB tuyến tính, chặn $h_i$ trong 0,80–1,20 và chép lại byte K. Lưu executed condition/global gain vào Route.
- [x] T036 [P09] Chạy lại `python -m pytest tests/unit/test_generation_policy.py tests/unit/test_composite.py -q`; roundtrip PNG xác minh K exact b_a, tiny/empty/border mask hữu hạn, fallback không tuyên bố thời tiết và không đổi gain/condition sau đánh giá ảnh.

### P10 — Diffusion ở kích thước gốc

Prerequisite: T024/T036. Independent acceptance: inpaint9 + ControlNet4 chạy thật, đúng padding/steps/precision.

- [x] T037 [P10] Viết shape/pad/edit0-keep1/token≤77/active steps30-32-35-40 checks trong `tests/unit/test_diffusion_inputs.py` và real pipeline checks trong `tests/gpu/test_diffusion.py`.
- [x] T038 [P10] Đối chiếu `tests/unit/test_diffusion_inputs.py` với adapter baseline và bản Phase 5. GPU smoke kiểm kích thước, token và scheduler trên model thật.
- [x] T039 [P10] Implement `src/geocera/models/diffusion.py`; VAE/reference/masked image path đúng, FloatRGB sRGB [0,1], metadata resolved scheduler/steps, FP16/FP32 đúng spec, original-size pad/crop; dùng telemetry/model revision P02/P06.
- [x] T040 [P10] Chạy unit và GPU smoke ở1536×662/1030×703; lưu model tensor-channel/dtype, ảnh gốc-size, peak allocated/reserved VRAM và time trong `docs/runbooks/verification.md`; nếu không vừa VRAM chọn profile khác hoặc báo blocker, không resize. Chạy đầy đủ từ depth P07 và mask/route P09 đến PNG ghép, kiểm K sau đọc lại dù P06 đã đạt.

### P11 — Runner, kiểm tra kỹ thuật và resume generation

Prerequisite: T040. Independent acceptance: chạy lại idempotent theo source/config/noise, shard order không quyết định unique output.

- [x] T041 [P11] Viết crash-after-PNG-before-marker, stale source/config, retry-seed stable, shard-order và T-gain-B3/no-diffusion tests trong `tests/unit/test_technical_checks.py`, `tests/integration/test_generation_resume.py`.
- [x] T042 [P11] Chạy `python -m pytest tests/unit/test_technical_checks.py tests/integration/test_generation_resume.py -q`; xác nhận fail theo P11.
- [x] T043 [P11] Implement `src/geocera/generation/runner.py`; shards riêng, atomic completion, attempts/errors, T theo B3 route/gain, technical validate và global duplicate resolution theo class/slot; cost mọi attempt và output trước khi lấy giao slot.
- [x] T044 [P11] Chạy lại `python -m pytest tests/unit/test_technical_checks.py tests/integration/test_generation_resume.py -q`; đối chiếu pool unique khi đảo shard completion, PNG/hashes/labels/dimensions, fallback reason và cost lineage; chỉ tạo pool từ kết quả kỹ thuật đã chốt.

### P12 — Giao slot chung và khóa pool

Hoàn tất T044 trước P12. Nghiệm thu bằng giao slot đúng, manifest bất biến và kiểm tra quyết định ngân sách khi pool chính thức thiếu.

- [x] T045 [P12] Viết tests trong `tests/unit/test_technical_checks.py` và `tests/integration/test_pool_locking.py` cho xử lý trùng, khóa manifest, báo thiếu ngân sách và giao `{a,b}` với `{b,c}` theo class/source/slot.
- [x] T046 [P12] Chạy hai test ở T045 trên baseline để xác nhận chưa có interface khóa pool.
- [x] T047 [P12] Implement `src/geocera/experiments/{matching,pools}.py` và CLI `lock-pools`. Dùng chung `intersect_slots` cho pilot và RQ2. Xuất báo cáo ngân sách và khóa manifest RQ1/RQ2 với toàn bộ train thật.
- [x] T048 [P12] Chạy lại tests của T046. Kiểm tra pool không ghép slot chỉ vì cùng số lượng, chặn key thiếu/lặp và báo lớp mất slot. Giữ bản ghi lỗi/trùng, ghi lý do slot thiếu và kiểm tra quyết định ngân sách chính thức trước khóa khi cần.
- [ ] T084 [P12, Additional Experiments] Sau pool lock B3 của RQ1, triển khai Photometric RandAugment offline theo đề xuất `N=2, M=9` trên 31 mức. Acceptance: một PNG mỗi slot từ đúng ảnh nguồn Train thật và nhãn, chỉ Brightness/Contrast/Color/Sharpness/AutoContrast, kích thước và byte UI nguyên vẹn. Test seed ổn định qua shard/retry, phép và hệ số ghi được, không có geometric transform, khớp class/source/slot và ngân sách thực nhận theo lớp. Một pool khóa dùng cho cả ba seed. Lỗi hoặc trùng làm thiếu slot phải được báo trước khi so sánh cùng ngân sách.

### P13 — Image metrics và condition/gain diagnostics

Prerequisite: T028/T048. Independent acceptance: Stage4 read-only, matched diagnostics có coverage và không thêm training.

- [x] T049 [P13] Kiểm tra cặp LPIPS, trung bình theo nguồn/lớp, NA và depth trong `tests/unit/test_image_metrics.py`; kiểm đối chiếu condition/gain trong `tests/unit/test_diagnostics.py`; kiểm model thật trong `tests/gpu/test_image_metrics_uit.py`.
- [x] T050 [P13] Chạy các unit test ở T049 trên baseline để xác nhận chưa có interface metric Phase 5.
- [x] T051 [P13] Implement `src/geocera/metrics/{image,pairs,aggregate,diagnostics}.py`; sáu metric theo specs, pair-shard resume, full technical-mask diagnostics và subset cùng executed condition+global gain cho3cặp/giao3, metric ảnh chỉ trên giao slot hợp lệ sau lock; giữ lineage/route/coverage/exclusion reasons.
- [x] T052 [P13] Chạy lại unit/GPU tests; hash pool trước-sau không đổi, missing gain không được match, requested condition không thay executed, diagnostic không gọi train/generate; xuất kiểm chứng vào `docs/runbooks/verification.md`.

## Implementation Phase 6 — Classifier và phục hồi

### P14 — Classifier, sampler, F1 và LR

T053–T056 áp dụng miền seed classifier [1, 2408], gồm cả hai đầu. Implementation dùng `random.Random(42).sample(range(1, 2409), 3)` và lưu danh sách dùng chung. Trong `tests/unit/test_sampler_schedule.py`, kiểm ba số nguyên khác nhau, đúng miền, tái lập cùng root và sampling population đúng hai biên. Giữ nguyên seed split và quy tắc seed con sinh ảnh.

Prerequisite: T016/T048. Independent acceptance: train configuration/schedule và124-class support-aware F1 đúng.

- [ ] T053 [P14] Viết confusion124/support/unsupported prediction/group NA/mean semantics trong `tests/unit/test_classification.py`; seed/head init/order/N129-batch128/warmup-cosine trong `tests/unit/test_sampler_schedule.py`. Bổ sung smoke forward/backward/optimizer step đúng batch128/input896×384 trong `tests/gpu/test_classifier_smoke.py`.
- [ ] T054 [P14] Chạy `python -m pytest tests/unit/test_classification.py tests/unit/test_sampler_schedule.py -q`; xác nhận fail theo P14.
- [ ] T055 [P14] Implement `src/geocera/metrics/classification.py`, `src/geocera/training/{dataset,sampler,schedule,engine}.py`; EfficientNet-B0 V1/20epoch/batch128/FP32/CE/AdamW/loader theo specs, ba seed chính thức tạo một lần, head RNG riêng và checkpoint validation-Macro unrounded/tie sớm.
- [ ] T056 [P14] Chạy lại tests và classifier GPU smoke `tests/gpu/test_classifier_smoke.py` với batch128/input896×384, tensor [128,3,384,896], FP32 và AMP/TF32 tắt. Kiểm forward logits [128,124], loss hữu hạn, backward có gradient hữu hạn và một AdamW optimizer step thực sự đổi tham số. Lưu peak VRAM/runtime và job ID; xác minh không online augmentation/weighted sampler/AMP/TF32, last batch giữ và source metadata/hash đúng; fixture F1 không được đưa vào bảng kết quả thật trong `docs/runbooks/verification.md`.
- [ ] T085 [P14/P15, Additional Experiments] Triển khai Real Only + LA và GeoCERA (B3) + LA theo mục VII.2 kiến trúc. Acceptance: đếm prior 124 lớp trên đúng manifest mỗi cấu hình, CE lúc train nhận `raw_logits + log(prior)` với tau 1,0, Validation/Test nhận raw logits. Fixture khác phân bố phải tạo prior khác. Resume từ chối prior/loss lock sai. B3 + LA đọc pool RQ1 đã khóa. Loss bảng chính và Photometric RandAugment vẫn là CE.

### P15 — Resume classifier và Test cuối

Prerequisite: T020/T056. Independent acceptance: interrupted/continuous state tương đương cùng môi trường và Test chỉ final-main.

- [ ] T057 [P15] Viết interruption-after-update, RNG/sampler/next-batch/LR/model tensors, corrupted latest/best independence/stale hash và Test idempotency/pilot rejection trong `tests/integration/test_training_resume.py`, `tests/unit/test_final_evaluation.py`.
- [ ] T058 [P15] Chạy `python -m pytest tests/integration/test_training_resume.py tests/unit/test_final_evaluation.py -q`; xác nhận fail theo P15.
- [ ] T059 [P15] Implement `src/geocera/training/{checkpoint,evaluate}.py`; cập nhật `training/engine.py`, `uit/worker.py` để checkpoint định kỳ và signal/deadline clean-stop sau optimizer+scheduler, restore đầy đủ/bỏ prefetch, same-run continuation, final evaluation key/partial recovery.
- [ ] T060 [P15] Chạy lại tests và GPU interrupted-vs-continuous; so batch order/LR/checkpoint/RNG trong `docs/runbooks/verification.md`, xác minh chưa-complete/pilot không evaluate Test và failed attempts vẫn ghi cost.

## Implementation Phase 7 — Điều phối pilot và báo cáo

### P16 — Pilot tuần tự và config lock chung

Prerequisite: T048/T052/T060. Independent acceptance: candidate so trên giao riêng từng đợt, một seed chung, chỉ một nhóm thay đổi và không reuse F1 sai manifest.

- [ ] T061 [P16] Viết cases same-count/different-slots, empty/lost group intersection, tỷ lệ hoàn thành kỹ thuật từng candidate trước giao, fixed pilot seed, cùng source/slot/noise seed theo tập đã khóa, độ phủ tập pilot theo nhóm/lớp/điều kiện yêu cầu/cờ thận trọng, group sequential/baseline update và stale baseline-run reuse trong `tests/unit/test_pilot.py`, `tests/integration/test_pilot_rounds.py`. Thử thiếu xác nhận, đổi hash, candidate ngoài danh sách, hai job tranh ngân sách, retry vượt trần và chưa có người chọn khi năm chỉ số đánh đổi.
- [ ] T062 [P16] Chạy `python -m pytest tests/unit/test_pilot.py tests/integration/test_pilot_rounds.py -q`; xác nhận fail theo P16.
- [ ] T063 [P16] Implement `src/geocera/experiments/{pilot,locks}.py`; round/baseline/candidate manifest, generic matching P12, comparison lock trước train, tử/mẫu tỷ lệ hoàn thành và số slot yêu cầu, hợp lệ duy nhất, đã ghép, evidence→feasibility→diffusion schedule không Cartesian Product, user selection mỗi đợt và experiment lock chung ablation. Tạo dự toán và khóa tập slot cố định cùng source/noise seed sau benchmark và xác nhận theo P16. Giữ toàn bộ Train thật trong classifier manifest. Nối kiểm tra ngân sách với `src/geocera/uit/registry.py` và `src/geocera/uit/slurm.py` trước mỗi lần submit pilot.
- [ ] T064 [P16] Chạy lại `python -m pytest tests/unit/test_pilot.py tests/integration/test_pilot_rounds.py -q`; baseline đổi matched-manifest phải train lại trong pilot nếu không có run cùng hash/config/seed, không so F1 trực tiếp khác đợt; pilot1seed/main3seed, Tail/Medium candidate preference không đổi checkpoint-Macro, không sử dụng Test. Kiểm trường hợp dừng sớm, từ chối submit sai kế hoạch và chặn chuyển đợt khi thiếu lựa chọn người dùng.

### P17 — Matrix, báo cáo paper và computational cost

Prerequisite: T008/T020/T052/T060/T064. Independent acceptance: bảng chính có 15/18 run CE, Additional Experiments có 9 run, kế toán chi phí theo đúng allocation.

- [ ] T065 [P17] Viết matrix15/18/no-extra-diagnostic-train/sample-SD/paired-delta tests trong `tests/unit/test_matrix_reporting.py`; allocations1800+3600s=1,5device-hours, steps/parent-child/retry/shared/missing/MIG grouping/generation denominators trong `tests/unit/test_cost_accounting.py`.
- [ ] T066 [P17] Chạy `python -m pytest tests/unit/test_matrix_reporting.py tests/unit/test_cost_accounting.py -q`; xác nhận fail theo P17.
- [ ] T067 [P17] Implement `src/geocera/experiments/{matrix,report,cost}.py`; per-stage wall/elapsed/load/queue, generation mean diffusion/fallback trước khi lấy giao, peak max allocated/reserved, allocation-only GPU-hours incl retries và MIG profile groups, shared charged once, phase smoke/pilot/main tách và tổng thực chi; xuất CSV/JSON paper tables có provenance.
- [ ] T068 [P17] Chạy lại `python -m pytest tests/unit/test_matrix_reporting.py tests/unit/test_cost_accounting.py -q`; missing accounting ghi known subtotal+missing không là full total, CPU N/A, main/pilot/cost không trộn units hoặc nhân shared theo seed; diagnostic subset không thay pool/train matrix.
- [ ] T086 [P17, Additional Experiments] Sau T084–T085, thêm đúng ba cấu hình bổ sung dùng chung ba seed. Acceptance: test B3 chia sẻ manifest cho tổng 24 run, B3 tách manifest cho tổng 27 run. Tách bảng Additional Experiments và paired deltas với CE. Phân biệt identity LA khi manifest giống CE, lưu hash prior/pool và chỉ tính một lượt sinh offline. Pilot, benchmark SOTA và diagnostics không làm tăng tổng này.

## Implementation Phase 8 — Kiểm thử toàn tuyến và vận hành thí nghiệm

### P18 — CLI tích hợp và xác minh toàn tuyến

Prerequisite: T004–T068 theo package dependencies. Independent acceptance: workflow chạy được từ CLI, human gates đúng và mọi số đo có artifact/job thật.

- [ ] T069 [P18] Viết CLI workflow fixture trong `tests/integration/test_cli_workflow.py`, real GPU subset trong `tests/gpu/test_end_to_end.py`; test sai source split/hash/schema fail trước compute và human gate không có decision thì không submit nhánh phụ thuộc.
- [ ] T070 [P18] Chạy `python -m pytest tests/integration/test_cli_workflow.py -q` để kiểm tra chuyển giao artifact giữa các lệnh đã tích hợp. Phân biệt lỗi hợp đồng liên stage với GPU test bị bỏ qua.
- [ ] T071 [P18] Hoàn thiện luồng end-to-end qua `scripts/uit_worker.sh` và `src/geocera/uit/{worker,slurm}.py`. Kiểm shard, resume, trạng thái dừng, các mốc quyết định và báo cáo chi phí dùng chung CLI đã tích hợp ở P01–P17.
- [ ] T072 [P18] Chạy `python -m pytest tests/unit tests/integration -q`, rồi GPU end-to-end+resume trên UIT sau preflight; ghi lệnh/log/job IDs và limitations thật vào `docs/runbooks/{uit,experiments,verification}.md`, không đánh dấu hoàn tất nếu test liên quan còn fail/block.

## Vận hành dữ liệu thật sau khi được giao triển khai

Prerequisite: code cần thiết đã kiểm chứng; không thực hiện trong lượt viết docs. Các task dưới đây là đầu ra vận hành, không thêm RQ/experiment. Có thể chạy inventory sớm khi P03/P05 đủ, trong khi tiếp tục code độc lập.

- [x] T073 [OPS] Chạy preflight thật qua alias UIT theo `ssh_uit.md`, xác minh layout ảnh/label, association/QoS/disk và project root riêng; ghi kết quả quan sát trong `docs/runbooks/uit.md` và `artifacts/preflight/`, không sửa dataset gốc.
- [x] T074 [OPS] Sau preflight T073 và script T023, tạo môi trường Python 3.12, cài dependency, tải đúng revision vào cache riêng, kiểm activation trong Slurm worker và ghi environment snapshot vào `locks/`, `docs/runbooks/uit.md`. Bước này phải xong trước GPU smoke T024. Khi smoke đạt, cập nhật dependency lock và profile từ số đo. Ghi chi phí setup và smoke riêng.
- [x] T075 [OPS] Nộp inventory thật, kiểm kết quả file/label, chia trực tiếp ảnh độc lập theo lớp và khóa inventory/split/slots trong `locks/`, `artifacts/splits/` theo xác nhận người dùng ngày 21/12/2026. Không có job phát hiện/gộp hay mốc duyệt ảnh trùng trước split.
- [x] T076 [OPS] Sau T075 và T083, chạy Stage 1–2 với khóa UI-masked và model lock đã xác minh. Đủ 1.323 source ID Train cho GroundingDINO/SAM, depth và StreetCLIP B2/B3. DINOv3 phủ 39.978 ảnh Train thật của 124 lớp trước khi tính prototype/top-5 confuser. Job audit `482579` xác nhận độ phủ, hash, revision, cấu hình, giá trị hữu hạn, UI exclusion và completion marker. Shared manifest, cờ chung, thống kê B2/B3 và chi phí có tại [runbook kiểm chứng](runbooks/verification.md#kết-quả-kiểm-chứng-t076). Giữ cơ chế selective invalidation theo specs.
- [ ] T077 [OPS] Sau T076 shared manifest và các số đo smoke UIT, gồm classifier full-batch T056, xuất `reports/pilot/budget.csv` cho toàn pilot và từng đợt theo mục 03.2. Ghi candidate và giá trị cụ thể, số ảnh, lượt classifier kể cả baseline, GPU-hours theo profile, dự phòng, trần tổng và tiêu chí dừng. Dựa vào throughput UIT để đề xuất số và danh sách slot pilot, ưu tiên tập con cố định. Báo độ phủ Tail/Medium, lớp đủ điều kiện, A/B/C/D yêu cầu và cờ thận trọng bật/tắt. Khóa chung source/slot/noise seed sau xác nhận. Trình người dùng thống nhất đánh đổi Tail F1, Medium F1, Macro-F1, tỷ lệ hoàn thành kỹ thuật và cost. Chờ xác nhận cả hai nội dung rồi lưu phiên bản đã duyệt trong `locks/pilot/` trước job pilot đầu tiên.
- [ ] T078 [OPS] Kiểm hash kế hoạch đã duyệt, danh sách và trần còn lại trước mỗi job kể cả retry. Dừng theo tiêu chí đã khóa, không tự mở rộng danh sách hoặc chọn candidate. Chạy lần lượt từng nhóm pilot, chốt pool kỹ thuật từng candidate, báo tỷ lệ hoàn thành trước giao và khóa giao rồi chạy classifier cùng seed trên giao, xuất metric/F1/cost tại `reports/pilot/`; nhận lựa chọn người dùng và chuyển baseline đúng hash tới final experiment lock.
- [ ] T079 [OPS] Theo experiment lock, tự submit/follow/resume pools B1/B2/B3/T vào `artifacts/main/`; chốt pool kỹ thuật, trình thiếu budget nếu có và khóa RQ1/RQ2 vào `manifests/main/`; không tự sinh bù hoặc thêm condition-matched train.
- [ ] T080 [OPS] Chạy Stage 4, matched condition/gain diagnostics và 15/18 run CE của bảng chính theo locked manifests. Theo dõi continuation đến complete, chọn best từng run và evaluate Test cuối đúng một evaluation hoàn chỉnh. Lưu trong `runs/`, `reports/main/` và job registry `slurm/`.
- [ ] T087 [OPS, Additional Experiments] Sau khóa B3 RQ1 và các kiểm tra T084–T086, chạy 9 run bổ sung bằng ba seed đã khóa. Acceptance: đối chiếu hai prior LA với manifest thực nhận, pool photometric khớp từng slot B3 RQ1, chọn checkpoint và đánh giá Test theo giao thức chung. Báo bốn F1, paired deltas và chi phí trong bảng bổ sung. Tổng classifier chính thức đạt 24 hoặc 27 lượt, chưa tính benchmark SOTA và pilot.
- [ ] T081 [OPS] Bàn giao code/config/checkpoint/ảnh/kết quả kiểm tra kỹ thuật/manifest/provenance, bảng4F1/6metric/paired deltas và cost-stage/gen-time/peak-VRAM/GPU-hours theo MIG, pilot/main/tổng thực chi tại `reports/`; ghi mọi pending/failed/NA/missing thay vì điền số giả hoặc tuyên bố hoàn tất khi job còn chạy.

## Dependencies và cơ hội thực hiện độc lập

| Package | Phụ thuộc package |
|---|---|
| P01 | Không |
| P02 | P01 |
| P03 | P01, P02 |
| P04 | P03 |
| P05 | P01, P02 |
| P06 | P05 |
| P07 | P04, P06 |
| P08 | P07 |
| P09 | P04, P08 |
| P10 | P06, P09 |
| P11 | P10 |
| P12 | P11 |
| P13 | P07, P12 |
| P14 | P04, P12 |
| P15 | P05, P14 |
| P16 | P12, P13, P15 |
| P17 | P02, P05, P13, P15, P16 |
| P18 | P01–P17 |

Sau P02, P03/P04 và P05/P06 có thể tiến hành độc lập vì file/đầu ra khác nhau. Sau P12, P13 và P14/P15 có thể phát triển độc lập trước hợp tại P16. Registry/CLI/schema có shared files thì giữ sửa tuần tự. Song song job Slurm chỉ khi dependency/artifact lock và giới hạn association cho phép; bảng này không chỉ định spawn subagent.

Đợt bàn giao đầu tiên có ích là P01–P05 với inventory và split ảnh độc lập thật; không gọi đó là toàn bộ code thí nghiệm hoàn tất. Dùng split lock đã xác minh làm đầu vào các stage tiếp theo.

## Truy vết specs → task

| Yêu cầu / nhóm kiểm chứng | Package và task sở hữu |
|---|---|
| Schema/canonical hashes/atomic locks/RNG | P01: T001–T004 |
| DATA-01, DATA-02, inventory ảnh độc lập | P03: T009–T012, vận hành T075 |
| DATA-03–06, split/budget/slots | P04: T013–T016 |
| UIT-01, submit lost response/dry-run | P05: T017–T020 |
| Model/preprocessing/shared artifacts, SCORE-01 | P06/P07: T021–T028 |
| SCORE-02–04, StreetCLIP/controls/caution | P08: T029–T032 |
| SHARED-01, vận hành Stage 1–2 trên train thật | P07/P08 và T076, đối chiếu unique slot sources và toàn Train trước T078 |
| GEN-01–04, mask/route/compose | P09: T033–T036 |
| GEN-05/06, model thật/pad/dtypes | P10: T037–T040 |
| GEN-07, RESUME-01, technical uniqueness | P11: T041–T044 |
| POOL-01/02/03, shared matching | P12: T045–T048 |
| METRIC-01–03, DIAG-01 bổ sung cùng executed condition/global gain | P13: T049–T052; T068 chặn thêm train |
| CLS-01–03 và CLS-05, classifier metric/lịch train và full-batch smoke | P14: T053–T056 |
| RESUME-02/03, TEST-01/02, UIT-02 | P15: T057–T060 |
| PILOT-01, giao slot/tỷ lệ hoàn thành kỹ thuật riêng | P12/P16: T045–T048, T061–T064; T078 |
| PILOT-02, tuần tự nhóm/không Cartesian Product/một seed pilot | P16: T061–T064; T077–T078 |
| LOCK-01, fair ablation/main3seeds | P01/P16/P17: T001–T004, T061–T068 |
| CLS-04, matrix15/18/báo cáo mean/SD/deltas | P17: T065–T068 |
| ADD-01–03, LA, Photometric RandAugment và ma trận chính thức 24–27 | T084–T087 |
| COST-01, COST-02, stage time/gen mean/peak VRAM/GPU-hours | P02: T005–T008; P17: T065–T068; đo mọi package và T073–T081 |
| CLI-01, LOCK-02 | T001–T072 theo bảng CLI và cache từng package trong plan |
| GEN-08, kiểm chứng sớm và tích hợp đầy đủ | T021–T024, T037–T040 |
| PILOT-03, PILOT-04, duyệt ngân sách, tiêu chí và từng lựa chọn | T061–T064, T077–T078 |
| End-to-end, runbooks, bàn giao thật | P18: T069–T072; OPS: T073–T081 |

Tổng cộng **90 task**. T082–T083 bổ sung bước duyệt và khóa dataset UI Masking trước Phase 4. T084–T087 quy định Additional Experiments của Stage 5. T088–T090 xác minh bản cập nhật C2 và vạch đường của Phase 4. Giữ nguyên các ID cũ. Checklist chỉ đánh dấu hoàn tất khi có bằng chứng kiểm thử hoặc artifact thực tế.
