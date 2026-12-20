# GeoPreserve — Tasks

Nguồn: [specs](specs.md) và [plan](plan.md). Trạng thái: chưa triển khai. Mỗi ID là một hành động; P01–P18 trỏ work package cùng tên trong plan. Tất cả path code bên dưới là file dự kiến tạo khi implementation, không phải code đã tồn tại.

## Cách thực hiện và điều kiện đánh dấu

Đọc Global Constraints, interface và tests của package trong plan trước task tương ứng. Với mỗi package: viết test → chạy và xác nhận fail vì thiếu hành vi → implement → chạy lại đến pass. Không coi thiếu Python/pytest, lỗi cú pháp test hoặc GPU tests bị skip là bằng chứng test hành vi đã fail/pass đúng. Các giá trị expected được tính độc lập với implementation.

Khi bắt đầu implementation, xác minh Python 3.12 thật và môi trường dev; nếu `python` chỉ là alias không chạy được, tìm interpreter đã cài hoặc chuẩn bị môi trường phù hợp, báo blocker nếu cần. Các lệnh kiểm tra dưới đây là lệnh dự kiến, chưa được thực thi trong lượt viết tài liệu. Cài dev dependencies vào môi trường riêng sau khi có `pyproject.toml`; package core không cần torch để chạy CLI/help. Không tải trọng số/cài dependency trong lượt viết docs.

Task code chỉ hoàn tất khi file/interface và kiểm tra đạt; task vận hành chỉ hoàn tất khi có job/artifact/status thật. Khi cần người dùng duyệt, ghi blocked cùng đường dẫn gói duyệt, tiếp tục phần code độc lập nếu có. Không tự điền review/selection/budget decision. Sau mỗi package kiểm tra diff/phạm vi; chỉ commit nếu repo đã tồn tại và có quyền Git, không tự tạo repo như điều kiện bắt buộc.

## P01 — Cấu hình, artifact, RNG và CLI

Prerequisite: chưa có. Independent acceptance: artifact không bị nhận nhầm khi ghi dở, cùng input cho cùng fingerprint/seed, CLI core chạy không cần GPU.

- [ ] T001 [P01] Viết tests canonical UTF-8/key order/JSONL LF, NaN, file tạm/marker thiếu, lock overwrite và seed golden vector trong `tests/unit/test_core.py` theo P01.
- [ ] T002 [P01] Chạy `python -m pytest tests/unit/test_core.py -q`; ghi đúng failure thiếu interface/hành vi P01, chưa đánh dấu bước này nếu chỉ thiếu interpreter/pytest.
- [ ] T003 [P01] Tạo `pyproject.toml`, `src/geopreserve/{__init__,cli,config,records,artifacts,randomness}.py` và `configs/base.json`; implement interface P01, schema/datatypes dùng chung, optional GPU extras và scientific defaults đúng kiến trúc.
- [ ] T004 [P01] Chạy lại `tests/unit/test_core.py` và `geopreserve --help`; xác minh pass, không import torch ở core/help và artifact completion marker luôn ghi cuối.

## P02 — Telemetry từ đầu pipeline

Prerequisite: T004. Independent acceptance: mỗi attempt có time/status/VRAM record đúng kể cả thất bại và thiếu telemetry.

- [ ] T005 [P02] Viết fake clock/DeviceProbe tests GPU synchronization, exception, parent/child event, load/I/O missing, CPU not-applicable, peak max trong `tests/unit/test_telemetry.py`.
- [ ] T006 [P02] Chạy `python -m pytest tests/unit/test_telemetry.py -q`; xác nhận fail do chưa có telemetry API/hành vi theo P02.
- [ ] T007 [P02] Implement `measure_stage`, `CostRecorder` và cost schema trong `src/geopreserve/telemetry.py`, `src/geopreserve/records.py`; ghi phase/stage/method/candidate/job/attempt/input hashes và allocated/reserved VRAM có missing reason.
- [ ] T008 [P02] Chạy lại `tests/unit/test_telemetry.py`; xác minh synchronize quanh GPU compute, failure event không mất, peaks 2/3 GiB gộp max3, không tự thay NA bằng 0.

## P03 — Inventory và near-duplicate đề xuất/chờ xác nhận

Prerequisite: T008. Independent acceptance: xuất gợi ý và UI thật, không tự union một cạnh pending/reject.

- [ ] T009 [P03] Viết fixtures EXIF/RGB, Unicode/space paths, symlink thoát root, ảnh lỗi/label conflict, DCT/Hamming candidates và A–B confirm/B–C pending/reject trong `tests/unit/test_inventory.py`, `tests/unit/test_near_duplicates.py`, `tests/integration/test_near_review.py`.
- [ ] T010 [P03] Chạy `python -m pytest tests/unit/test_inventory.py tests/unit/test_near_duplicates.py tests/integration/test_near_review.py -q`; xác nhận fail theo các interface P03.
- [ ] T011 [P03] Tạo `src/geopreserve/data/{inventory,near_duplicates,duplicates}.py`, `src/geopreserve/review/near.py`; implement inventory labels khai báo rõ, pHash64/BK-tree hoặc block search, score/config candidate provenance, UI HTML ảnh gốc/cặp/nhóm/cạnh, import quyết định/review_complete và union chỉ exact+confirmed.
- [ ] T012 [P03] Chạy lại `python -m pytest tests/unit/test_inventory.py tests/unit/test_near_duplicates.py tests/integration/test_near_review.py -q`; xác minh inventory/candidate hash cũ bị từ chối, pending mặc định, group edit/pair decision không kéo thành viên chưa xác nhận, cross-label conflict báo rõ và HTML escape đúng.

## P04 — Split lock, ngân sách và slot chung

Prerequisite: T012. Independent acceptance: nhóm không giao split, ngân sách và condition/noise plan đúng và tái lập.

- [ ] T013 [P04] Viết cases m=1/2/3/14/15, group nhiều ảnh, exact/confirmed leakage và budget0/4/44/16/0, q/r medium, 4 mã tail trong `tests/unit/test_split_slots.py`.
- [ ] T014 [P04] Chạy `python -m pytest tests/unit/test_split_slots.py -q`; xác nhận thiếu split/slot interfaces theo P04.
- [ ] T015 [P04] Implement `make_split/build_slots/lock_split` trong `src/geopreserve/data/{split,slots}.py`; một RNG CPython3.12 seed42, label IDs/ngân sách tính từ manifest, chặn near review chưa complete, schema lock có candidate/review hashes.
- [ ] T016 [P04] Chạy lại `tests/unit/test_split_slots.py`; so golden manifest lặp lại/shard đảo thứ tự, no ID/hash/group leakage và N_c khác n_c/number of groups đúng spec.

## P05 — Preflight, Slurm và submit registry

Prerequisite: T008; có thể làm độc lập P03/P04 sau nền tảng, không có nghĩa được tự spawn agent. Independent acceptance: dry-run hợp lệ và không submit trùng khi mất response.

- [ ] T017 [P05] Viết fake scheduler/registry tests time>72h/QoS, GRES validation, args có space, duplicate token, accepted-job/response-lost và accounting tạm thiếu trong `tests/unit/test_slurm.py`.
- [ ] T018 [P05] Chạy `python -m pytest tests/unit/test_slurm.py -q`; xác nhận fail trước implementation.
- [ ] T019 [P05] Implement `src/geopreserve/uit/{preflight,registry,slurm,worker}.py`, `scripts/uit_preflight.sh`, `configs/uit.json`; SQLite transaction/token idempotency, safe subprocess, dependency/log/resource records và allocation IDs không lẫn job step.
- [ ] T020 [P05] Chạy lại `tests/unit/test_slurm.py` và CLI `submit --dry-run`; xác minh chưa gọi scheduler trong dry-run, unknown accounting không là success, lost response chỉ nhận lại cùng job, không submit lần hai.

## P06 — Model registry, preprocessing và setup UIT

Prerequisite: T020. Independent acceptance: các processor đúng fit/padding/normalize và từng model thật load đúng revision trên GPU.

- [ ] T021 [P06] Viết preprocessing/letterbox tests trong `tests/unit/test_preprocess.py` và explicit GPU load checks trong `tests/gpu/test_model_load.py`; GPU không có phải báo skip/block, không pass giả.
- [ ] T022 [P06] Chạy `python -m pytest tests/unit/test_preprocess.py -q` trước implementation; kiểm tra GPU-test configuration từ chối tuyên bố smoke đã pass khi chưa có log/device record.
- [ ] T023 [P06] Implement `src/geopreserve/models/{registry,preprocess}.py` và `scripts/uit_setup.sh`; khi được giao triển khai, đọc nguồn chính thức để chọn version, pin model revisions/caches và ghi metadata môi trường; không thay model nếu quyền truy cập/API bị chặn.
- [ ] T024 [P06] Chạy `tests/unit/test_preprocess.py`, submit `tests/gpu/test_model_load.py` trên UIT sau preflight; lưu actual environment export/checksums/job IDs trong `docs/runbooks/uit.md`, chỉ khóa dependency sau load/inference thật.

## P07 — Segmentation, depth và prototype train

Prerequisite: T016/T024. Independent acceptance: model adapter đúng masks/depth/embedding và artifact dùng chung có lineage/cost rõ.

- [ ] T025 [P07] Viết tests T1 empty→box/dilation, non-T1 empty giữ thận trọng, normalized prototype/top5/tie/weak confuser trong `tests/unit/test_shared_artifacts.py`; chuẩn bị real inference checks trong `tests/gpu/test_shared_models.py`.
- [ ] T026 [P07] Chạy `python -m pytest tests/unit/test_shared_artifacts.py -q`; xác nhận fail theo P07.
- [ ] T027 [P07] Implement `src/geopreserve/models/{segmentation,depth,embedding}.py`; detector/SAM theo prompts/thresholds gốc, depth theo original coordinates, DINO chỉ train thật gồm head/singleton, prototypes và confusers từ shard merge đúng thứ tự; đo cost qua P02.
- [ ] T028 [P07] Chạy lại unit và GPU smoke P07 ở hai kích thước nguồn; lưu masks/shapes/normalization/VRAM/runtime trong `docs/runbooks/verification.md`, kiểm tra cache hit không nhân lại compute shared artifacts.

## P08 — Region evidence B2/B3 và cờ chung

Prerequisite: T028. Independent acceptance: mọi vùng và đối chứng có score/threshold/reason, NaN là lỗi.

- [ ] T029 [P08] Viết tests I3=0,032; u=0,5/1/>1; Q90 tuyến tính; <4 controls/vùng nhỏ; full-frame không có vị trí; blur-from-original và common flags trong `tests/unit/test_evidence.py`, GPU score check trong `tests/gpu/test_streetclip.py`.
- [ ] T030 [P08] Chạy `python -m pytest tests/unit/test_evidence.py -q`; xác nhận fail interface và boundaries trước implementation.
- [ ] T031 [P08] Implement `src/geopreserve/models/streetclip.py`, `src/geopreserve/evidence/{regions,controls,scoring}.py`; đủ124 cosine prompts, target truth giữ nguyên, lưới3×3/vùng cấm, controls chung B2/B3, seed offsets và cờ thận trọng/uninformative theo specs.
- [ ] T032 [P08] Chạy lại unit và GPU StreetCLIP check; xác minh NaN/inference fail không trở thành weak evidence/fallback và artifact ghi đầy đủ đối chứng/mask/cosine trước-sau trong `docs/runbooks/verification.md`.

## P09 — Mask K/L/R, route và ghép pixel

Prerequisite: T016/T032. Independent acceptance: mask permission đúng và Keep pixel-error bằng 0 sau PNG.

- [ ] T033 [P09] Viết overlap/unknown/T1/B1 common flags tests, E/latent/sáng D/cảnh có mái, fallback gain vòng riêng và RGB-linear/Light-only/feather tests trong `tests/unit/test_generation_policy.py`, `tests/unit/test_composite.py`.
- [ ] T034 [P09] Chạy `python -m pytest tests/unit/test_generation_policy.py tests/unit/test_composite.py -q`; xác nhận fail theo interface P09.
- [ ] T035 [P09] Implement `src/geopreserve/generation/{policy,routing,color,composite}.py`; min permissions, route trước sinh theo tính khả thi, RGB-linear gain và local h_i chặn0,80–1,20, paste lại byte K cuối; ghi actual executed condition/global gain ở Route schema.
- [ ] T036 [P09] Chạy lại `python -m pytest tests/unit/test_generation_policy.py tests/unit/test_composite.py -q`; roundtrip PNG xác minh K exact b_a, tiny/empty/border mask hữu hạn, fallback không tuyên bố thời tiết và không đổi gain/condition sau đánh giá ảnh.

## P10 — Diffusion ở kích thước gốc

Prerequisite: T024/T036. Independent acceptance: inpaint9 + ControlNet4 chạy thật, đúng padding/steps/precision.

- [ ] T037 [P10] Viết shape/pad/edit0-keep1/token≤77/active steps30-32-35-40 checks trong `tests/unit/test_diffusion_inputs.py` và real pipeline checks trong `tests/gpu/test_diffusion.py`.
- [ ] T038 [P10] Chạy `python -m pytest tests/unit/test_diffusion_inputs.py -q` trước adapter; xác nhận assertion shape/scheduler có thể bắt resize/truncate sai, không chỉ dùng mock trả shape mong muốn.
- [ ] T039 [P10] Implement `src/geopreserve/models/diffusion.py`; VAE/reference/masked image path đúng, FloatRGB sRGB [0,1], metadata resolved scheduler/steps, FP16/FP32 đúng spec, original-size pad/crop; dùng telemetry/model revision P02/P06.
- [ ] T040 [P10] Chạy unit và GPU smoke ở1536×662/1030×703; lưu model tensor-channel/dtype, ảnh gốc-size, peak allocated/reserved VRAM và time trong `docs/runbooks/verification.md`; nếu không vừa VRAM chọn profile khác hoặc báo blocker, không resize.

## P11 — Runner, kiểm tra kỹ thuật và resume generation

Prerequisite: T040. Independent acceptance: chạy lại idempotent theo source/config/noise, shard order không quyết định unique output.

- [ ] T041 [P11] Viết crash-after-PNG-before-marker, stale source/config, retry-seed stable, shard-order và T-gain-B3/no-diffusion tests trong `tests/unit/test_technical_checks.py`, `tests/integration/test_generation_resume.py`.
- [ ] T042 [P11] Chạy `python -m pytest tests/unit/test_technical_checks.py tests/integration/test_generation_resume.py -q`; xác nhận fail theo P11.
- [ ] T043 [P11] Implement `src/geopreserve/generation/runner.py`; shards riêng, atomic completion, attempts/errors, T theo B3 route/gain, technical validate và global duplicate resolution theo class/slot; cost mọi attempt và output trước review.
- [ ] T044 [P11] Chạy lại `python -m pytest tests/unit/test_technical_checks.py tests/integration/test_generation_resume.py -q`; đối chiếu pool unique khi đảo shard completion, PNG/hashes/labels/dimensions, fallback reason và cost lineage; không tạo accepted manifest khi chưa có review.

## P12 — Review, matching helper và manifest RQ

Prerequisite: T044. Independent acceptance: full blind-review roundtrip, giao slot đúng và pool lock chặn pending/budget chưa quyết định.

- [ ] T045 [P12] Viết review stale/hash/ID lạ/HTML escaping, reuse same source-output decision, pending/budget lock, `{a,b}`∩`{b,c}`=`{b}` theo class/source/slot trong `tests/unit/test_review_pools.py`, `tests/integration/test_review_roundtrip.py`.
- [ ] T046 [P12] Chạy `python -m pytest tests/unit/test_review_pools.py tests/integration/test_review_roundtrip.py -q`; xác nhận fail trước implementation.
- [ ] T047 [P12] Implement `src/geopreserve/review/{images,decisions,matching,pools}.py`; HTML pagination/original PNG+CSV/JSONL, blind sidecar ngoài bundle, generic intersect_slots dùng cho cả pilot và RQ2, budget reports, RQ1/RQ2 immutable locks và full real-train manifests.
- [ ] T048 [P12] Chạy lại `python -m pytest tests/unit/test_review_pools.py tests/integration/test_review_roundtrip.py -q`; kiểm tra cùng số lượng nhưng khác slot không được ghép giả, duplicate/missing keys fail, lớp mất slot báo rõ, rejected giữ file/lý do và không sinh bù; human review giả chỉ nằm trong test fixtures.

## P13 — Image metrics và condition/gain diagnostics

Prerequisite: T028/T048. Independent acceptance: Stage4 read-only, matched diagnostics có coverage và không thêm training.

- [ ] T049 [P13] Viết LPIPS pair count3ảnh→3cặp, per-source/class mean, NA/depth/K/reference tests trong `tests/unit/test_image_metrics.py`; gain/condition matching/cặp/giao3/route-not-filter/coverage trong `tests/unit/test_diagnostics.py`; real model check trong `tests/gpu/test_image_metrics.py`.
- [ ] T050 [P13] Chạy `python -m pytest tests/unit/test_image_metrics.py tests/unit/test_diagnostics.py -q`; xác nhận fail trước implementation.
- [ ] T051 [P13] Implement `src/geopreserve/metrics/{image,pairs,aggregate,diagnostics}.py`; sáu metric theo specs, pair-shard resume, full technical-mask diagnostics và subset cùng executed condition+global gain cho3cặp/giao3, metric ảnh chỉ trên accepted intersection sau lock; giữ lineage/route/coverage/exclusion reasons.
- [ ] T052 [P13] Chạy lại unit/GPU tests; hash pool trước-sau không đổi, missing gain không được match, requested condition không thay executed, diagnostic không gọi train/generate; xuất kiểm chứng vào `docs/runbooks/verification.md`.

## P14 — Classifier, sampler, F1 và LR

Prerequisite: T016/T048. Independent acceptance: train configuration/schedule và124-class support-aware F1 đúng.

- [ ] T053 [P14] Viết confusion124/support/unsupported prediction/group NA/mean semantics trong `tests/unit/test_classification.py`; seed/head init/order/N129-batch128/warmup-cosine trong `tests/unit/test_sampler_schedule.py`.
- [ ] T054 [P14] Chạy `python -m pytest tests/unit/test_classification.py tests/unit/test_sampler_schedule.py -q`; xác nhận fail theo P14.
- [ ] T055 [P14] Implement `src/geopreserve/metrics/classification.py`, `src/geopreserve/training/{dataset,sampler,schedule,engine}.py`; EfficientNet-B0 V1/20epoch/batch128/FP32/CE/AdamW/loader theo specs, ba seed chính thức tạo một lần, head RNG riêng và checkpoint validation-Macro unrounded/tie sớm.
- [ ] T056 [P14] Chạy lại tests và classifier GPU fixture smoke; xác minh không online augmentation/weighted sampler/AMP/TF32, last batch giữ và source metadata/hash đúng; fixture F1 không được đưa vào bảng kết quả thật trong `docs/runbooks/verification.md`.

## P15 — Resume classifier và Test cuối

Prerequisite: T020/T056. Independent acceptance: interrupted/continuous state tương đương cùng môi trường và Test chỉ final-main.

- [ ] T057 [P15] Viết interruption-after-update, RNG/sampler/next-batch/LR/model tensors, corrupted latest/best independence/stale hash và Test idempotency/pilot rejection trong `tests/integration/test_training_resume.py`, `tests/unit/test_final_evaluation.py`.
- [ ] T058 [P15] Chạy `python -m pytest tests/integration/test_training_resume.py tests/unit/test_final_evaluation.py -q`; xác nhận fail theo P15.
- [ ] T059 [P15] Implement `src/geopreserve/training/{checkpoint,evaluate}.py`; cập nhật `training/engine.py`, `uit/worker.py` để checkpoint định kỳ và signal/deadline clean-stop sau optimizer+scheduler, restore đầy đủ/bỏ prefetch, same-run continuation, final evaluation key/partial recovery.
- [ ] T060 [P15] Chạy lại tests và GPU interrupted-vs-continuous; so batch order/LR/checkpoint/RNG trong `docs/runbooks/verification.md`, xác minh chưa-complete/pilot không evaluate Test và failed attempts vẫn ghi cost.

## P16 — Pilot tuần tự và config lock chung

Prerequisite: T048/T052/T060. Independent acceptance: candidate so trên giao riêng từng đợt, một seed chung, chỉ một nhóm thay đổi và không reuse F1 sai manifest.

- [ ] T061 [P16] Viết cases same-count/different-slots, empty/lost group intersection, candidate approval trước giao, fixed pilot seed, group sequential/baseline update và stale baseline-run reuse trong `tests/unit/test_pilot.py`, `tests/integration/test_pilot_rounds.py`.
- [ ] T062 [P16] Chạy `python -m pytest tests/unit/test_pilot.py tests/integration/test_pilot_rounds.py -q`; xác nhận fail theo P16.
- [ ] T063 [P16] Implement `src/geopreserve/experiments/{pilot,locks}.py`; round/baseline/candidate manifest, generic matching P12, comparison lock trước train, approval denominators và requested/kept/matched counts, evidence→feasibility→diffusion schedule không Cartesian Product, user selection mỗi đợt và experiment lock chung ablation.
- [ ] T064 [P16] Chạy lại `python -m pytest tests/unit/test_pilot.py tests/integration/test_pilot_rounds.py -q`; baseline đổi matched-manifest phải train lại trong pilot nếu không có run cùng hash/config/seed, không so F1 trực tiếp khác đợt; pilot1seed/main3seed, Tail/Medium candidate preference không đổi checkpoint-Macro, không sử dụng Test.

## P17 — Matrix, báo cáo paper và computational cost

Prerequisite: T008/T020/T052/T060/T064. Independent acceptance: matrix15/18 giữ nguyên và chi phí không thiếu/đếm đôi ẩn.

- [ ] T065 [P17] Viết matrix15/18/no-extra-diagnostic-train/sample-SD/paired-delta tests trong `tests/unit/test_matrix_reporting.py`; allocations1800+3600s=1,5device-hours, steps/parent-child/retry/shared/missing/MIG grouping/generation denominators trong `tests/unit/test_cost_accounting.py`.
- [ ] T066 [P17] Chạy `python -m pytest tests/unit/test_matrix_reporting.py tests/unit/test_cost_accounting.py -q`; xác nhận fail theo P17.
- [ ] T067 [P17] Implement `src/geopreserve/experiments/{matrix,report,cost}.py`; per-stage wall/elapsed/load/queue/review, generation mean diffusion/fallback trước review, peak max allocated/reserved, allocation-only GPU-hours incl retries và MIG profile groups, shared charged once, phase smoke/pilot/main tách và tổng thực chi; xuất CSV/JSON/HTML paper tables có provenance.
- [ ] T068 [P17] Chạy lại `python -m pytest tests/unit/test_matrix_reporting.py tests/unit/test_cost_accounting.py -q`; missing accounting ghi known subtotal+missing không là full total, CPU N/A, main/pilot/cost không trộn units hoặc nhân shared theo seed; diagnostic subset không thay pool/train matrix.

## P18 — CLI tích hợp và xác minh toàn tuyến

Prerequisite: T004–T068 theo package dependencies. Independent acceptance: workflow chạy được từ CLI, human gates đúng và mọi số đo có artifact/job thật.

- [ ] T069 [P18] Viết CLI workflow fixture trong `tests/integration/test_cli_workflow.py`, real GPU subset trong `tests/gpu/test_end_to_end.py`; test sai source split/hash/schema fail trước compute và human gate không có decision thì không submit nhánh phụ thuộc.
- [ ] T070 [P18] Chạy `python -m pytest tests/integration/test_cli_workflow.py -q`; xác nhận fail do các command chưa wired hoặc thiếu contract, không coi skip GPU là đạt end-to-end.
- [ ] T071 [P18] Wire toàn bộ command theo P18 vào `src/geopreserve/cli.py`, tạo `scripts/uit_worker.sh` và cập nhật `uit/{worker,slurm}.py`; đảm bảo shard/run/resume/dry-run, signal statuses và cost-report dùng chung implementation.
- [ ] T072 [P18] Chạy `python -m pytest tests/unit tests/integration -q`, rồi GPU end-to-end+resume trên UIT sau preflight; ghi lệnh/log/job IDs và limitations thật vào `docs/runbooks/{uit,experiments,verification}.md`, không đánh dấu hoàn tất nếu test liên quan còn fail/block.

## Vận hành dữ liệu thật sau khi được giao triển khai

Prerequisite: code cần thiết đã kiểm chứng; không thực hiện trong lượt viết docs. Các task dưới đây là đầu ra vận hành, không thêm RQ/experiment. Có thể chạy inventory sớm khi P03/P05 đủ, trong khi tiếp tục code độc lập.

- [ ] T073 [OPS] Chạy preflight thật qua alias UIT theo `ssh_uit.md`, xác minh layout ảnh/label, association/QoS/disk và project root riêng; ghi kết quả quan sát trong `docs/runbooks/uit.md` và `artifacts/preflight/`, không sửa dataset gốc.
- [ ] T074 [OPS] Tạo môi trường/cache riêng, load/smoke model và đo hardware/time/VRAM, pin dependency/model revisions sau pass; ghi actual environment lock và profile đã đo trong `locks/`, `docs/runbooks/uit.md`; giữ artifact smoke tách khỏi pilot/main.
- [ ] T075 [OPS] Nộp inventory+near-proposal job thật, xuất `reviews/near/` cho người dùng xác nhận; import đúng revision/candidate set, xử lý label conflicts theo quyết định người dùng rồi khóa inventory/groups/split/slots trong `locks/`, `artifacts/splits/`.
- [ ] T076 [OPS] Chạy shared artifacts train-only vào `artifacts/shared/`; lập pilot schedule/round đầu và candidate list hữu hạn với values/nguồn/seed/budget cụ thể trong `locks/pilot/`, khóa trước khi sinh ảnh và không tự mở rộng Cartesian Product.
- [ ] T077 [OPS] Chạy lần lượt từng nhóm pilot, xuất ảnh tại `reviews/pilot/` chờ người dùng duyệt toàn đợt; khóa giao/approval reports rồi chạy classifier cùng seed trên giao, xuất metric/F1/cost tại `reports/pilot/`; nhận lựa chọn người dùng và chuyển baseline đúng hash tới final experiment lock.
- [ ] T078 [OPS] Theo experiment lock, tự submit/follow/resume pools B1/B2/B3/T vào `artifacts/main/`; xuất `reviews/main/`, import người dùng duyệt, trình thiếu budget nếu có và khóa RQ1/RQ2 vào `manifests/main/`; không tự sinh bù hoặc thêm condition-matched train.
- [ ] T079 [OPS] Chạy Stage4, matched condition/gain diagnostics và matrix15/18 chính thức ba seed theo locked manifests; theo dõi continuation đến complete, chọn best từng run và evaluate Test cuối đúng một evaluation hoàn chỉnh; lưu trong `runs/`, `reports/main/` và job registry `slurm/`.
- [ ] T080 [OPS] Bàn giao code/config/checkpoint/ảnh/review/manifest/provenance, bảng4F1/6metric/paired deltas và cost-stage/gen-time/peak-VRAM/GPU-hours theo MIG, pilot/main/tổng thực chi tại `reports/`; ghi mọi pending/failed/NA/missing thay vì điền số giả hoặc tuyên bố hoàn tất khi job còn chạy.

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

Đợt bàn giao đầu tiên có ích là P01–P05 với inventory/candidate và UI near-review thật; không gọi đó là toàn bộ code thí nghiệm hoàn tất. Người dùng chưa xác nhận gần trùng chỉ chặn compute phụ thuộc split thật, không chặn viết/kiểm thử các module bằng fixture.

## Truy vết specs → task

| Yêu cầu / nhóm kiểm chứng | Package và task sở hữu |
|---|---|
| Schema/canonical hashes/atomic locks/RNG | P01: T001–T004 |
| DATA-01, DATA-02, DATA-07, đề xuất near-duplicate và manual-only grouping | P03: T009–T012; vận hành T075 |
| DATA-03–06, split/budget/slots | P04: T013–T016 |
| UIT-01, submit lost response/dry-run | P05: T017–T020 |
| Model/preprocessing/shared artifacts, SCORE-01 | P06/P07: T021–T028 |
| SCORE-02–04, StreetCLIP/controls/caution | P08: T029–T032 |
| GEN-01–04, mask/route/compose | P09: T033–T036 |
| GEN-05/06, model thật/pad/dtypes | P10: T037–T040 |
| GEN-07, RESUME-01, technical uniqueness | P11: T041–T044 |
| REVIEW-01/02, POOL-01, shared matching | P12: T045–T048 |
| METRIC-01–03, DIAG-01 bổ sung cùng executed condition/global gain | P13: T049–T052; T068 chặn thêm train |
| CLS-01–03, classifier metric/lịch train | P14: T053–T056 |
| RESUME-02/03, TEST-01/02, UIT-02 | P15: T057–T060 |
| PILOT-01, giao slot/tỷ lệ duyệt riêng | P12/P16: T045–T048, T061–T064; T077 |
| PILOT-02, tuần tự nhóm/không Cartesian Product/một seed pilot | P16: T061–T064; T076–T077 |
| LOCK-01, fair ablation/main3seeds | P01/P16/P17: T001–T004, T061–T068 |
| CLS-04, matrix15/18/báo cáo mean/SD/deltas | P17: T065–T068 |
| COST-01, COST-02, stage time/gen mean/peak VRAM/GPU-hours | P02: T005–T008; P17: T065–T068; đo mọi package và T073–T080 |
| End-to-end, runbooks, bàn giao thật | P18: T069–T072; OPS: T073–T080 |

Tổng cộng **80 task**: 18 package × 4 bước =72 task code/verification, cộng8 task vận hành thật. Chưa task nào được đánh dấu hoàn tất chỉ từ việc viết các tài liệu này.
