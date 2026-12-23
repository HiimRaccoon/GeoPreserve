# GeoCERA Implementation Plan

> **For agentic workers:** Khi được giao triển khai, dùng skill `executing-plans` để thực hiện trực tiếp theo [tasks](tasks.md). Chỉ dùng `subagent-driven-development` nếu người dùng chọn delegation hoặc một chỉ dẫn áp dụng yêu cầu. Các checkbox trong tasks theo dõi công việc; tài liệu này không xác nhận code hoặc job đã chạy.

**Goal:** Xây code Stage 0–5 và vận hành toàn bộ thí nghiệm GeoCERA trên UIT, với pilot công bằng về ngân sách, xác nhận thủ công và báo cáo tái lập dùng cho paper.

**Architecture:** Python package với CLI theo stage và artifact schema/hash/lock bất biến. Thuật toán, model adapters, pool locks, telemetry và Slurm có interface riêng; dữ liệu liên kết bằng ID/hash thay vì trạng thái ẩn. Các phân tích bổ sung chỉ đọc artifact, giữ nguyên RQ1/RQ2 và ma trận experiment.

**Tech Stack:** Python 3.12, NumPy/Pillow/SciPy, PyTorch/torchvision, Transformers, Diffusers, SAM 2, LPIPS, pytest; stdlib `argparse`, JSON/JSONL/CSV, SQLite cho job registry. Phiên bản GPU/dependency/model revision chỉ khóa sau kiểm tra tương thích thực tế; đây chưa phải môi trường đã xác minh.

**Spec:** [docs/specs.md](specs.md), kèm [kiến trúc gốc](../GeoCERA_Architecture_Pipeline_VI.md) và hướng dẫn UIT trong `ssh_uit.md` (chỉ lưu local, không đưa lên GitHub). Specs là nguồn yêu cầu; plan quyết định file/interface và tasks là thứ tự thực hiện.

## Global Constraints

- Chỉ cập nhật tài liệu trong lượt Architecture Revision hiện tại; chưa sửa `configs/base.json`, source code, tests, locks, artifacts hoặc báo cáo các Round trước, và chưa nộp job mới.
- Giữ nguyên tên phương pháp, RQ1/RQ2 và bảng chính Real Only/T/B1/B2/B3 dùng CE với 15 hoặc 18 lượt classifier. Kiến trúc Stage 3 hiện hành tiếp nhận **R4.2 — Bounded Adaptive Strength** làm baseline khởi đầu cho official pilot (B1/B2/B3 dùng chung backbone Stage 3 mới; G0 được giữ để truy vết lịch sử và khả năng tái lập). Additional Experiments của Stage 5 thêm 9 lượt, tổng 24 hoặc 27 lượt chính thức, chưa tính benchmark SOTA và pilot. Không thêm experiment để đo diagnostics/cost.
- Dataset gốc chỉ đọc. Người dùng xác nhận ngày 21/12/2026 rằng mỗi ảnh độc lập, không có ảnh trùng. Chia trực tiếp theo ảnh, bỏ phát hiện, gộp nhóm và duyệt gần trùng trước split.
- 124 nhãn; split theo ảnh bằng một RNG CPython 3.12 seed 42. Singleton gốc không augmentation; budget/slot theo specs.
- Model augmentation/prototype chỉ dùng train; pilot dùng Validation, không mở Test. Các tham số chính thức khóa chung ablation.
- Pilot lần lượt nhóm bằng chứng → tính khả thi/diện tích → diffusion/generation (baseline khởi đầu là kiến trúc R4.2 đã tích hợp và xác minh vào core, không mặc định G0); candidate list hữu hạn từng đợt, không Cartesian Product. Một classifier seed cố định được dùng chung pilot, ba seed cho chính thức.
- Classifier candidate cùng đợt dùng giao slot hợp lệ kỹ thuật và toàn train thật. Tỷ lệ hoàn thành kỹ thuật của từng candidate lấy trước giao; baseline sang đợt mới phải có run đúng giao mới.
- Người dùng chọn candidate và quyết định khi ngân sách chính thức thiếu. Pool nhận đầu ra hợp lệ và duy nhất. Slot thiếu được báo cáo, không tự sinh bù.
- Diffusion giữ độ phân giải nguồn, PNG lossless, Keep bằng byte b_a sau gain (`Keep pixel error == 0`), byte UI bất biến. Giữ precision/batch/scheduler của specs; OOM không cho phép âm thầm giảm batch/resize/đổi model. Giữ khả năng tái lập cấu hình G0 legacy bên cạnh R4.2.
- Stage 4 chỉ đọc pool lock; so condition/gain là tập mô tả bổ sung, không thay pool chính hoặc train thêm classifier.
- Checkpoint theo Validation Macro-F1 chưa làm tròn, hòa chọn epoch sớm; không đổi sang Tail/Medium để chọn checkpoint pilot.
- Slurm ≤72 giờ/job và ≤giới hạn QoS; continuation giữ trạng thái model/optimizer/scheduler/RNG/sampler.
- Runtime ghi cost từ đầu: phase/stage/attempt, time, peak VRAM, device/profile và accounting. MIG-device-hours theo profile, không quy đổi ngầm sang full-GPU-hours.
- Commit khi có quyền ghi repo Git; việc khởi tạo repo và push tài liệu được thực hiện theo yêu cầu riêng của người dùng, không thuộc task implementation thí nghiệm.

## Review Focus

1. Hai pool cùng tổng số ảnh nhưng khác slot/lớp: phải lấy giao class/source/slot, không ghép theo số lượng hoặc hash ảnh; giao rỗng chặn classifier (P12/P16).
2. Candidate thắng đợt trước nhưng giao đợt sau thay đổi: không tái sử dụng F1 cũ hoặc sửa các nhóm đã khóa ngầm (P16).
3. Mỗi ảnh phải được giữ thành một đơn vị split độc lập. ID lặp hoặc nhãn không hợp lệ bị báo lỗi và không làm mất ảnh trong inventory (P03/P04).
4. Job đã được scheduler nhận nhưng response bị mất, hoặc `.batch`/`.extern` có accounting riêng: không submit đôi hoặc cộng GPU-hours hai lần; retry thật vẫn phải tính chi phí (P05/P17).
5. Cùng requested condition nhưng khác executed condition/gain: loại khỏi matched diagnostic, không loại khỏi pool chính; gain thiếu không được suy đoán; peak VRAM thiếu không phải 0 (P13/P02).

## Cấu trúc code dự kiến

```text
pyproject.toml
configs/base.json                 # Scientific defaults từ kiến trúc
configs/uit.json                  # Paths/resource requests, không chứa key/secret
src/geocera/
  cli.py, config.py, records.py, artifacts.py, randomness.py
  telemetry.py
  data/inventory.py, split.py, slots.py
  models/registry.py, preprocess.py, segmentation.py, depth.py
  models/embedding.py, streetclip.py, diffusion.py
  evidence/regions.py, controls.py, scoring.py
  generation/policy.py, strength.py, routing.py, color.py, composite.py, runner.py
  experimental/round3.py, round4.py   # Experimental refinement đã hoàn tất (chỉ đọc để đối chiếu parity)
  experiments/matching.py, pools.py
  metrics/image.py, pairs.py, aggregate.py, diagnostics.py, classification.py
  training/dataset.py, sampler.py, schedule.py, checkpoint.py, engine.py, evaluate.py
  experiments/pilot.py, locks.py, matrix.py, report.py, cost.py
  uit/preflight.py, registry.py, slurm.py, worker.py
scripts/uit_preflight.sh, uit_setup.sh, uit_worker.sh
tests/unit/, integration/, gpu/
docs/runbooks/                     # Chỉ tạo khi triển khai, ghi lệnh và bằng chứng thật
```

Các thư mục Python có `__init__.py`. CLI entry point `geocera = geocera.cli:main`; core/help chạy được khi chưa cài GPU extras. Cấu hình runtime đọc JSON có schema; tensor cache dùng NPZ không pickle tùy ý, mask lossless. Ranh giới module dưới đây là hợp đồng cho các task.

## Interfaces và kiểu dữ liệu chung

`records.py` định nghĩa dataclass/schema serializable; `Path` là `pathlib.Path`, `RGB` là NumPy uint8 H×W×3, `Mask` là bool H×W, `FloatRGB` là float32 sRGB [0,1], `Confusion` là int64 124×124. Nội bộ ghép đổi sang linear RGB tường minh. Mỗi result dưới đây có schema version và danh sách record/artifact có kiểu, không chỉ dictionary tự do.

| Kiểu | Ý nghĩa |
|---|---|
| `Config`, `ArtifactRef`, `RunContext`, `Shard` | Scientific config đầy đủ; path/hash/type; phase/config/model/input refs/output root; index/count |
| `Inventory` | Inventory, label map, lỗi kiểm kê và xác nhận dataset độc lập |
| `SplitBundle`, `SlotPlan` | Split+class summary+lock refs; slot/source/condition/noise plan |
| `ModelRegistry`, `Segmentation`, `DepthMap`, `PrototypeTable`, `SourceEvidence` | Model revisions/cache; vùng ngữ nghĩa; depth+validity; class prototypes/confusers; B2/B3 scores+flags |
| `PermissionMasks`, `StrengthMap`, `Route`, `Proposal`, `TechnicalPool` | K/L/R+Li; raw/smoothed FP32 strength map + latent steps; requested/executed/gain/route; FloatRGB+inference metadata+proposal key; valid/error/duplicate outputs |
| `TechnicalPool`, `MatchedSlots`, `PoolLocks` | Kết quả kỹ thuật và hash; class/source/slot keys và coverage; augmentation/train manifests RQ1/RQ2 |
| `TrainSpec`, `TrainResult`, `TrainState`, `CheckpointRef`, `EvaluationRef` | Run config/manifests/seed; status/best; đầy đủ state resume; checkpoint hashes; final-Test record |
| `PilotRound`, `PilotSelection`, `ExperimentLock`, `CostEvent`, `ReportRef` | Candidate/group/baseline; lựa chọn người dùng; final config/seed/manifest refs; measured usage; file báo cáo+provenance |

## Tích hợp CLI và kiểm tra cache theo package

Đăng ký lệnh trong `src/geocera/cli.py` tại package sở hữu. P09–P11 mở rộng dần cùng lệnh generate từ lập route đến ghi pool. Kiểm thử qua entry point trong `tests/integration/test_cli_packages.py` với đầu vào hợp lệ và lỗi, kiểm mã thoát, artifact và tác dụng phụ. Với P02 và P06, kiểm chức năng qua lệnh hiện có. Mỗi package bổ sung ca kiểm thử trong file test của mình theo ma trận mục 02.4 của [specs](specs.md). Dùng bộ đếm lời gọi để phát hiện tính lại thừa và đọc cache cũ.

| Package | CLI cần kiểm | Ca kiểm tra khi thay một đầu vào |
|---|---|---|
| P01 | --help và nạp cấu hình | Đổi schema hoặc checksum làm mất hiệu lực artifact, đổi đường dẫn log vẫn dùng lại |
| P02 | Đo telemetry qua CLI nền | Không dùng lại event của attempt cũ, không làm đổi hash khoa học |
| P03 | inventory | Pixel, nhãn hoặc danh sách ảnh đổi phải cập nhật inventory và các split phụ thuộc, giữ cache từng ảnh không đổi |
| P04 | split, slots | Đổi danh sách ID hoặc quy tắc split phải kiểm lại split và slot, giữ cache inventory hợp lệ |
| P05 | submit --dry-run, submit, status | Đổi hash đầu vào không nhận task cũ, đổi log không nhân job |
| P06 | Kiểm tra model qua submit và status | Đổi revision hoặc preprocessing chặn cache model liên quan, giữ model khác |
| P07 | segment, depth, embed-train, prototypes | Đổi GroundingDINO, ngưỡng box/text hoặc SAM tính lại segmentation và nhánh phụ thuộc, giữ embedding và depth. Đổi tập train kiểm lại prototype, giữ embedding ảnh cũ hợp lệ |
| P08 | score | Đổi StreetCLIP tính lại cosine, đổi ngưỡng bằng chứng giữ cosine thô |
| P09 | generate ở bước lập route | Đổi ngưỡng diện tích kiểm lại route, giữ điểm vùng. Đổi feather giữ đề xuất |
| P10 | generate qua adapter thật | Đổi CFG, scheduler hoặc noise làm mất hiệu lực đề xuất, giữ depth |
| P11 | generate theo shard và resume | Đổi gain B3 kiểm lại T, giữ các slot độc lập |
| P12 | lock-pools | Đổi kết quả kiểm tra kỹ thuật thì tính lại giao và manifest, giữ PNG |
| P13 | image-metrics, diagnostics | Đổi bộ lọc chỉ tính lại báo cáo liên quan, giữ pool và classifier |
| P19 | generate (chính sách strength & smoothing) | Đổi semantic bounds/`gamma`/smoothing làm mất hiệu lực Strength Map & proposal phụ thuộc, giữ Stage 0–2 và depth |
| P20 | generate (Differential Diffusion & light-aware composite) | Đổi tham số Differential Diffusion tính lại proposal; đổi riêng `compositing_version`/feather 24px tái sử dụng proposal `.npz` đã xác minh |
| P21 | generate (cache migration, runner) & diagnostics | Cache proposal G0 và R4.2 tách khóa tuyệt đối; đổi compositing không sinh lại proposal; diagnostics strength/steps chỉ đọc pool |
| P22 | generate --smoke (R4.2) & parity suite | Smoke B1/B2/B3 ở hai kích thước và kiểm chứng parity 40 slot khóa dùng namespace kiểm chứng riêng, không sửa artifact lịch sử |
| P14 | train | Đổi seed tạo run khác, giữ metric ảnh |
| P15 | train với resume, evaluate | Manifest khác chặn resume, cùng khóa trả kết quả đã hoàn tất |
| P16 | pilot-plan, pilot-select, lock-config | Đổi ngân sách hoặc tiêu chí làm mất hiệu lực xác nhận, đổi giao chặn dùng lại F1 cũ |
| P17 | experiment-matrix, report, cost-report | Đổi cách tổng hợp chỉ làm lại bảng tương ứng, giữ số đo gốc |
| P18 | Toàn tuyến từ inventory đến report | Chạy lại với một thay đổi và đối chiếu danh sách stage thực sự chạy |

## Implementation Phases

| Implementation Phase | Work packages | Đầu ra cần đạt |
|---|---|---|
| 1. Nền tảng phần mềm | P01, P02 | Core CLI, cấu hình, artifact và telemetry được kiểm thử. |
| 2. Chuẩn bị UIT và kiểm tra khả thi GPU | P05, P06 | Preflight thật → tạo môi trường/cache → GPU smoke. Có log model và diffusion trước khi chạy dữ liệu lớn. |
| 3. Khóa dữ liệu | P03, P04 | Inventory hợp lệ và split/slot theo ảnh độc lập đã khóa. |
| 4. Shared artifacts Stage 1–2 | P07, P08 | Chạy train thật, lưu mask, embedding/prototype/confuser, điểm vùng/cờ và depth nguồn với hash hợp lệ. |
| 5. Sinh ảnh, khóa pool, metric và tích hợp R4.2 | P09–P13 (core G0 đã kiểm chứng), P19–P22 (Phase 5 Refinement Integration — pending) | Các lệnh sinh/khóa pool/metric/diagnostics gốc đã kiểm chứng; hoàn tất tích hợp kiến trúc R4.2 vào core, regression, smoke UIT và parity 40 slot trước official pilot. |
| 6. Classifier và phục hồi | P14, P15 | Smoke batch 128, forward/backward/optimizer step đạt, cùng checkpoint/resume và Test evaluator đã kiểm thử. Có thể phát triển độc lập khi prerequisite (`P04, P12`) đã đủ. |
| 7. Điều phối pilot và báo cáo | P16, P17 | Ngân sách, tiêu chí, mốc xác nhận và báo cáo sẵn sàng trước official pilot với baseline R4.2 đã tích hợp. |
| 8. Kiểm thử toàn tuyến và vận hành thí nghiệm | P18 | End-to-end đạt, chạy official pilot/chính thức qua các mốc quyết định đã thống nhất. |

Giữ nguyên ID P01–P18 để truy vết và bổ sung P19–P22 cho nhóm tích hợp tinh chỉnh Stage 3 thuộc Phase 5 (không đánh số lại các package cũ). Thực hiện theo thứ tự phase và phụ thuộc, không suy thứ tự từ số ID. Tại Phase 2, hoàn tất preflight thật T073 và setup T074 trước GPU smoke T024. T023 tạo script/setup và adapter trước khi thực hiện T074. Các task vận hành được áp dụng tại phase cần chúng, dù danh sách OPS đặt riêng trong tasks.

## Work packages

Mỗi Pxx là một work package thuộc Implementation Phase trong [tasks.md](tasks.md). Test fixture dùng ít lớp để kiểm chứng thuật toán nhưng production validator vẫn yêu cầu đủ 124 nhãn. Mọi GPU test phải ghi job ID và phase smoke; skip vì thiếu GPU không được tính là pass model thật.

### Implementation Phase 1 — Nền tảng phần mềm

#### P01 — Nền tảng cấu hình, artifact, seed và CLI

**Files:** `pyproject.toml`, `src/geocera/{__init__,cli,config,records,artifacts,randomness}.py`, `configs/base.json`, `tests/unit/test_core.py`.

**Produces:** `load_config(path: Path) -> Config`; `canonical_bytes(value: object) -> bytes`; `commit_artifact(path: Path, records: Sequence[Record], metadata: ArtifactMeta) -> ArtifactRef`; `verify_artifact(ref: ArtifactRef) -> None`; `child_seed(root: int, stream: str, keys: Sequence[str | int]) -> int`. `Record`/`ArtifactMeta` theo schema trong specs. Metadata fingerprint tách scientific config khỏi deployment-only settings.

**Tests:** UTF-8/key order/JSONL LF chuẩn, NaN bị chặn, file tạm/marker thiếu không nhận thành công, lock khác hash không overwrite, seed golden vector độc lập. `python -m pytest tests/unit/test_core.py -q` pass; `geocera --help` không import torch.

#### P02 — Telemetry dùng xuyên pipeline

**Files:** `src/geocera/telemetry.py`, `tests/unit/test_telemetry.py`; consumes P01.

**Produces:** `measure_stage(context: RunContext, stage: str, device: DeviceProbe) -> ContextManager[CostRecorder]`; `CostRecorder.add_counts(**counts: int) -> None`; `CostRecorder.finish(status: str) -> CostEvent`. `DeviceProbe` seam clock/synchronize/reset/read peaks; production dùng thiết bị thật, test dùng fake clock. Event có parent/attempt để aggregator phân biệt số đo con và allocation.

**Tests:** đồng bộ trước/sau GPU compute, exception vẫn ghi failed event, load/I/O chỉ tách nếu đo được, CPU not-applicable và GPU missing NA, peak 2/3 GiB gộp max=3, không cộng=5. Tất cả stage/task dài tiếp theo dùng API này.

### Implementation Phase 2 — Chuẩn bị UIT và kiểm tra khả thi GPU

#### P05 — Preflight UIT và Slurm idempotent

**Files:** `uit/{preflight,registry,slurm,worker}.py`, `scripts/uit_preflight.sh`, `configs/uit.json`, `tests/unit/test_slurm.py`; consumes P01/P02, không cần split thật.

**Produces:** `preflight() -> PreflightReport`; `render_job(request: JobRequest) -> str`; `submit_once(request: JobRequest, scheduler: Scheduler, registry: JobRegistry) -> JobRef`; `status(job: JobRef) -> JobStatus`. Registry SQLite có unique active task token và giao dịch; Scheduler dùng subprocess an toàn với `sbatch/squeue/sacct`.

**Tests:** time>72h/QoS fail, GRES/QoS validation, shell arg có space đúng, response lost sau accepted tra token trước retry, state accounting tạm thiếu không thành COMPLETED. Ghi parent allocation identity và MIG count/profile cho P17; không cộng `.batch/.extern`.

#### P06 — Model registry, preprocessing và môi trường

**Thứ tự bắt buộc tại P06.** Sau P05, hoàn tất preflight thật T073, triển khai setup bằng T023 và thực hiện T074 tạo môi trường/cache. Chỉ khi worker Slurm dùng được môi trường mới chạy T024 và các GPU smoke bên dưới. Ghi môi trường quan sát trước smoke, khóa dependency sau smoke đạt.

**Kiểm tra khả thi sớm trên UIT.** Tạo `tests/gpu/test_diffusion_feasibility.py` và phần khởi tạo model dùng chung trong `models/diffusion.py`. Dùng ảnh fixture, mask và depth hợp lệ độc lập P07–P09. Kiểm đầu vào thực tế của U-Net 9 kênh và ControlNet 4 kênh, dtype từng module, TF32 tắt, pad/crop hai kích thước và scheduler A–D đúng mục 04.3 của specs. Ghi runtime đồng bộ, peak VRAM, profile, job ID, revision và PNG vào báo cáo smoke. Thiếu GPU hoặc chỉ load được trọng số chưa đạt P06. Không tạo run chính thức.

**Files:** `models/{registry,preprocess,diffusion}.py`, `scripts/uit_setup.sh`, `tests/unit/test_preprocess.py`, `tests/gpu/test_model_load.py`, `tests/gpu/test_diffusion_feasibility.py`; consumes P05.

**Produces:** `load_models(config: Config, names: Sequence[str]) -> ModelRegistry`; `prepare_image(rgb: RGB, spec: PreprocessSpec) -> Tensor`; `capture_environment() -> ArtifactRef`. PreprocessSpec có fit size/padding/normalize theo từng checkpoint, không tái sử dụng sai resize classifier cho diffusion.

**Tests:** tỷ lệ/kích thước/màu letterbox và dtype; GPU load từng checkpoint đúng revision. Khi triển khai phải đọc tài liệu chính thức hiện hành của thư viện/model trước chọn version; pin environment sau smoke thật. Không thay checkpoint nếu gated/API không tương thích; báo blocker bằng log.

### Implementation Phase 3 — Khóa dữ liệu

#### P03 — Inventory ảnh độc lập

**Files:** `src/geocera/data/inventory.py`, `tests/unit/test_inventory.py`, `tests/integration/test_inventory_cli.py`. Consumes P01/P02.

**Produces:** `scan_inventory(root: Path, labels: LabelSource) -> Inventory`. LabelSource là class-directories hoặc bảng relative-path/label được xác minh qua preflight. Lưu xác nhận người dùng ngày 21/12/2026 trong metadata, giữ đầy đủ ảnh và hash toàn vẹn.

**Tests:** EXIF/RGB, dimension+pixel hash, Unicode/path spaces, symlink ngoài root, file lỗi, ID lặp và label không xác định. Kiểm CLI inventory và cache cũ theo hash. Không tạo detector, nhóm ảnh hoặc gói duyệt gần trùng.

#### P04 — Split lock và kế hoạch slot

**Files:** `data/{split,slots}.py`, `tests/unit/test_split_slots.py`; consumes P03.

**Produces:** `make_split(inventory: Inventory) -> SplitBundle`; `build_slots(split: SplitBundle, config: Config) -> SlotPlan`; `lock_split(split: SplitBundle, slots: SlotPlan) -> ArtifactRef`.

**Tests:** 1/2/3 ảnh →(1,0,0)/(1,0,1)/(1,1,1), m14/15 round đúng, mọi ID giữ nguyên và chỉ thuộc một split. Budget `(N,n)=(1,1),(2,1),(15,11),(106,84),(125,100)` →0,4,44,16,0; tail 4 request A/B/C/D/nguồn; medium q vòng/r dư; một RNG split seed42, seed con/shard không đổi source/noise. Không giao ID ảnh giữa các split.

**UI Masking trước Phase 4.** `data/ui_mask.py` rasterize layout ở kích thước gốc và cung cấp helper giữ UI trong vùng bảo vệ, chép byte nguồn qua gain/ghép. `data/mask_dataset.py` tích hợp `ui-preview` và `ui-mask-dataset`. Chỉ thực thi toàn dataset sau khi người dùng duyệt mẫu. Sau khi xuất PNG, đối chiếu mỗi ID và khóa mới trên inventory đã che, giữ nguyên byte split/slot/label/class summary của lock trước. Phase 4 dùng dataset PNG và chỉ chấp nhận lock mới.

Cache segmentation gắn hash layout. Raw scoring gắn hash segmentation, loại UI khỏi mask chấm và tập độ dịch đối chứng, đồng thời bỏ ảnh hưởng màu UI khỏi ảnh Gaussian blur. P09–P11 áp helper khi tạo K/L/R, dựng `b_a` và kiểm byte trên PNG synthetic. Các test UI kiểm kích thước, pixel ngoài mask, đường dẫn/provenance, split và slot giữ nguyên từng byte.

### Implementation Phase 4 — Shared artifacts Stage 1–2

Sau khi chốt C2, cập nhật shared artifacts trong run có tên mới. `segment --reuse-from baseline` giữ các mask native đã audit, chạy riêng từng prompt vạch, xét mask trùng đường và dựng lại vùng bảo vệ. `score --reuse-from baseline` đối chiếu hash cấu hình raw, ID vùng và byte mask để dùng lại cosine/đối chứng trước khi hiệu chuẩn C2. Tái dùng depth, DINOv3 và prototype qua manifest và provenance đã xác minh. Audit run mới trước khi dùng bản preview routing B1/B2/B3 trên slot khóa. Bản preview chỉ tính tính khả thi, với Inpaint và Edit 5% và không có cổng Covered Scene.

#### P07 — Segmentation, depth, embedding train và confuser

Detector dùng `IDEA-Research/grounding-dino-base`, backbone Swin-B, pretrained và frozen, FP32 trên CUDA. Resize giữ tỷ lệ với cạnh ngắn mục tiêu 800 và cạnh dài tối đa 1333, box threshold 0,35, text threshold 0,25, class-aware NMS IoU 0,50. Đưa box XYXY ở kích thước ảnh gốc vào SAM 2.1. Cache phải chứa revision và toàn bộ cấu hình detector liên quan. Kiểm thử cache Tiny hoặc ngưỡng cũ bị từ chối, còn embedding DINOv3 và depth độc lập được tái sử dụng.

**Files:** `models/{segmentation,depth,embedding}.py`, `tests/unit/test_shared_artifacts.py`, `tests/gpu/test_shared_models.py`; consumes P04/P06.

**Produces:** `segment(source: SourceRecord, models: ModelRegistry, config: Config) -> Segmentation`; `depth(rgb: RGB, models: ModelRegistry) -> DepthMap`; `embed_train(split: SplitBundle, models: ModelRegistry, shard: Shard) -> ArtifactRef`; `prototypes(parts: Sequence[ArtifactRef], split: SplitBundle) -> PrototypeTable`.

Các lệnh `segment` và `depth` lấy tập source ID duy nhất từ slot manifest đã khóa. P08 dùng cùng tập cho `score`. `embed-train` bao phủ toàn bộ Train thật của 124 lớp. Giữ cache theo ảnh để nhiều slot cùng nguồn dùng chung artifact.

**Tests:** T1 rỗng giữ box/nở biên; mask khác rỗng không cấp quyền. Prototype normalized-mean-normalize, tie ID nhỏ, top5 loại target, weak flag đúng. Model eval/freeze FP32, 90 ảnh Medium với 10 nguồn được phân slot chỉ chạy segmentation/depth cho 10 ID, bốn slot lặp nguồn chỉ chuẩn bị một lần, DINO toàn Train, depth gốc/P2–P98 đúng và cache đo cost một lần.

#### P08 — StreetCLIP, controls và bằng chứng B2/B3

**Files:** `models/streetclip.py`, `evidence/{regions,controls,scoring}.py`, `tests/unit/test_evidence.py`, `tests/gpu/test_streetclip.py`; consumes P07.

**Produces:** `scoring_regions(segmentation: Segmentation, config: Config) -> list[ScoringRegion]`; `control_positions(mask: Mask, seed: int, limit: int = 8) -> list[Offset]` (lưu IoU với mask gốc bên cạnh mỗi offset trong artifact region score); `score_source(source: SourceRecord, regions: Sequence[ScoringRegion], prototypes: PrototypeTable, models: ModelRegistry, config: Config) -> SourceEvidence`.

**Tests:** I3=0,050−0,018=0,032; u=0,5 theo trần/u=1 Light only/u>1 Keep, Q90 tuyến tính; dưới 4 controls hoặc vùng nhỏ tối đa Light only ở B2/B3. Kiểm tra lấy mẫu đồng đều không hoàn lại trong tập độ dịch nguyên pixel hợp lệ, dùng chung B2/B3 với seed cố định, cho phép giao T1 và một phần mask gốc, lưu IoU, bỏ vị trí gốc. Full mask không có độ dịch hợp lệ vẫn kết thúc. Blur mỗi vùng từ ảnh gốc, lưới 3×3, cờ C2 theo margin, lưu top-1 sai và weak confuser; NaN fail, không fallback.

### Implementation Phase 5 — Sinh ảnh, khóa pool và metric

#### P09 — Quyền pixel, route, màu và ghép

**Files:** `generation/{policy,routing,color,composite}.py`, `tests/unit/test_generation_policy.py`, `tests/unit/test_composite.py`; consumes P04/P08.

**Produces:** `permissions(seg: Segmentation, evidence: SourceEvidence, method: str, condition: str, config: Config) -> PermissionMasks`; `choose_route(slot: SlotRecord, masks: Mapping[str, PermissionMasks], rgb: RGB, config: Config) -> Route`; `reference(rgb: RGB, gain: float) -> RGB`; `compose(base: RGB, proposal: FloatRGB, masks: PermissionMasks, config: Config) -> RGB`.

**Tests:** K/L/R rời-phủ kín, chọn quyền thấp nhất khi giao nhau. B1 giữ cờ chung và bỏ giới hạn riêng do vùng XAI quá nhỏ/thiếu đối chứng. Kiểm tra phân vùng L bằng detector score rồi region ID, mỗi pixel có một chủ và mask rỗng được bỏ qua. Kiểm E, vùng R và latent feasibility. D dùng median $Y\prime$ của sRGB gốc trước gain, kể cả ca bằng 0,25. Kiểm tra linear RGB cho gain và Light only, $h_i$ trên mask đã phân tách, giới hạn 0,80–1,20, feather và Keep byte-error=0 sau PNG.

#### P10 — Inpaint + ControlNet thật ở độ phân giải gốc

Dùng lại phần khởi tạo đã kiểm ở P06. Chạy lại đầy đủ với mask và route P09, depth P07, ảnh tham chiếu, diffusion và ghép PNG. Kiểm byte K sau đọc lại. Fixture P06 không thay cho bài kiểm tra này.

**Files:** `models/diffusion.py`, `tests/unit/test_diffusion_inputs.py`, `tests/gpu/test_diffusion.py`; consumes P06/P09.

**Produces:** `propose(base: RGB, masks: PermissionMasks, depth: DepthMap, route: Route, seed: int, models: ModelRegistry, config: Config) -> Proposal`. FloatRGB là ảnh sRGB chuẩn hóa đã crop pad, không phải latent/linear RGB; metadata lưu actual scheduler/steps/dtypes/timings.

**Tests:** 1536×662→1536×664 và 1030×703→1032×704, pad edit0/keep1, final original size; tokenizer không truncate77, active steps30/32/35/40. GPU chứng minh U-Net9/ControlNet4, VAE FP32 và inference còn lại đúng spec; đo VRAM/runtime cả hai size, không hạ resolution vì OOM.

#### P11 — Generation runner, technical checks và slot resume

**Files:** `generation/runner.py`, `tests/unit/test_technical_checks.py`, `tests/integration/test_generation_resume.py`; consumes P10.

**Produces:** `generate(plan: SlotPlan, method: str, context: RunContext, shard: Shard) -> ArtifactRef`; `finalize_technical(parts: Sequence[ArtifactRef], inventory: Inventory) -> TechnicalPool`.

**Tests:** crash sau PNG/trước marker không nhận completed, source/config mismatch invalidation, noise giữ nguyên khi retry; T đúng gain B3 kể cả fallback và không gọi diffusion. Unique decision theo class/slot không đổi khi đảo thứ tự shard; exact duplicate không đếm hai slot. Ghi cost mọi attempt, valid output trước khi lấy giao slot, tách fallback/diffusion.

#### P12 — Giao slot chung và khóa pool

**Files** gồm `experiments/{matching,pools}.py`, `tests/unit/test_pool_locks.py` và `tests/integration/test_pool_locking.py`. Dùng kết quả kiểm tra kỹ thuật từ P11.

**Produces** `intersect_slots(pools: Mapping[str, ArtifactRef]) -> MatchedSlots` và `lock_pools(pools: Mapping[str, ArtifactRef], split: SplitBundle, decision: BudgetDecision | None) -> PoolLocks`. Matching dùng chung cho pilot và RQ2. BudgetDecision trỏ đến quyết định của người dùng khi ngân sách chính thức thiếu.

**Tests** kiểm tra hash và nguồn của pool, loại slot lỗi hoặc trùng khỏi manifest, giao `{a,b}` và `{b,c}` được `{b}` theo class/source/slot, chặn key thiếu hoặc lặp, RQ1 dùng toàn bộ B3 hợp lệ, RQ2 dùng giao bốn phương pháp, cộng toàn bộ train thật và xử lý thiếu ngân sách trước khi khóa.

**Photometric RandAugment cho Stage 5.** Sau khi khóa B3 của RQ1, tạo pool offline riêng từ đúng ảnh Train thật đã che UI của từng class/source/slot hợp lệ và duy nhất. Cấu hình đề xuất ở mục VII.2 kiến trúc là `N=2, M=9` trên 31 mức, lấy mẫu đều có hoàn lại từ Brightness, Contrast, Color, Sharpness và AutoContrast. Cố định và lưu seed con, phép và hệ số theo slot. Kiểm PNG cùng kích thước, byte UI giữ nguyên, hash và độ phủ đúng bằng pool B3 RQ1 theo từng slot/lớp. Trình ngân sách thiếu theo quy trình khi một phép tạo ảnh lỗi hoặc trùng. Tạo train manifest cộng toàn bộ Train thật, khóa một lần cho ba lượt CE. Pool này không đưa vào giao RQ2 hoặc pilot.

#### P13 — Sáu metric ảnh và diagnostics cùng condition/gain

**Files:** `metrics/{image,pairs,aggregate,diagnostics}.py`, `tests/unit/test_image_metrics.py`, `tests/unit/test_diagnostics.py`, `tests/gpu/test_image_metrics.py`; consumes P07/P12.

**Produces:** `measure_images(pool: ArtifactRef, models: ModelRegistry, config: Config, shard: Shard) -> ArtifactRef`; `aggregate_images(parts: Sequence[ArtifactRef]) -> ReportRef`; `diagnostic_subset(pools: Mapping[str, TechnicalPool], methods: Sequence[str]) -> MatchedSlots`; `report_diagnostics(subset: MatchedSlots, pools: Mapping[str, ArtifactRef]) -> ReportRef`.

**Tests:** 3 images→3 unordered pairs; intra-source mean nguồn trước lớp, NA không thành0; depth invalid V/range và Keep b_a sau gain đúng. Stage4 không mutate pool. Diagnostic cả3 cặp và giao3: khác executed condition/gain bị loại, gain thiếu không suy, nominal same-request không đủ; route không là hidden filter. Báo mask/route trên slot hợp lệ, giao slot hợp lệ cho image metrics sau lock, counts/coverage/reasons. Không gọi train hoặc đổi matrix.

### Phase 5 Refinement Integration — Adaptive Diffusion and Compositing

Nhóm công việc tích hợp này thuộc Implementation Phase 5, nằm sau khi hoàn tất thực nghiệm Generation Refinement Round 1–4 (`src/geocera/experimental/`) và **bắt buộc hoàn tất trước khi dùng kiến trúc R4.2 trong official pilot (`P16` / `T077–T078`)**. Các package `P09–P13` (G0 core) giữ nguyên lịch sử nghiệm thu; `P19–P22` đưa kiến trúc R4.2 vào core một cách phiên bản hóa, bảo toàn khả năng tái lập G0 và thống nhất backbone cho cả B1/B2/B3. *(Lượt tài liệu này chưa chỉnh sửa code hay `configs/base.json`.)*

#### P19 — Versioned Generation Config, Method-Aware Strength Policy và Neumann Smoothing

- **Mục tiêu:** (1) Bổ sung cấu hình Stage 3 phiên bản hóa hỗ trợ cả `legacy_global_g0` và `adaptive_differential_r4_2` (bộ prompt G1 có negative theo điều kiện, giữ nguyên per-condition `CFG [6.5, 7.0, 7.0, 7.5]`, `ControlNet depth scale [0.85, 0.90, 0.90, 1.00]`, `gain [0.80, 0.68, 0.42, 0.18]` đúng code thực thi R4.2, semantic bounds, $\gamma$, tham số smoothing và compositing); (2) triển khai chính sách Bounded Adaptive Strength tách biệt rõ theo phương pháp (`B1` dùng $s_i=s_{\max}(c_i)$ không đọc $u$, `B2` chỉ đọc $u_{B2}$, `B3` chỉ đọc $u_{B3}$), phân biệt missing evidence có `na_reason` hợp lệ với lỗi `NaN`/`Inf`/thiếu không lý do; (3) triển khai Neumann zero-flux spatial smoothing (`alpha=0.24`, `sky_steps=600`, `road_steps=160`) sử dụng đúng bản đồ quyền của từng phương pháp `B1/B2/B3` (không hard-code B3).
- **Files dự kiến:** `configs/base.json` (khi triển khai), `src/geocera/config.py`, `src/geocera/records.py`, `src/geocera/generation/strength.py` (kế thừa logic xác minh từ `experimental/round3.py` & `round4.py`), `tests/unit/test_strength_policy.py`.
- **Input / Output:** Input gồm `PermissionMasks`, `SourceEvidence`, `method`, `condition`, `Config`; Output gồm `StrengthMap` (`s_raw`, `s_smooth` FP32, `strength_map_hash`, thống kê vùng và kiểm tra biên).
- **Dependency:** `P01`, `P09`.
- **Test strategy:** Unit tests độc lập kiểm tra công thức chuẩn hóa và bounds bất đối xứng, tính cô lập `B1` (kể cả khi cố ý xóa/nhiễu $u_{B2}/u_{B3}$), `B2`/`B3` đọc đúng trường, chồng lấn lấy `min`, `K/L/UI/unlisted == 0`, `NaN`/`Inf` ném lỗi, và Neumann smoothing sử dụng đúng permission của từng method `B1/B2/B3` đồng thời bảo toàn $\max_{p\notin R^{(m)}} S_{\mathrm{smooth}} == 0$.
- **Acceptance criteria:** Đạt đầy đủ `GEN-09` và `GEN-10` trong [specs](specs.md#verification).
- **Artifact tái sử dụng:** Toàn bộ Stage 0 (inventory, UI-masked PNG, split, slots), Stage 1–2 (shared manifest C2, masks, DINOv3 prototypes, StreetCLIP scores) và depth nguồn.
- **Artifact phải tính lại:** `StrengthMap` (`S_raw`, `S_smooth`) cho mọi slot diffusion chạy dưới `adaptive_differential_r4_2`.

#### P20 — Differential Diffusion Adapter và Light-Aware Compositing

- **Mục tiêu:** (1) Tích hợp bộ chuyển đổi Differential Diffusion thực sự vào `models/diffusion.py` song song với nhánh G0 legacy (nội suy `area` $S_{\mathrm{smooth}}\to S_{\mathrm{lat}}$, cắt nhiễu $\le 10^{-5}$, lịch bước $N_{\mathrm{act}}=\max(1,\lfloor 50 s_{\mathrm{top}}\rfloor)$ và ngưỡng $\tau_k$, một tensor nhiễu $\epsilon$, 9-ch U-Net / 4-ch ControlNet, xử lý edge case zero-effective-support và edge case $0 < S_{\mathrm{lat}} < 1/N$ giữa `mask_any` với `active_k` tại bước cuối, pad/crop native `1536×662` và `1030×703`); (2) tích hợp Light-aware Compositing (`r=3px` biên địa lý, `r_grid=24px` geodesic 8-liên thông trong `R ∩ parent_mask`, `R–K → b_a`, `R–L → clip(h_prop * b_a, 0, 1)`, cầu nối `R–L`, chống rò rỉ, `Keep pixel error == 0`, bảo toàn byte UI), giữ nguyên hành vi `Light-only` R4.2 làm baseline và kiểm chứng/ghi nhận phân bố illumination ratio $h_i$ trong integration.
- **Files dự kiến:** `src/geocera/models/diffusion.py`, `src/geocera/generation/composite.py`, `tests/unit/test_differential_diffusion.py`, `tests/unit/test_composite.py`.
- **Input / Output:** Input gồm ảnh tham chiếu $b_a$, `DepthMap`, `StrengthMap`, `PermissionMasks`, `noise_seed`, `Config`; Output gồm `Proposal` (`FloatRGB` + metadata `latent_active_steps`, `zero_effective_support`, `unet_input`, `controlnet_input`, `token_lengths`) và ảnh RGB uint8 cuối cùng.
- **Dependency:** `P10`, `P19`.
- **Test strategy:** Unit tests với fake scheduler/latent kiểm tra kích hoạt theo từng timestep $\tau_k$ (bao gồm mốc `0.45 → 22` bước vs `0.46 → 23` bước), edge case $\max(S_{\mathrm{lat}})\le 0$, regression test trường hợp biên $0 < S_{\mathrm{lat}} < 1/N$ đối chiếu `mask_any` và `active_k` ở bước denoising cuối, pad/crop hai kích thước, geodesic feather không xuyên biên địa lý/T1/K/UI, `L` không nhận texture sinh và `Keep == 0` sau roundtrip PNG.
- **Acceptance criteria:** Đạt đầy đủ `GEN-11` và `GEN-12` trong [specs](specs.md#verification).
- **Artifact tái sử dụng:** Stage 0–2, depth nguồn, model locks/caches; các proposal `.npz` G0 cũ vẫn hợp lệ khi chạy `legacy_global_g0`.
- **Artifact phải tính lại:** Diffusion proposal `.npz` mới và final composite PNG cho cấu hình R4.2.

#### P21 — Cache/Artifact Migration, Runner Integration, RQ2 Diagnostics và Regression Suite

- **Mục tiêu:** (1) Nâng cấp lược đồ `Proposal cache` và `Generation` tách biệt khóa proposal (gồm `algorithm_version`, `generation_mode`, `strength_map_hash`, strength/smoothing/differential/scheduler configs, resolved prompts/params, depth, seed, `b_a` hash, model revision) khỏi khóa compositing (`compositing_version`, feather config) để không bao giờ nhận nhầm cache G0 thành R4.2 và tái sử dụng `.npz` khi chỉ đổi compositing; (2) tích hợp toàn bộ vào `generation/runner.py` với resume an toàn và xử lý zero-effective-support; (3) mở rộng `metrics/diagnostics.py` theo `DIAG-02` (quyền, strength, active steps, semantic distribution, tỷ lệ pixel điều biến, condition/gain/fallback, tách Tail/Medium và StreetCLIP đúng/sai, không thêm classifier run); (4) hoàn thiện bộ regression test CPU đầy đủ.
- **Files dự kiến:** `src/geocera/generation/runner.py`, `src/geocera/records.py`, `src/geocera/metrics/diagnostics.py`, `tests/unit/test_technical_checks.py`, `tests/unit/test_diagnostics.py`, `tests/integration/test_generation_resume.py`, `tests/integration/test_cli_packages.py`.
- **Input / Output:** Input gồm locked `SlotPlan`, shared manifest C2, versioned `Config`; Output gồm `routes`, `proposals/*.npz`, `result.jsonl`, `synthetic.png` và báo cáo diagnostics RQ2.
- **Dependency:** `P11`, `P13`, `P20`.
- **Test strategy:** Integration/regression tests kiểm tra: tái lập G0 legacy, tách khóa cache G0 vs R4.2, thay compositing tái dùng 100% proposal (0 lần gọi diffusion), resume sau crash, tính tất định cùng seed/input, và toàn bộ chỉ số diagnostics `DIAG-02`.
- **Acceptance criteria:** Đạt `GEN-13`, `DIAG-02`, `LOCK-02`, `RESUME-01` và toàn bộ CPU regression pass không skip giả.
- **Artifact tái sử dụng:** Stage 0–2, depth nguồn, cache G0 cũ dưới khóa legacy, và proposal `.npz` R4.2 khi chỉ thay compositing.
- **Artifact phải tính lại:** Generation records, R4.2 proposals/PNGs và báo cáo diagnostics RQ2 mới.

#### P22 — UIT GPU Smoke (R4.2), Parity 40 Slot và Bàn giao trước Official Pilot

- **Mục tiêu:** (1) Chạy GPU smoke thật trên UIT cho kiến trúc R4.2 tích hợp phủ đủ `B1/B2/B3/T`, bốn điều kiện `A/B/C/D`, nhánh `Exposure Only` và cả hai kích thước `1536×662`, `1030×703`; (2) kiểm chứng parity giữa `experimental/round4.py` (R4.2) và core tích hợp trên đúng 40 slot B3 khóa (`ea2a1fba...`): **CPU parity bắt buộc bit-exact** (mask `K/L/R`, `S_raw`, `S_smooth`, `S_lat`, active step schedules, và final composite từ cùng `.npz` proposal), còn **GPU parity ưu tiên bit-exact** trên cùng phần cứng/môi trường UIT — nếu phát sinh khác biệt phải điều tra nguyên nhân và báo cáo trước khi xác nhận `PASS` (không đặt tolerance tùy ý); (3) đo throughput & VRAM thực tế của R4.2, tổng hợp kiểm chứng `Light-only` illumination ratio và bàn giao báo cáo sẵn sàng trước official pilot.
- **Files dự kiến:** `tests/gpu/test_diffusion_r42_smoke.py`, `tests/gpu/test_r42_parity.py`, `docs/runbooks/verification.md` (cập nhật khi chạy thật).
- **Input / Output:** Input gồm shared manifest C2 (`6c0d0337...`), model lock UIT (`4b53e188...`), khóa 40 slot (`ea2a1fba...`) và experimental R4.2 `.npz` chỉ đọc; Output gồm báo cáo smoke/parity trong namespace mới và số liệu throughput/VRAM phục vụ `T077`.
- **Dependency:** `P21`.
- **Test strategy:** Chạy Slurm GPU job thật trên UIT (cùng profile H200 MIG đã xác minh), ghi đủ job ID, exit code, tensor shapes 9/4 kênh, FP16/FP32, TF32 off, `Keep=0`, UI bytes và báo cáo parity đầy đủ; giữ nguyên chỉ đọc toàn bộ artifact Phase 4, G0 và Round 1–4.
- **Acceptance criteria:** Đạt đầy đủ `GEN-14`, `GEN-15`: toàn bộ CPU parity đạt **bit-exact** (0 sai lệch), GPU parity đạt bit-exact hoặc (nếu khác biệt) có điều tra nguyên nhân và báo cáo được người dùng xác nhận trước khi gắn `PASS`, và báo cáo bàn giao (kèm kiểm chứng illumination ratio `Light-only`) được người dùng review trước khi mở official pilot.
- **Artifact tái sử dụng:** Shared manifest Phase 4 C2, model lock/cache UIT, 40-slot lock và experimental R4.2 `.npz` (chỉ đọc để kiểm bit-exact compositing).
- **Artifact phải tính lại:** Core R4.2 smoke outputs, core R4.2 parity proposals/PNGs và telemetry mới trong namespace tách biệt.

### Implementation Phase 6 — Classifier và phục hồi

#### P14 — Classifier, F1, seed, sampler và schedule

`classifier_seeds(root=42)` dùng `random.Random(root).sample(range(1, 2409), 3)`. Lưu kết quả một lần và dùng chung giữa các phương án. Kiểm thử đủ ba số nguyên khác nhau trong miền đóng [1, 2408], cùng root tái tạo cùng danh sách, và lời gọi sampling bao gồm đúng hai biên. Miền seed con sinh ảnh và seed split giữ theo kiến trúc.

**Files:** `metrics/classification.py`, `training/{dataset,sampler,schedule,engine}.py`, `tests/unit/test_classification.py`, `tests/unit/test_sampler_schedule.py`, `tests/gpu/test_classifier_smoke.py`; consumes P04/P12.

**Produces:** `f1_report(confusion: Confusion, groups: Mapping[int, str]) -> ClassificationReport`; `classifier_seeds(root: int = 42) -> tuple[int, int, int]`; `epoch_order(ids: Sequence[str], seed: int, epoch: int) -> list[int]`; `lr_at(step: int, steps_per_epoch: int, config: Config) -> float`; `train(spec: TrainSpec) -> TrainResult`.

**Tests:** full124 confusion trước support-filter, predictions sang unsupported vẫn tạo FN; group-empty NA, Macro khác mean3nhóm. N=129/batch128→2 steps/epoch, giữ batch cuối; warmup/cosine optimizer-step đúng đầu/cuối. EfficientNet-B0 V1/head124/20epoch/dropout0,2, AdamW/CE/896×384 và loader/precision theo spec, best Macro unrounded tie sớm; model RNG độc lập loader seed.

**Classifier smoke trên UIT.** Trong `tests/gpu/test_classifier_smoke.py`, chạy EfficientNet-B0 V1/head124 ở train mode, FP32 và AMP/TF32 tắt. Dùng batch 128, input fit 896×384 tương ứng tensor [128,3,384,896], label124 lớp, CE và AdamW đúng cấu hình. Kiểm logits [128,124], loss hữu hạn, backward tạo gradient hữu hạn và optimizer step làm đổi ít nhất một tham số trainable. Ghi peak VRAM và thời gian toàn bước, job ID, phần cứng và environment. Fixture train/synthetic được dùng cho smoke này. Giữ batch/input nếu OOM và chọn profile phù hợp hoặc báo blocker.

**Training-time LA cho Stage 5.** Giữ CE hiện tại cho bảng chính và Photometric RandAugment. Với Real Only + LA và B3 + LA, đếm đúng số bản ghi từng lớp trong từng train manifest RQ1 và khóa prior 124 lớp, hash manifest và `tau=1.0`. Cộng `log(prior)` vào logits ngay trước CE trong bước train. Validate/Test cùng dùng raw logits. Kiểm loss với logits fixture để bắt sai dấu, dùng nhầm prior Real Only ở B3 hoặc điều chỉnh nhầm lúc evaluation. B3 + LA tái sử dụng nguyên manifest và pool RQ1. P15 xác minh prior lock khi resume. Giữ nguyên các thông số train và ba seed còn lại.

#### P15 — Checkpoint/resume, continuation và Test idempotent

**Files:** `training/{checkpoint,evaluate}.py`, `tests/integration/test_training_resume.py`, `tests/unit/test_final_evaluation.py`; modify `training/engine.py`, `uit/worker.py`; consumes P05/P14.

**Produces:** `save_checkpoint(state: TrainState, out: Path) -> CheckpointRef`; `restore_checkpoint(ref: CheckpointRef, spec: TrainSpec) -> TrainState`; `evaluate_final(run: TrainResult, test: ArtifactRef) -> EvaluationRef`.

**Tests:** continuous vs interrupted/resumed có cùng tensor/RNG/order/LR, latest/best độc lập, latest hỏng dùng valid gần nhất, hash thay bị chặn; validation dở không cập nhật best. Deadline/signal dừng sau optimizer+scheduler tại boundary, resume batch kế/bỏ prefetch. Pilot run không nhận Test, main chưa complete bị chặn, final result đã có trả lại; ngắt evaluation tiếp tục cùng ID.

### Implementation Phase 7 — Điều phối pilot và báo cáo

#### P16 — Pilot tuần tự, giao slot từng đợt và config lock

**Trước pilot thật.** Trong `experiments/pilot.py`, tạo `project_budget(rounds, smoke_rates) -> PilotBudget` và `check_submission(approval, request, usage) -> None`. Baseline khởi đầu của official pilot là kiến trúc GeoCERA tích hợp R4.2 đã qua `P22` (không mặc định G0; G0 giữ để truy vết lịch sử). Lập bảng theo mục 03.2 của specs, gồm baseline kế thừa, danh sách thay đổi hữu hạn toàn pilot (nhóm 3 phù hợp không gian tham số R4.2, giữ mở không gian hiệu chuẩn `CFG` và `Road Strength` theo từng condition, thu hẹp từ kết quả Round 1–4 và chưa chốt thêm siêu tham số ngoài baseline), ảnh, lượt train, GPU-hours theo profile, trần tổng, dự phòng và quy tắc dừng. Sau khi đo throughput UIT (generation R4.2 `P22` và classifier `P14/T056`), đề xuất số lượng và danh sách slot theo trần đã dự toán (không ấn định trước số slot), ưu tiên tập con cố định từ slot manifest. Báo độ phủ thực tế gồm Tail/Medium, lớp đủ điều kiện, A/B/C/D, hai kích thước ảnh (`1536×662`, `1030×703`), cờ thận trọng C2 bật/tắt, exposure fallback, vùng `sky`/`cloud` và `road`/`sidewalk`, vùng $u$ thấp và $u$ cao, nguồn nhiều slot và lớp nhiều mẫu synthetic (hỗ trợ Intra-class/Intra-source Pairwise LPIPS). Ghi lớp hoặc tình huống còn thiếu cùng giới hạn khi suy rộng lên toàn ngân sách. Khóa source/slot/noise seed dùng chung sau khi người dùng xác nhận. Trình cùng tiêu chí đánh đổi Tail F1, Medium F1, Macro-F1, tỷ lệ hoàn thành kỹ thuật và chi phí. Ghi hash, người xác nhận và thời điểm trong `experiments/locks.py`. Lệnh pilot-plan được phép xuất dự toán trước xác nhận.

Tại submit của P05, kiểm đúng hash, ID và cấu hình candidate, trần còn lại sau thực chi và phần đã đặt trước. Đặt trước chi phí trong cùng giao dịch registry để hai job không cùng tiêu phần còn lại. Áp dụng cả retry và continuation. Sau mỗi đợt, pilot-select chỉ nhập quyết định người dùng gắn với comparison lock, kể cả khi có một candidate vượt trội. Giữ nguyên quy tắc chọn checkpoint.

**Files:** `experiments/{pilot,locks}.py`, `tests/unit/test_pilot.py`, `tests/integration/test_pilot_rounds.py`; consumes P12/P13/P15/P22.

**Produces:** `lock_round(round: PilotRound) -> ArtifactRef`; `lock_comparison(round: PilotRound, pools: Mapping[str, ArtifactRef]) -> MatchedSlots`; `pilot_train_specs(round: PilotRound, matched: MatchedSlots) -> list[TrainSpec]`; `advance_round(selection: PilotSelection, next_group: str) -> PilotRound`; `lock_experiment(selections: Sequence[PilotSelection], config: Config) -> ExperimentLock`.

**Tests:** chỉ nhóm hiện tại khác baseline, groups cũ fixed, không product; plan revision trước candidate mới. Khóa pool kỹ thuật toàn đợt trước metric/F1; cùng source/slot/noise seed từ tập pilot đã khóa, cùng giao/số lượng mỗi lớp/toàn Train thật/seed; giao rỗng/mất Tail hoặc Medium cần xét chặn và trình người dùng. Tử số và mẫu số tỷ lệ hoàn thành kỹ thuật tính trước giao. Baseline manifest khác đợt trước không được cache F1 cũ; same config/train/seed mới reuse. Một seed cố định mọi đợt, final đúng3 seed, không dùng Test/chọn checkpoint bằng Tail.

#### P17 — Ma trận 24–27, báo cáo paper và cost accounting

**Files:** `experiments/{matrix,report,cost}.py`, `tests/unit/test_matrix_reporting.py`, `tests/unit/test_cost_accounting.py`; consumes P02/P05/P13/P15/P16.

**Produces:** `build_matrix(lock: ExperimentLock, pools: PoolLocks) -> list[TrainSpec]`; `aggregate_cost(events: Sequence[CostEvent], allocations: Sequence[AllocationRecord]) -> CostReport`; `export_report(lock: ExperimentLock, results: Sequence[ArtifactRef], out: Path) -> ReportRef`.

**Tests:** Bảng chính có 15 run khi B3 chung manifest và 18 khi khác. Thêm đúng 9 run cho Real Only + LA, B3 + LA và Photometric RandAugment, tổng 24/27, chưa tính benchmark SOTA và pilot. Hai cấu hình LA dùng cùng manifest RQ1 với đối chứng CE nhưng có identity loss khác, chỉ sinh pool photometric một lần. Diagnostic không thêm TrainSpec. Kiểm sample SD ba seed và paired delta đúng, xuất bảng Additional Experiments riêng cùng prior/pool lineage. Hai allocation 1800s và 3600s mỗi job một device thành 1,5 device-hours. Loại job step trùng, tính retry, tính shared compute một lần và giữ riêng profile. Báo tổng đã biết khi thiếu accounting, tổng thời gian shard và elapsed, load và queue riêng, thời gian sinh với mẫu số tường minh, chi phí toàn pool trước giao và peak VRAM theo max.

### Implementation Phase 8 — Kiểm thử toàn tuyến và vận hành thí nghiệm

#### P18 — Kiểm thử end-to-end, runbooks và vận hành thật

**Files:** `tests/integration/test_cli_workflow.py`, `tests/gpu/test_end_to_end.py`, `scripts/uit_worker.sh`, `docs/runbooks/{uit,experiments,verification}.md`; modify `cli.py`, `uit/{worker,slurm}.py`; consumes tất cả.

**Kiểm tra toàn tuyến các lệnh đã tích hợp** `inventory/split/slots/segment/embed-train/prototypes/depth/score/generate/lock-pools/image-metrics/diagnostics/train/evaluate/pilot-plan/pilot-select/lock-config/experiment-matrix/report/cost-report/submit/status`. Tác vụ dài nhận shard/run ID/resume; worker không chứa bản sao thuật toán.

**Tests:** end-to-end fixture dùng pool kỹ thuật và quyết định ngân sách giả khi cần, GPU subset thật gắn smoke; stage/cost records có đủ provenance. API/class/mask/hash/test split sai fail trước compute. Slurm continuation tới completed phân biệt với clean stop. Commands trong runbook chỉ ghi sau chạy thật; dependency lock và profile chọn từ số đo thật.

**Vận hành sau khi được giao implementation:** preflight → environment setup → GPU smoke → inventory và split ảnh độc lập → Stage 1–2 trên unique slot sources, DINOv3 trên toàn Train thật và khóa shared artifacts → tích hợp Stage 3 R4.2 vào core (`P19–P22`) cùng parity 40 slot và classifier smoke (`P14–P15`) → người dùng duyệt dự toán và tiêu chí → official pilot theo đợt với baseline R4.2 và người dùng chọn candidate → final lock → kiểm tra pool chính thức và xử lý ngân sách thiếu → metric/classifier/test/report. Agent tự submit job trong phạm vi đã giao, không tự điền bất kỳ human decision nào. Code/test độc lập có thể tiếp tục khi compute dữ liệu thật đang chờ.

## Dependencies và bàn giao

Luồng triển khai ưu tiên `P01 → P02 → P05 → P06 → P03 → P04`, với preflight/setup trước GPU smoke. Code inventory/split có thể phát triển độc lập khi đủ đầu vào; `P07` cần P04/P06. Sau đó `P08 → P09 → P10 → P11 → P12 → P13` (đã hoàn tất cho kiến trúc G0 gốc). Chuỗi tích hợp Stage 3 mới chạy tuần tự `P19 → P20 → P21 → P22` từ nền `P09–P13`; trong khi đó Phase 6 classifier (`P14 → P15`) có thể phát triển độc lập ngay khi `P04/P12` đã đủ prerequisite. `P16` (official pilot) hội tụ từ `P12, P13, P15, P22`; tiếp theo `P17 → P18` theo dependency ghi từng package. Đây là song song kỹ thuật khi có đủ đầu vào, không yêu cầu tự spawn agent.

Mốc đã qua: preflight, môi trường, GPU smoke, inventory/UI-masked split lock, shared manifest Phase 4 C2 (`T076`, `T088–T090`), Phase 5 core G0 (`P09–P13`) và thực nghiệm Generation Refinement Round 1–4. Mốc tiếp theo: hoàn tất `P19–P22` (tích hợp R4.2 vào core + parity 40 slot) và `P14–P15` (classifier + resume), sau đó mở official pilot (`T077–T078`) với baseline R4.2, chốt experiment lock, khóa pool chính thức (`T079`, `T084`), chạy Stage 4–5 và bàn giao cuối (`T080`, `T087`, `T081`). Submit một job chưa phải hoàn tất experiment.

## Kiểm tra kế hoạch trước bàn giao

- Specs và các bổ sung (gồm Architecture Revision sau Round 4) đều có package/test tương ứng; ma trận truy vết ở cuối [tasks](tasks.md).
- Kiểu dữ liệu/schema sở hữu bởi `records.py`; package sau dùng lại interface package trước, matching helper không hard-code ablation.
- Plan không ấn định kết quả paper, threshold pilot tối ưu, số slot pilot cố định hoặc GPU profile chưa đo. Danh sách và giá trị thay đổi được duyệt trước toàn pilot. Mỗi đợt chỉ áp dụng các thay đổi đó lên baseline đã chọn.
- Đã tách model/API verification thực tế khỏi thuật toán/mock tests, tách quyết định ngân sách thật khỏi fixtures, và tách thực nghiệm trong `experimental/` khỏi core integration `P19–P22`.
- Trạng thái thực tế từng task được phản ánh trung thực trong [tasks.md](tasks.md); lượt Architecture Revision hiện tại chỉ cập nhật đồng bộ tài liệu, chưa triển khai code `P19–P22` hay chuyển Phase 6.
