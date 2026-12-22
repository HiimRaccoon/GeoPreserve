# GeoCERA Implementation Plan

> **For agentic workers:** Khi được giao triển khai, dùng skill `executing-plans` để thực hiện trực tiếp theo [tasks](tasks.md). Chỉ dùng `subagent-driven-development` nếu người dùng chọn delegation hoặc một chỉ dẫn áp dụng yêu cầu. Các checkbox trong tasks theo dõi công việc; tài liệu này không xác nhận code hoặc job đã chạy.

**Goal:** Xây code Stage 0–5 và vận hành toàn bộ thí nghiệm GeoCERA trên UIT, với pilot công bằng về ngân sách, xác nhận thủ công và báo cáo tái lập dùng cho paper.

**Architecture:** Python package với CLI theo stage và artifact schema/hash/lock bất biến. Thuật toán, model adapters, pool locks, telemetry và Slurm có interface riêng; dữ liệu liên kết bằng ID/hash thay vì trạng thái ẩn. Các phân tích bổ sung chỉ đọc artifact, giữ nguyên RQ1/RQ2 và ma trận experiment.

**Tech Stack:** Python 3.12, NumPy/Pillow/SciPy, PyTorch/torchvision, Transformers, Diffusers, SAM 2, LPIPS, pytest; stdlib `argparse`, JSON/JSONL/CSV, SQLite cho job registry. Phiên bản GPU/dependency/model revision chỉ khóa sau kiểm tra tương thích thực tế; đây chưa phải môi trường đã xác minh.

**Spec:** [docs/specs.md](specs.md), kèm [kiến trúc gốc](../GeoCERA_Architecture_Pipeline_VI.md) và hướng dẫn UIT trong `ssh_uit.md` (chỉ lưu local, không đưa lên GitHub). Specs là nguồn yêu cầu; plan quyết định file/interface và tasks là thứ tự thực hiện.

## Global Constraints

- Chỉ cập nhật tài liệu trong lượt hiện tại. Chưa kết nối/cài môi trường/sinh ảnh/nộp job.
- Giữ nguyên model và kiến trúc, RQ1/RQ2 và bảng chính Real Only/T/B1/B2/B3 dùng CE với 15 hoặc 18 lượt classifier. Additional Experiments của Stage 5 thêm 9 lượt, tổng 24 hoặc 27 lượt chính thức, chưa tính benchmark SOTA và pilot. Không thêm experiment để đo diagnostics/cost.
- Dataset gốc chỉ đọc. Người dùng xác nhận ngày 21/12/2026 rằng mỗi ảnh độc lập, không có ảnh trùng. Chia trực tiếp theo ảnh, bỏ phát hiện, gộp nhóm và duyệt gần trùng trước split.
- 124 nhãn; split theo ảnh bằng một RNG CPython 3.12 seed 42. Singleton gốc không augmentation; budget/slot theo specs.
- Model augmentation/prototype chỉ dùng train; pilot dùng Validation, không mở Test. Các tham số chính thức khóa chung ablation.
- Pilot lần lượt nhóm bằng chứng → tính khả thi/diện tích → diffusion; candidate list hữu hạn từng đợt, không Cartesian Product. Một classifier seed cố định được dùng chung pilot, ba seed cho chính thức.
- Classifier candidate cùng đợt dùng giao slot hợp lệ kỹ thuật và toàn train thật. Tỷ lệ hoàn thành kỹ thuật của từng candidate lấy trước giao; baseline sang đợt mới phải có run đúng giao mới.
- Người dùng chọn candidate và quyết định khi ngân sách chính thức thiếu. Pool nhận đầu ra hợp lệ và duy nhất. Slot thiếu được báo cáo, không tự sinh bù.
- Diffusion giữ độ phân giải nguồn, PNG lossless, Keep bằng byte b_a sau gain. Giữ precision/batch/scheduler của specs; OOM không cho phép âm thầm giảm batch/resize/đổi model.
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
  generation/policy.py, routing.py, color.py, composite.py, runner.py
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
| `PermissionMasks`, `Route`, `Proposal`, `TechnicalPool` | K/L/R+Li; requested/executed/gain/route; FloatRGB+inference metadata; valid/error/duplicate outputs |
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
| 5. Sinh ảnh, khóa pool và metric | P09, P10, P11, P12, P13 | Các lệnh sinh/khóa pool/metric và diagnostics được kiểm chứng. |
| 6. Classifier và phục hồi | P14, P15 | Smoke batch 128, forward/backward/optimizer step đạt, cùng checkpoint/resume và Test evaluator đã kiểm thử. |
| 7. Điều phối pilot và báo cáo | P16, P17 | Ngân sách, tiêu chí, mốc xác nhận và báo cáo sẵn sàng trước pilot thật. |
| 8. Kiểm thử toàn tuyến và vận hành thí nghiệm | P18 | End-to-end đạt, chạy pilot/chính thức qua các mốc quyết định đã thống nhất. |

Giữ nguyên ID P01–P18 để truy vết. Thực hiện theo thứ tự phase và phụ thuộc, không suy thứ tự từ số ID. Tại Phase 2, hoàn tất preflight thật T073 và setup T074 trước GPU smoke T024. T023 tạo script/setup và adapter trước khi thực hiện T074. Các task vận hành được áp dụng tại phase cần chúng, dù danh sách OPS đặt riêng trong tasks.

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

**Trước pilot thật.** Trong `experiments/pilot.py`, tạo `project_budget(rounds, smoke_rates) -> PilotBudget` và `check_submission(approval, request, usage) -> None`. Lập bảng theo mục 03.2 của specs, gồm baseline kế thừa, danh sách thay đổi hữu hạn toàn pilot, ảnh, lượt train, GPU-hours theo profile, trần tổng, dự phòng và quy tắc dừng. Sau khi đo throughput UIT, đề xuất số lượng slot theo trần đã dự toán, ưu tiên tập con cố định từ slot manifest. Báo độ phủ Tail/Medium, từng lớp đủ điều kiện, bốn mã yêu cầu A/B/C/D và cả hai trạng thái cờ thận trọng. Ghi lớp hoặc tình huống còn thiếu cùng giới hạn khi suy rộng lên toàn ngân sách. Khóa source/slot/noise seed dùng chung sau khi người dùng xác nhận. Trình cùng tiêu chí đánh đổi Tail F1, Medium F1, Macro-F1, tỷ lệ hoàn thành kỹ thuật và chi phí. Ghi hash, người xác nhận và thời điểm trong `experiments/locks.py`. Lệnh pilot-plan được phép xuất dự toán trước xác nhận.

Tại submit của P05, kiểm đúng hash, ID và cấu hình candidate, trần còn lại sau thực chi và phần đã đặt trước. Đặt trước chi phí trong cùng giao dịch registry để hai job không cùng tiêu phần còn lại. Áp dụng cả retry và continuation. Sau mỗi đợt, pilot-select chỉ nhập quyết định người dùng gắn với comparison lock, kể cả khi có một candidate vượt trội. Giữ nguyên quy tắc chọn checkpoint.

**Files:** `experiments/{pilot,locks}.py`, `tests/unit/test_pilot.py`, `tests/integration/test_pilot_rounds.py`; consumes P12/P13/P15.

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

**Vận hành sau khi được giao implementation:** preflight → environment setup → GPU smoke → inventory và split ảnh độc lập → Stage 1–2 trên unique slot sources, DINOv3 trên toàn Train thật và khóa shared artifacts → người dùng duyệt dự toán và tiêu chí → pilot theo đợt và người dùng chọn candidate → final lock → kiểm tra pool chính thức và xử lý ngân sách thiếu → metric/classifier/test/report. Agent tự submit job trong phạm vi đã giao, không tự điền bất kỳ human decision nào. Code/test độc lập có thể tiếp tục khi compute dữ liệu thật đang chờ.

## Dependencies và bàn giao

Luồng triển khai ưu tiên `P01 → P02 → P05 → P06 → P03 → P04`, với preflight/setup trước GPU smoke. Code inventory/split có thể phát triển độc lập khi đủ đầu vào; `P07` cần P04/P06. Sau đó `P08 → P09 → P10 → P11 → P12`; metrics P13 và classifier P14 phát triển độc lập sau các prerequisite của chúng; `P15` cần P05/P14; `P16` cần P12/P13/P15; `P17 → P18` theo dependency ghi từng package. Đây là song song kỹ thuật khi có đủ đầu vào, không yêu cầu tự spawn agent.

Mốc đầu tiên: preflight, môi trường, GPU smoke, inventory và split ảnh độc lập đã khóa. Sau P07/P08, chạy T076 để tạo shared manifest Stage 1–2 trước pilot. Mốc giữa: ảnh pilot từng đợt, comparison lock và báo cáo tỷ lệ hoàn thành kỹ thuật và chi phí; ảnh chính thức, RQ locks, metrics/diagnostics. Mốc cuối: checkpoints/test/ba-seed report + paper cost tables và log job. Submit một job chưa phải hoàn tất experiment.

## Kiểm tra kế hoạch trước bàn giao

- Specs và các bổ sung đều có package/test tương ứng; ma trận truy vết ở cuối [tasks](tasks.md).
- Kiểu dữ liệu/schema sở hữu bởi `records.py`; package sau dùng lại interface package trước, matching helper không hard-code ablation.
- Plan không ấn định kết quả paper, threshold pilot tối ưu hoặc GPU profile chưa đo. Danh sách và giá trị thay đổi được duyệt trước toàn pilot. Mỗi đợt chỉ áp dụng các thay đổi đó lên baseline đã chọn.
- Đã tách model/API verification thực tế khỏi thuật toán/mock tests, tách quyết định ngân sách thật khỏi fixtures.
- Khuyến nghị thực hiện trực tiếp theo `executing-plans` khi người dùng giao triển khai. Các file hiện tại là tài liệu để review; chưa có task implementation nào hoàn tất.
