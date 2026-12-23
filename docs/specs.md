<a id="tong-quan"></a>

# GeoCERA — Đặc tả hệ thống

Contrastive Evidence-Guided Region-Aware Diffusion Augmentation for Long-Tailed Image Geolocation

**C**ontrastive **E**vidence-guided **R**egion-aware **A**ugmentation

Ngày: 20/12/2026. Ngôn ngữ tài liệu và báo cáo cho người dùng: tiếng Việt.

**Đã duyệt kiến trúc và quy trình nền.** Sáu bổ sung dưới đây được trình review cùng [plan](plan.md) và [tasks](tasks.md) trước triển khai.

## Nguồn có thẩm quyền

1. Các quyết định người dùng trong phiên ngày 20/12/2026, ghi lại bên dưới.
2. [Kiến trúc nghiên cứu](../GeoCERA_Architecture_Pipeline_VI.md): thuật toán, công thức, model, prompt, tham số ban đầu và phương pháp báo cáo.
3. Tài liệu này: cách triển khai, lưu dữ liệu, vận hành và kiểm chứng các yêu cầu trên.
4. `ssh_uit.md` (hướng dẫn UIT chỉ lưu local, không đưa lên GitHub): thông tin kết nối và tài nguyên được ghi nhận. Kiểm tra lại cấu hình thực tế khi triển khai.

Giữ nguyên kiến trúc. Nếu phát hiện hai yêu cầu xung đột hoặc model không tương thích, báo rõ bằng chứng để người dùng quyết định; không âm thầm đổi thuật toán. Các giá trị được pilot lựa chọn thay thế giá trị đề xuất tương ứng trong cấu hình chính thức, không sửa lại lịch sử tài liệu gốc.

## Quyết định đã xác nhận

| Nội dung | Quyết định |
|---|---|
| Công việc trước mắt | Hoàn tất đồng bộ tài liệu sau Architecture Revision (tiếp nhận R4.2 cho Stage 3); chuẩn bị tích hợp core Stage 3 mới trước official pilot |
| Hiện trạng UIT | Đã thiết lập môi trường, khóa dataset UI-masked và shared artifacts Phase 4 C2; Phase 5 gốc (G0) đã kiểm chứng và Refinement Round 1–4 đã hoàn tất trong namespace `experimental/` |
| Dữ liệu đầu vào | Chỉ ảnh và label; không giả định có GPS, metadata địa điểm hoặc split cũ |
| Kiến trúc Stage 3 | Tiếp nhận **R4.2 — Bounded Adaptive Strength** làm kiến trúc Stage 3 đề xuất mới và baseline khởi đầu cho official pilot (chưa phải cấu hình siêu tham số cuối cùng; G0 được giữ để truy vết lịch sử và khả năng tái lập). B1/B2/B3 dùng chung generation backbone Stage 3 mới |
| Tham số nền R4.2 & Light-only | Xác nhận giữ nguyên `CFG`, `ControlNet Depth scale` và `gain` theo từng condition đúng với code thực thi R4.2 (`configs/base.json`); giữ nguyên hành vi `Light-only` của R4.2 làm baseline và ghi nhận vấn đề `illumination ratio` cần kiểm chứng trong quá trình integration; giữ không gian hiệu chuẩn `CFG` và `Road Strength` theo từng condition trong diffusion pilot (chưa chốt thêm hyperparameter) |
| Tiêu chí Parity R4.2 | CPU parity yêu cầu **bit-exact** (0 sai lệch). GPU parity **ưu tiên bit-exact**; nếu có khác biệt phải điều tra rõ nguyên nhân và báo cáo người dùng trước khi xác nhận `PASS` |
| Trạng thái triển khai Stage 3 | Phase 5 core gốc (G0) đã kiểm chứng; Round 1–4 đã hoàn tất trong `src/geocera/experimental/`; tích hợp kiến trúc R4.2 vào core (`P19–P22`) đang chờ triển khai |
| Dataset gốc | Người dùng xác nhận ngày 21/12/2026 rằng không có ảnh trùng, mỗi ảnh độc lập. Bỏ bước phát hiện, gộp nhóm và duyệt ảnh trùng trước split |
| UI Masking | Mẫu được duyệt ngày 22/12/2026. Che UI trên toàn dataset trước khi phát hành khóa split chính thức. Giữ nguyên phân bổ tập, image ID và slot đã chốt |
| C2 và routing | Caution chỉ giới hạn đường/vỉa hè khi margin ≤0. Bỏ Covered Scene khỏi routing. Giữ ngưỡng diện tích edit và inpaint 5% |
| Thời gian Slurm | Mỗi job tối đa 3 ngày, tức 72 giờ |
| Pilot | Sinh thử từ Train, đánh giá phân loại trên Validation; ưu tiên Tail F1 và Medium F1 |
| So sánh classifier pilot | Dùng giao slot hợp lệ kỹ thuật của các candidate trong cùng đợt. Báo tỷ lệ hoàn thành riêng từng candidate trước khi lấy giao |
| Pilot tuning | Thử tuần tự từng nhóm tham số, không Cartesian Product; được dùng một seed classifier cố định, chính thức vẫn ba seed |
| Chẩn đoán ablation | Bổ sung phân tích các slot cùng executed condition và global gain giữa B1/B2/B3, cùng chẩn đoán thay đổi quyền/strength/active steps theo lớp ngữ nghĩa, Tail/Medium và trạng thái StreetCLIP; không thêm lượt train |
| Computational Cost | Báo thời gian từng stage, thời gian sinh trung bình/ảnh, peak VRAM và tổng GPU-hours |
| Test | Độc lập hoàn toàn với pilot và lựa chọn tham số; chỉ đánh giá cuối cùng |
| Khóa tham số | Thực hiện sau pilot, trước experiment chính thức; dùng chung cho các ablation |
| Ảnh sinh | Pool gồm toàn bộ đầu ra hợp lệ kỹ thuật và duy nhất của từng phương pháp |
| Ngân sách thiếu sau kiểm tra kỹ thuật | Trình người dùng tại thời điểm đó; không tự sinh bù hoặc đổi chính sách |
| Vận hành cuối cùng | Agent triển khai code, tự nộp và theo dõi job UIT; người dùng kiểm tra ảnh sinh và metric |

## Mục lục

- [Tổng quan và quyết định đã xác nhận](#tong-quan)
- [Pipeline Stage 0–5](#pipeline)
- [Hợp đồng dữ liệu và tái lập](#data-contracts)
- [Pilot và khóa pool](#pilot-and-pools)
- [Vận hành UIT](#uit-operations)
- [Tiêu chí kiểm chứng](#verification)

## Luồng công việc và trách nhiệm

```mermaid
flowchart TD
    A[Kiểm kê ảnh và label] --> B[Che UI theo layout đã duyệt]
    B --> C[Khóa inventory PNG và ràng buộc split/slot đã chốt]
    C --> D[Pilot Train và Validation]
    D --> E[Người dùng chọn cấu hình từ metric và chi phí]
    E --> F[Khóa cấu hình chính thức]
    F --> G[Sinh các pool T và B1–B3]
    G --> H[Kiểm tra kỹ thuật và chốt pool unique]
    H --> I{Có ngân sách thiếu?}
    I -->|Có| J[Người dùng quyết định cách tiếp tục]
    J --> K[Khóa manifest RQ1 và RQ2]
    I -->|Không| K
    K --> L[Stage 4 báo cáo metric]
    K --> M[Stage 5 train và chọn checkpoint trên Validation]
    M --> N[Đánh giá cuối cùng trên Test]
```

Sau khi người dùng review specs và yêu cầu triển khai, agent thực hiện các thao tác kỹ thuật đã được giao mà không xin lại quyền nộp từng job. Các quyết định nghiên cứu thuộc người dùng gồm duyệt ngân sách và tiêu chí trước pilot, chọn candidate mỗi đợt và xử lý ngân sách thiếu. Chỉ dừng nhánh công việc phụ thuộc quyết định đang thiếu; công việc độc lập có thể tiếp tục.

## Implementation Phases

22 work package (18 package ban đầu `P01–P18` và 4 package tích hợp tinh chỉnh Stage 3 `P19–P22` thuộc Phase 5) được tổ chức thành 8 phase triển khai dưới đây. Các phase này chỉ sắp xếp việc xây và kiểm chứng phần mềm, giữ nguyên Stage 0–5 và ma trận thí nghiệm. Thứ tự chuẩn bị UIT và môi trường phải hoàn tất trước mọi GPU smoke. Job dữ liệu thật chạy khi code và các artifact đầu vào cần thiết đã đạt kiểm tra.

| Implementation Phase | Work packages | Đầu ra cần đạt |
|---|---|---|
| 1. Nền tảng phần mềm | P01, P02 | Core CLI, cấu hình, artifact và telemetry được kiểm thử. |
| 2. Chuẩn bị UIT và kiểm tra khả thi GPU | P05, P06 | Preflight thật → tạo môi trường/cache → GPU smoke. Có log model và diffusion trước khi chạy dữ liệu lớn. |
| 3. Khóa dữ liệu | P03, P04 | Inventory hợp lệ và split/slot theo ảnh độc lập đã khóa. |
| 4. Shared artifacts Stage 1–2 | P07, P08 | Chạy train thật, lưu mask, embedding/prototype/confuser, điểm vùng/cờ và depth nguồn với hash hợp lệ. |
| 5. Sinh ảnh, khóa pool, metric và tích hợp R4.2 | P09–P13 (core G0 đã xác minh), P19–P22 (tích hợp R4.2 vào core — pending) | Các lệnh sinh/khóa pool/metric/diagnostics gốc đã xác minh; tích hợp cấu hình phiên bản hóa, strength map B1/B2/B3, smoothing, Differential Diffusion, light-aware compositing, cache migration, smoke UIT và parity R4.2 trên 40 slot khóa trước official pilot. |
| 6. Classifier và phục hồi | P14, P15 | Smoke batch 128, forward/backward/optimizer step đạt, cùng checkpoint/resume và Test evaluator đã kiểm thử. Có thể phát triển độc lập khi prerequisite đã đủ. |
| 7. Điều phối pilot và báo cáo | P16, P17 | Ngân sách, tiêu chí, mốc xác nhận và báo cáo sẵn sàng trước official pilot (với baseline R4.2 đã tích hợp). |
| 8. Kiểm thử toàn tuyến và vận hành thí nghiệm | P18 | End-to-end đạt, chạy official pilot và ma trận chính thức qua các mốc quyết định đã thống nhất. |

## Phạm vi và điều kiện hoàn tất

Phạm vi gồm Stage 0–5, pilot, CLI, cấu hình, checkpoint/resume, Slurm, kiểm thử và xuất báo cáo.

Hoàn tất khi code có thể tái tạo thí nghiệm từ dữ liệu gốc và các đầu vào do người dùng xác nhận, các job thực tế có nhật ký, báo cáo liên kết được tới manifest/cấu hình/checkpoint, và mọi ô kết quả còn thiếu có trạng thái cùng lý do. Không coi điểm F1 tăng là điều kiện để tuyên bố code đúng; hiệu quả nghiên cứu phải được đo.

---

<a id="pipeline"></a>

## 01 — Đặc tả pipeline GeoCERA

### 1. Quy tắc triển khai chung

Áp dụng thuật toán và các bảng cấu hình trong [kiến trúc gốc](../GeoCERA_Architecture_Pipeline_VI.md), mục II–IX. Các hằng số trong đó là cấu hình khởi đầu. Chỉ những tham số được ghi rõ trong kế hoạch pilot mới được thử; cấu trúc mô hình, ý nghĩa ablation và giao thức đánh giá giữ nguyên.

Triển khai bằng Python 3.12, với CLI cho từng stage. Khóa phiên bản thư viện, revision trọng số và tiền xử lý sau khi kiểm tra tương thích trên UIT. Không ghi kết quả kiểm tra tương thích khi chưa chạy thực tế.

Mỗi lệnh nhận cấu hình tường minh và ghi cấu hình đã resolve vào run. Mọi stage xác minh artifact đầu vào trước khi xử lý. Chỉ nhận artifact hoàn tất và đúng fingerprint theo [hợp đồng dữ liệu](#data-contracts).

CLI tối thiểu có các nhóm tác vụ: `inventory`, `split`, `slots`, `segment`, `score`, `generate`, `lock-pools`, `image-metrics`, `train`, `evaluate`, `report`, `submit`, `status`. Đây là tên chức năng bắt buộc; entry point cụ thể được chốt khi viết code. Tác vụ dài hỗ trợ chọn shard hoặc run ID và tiếp tục run dở.

Mỗi package đăng ký và kiểm thử lệnh thuộc phạm vi của mình ngay khi hoàn thành. Với thư viện dùng chung, kiểm qua lệnh gọi nó. Kiểm cả đầu ra và mã thoát khi đầu vào sai. P18 kiểm thử toàn tuyến các lệnh đã tích hợp.

### 2. Stage 0 — Inventory, split và slot

#### Đầu vào và xử lý

- Dataset nguồn chỉ đọc, gồm ảnh và label. Kiểm kê cách tổ chức thực tế trước khi viết bộ nạp; không suy diễn label từ cấu trúc chưa kiểm tra.
- Decode đúng EXIF, chuyển RGB; lưu kích thước, nhãn, đường dẫn tương đối và hash pixel. Ảnh lỗi hoặc label không xác định phải được báo theo từng file trước khi khóa inventory.
- Nếu có ID lớp hợp lệ 0–123 thì giữ nguyên; nếu chỉ có tên thì đánh số theo thứ tự UTF-8 tăng dần. Ánh xạ tên dùng cho prompt phải tách khỏi tên thư mục và được lưu rõ.
- Theo xác nhận của người dùng ngày 21/12/2026, mỗi ảnh gốc là một đơn vị độc lập. Chia trực tiếp ảnh theo lớp, không có bước đề xuất, gộp hay duyệt ảnh trùng trước split.
- Trong từng lớp, sắp ID ảnh theo chuỗi rồi xáo trộn bằng một RNG CPython 3.12 `random.Random(42)` khởi tạo một lần, duyệt lớp theo ID tăng dần. Với `m` ảnh, dùng `(m - 2h, h, h)` khi `m >= 3`, `h = max(1, (m + 5) // 10)`; với `m = 1` dùng `(1,0,0)`, `m = 2` dùng `(1,0,1)`.
- Sau split, tính số ảnh thật `n_c`, nhóm Head ≥100, Medium 20–99, Tail 1–19; khóa nhóm trước augmentation. Mỗi lớp phải còn ảnh train.

#### Ngân sách

`N_c` là số ảnh thật toàn lớp trước split. `n_c` là số ảnh thật trong train sau split.

| Điều kiện | Slot bổ sung |
|---|---:|
| `N_c = 1` | 0 |
| `N_c > 1`, `1 <= n_c <= 19` | `4 * n_c` |
| `20 <= n_c <= 99` | `100 - n_c` |
| `n_c >= 100` | 0 |

Singleton gốc là lớp có đúng một ảnh thật trước split, tức `N_c = 1`.

Phân nguồn theo các vòng hoán vị đầy đủ và phần dư, dùng seed con đúng quy tắc gốc. Mỗi slot có nguồn cố định dùng chung T/B1/B2/B3. Các số 49.997 ảnh, 2.377 ảnh bổ sung và 63 lớp đủ điều kiện là mốc tham khảo, không phải assert buộc manifest phải khớp.

#### Điều kiện ra

Khóa inventory, nhãn, split, nhóm lớp Head/Medium/Tail, ngân sách và slot. Mỗi ID ảnh chỉ thuộc một split. Tất cả stage sinh dữ liệu chỉ nhận source nằm trong train đã khóa.

#### UI Masking trước khi phát hành khóa split chính thức

1. Khảo sát hai kích thước 1536×662 và 1030×703 từ ảnh UIT. `configs/ui-masking.json` ghi tọa độ gốc, hình tròn cho la bàn/fullscreen/report, hình viên nang cho zoom và hai vùng xám sẵn có bên phải. `geocera ui-preview` xuất trước/sau ở kích thước gốc để người dùng duyệt.
2. Sau xác nhận, `geocera ui-mask-dataset --apply` đọc dataset gốc và xuất cây PNG RGB vào `/datastore/binhvp/BuiTrongTan/data/Geo`. Chỉ thay pixel trong mask mới bằng RGB `(128,128,128)`. Giữ nguyên phần còn lại, kể cả hai vùng xám sẵn có, và dừng nếu gặp kích thước không có layout.
3. Che xong toàn bộ ảnh rồi phát hành inventory và split lock mới. Giữ nguyên các byte của label map, split, class summary và slot plan. Inventory cập nhật đường dẫn PNG, pixel hash, file checksum, checksum nguồn và hash layout. Lock mới trỏ về khóa nguồn và layout đã dùng. Khóa nguồn và các ảnh gốc giữ nguyên. Các pipeline chính thức dùng cùng inventory đã che cho Train, Validation và Test.

### 3. Stage 1 — Phân vùng ngữ nghĩa

Chạy GroundingDINO Base và SAM 2.1 Hiera Large theo mục III của kiến trúc. Xử lý từng dòng prompt riêng, giữ nguyên prompt ngữ nghĩa. Cấu hình GroundingDINO được cập nhật theo yêu cầu người dùng như sau.

| Tham số | Cấu hình |
|---|---|
| Checkpoint / backbone | `IDEA-Research/grounding-dino-base` / Swin-B |
| Trọng số và huấn luyện | Pretrained, frozen, không fine-tune |
| Precision / device | FP32 / CUDA |
| Resize | Giữ tỷ lệ, cạnh ngắn mục tiêu 800, cạnh dài tối đa 1333 |
| Box / text threshold | 0,35 / 0,25 |
| NMS | Class-aware, cùng nhãn, IoU 0,50 |
| Bounding box | XYXY theo kích thước ảnh gốc trước khi đưa vào SAM |
| Cache | Lưu để tái sử dụng khi input hash, model revision và scientific config liên quan khớp |

Mục đích giảm ngưỡng là hạn chế bỏ sót biển báo, biển số, chữ viết và vạch đường nhỏ. Kiểm tra kết quả phân vùng thực tế trước khi kết luận hiệu quả. SAM 2.1 giữ một mask/box, logit > 0 và trả mask về kích thước gốc. Quy tắc bảo vệ T1 và bán kính nở biên giữ theo kiến trúc.

Mỗi đối tượng lưu tier, label, box XYXY, detector score, mask và ID ổn định. Tách hai lượt GroundingDINO cho `road marking` và `lane marking`. Kiểm tra mask T1 liên quan đến vạch theo quy tắc hình học và màu sơn ở mục III của kiến trúc. Giữ các mask không đủ điều kiện coi là mặt đường, các unknown khác, biển báo, chữ và vùng T1 còn lại. Sau khi kiểm tra mới hợp và nở T1 theo công thức gốc. Mask T1 rỗng do SAM dùng box làm đầu vào kiểm tra hoặc giữ box với nhãn khác. Nếu kiểm tra loại hết pixel của một ứng viên trùng mặt đường, ghi lý do và số pixel trước/sau.

Phase 4 chỉ đọc lock của dataset đã qua UI Masking. Hợp toàn bộ mask UI với vùng Keep, kể cả hai vùng xám sẵn có. Cache mask đổi khi geometry UI đổi, kể cả khi hash pixel vô tình trùng.

Model đóng băng. Lấy tập `source_id` duy nhất từ slot manifest Train đã khóa để chạy GroundingDINO, SAM 2.1, StreetCLIP và depth nguồn. Với lớp Medium có 90 ảnh Train và 10 nguồn được phân slot, bốn model này chỉ xử lý 10 nguồn. Nếu một nguồn có bốn slot, chuẩn bị artifact theo nguồn một lần rồi dùng lại. DINOv3 vẫn lấy embedding trên cả 90 ảnh của lớp và toàn bộ Train thật của 124 lớp. Mask nội thất và đường hầm chỉ phục vụ chẩn đoán và phân tích. Routing áp dụng C2 và các điều kiện ở mục 5.

### 4. Stage 2 — Confuser và điểm bằng chứng

#### DINOv3

Tính embedding từ toàn bộ train thật, gồm cả head và singleton. Dùng DINOv3 ViT-B/16, CLS 768 chiều, preprocessing và chuẩn hóa hai bước đúng mục IV.2. Lưu prototype mỗi lớp, top 5 confuser và cosine; dùng top 1, hòa chọn ID nhỏ hơn. Không gọi đây là confuser đã được chứng minh bằng lỗi classifier.

#### StreetCLIP

Với mỗi source ID duy nhất trong slot manifest, tính cosine trên đủ 124 prompt quốc gia bằng StreetCLIP, không dùng softmax. Giữ nhãn thật dù dự đoán sai. Lưu top 1 và các cờ thận trọng chung B1–B3.

Chấm vùng có khả năng sửa sau khi trừ các vùng cấm. Vùng lớn hơn 25% được tách theo lưới 3×3; vùng dưới 0,25% được xử lý thận trọng. Mỗi lần blur một vùng trên ảnh gốc, không blur nối tiếp lên ảnh đã sửa.

Tính cả target-only B2 và target–confuser B3. Với mỗi vùng, dùng seed con cố định theo ID ảnh và ID vùng để lấy mẫu đồng đều, không hoàn lại, tối đa 8 độ dịch nguyên pixel. Bỏ độ dịch gốc và yêu cầu mask sau dịch nằm trọn trong ảnh. Cho phép giao T1 và giao một phần với mask gốc. B2/B3 dùng cùng vị trí. Lưu độ dịch, IoU với mask gốc, kết quả và lý do thiếu đối chứng. IoU phục vụ phân tích, không dùng làm ngưỡng lọc. Có ít nhất 4 đối chứng mới tính ngưỡng phân vị 90% và `u` theo kiến trúc.

| Điều kiện | Giới hạn bằng chứng |
|---|---|
| `u > 1` | Keep |
| `0.5 < u <= 1` | Light only |
| `u <= 0.5` | Theo trần ngữ nghĩa |
| Quá nhỏ hoặc thiếu đối chứng | Tối đa Light only ở B2/B3 |

B1 áp dụng semantic prior và cờ chung. B2 áp dụng thêm quyền theo điểm target-only và B3 theo điểm contrastive. Giới hạn Light only do vùng XAI quá nhỏ hoặc thiếu đối chứng áp dụng riêng cho B2/B3. Trong paper, mô tả B1 là bỏ quyết định XAI theo vùng. Tín hiệu StreetCLIP cấp ảnh vẫn được dùng cho cờ chung.

Cờ chung dùng C2 ở IV.4. Chỉ margin không dương giới hạn đường/vỉa hè tới Light only. Vẫn ghi confuser yếu và StreetCLIP top-1 sai phục vụ phân tích. Nếu không có điểm hợp lệ hoặc mọi độ lớn điểm B3 dưới ngưỡng, giới hạn mọi ứng viên tối đa Light only cho cả B1–B3. Lỗi inference/NaN làm tác vụ thất bại.

B1 dùng trần ngữ nghĩa và cờ chung, không dùng quyết định theo điểm từng vùng. B2 dùng target-only, B3 dùng contrastive; lưu chung artifact điểm để tái sử dụng.

### 5. Stage 3 — Lập route, bản đồ cường độ thích ứng, Differential Diffusion và ghép ảnh

> **Phân biệt trạng thái triển khai:** Core hiện hành (`src/geocera/generation/`, `src/geocera/models/diffusion.py`) triển khai kiến trúc gốc G0 (global strength trên $E=L\cup R$) và đã được kiểm chứng ở Phase 5 gốc. Kiến trúc cập nhật **R4.2** đã được kiểm chứng ở namespace thử nghiệm (`src/geocera/experimental/round3.py`, `src/geocera/experimental/round4.py`) trên 40 slot B3 khóa; việc tích hợp vào core (`P19–P22`) đang ở trạng thái **pending** và phải hoàn tất cùng kiểm thử parity trước official pilot.

#### Mask, route và effective diffusion support

Tạo ba mask rời nhau `K/L/R` phủ kín ảnh gốc. Quyền cuối là mức thấp nhất của trần theo đối tượng/điều kiện, cờ chung (C2 & uninformative) và bằng chứng vùng; B1 bỏ thành phần cuối. T1, người, xe, núi, đất, vùng chưa biết và toàn bộ UI đã che luôn Keep. Mặt tiền/cây tối đa Light only. Trời/mây được Inpaint; đường/vỉa hè chỉ được Inpaint ở B/C/D khi các giới hạn khác cho phép.

Trừ toàn bộ UI đã che khỏi L/R, vùng bị blur và mọi mask đối chứng. Mẫu đối chứng lấy đều trên tập độ dịch còn hợp lệ. Sau gain và sau ghép, giữ nguyên byte RGB từ ảnh nguồn đã che trên UI, kể cả T và exposure fallback. Kiểm điều này sau khi đọc lại PNG synthetic.

Lập yêu cầu A/B/C/D theo vòng và cân bằng đúng V.2. Mỗi nguồn tail có bốn yêu cầu khác nhau. Các phương án dùng chung yêu cầu và seed noise theo slot; mã thực thi có thể khác do mask khác. Lưu cả hai mã.

Nếu một pixel có nhiều vùng cùng quyền Light only, chọn detector score cao nhất rồi region ID nhỏ nhất khi bằng điểm. Detector score chỉ dùng để phân xử tất định. Mỗi pixel `L` thuộc đúng một `L_i`. Tính hệ số $h_i$ trên mask đã phân tách và bỏ qua mask rỗng.

Kiểm tra diện tích `E = L ∪ R`, diện tích loại vùng thuộc R, điều kiện sáng của D và khả năng còn pixel sau đưa về latent. Điều kiện sáng của D là $\operatorname{median}(Y')>0.25$, tính trên toàn ảnh nguồn trước gain với $Y'=0.2126R'+0.7152G'+0.0722B'$ từ sRGB chuẩn hóa về $[0,1]$. Exposure gain và Light only fusion đều dùng RGB tuyến tính. Ngưỡng tối thiểu của E và R đúng loại đều là 5%. Covered Scene chỉ phục vụ phân tích. Thử mã khác theo hoán vị nguồn đã lưu; chỉ chọn exposure fallback khi không có điều kiện khả thi trước sinh.

**Phân biệt routing eligibility với effective diffusion support:** Routing quyết định dựa trên bản đồ quyền `K/L/R`. Sau khi xây dựng Strength Map và hạ độ phân giải sang lưới latent $S_{\mathrm{lat}}$, nếu một slot có `route == "diffusion"` nhưng $\max(S_{\mathrm{lat}}) \le 0$ (ví dụ mọi vùng $R$ là mặt đường có $u_i = \tau_{\mathrm{light}}$ hoặc bị triệt tiêu dưới ngưỡng nhiễu $10^{-5}$ ở lưới latent), hệ thống xử lý đây là trường hợp biên có kiểm soát: ghi `effective_active_steps = 0`, `zero_effective_support = true`, bỏ qua vòng lặp U-Net và trả ảnh tham chiếu $b_a$ ở nhánh diffusion (không tự chuyển sang `exposure_only` do ảnh xấu, lỗi inference hay điểm metric thấp).

#### Chính sách cường độ theo phương pháp (Bounded Adaptive Strength — R4.2)

Cấu hình Stage 3 phải phiên bản hóa tường minh (`generation_mode`: `legacy_global_g0` để giữ khả năng tái lập G0, và `adaptive_differential_r4_2` cho kiến trúc hiện hành). Trong `adaptive_differential_r4_2`, cả **B1, B2 và B3 dùng chung toàn bộ backbone và siêu tham số Stage 3** (semantic bounds, $\gamma$, smoothing, Differential Diffusion, scheduler, prompt G1, per-condition CFG `[6.5, 7.0, 7.0, 7.5]`, ControlNet depth scale `[0.85, 0.90, 0.90, 1.00]`, exposure gain `[0.80, 0.68, 0.42, 0.18]` và light-aware compositing):

- **B1 (Semantic Prior):** không truy cập $u_i^{(2)}$ hay $u_i^{(3)}$; gán tường minh $s_i = s_{\max}(c_i)$ cho mọi vùng $R$ hợp lệ (chính sách semantic-only, không phải missing-evidence fallback).
- **B2 (Target-Only Evidence):** chỉ đọc $u_i^{(2)}$ cho cả quyền vùng và điều biến cường độ; cấm đọc $u_i^{(3)}$.
- **B3 (Full GeoCERA):** chỉ đọc $u_i^{(3)}$ cho cả quyền vùng và điều biến cường độ.
- **Công thức cho vùng $i \in R$ của B2/B3:** $u_{\mathrm{norm},i} = \operatorname{clip}(u_i / \tau_{\mathrm{light}}, 0, 1)$ với $\tau_{\mathrm{light}} = 0.5$ (khớp `light_boundary` Stage 2), và $s_i = s_{\min}(c_i) + (s_{\max}(c_i) - s_{\min}(c_i)) \cdot (1 - u_{\mathrm{norm},i})^\gamma$ với $\gamma = 1.0$.
- **Khoảng chặn ngữ nghĩa khởi đầu (trước smoothing):** `sky`: `[0.45, 0.80]`, `cloud`: `[0.45, 0.80]`, `road`: `[0.00, 0.35]`, `sidewalk`: `[0.00, 0.30]`; `Keep`, `Light only`, UI và mọi nhãn ngoài danh sách luôn có strength `0.00`.
- **Xây dựng bản đồ mức pixel $S_{\mathrm{raw}}$ (FP32, kích thước $H \times W$):** chỉ áp dụng trên pixel $R$; khi nhiều vùng $R$ giao nhau lấy giá trị nhỏ nhất (bảo thủ). Mọi pixel ngoài $R$ nhận chặt `0.0`.
- **Runtime validation — phân biệt missing evidence hợp lệ và lỗi dữ liệu:** Stage 2 đã hạ vùng `too_small`/`insufficient_controls` xuống tối đa `light_only`. Nếu một vùng có `na_reason` hợp lệ xuất hiện ở bước tính strength của B2/B3, không được mặc định $u=0$ mà phải gán trực tiếp $s_i=0.0$ cho mọi nhãn qua nhánh thiếu điểm. Điểm hợp lệ với $u_{\mathrm{norm}}=1.0$ vẫn đi qua công thức và cho $s_i=0.45$ với trời/mây. Ngược lại, nếu $u_i$ là `NaN`, `Inf` hoặc `None` khi `na_reason is None` trên vùng `inpaint` của B2/B3, validator **bắt buộc ném lỗi thực thi** (không được âm thầm gán `0.0` để che giấu lỗi).

#### Làm mượt không gian Neumann và Differential Diffusion

- **Neumann Zero-Flux Spatial Smoothing ($S_{\mathrm{raw}} \to S_{\mathrm{smooth}}$):** áp dụng stencil 5 điểm (lân cận 4-liên thông) với $\alpha = 0.24$ trong hai loại miền độc lập được dựng **theo đúng bản đồ quyền của từng phương pháp $m \in \{\text{B1}, \text{B2}, \text{B3}\}$** (không dùng lẫn quyền B3 cho B1/B2): (i) miền hợp nhất $M_{\mathrm{sky}}^{(m)} = (\text{sky}\cup\text{cloud})\cap R^{(m)}$ với `sky_steps = 600`, và (ii) từng đối tượng đường/vỉa hè theo `parent_region_id` trên $M_p^{(m)} = (\text{parent}_p \cap R^{(m)})\setminus M_{\mathrm{sky}}^{(m)}$ với `road_steps = 160`. Biên ngoài miền có thông lượng bằng 0; bắt buộc kiểm chứng $\max_{p\notin R^{(m)}} S_{\mathrm{smooth}}(p) == 0.0$ và không làm suy yếu biên địa lý, T1, `Keep`, `Light only` hay UI.
- **Mask và hình học latent:** giữ nguyên độ phân giải gốc (`1536×662 → 1536×664`, `1030×703 → 1032×704`); reflection-pad cạnh phải/dưới cho $b_a$ và depth; constant-pad $S_{\mathrm{smooth}}$ bằng `0.0`, $M_{\mathrm{edit}} = (S_{\mathrm{smooth}} > 0)$ bằng `False` và `keep` bằng `True`. Không tự resize khi thiếu VRAM.
- **Hợp đồng Differential Diffusion:**
  - Hạ $S_{\mathrm{smooth}}$ đã pad về lưới latent $(H'/8, W'/8)$ bằng nội suy `mode="area"`, đưa giá trị $\le 10^{-5}$ về `0.0` để thu $S_{\mathrm{lat}}$.
  - Dùng SD1.5 Inpainting 9 kênh (`4` latent nhiễu + `1` mask nhị phân $M_{\mathrm{lat}}=(S_{\mathrm{lat}}>0)$ + `4` `masked_latent = VAE(b_a * (1 - M_edit))`) và ControlNet Depth 4 kênh (`guess_mode=False`), DPM-Solver++ với $N=50$ bước lưới trước khi áp strength.
  - Tính $s_{\mathrm{top}} = \max(S_{\mathrm{lat}})$, $N_{\mathrm{act}} = \max(1, \lfloor N \cdot s_{\mathrm{top}} \rfloor)$ (hoặc `0` nếu $s_{\mathrm{top}}\le 0$), cắt lịch từ chỉ số $N - N_{\mathrm{act}}$, ngưỡng kích hoạt bước $k$ là $\tau_k = (N_{\mathrm{act}} - k)/N$ và mask hoạt động $A_k = (S_{\mathrm{lat}} \ge \tau_k - 10^{-6})$. Ghi nhận đúng quy tắc làm tròn: ở $N=50$, $s=0.45$ đồng nhất cho `22` bước hoạt động (không phải `23`), và ghi tách biệt `pixel_max_active_steps`, `inpaint_mean_steps` với `latent_active_steps`.
  - Dùng một tensor nhiễu chuẩn $\epsilon$ duy nhất từ `noise_seed`; ở bước $k < N_{\mathrm{act}}-1$ ghim vùng chưa kích hoạt bằng $z^{(k+1)} = A_k \odot \hat{z}^{(k+1)} + (1 - A_k) \odot \operatorname{add\_noise}(z_0, \epsilon, t_{k+1})$, sau bước cuối ghim $z^{(N_{\mathrm{act}})} = M_{\mathrm{lat}} \odot \hat{z}^{(N_{\mathrm{act}})} + (1 - M_{\mathrm{lat}}) \odot z_0$. Bắt buộc kiểm thử hồi quy trường hợp biên $0 < S_{\mathrm{lat}} < \tau_{N_{\mathrm{act}}-1} = 1/N$ (strength dương vượt $10^{-5}$ nhưng nhỏ hơn ngưỡng kích hoạt cuối cùng), đối chiếu tường minh hành vi giữa `mask_any` ($M_{\mathrm{lat}}$) và `active_k` ($A_{N_{\mathrm{act}}-1}$) tại bước khử nhiễu cuối cùng.
  - U-Net/ControlNet/text encoder FP16; VAE, chuẩn bị Strength Map, ghép pixel và metric FP32; tắt TF32. Tất cả model Stage 1–4 đóng băng.
  - Prompt G1 không chứa tên quốc gia; kiểm chứng bằng tokenizer SD1.5 thật dưới giới hạn 77 token cho cả positive và negative theo từng điều kiện.
  - Lưu ý biên khối latent $8\times 8$: vì nội suy `area` gộp pixel trong ô $8\times 8$, ô latent vắt biên `R/K` hoặc `R/L` có $S_{\mathrm{lat}} > 0$ nên không khẳng định bất biến tuyệt đối ở không gian latent; tính chất `Keep pixel error == 0` được đảm bảo bắt buộc tại bước ghép pixel cuối cùng.

#### Light-aware Compositing và kết thúc Stage 3

- Tính ảnh tham chiếu `b_a` bằng gain trong RGB tuyến tính; mọi phép ghép chạy trong RGB tuyến tính FP32.
- Vùng `L` tính tỷ số độ sáng thấp tần $h_i \in [0.80, 1.20]$ riêng trên từng `L_i` không rỗng; không nhận texture sinh trực tiếp.
- **Biên địa lý vs biên lưới XAI $3\times 3$:** biên địa lý dùng bán kính $r = \max(2, \operatorname{round}(0.004\min(H, W)))$ (`3px`). Tại biên nhân tạo của lưới XAI $3\times 3$ giữa các ô thuộc cùng `parent_region_id` (`tile is not None`), tính khoảng cách geodesic 8-liên thông trong `R ∩ parent_mask` tới bán kính $r_{\mathrm{grid}} = 24\text{ px}$: biên `R–K` làm mềm về `b_a` (`T`), biên `R–L` lan truyền $h_i$ từ ô `L` kề biên để làm mềm về ảnh tham chiếu nhận thức ánh sáng $\operatorname{clip}(h_{\mathrm{prop}}\, b_a, 0, 1)$ và dùng cầu nối `R–L` cùng đối tượng cha để tránh sụt về `b_a` thô dọc đường cắt. Tuyệt đối không rò rỉ qua biên đối tượng địa lý, T1, `Keep` hay UI.
- **Chính sách `Light-only` ($L$) dưới $S_L = 0$ (đã xác nhận làm baseline):** Differential Diffusion đặt $S_L=0$ ở mức pixel. Ô latent hoàn toàn ngoài vùng khử nhiễu theo latent nguồn thêm nhiễu ở các bước trung gian và về $z_0$ ở bước cuối. Ô latent vắt qua biên với $R$ có thể tham gia khử nhiễu tùy strength sau lấy trung bình diện tích. Trong Round 5 trên B/D, $h_i$ trung bình theo pixel khoảng $0.942$ và sai lệch sáng chủ yếu đến từ tái tạo VAE. Giữ nguyên hành vi `Light-only` của R4.2 làm baseline tích hợp, đồng thời bắt buộc kiểm chứng và ghi nhận định lượng phân bố illumination ratio $h_i$ trong quá trình integration (`T095`, `T102`).
- Chuyển sRGB 8 bit, chép trực tiếp byte `b_a` lên toàn bộ `K` và byte ảnh nguồn đã che lên UI, lưu PNG lossless cùng kích thước nguồn và đọc lại kiểm chứng `Keep pixel error == 0`, bảo toàn UI, kích thước, nhãn, pixel hữu hạn và trùng pixel. T chỉ lấy `b_a` theo gain thực thi của slot B3, không chạy diffusion.
- Sửa lỗi kỹ thuật và chạy lại đúng cấu hình. Slot không có đầu ra hợp lệ và duy nhất được ghi `unfilled`. Pool được chốt theo [quy tắc khóa pool](#pilot-and-pools).

### 6. Stage 4 — Sáu metric mô tả ảnh

Chỉ đọc manifest đã khóa. Báo ba LPIPS: nguồn–augmentation, cặp cùng lớp, cặp cùng nguồn; cùng DINOv3 cosine, depth consistency và Keep pixel error, đúng mục VI. DINOv3 cosine dùng cùng backbone và preprocessing của Stage 2 (mục IV.2 kiến trúc).

Fit bản sao 768×384 khi tính LPIPS; giữ nguyên file pool. Mỗi cặp không thứ tự tính một lần. Tổng hợp trong lớp rồi trung bình không trọng số theo lớp; intra-source tổng hợp qua nguồn trước. Báo riêng Tail/Medium, số phần tử hợp lệ, NA và fallback. Báo toàn pool và nhánh diffusion; đối chiếu nhánh diffusion dùng giao slot diffusion.

Keep pixel error so với `b_a` sau gain, sau khi ghi/đọc PNG, mong đợi bằng 0. T và exposure fallback không có K cho metric này, ghi NA và kiểm tra riêng ảnh bằng tham chiếu. Depth consistency dùng miền hợp lệ ngoài trời/mây nguồn, chuẩn hóa riêng P2–P98 theo mục VI; miền rỗng hoặc khoảng không dương ghi NA.

Real Only không có sáu metric augmentation. Stage 4 không sửa manifest, không chọn ảnh và không kích hoạt tái sinh. Một pool chỉ tính metric một lần, không nhân theo ba seed classifier.

Các chỉ số bổ sung như `LPIPS(T → Synthetic)`, `grid_residual`, `road_texture_ratio`, `strength_distribution` và `active_denoising_steps` chỉ là công cụ chẩn đoán Stage 3; chúng không thay thế sáu metric chính thức ở trên và không được dùng để lọc ảnh hay tái sinh sau khi pool đã khóa.

### 7. Stage 5 — Classifier và đánh giá

Dùng đầy đủ cấu hình mục VII: EfficientNet-B0 ImageNet-1K V1, head 124, fine-tune toàn bộ, input fit 896×384 letterbox, 20 epoch, batch 128, FP32, AdamW và scheduler theo bước. Bảng chính RQ1/RQ2 dùng CE không trọng số. Không tự giảm batch, thêm augmentation trực tuyến, weighted sampler, AMP hoặc TF32.

Tạo ba seed classifier khác nhau, rút không hoàn lại từ 1 đến 2408, gồm cả hai đầu, bằng bộ sinh Python riêng khởi tạo seed 42. Dùng `random.Random(42).sample(range(1, 2409), 3)` và lưu danh sách một lần cho experiment chính thức. Cùng seed khởi tạo cùng head và dùng cùng quy tắc shuffle; mỗi run có model/optimizer/scheduler mới. Sắp tập train theo ID ổn định trước sinh hoán vị; trường hợp tập train khác số lượng không được tuyên bố thứ tự ảnh hoàn toàn giống nhau.

Validate mỗi epoch. Chọn checkpoint theo Validation Macro-F1 chưa làm tròn, hòa chọn epoch sớm hơn. Quy tắc này áp dụng cả classifier pilot; ưu tiên Tail/Medium là quy tắc chọn cấu hình giữa các candidate, không thay tiêu chí chọn checkpoint.

Ma trận nhầm lẫn 124×124 được tính trước khi lọc nhóm. Chỉ trung bình F1 qua lớp có support thật trong split đang đánh giá; nhóm rỗng là NA. Dự đoán sang lớp không có support vẫn được tính trong ma trận. Báo Tail, Medium, Macro, Head F1 và số lớp/ảnh tương ứng.

Mỗi run chính thức đánh giá test một lần bằng checkpoint tốt nhất. Báo ba seed, trung bình ± SD mẫu theo %, chênh lệch ghép cặp theo điểm phần trăm. Không dùng test để chỉnh cấu hình hoặc chọn checkpoint.

#### Additional Experiments

- **Real Only + LA và GeoCERA (B3) + LA.** Hai run family dùng đúng train manifest của Real Only và B3 trong RQ1. B3 + LA dùng cùng ảnh, nhãn và hash pool RQ1. Tính prior từ số bản ghi từng lớp trên manifest thực tế của mỗi family, kể cả ảnh synthetic thực nhận ở B3. Khóa vector prior dương đủ 124 lớp, tử số, mẫu số, hash manifest và `tau=1.0`. Chỉ cộng `tau * log(prior)` vào logits trước CE ở bước train. Tính Validation Macro-F1 và các metric Test từ raw logits. Resume phải xác minh cả prior lock và cấu hình loss. [Menon et al., mục 5.1 và 5.3](https://arxiv.org/pdf/2007.07314)
- **Photometric RandAugment.** Sau khóa pool B3 của RQ1, lập kế hoạch theo đúng giao thức class/source/slot của toàn bộ pool B3 hợp lệ và duy nhất thực nhận ở RQ1. Mỗi slot dùng ảnh nguồn Train thật đã che UI và cùng nhãn. Dùng đúng năm phép Brightness, Contrast, Color, Sharpness, AutoContrast, đề xuất `N=2, M=9` và 31 mức theo mục VII.2 kiến trúc. Hai lượt lấy mẫu đều, độc lập, có hoàn lại. Bốn phép có cường độ dùng hệ số 0,73 hoặc 1,27 với dấu đều, AutoContrast dùng cường độ cố định. Sinh một lần, khóa pool PNG cùng độ phân giải, giữ byte RGB trên mọi vùng UI đã che. Ghi hash input/output/layout, seed theo slot, thứ tự phép và hệ số đã dùng. Classifier dùng toàn bộ Train thật cộng pool này, CE không trọng số và dùng lại pool qua ba seed. Kiểm ngân sách thực nhận theo lớp và đối chiếu đầy đủ class/source/slot với B3 của RQ1. Khi thiếu slot, báo nguyên nhân và chờ quyết định theo quy tắc ngân sách thiếu. [Cubuk et al., mục 3–4](https://arxiv.org/pdf/1909.13719) · [Thang cường độ Torchvision 0.23](https://github.com/pytorch/vision/blob/v0.23.0/torchvision/transforms/autoaugment.py#L268-L344)

Giữ nguyên split, nhóm lớp trước augmentation, training protocol, checkpoint selection, Test evaluator, bốn F1 và ba classifier seed. Báo bảng Additional Experiments và chênh lệch theo seed so với đối chứng CE tương ứng ở mục VII.2 kiến trúc. Các cấu hình này không tham gia chọn tham số pilot.

### 8. Ma trận thí nghiệm

| Phương án | Pool train bổ sung | Vai trò |
|---|---|---|
| Real Only | Không có | RQ1 |
| T | Exposure theo gain thực thi B3, không diffusion | RQ2 |
| B1 | Semantic prior + cờ chung + Stage 3 R4.2 dùng chung với $s_i = s_{\max}(c_i)$ trên $R$ (không đọc $u$) | RQ2 |
| B2 | Stage 3 R4.2 dùng chung + $u_i^{(2)}$ (target-only) cho cả phân quyền $K/L/R$ và điều biến strength | RQ2 |
| B3 | Stage 3 R4.2 dùng chung + $u_i^{(3)}$ (target–confuser) cho cả phân quyền $K/L/R$ và điều biến strength | RQ1 và RQ2 |

RQ1 dùng toàn bộ B3 hợp lệ và duy nhất. RQ2 dùng giao slot hợp lệ của T/B1/B2/B3, cùng source/class/slot. Mỗi pool cố định qua ba seed. Bảng chính có 15 lượt nếu B3 dùng chung manifest và 18 lượt nếu cần hai manifest B3. Additional Experiments thêm 9 lượt, đưa tổng lên **24–27 lượt classifier chính thức**, chưa tính benchmark SOTA và pilot.

Báo chẩn đoán tác động XAI trên cùng slot giữa B1–B2, B2–B3 và B1–B3 trên đầu ra hợp lệ kỹ thuật (kể cả ngoài giao RQ2, không tạo thêm lượt train classifier): thay đổi quyền pixel `K/L/R`, thay đổi strength và tỷ lệ pixel `R` có điều biến strength thực sự ($s_i < s_{\max}(c_i)$), số bước khử nhiễu hiệu dụng (`latent_active_steps`, `inpaint_mean_steps`), phân bố strength theo lớp ngữ nghĩa (`sky`, `cloud`, `road`, `sidewalk`), tỷ lệ đổi `executed_condition`, đổi `gain` và chuyển sang `exposure_only` fallback; phân tầng đầy đủ theo **Tail / Medium** và theo nhóm **StreetCLIP đoán đúng / đoán sai**. Lưu ý: `B1 → B2` đo đóng góp tổng hợp của bằng chứng target-only qua cả phân quyền và strength modulation; biến thể thực nghiệm `R4.1` không tương đương `B1`.

#### Chẩn đoán bổ sung khi cùng điều kiện và global gain

Giữ nguyên phân tích toàn bộ slot ở trên. Với mỗi cặp B1–B2, B2–B3 và B1–B3, lấy thêm tập slot có cùng class/source/slot, cùng `executed_condition` và cùng `global_gain` đã ghi trong cấu hình resolve. Báo cả giao ba phương án thỏa điều kiện này. So sánh giá trị gain chuẩn hóa được lưu, không suy từ tên condition hoặc độ sáng ảnh; không làm tròn để tạo cặp khớp giả. Báo số slot/lớp, độ phủ so với tập hợp lệ ban đầu và lý do slot thiếu khỏi tập ghép.

Trên tập hợp lệ kỹ thuật đã ghép, báo tỷ lệ đổi quyền pixel K/L/R, diện tích mask, tỷ lệ đổi route/fallback, phân tầng Tail/Medium và cờ StreetCLIP. Giữ route là biến được báo, không dùng nó làm điều kiện ghép ngầm. Phép so sánh ảnh/metric chỉ dùng phần giao slot hợp lệ kỹ thuật của các phương án tương ứng, nêu rõ số lượng và tách diffusion theo quy tắc Stage 4. Mọi metric ảnh được tính sau khóa manifest như trước.

Đây là phân tích mô tả để giảm nhiễu do condition/gain, không chứng minh tác động nhân quả riêng của XAI; báo cùng tỷ lệ bị loại khỏi tập ghép. Không thay mask, route, gain, pool RQ1/RQ2 hoặc checkpoint để tạo tập này. Không thêm RQ, cấu hình experiment hay lượt train classifier; chỉ dùng artifact và kết quả hiện có.

---

<a id="data-contracts"></a>

## 02 — Hợp đồng dữ liệu, artifact và tái lập

### 1. Định dạng và định danh

Dùng JSON cho metadata nhỏ/cấu hình đã resolve, JSONL cho bảng bản ghi và CSV cho báo cáo dễ đọc. Tensor/mask dùng định dạng lossless có khai báo dtype/shape; mask nhị phân phải khôi phục chính xác được. JSONL dùng UTF-8, mỗi dòng một object; số đo không hợp lệ biểu diễn `null` kèm `na_reason`, không ghi NaN vào JSON.

Mỗi artifact có `schema_version`, `artifact_type`, `run_id`, fingerprint cấu hình, hash đầu vào và trạng thái hoàn tất. ID ảnh lấy từ đường dẫn tương đối POSIX ổn định trong inventory, không từ đường dẫn tuyệt đối trên máy. Giữ riêng `image_id`, `pixel_hash` và file checksum; ảnh khác ID vẫn có thể trùng pixel.

Quy ước triển khai hash pixel: SHA-256 trên width/height uint64 big-endian rồi byte RGB uint8 liên tiếp theo hàng sau EXIF. Ghi thuật toán/encoding vào schema. Hash dùng kiểm tra toàn vẹn, cache và truy vết.

Hash cấu hình/manifest dùng JSON UTF-8 với key tăng dần, `ensure_ascii=False`, `allow_nan=False`, separators `(',', ':')`, không BOM và không chuẩn hóa lại Unicode của ID/label đã kiểm kê. Giá trị cấu hình dùng số JSON hữu hạn và được resolve về kiểu khai báo trước khi serialize. JSONL ghi một LF sau mỗi record, sắp theo khóa chính của bảng: class ID dạng số, image ID dạng chuỗi, slot index dạng số hoặc tuple tương ứng. Hash manifest tính trên toàn bộ byte file chuẩn hóa, kể cả LF. Cùng một hàm serialization được dùng để ghi và kiểm tra. Riêng seed con tuân thủ đúng mảng JSON gọn của kiến trúc, không thêm LF hoặc thay bằng encoding hash cấu hình.

`slot_id` gồm class ID và chỉ số slot bắt đầu 0, độc lập tên method. `output_id` bổ sung phase, config lock, method và slot để không đụng giữa pilot/main. `train_run_id` bổ sung train-manifest hash, training-config hash và seed.

### 2. Cấu trúc dữ liệu đầu ra

```text
<project-root>/
  configs/                 # Cấu hình phiên bản hóa; không có credential
  locks/                   # Split, pilot selection và experiment locks
  artifacts/
    inventory/
    splits/
    shared/                # Segmentation, embedding, prototype, scoring, depth
    pilot/<candidate-id>/
    main/<lock-id>/<method>/
  manifests/<phase>/<lock-id>/
  runs/<train-run-id>/
  reports/<phase>/<lock-id>/
  slurm/                   # Script và bản ghi job
  logs/
```

Dataset nguồn nằm ngoài cây này, chỉ được đọc. Đường dẫn triển khai cụ thể được ghi trong run metadata sau preflight; cấu trúc logic giữ ổn định giữa local và UIT.

### 3. Các schema bắt buộc

Các trường dưới đây là tối thiểu, không phải ví dụ dữ liệu giả. Validator kiểm tra khóa bắt buộc, kiểu, miền giá trị và foreign key.

| Artifact | Trường bắt buộc và ràng buộc |
|---|---|
| Label map | `class_id`, `source_label`, `display_name`, `prompt_country`; đúng 124 ID liên tiếp, tên nguồn ánh xạ duy nhất |
| Inventory | `image_id`, `relative_path`, `class_id`, `width`, `height`, `pixel_hash`, `file_checksum`, `decode_status`; ảnh lỗi có lý do, không được tự bỏ qua |
| Split | `image_id`, `class_id`, `split`; mỗi ID thuộc đúng một split |
| Class summary | `class_id`, `N_c`, `n_train`, `n_val`, `n_test`, `group`, `eligible`, `budget`, `eligibility_reason` |
| Slot plan | `slot_id`, `class_id`, `source_id`, `source_cycle`, `requested_condition`, `condition_order`, `noise_seed`; chung giữa method |
| Segmentation | `source_id`, `region_id`, `tier`, `semantic_label`, `box_xyxy`, `detector_score`, `mask_path`, `mask_hash`, `empty_mask_action` |
| Prototype/confuser | `class_id`, `prototype_path`, `embedding_config_hash`, top 5 ID/cosine, `confuser_id`, `gap`, `weak_flag`, lý do |
| Region scores | `source_id`, `region_id`, mask hiệu lực, vị trí dịch và IoU của từng mask đối chứng với mask gốc, cosine gốc/blur, `I_b2`, `I_b3`, `tau_b2`, `tau_b3`, `u_b2`, `u_b3`, evidence level và lý do không tính |
| Source flags | `source_id`, top 1 StreetCLIP, margin, `caution_flags`, `all_scores_uninformative`, lý do |
| Proposal cache | `proposal_key`, `algorithm_version`, `generation_mode`, `method`, `model_revisions`, `depth_sha256`, `noise_seed`, `executed_condition`, `gain`, `base_pixel_hash`, `strength_map_hash` (hoặc `edit_mask_hash` ở G0 legacy), `strength_policy`, `smoothing_config`, `differential_config`, `scheduler_config`, `resolved_prompt`, `resolved_negative`, `proposal_sha256`, `observed` (`latent_active_steps`, `unet_input`, `controlnet_input`, `token_lengths`, `dtypes`, `tf32`) |
| Generation | `output_id`, `slot_id`, `method`, `phase`, `algorithm_version`, `generation_mode`, `compositing_version`, `proposal_key`, `proposal_sha256`, source hash, requested/executed condition, route, gain, seed, resolved prompt/negative, resolved config, `mask_path`/`mask_sha256`/areas, `strength_map_hash`, `pixel_max_active_steps`, `latent_active_steps`, `inpaint_mean_steps`, `zero_effective_support`, depth reference, `keep_pixel_error`, output path/hash/pixel hash, trạng thái kỹ thuật và số lần chạy |
| Eligible augmentation | output/slot/source/class ID, hash ảnh, gain/route/condition, hash kết quả kiểm tra kỹ thuật và lock hash. Chỉ chứa đầu ra hợp lệ và duy nhất |
| Training manifest | `sample_id`, `class_id`, `sample_type`, đường dẫn/hash ảnh, source/slot nếu là augmentation; bao gồm toàn bộ train thật |
| LA prior lock | Hash train manifest, thứ tự 124 class ID, số bản ghi từng lớp, tổng số bản ghi, vector prior, `tau` và loss config hash |
| Photometric pool lock | Hash pool B3 của RQ1, khóa layout UI, danh sách class/source/slot thực nhận, hash đầu vào/PNG, seed và phép biến đổi theo thứ tự, kết quả kiểm tra kỹ thuật và train-manifest hash |
| Image metric record | metric name/version, pool hash, source/output hoặc pair ID, value, `na_reason`, group/class/source và aggregation unit |
| Pilot comparison | `round_id`, `parameter_group`, `baseline_config_hash`, candidate IDs, hashes của các pool hợp lệ, matched slot IDs/hash, per-class counts/lost slots, train-manifest hashes, classifier seed và tử số và mẫu số tỷ lệ hoàn thành |
| Ablation diagnostic subset | method pair hoặc all-three, input hashes, matched slot IDs/hash, executed condition, global gain, phạm vi pool và giao slot, route, permission/strength/active-step deltas, phân bố strength theo lớp ngữ nghĩa, tỷ lệ pixel điều biến, Tail/Medium và trạng thái StreetCLIP, counts/coverage và lý do không ghép |
| Train run | phase, seed, hashes split/train/config/environment, epoch/step, checkpoint references, best score/epoch, run status |
| Test result | run ID, best-checkpoint hash, test-manifest hash, confusion matrix, F1/support, evaluation ID và trạng thái hoàn tất |
| Computational cost | `event_id`, phase/stage/method/candidate/run/shard, job ID/attempt, parent event, start/end/status, wall/model-load/compute/I/O seconds, device count/model/MIG profile, peak allocated/reserved VRAM bytes, generated/attempted image counts, allocated GPU-seconds và cách đo/missing reason |

Đầu ra generation phải phân biệt `exposure_only` với `diffusion`; lưu mã yêu cầu và mã thực thi. Mã thực thi mô tả cấu hình sinh.

### 4. Cache và khóa

#### Ma trận tái sử dụng và vô hiệu hóa cache

Mỗi artifact có khóa từ hash đầu vào trực tiếp đã xác minh, revision trọng số, tiền xử lý, phiên bản code/schema liên quan và phần cấu hình khoa học thực sự được dùng. Ghi cả seed khi đầu ra phụ thuộc RNG. Kiểm checksum và marker trước khi đọc. Thiếu hoặc sai một thành phần thì tính lại nhánh đó. Không dùng tên file hoặc hash toàn cấu hình làm tiêu chí duy nhất.

| Thay đổi | Có thể dùng lại | Phải tính hoặc xác minh lại |
|---|---|---|
| Pixel, EXIF, nhãn hoặc danh sách nguồn | Dữ liệu từng ảnh không đổi theo đúng khóa | Stage 0 kiểm kê, split và slot. Kiểm lại mọi phụ thuộc train |
| UI Masking trên danh sách ảnh đã khóa | Byte label map, split, class summary và slot | Inventory/checksum và khóa lineage mới. Pixel hash mới làm mất hiệu lực cache ảnh phụ thuộc, geometry UI làm mất hiệu lực mask và scoring |
| Split hoặc nguồn của slot | Mask, depth, embedding và điểm vùng còn đúng khóa | Dựng lại tập source ID duy nhất theo slot manifest. Bổ sung artifact thiếu cho các nguồn mới và cập nhật hash manifest. Nếu Train đổi, tính lại nhóm lớp, prototype/confuser và nhánh phụ thuộc |
| GroundingDINO checkpoint/revision, preprocessing, ngưỡng box/text, SAM, prompt, NMS hoặc biên T1 | DINOv3 và depth nguồn | Stage 1 và các vùng/điểm Stage 2 phụ thuộc mask, quyền và route Stage 3. Cache Tiny hoặc ngưỡng 0,40/0,30 bị vô hiệu với Base ngưỡng 0,35/0,25 |
| Tách prompt vạch từ shared manifest Phase 4 đã audit | Mask native cũ của đối tượng còn hợp lệ, DINOv3, prototype và depth. Tái sử dụng cosine/đối chứng của vùng khi region ID, mask và cấu hình raw trùng | Sinh mới box/mask từ hai prompt vạch, kiểm tra lại ứng viên T1, dựng lại mask hiệu lực. Chấm các vùng mới hoặc đổi mask trước khi tính lại C2 |
| DINOv3 hoặc preprocessing | Segmentation, depth và cosine StreetCLIP độc lập | Embedding, prototype, confuser, margin/cờ, quyền và metric DINO Stage 4 |
| StreetCLIP, blur, lưới hoặc quy tắc lấy mẫu đối chứng | Stage 1, prototype, depth | Stage 2 tính lại các vùng, cosine và điểm phụ thuộc thay đổi |
| Ngưỡng bằng chứng hoặc cờ | Cosine và đối chứng thô nếu vùng không đổi | Stage 2 suy lại mức bằng chứng/cờ, Stage 3 tính lại quyền liên quan từng phương án |
| Ngưỡng diện tích, điều kiện khả thi | Stage 1–2 và depth nguồn | Stage 3 tính lại route, mask và gain thực thi cho từng slot |
| Depth model hoặc chuẩn hóa depth | Stage 1–2 và route độc lập | Depth, diffusion phụ thuộc, depth consistency Stage 4 |
| Prompt sinh, negative, strength policy (`s_min`/`s_max`/`gamma`/`tau_light`), thuật toán/phiên bản Stage 3 (`generation_mode`), cấu hình smoothing, cấu hình Differential Diffusion, CFG, depth scale, scheduler, noise hoặc model sinh | Stage 1–2, depth, route không đổi; trên từng slot, nếu `strength_map_hash` ($S_{\mathrm{smooth}}$) cùng mọi phụ thuộc proposal khác trùng khớp tuyệt đối thì tái sử dụng proposal đã xác minh | Tính lại Strength Map; sinh lại proposal bị ảnh hưởng dưới `proposal_key` mới và ghép lại PNG. Đổi `gain` phải tính lại ảnh tham chiếu $b_a$, đầu vào diffusion và T nếu gain B3 đổi. Cache proposal của G0 và R4.2 tách khóa tuyệt đối và không bao giờ nhận nhầm |
| Quy tắc phân xử giữa các vùng cùng Light only | Stage 1–2, quyền K/L/R, $S_{\mathrm{smooth}}$ và proposal `.npz` đã lưu khi toàn bộ khóa proposal giữ nguyên | Phân tách lại các mask $L_i$, tính lại $h_i$, ghép và kiểm tra PNG |
| Chỉ thay compositing (`compositing_version`, bán kính feather địa lý/lưới 24px, `light_aware`) | Toàn bộ Stage 1–2, depth, $S_{\mathrm{smooth}}$ và proposal `.npz` đã lưu đúng `proposal_key` | Chỉ chạy lại bước ghép, kiểm tra `Keep pixel error == 0`, UI và hash PNG ở Stage 3 (0 lượt diffusion mới) |
| Kết quả hoặc cấu hình kiểm tra kỹ thuật | PNG, nếu identity sinh không đổi | Danh sách slot hợp lệ, giao slot, tỷ lệ hoàn thành, manifest và báo cáo phụ thuộc |
| Metric hoặc bộ lọc chẩn đoán | Pool, classifier và metric độc lập | Stage 4 hoặc báo cáo tương ứng, không sinh hay train lại |
| Seed hoặc cấu hình classifier | Stage 0–4 | Stage 5 của run bị ảnh hưởng, không resume checkpoint sai khóa |
| Manifest Train hoặc tau của một cấu hình LA | Pool ảnh có cùng khóa và classifier CE độc lập | Tính lại prior nếu manifest đổi, khóa loss mới và chạy lại cấu hình LA bị ảnh hưởng |
| Pool B3 RQ1, layout UI hoặc cấu hình Photometric RandAugment | Các pool RQ1/RQ2 còn khớp khóa | Kiểm lại class/source/slot, khóa lại nhánh sinh photometric bị ảnh hưởng và các classifier phụ thuộc |
| Chỉ đổi đường dẫn log hoặc chia shard | Kết quả có cùng khóa khoa học | Kiểm đủ bản ghi và tổng hợp lại, không nhân số lần tính |

Lan truyền theo phụ thuộc thực tế. Khi đầu ra được tính lại nhưng đầu vào của bước sau vẫn trùng khóa thì dừng lan truyền. Ảnh thay đổi phải qua kiểm tra kỹ thuật theo hash trước khi khóa lại pool. Chỉ dùng lại kết quả train nếu đúng manifest, cấu hình, seed và môi trường tương thích. Không tái mở Test để tuning. Mỗi package kiểm thử cả cache cũ bị từ chối và nhánh độc lập vẫn được dùng lại.

#### Các mốc khóa

| Khóa | Điều kiện tạo | Nội dung |
|---|---|---|
| Split lock | Inventory hợp lệ và split ảnh độc lập hoàn tất | Label map, inventory/split hashes, class summary, thuật toán RNG và xác nhận dataset độc lập ngày 21/12/2026 |
| Pilot resource budget | Người dùng xác nhận trước job pilot đầu tiên | Hash kế hoạch toàn pilot, candidate và giá trị theo nhóm, dự toán, trần, điều kiện dừng, tiêu chí chọn, người xác nhận và thời điểm |
| Pilot plan lock | Trước candidate đầu tiên của từng đợt | Hash ngân sách đã duyệt, lịch nhóm tham số, round/baseline, candidate list, slot/source subset, seed, quy tắc kiểm tra kỹ thuật, ngân sách, cách lựa chọn |
| Pilot comparison lock | Hoàn tất kiểm tra kỹ thuật mọi candidate trong đợt | Giao slot hợp lệ, tỷ lệ hoàn thành từng candidate, train-manifest hashes, seed và candidate configs; phải có trước train classifier so sánh |
| Experiment config lock | Chọn xong pilot | Candidate được chọn, tham số đầy đủ, model revisions, environment, split/slot hashes, classifier seed list |
| Pool lock RQ1 | Chốt đầu ra kỹ thuật B3 và xử lý thiếu ngân sách xong | Toàn bộ B3 hợp lệ và duy nhất, hash pool kỹ thuật, train manifest |
| Pool lock RQ2 | Chốt đầu ra kỹ thuật T/B1/B2/B3 | Giao slot, manifests từng method, số slot/lớp mất và quyết định ngân sách |

Lock là bất biến. Thay đổi pool kỹ thuật hoặc config tạo revision/lock mới, làm mất hiệu lực các kết quả phụ thuộc; không ghi đè pool đã dùng train. Tái sử dụng classifier giữa hai RQ chỉ khi train manifest và training config/seed giống nhau; khác nhãn logic RQ không đủ lý do train lại.

### 5. State và giao dịch ghi

Một slot đi qua `planned → running → generated → technical_valid → eligible hoặc duplicate`. Lỗi ghi `failed` cùng loại lỗi và attempt; sau sửa lỗi kỹ thuật, quay lại chạy cùng yêu cầu đã lưu. Slot thiếu đầu ra hợp lệ và duy nhất được ghi `unfilled` trong bảng ngân sách. Trùng pixel là một trạng thái chẩn đoán riêng, không tự coi thành một slot bổ sung thành công.

Một pool đi qua `planned → generating → validating → awaiting_budget_decision` nếu thiếu → `locked`. Quyết định xử lý ngân sách là artifact đầu vào được kiểm tra, không chỉ là một dòng trong chat.

Ghi file tạm cùng filesystem đích, hoàn tất ghi, xác minh checksum/khả năng đọc rồi rename nguyên tử. Marker hoàn tất được ghi cuối. File tạm hoặc checkpoint hỏng không được nhận là thành công. Các worker ghi partition riêng; bước gom kiểm tra không trùng key và sắp thứ tự chuẩn, không append đồng thời vào một JSONL.

Generation có thể chạy song song theo shard; lựa chọn đầu ra khi trùng pixel được xử lý toàn cục theo thứ tự class/slot cố định của từng pool, không theo thứ tự job hoàn thành.

### 6. Resume generation và metric

Resume chỉ bỏ qua output khi source/config/output hashes khớp và trạng thái hợp lệ. Slot đang chạy khi bị dừng được chạy lại với seed và cấu hình cũ. Không sinh seed mới chỉ để đổi ảnh.

Tính metric hỗ trợ resume theo record/pair ID; tổng hợp chỉ nhận record hợp lệ duy nhất. Fingerprint metric khác phải tạo run mới. Stage 4 đọc pool lock theo chế độ chỉ đọc.

### 7. Checkpoint classifier

Lưu sau optimizer step và scheduler step hoàn tất, tại ranh giới batch đã tiêu thụ. Với LA, checkpoint tham chiếu thêm prior lock và chính sách loss của manifest tương ứng. Checkpoint chứa:

- Model, optimizer, scheduler và cấu hình số học.
- Epoch, global optimizer step, batch kế tiếp và hoán vị sampler của epoch.
- RNG Python, NumPy, PyTorch CPU/CUDA; base seed/worker seed và quy tắc khởi tạo DataLoader.
- Best Validation Macro-F1 chưa làm tròn và best epoch; lưu `latest` và `best` riêng.
- Hash train manifest, split, label map, cấu hình, code version và environment.

Resume xác minh hash, bỏ prefetch queue cũ, dựng lại loader và bắt đầu từ batch chưa cập nhật. Giữ thứ tự RNG phục hồi để tái tạo loader không tiêu thụ nhầm RNG model. Checkpoint giữa epoch validation cần trạng thái hoàn tất rõ; không đánh dấu best từ một validation chưa xong.

Kiểm tra ngắt/chạy liên tục phải so batch order, LR và checkpoint trên cùng môi trường, không chỉ so epoch cuối. Nếu có toán tử không deterministic, xử lý hoặc báo lỗi trước thí nghiệm chính thức; không hứa tái lập bitwise giữa GPU/phần mềm khác nhau.

### 8. Idempotency đánh giá test

Test evaluation được khóa bởi run ID, best-checkpoint hash, test-manifest hash và metric version. Nếu kết quả hoàn tất đã tồn tại, lệnh trả kết quả cũ. Nếu tiến trình ngắt giữa chừng, cho phép khôi phục cùng evaluation để hoàn thành một báo cáo, không dùng lần chạy lại để chọn model. Bất kỳ kết quả test nào đã xem đều thuộc hồ sơ thí nghiệm, không được xóa để tiếp tục tuning dưới cùng experiment ID.

---

<a id="pilot-and-pools"></a>

## 03 — Pilot, khóa cấu hình và pool

### 1. Mục tiêu pilot và phân biệt với Generation Refinement đã hoàn tất

**Phân biệt bắt buộc:**

- **Completed Generation Refinement (G0 và Round 1–4):** là chuỗi thí nghiệm phát triển phương pháp và chẩn đoán định tính/định lượng trên đúng **40 slot B3 Train đã khóa** trong namespace thử nghiệm (`experimental/`). Chuỗi này **không** phải official classification pilot, **không** dùng để tuyên bố cải thiện Tail F1 hoặc Medium F1, và **không** được tự chuyển artifact thử nghiệm thành official pool.
- **Official Pilot:** kiểm chứng các tham số đề xuất của kiến trúc GeoCERA mới (baseline khởi đầu là kiến trúc **R4.2 đã tích hợp và xác minh vào core**, không mặc định G0; G0 chỉ giữ để truy vết lịch sử) trên Train và Validation trước khi chạy chính thức. Pilot được thử tuần tự ba nhóm tham số gồm (1) ngưỡng bằng chứng, (2) diện tích/điều kiện khả thi vùng sửa, và (3) tham số diffusion/generation của kiến trúc mới; không thay đổi định nghĩa khoa học của RQ1/RQ2 hoặc B1/B2/B3.

Train cung cấp ảnh nguồn, prototype, scoring và dữ liệu huấn luyện. Validation chỉ cung cấp đánh giá phân loại và chọn checkpoint/candidate. Không sinh ảnh từ Validation. Test không được nạp trong pilot, kể cả để xem ảnh hoặc chọn ngưỡng.

### 2. Kế hoạch pilot trước khi chạy

Tạo artifact `pilot_plan` theo các đợt tuần tự, mỗi đợt chỉ thử một nhóm tham số: (1) ngưỡng bằng chứng, (2) diện tích/điều kiện khả thi vùng sửa, (3) tham số diffusion/generation. Candidate đầu tiên của đợt đầu là bộ tham số baseline của kiến trúc GeoCERA tích hợp R4.2 (với `CFG`, `ControlNet Depth scale` và `gain` theo từng condition đúng code thực thi R4.2). Trong Nhóm 3, thay thế các giả định về global strength cố định bằng không gian tham số phù hợp với kiến trúc mới — **giữ mở không gian hiệu chuẩn `CFG` và `Road Strength` theo từng condition** bên cạnh các tham số thích hợp khác (`sky/cloud` bounds, `gamma`, `ControlNet depth scale`, `exposure gain`, `prompt`, `smoothing`, `compositing`), tận dụng kết quả Round 1–4 để thu hẹp phạm vi tìm kiếm; **chưa chốt thêm siêu tham số** ngoài baseline R4.2, không mặc định phải tuning toàn bộ danh sách này và không tự chốt candidate list cụ thể trước khi có số đo classifier throughput và ngân sách pilot được người dùng xác nhận. Sau mỗi đợt, lựa chọn được người dùng xác nhận trở thành baseline cố định cho đợt kế; các nhóm chưa thử giữ nguyên baseline. Không sinh Cartesian Product toàn bộ nhóm; các candidate trong một nhóm phải được liệt kê tường minh thay vì tự mở rộng tổ hợp.

Kế hoạch phải quy định:

- Thứ tự nhóm tham số, round ID, baseline config hash, tên tham số được phép thay và giá trị đầy đủ từng candidate của đợt. Mọi tham số ngoài nhóm hiện tại giữ nguyên baseline.
- Chốt số lượng slot và danh sách cụ thể sau khi đo throughput GPU (cả generation R4.2 và classifier) trên UIT, cùng lúc xác nhận ngân sách pilot; không tự quy định trước số lượng slot cố định. Ưu tiên tập con cố định từ slot manifest Train đã khóa có độ phủ thực tế cho kiến trúc mới: bao phủ **Tail và Medium**, đủ bốn điều kiện **A/B/C/D**, cả hai kích thước ảnh (`1536×662` và `1030×703`), cả hai trạng thái cờ thận trọng C2 (bật/tắt), nhánh **exposure fallback**, cả vùng **`sky`/`cloud`** lẫn **`road`/`sidewalk`**, cả vùng có **$u$ thấp và $u$ cao**, các nguồn có nhiều augmentation slot và các lớp có nhiều mẫu synthetic để có support tính Intra-class và Intra-source Pairwise LPIPS khi khả thi. Báo độ phủ thực tế, gồm mọi nhóm hoặc tình huống còn thiếu. Kết quả trên tập con có thể khác khi tăng lên toàn ngân sách.
- Cùng nguồn, yêu cầu, seed noise và ngân sách yêu cầu cho các candidate so sánh. Sau khi chốt kết quả kỹ thuật, classifier của các candidate trong cùng đợt chỉ dùng giao slot hợp lệ kỹ thuật theo class/source/slot và cùng toàn bộ train thật; số augmentation và số lượng từng lớp phải bằng nhau giữa candidate. Không lấy giao hash ảnh giữa candidate.
- Có thể dùng một seed classifier pilot cố định, ghi một lần và dùng chung cho mọi candidate/đợt. Experiment chính thức vẫn ba seed theo kiến trúc; một-seed pilot không được diễn giải là ước lượng độ ổn định qua seed.
- Tiêu chí chọn cấu hình: ưu tiên đồng thời Tail F1 và Medium F1, xem thêm chất lượng ảnh, fallback và metric bảo toàn. Không tự tạo một điểm trung bình hai F1 để quyết định đánh đổi chưa được người dùng chấp nhận.

#### Ngân sách và tiêu chí lựa chọn trước pilot

Trước khi chạy pilot thật, trình người dùng một bảng dự toán **có số cụ thể** cho từng đợt và toàn pilot, dựa trên throughput smoke thực đo trên UIT. Khóa danh sách ID và giá trị thay đổi của từng candidate, gồm baseline. Đợt sau kế thừa các nhóm đã chọn theo quy tắc đã duyệt. Khóa cấu hình đầy đủ từng đợt khi có baseline tương ứng.

| Nội dung trình duyệt | Cách xác định |
|---|---|
| Ảnh và lượt train | Số slot mỗi candidate, tổng ảnh dự kiến sinh mới, ảnh dùng lại, số lượt classifier theo seed. Tính cả baseline cần train lại khi giao thay đổi. Báo cả trường hợp không dùng lại được cache |
| GPU-hours dự kiến | Theo profile MIG, tách phần dùng chung, sinh ảnh, metric, classifier và dự phòng retry. Dùng số việc nhân thời gian đo mỗi việc và số thiết bị, chia 3.600 khi tính từ giây. Ghi nguồn đo, giả định và khoảng bất định |
| Giới hạn và dừng | Chốt trần tổng GPU-hours theo profile và toàn pilot, số ảnh và lượt train tối đa. Dừng khi hết danh sách, đạt tiêu chí dừng sớm đã thống nhất hoặc không đủ ngân sách cho bước tiếp. Tính cả chi phí đã dùng, phần còn cam kết cho job đang chạy/chờ và retry |
| Tiêu chí chọn | So Tail F1, Medium F1 và Macro-F1 trên Validation của giao slot, tỷ lệ hoàn thành kỹ thuật trước giao và chi phí tính toán cùng phạm vi. Thống nhất mức giảm chấp nhận được, cách xử lý hòa, thiếu số đo và đánh đổi giữa chất lượng với chi phí. Giữ Tail và Medium là hai chỉ số ưu tiên |

Chỉ mở pilot khi người dùng xác nhận cả ngân sách và tiêu chí trên đúng phiên bản kế hoạch. Không tự thêm candidate, nâng trần hoặc đổi tiêu chí. Mọi thay đổi cần bản sửa được người dùng xác nhận trước khi chạy tiếp. Giữ lịch sử các đợt. Nếu thiếu số đo để kiểm soát trần, tạm dừng nộp thêm job pilot. Giới hạn thời gian job theo ngân sách còn lại và giới hạn UIT.

**Người dùng chọn candidate ở mọi đợt**, kể cả khi một phương án dẫn đầu. Hệ thống trình bảng so sánh với baseline và ghi quyết định, không tự gán trọng số hay chọn thay. Checkpoint từng run vẫn theo Validation Macro-F1 chưa làm tròn cao nhất, hòa chọn epoch sớm hơn.

Chốt kết quả kiểm tra kỹ thuật của tất cả candidate trong đợt trước khi khóa giao slot và tính metric/F1. Metric chỉ dùng để đánh giá và chọn cấu hình.

Khóa riêng giao slot của từng đợt trước khi train classifier candidate nào trong đợt đó. Báo số slot/lớp trước và sau giao, lớp mất toàn bộ slot và ngân sách thực nhận chung. Nếu giao rỗng hoặc mất nhóm Tail/Medium cần đánh giá, dừng so sánh và trình người dùng; không tự thêm ảnh hay chạy so sánh khác ngân sách. Không xếp hạng trực tiếp điểm F1 giữa các đợt có giao slot khác nhau; baseline chuyển sang đợt mới phải được đánh giá trên giao của đợt mới, hoặc tái sử dụng run chỉ khi manifest/config/seed trùng khớp.

Báo riêng từng candidate trước khi lấy giao theo lớp và nhóm Tail/Medium. Ghi số slot yêu cầu, số hợp lệ kỹ thuật, số duy nhất đủ điều kiện, số lỗi, số trùng, số thiếu và số fallback. Tỷ lệ hoàn thành kỹ thuật bằng số slot có đầu ra hợp lệ và duy nhất chia số slot yêu cầu, ghi rõ tử số/mẫu số và NA nếu mẫu số bằng 0. Stage 4 có thể báo trên cả pool đã khóa và giao slot. F1 so sánh dùng train manifest trên giao slot.

### 3. Trình tự pilot

1. Chạy preflight, tạo môi trường và chuẩn bị cache trọng số, sau đó chạy GPU smoke để phát hiện lỗi code/tương thích. Artifact smoke không được tính thành kết quả pilot hay pool chính thức.
2. Kiểm tra xác nhận ngân sách và tiêu chí chọn, rồi khóa pilot plan của nhóm tham số hiện tại; chạy B3 với baseline và các candidate đã khai báo để kiểm chứng tham số chung. Không tinh chỉnh riêng từng ablation.
3. Kiểm tra đầu ra, chốt pool hợp lệ và duy nhất của mỗi candidate, báo tỷ lệ hoàn thành riêng rồi khóa giao slot trước Stage 4 hoặc classifier so sánh.
4. Chạy metric và classifier pilot bằng seed cố định trên các manifest giao slot cùng ngân sách; chọn checkpoint theo Validation Macro-F1, báo riêng Tail/Medium F1 cùng support. Candidate không có support cho một chỉ số phải ghi NA, không coi bằng 0.
5. Xuất bảng F1 trên giao slot cùng báo cáo tỷ lệ hoàn thành kỹ thuật, lỗi/trùng và fallback toàn pool từng candidate và computational cost. Phân biệt ngân sách yêu cầu, số hợp lệ và duy nhất riêng và ngân sách giao dùng cho classifier.
6. Người dùng xem ảnh/metric và xác nhận candidate được chọn của đợt. Ghi `pilot_selection` gồm round/group, candidate ID, baseline, comparison-lock hash, lý do, tham số, kết quả và người xác nhận. Chuyển nhóm kế tiếp theo lịch đã khai báo, giữ cố định nhóm đã chọn; lặp lại bước 2–6.
7. Sau các nhóm, tạo experiment config lock. Chạy lại các bước phụ thuộc thay đổi cấu hình cho experiment chính thức; không đưa ảnh pilot vào pool chính thức nếu chưa qua đúng generation identity, quy tắc kiểm tra kỹ thuật chính thức.

Validation đã tham gia lựa chọn nên không được diễn giải là tập đánh giá cuối độc lập. Test vẫn giữ nguyên cho lần đánh giá cuối.

### 4. Nội dung khóa sau pilot

Khóa cấu hình đầy đủ: phiên bản thuật toán Stage 3 (`generation_mode`), model/revision, preprocessing, threshold, morphology, lưới, điểm vùng, cờ thận trọng, route feasibility, semantic strength bounds, `gamma`, cấu hình Neumann smoothing, cấu hình Differential Diffusion, CFG/depth scale/gain, scheduler, prompt/negative, phiên bản và tham số Light-aware compositing, metric, classifier và quy tắc seed. Ghi tham số nào đã thử, tham số nào giữ nguyên giá trị baseline R4.2.

B1/B2/B3 dùng cùng cấu hình khóa, chỉ khác chính sách bằng chứng được định nghĩa trong kiến trúc. T theo gain thực thi của B3. Không tinh chỉnh riêng ablation vì ảnh khó sinh, metric thấp hoặc F1 kém.

Nếu thay tham số sau khóa, tạo experiment version mới và xác định toàn bộ artifact/kết quả cần chạy lại. Sau khi xem Test, không tiếp tục tuning rồi báo như cùng một thí nghiệm độc lập.

### 5. Điều kiện vào pool

Pool gồm đầu ra vượt qua kiểm tra kỹ thuật và xử lý trùng pixel. Stage 4 tính metric sau khóa pool và chỉ đọc manifest.

### 6. Ảnh lỗi, bị loại và ngân sách thiếu

Phân biệt:

| Tình huống | Xử lý |
|---|---|
| Lỗi kỹ thuật, file hỏng, inference lỗi | Sửa nguyên nhân và chạy lại đúng cấu hình; ghi attempt |
| Trùng pixel | Ghi nguồn trùng và xử lý theo thứ tự chuẩn; không đếm hai lần trong pool |
| Thiếu ngân sách sau kiểm tra kỹ thuật | Xuất báo cáo, chờ người dùng quyết định |

Báo cáo ngân sách có theo method/lớp/nhóm: requested, technical-valid, unique, failed, duplicate, unfilled, completion rate, fallback rate và lý do slot thiếu. Chỉ ghi `full_budget` khi mọi lớp đủ ngân sách.

Không tự sinh bù, đổi seed/gain, nhân bản ảnh hoặc chuyển slot lỗi sang fallback. Nếu người dùng chấp nhận ngân sách thiếu thì ghi quyết định và khóa manifest thực nhận. Nếu muốn thay quy trình, ghi yêu cầu cùng phiên bản thí nghiệm mới trước khi thực hiện.

### 7. Khóa manifest và bàn giao kiểm tra

RQ1 giữ toàn bộ train thật và toàn bộ B3 hợp lệ và duy nhất. RQ2 lấy giao slot hợp lệ ở T/B1/B2/B3 theo class/source/slot; không lấy giao file hash giữa method. Báo số slot và lớp mất sau giao, kể cả lớp không còn slot nào.

Sau khóa, xuất metric Stage 4 cho người dùng kiểm tra; classifier có thể chạy từ cùng pool lock khi các quyết định bắt buộc đã đủ. Việc người dùng xem metric không tự động cho phép thay pool đã khóa. Agent cung cấp đường dẫn ảnh sinh, manifest và báo cáo, cùng trạng thái cụ thể của các job còn chạy/chờ/lỗi.

---

<a id="uit-operations"></a>

## 04 — Triển khai và vận hành UIT

### 1. Phân công và giới hạn

Người dùng đã giao agent triển khai toàn bộ code, tự nộp và theo dõi job UIT trong phạm vi thí nghiệm này. Không yêu cầu xác nhận lại từng lần submit. Những bước phụ thuộc lựa chọn cấu hình và ngân sách thiếu tuân thủ [03](#pilot-and-pools).

Lượt viết specs không kết nối hoặc thay đổi server. Khi triển khai, dùng alias `uit` và các thông tin trong `ssh_uit.md` lưu local; không sao chép private key hoặc thông tin kết nối riêng tư vào code/báo cáo công khai.

Hiện trạng do người dùng xác nhận: server chỉ có dataset. Không giả định đã có repository, Conda environment chuyên dụng, dependency hay model weight phù hợp.

### 2. Preflight

Trước cài đặt, kiểm tra quyền và hạ tầng. Sau khi chuẩn bị môi trường, chạy smoke trong job Slurm trước khi chạy hàng loạt. Ghi báo cáo cho từng bước.

- SSH/VPN hoạt động; đường dẫn làm việc và dataset đọc được; thống kê ảnh/label thực tế.
- Không gian đĩa, inode và quyền ghi cho code, cache trọng số, PNG, checkpoint và log.
- Conda/Python, driver/CUDA/PyTorch tương thích và khả năng tải dependency/trọng số. Tải model một lần vào cache dùng chung cho các job của dự án, ghi revision và checksum.
- Account/partition/QoS/GRES, thời gian tối đa và giới hạn job thực tế của association. Không suy luận giới hạn cố định chỉ từ `AssocGrpJobsLimit`.

#### Thứ tự vận hành trước GPU smoke

Hoàn tất preflight thực tế về SSH, quyền, layout dữ liệu, Conda, disk và Slurm, rồi tạo môi trường Python 3.12, cài dependency và chuẩn bị trọng số/cache. Xác minh môi trường có thể khởi chạy trong worker Slurm trước khi submit GPU smoke P06 và các package sau. Dependency được khóa theo môi trường thực tế sau khi smoke đạt. Preflight và setup có log riêng, không được đánh dấu hoàn tất chỉ vì đã viết script.

Nếu mạng/credential/disk chặn tác vụ, báo nguyên nhân cụ thể và phần cần người dùng can thiệp. Không coi thiếu model là lý do thay model khác.

### 3. Đường dẫn và môi trường

Dataset chỉ đọc theo đường dẫn trong `ssh_uit.md`. Đề xuất project root riêng `/datastore/binhvp/BuiTrongTan/GeoCERA`; xác minh trước khi tạo, không ghi vào cây dataset hay ghi đè dự án khác. Đây là đường dẫn đích dự kiến, không phải khẳng định đã tồn tại.

Tạo môi trường Conda riêng Python 3.12, khóa dependency sau smoke test. Lưu environment export, package versions, GPU/driver/CUDA, code revision hoặc source-tree hash và cấu hình deterministic vào từng run. Pin model revision; job đã chuẩn bị xong cache chạy không cần tự tải lại trọng số.

Code triển khai cần có CLI, cấu hình, test, script Slurm và hướng dẫn lệnh thực tế. Đồng bộ có danh sách file rõ ràng; không dùng thao tác xóa hàng loạt hoặc ghi đè dữ liệu nguồn để cập nhật code.

#### Kiểm tra sớm diffusion ở P06

Chạy thật SD1.5 Inpainting kết hợp ControlNet Depth trên GPU UIT ngay tại P06 (đã hoàn tất và xác minh ở Phase 2 cho đường ống G0 global strength 30/32/35/40 bước). Có thể dùng mask nhị phân và depth fixture hợp lệ, cùng kích thước nguồn, có vùng sửa và giữ. Ghi shape quan sát khi chạy U-Net 9 kênh và ControlNet 4 kênh, FP16 cho U-Net/ControlNet/text encoder, FP32 cho VAE, tắt TF32. Kiểm tra DPM-Solver++ theo cấu hình gốc và số bước hoạt động.

Kiểm cả 1536×662 và 1030×703 với pad/crop đúng Stage 3, không resize. Lưu đầu ra hữu hạn đúng kích thước, job ID, revision, profile, peak VRAM và runtime đồng bộ GPU theo mục 04.9. Nếu lỗi, ghi nguyên nhân và chặn nhánh diffusion phụ thuộc. P10 đã kiểm thử tích hợp đường ống G0; sau Architecture Revision, `P22` bổ sung GPU smoke trên UIT cho kiến trúc R4.2 tích hợp (B1/B2/B3, A/B/C/D + Exposure Only, hai kích thước) và kiểm chứng parity 40 slot khóa trước official pilot. Chi phí smoke được tách riêng với pilot và chính thức.

### 4. Tài nguyên Slurm

Account `uit`, partition `normal`, các profile được ghi nhận:

| GPU MIG | QoS | GRES |
|---|---|---|
| 18 GB | `mig1-18` | `gpu:1g.18gb:1` |
| 35 GB | `mig2-35` | `gpu:2g.35gb:1` |
| 71 GB | `mig3-71` | `gpu:3g.71gb:1` |
| 141 GB | `mig7-141` | `gpu:7g.141gb:1` |

Mỗi job có `--time` không quá `3-00:00:00`, đồng thời không vượt giới hạn thực tế của QoS nếu thấp hơn. Khai báo riêng CPU và RAM hệ thống; `--mem` không phải VRAM. Chọn profile nhỏ nhất đã qua smoke test đủ tải đúng cấu hình và có dự phòng đo được.

GPU job mới được chạy inference/train nặng; login node dùng kiểm tra nhẹ, chuẩn bị và submit. Có thể chia stage CPU riêng nếu cấu hình cluster cho phép. Không tự thay độ phân giải gốc, batch 128, precision hoặc model khi hết VRAM; chọn profile phù hợp hoặc báo blocker.

#### Vận hành Stage 1–2 trên train thật trước pilot

Sau split/slot lock và GPU smoke đạt, lấy các `source_id` duy nhất từ slot manifest Train. Chạy Stage 1 để lưu box/mask/tier và Stage 2 StreetCLIP để lưu vùng hiệu lực, đối chứng, cosine, điểm B2/B3 và cờ chung trên đúng tập nguồn này. Cache depth nguồn như artifact hỗ trợ Stage 3 trên cùng tập ID. Tính embedding DINOv3 trên toàn bộ Train thật của 124 lớp, gồm head và singleton, rồi tổng hợp prototype/top 5 confuser trước khi tính điểm vùng.

Gom shard, xác minh hash, revision, cấu hình, độ phủ theo từng model và completion marker trước khi ghi manifest shared artifacts. Mọi source phải thuộc train lock, lỗi thiếu/NaN phải được xử lý trước khi nhánh phụ thuộc chạy. Không đọc validation/test để xây shared artifacts. Pilot dùng lại những artifact đúng khóa, tính lại nhánh bị ảnh hưởng theo ma trận cache khi candidate đổi tham số.

### 5. Phân job và phụ thuộc

| Tác vụ | Đơn vị chia | Điều kiện vào |
|---|---|---|
| Inventory và split | Dataset/manifest | Inventory hợp lệ, chia ảnh độc lập theo lớp |
| DINO embedding | Shard train thật | Split lock |
| Segmentation/depth | Shard theo source ID duy nhất trong slot manifest | Split/slot lock |
| Scoring | Shard nguồn | Segmentation và prototype hoàn tất |
| Generation B1/B2/B3 | Shard slot trong từng method | Score và config lock đúng phase |
| Exposure T | Shard slot | Gain/route B3 đã được chốt kỹ thuật |
| Kiểm tra và khóa pool | Pool | Kết quả kỹ thuật, xử lý trùng pixel và quyết định ngân sách nếu thiếu |
| Stage 4 | Pool hoặc shard pair | Pool lock |
| Classifier | Method × seed × train-manifest | Pool/config lock hoặc Real Only manifest |
| Test/report | Run hoặc experiment | Best checkpoint và điều kiện đánh giá cuối |

Dùng dependency thành công của Slurm cho công việc thuần máy. Các mốc cần quyết định của người dùng là trạng thái chờ ngoài queue, không submit job giữ tài nguyên để chờ quyết định của người dùng. Concurrency của ma trận 24–27 run được đặt theo giới hạn association và tài nguyên quan sát.

### 6. Chu kỳ tối đa 72 giờ

Đo throughput từ smoke/pilot rồi chia shard sao cho mỗi job có thể kết thúc trong hạn, dành thời gian ghi checkpoint. Với classifier dài hơn một job, dừng an toàn tại ranh giới optimizer/scheduler step trước hết hạn và tiếp tục cùng train run bằng checkpoint, không bắt đầu lại seed hoặc epoch.

Wrapper dùng tín hiệu báo trước hết hạn nếu cluster hỗ trợ và có kiểm tra deadline nội bộ. Lưu checkpoint định kỳ theo khoảng bước/thời gian đã cấu hình; không chỉ dựa vào tín hiệu Slurm. Khoảng lưu và thời gian dự phòng được chọn từ thời gian ghi checkpoint đo được và lưu trong run config.

Job continuation tham chiếu cùng run ID, checkpoint hash và execution attempt mới. Quy trình submit phải phân biệt job hoàn tất training với job dừng sạch để resume, tránh dùng nhầm checkpoint trung gian làm kết quả cuối.

### 7. Submit idempotent, theo dõi và phục hồi

Mỗi submit ghi `job_id`, run/task/shard ID, code/config/input hash, command, resource request, thời điểm, dependency và log path. Trước submit, đối chiếu registry và trạng thái Slurm để tránh hai job cùng ghi một shard/run. Khi submit trả về không rõ thành công, tra scheduler theo task token trước khi retry.

Theo dõi queue và accounting khi job kết thúc; báo `Priority`, `Resources`, `Dependency`, `AssocGrpJobsLimit` đúng nghĩa, không hứa thời điểm chạy. Phân biệt `PENDING`, `RUNNING`, `COMPLETED`, `TIMEOUT`, `OUT_OF_MEMORY`, `FAILED`, `CANCELLED` và trạng thái artifact.

| Sự cố | Hành vi |
|---|---|
| Gần hết giờ | Checkpoint/dừng sạch và nộp continuation cùng run |
| Kill/timeout ngoài dự kiến | Kiểm tra checkpoint hợp lệ gần nhất rồi resume; báo phần tiến độ phải chạy lại |
| OOM | Lưu chẩn đoán; đổi profile nếu cần, giữ nguyên thông số khoa học |
| Lỗi code/schema/NaN | Dừng nhánh phụ thuộc, sửa và kiểm tra; xác định artifact phải invalidation |
| Hết dung lượng hoặc lỗi tải model | Dừng với đường dẫn/nguyên nhân; không tự xóa pool/checkpoint |
| Artifact đã hoàn tất đúng hash | Tái sử dụng, không submit trùng |

Retry có giới hạn cấu hình và ghi nguyên nhân; không tạo chuỗi job lỗi vô hạn. Không tự hủy job của công việc khác hoặc xóa đầu ra để làm đẹp trạng thái.

### 8. Báo cáo vận hành

Mỗi đợt chạy cung cấp bảng job với stage/method/seed/shard, job ID, trạng thái, tài nguyên, thời gian thực, tiến độ và đường dẫn log/artifact. Ước lượng còn lại dựa trên throughput thực và tách thời gian compute khỏi thời gian chờ queue.

Các mốc bàn giao bắt buộc: inventory và split đã khóa; pool pilot đã kiểm tra kỹ thuật; bảng pilot chọn cấu hình; pool chính thức đã kiểm tra kỹ thuật; báo cáo thiếu ngân sách nếu có; sáu metric Stage 4; kết quả classifier và báo cáo cuối. Kết quả đang chờ/failed/NA phải được trình bày đúng, không điền số giả.

### 9. Computational Cost phục vụ paper

Ghi số đo cho kiểm kê và Stage 0–5, tách các phase smoke/setup, pilot và chính thức. Mỗi stage/method/candidate/run/shard/attempt có wall time, thời gian load/warmup riêng, compute/I/O nếu đo tách được, số input/output/ảnh lỗi, loại thiết bị/MIG, precision, độ phân giải và trạng thái cache. Chỉ đo được tổng wall thì báo tổng và để các thành phần chưa đo là NA, không suy đoán phân rã.

- **Thời gian stage:** dùng đồng hồ monotonic, đồng bộ GPU trước/sau đoạn đo compute để tránh chỉ đo thời gian enqueue. Báo tổng thời gian xử lý các shard và elapsed từ bắt đầu tới kết thúc stage riêng; có shard song song thì không coi hai số là một. Queue wait, thời gian chờ quyết định, tải model và setup được báo riêng với compute.
- **Thời gian sinh trung bình/ảnh:** báo tổng thời gian xử lý các slot hoàn tất, gồm chuẩn bị theo ảnh, depth nếu chưa cache, diffusion, ghép và ghi PNG, chia số ảnh unique hợp lệ kỹ thuật trước khi ghép giao slot. Báo riêng diffusion và exposure-only, số ảnh/mẫu số, warm-cache/model-load policy, throughput và retry overhead. Thời gian depth chỉ được tính chi phí compute một lần; ghi rõ nếu nó được trình bày lại trong số end-to-end. Có thể báo diffusion-call-only cạnh end-to-end nhưng không thay thế tổng thời gian sinh.
- **Peak VRAM:** reset peak ở ranh giới stage đo, ghi peak allocated và reserved của framework theo byte/GiB trên từng device và lấy max khi gộp shard; không cộng các peak. Phép đo sampler/device-wide nếu có ghi riêng nguồn và chu kỳ lấy mẫu. Đối với MIG, báo profile thực tế; thiếu telemetry thì NA kèm lý do, không gán 0. CPU-only ghi not-applicable.
- **GPU-hours:** báo allocated device-hours `sum(elapsed_seconds_job_attempt * allocated_device_count) / 3600` từ accounting của các job GPU; tính cả job lỗi, retry và continuation thực tế. Dùng elapsed cấp allocation, không cộng chồng job parent với `.batch`/`.extern` hoặc các event con. Job có nhiều stage cần bảng stage usage riêng; tổng budget lấy từ các allocation duy nhất, không cộng thêm các stage đã nằm trong đó. Chờ queue/quyết định của người dùng và CPU-only không là GPU-hours. Với MIG, ghi rõ đây là MIG-device-hours theo từng profile, không quy đổi ngầm sang full-GPU-hours hoặc so ngang phần cứng khác.

Chi phí shared artifacts chỉ tính một lần trong tổng dự án; bảng per-method chỉ rõ shared cost riêng, không nhân lên theo ba seed hoặc ba ablation. Báo riêng chi phí pilot, chính thức và tổng thực chi gồm smoke/setup/retry có sử dụng GPU. Nếu accounting thiếu, ghi tổng known cùng phần thiếu/lý do, không gọi là tổng đầy đủ. Mọi cost record liên kết tới job ID, attempt, cấu hình và phần cứng; bổ sung bảng CSV/JSON và bảng paper, không tạo thêm experiment hay lượt train để đo cost.

---

<a id="verification"></a>

## 05 — Tiêu chí kiểm chứng và nghiệm thu

### 1. Nguyên tắc

Kiểm thử tập trung vào các quy tắc ảnh hưởng tính đúng đắn khoa học, bảo toàn ảnh và resume. Dùng fixture nhỏ để phát hiện lỗi sớm; kiểm chứng tích hợp bằng model thật trên UIT trước chạy quy mô lớn. Không coi mock trả tensor đúng shape là bằng chứng pipeline model thật hoạt động.

Kiến trúc gốc là nguồn công thức và giá trị ban đầu; fixture expected được tính độc lập, không gọi lại chính hàm đang kiểm thử để tạo đáp án.

### 2. Ma trận kiểm chứng

| ID | Nội dung | Điều kiện đạt |
|---|---|---|
| CLI-01 | CLI theo package | Lệnh chạy qua entry point, đúng đầu ra và mã lỗi trước khi đóng package. P18 kiểm toàn tuyến |
| GEN-08 | P06 sớm | Có bằng chứng GPU UIT cho tensor, precision, scheduler, hai kích thước, VRAM và runtime. P10 vẫn tích hợp đầy đủ |
| LOCK-02 | Cache theo phụ thuộc | Đổi một đầu vào mỗi lần theo ma trận, kiểm cả nhánh chạy lại và nhánh tái sử dụng |
| PILOT-03 | Ngân sách | Thiếu xác nhận, sai hash, candidate ngoài danh sách hoặc vượt trần thì không submit |
| PILOT-04 | Quyết định | Thiếu tiêu chí đã duyệt chặn pilot, thiếu lựa chọn người dùng chặn chuyển đợt. Checkpoint vẫn theo Macro-F1 |
| DATA-01 | EXIF/RGB/hash | Cùng nội dung RGB và kích thước cho cùng hash; đổi pixel/kích thước đổi hash; đường dẫn không thay hash pixel |
| DATA-02 | Ảnh độc lập | Mỗi ảnh là một đơn vị split, không gộp hoặc bỏ ảnh, không yêu cầu duyệt gần trùng |
| DATA-03 | Split lớp hiếm | Các trường hợp 1/2/3 ảnh và các biên rounding khớp công thức; cùng input cho cùng manifest |
| DATA-04 | Chống giao split | Không giao ID ảnh giữa các split, ID bị gán nhiều split phải bị từ chối |
| DATA-05 | Singleton/ngân sách | Phân biệt `N_c` và `n_c`; singleton gốc 0 slot, tail hợp lệ 4 slot/nguồn, medium tới 100, head 0 |
| DATA-06 | Slot và RNG | Khớp q vòng/r phần dư; source/condition/noise chung giữa ablation; seed con không phụ thuộc thứ tự shard |
| SCORE-01 | Prototype/confuser | Mean vector đơn vị rồi normalize; loại đúng target, tie theo class ID, cờ yếu đúng |
| SCORE-02 | Điểm vùng | B2 dùng target, B3 dùng margin; blur từ ảnh gốc; tính đúng I/tau/u và biên 0,5/1 |
| SCORE-03 | Đối chứng | Lấy mẫu đồng đều, không hoàn lại trên độ dịch nguyên pixel hợp lệ. Mask nằm trọn ảnh và khác vị trí gốc. Giao T1 và giao một phần mask gốc được phép. B2/B3 dùng cùng vị trí và lưu IoU; dưới 4 đối chứng giới hạn Light only riêng B2/B3 |
| SCORE-04 | Vùng/cờ | Trừ T1/vùng cấm khi tạo vùng scoring, dùng lưới 3×3. Giới hạn vùng quá nhỏ áp dụng riêng B2/B3. Cờ chung áp dụng B1–B3. NaN làm tác vụ thất bại |
| GEN-01 | Mask K/L/R | Rời nhau, phủ kín ảnh. Chọn quyền thấp nhất khi giao nhau. Mọi pixel L thuộc đúng một vùng, phân xử theo detector score giảm dần rồi region ID tăng dần. Unknown/T1 luôn K |
| GEN-02 | Route | Đúng điều kiện diện tích và cảnh. D kiểm tra median sRGB trước gain với ngưỡng nghiêm ngặt `>0.25`. Đổi mã theo thứ tự khóa. Fallback chỉ dựa vào khả thi trước sinh |
| GEN-03 | Gain và Light only | Gain và Light only dùng RGB tuyến tính. Tính tỷ lệ sáng trên từng vùng L đã phân tách, bỏ qua mask rỗng, giữ texture và chặn tỷ lệ đúng |
| GEN-04 | Giữ K | Sau lưu/đọc PNG, max sai lệch byte trên K so với b_a bằng 0 |
| GEN-05 | Pad/kích thước | Hai kích thước mẫu ra đúng 1536×662 và 1030×703; không resize nguồn; pad mask đúng |
| GEN-06 | Model thật | Inpaint 9 kênh + ControlNet depth chạy được; prompt không bị truncate (≤77 token cả positive và negative); dtype và lịch bước scheduler đúng cho cả G0 legacy và R4.2 |
| GEN-07 | T theo B3 | Mỗi slot T đúng gain B3 kể cả fallback; không gọi diffusion cho T |
| GEN-09 | Bounded Strength B1/B2/B3 | B1 gán $s_i=s_{\max}(c_i)$ trên $R$ và không truy cập $u_{B2}/u_{B3}$; B2 chỉ đọc $u_{B2}$; B3 chỉ đọc $u_{B3}$; đúng khoảng chặn bất đối xứng (`sky/cloud [0.45, 0.80]`, `road [0, 0.35]`, `sidewalk [0, 0.30]`); `K/L/UI/unlisted = 0`; chồng lấn lấy `min`; missing có `na_reason` hợp lệ không mặc định $u=0$ ($s=0$); `NaN`/`Inf` hoặc thiếu $u$ không lý do trên `R` của B2/B3 phải ném lỗi thực thi |
| GEN-10 | Neumann Smoothing | Stencil 5 điểm 4-liên thông, $\alpha=0.24$, `sky_steps=600` trên $(\text{sky}\cup\text{cloud})\cap R^{(m)}$, `road_steps=160` theo `parent_region_id` trên road/sidewalk của đúng phương pháp $m \in \{\text{B1}, \text{B2}, \text{B3}\}$; regression test xác minh smoothing dùng đúng permission của từng method B1/B2/B3 (không hard-code B3); biên Neumann zero-flux không rò rỉ sang `K/L/T1/UI` ($\max_{p\notin R^{(m)}} S_{\mathrm{smooth}}(p)=0$) |
| GEN-11 | Differential Diffusion | Hạ $S_{\mathrm{smooth}}$ về $S_{\mathrm{lat}}$ bằng `area` và cắt $\le 10^{-5}$; đúng công thức $N_{\mathrm{act}}=\max(1,\lfloor 50 s_{\mathrm{top}}\rfloor)$ (`0.45` đồng nhất = 22 bước) và mask $A_k=(S_{\mathrm{lat}}\ge\tau_k-10^{-6})$; regression test trường hợp biên $0 < S_{\mathrm{lat}} < 1/N$ đối chiếu tường minh `mask_any` và `active_k` tại bước denoising cuối cùng; một tensor nhiễu $\epsilon$ dùng chung; clamping `add_noise(z0, eps, t_{k+1})` và `z0`; xử lý đúng edge case zero-effective-support ($\max(S_{\mathrm{lat}})\le 0 \Rightarrow b_a$, `effective_active_steps=0`); giữ pad/crop native 1536×662 và 1030×703 |
| GEN-12 | Light-aware Compositing | Biên địa lý `r=3px`, biên lưới XAI $3\times 3$ `r_grid=24px` geodesic trong cùng `parent_region_id` thuộc `R`; `R–K` về `b_a`, `R–L` về $\operatorname{clip}(h_{\mathrm{prop}}\, b_a, 0, 1)$; không rò rỉ qua biên địa lý/T1/K/UI; `L` không nhận texture sinh trực tiếp; giữ nguyên hành vi `Light-only` R4.2 làm baseline và kiểm chứng/báo cáo phân bố illumination ratio $h_i$ trong integration; sau lưu/đọc PNG: `Keep pixel error == 0` và byte UI trùng nguồn 100% |
| GEN-13 | Cache tách biệt & G0 legacy | Cấu hình G0 legacy vẫn tái lập được dưới `generation_mode=legacy_global_g0`; cache proposal G0 và R4.2 không bao giờ trùng khóa; chỉ đổi compositing tái sử dụng `.npz` proposal đã xác minh (0 diffusion mới); cùng seed và đầu vào tái lập được |
| GEN-14 | Smoke R4.2 B1/B2/B3 trên UIT | Chạy thành công trên CUDA UIT phủ đủ `B1/B2/B3/T`, bốn điều kiện `A/B/C/D`, nhánh `Exposure Only` và cả hai kích thước `1536×662`, `1030×703`; xác minh 9-ch U-Net, 4-ch ControlNet, Keep=0, UI intact và telemetry |
| GEN-15 | Parity R4.2 (Exp vs Core) | Đối chiếu trên đúng 40 slot B3 khóa: (1) **CPU parity bắt buộc bit-exact** (0 sai lệch cho mask `K/L/R`, $S_{\mathrm{raw}}$, $S_{\mathrm{smooth}}$, $S_{\mathrm{lat}}$, lịch bước kích hoạt, và ảnh final composite từ cùng `.npz` proposal); (2) **GPU parity ưu tiên bit-exact** trên cùng phần cứng/môi trường UIT — nếu phát sinh bất kỳ khác biệt nào, bắt buộc điều tra nguyên nhân, định lượng mức ảnh hưởng và báo cáo người dùng trước khi xác nhận `PASS` (tuyệt đối không tự đặt tolerance tùy ý) |
| POOL-02 | Đầu vào pool | Đầu ra lỗi, trùng pixel hoặc sai hash không vào manifest |
| POOL-03 | Thiếu ngân sách | Slot thiếu được báo cáo theo lớp và method. Cần quyết định trước pool lock chính thức khi thiếu |
| POOL-01 | RQ manifests | RQ1 dùng toàn bộ B3 hợp lệ và duy nhất; RQ2 giao class/source/slot; tất cả có đầy đủ train thật |
| METRIC-01 | LPIPS pairing | Mỗi cặp một lần; pair count đúng; intra-source tổng hợp theo nguồn rồi lớp |
| METRIC-02 | NA và depth | Không gán NA bằng 0; V rỗng/P2=P98 đúng NA; preprocessing không đổi file ảnh |
| METRIC-03 | Read-only | Stage 4 không thay pool/manifest hash và không gọi generation |
| CLS-05 | Classifier smoke | Trên GPU UIT, batch 128 với tensor [128,3,384,896] chạy forward, loss, backward và một AdamW optimizer step FP32, AMP/TF32 tắt. Logits [128,124], loss/gradient hữu hạn, có tham số thay đổi, ghi VRAM/runtime và cấu hình |
| SHARED-01 | Stage 1–2 thật | Độ phủ GroundingDINO/SAM 2.1/StreetCLIP/depth nguồn đúng tập source ID duy nhất trong slot manifest. DINOv3 phủ toàn bộ Train thật. Manifest có revision/hash/config và job log trước pilot |
| CLS-01 | Lịch train | Batch cuối được giữ; đúng optimizer step, warmup/cosine, đủ 20 epoch; không sampler/augmentation ngoài spec |
| CLS-02 | Checkpoint selection | Chọn max Validation Macro-F1 chưa làm tròn; tie epoch sớm hơn; độc lập tiêu chí chọn candidate pilot |
| CLS-03 | F1 có support | Tính từ confusion 124 lớp; prediction sang lớp vắng support vẫn tính; Macro không phải mean ba nhóm |
| CLS-04 | Tổng hợp seed | SD mẫu với ba seed; chênh lệch ghép cặp đúng seed và đơn vị phần trăm/điểm phần trăm |
| ADD-01 | Training-time LA | Prior đủ 124 lớp do đúng manifest của từng biến thể sinh ra. Train cộng `log(prior)` với tau 1,0. Validate/Test dùng raw logits. Từ chối prior hoặc loss lock sai khi resume. B3 + LA đọc cùng pool B3 RQ1 |
| ADD-02 | Photometric RandAugment | Sinh một pool offline từ đúng class/source/slot và ngân sách B3 thực nhận ở RQ1. Chỉ năm phép đã nêu, output PNG cùng kích thước và byte UI giữ nguyên. Thiếu slot phải báo. Cả ba seed đọc cùng pool |
| ADD-03 | Ma trận chính thức | Bảng chính CE có 15/18 lượt theo manifest B3. Additional Experiments thêm 9 lượt, tổng 24/27. Cùng ba seed, bốn F1 và quy trình Validation/Test. Loại benchmark SOTA và pilot khỏi tổng |
| RESUME-01 | Generation ngắt | Slot hoàn tất đúng hash được bỏ qua; slot dở chạy cùng seed/config; thứ tự hoàn thành shard không đổi quyết định trùng |
| RESUME-02 | Train ngắt | Cùng batch order/LR và checkpoint tensors/RNG so với chạy liên tục trên cùng môi trường |
| RESUME-03 | Checkpoint hỏng | Phát hiện file thiếu/checksum sai; latest hỏng không ghi đè best hoặc checkpoint hợp lệ trước |
| LOCK-01 | Fingerprint | Input/config thay đổi làm invalidation đúng nhánh; lock cũ bất biến và truy được nguồn |
| PILOT-01 | Giao slot candidate | `{a,b}` và `{b,c}` là các slot hợp lệ của hai candidate → chỉ train với `{b}` cộng cùng train thật; giao rỗng chặn so sánh; tỷ lệ hoàn thành kỹ thuật tính riêng trước giao |
| PILOT-02 | Tuning tuần tự | Mỗi đợt chỉ thay nhóm hiện tại; baseline từ lựa chọn đợt trước; không Cartesian Product, một seed cố định pilot và ba seed chính thức |
| DIAG-01 | Condition/gain matched | Cùng slot nhưng khác executed condition hoặc global gain bị loại đúng khỏi tập chẩn đoán; báo coverage/pair/all-three, không đổi pool chính và không thêm classifier run |
| DIAG-02 | RQ2 Strength & Steps | Đối chiếu B1–B2, B2–B3 và B1–B3 trên cùng slot báo đúng thay đổi quyền `K/L/R`, phân bố strength theo nhãn ngữ nghĩa, tỷ lệ pixel `R` có điều biến strength thực sự, `latent_active_steps`/`inpaint_mean_steps`, đổi condition/gain/fallback, tách Tail/Medium và StreetCLIP đúng/sai; không thêm lượt train classifier |
| COST-01 | Thời gian và VRAM | Có đồng bộ GPU tại đoạn đo, phân biệt load/queue/compute, tách diffusion/fallback; peak gộp bằng max, thiếu telemetry không thành 0 |
| COST-02 | GPU-hours thực chi | Hai job GPU 1800s và 3600s, mỗi job 1 MIG device → 1,5 MIG-device-hours; job step không cộng đôi, retry/continuation/shared cost được tính đúng |
| TEST-01 | Cô lập Test | Pilot/generation/selection không nhận test input; test evaluator chỉ nhận final-run best checkpoint |
| TEST-02 | Test idempotent | Kết quả đã xong được trả lại; run dở tiếp tục cùng evaluation; không chọn seed/checkpoint từ điểm test |
| UIT-01 | Submit | Script không vượt 72 giờ/QoS; CPU/RAM/GRES đúng; registry chặn duplicate active task |
| UIT-02 | Continuation | Job dừng sạch và job hết giờ ngoài dự kiến đều resume được; không tự thay batch/resize/precision |

### 3. Thứ tự xác minh

1. Chạy kiểm tra schema, thuật toán split/budget/score/mask/metric/checkpoint trên fixture nhỏ ở môi trường phát triển phù hợp.
2. Trên UIT, hoàn tất preflight và environment setup trước GPU smoke model thật. Kiểm diffusion ở độ phân giải nguồn và classifier forward, backward, optimizer step với batch 128/input 896×384. Đo tài nguyên, lưu log và kiểm tra PNG. OOM phải chọn profile phù hợp hoặc báo blocker, giữ nguyên batch/input/precision.
3. Chạy tích hợp nhỏ từ manifest train đến kiểm tra kỹ thuật, pool lock, metric và classifier.
4. Chủ động ngắt generation và classifier rồi resume; đối chiếu chạy liên tục cùng môi trường. Smoke chạy ít epoch/slot phải gắn phase kiểm thử và không được báo như kết quả chính thức.
5. Sau khi đạt các kiểm tra liên quan, bắt đầu pilot và experiment chính thức theo các lock và quyết định thực tế.

### 4. Báo cáo cuối và artifact phải bàn giao

- Code toàn pipeline, CLI, cấu hình đã khóa, dependency lock và script Slurm chạy được trên UIT.
- Inventory, xác nhận dataset độc lập, split/label/slot manifests, class summary và mọi lock.
- Artifact dùng lại Stage 1–3: mask, prototype/confuser, điểm vùng/đối chứng/cờ, route/gain/prompt/seed và output hashes.
- Ảnh sinh, kết quả kiểm tra kỹ thuật, báo cáo ngân sách và manifests RQ1/RQ2.
- Hồ sơ pilot theo nhóm/đợt, candidate configs, giao slot và train manifests cùng ngân sách, báo cáo tỷ lệ hoàn thành kỹ thuật trước giao, ảnh/metric, seed, lựa chọn và lý do; tách khỏi bảng kết quả chính thức.
- Sáu metric Stage 4, bảng tổng hợp Tail/Medium, valid counts, NA, fallback và chẩn đoán XAI/mask/route; tập bổ sung cùng executed condition/global gain có coverage và provenance.
- Checkpoint latest/best, log train/validation, test evaluation record, confusion matrices và bốn F1 từng seed.
- Bảng mean ± sample SD và paired deltas RQ1/RQ2. Hồ sơ prior LA, pool photometric và bảng Additional Experiments. Ma trận gồm 24 hoặc 27 run theo manifest thực tế, chưa tính benchmark SOTA và pilot.
- Registry job UIT, báo cáo môi trường/tài nguyên, bằng chứng resume và danh sách lỗi hoặc kết quả thiếu còn tồn tại.
- Bảng computational cost từng stage/method/phase, thời gian sinh trung bình mỗi ảnh (diffusion và fallback), peak VRAM, GPU-hours theo MIG profile và tổng thực chi có retry/shared-cost accounting.

Mọi con số kết quả truy ngược được tới artifact đã khóa và checkpoint. Nếu một run chưa hoàn tất hoặc còn thiếu quyết định nghiên cứu, báo trạng thái đó; không tuyên bố toàn bộ thí nghiệm đã hoàn thành. Kết quả không cải thiện vẫn là kết quả nghiên cứu hợp lệ khi quy trình đã đúng.
